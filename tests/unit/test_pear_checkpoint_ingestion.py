"""Replay checkpoint release and coverage decisions with synthetic references."""

import base64
import gzip
import hashlib
import json
from copy import deepcopy

import pytest

from reproductions.leact.tracking import pear_checkpoint_ingestion as intake


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def record(name, doc):
    return raw_record(name, json.dumps(doc, sort_keys=True).encode())


def raw_record(name, raw):
    return dict(
        reference=dict(sha256=sha(raw), bytes=len(raw), uri=f"records/{name}.json"),
        gzip=base64.b64encode(gzip.compress(raw)).decode(),
    )


def test_bounded_capture():
    state = record("state", {"groups": {}})
    doc = dict(successor=dict(status="captured", step=14, records=dict(state=state)))
    raw = json.dumps(doc).encode()
    assert intake.collected_state(raw, sha256=sha(raw), step=14) == {"groups": {}}
    with pytest.raises(ValueError):
        intake.collected_state(raw + b" ", sha256=sha(raw), step=14)
    with pytest.raises(ValueError):
        intake.collected_state(raw, sha256=sha(raw), step=13)
    for bad in (0, 1, 32_000_001):
        state["reference"]["bytes"] = bad
        with pytest.raises(ValueError):
            intake.decode(state)


def chain(step=14):
    records = {}

    def seal(name, doc):
        records[name] = record(name, doc)
        return records[name]["reference"]

    prior = dict(
        step=step - 1,
        policy_sha256=sha(b"prior"),
        weights=dict(sha256=sha(b"old"), bytes=1),
        checkpoint=dict(sha256=sha(f"checkpoint{step - 1}".encode())),
    )
    parent = dict(
        lineage_id="run",
        incoming_step=step - 1,
        checkpoint_reference=prior["checkpoint"],
        policy_reference=dict(sha256=prior["policy_sha256"]),
    )
    cp = seal(
        "checkpoint",
        dict(
            qualification_only=False,
            optimizer_calls=1,
            logical_step=step,
            incoming_checkpoint_reference=prior["weights"],
            unmerged_checkpoint_reference=dict(sha256=sha(b"weights"), bytes=8),
        ),
    )
    common = dict(
        qualification_only=False,
        checkpoint_reference=cp,
        served_model="candidate",
        inference_fingerprint_sha256=sha(b"fingerprint"),
        inference_bundle_reference={"sha256": sha(b"bundle")},
    )
    policy = seal(
        "policy",
        dict(
            **common,
            model="test",
            model_revision="fixture",
            logical_step=step,
            previous_policy_reference=parent["policy_reference"],
            lineage_id="run",
        ),
    )
    ack = seal(
        "ACK",
        dict(
            **common,
            adapter_step=step,
            policy_reference=policy,
            previous_policy_snapshot_sha256=prior["policy_sha256"],
            policy_snapshot_sha256=policy["sha256"],
        ),
    )
    context = dict(
        lineage_id="run",
        incoming_step=step,
        checkpoint_reference=cp,
        policy_reference=policy,
    )
    commit = dict(
        stage="commit",
        passed=True,
        context=parent,
        checkpoint_reference=cp,
        logical_step=step,
        optimizer_calls=1,
        complete_unmerged_checkpoint_verified=True,
    )
    serving = dict(
        stage="serving",
        passed=True,
        context=parent,
        checkpoint_reference=cp,
        policy_reference=policy,
        ACK_reference=ack,
        exact_ACK_verified=True,
    )
    updates = dict(
        context=parent, commit=seal("commit", commit), serving=seal("serving", serving)
    )
    seal(
        "durable",
        dict(
            previous_update_id="update",
            actual_Adam=step,
            completed_updates=step - 7,
            context=context,
            checkpoint_reference=cp,
            serving_policy_reference=policy,
            parent_ACK_reference=ack,
            serving_artifact_reference=updates["serving"],
            observed=1000,
        ),
    )
    journal = dict(context=context, completed_updates=dict(update=updates))
    obs = dict(
        commit=commit,
        serving=serving,
        readback=dict(read_only=True, errors=[], journal=journal),
    )
    return dict(
        step=step,
        prev=deepcopy(prior),
        records=records,
        obs=deepcopy(obs),
        lineage="run",
        model="test",
        revision="fixture",
        checkpoint_sha256=cp["sha256"],
    )


@pytest.mark.parametrize(
    "step, count", [(8, 1), (16, 9), (17, 10), (18, 11), (107, 100)]
)
def test_release_accepts_exact_update_count(step, count):
    packet = chain(step)
    durable = packet["records"]["durable"]
    assert intake.decode(durable)["completed_updates"] == count
    assert intake.release(**packet)["durable"] == durable["reference"]


@pytest.mark.parametrize(
    "step, value",
    [
        (8, True),
        (8, 10),
        (17, 1),
        (17, 10.0),
        (17, "10"),
        (17, 11),
        (17, 100),
        (17, None),
    ],
)
def test_release_rejects_inexact_update_count(step, value):
    packet = chain(step)
    records = packet["records"]
    durable = intake.decode(records["durable"])
    records["durable"] = record("durable", dict(durable, completed_updates=value))
    with pytest.raises(ValueError, match="completed update count"):
        intake.release(**packet)


def test_release_requires_its_own_update_count():
    packet = chain(17)
    records = packet["records"]
    durable = intake.decode(records["durable"])
    durable["other"] = {"completed_updates": durable.pop("completed_updates")}
    records["durable"] = record("durable", durable)
    with pytest.raises(ValueError, match="completed update count"):
        intake.release(**packet)


@pytest.mark.parametrize("first", [1, 10])
def test_release_rejects_hidden_update_count(first):
    packet = chain(17)
    records = packet["records"]
    raw = gzip.decompress(base64.b64decode(records["durable"]["gzip"]))
    prefix = b'{"completed_updates": %d, ' % first
    records["durable"] = raw_record("durable", prefix + raw[1:])
    with pytest.raises(ValueError, match="duplicate completed update count"):
        intake.release(**packet)


@pytest.mark.parametrize(
    "key", ["commit", "serving", "ACK", "policy", "checkpoint", "durable"]
)
def test_every_compressed_record_is_bound(key):
    packet = chain()
    result = intake.release(**packet)
    assert (
        result["step"] == 14 and result["ack"] == packet["records"]["ACK"]["reference"]
    )
    packet["records"][key]["reference"]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        intake.release(**packet)


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.update(step=15),
        lambda p: p.update(revision="other"),
        lambda p: p.update(checkpoint_sha256="0" * 64),
        lambda p: p["prev"]["weights"].update(bytes=9),
        lambda p: p["prev"].update(step=12),
        lambda p: p["obs"]["readback"].update(errors=["uncertain"]),
        lambda p: p["obs"]["serving"].update(exact_ACK_verified=False),
        lambda p: p["obs"]["readback"]["journal"]["completed_updates"]["update"].update(
            commit={}
        ),
    ],
)
def test_reject_substitutions(change):
    packet = chain()
    change(packet)
    with pytest.raises(ValueError):
        intake.release(**packet)


def test_publication_inventory_is_separate_from_verified_inputs():
    witness = dict(
        policy=sha(b"policy"),
        checkpoint=sha(b"checkpoint"),
        groups=64,
        count=512,
        tokens=2048,
    )
    release = dict(
        active_service="service",
        update="update",
        policy=dict(sha256=witness["policy"]),
        checkpoint=dict(sha256=witness["checkpoint"]),
    )
    owner = dict(
        identity="service", CHILD=dict(pid=1, birth=2), OWNER=dict(pid=3, birth=4)
    )
    sample = dict(
        witness=witness,
        identity="service",
        update="update",
        read_only=True,
        observed=102,
        controller_time=100,
        child=owner["CHILD"],
        controller=owner["OWNER"],
        stages=dict(
            collection="running",
            gradient="waiting",
            commit="waiting",
            serving="waiting",
            evaluation="waiting",
        ),
        folders={
            k: dict(count=512)
            for k in ("learner-episodes", "sampler-heads", "freeze-verification")
        },
    )

    def read():
        return intake.publication_counts(
            sample,
            owner,
            99,
            103,
            release,
            policy_step=14,
            expected_witness=witness.copy(),
        )

    counts = read()
    assert counts["freeze_records"] == 512 and counts["step"] == 15
    assert not counts["authority"] and not counts["publication_verified"]
    sample["controller_time"] = -100
    with pytest.raises(ValueError):
        read()
    cohort = dict(sha256=sha(b"new"))
    marker = dict(update="update", cohort=cohort)
    proof = dict(
        verified=True,
        episodes=512,
        optimizer_calls=0,
        groups=dict(intake.TARGETS),
        tokens=2048,
        marker=marker,
        cohort=cohort,
    )
    body = json.dumps(proof).encode()
    proof["receipt"] = dict(bytes=len(body), sha256=sha(body))
    output = dict(phase="collection_published", verified_512=proof, completed=marker)
    assert (
        intake.published(
            output, body, update="update", previous_cohort_sha256=sha(b"old")
        )
        == proof
    )
    for raw, prior in [(body + b" ", sha(b"old")), (body, cohort["sha256"])]:
        with pytest.raises(ValueError):
            intake.published(output, raw, update="update", previous_cohort_sha256=prior)


def test_serial_evaluation_choice_and_attempt_fences():
    jobs = [
        dict(
            benchmark="deepswe",
            step=i,
            state="queued",
            checkpoint_sha256=sha(str(i).encode()),
        )
        for i in (7, 8, 13, 14)
    ]
    args = dict(attempted=set(), models={j["step"]: "test" for j in jobs})

    def choose(**kwargs):
        return intake.next_case(jobs, ["a", "b"], **args, **kwargs)

    assert choose()["step"] == 7
    args["attempted"].add((jobs[0]["checkpoint_sha256"], "a"))
    assert choose()["step"] == 8
    assert choose(held_steps=(7, 8))["step"] == 14
    assert choose(held_tasks=("a",))["task"] == "b"
    for status in ("running", "needs_reconciliation"):
        jobs[0]["state"] = status
        assert choose() is None


def recovery_example():
    cohort = dict(sha256=sha(b"new"))
    marker = dict(update="update", cohort=cohort, optimizer_calls=0)
    terminal = dict(
        phase="collection_terminal_pending_verification",
        attempt="attempt",
        original_fault="original failure",
        evidence="original observation",
        physical_evidence="recovered observation",
        physical_approval="approval",
        event=dict(sha256=sha(b"event"), bytes=100),
        completed=marker,
        observed=200,
        retry=False,
        replayed_draws=0,
        fault=None,
    )
    output = deepcopy(terminal)
    output.pop("event")
    output.update(
        phase="collection_published",
        verified_512=dict(
            verified=True,
            episodes=512,
            groups=dict(intake.TARGETS),
            optimizer_calls=0,
            tokens=2048,
            marker=deepcopy(marker),
            cohort=deepcopy(cohort),
            event=deepcopy(terminal["event"]),
            observed=201,
        ),
    )
    return terminal, output, dict(update="update", previous_cohort_sha256=sha(b"prior"))


def seal_proof(output):
    proof = output["verified_512"]
    body = json.dumps(proof, sort_keys=True).encode()
    proof["receipt"] = dict(bytes=len(body), sha256=sha(body))
    return body


@pytest.mark.parametrize("observed", [195, 200, 201])
def test_recovered_publication_is_a_comparison_only(observed):
    terminal, output, args = recovery_example()
    output["verified_512"]["observed"] = observed
    receipt = seal_proof(output)
    saved = deepcopy((terminal, output))
    assert intake.recovered_publication(None, None, None, **args) is None
    with pytest.raises(ValueError):
        intake.recovered_publication(terminal, output, receipt, preview=1, **args)
    assert (
        intake.recovered_publication(terminal, output, receipt, preview=True, **args)
        == "evidence_consistent"
    )
    assert (terminal, output) == saved


@pytest.mark.parametrize(
    "key",
    ["attempt", "original_fault", "evidence", "physical_evidence", "physical_approval"],
)
def test_recovered_publication_binds_both_sources(key):
    terminal, output, args = recovery_example()
    receipt = seal_proof(output)
    output[key] = "other"
    with pytest.raises(ValueError):
        intake.recovered_publication(terminal, output, receipt, preview=True, **args)
    terminal[key] = output[key] = ""
    with pytest.raises(ValueError):
        intake.recovered_publication(terminal, output, receipt, preview=True, **args)


@pytest.mark.parametrize(
    "change",
    [
        lambda t, o: t.update(phase="collection_active"),
        lambda t, o: t.update(phase="collection_finalizing"),
        lambda t, o: t.update(fault=True),
        lambda t, o: t.update(retry=True),
        lambda t, o: o.update(retry=True),
        lambda t, o: t.update(replayed_draws=1),
        lambda t, o: o.update(replayed_draws=False),
        lambda t, o: t.update(observed=199),
        lambda t, o: t.pop("event"),
        lambda t, o: t["event"].update(bytes=101),
        lambda t, o: t["completed"].update(update="unexpected"),
        lambda t, o: t["completed"].update(optimizer_calls=False),
        lambda t, o: o["verified_512"].pop("event"),
        lambda t, o: o["verified_512"]["event"].update(sha256=sha(b"other")),
        lambda t, o: o["verified_512"].pop("observed"),
        lambda t, o: o["verified_512"].update(observed=194.99),
        lambda t, o: o["verified_512"].update(observed=True),
        lambda t, o: o["verified_512"].update(observed=float("inf")),
    ],
)
def test_recovered_publication_rejects_crossed_evidence_despite_valid_receipt(change):
    terminal, output, args = recovery_example()
    change(terminal, output)
    receipt = seal_proof(output)
    assert intake.published(output, receipt, **args) == output["verified_512"]
    with pytest.raises(ValueError):
        intake.recovered_publication(terminal, output, receipt, preview=True, **args)


def test_recovered_publication_needs_the_same_marker_even_if_all_counts_match():
    terminal, output, args = recovery_example()
    proof = output["verified_512"]
    for marker in (proof["marker"], output["completed"]):
        marker["completion"] = "other"
    receipt = seal_proof(output)
    assert intake.published(output, receipt, **args) == proof
    with pytest.raises(ValueError):
        intake.recovered_publication(terminal, output, receipt, preview=True, **args)


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.update(verified=False),
        lambda p: p.update(episodes=504),
        lambda p: p.update(optimizer_calls=1),
        lambda p: p.update(tokens=511),
        lambda p: p["groups"].update(procedural_reasoning=7),
    ],
)
def test_recovered_publication_preserves_existing_proof_checks(change):
    terminal, output, args = recovery_example()
    change(output["verified_512"])
    receipt = seal_proof(output)
    with pytest.raises(ValueError):
        intake.recovered_publication(terminal, output, receipt, preview=True, **args)


def test_recovered_publication_needs_original_bytes_and_a_fresh_cohort():
    terminal, output, args = recovery_example()
    receipt = seal_proof(output)
    with pytest.raises(ValueError):
        intake.recovered_publication(
            terminal, output, receipt + b" ", preview=True, **args
        )
    args["previous_cohort_sha256"] = terminal["completed"]["cohort"]["sha256"]
    with pytest.raises(ValueError):
        intake.recovered_publication(terminal, output, receipt, preview=True, **args)


def test_recovered_publication_preserves_receipt_field_types():
    terminal, output, args = recovery_example()
    output["verified_512"]["marker"]["optimizer_calls"] = False
    receipt = seal_proof(output)
    output["verified_512"]["marker"]["optimizer_calls"] = 0
    with pytest.raises(ValueError):
        intake.recovered_publication(terminal, output, receipt, preview=True, **args)


def storage_example():
    terminal, output, args = recovery_example()
    output["next_journal"] = "next"
    expected = dict(
        identity="service",
        journal="next",
        cohort_sha256=sha(b"new"),
        tokens=2048,
        order=[f"draw-{i}" for i in range(512)],
        predecessors=["first", "second"],
        prior_episode_ids=["old-a", "old-b", "old-c"],
    )
    storage = deepcopy(expected)
    history = storage.pop("prior_episode_ids")
    storage.update(
        read_only=True,
        stable=True,
        optimizer_calls=0,
        groups=dict(intake.TARGETS),
        historical_draws=len(history),
        overlap=0,
    )
    return dict(
        terminal=terminal,
        output=output,
        receipt=seal_proof(output),
        storage=storage,
        expected=expected,
        **args,
    )


def test_published_storage_is_only_a_comparison():
    packet = storage_example()
    packet["storage"]["predecessors"].reverse()
    saved = deepcopy(packet)
    assert (
        intake.compare_published_storage(
            None,
            None,
            None,
            None,
            expected=None,
            update=None,
            previous_cohort_sha256=None,
        )
        is None
    )
    with pytest.raises(ValueError):
        intake.compare_published_storage(**packet, preview=1)
    assert (
        intake.compare_published_storage(**packet, preview=True) == "storage_consistent"
    )
    assert packet == saved


@pytest.mark.parametrize(
    "change",
    [
        dict(identity="other"),
        dict(journal="other"),
        dict(cohort_sha256="c" * 64),
        dict(read_only=1),
        dict(stable=False),
        dict(optimizer_calls=1),
        dict(optimizer_calls=False),
        dict(tokens=1024),
        dict(tokens=2048.0),
        dict(groups={}),
        dict(groups={**intake.TARGETS, "procedural_reasoning": 8.0}),
        dict(overlap=1),
        dict(overlap=False),
        dict(historical_draws=2),
        dict(predecessors=["first", "first"]),
        dict(predecessors=["first", "other"]),
    ],
)
def test_published_storage_rejects_inconsistent_observations(change):
    packet = storage_example()
    packet["storage"].update(change)
    with pytest.raises(ValueError):
        intake.compare_published_storage(**packet, preview=True)


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.update(previous_cohort_sha256=None),
        lambda p: p.update(update=""),
        lambda p: p["storage"]["order"].reverse(),
        lambda p: p["expected"]["order"].pop(),
        lambda p: p["expected"]["prior_episode_ids"].append("old-c"),
        lambda p: p["expected"].update(prior_episode_ids=["draw-1", "old-b", "old-c"]),
        lambda p: p["expected"].pop("tokens"),
        lambda p: p["output"].update(next_journal="other"),
        lambda p: p["terminal"].update(retry=True),
        lambda p: p.update(receipt=p["receipt"] + b" "),
    ],
)
def test_published_storage_rechecks_bindings_and_original_proof(change):
    packet = storage_example()
    change(packet)
    with pytest.raises(ValueError):
        intake.compare_published_storage(**packet, preview=True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("order", ["draw"] * 512),
        ("order", [""] + [f"draw-{i}" for i in range(511)]),
        ("order", [f"draw-{i}" for i in range(511)]),
        ("predecessors", ["same", "same"]),
        ("predecessors", []),
        ("journal", "different"),
        ("cohort_sha256", "a" * 64),
        ("tokens", 512),
    ],
)
def test_published_storage_rejects_joint_errors(field, value):
    packet = storage_example()
    for key in ("storage", "expected"):
        packet[key][field] = value
    with pytest.raises(ValueError):
        intake.compare_published_storage(**packet, preview=True)


@pytest.mark.parametrize("key,wrong", [("episodes", 512.0), ("optimizer_calls", False)])
def test_published_storage_rejects_noninteger_counts_even_after_resealing(key, wrong):
    packet = storage_example()
    proof = packet["output"]["verified_512"]
    del proof["receipt"]
    proof[key] = wrong
    packet["receipt"] = seal_proof(packet["output"])
    with pytest.raises(ValueError):
        intake.compare_published_storage(**packet, preview=True)


def selected_history_example():
    packet = storage_example()
    expected = packet["expected"]
    selected = expected["selected"] = {}
    rows = []
    for uid, suite in zip(
        expected["order"],
        (s for s, n in intake.TARGETS.items() for _ in range(8 * n)),
        strict=True,
    ):
        selected[uid] = dict(suite=suite, success=len(rows) % 2)
        rows.append(dict(episode_id=uid, inputs=7, generated=4, **selected[uid]))
    history = dict(
        identity=expected["identity"],
        journal=expected["journal"],
        cohort_sha256=expected["cohort_sha256"],
        read_only=True,
        model_calls=0,
        optimizer_calls=0,
        tokens=expected["tokens"],
        rows=rows,
        by_suite={
            s: dict(episodes=8 * n, successes=4 * n, inputs=56 * n, generated=32 * n)
            for s, n in intake.TARGETS.items()
        },
    )
    return dict(history=history, **packet)


def test_selected_histories_are_an_opt_in_comparison():
    packet = selected_history_example()
    history = packet["history"]
    first = history["rows"][0]
    first["inputs"] = 256000
    history["by_suite"][first["suite"]]["inputs"] += first["inputs"] - 7
    saved = deepcopy(packet)
    assert intake.compare_selected_histories(**dict(packet, history=None)) is None
    with pytest.raises(ValueError):
        intake.compare_selected_histories(**packet, preview=1)
    assert (
        intake.compare_selected_histories(**packet, preview=True)
        == "selected_histories_consistent"
    )
    assert packet == saved


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p["storage"].update(stable=False),
        lambda p: p["history"].update(read_only=1),
        lambda p: p["history"].update(tokens=1),
        lambda p: p["history"].update(model_calls=False),
        lambda p: p["history"].update(optimizer_calls=1),
        lambda p: p["history"].update(journal="other"),
        lambda p: p["history"].update(identity="other"),
        lambda p: p["history"].update(cohort_sha256=sha(b"other")),
        lambda p: p["history"]["rows"].reverse(),
        lambda p: p["history"]["rows"].pop(),
        lambda p: p["expected"]["selected"].pop("draw-1"),
        lambda p: p["expected"]["selected"]["draw-1"].update(success=True),
        lambda p: p["history"]["by_suite"].popitem(),
        lambda p: p["history"]["by_suite"].update(extra={}),
    ],
)
def test_selected_histories_require_complete_bound_evidence(change):
    packet = selected_history_example()
    change(packet)
    with pytest.raises(ValueError):
        intake.compare_selected_histories(**packet, preview=True)


@pytest.mark.parametrize(
    "change",
    [
        dict(episode_id="draw-1"),
        dict(inputs=7.0),
        dict(generated=4.0),
        dict(success=False),
        dict(inputs=256001),
        dict(generated=0),
        dict(generated=8),
        dict(success=2),
        dict(suite="other"),
    ],
)
def test_selected_histories_reject_bad_rows(change):
    packet = selected_history_example()
    packet["history"]["rows"][0].update(change)
    with pytest.raises(ValueError):
        intake.compare_selected_histories(**packet, preview=True)


@pytest.mark.parametrize("field", ["episodes", "successes", "inputs", "generated"])
def test_selected_histories_recheck_each_suite_even_if_totals_match(field):
    packet = selected_history_example()
    first, second = packet["history"]["by_suite"].values()
    first[field] += 1
    second[field] -= 1
    with pytest.raises(ValueError):
        intake.compare_selected_histories(**packet, preview=True)
    first[field] -= 1.0
    second[field] += 1
    with pytest.raises(ValueError):
        intake.compare_selected_histories(**packet, preview=True)


@pytest.mark.parametrize("field,index", [("success", 1), ("suite", -2)])
def test_selected_histories_reject_balanced_substitutions(field, index):
    packet = selected_history_example()
    rows = packet["history"]["rows"]
    rows[0][field], rows[index][field] = rows[index][field], rows[0][field]
    with pytest.raises(ValueError):
        intake.compare_selected_histories(**packet, preview=True)


def test_selected_histories_recheck_the_partition_when_all_copies_agree():
    packet = selected_history_example()
    history = packet["history"]
    left, right = history["by_suite"]
    row = history["rows"][0]
    row["suite"] = packet["expected"]["selected"][row["episode_id"]]["suite"] = right
    for field, amount in dict(episodes=1, inputs=7, generated=4).items():
        history["by_suite"][left][field] -= amount
        history["by_suite"][right][field] += amount
    with pytest.raises(ValueError):
        intake.compare_selected_histories(**packet, preview=True)


def test_selected_histories_recheck_the_published_token_count():
    packet = selected_history_example()
    row = packet["history"]["rows"][0]
    row["generated"] += 1
    packet["history"]["by_suite"][row["suite"]]["generated"] += 1
    with pytest.raises(ValueError):
        intake.compare_selected_histories(**packet, preview=True)


def retention_packet(state="ahead"):
    prefix = [
        dict(step=i, checkpoint=sha(f"checkpoint {i}".encode())) for i in range(17)
    ]
    pairs, final = [], []
    for step in range(8, 17):
        early = f"start {step}".encode()
        late = f"final {step}".encode() if step < 12 else early
        prefix[step]["observation"] = sha(early)
        final.append(sha(late))
        pairs.append(dict(step=step, registered=early, latest=late))
    index = None
    if state != "absent":
        index = dict(
            step=17,
            checkpoint=sha(b"next"),
            prior=prefix[-1]["checkpoint"],
            evidence=sha(b"ingestion"),
        )
    queue = deepcopy(prefix)
    if state == "refreshed":
        queue.append(deepcopy(index))
    return dict(
        queue=queue,
        index=index,
        observations=pairs,
        expected=dict(prefix=prefix, final=final, index=deepcopy(index)),
    )


@pytest.mark.parametrize(
    ("state", "queued", "indexed"),
    [("absent", 16, None), ("ahead", 16, 17), ("refreshed", 17, 17)],
)
def test_retained_observations_report_only_supplied_positions(state, queued, indexed):
    packet = retention_packet(state)
    original = deepcopy(packet)
    assert intake.compare_retained_observations(**packet) is None
    assert (
        packet["observations"][0]["registered"] != packet["observations"][0]["latest"]
    )
    assert (
        packet["observations"][-1]["registered"] == packet["observations"][-1]["latest"]
    )
    for _ in range(2):
        assert intake.compare_retained_observations(**packet, preview=True) == dict(
            queue_through=queued, index_step=indexed
        )
        assert packet == original


def test_retained_observations_default_ignores_unavailable_inputs():
    assert (
        intake.compare_retained_observations(None, None, index=None, expected=None)
        is None
    )
    with pytest.raises(ValueError, match="literal preview"):
        intake.compare_retained_observations(**retention_packet(), preview=1)


@pytest.mark.parametrize("step", range(8, 17))
@pytest.mark.parametrize("field", ["registered", "latest"])
def test_retained_observations_check_both_files_at_every_step(step, field):
    packet = retention_packet()
    pair = packet["observations"][step - 8]
    pair[field] = b"other"
    with pytest.raises(ValueError, match=field):
        intake.compare_retained_observations(**packet, preview=True)
    del pair[field]
    with pytest.raises(ValueError, match=field):
        intake.compare_retained_observations(**packet, preview=True)


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p["queue"].pop(),
        lambda p: p["queue"].reverse(),
        lambda p: p["queue"][1].update(step=True),
        lambda p: p["queue"][16].update(checkpoint=sha(b"other")),
        lambda p: p["expected"]["prefix"].pop(),
        lambda p: p["expected"]["prefix"][16].update(step=16.0),
        lambda p: p["observations"].pop(),
        lambda p: p["observations"].reverse(),
        lambda p: p["observations"][0].update(step=9),
        lambda p: p["observations"][0].update(step=8.0),
        lambda p: p["observations"][0].update(latest=b"start 8"),
        lambda p: p["observations"][0].update(registered=b"final 8"),
        lambda p: p["observations"][0].update(latest="final 8"),
        lambda p: p["expected"]["final"].pop(),
        lambda p: p["expected"]["final"].reverse(),
        lambda p: p["expected"]["prefix"][8].pop("observation"),
    ],
)
def test_retained_observations_reject_changed_prefix_and_order(change):
    packet = retention_packet()
    change(packet)
    with pytest.raises(ValueError):
        intake.compare_retained_observations(**packet, preview=True)


@pytest.mark.parametrize("state", ["ahead", "refreshed"])
@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.pop("index"),
        lambda p: p.update(index=None),
        lambda p: p["index"].update(step=18),
        lambda p: p["index"].update(step=17.0),
        lambda p: p["index"].update(checkpoint=sha(b"other")),
        lambda p: p["index"].update(evidence=sha(b"other")),
        lambda p: p["index"].pop("prior"),
    ],
)
def test_retained_observations_require_an_independent_index(state, change):
    packet = retention_packet(state)
    change(packet["expected"])
    with pytest.raises(ValueError):
        intake.compare_retained_observations(**packet, preview=True)


@pytest.mark.parametrize(
    "change",
    [
        dict(prior=sha(b"foreign")),
        dict(step=18),
        dict(evidence=None),
        dict(checkpoint="unknown"),
    ],
)
def test_retained_observations_reject_a_consistently_invalid_index(change):
    packet = retention_packet()
    for entry in (packet["index"], packet["expected"]["index"]):
        entry.update(change)
    with pytest.raises(ValueError, match="index"):
        intake.compare_retained_observations(**packet, preview=True)


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p["queue"].append(p["index"]),
        lambda p: p["queue"][17].update(evidence=sha(b"other")),
        lambda p: p["queue"][17].update(step=17.0),
        lambda p: p.update(index=None),
    ],
)
def test_retained_observations_reject_a_conflicting_refresh(change):
    packet = retention_packet("refreshed")
    change(packet)
    with pytest.raises(ValueError):
        intake.compare_retained_observations(**packet, preview=True)
