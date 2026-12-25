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
    raw = json.dumps(doc, sort_keys=True).encode()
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


def chain():
    records = {}

    def seal(name, doc):
        records[name] = record(name, doc)
        return records[name]["reference"]

    prior = dict(
        step=13,
        policy_sha256=sha(b"prior"),
        weights=dict(sha256=sha(b"old"), bytes=1),
        checkpoint=dict(sha256=sha(b"checkpoint13")),
    )
    parent = dict(
        lineage_id="run",
        incoming_step=13,
        checkpoint_reference=prior["checkpoint"],
        policy_reference=dict(sha256=prior["policy_sha256"]),
    )
    cp = seal(
        "checkpoint",
        dict(
            qualification_only=False,
            optimizer_calls=1,
            logical_step=14,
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
            logical_step=14,
            previous_policy_reference=parent["policy_reference"],
            lineage_id="run",
        ),
    )
    ack = seal(
        "ACK",
        dict(
            **common,
            adapter_step=14,
            policy_reference=policy,
            previous_policy_snapshot_sha256=prior["policy_sha256"],
            policy_snapshot_sha256=policy["sha256"],
        ),
    )
    context = dict(
        lineage_id="run",
        incoming_step=14,
        checkpoint_reference=cp,
        policy_reference=policy,
    )
    commit = dict(
        stage="commit",
        passed=True,
        context=parent,
        checkpoint_reference=cp,
        logical_step=14,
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
            actual_Adam=14,
            completed_updates=7,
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
        step=14,
        prev=deepcopy(prior),
        records=records,
        obs=deepcopy(obs),
        lineage="run",
        model="test",
        revision="fixture",
        checkpoint_sha256=cp["sha256"],
    )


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
