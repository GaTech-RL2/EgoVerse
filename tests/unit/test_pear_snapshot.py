"""Check offline PEAR projections with synthetic journal, sampler and evaluation inputs."""

import base64
import json
from copy import deepcopy

import pytest

from reproductions.leact.tracking import pear_collection_metrics as metrics
from reproductions.leact.tracking import pear_fixed_evaluation as evaluation
from reproductions.leact.tracking import pear_snapshot as dashboard
from reproductions.leact.tracking import pear_update_progress as progress


def digest(text):
    return progress.sha(text.encode())


def ref(name):
    return dict(sha256=digest(name), uri="snapshot/" + name)


def ledger(phase=0):
    context = dict(
        incoming_step=14,
        checkpoint_reference=ref("checkpoint14"),
        policy_reference=ref("policy14"),
    )
    parent = dict(
        history=[13, 14],
        parent=dict(
            context=context,
            current_update_id="step15",
            incoming_checkpoint_reference=ref("incoming"),
            layout_reference=ref("layout"),
        ),
    )
    owner = dict(identity=dict(ordinal=0, owner="private-id"), key="request")
    b = dict(
        EXPECTED_PARENT=parent["parent"],
        UID="step15",
        KEY=owner["key"],
        ATTEMPT="attempt",
        SETTINGS=digest("settings"),
        PLAN_REF=ref("plan"),
        REQUEST=ref("request"),
        DISPATCH=ref("dispatch"),
        LOSS_REF=ref("loss"),
        ORIGINAL_COHORT=ref("ready/selected.json"),
        COUNT=1024,
        INDEX=digest("index"),
        PUBLISHED_AUDIT=ref("audit"),
    )
    x = dict(
        step=15,
        update_id=b["UID"],
        effect_id=progress.sha(
            progress.enc(dict(update_id=b["UID"], stage="gradient"))
        ),
        key=b["KEY"],
        attempt_id=b["ATTEMPT"],
        settings_sha256=b["SETTINGS"],
        request_plan_reference=b["PLAN_REF"],
        gradient_request_reference=b["REQUEST"],
        dispatch_reference=b["DISPATCH"],
        incoming=ref("incoming"),
        layout=ref("layout"),
        loss=b["LOSS_REF"],
        cohort=b["ORIGINAL_COHORT"],
        generated_tokens=b["COUNT"],
        phase=progress.PHASES[phase],
        batch_acks=16 if phase else 0,
        released=32 if phase >= 2 else 0,
        adam_returned=int(phase >= 5),
        ack_sha256s=[digest(str(j)) for j in range(16)] if phase else [],
    )
    for j, field in (
        (2, "release"),
        (3, "final_plan"),
        (4, "adam_started"),
        (5, "adam_returned"),
        (6, "checkpoint"),
        (6, "commit_artifact"),
        (7, "policy"),
        (7, "serving_ack"),
        (7, "serving_artifact"),
    ):
        if phase >= j:
            x[field + "_sha256"] = digest(field)
    stages = {
        stage: dict(status="completed" if phase >= required else "waiting")
        for stage, required in [
            ("collection", 0),
            ("gradient", 3),
            ("commit", 6),
            ("serving", 7),
        ]
    }
    row = dict(
        successor_update=x,
        journal=dict(context=deepcopy(context), stages=stages),
        read_only=True,
        errors=[],
        identity=deepcopy(owner["identity"]),
        observed_unix=1000 + phase,
        history=progress.sha(progress.enc(parent["history"])),
        verified_inputs=dict(index=ref("index"), audit=b["PUBLISHED_AUDIT"]),
        advance=None,
        next_context=None,
    )
    return dict(
        row=deepcopy(row), parent=parent, bindings=b, owner=owner, step=15, now=1010
    )


def test_progress_does_not_conflate_optimizer_checkpoint_or_ack():
    last = None
    for i in range(8):
        packet = ledger(i)
        data = progress.project(**packet, previous=last)
        assert data["backwards"] == (512 if i else 0)
        assert data["released"] == (32 if i >= 2 else 0)
        assert data["adam"] == int(i >= 5)
        assert data["checkpoint"] is (i >= 6)
        assert data["serving_ack"] is (i >= 7)
        assert not data["advanced"]
        if last:
            with pytest.raises(ValueError):
                progress.forward(packet["row"], last)
        last = packet["row"]


def test_partial_ack_prefix_preserves_existing_receipts():
    packet = ledger(1)
    x = packet["row"]["successor_update"]
    x.update(batch_acks=3, ack_sha256s=x["ack_sha256s"][:3])
    assert progress.project(**packet)["backwards"] == 96
    later = ledger(2)
    assert progress.project(**later, previous=packet["row"])["backwards"] == 512
    x["ack_sha256s"].reverse()
    with pytest.raises(ValueError):
        progress.project(**later, previous=packet["row"])


@pytest.mark.parametrize(
    "field",
    [
        "incoming",
        "key",
        "attempt_id",
        "dispatch_reference",
        "gradient_request_reference",
        "request_plan_reference",
        "generated_tokens",
        "layout",
        "effect_id",
        "loss",
        "update_id",
        "batch_acks",
        "step",
        "settings_sha256",
        "identity",
        "history",
        "errors",
        "read_only",
        "context",
        "index",
        "audit",
        "time",
        "ack_sha256s",
        "phase",
        "checkpoint_sha256",
        "serving_ack_sha256",
        "release_sha256",
        "policy_sha256",
        "adam_returned_sha256",
        "commit_artifact_sha256",
        "released",
        "adam_returned",
        "cohort",
    ],
)
def test_reject_attempt_or_evidence_mismatch(field):
    packet = ledger(7)
    row = packet["row"]
    if field in ("history", "identity", "read_only", "errors"):
        row[field] = "foreign"
    elif field in ("index", "audit"):
        row["verified_inputs"][field] = None
    elif field == "context":
        row["journal"]["context"]["incoming_step"] = 13
    elif field == "time":
        row["observed_unix"] -= 181
    else:
        row["successor_update"][field] = None
    with pytest.raises((ValueError, TypeError, KeyError)):
        progress.project(**packet)


def advanced():
    packet = ledger(7)
    row = packet["row"]
    context = row["journal"]["context"]
    body = progress.enc(
        dict(
            initial_checkpoint_step=14,
            initial_checkpoint_reference=context["checkpoint_reference"],
            policy_identity_reference=context["policy_reference"],
            cohort_id="selected",
        )
    )
    row["collection_spec"] = dict(
        base64=base64.b64encode(body).decode(),
        reference=dict(
            uri="snapshot/collection/spec-original.json",
            bytes=len(body),
            sha256=progress.sha(body),
        ),
    )
    row["next_context"] = dict(
        context,
        incoming_step=15,
        checkpoint_reference=ref("checkpoint"),
        policy_reference=ref("policy"),
    )
    row["advance"] = dict(
        advance_event=ref("event"), durable=ref("durable"), durable_unix=1007
    )
    return packet


def test_durable_advance_requires_matching_new_context():
    packet = advanced()
    assert progress.project(**packet)["advanced"]
    packet["row"]["next_context"]["policy_reference"] = ref("other")
    with pytest.raises(ValueError):
        progress.project(**packet)


def sampled():
    policy = digest("policy14")
    prior = digest("policy13")
    checkpoint = digest("checkpoint14")
    state = dict(
        schema="pear.successor_collection_state.v1",
        lineage_id="run",
        group_size=8,
        suite_targets=metrics.TARGETS,
        initial_checkpoint_sha256=checkpoint,
        policy_snapshot_sha256=policy,
        old_episode_gradient_or_rng_state_imported=False,
        inherited_sampler_history=dict(
            prior_episodes_reused=False, source_policy_snapshot_sha256=prior
        ),
        groups={},
    )
    return dict(
        state=state,
        step=14,
        lineage="run",
        checkpoint=checkpoint,
        policy=policy,
        prior_policy=prior,
    )


def add(packet, outcomes, suite="libero-pear-standard", selected=False):
    groups = packet["state"]["groups"]
    uid = f"run-policy000014-group{len(groups)}"
    common = dict(
        group_uid=uid,
        suite=suite,
        config_id="case",
        policy_snapshot_sha256=packet["policy"],
    )
    episodes = [
        dict(
            **common,
            episode_id=f"{uid}-draw{i}",
            sample_index=i,
            sampled_policy_episode=True,
            diagnostic_only=False,
            qualification_only=False,
            status="native_complete" if x is not None else "infrastructure_error",
            native_reward=x,
            native_close_completed=x is not None,
            images=["private-image"],
        )
        for i, x in enumerate(outcomes)
    ]
    graded = [x for x in outcomes if x is not None]
    group = dict(
        **common,
        status="complete",
        lineage_id="run",
        group_size=8,
        selected=selected,
        episodes=episodes,
        filter=dict(
            **common,
            infrastructure_ok=len(graded) == 8,
            usable=len(graded) == 8 and len(set(graded)) == 2,
            native_outcomes=graded,
            native_successes=sum(graded),
        ),
    )
    groups[uid] = group
    return group


def test_eligibility_is_distinct_from_success_and_selection():
    packet = sampled()
    add(packet, [1] * 8)
    add(packet, [0, 1] * 4)
    add(packet, [None] * 8)
    result = metrics.collection(**packet)["total"]
    assert (
        result["native_complete"],
        result["native_successes"],
        result["ungraded"],
    ) == (16, 12, 8)
    assert (
        result["usable"] == 1
        and result["admitted"] == 0
        and result["reward_entropy_bits"] == pytest.approx(0.811278, abs=1e-6)
    )
    assert result["within_group_variance"] == pytest.approx(0.125)
    assert result["policy_entropy_bits"] is None


def test_only_complete_fresh_56_plus_8_cohort_selected():
    packet = sampled()
    for suite, count in metrics.TARGETS.items():
        for _ in range(count):
            last = add(packet, [1, 0] * 4, suite=suite, selected=True)
    result = metrics.collection(**packet)
    assert result["total"]["admitted"] == 64
    assert result["total"]["native_complete"] == 512
    last["selected"] = False
    with pytest.raises(ValueError):
        metrics.collection(**packet)


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["episodes"][0].update(sampled_policy_episode=False),
        lambda r: r["episodes"][0].update(diagnostic_only=True),
        lambda r: r["episodes"][0].update(qualification_only=True),
        lambda r: r["episodes"][0].update(policy_snapshot_sha256="unknown"),
        lambda r: r["episodes"][0].update(native_close_completed=False),
        lambda r: r["episodes"][0].update(native_reward=None),
        lambda r: r["episodes"][0].update(sample_index=1),
        lambda r: r["episodes"][0].update(episode_id=r["episodes"][1]["episode_id"]),
        lambda r: r["episodes"].pop(),
        lambda r: r["filter"].update(native_successes=7),
        lambda r: r["filter"].update(usable=False),
        lambda r: r.update(selected=True),
    ],
)
def test_no_credit_for_wrong_draw_or_receipt(change):
    packet = sampled()
    change(add(packet, [0, 1] * 4))
    with pytest.raises(ValueError):
        metrics.collection(**packet)


def fixed(monkeypatch):
    members = [
        dict(
            config_id=str(i),
            task=f"task{i // 99}_{i % 99 % 10}",
            suite=evaluation.SUITES[i // 99],
            seed_namespace=f"fixed/{i}",
        )
        for i in range(297)
    ]
    split = dict(
        schema="pear.fixed.libero.v1",
        training_data=False,
        one_sample_per_reset=True,
        ungraded_as_failures=False,
        provisional_coverage_only_until_complete=True,
        members=members,
        excluded_prior_dispatches=["a", "b", "c"],
        reserved_from_training=[m["config_id"] for m in members] + ["a", "b", "c"],
        seed_namespace="fixed",
    )
    body = progress.enc(split)
    monkeypatch.setattr(evaluation, "SPLIT", progress.sha(body))
    tasks = {m["task"]: dict(graded=0, successes=0) for m in members}
    row = dict(
        schema="pear.fixed.libero.results.v1",
        split_sha256=evaluation.SPLIT,
        policy_snapshot_sha256=digest("policy14"),
        actual_optimizer_step=14,
        is_training_data=False,
        planned=297,
        observed=0,
        graded=0,
        successes=0,
        ungraded={},
        current=[],
        errors=[],
        tasks=tasks,
        complete=False,
        macro_sr=None,
    )
    return body, dict(step=14, policy=digest("policy14"), parallel=4, row=row)


def test_macro_requires_complete_evaluation(monkeypatch):
    split, inputs = fixed(monkeypatch)
    row = inputs["row"]
    row.update(
        observed=4, ungraded={"infra": 4}, errors=[[str(i), "err"] for i in [1, 2, 3]]
    )
    partial = evaluation.fixed_evaluation(split, **inputs)
    assert (
        partial["ungraded"] == 4
        and partial["pending"] == 293
        and partial["macro_sr"] is None
    )
    assert all(s["ungraded"] is None for s in partial["suites"])
    row.update(complete=True, macro_sr=0.5)
    with pytest.raises(ValueError):
        evaluation.fixed_evaluation(split, **inputs)
    row.update(graded=297, observed=297, successes=150, errors=[], ungraded={})
    for task, v in row["tasks"].items():
        successes = 10 if int(task[-1]) < 5 else 0
        v.update(graded=9 if task.endswith("9") else 10, successes=successes)
    assert evaluation.fixed_evaluation(split, **inputs)["macro_sr"] == 0.5
    row.update(macro_sr=150 / 297)
    with pytest.raises(ValueError):
        evaluation.fixed_evaluation(split, **inputs)


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(actual_optimizer_step=13),
        lambda r: r.update(is_training_data=True),
        lambda r: r.update(policy_snapshot_sha256=digest("wrong")),
        lambda r: r.update(graded=1),
        lambda r: r.update(split_sha256=digest("wrong")),
        lambda r: r.update(current=["1", "1"]),
        lambda r: r.update(macro_sr=0),
        lambda r: r.update(successes=1),
        lambda r: r["tasks"].pop("task0_1"),
    ],
)
def test_eval_never_mixes_policies_or_ungraded(monkeypatch, change):
    split, inputs = fixed(monkeypatch)
    with pytest.raises(ValueError):
        evaluation.fixed_evaluation(split + b" ", **inputs)
    change(inputs["row"])
    with pytest.raises(ValueError):
        evaluation.fixed_evaluation(split, **inputs)


def test_html_and_json_only_include_aggregates(monkeypatch, tmp_path, capsys):
    split, inputs = fixed(monkeypatch)
    packet = dict(ledger=advanced(), sampled=sampled(), evaluations=[inputs])
    add(packet["sampled"], [1, 0] * 4)
    file = tmp_path / "input.json"
    file.write_text(json.dumps(packet))
    split_file = tmp_path / "split.json"
    split_file.write_bytes(split)
    args = [str(file), "--fixed-split", str(split_file)]
    dashboard.main(args)
    html = capsys.readouterr().out
    assert "Optimizer update 15" in html and "Training draws from checkpoint 14" in html
    assert "Independent LIBERO evaluation" in html and "512 / 512" in html
    dashboard.main(args + ["--json"])
    output = capsys.readouterr().out
    assert json.loads(output)["training"]["advanced"]
    for private in (
        "private-image",
        "private-id",
        "<script",
        "group_uid",
        "task0_1",
        digest("policy14"),
    ):
        assert private not in html + output
    packet["sampled"]["checkpoint"] = packet["sampled"]["state"][
        "initial_checkpoint_sha256"
    ] = digest("changed")
    with pytest.raises(ValueError):
        dashboard.snapshot(**packet, split_bytes=split)
