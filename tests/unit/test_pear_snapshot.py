"""Check offline PEAR projections with synthetic journal, sampler and evaluation inputs."""

import base64
import csv
import io
import json
import re
from copy import deepcopy

import pytest

from reproductions.leact.tracking import pear_checkpoint_trends as trends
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
    uid = f"run-policy{packet['step']:06d}-group{len(groups)}"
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
            task=f"libero-pear-{evaluation.SUITES[i // 99].split('_')[1]}-task0{i % 99 % 10}",
            suite=evaluation.SUITES[i // 99],
            seed_namespace=f"fixed/{i}",
            scene_sha256=digest(f"scene{i}"),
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
        lambda r: r["tasks"].pop("libero-pear-goal-task01"),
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
        "fixed/1",
        digest("policy14"),
    ):
        assert private not in html + output
    packet["sampled"]["checkpoint"] = packet["sampled"]["state"][
        "initial_checkpoint_sha256"
    ] = digest("changed")
    with pytest.raises(ValueError):
        dashboard.snapshot(**packet, split_bytes=split)


def test_heldout_group_comparisons_and_downloads(monkeypatch):
    split, example = fixed(monkeypatch)
    inputs = []
    for step in (7, 8, 9):
        item = deepcopy(example)
        item["step"] = step
        item["policy"] = digest(str(step))
        row = item["row"]
        row.update(
            actual_optimizer_step=step,
            policy_snapshot_sha256=item["policy"],
            observed=297,
            graded=297,
            successes=297 if step == 9 else 0,
            macro_sr=1.0 if step == 9 else 0.0,
            complete=True,
        )
        for key, v in row["tasks"].items():
            n = 9 if key.endswith("9") else 10
            v.update(graded=n, successes=n if step == 9 else 0)
        inputs.append(item)
    data = dashboard.snapshot(split_bytes=split, evaluations=inputs[::-1])
    html = dashboard.render(data)
    for anchor in ("cp7-trends", "cp7-heldout"):
        assert f'id="{anchor}"' in html and f'href="#{anchor}"' in html
    assert "All 30 held-out tasks" in html and "CP9 Held-out 100.00%" in html
    assert 'download="pear-cp7-cp8-cp9-heldout-task.csv"' in html
    raw = base64.b64decode(re.findall('href="data:text/csv;base64,([^"]+)"', html)[-1])
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    assert len(rows) == 90 and len({r["task"] for r in rows}) == 30
    assert len(trends.comparisons(data["evaluations"], "suites")) == 9
    for step in (7, 8, 9):
        expected = [r for r in rows if r["checkpoint"] == str(step)]
        assert len(expected) == 30 and sum(int(r["graded"]) for r in expected) == 297
        if step == 9:
            assert all(
                float(r["change_vs_cp7_pp"]) == float(r["change_vs_cp8_pp"]) == 100
                for r in expected
            )
    # No complete-population delta from partial task coverage.
    inputs[-1]["row"].update(
        complete=False, macro_sr=None, observed=296, graded=296, successes=296
    )
    inputs[-1]["row"]["tasks"]["libero-pear-goal-task00"].update(graded=9, successes=9)
    partial = dashboard.snapshot(split_bytes=split, evaluations=inputs)
    assert partial["trends"][-1]["heldout_macro"] is None
    row = next(
        r
        for r in trends.comparisons(partial["evaluations"], "tasks")
        if r["provisional"]
    )
    assert row["changes"] == {7: None, 8: None}


def test_equal_task_rate_requires_all_tasks_and_full_costs():
    record = sampled()
    for i, task in enumerate(sorted(trends.TASKS)):
        group = add(record, [1, 0] * 4 if i == 0 else [0] * 8)
        group["first_observed_unix"] = 1000
        for item in [group, group["filter"], *group["episodes"]]:
            item.update(config_id=task + "-trial1", generated_tokens=100)
    extra = add(record, [1, 0] * 4)
    extra["first_observed_unix"] = 4600
    for item in [extra, extra["filter"], *extra["episodes"]]:
        item.update(config_id=sorted(trends.TASKS)[0] + "-trial2", generated_tokens=100)
    point = dashboard.snapshot(sampled=record)["trends"][0]
    assert point["training_sr"] == pytest.approx(8 / 248)
    assert point["equal_task_sr"] == pytest.approx(0.5 / 30)
    assert point["usable_per_hour"] == 1
    assert point["generated_tokens"] == 24800
    assert point["usable_per_million"] == pytest.approx(2e6 / 24800)
    del extra["episodes"][0]["generated_tokens"]
    del record["state"]["groups"][group["group_uid"]]
    point = dashboard.snapshot(sampled=record)["trends"][0]
    assert point["equal_task_sr"] is None and point["usable_per_million"] is None


def test_history_requires_the_original_chain_and_matching_policy(monkeypatch):
    current = sampled()
    previous = sampled()
    previous.update(
        step=13,
        policy=digest("policy13"),
        checkpoint=digest("checkpoint13"),
        prior_policy=digest("policy12"),
    )
    previous["state"].update(
        policy_snapshot_sha256=previous["policy"],
        initial_checkpoint_sha256=previous["checkpoint"],
    )
    previous["state"]["inherited_sampler_history"]["source_policy_snapshot_sha256"] = (
        previous["prior_policy"]
    )
    add(previous, [1] * 8)
    values = dashboard.snapshot(sampled=current, history=[previous])
    assert [x["checkpoint"] for x in values["trends"]] == [13, 14]
    with pytest.raises(ValueError):
        dashboard.snapshot(sampled=current, history=[previous, previous])
    split, inputs = fixed(monkeypatch)
    inputs["policy"] = inputs["row"]["policy_snapshot_sha256"] = digest("other")
    with pytest.raises(ValueError, match="evaluation policy"):
        dashboard.snapshot(sampled=current, evaluations=[inputs], split_bytes=split)


@pytest.mark.parametrize(
    "change", ["alias", "name", "draw", "dispatch", "ancestry", "catalogue"]
)
def test_prospective_exclusion_blocks_reset_and_scene_aliases(monkeypatch, change):
    from reproductions.leact.tracking.pear_checkpoint_ingestion import (
        check_reservations,
    )

    split, _ = fixed(monkeypatch)
    keys = [
        *json.loads(split)["reserved_from_training"],
        *(f"new{i}" for i in range(1712)),
    ]
    configs = {
        k: dict(scene_sha256=digest(f"scene{k}"), suite="libero-pear-standard")
        for k in keys
    }
    group = dict(
        group_uid="gid",
        config_id="new0",
        policy_snapshot_sha256=digest("current"),
        **configs["new0"],
    )
    draw = group.copy()
    group["episodes"] = [draw]
    params = dict(
        groups={"gid": group},
        dispatches={"new0": 2},
        history=dict(
            inventory_binding_sha256=digest("inventory"), reset_dispatches={"new0": 1}
        ),
        inventory_sha256=digest("inventory"),
    )
    check_reservations(split, configs, **params)
    if change == "alias":
        group["scene_sha256"] = draw["scene_sha256"] = configs["new0"][
            "scene_sha256"
        ] = configs["a"]["scene_sha256"]
    elif change == "name":
        group["config_id"] = "a"
    elif change == "draw":
        draw["policy_snapshot_sha256"] = digest("other")
    elif change == "dispatch":
        params["dispatches"]["new0"] = 1
    elif change == "ancestry":
        params["inventory_sha256"] = digest("new")
    else:
        configs["1"]["scene_sha256"] = digest("elsewhere")
    with pytest.raises(ValueError):
        check_reservations(split, configs, **params)


def membership_example():
    packet = sampled()
    roster = []
    for suite, count in metrics.TARGETS.items():
        for _ in range(count):
            row = add(packet, [0, 1] * 4, suite=suite, selected=True)
            roster.append(dict(group_uid=row["group_uid"]))
    add(packet, [0] * 8)
    packet["cohort"] = dict(
        policy_snapshot_sha256=packet["policy"],
        groups=roster[::-1],
        episodes=[dict(reference=i) for i in range(512)],
    )
    return packet


def test_membership_uses_group_ids_only():
    packet = membership_example()
    original = deepcopy(packet)
    assert metrics.cohort_membership(**packet) is None
    with pytest.raises(ValueError):
        metrics.cohort_membership(**packet, preview=1)
    assert metrics.cohort_membership(**packet, preview=True) == dict(
        sampled_checkpoint=14, closed_groups=65, selected_groups=64, cohort_entries=512
    )
    assert packet == original


@pytest.mark.parametrize(
    "change",
    [
        lambda c, g: c.update(policy_snapshot_sha256="another"),
        lambda c, g: c["groups"].pop(),
        lambda c, g: c["groups"].append(c["groups"][0]),
        lambda c, g: c["groups"][0].update(c["groups"][1]),
        lambda c, g: c["groups"][0].update(group_uid=next(reversed(g))),
        lambda c, g: c["groups"][0].update(group_uid="foreign"),
        lambda c, g: c["groups"][0].pop("group_uid"),
        lambda c, g: c["episodes"].pop(),
        lambda c, g: c.update(episodes="x" * 512),
        lambda c, g: g[next(reversed(g))].update(status="inflight"),
        lambda c, g: g[next(iter(g))].update(selected=False),
        lambda c, g: g[next(iter(g))]["episodes"][0].update(
            episode_id=g[next(reversed(g))]["episodes"][0]["episode_id"]
        ),
    ],
)
def test_membership_rejects_changes(change):
    packet = membership_example()
    change(packet["cohort"], packet["state"]["groups"])
    with pytest.raises(ValueError):
        metrics.cohort_membership(**packet, preview=True)


def status_pair(phase=5):
    packet = ledger(phase)
    status = {
        "journal": "journal",
        "key": "request",
        "target": 15,
        "latest_verified_release": 14,
        "phase": progress.PHASES[phase],
        "batches": 16 if phase else 0,
        "backwards": 512 if phase else 0,
        "adam": int(phase >= 5),
    }
    return dict(
        before=status, after=deepcopy(status), ledger=packet, expected_journal="journal"
    )


@pytest.mark.parametrize("phase", range(8))
def test_compare_status_returns_only_the_existing_projection(phase):
    packet = status_pair(phase)
    original = deepcopy(packet)
    assert progress.compare_status(**packet) is None
    result = progress.compare_status(**packet, preview=True)
    assert result == progress.project(**packet["ledger"])
    assert "key" not in result and "journal" not in result
    assert packet == original


def test_compare_status_is_disabled_until_requested():
    assert (
        progress.compare_status(None, None, ledger=None, expected_journal=None) is None
    )
    with pytest.raises(ValueError, match="literal preview"):
        progress.compare_status(**status_pair(), preview=1)


@pytest.mark.parametrize("which", [("before",), ("after",), ("before", "after")])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("journal", "different"),
        ("key", "other"),
        ("target", 16),
        ("latest_verified_release", 13),
        ("phase", "checkpoint"),
        ("batches", 15),
        ("backwards", 480),
        ("adam", 0),
        ("target", 15.0),
        ("latest_verified_release", 14.0),
        ("batches", 16.0),
        ("backwards", 512.0),
        ("adam", True),
        ("extra", False),
    ],
)
def test_compare_status_rejects_drift_and_joint_errors(which, field, value):
    packet = status_pair()
    for name in which:
        packet[name][field] = value
    with pytest.raises(ValueError, match="status differs"):
        progress.compare_status(**packet, preview=True)


@pytest.mark.parametrize("journal", [None, True, "", " ", "other"])
def test_compare_status_needs_an_independent_journal(journal):
    packet = status_pair()
    packet["expected_journal"] = journal
    with pytest.raises(ValueError, match="journal"):
        progress.compare_status(**packet, preview=True)


def test_compare_status_checks_partial_progress_and_the_previous_acknowledgments():
    packet = status_pair(1)
    current = packet["ledger"]["row"]
    update = current["successor_update"]
    update.update(batch_acks=2, ack_sha256s=update["ack_sha256s"][:2])
    for name in ("before", "after"):
        packet[name].update(batches=2, backwards=64)
    assert progress.compare_status(**packet, preview=True)["backwards"] == 64
    previous = deepcopy(current)
    previous["successor_update"]["ack_sha256s"].reverse()
    packet["ledger"]["previous"] = previous
    with pytest.raises(ValueError, match="regressed or replaced"):
        progress.compare_status(**packet, preview=True)


def test_compare_status_requires_literal_phase_names():
    class Label(str):
        pass

    packet = status_pair()
    label = Label(packet["before"]["phase"])
    packet["before"]["phase"] = packet["after"]["phase"] = label
    packet["ledger"]["row"]["successor_update"]["phase"] = label
    with pytest.raises(ValueError, match="phase"):
        progress.compare_status(**packet, preview=True)


def window_ledger(phase=1, batches=13, *, step=16):
    packet = ledger(phase)
    row, parent, bindings = packet["row"], packet["parent"], packet["bindings"]
    prior = step - 1
    context = dict(
        incoming_step=prior,
        checkpoint_reference=ref(f"checkpoint{prior}"),
        policy_reference=ref(f"policy{prior}"),
    )
    parent.update(history=[prior - 1, prior])
    parent["parent"].update(current_update_id="next-update", context=context)
    bindings.update(UID="next-update", EXPECTED_PARENT=deepcopy(parent["parent"]))
    packet.update(step=step, now=1200)
    row.update(
        observed_unix=1100, history=progress.sha(progress.enc(parent["history"]))
    )
    row["journal"]["context"] = deepcopy(context)
    row["successor_update"].update(
        step=step,
        update_id=bindings["UID"],
        effect_id=progress.sha(
            progress.enc(dict(update_id=bindings["UID"], stage="gradient"))
        ),
        batch_acks=batches,
        ack_sha256s=[digest(str(index)) for index in range(batches)],
    )
    return packet


def test_service_window_is_opt_in():
    assert progress.service_window(ledger=None, expires_at=None) is None
    with pytest.raises(ValueError, match="preview"):
        progress.service_window(ledger=None, expires_at=None, preview=1)


@pytest.mark.parametrize("phase", range(8))
@pytest.mark.parametrize("batches", [0, 1, 11, 12, 13, 14, 15, 16, 17, 32])
@pytest.mark.parametrize("step", [16, 17])
def test_service_window_phase_order_and_batch_bounds(phase, batches, step):
    packet = window_ledger(phase, batches, step=step)
    original = deepcopy(packet)
    if (phase == 1 and 13 <= batches <= 16) or (2 <= phase <= 6 and batches == 16):
        report = progress.service_window(
            ledger=packet, step=step, expires_at=1300, preview=True
        )
        assert report == progress.project(**packet)
        assert report["backwards"] == 32 * batches
    else:
        with pytest.raises(ValueError, match="progress counts|service window"):
            progress.service_window(
                ledger=packet, step=step, expires_at=1300, preview=True
            )
    assert packet == original


@pytest.mark.parametrize(
    "age, cutoff, valid",
    [
        (0, 1200.1, True),
        (180, 1201, True),
        (180.1, 1300, False),
        (-1, 1300, False),
        (0, 1200, False),
        (1, 1199, False),
        (0, True, False),
        (0, "1300", False),
        (0, float("inf"), False),
        (0, float("nan"), False),
    ],
)
@pytest.mark.parametrize("step", [16, 17])
def test_service_window_freshness_and_expiration_are_independent(
    age, cutoff, valid, step
):
    packet = window_ledger(step=step)
    packet["row"]["observed_unix"] = packet["now"] - age
    if valid:
        assert progress.service_window(
            ledger=packet, step=step, expires_at=cutoff, preview=True
        )
    else:
        with pytest.raises(ValueError, match="attempt or ledger|expired window"):
            progress.service_window(
                ledger=packet, step=step, expires_at=cutoff, preview=True
            )


@pytest.mark.parametrize(
    "field",
    [
        "attempt_id",
        "effect_id",
        "update_id",
        "settings_sha256",
        "key",
        "request_plan_reference",
        "gradient_request_reference",
        "dispatch_reference",
        "incoming",
        "layout",
        "loss",
        "cohort",
        "generated_tokens",
        "step",
    ],
)
@pytest.mark.parametrize("step", [16, 17])
def test_service_window_binds_the_original_attempt(field, step):
    packet = window_ledger(step=step)
    packet["row"]["successor_update"][field] = "other"
    with pytest.raises(ValueError, match="attempt or ledger"):
        progress.service_window(ledger=packet, step=step, expires_at=1300, preview=True)


@pytest.mark.parametrize(
    "change",
    [
        lambda row: row.update(errors=["error"]),
        lambda row: row["journal"]["context"].update(incoming_step=14),
        lambda row: row["successor_update"].update(phase="checkpoint"),
        lambda row: row.update(read_only=False),
        lambda row: row["journal"]["stages"]["serving"].update(status="running"),
        lambda row: row["successor_update"].update(batch_acks=14),
        lambda row: row["successor_update"]["ack_sha256s"].pop(),
    ],
)
@pytest.mark.parametrize("step", [16, 17])
def test_service_window_rejects_inconsistent_evidence(change, step):
    packet = window_ledger(step=step)
    change(packet["row"])
    with pytest.raises(ValueError, match="attempt|service window|progress counts"):
        progress.service_window(ledger=packet, step=step, expires_at=1300, preview=True)


@pytest.mark.parametrize("bad", [{}, digest("1"), "z" * 64, "short"])
@pytest.mark.parametrize("step", [16, 17])
def test_service_window_rejects_invalid_batch_acknowledgements(bad, step):
    packet = window_ledger(step=step)
    packet["row"]["successor_update"]["ack_sha256s"][0] = bad
    with pytest.raises(ValueError, match="progress counts|acknowledgements"):
        progress.service_window(ledger=packet, step=step, expires_at=1300, preview=True)


@pytest.mark.parametrize("step", [16, 17])
def test_service_window_preserves_prior_acknowledgements(step):
    packet = window_ledger(batches=15, step=step)
    packet["previous"] = window_ledger(batches=13, step=step)["row"]
    assert progress.service_window(
        ledger=packet, step=step, expires_at=1300, preview=True
    )
    packet["previous"]["successor_update"]["ack_sha256s"][0] = digest("replaced")
    with pytest.raises(ValueError, match="regressed"):
        progress.service_window(ledger=packet, step=step, expires_at=1300, preview=True)


def test_service_window_requires_the_selected_step():
    base = window_ledger()
    assert progress.service_window(
        ledger=base, expires_at=1300, preview=True
    ) == progress.project(**base)
    packet = window_ledger(step=17)
    assert progress.project(**packet)["step"] == 17
    with pytest.raises(ValueError, match="step 16 service window"):
        progress.service_window(ledger=packet, expires_at=1300, preview=True)
    with pytest.raises(ValueError, match="step 17 service window"):
        progress.service_window(ledger=base, step=17, expires_at=1300, preview=True)


@pytest.mark.parametrize("step", [15, 18, 16.0, 17.0, True, "17", None])
def test_service_window_rejects_invalid_steps(step):
    with pytest.raises(ValueError, match="expected service step"):
        progress.service_window(
            ledger=window_ledger(), step=step, expires_at=1300, preview=True
        )


def test_service_window_rejects_an_otherwise_valid_step_15():
    packet = ledger(1)
    assert progress.project(**packet)["batches"] == 16
    with pytest.raises(ValueError, match="service window"):
        progress.service_window(ledger=packet, expires_at=1300, preview=True)


def test_service_window_rejects_an_unknown_phase():
    packet = window_ledger()
    packet["row"]["successor_update"]["phase"] = "unknown"
    with pytest.raises(ValueError, match="service window"):
        progress.service_window(ledger=packet, expires_at=1300, preview=True)


def metadata_capture(path="run/log/state/state.json", size=2):
    body = b"{}"[:size].ljust(size)
    record = dict(path=path, body=body, regular=True, symlink_free=True, stable=True)
    expected = dict(path=path, bytes=size, sha256=progress.sha(body))
    return dict(records=[record], journal_root="run/log", expected=[expected])


def test_journal_read_sizes_are_opt_in_and_return_only_counts():
    packet = metadata_capture()
    saved = deepcopy(packet)
    assert progress.journal_read_sizes(None, journal_root=None, expected=None) is None
    with pytest.raises(ValueError, match="preview"):
        progress.journal_read_sizes(**packet, preview=1)
    assert progress.journal_read_sizes(**packet, preview=True) == {
        "reads": 1,
        "bytes": 2,
    }
    assert packet == saved


@pytest.mark.parametrize(
    "path,mib",
    [
        ("run/log/state/state.json", 4),
        ("run/log/state/events/00000000.json", 4),
        ("run/log/state/events/99999999.json", 4),
        ("run/log/state/events/0000031.json", 2),
        ("run/log/state/events/100000000.json", 2),
        ("run/log/state/events/1234567a.json", 2),
        ("run/log/state/events/1234567\u0668.json", 2),
        ("run/log/state/events/archive/00000010.json", 2),
        ("run/log/queue/state.json", 2),
        ("run/logs/state/state.json", 2),
        ("state/state.json", 2),
        ("other.json", 2),
    ],
)
def test_journal_read_sizes_enforce_exact_boundaries(path, mib):
    size = mib << 20
    packet = metadata_capture(path, size)
    assert progress.journal_read_sizes(**packet, preview=True)["bytes"] == size
    oversized = metadata_capture(path, size + 1)
    oversized["expected"][0]["limit"] = 8 << 20
    with pytest.raises(ValueError, match="metadata size"):
        progress.journal_read_sizes(**oversized, preview=True)


@pytest.mark.parametrize(
    "path",
    [
        "/run/log/state/state.json",
        "run/log/state/events/12345678Xjson",
        "run/log/state/state.JSON",
        "run/./log/state/state.json",
        "run/log/state/../state/state.json",
        "run//log/state/state.json",
        "run/log/state/.json",
        "run/log/state/state.json\n",
        r"run\log\state\state.json",
        None,
    ],
)
def test_journal_read_sizes_reject_invalid_paths_before_size(path):
    packet = metadata_capture(path, (4 << 20) + 1)
    with pytest.raises(ValueError, match="metadata path"):
        progress.journal_read_sizes(**packet, preview=True)


def test_journal_read_sizes_bind_the_root_independently():
    packet = metadata_capture(size=(2 << 20) + 1)
    assert progress.journal_read_sizes(**packet, preview=True)["reads"] == 1
    packet["journal_root"] = "another"
    with pytest.raises(ValueError, match="metadata size"):
        progress.journal_read_sizes(**packet, preview=True)
    packet["journal_root"] = "run/../log"
    with pytest.raises(ValueError, match="journal root"):
        progress.journal_read_sizes(**packet, preview=True)


@pytest.mark.parametrize("flag", ["regular", "symlink_free", "stable"])
@pytest.mark.parametrize("value", [False, 1, None])
def test_journal_read_sizes_require_capture_evidence(flag, value):
    packet = metadata_capture()
    packet["records"][0][flag] = value
    with pytest.raises(ValueError, match="unsafe metadata"):
        progress.journal_read_sizes(**packet, preview=True)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("path", "another.json", "metadata path"),
        ("bytes", 3, "reference mismatch"),
        ("bytes", 2.0, "reference mismatch"),
        ("sha256", digest("[]"), "reference mismatch"),
        ("sha256", None, "reference mismatch"),
        ("limit", 1, "metadata size"),
        ("limit", True, "metadata size"),
        ("limit", 2.0, "metadata size"),
        ("limit", -1, "metadata size"),
        ("override", 3, "invalid metadata record"),
    ],
)
def test_journal_read_sizes_check_independent_references(field, value, error):
    packet = metadata_capture()
    packet["expected"][0][field] = value
    with pytest.raises(ValueError, match=error):
        progress.journal_read_sizes(**packet, preview=True)


def test_journal_read_sizes_check_contents_order_and_count():
    packet = metadata_capture()
    event = metadata_capture("run/log/state/events/00000001.json")
    for key in ("records", "expected"):
        packet[key].extend(event[key])
    packet["expected"][0]["limit"] = 2
    assert progress.journal_read_sizes(**packet, preview=True)["reads"] == 2
    packet["records"].reverse()
    with pytest.raises(ValueError, match="metadata path"):
        progress.journal_read_sizes(**packet, preview=True)
    packet["records"].reverse()
    packet["records"][1]["body"] = b"[]"
    with pytest.raises(ValueError, match="reference mismatch"):
        progress.journal_read_sizes(**packet, preview=True)
    packet["expected"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        progress.journal_read_sizes(**packet, preview=True)


@pytest.mark.parametrize("size,count", [(2, 512), (4 << 20, 12)])
def test_journal_read_sizes_charge_every_read(size, count):
    packet = metadata_capture(size=size)
    for key in ("records", "expected"):
        packet[key] *= count
    assert progress.journal_read_sizes(**packet, preview=True) == {
        "reads": count,
        "bytes": size * count,
    }
    extra = metadata_capture(size=1)
    for key in ("records", "expected"):
        packet[key].extend(extra[key])
    with pytest.raises(ValueError, match="excessive|size"):
        progress.journal_read_sizes(**packet, preview=True)


def test_journal_read_sizes_reject_empty_and_nonbyte_inputs():
    packet = metadata_capture(size=0)
    with pytest.raises(ValueError, match="metadata size"):
        progress.journal_read_sizes(**packet, preview=True)
    packet["records"][0]["body"] = "{}"
    with pytest.raises(ValueError, match="metadata size"):
        progress.journal_read_sizes(**packet, preview=True)
    with pytest.raises(ValueError, match="incomplete"):
        progress.journal_read_sizes([], expected=[], journal_root="log", preview=True)


def test_journal_read_sizes_leave_collection_spec_limit_unchanged():
    packet = advanced()
    spec = packet["row"]["collection_spec"]
    raw = base64.b64decode(spec["base64"])
    for size in (2 << 20, (2 << 20) + 1):
        data = raw.ljust(size)
        spec["base64"] = base64.b64encode(data).decode()
        spec["reference"].update(bytes=size, sha256=progress.sha(data))
        if size == 2 << 20:
            assert progress.project(**packet)["advanced"]
        else:
            with pytest.raises(ValueError, match="unrelated source spec"):
                progress.project(**packet)


def activity_example():
    packet = sampled()
    add(packet, [0, 1] * 4)
    add(packet, [1] * 8)
    add(packet, [0] * 8, suite="procedural_reasoning")
    group = add(packet, [0] * 8)
    group["status"] = "inflight"
    del group["episodes"], group["filter"]
    ids = dict(
        suite=group["suite"], owner="oak", child="pine", attempt="spring", capacity=24
    )
    packet["expected"] = dict(ids, workers=["left", "right"], group_limit=3)
    packet["observation"] = dict(
        ids,
        read_only=True,
        stopped=False,
        training_actions=0,
        step=packet["step"],
        policy=packet["policy"],
        workers={"left": 11, "right": 9},
        released_episodes=19,
        release_rejections=2,
        verified=2,
        assigned=3,
        running=1,
        occupied=5,
        free=19,
    )
    return packet


def test_collection_activity_keeps_partial_draws_out_of_graded_totals():
    packet = activity_example()
    before = deepcopy(packet)
    assert metrics.collection_activity(**packet) is None
    with pytest.raises(ValueError):
        metrics.collection_activity(**packet, preview=1)
    result = metrics.collection_activity(**packet, preview=True)
    assert result == dict(
        closed_groups=2,
        active_groups=1,
        group_limit=3,
        native_complete=16,
        native_successes=12,
        usable=1,
        worker_episodes=20,
        released_episodes=19,
        release_rejections=2,
    )
    assert packet == before
    # A free slot cannot turn a partial group into another complete group.
    packet["observation"].update(
        released_episodes=20, release_rejections=3, occupied=4, free=20
    )
    assert metrics.collection_activity(**packet, preview=True) == dict(
        result, released_episodes=20, release_rejections=3
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("owner", "stale"),
        ("child", "stale"),
        ("attempt", "other"),
        ("read_only", 1),
        ("training_actions", False),
        ("training_actions", 1),
        ("stopped", True),
        ("policy", digest("earlier")),
        ("step", 13),
        ("suite", "procedural_reasoning"),
        ("workers", {"left": 11, "other": 9}),
        ("workers", {"left": True, "right": 9}),
        ("occupied", -1),
        ("free", 20),
        ("capacity", 25),
        ("verified", 1),
        ("assigned", 2),
        ("running", 0),
        ("running", True),
        ("release_rejections", -1),
        ("released_episodes", 19.0),
    ],
)
def test_collection_activity_rejects_changed_observation(field, value):
    packet = activity_example()
    packet["observation"][field] = value
    with pytest.raises(ValueError):
        metrics.collection_activity(**packet, preview=True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("group_uid", "other"),
        ("lineage_id", "other"),
        ("group_size", 8.0),
        ("group_size", 4),
        ("policy_snapshot_sha256", digest("stale")),
        ("suite", "unbound"),
    ],
)
def test_collection_activity_checks_unfinished_groups(field, value):
    packet = activity_example()
    groups = packet["state"]["groups"]
    groups[next(reversed(groups))][field] = value
    with pytest.raises(ValueError):
        metrics.collection_activity(**packet, preview=True)


def test_collection_activity_checks_capacity_even_when_some_slots_are_free():
    packet = activity_example()
    for _ in range(3):
        group = add(packet, [0] * 8)
        group["status"] = "inflight"
    packet["observation"].update(running=4, assigned=6)
    with pytest.raises(ValueError, match="group counters"):
        metrics.collection_activity(**packet, preview=True)
    packet["expected"]["group_limit"] = 4
    with pytest.raises(ValueError, match="group limit"):
        metrics.collection_activity(**packet, preview=True)


def unfinished_draws():
    return [
        None,
        dict(opened=False),
        dict(opened=True, released=False, rejected=False, row=None),
        dict(opened=True, released=False, rejected=True, row=None),
        dict(opened=True, released=False, rejected=False, row=dict(native_reward=1)),
        dict(opened=True, released=True, rejected=False, row=dict(native_reward=0)),
        dict(opened=True, released=True, rejected=False, row=dict(native_reward=1)),
        dict(opened=True, released=True, rejected=False, row=dict(native_reward=None)),
    ]


def test_unfinished_draw_status_is_optional_and_preserves_order():
    draws = unfinished_draws()
    saved = deepcopy(draws)
    assert metrics.unfinished_draw_status(None) is None
    with pytest.raises(ValueError, match="preview"):
        metrics.unfinished_draw_status(draws, preview=1)
    labels = (
        "unopened",
        "unopened",
        "pending",
        "reject",
        "w/o release",
        "0",
        "1",
        "None",
    )
    assert metrics.unfinished_draw_status(draws, preview=True) == labels
    assert (
        metrics.unfinished_draw_status(tuple(draws[::-1]), preview=True) == labels[::-1]
    )
    assert draws == saved


@pytest.mark.parametrize(
    "opened, released, rejected, expected",
    [
        (False, True, True, "unopened"),
        (True, False, True, "reject"),
        (True, False, False, "w/o release"),
        (True, True, True, "1.0"),
    ],
)
def test_unfinished_draw_status_only_shows_a_released_reward(
    opened, released, rejected, expected
):
    draws = unfinished_draws()
    draws[0] = dict(
        opened=opened, released=released, rejected=rejected, row=dict(native_reward=1.0)
    )
    assert metrics.unfinished_draw_status(draws, preview=True)[0] == expected


@pytest.mark.parametrize("field", ["opened", "released", "rejected", "row"])
def test_unfinished_draw_status_requires_explicit_evidence(field):
    draws = unfinished_draws()
    del draws[4][field]
    with pytest.raises(ValueError):
        metrics.unfinished_draw_status(draws, preview=True)


@pytest.mark.parametrize(
    "bad",
    [
        {"opened": 1},
        {"released": 0},
        {"rejected": None},
        {"row": []},
        {"row": {"other": 0}},
        {"row": {"native_reward": True}},
        {"row": {"native_reward": 0.5}},
        {"row": {"native_reward": float("nan")}},
    ],
)
def test_unfinished_draw_status_rejects_malformed_observations(bad):
    draws = unfinished_draws()
    draws[6].update(bad)
    with pytest.raises(ValueError):
        metrics.unfinished_draw_status(draws, preview=True)


@pytest.mark.parametrize("count", [0, 7, 9])
def test_unfinished_draw_status_needs_the_entire_group(count):
    with pytest.raises(ValueError, match="eight"):
        metrics.unfinished_draw_status([None] * count, preview=True)
