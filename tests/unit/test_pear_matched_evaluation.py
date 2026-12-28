"""Synthetic evidence for the optional matched-evaluation report."""

import base64
import gzip
import json
from collections import Counter
from hashlib import sha256

import pytest

from reproductions.leact.tracking import pear_fixed_evaluation as fixed
from reproductions.leact.tracking import pear_matched_evaluation as audit
from reproductions.leact.tracking import pear_snapshot as dashboard


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(data):
    return sha256(data).hexdigest()


def evidence(monkeypatch, phase="complete", *, step=10, fault=None):
    roster = [
        dict(
            config_id=str(i),
            scene_sha256=digest(str(i).encode()),
            seed_namespace=f"example/{i}",
            suite=fixed.SUITES[i // 99],
            task=f"task-{i // 99}-{i % 99 % 10}",
        )
        for i in range(297)
    ]
    excluded = ["reserved-a", "reserved-b", "reserved-c"]
    split = encoded(
        dict(
            schema="pear.fixed.libero.v1",
            training_data=False,
            one_sample_per_reset=True,
            ungraded_as_failures=False,
            provisional_coverage_only_until_complete=True,
            members=roster,
            excluded_prior_dispatches=excluded,
            seed_namespace="example",
            reserved_from_training=[item["config_id"] for item in roster] + excluded,
        )
    )
    monkeypatch.setattr(fixed, "SPLIT", digest(split))
    policy = digest(f"policy-{step}".encode())
    records = {}
    expected = dict(source=digest(b"observer"))
    panel = dict(
        released=dict(step=step, policy_sha256=policy, scope="GSPO"),
        expected=expected,
        records=records,
        now=105,
    )

    def store(name, value):
        raw = encoded(value)
        if fault == "duplicate key" and name == "status":
            raw = b'{"observed":105,' + raw[1:]
        if fault == "nonfinite" and name == "status":
            raw = b'{"other":1e999,' + raw[1:]
        records[name] = raw.decode()
        return dict(sha256=digest(raw), bytes=len(raw))

    manifest = dict(id="private-job")
    owner = dict(keeper_pid=34, birth=1000)
    plan = dict(
        manifest=manifest,
        owner=owner,
        host="private-peer",
        deadline=110,
        max_launches=2 if fault == "retry" else 1,
        training=fault == "training",
        step=step,
        split=fixed.SPLIT,
    )
    expected["plan"] = store("plan", plan)
    review = expected["plan"]["sha256"]
    expected["intent"] = store(
        "intent",
        dict(review=review, retry=False, issued=106 if fault == "time" else 90),
    )
    expected["activation"] = store("activation", dict(active=True))
    n = 0 if phase == "waiting" else 2 if phase in ("running", "stopped") else 297
    tasks = {item["task"]: dict(graded=0, successes=0) for item in roster}
    rows = []
    for i, member in enumerate(roster[:n]):
        won = int(member["task"].endswith("-9"))
        t = tasks[member["task"]]
        t["graded"] += 1
        t["successes"] += won
        rows.append(
            dict(
                episode_id=f"private-episode-{i}",
                config_id=member["config_id"],
                reward=won,
                tokens=i + 1,
                evidence=digest(f"proof-{i}".encode()),
            )
        )
    done = n == 297
    errors = phase == "stopped"
    row = dict(
        schema="pear.fixed.libero.results.v1",
        split_sha256=fixed.SPLIT,
        policy_snapshot_sha256=policy,
        actual_optimizer_step=step,
        planned=297,
        is_training_data=False,
        observed=n + int(errors),
        graded=n,
        successes=sum(v["reward"] for v in rows),
        generated_tokens=sum(v["tokens"] for v in rows),
        observed_unix=104,
        tasks=tasks,
        macro_sr=0.1 if done else None,
        complete=done,
        current=["3"] if phase == "running" else [],
        stop=errors,
        ungraded={"infrastructure": 1} if errors else {},
        errors=[["2", "private-error"]] if errors else [],
    )
    summary_ref = dict(sha256=digest(encoded(row) + b"\n"))
    host = dict(
        identity="other" if fault == "identity" else plan["host"],
        desired=True,
        recorded=True,
        observed=105,
        review=review,
        packed=True,
        replicas=4,
        keeper=dict(
            keeper_pid=18 if fault == "keeper" else 34,
            job_id=manifest["id"],
            error=None,
        ),
        active=dict(phase="complete" if done else "running", summary=summary_ref),
        summary=row if done else None,
        progress=row if n and not done else None,
        fault="private-error" if fault == "host fault" else None,
    )
    state = dict(
        step=step,
        policy=policy,
        split=fixed.SPLIT,
        review=review,
        observed=105,
        complete=phase in ("complete", "checking") or fault == "premature",
        check="pending" if phase == "checking" else None,
        graded=n,
        successes=row["successes"],
        ungraded=row["ungraded"],
        evidence=store("status", host),
        errors=[],
    )
    if phase in ("complete", "checking"):
        if fault == "reorder":
            rows[0], rows[1] = rows[1], rows[0]
        if fault == "repeated episode":
            rows[0]["episode_id"] = rows[1]["episode_id"]
        if fault == "binary":
            rows[0]["reward"] = False
        if fault == "evidence":
            rows[0]["evidence"] = "invalid"
        if fault == "missing row":
            rows.pop()
        if fault == "zero tokens":
            rows[0]["tokens"] = 0
            rows[1]["tokens"] += 1
        if fault == "token total":
            rows[0]["tokens"] += 1
        if fault == "different task":
            rows[0]["reward"], rows[9]["reward"] = 1, 0
        checksum = digest(encoded(rows))
        ledger = dict(
            step=step,
            policy=policy,
            split=fixed.SPLIT,
            graded=297,
            rows=rows,
            checksum=checksum,
            successes=row["successes"],
            macro_sr=0.8 if fault == "task mean" else 0.1,
        )
        request = dict(
            step=step,
            split=fixed.SPLIT,
            review=review,
            identity=plan["host"],
            birth=7 if fault == "birth" else owner["birth"],
            keeper=owner["keeper_pid"],
            manifest=manifest,
            summary=digest(b"other") if fault == "summary" else digest(encoded(row)),
        )
        data = encoded(ledger)
        if fault == "oversized":
            data += b" " * (512 << 10)
        if fault == "duplicate rows":
            data = b'{"rows":[],' + data[1:]
        compressed = gzip.compress(data)
        if fault == "truncated":
            compressed = compressed[:-1]
        if fault == "trailing":
            compressed += gzip.compress(b"extra")
        peer = dict(
            audit_request=request,
            summary=summary_ref,
            ledger_b64=base64.b64encode(compressed).decode(),
            raw_sha256=digest(data),
        )
        state.update(
            audit=store("audit", peer),
            ledger_sha256=checksum,
            summary=row,
            terminal_sha256=summary_ref["sha256"],
        )
        proof = dict(
            status=state, ledger=dict(rows=rows[:-1] if fault == "proof" else rows)
        )
        expected["proof"] = store("proof", proof)
    observer = dict(
        read_only=True,
        training=False,
        source=expected["source"],
        rows={str(step): state},
    )
    expected["observer"] = store("observer", observer)
    return split, panel


def test_audited_equal_task_mean_and_redacted_download(monkeypatch, tmp_path, capsys):
    split, panel = evidence(monkeypatch)
    status, score = audit.matched_evaluation(split, **panel)
    assert status["score_verified"] and status["state"] == "verified"
    assert score["successes"] == 27 and score["macro_sr"] == pytest.approx(0.1)
    assert Counter(t["suite"] for t in score["tasks"]) == {
        key: 10 for key in fixed.SUITES
    }
    payload = tmp_path / "sample.json"
    payload.write_bytes(encoded(dict(matched=[panel])))
    fixed_file = tmp_path / "panel.json"
    fixed_file.write_bytes(split)
    args = [str(payload), "--fixed-split", str(fixed_file)]
    dashboard.main(args + ["--json"])
    result = capsys.readouterr().out
    data = json.loads(result)
    assert data["trends"] == [dict(checkpoint=10, heldout_macro=pytest.approx(0.1))]
    assert data["training"] is data["collection"] is None
    dashboard.main(args)
    html = capsys.readouterr().out
    assert "Matched evaluation coverage" in html and "297 / 297" in html
    assert "CP10 Held-out 10.00%" in html
    downloads = [
        base64.b64decode(x.split('"')[0]).decode("utf-8-sig")
        for x in html.split("base64,")[1:]
    ]
    assert len(downloads) == 2
    for value in (
        "private-",
        "episode_id",
        "ledger_b64",
        panel["released"]["policy_sha256"],
    ):
        assert value not in result + html + "".join(downloads)


@pytest.mark.parametrize(
    "phase,status,n",
    [
        ("waiting", "waiting", None),
        ("running", "running", 2),
        ("stopped", "stopped", 2),
        ("pending", "awaiting audit", 297),
        ("checking", "awaiting audit", 297),
    ],
)
def test_coverage_withholds_scores(monkeypatch, phase, status, n):
    split, panel = evidence(monkeypatch, phase)
    data = dashboard.snapshot(matched=[panel], split_bytes=split)
    (view,) = data["matched"]
    assert (view["state"], view["graded"], view["score_verified"]) == (status, n, False)
    if phase == "stopped":
        assert view["ungraded"] == 1
    assert not data["evaluations"] and not data["trends"]
    assert "successes" not in json.dumps(data)
    assert "heldout-task.csv" not in dashboard.render(data)


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate key",
        "nonfinite",
        "retry",
        "time",
        "training",
        "identity",
        "keeper",
        "host fault",
        "reorder",
        "repeated episode",
        "binary",
        "evidence",
        "missing row",
        "zero tokens",
        "token total",
        "different task",
        "task mean",
        "birth",
        "summary",
        "proof",
        "oversized",
        "duplicate rows",
        "truncated",
        "trailing",
    ],
)
def test_resealed_but_inconsistent_evidence_rejected(monkeypatch, fault):
    split, panel = evidence(monkeypatch, fault=fault)
    with pytest.raises(ValueError):
        audit.matched_evaluation(split, **panel)


@pytest.mark.parametrize(
    "record", ["plan", "observer", "intent", "activation", "status", "audit", "proof"]
)
def test_every_receipt_is_bound(monkeypatch, record):
    split, panel = evidence(monkeypatch)
    panel["records"][record] += " "
    with pytest.raises(ValueError, match="digest"):
        audit.matched_evaluation(split, **panel)


def test_independent_failures_never_mask_a_valid_neighbor(monkeypatch):
    split, good = evidence(monkeypatch)
    _, bad = evidence(monkeypatch, step=11, fault="proof")
    _, early = evidence(monkeypatch, "running", step=12, fault="premature")
    data = dashboard.snapshot(matched=[bad, early, good], split_bytes=split)
    assert [v["state"] for v in data["matched"]] == [
        "verified",
        "unverified",
        "unverified",
    ]
    for key in ("evaluations", "trends"):
        assert [r["checkpoint"] for r in data[key]] == [10]
    assert "private-" not in dashboard.render(data)
    with pytest.raises(ValueError, match="repeated"):
        dashboard.snapshot(matched=[good, good], split_bytes=split)


def test_independent_release_policy_and_clock(monkeypatch):
    split, panel = evidence(monkeypatch)
    for changed in (
        dict(now=99),
        dict(expected={**panel["expected"], "source": digest(b"other")}),
        dict(released={**panel["released"], "policy_sha256": digest(b"other")}),
    ):
        with pytest.raises(ValueError):
            audit.matched_evaluation(split, **{**panel, **changed})


def test_unverified_score_cannot_replace_or_duplicate_history(monkeypatch):
    split, panel = evidence(monkeypatch, phase="pending")
    with pytest.raises(ValueError, match="evaluation policy"):
        dashboard.snapshot(
            split_bytes=split,
            matched=[panel],
            history=[dict(step=10, policy=digest(b"another"))],
        )
    summary = json.loads(panel["records"]["status"])["summary"]
    supplied = dict(
        step=10, policy=panel["released"]["policy_sha256"], row=summary, parallel=16
    )
    with pytest.raises(ValueError, match="repeated"):
        dashboard.snapshot(split_bytes=split, matched=[panel], evaluations=[supplied])


def test_changed_split_cannot_confer_credit(monkeypatch):
    split, panel = evidence(monkeypatch)
    data = dashboard.snapshot(split_bytes=split + b" ", matched=[panel])
    assert not data["evaluations"] and data["matched"][0]["state"] == "unverified"
    assert not data["trends"]


def startup_plans():
    panel = {
        "workflow": "study",
        "host": "place",
        "owner": "team",
        "placement": "layout",
        "simulator": "environment",
        "result": "grades",
        "proof": "audit",
        "step": 15,
        "split": fixed.SPLIT,
        "deadline": 100,
        "workers": [f"slot-{i}" for i in range(16)],
        "training": False,
        "max_launches": 1,
    }
    original = dict(panel, review="plan", manifest="first")
    proposed = dict(
        panel,
        workers=panel["workers"].copy(),
        predecessor="plan",
        manifest="second",
        previous_resets=0,
        optimizer_calls=0,
        policy_ack=False,
        retry=False,
    )
    status = {
        "review": "plan",
        "manifest": "first",
        "identity": "place",
        "packed": True,
        "stopped": True,
        "progress": None,
        "summary": None,
        "pending": 0,
        "worker_counts": [0] * 16,
        "active": [None] * 16,
        "workers_idle": True,
    }
    return original, proposed, status


def test_startup_plans_compare_only_on_request_and_preserve_inputs():
    records = startup_plans()
    assert audit.compare_startup_plans(*records) is None
    with pytest.raises(ValueError, match="literal preview"):
        audit.compare_startup_plans(*records, preview=1)
    for _ in range(2):
        assert audit.compare_startup_plans(*records, preview=True) == "panel_unchanged"
        assert records == startup_plans()


@pytest.mark.parametrize(
    "field",
    ["workflow", "host", "owner", "placement", "simulator", "result", "proof"],
)
def test_startup_plans_preserve_panel_bindings(field):
    original, proposed, status = startup_plans()
    proposed[field] = "different"
    with pytest.raises(ValueError, match=field):
        audit.compare_startup_plans(original, proposed, status, preview=True)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("step", 14),
        ("step", 15.0),
        ("split", "another panel"),
        ("max_launches", 2),
        ("max_launches", True),
        ("training", True),
        ("training", 0),
        ("deadline", float("inf")),
    ],
)
def test_startup_plans_reject_invalid_agreement(field, value):
    original, proposed, status = startup_plans()
    original[field] = proposed[field] = value
    with pytest.raises(ValueError, match="fixed policy"):
        audit.compare_startup_plans(original, proposed, status, preview=True)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("predecessor", "other", "predecessor"),
        ("manifest", "first", "manifest"),
        ("manifest", "", "manifest"),
        ("manifest", "first ", "manifest"),
        ("deadline", 101, "deadline"),
        ("previous_resets", 1, "reset"),
        ("previous_resets", False, "reset"),
        ("optimizer_calls", 1, "optimizer"),
        ("optimizer_calls", False, "optimizer"),
        ("policy_ack", True, "acknowledgement"),
        ("retry", True, "retry"),
    ],
)
def test_startup_plans_reject_changed_proposal(field, value, error):
    original, proposed, status = startup_plans()
    proposed[field] = value
    with pytest.raises(ValueError, match=error):
        audit.compare_startup_plans(original, proposed, status, preview=True)


def test_startup_plans_preserve_the_complete_ordered_roster():
    original, proposed, status = startup_plans()
    proposed["workers"].reverse()
    with pytest.raises(ValueError, match="worker roster"):
        audit.compare_startup_plans(original, proposed, status, preview=True)
    proposed["workers"] = original["workers"] = original["workers"][:-1]
    with pytest.raises(ValueError, match="worker roster"):
        audit.compare_startup_plans(original, proposed, status, preview=True)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("review", "other"),
        ("manifest", "other"),
        ("identity", "other"),
        ("packed", False),
        ("stopped", False),
        ("progress", {}),
        ("summary", {}),
        ("pending", 1),
        ("pending", False),
        ("workers_idle", False),
        ("active", [None] * 15 + ["active"]),
        ("worker_counts", [0] * 15),
        ("worker_counts", [0] * 15 + [1]),
        ("worker_counts", [0] * 15 + [False]),
    ],
)
def test_startup_plans_reject_conflicting_or_absent_status(field, value):
    original, proposed, status = startup_plans()
    status[field] = value
    if field in {"review", "manifest"}:
        error = "predecessor"
    elif field in {"identity", "packed"}:
        error = "host identity or packing"
    else:
        error = "reset activity"
    with pytest.raises(ValueError, match=error):
        audit.compare_startup_plans(original, proposed, status, preview=True)
    del status[field]
    with pytest.raises(ValueError, match=error):
        audit.compare_startup_plans(original, proposed, status, preview=True)


def single_panel(
    monkeypatch, phase="running", *, step=16, stopped=False, edit=None, fault=None
):
    """Build normalized records in dependency order, including any edited links."""
    split, panel = evidence(monkeypatch, phase, step=step, fault=fault)
    released, records, expected = (
        panel[k] for k in ("released", "records", "expected")
    )

    def seal(key, value):
        if edit and key == edit[0]:
            edit[1](value)
        raw = encoded(value)
        records[key] = raw.decode()
        return dict(sha256=digest(raw), bytes=len(raw))

    def ref(label):
        raw = f"{label}-{step}".encode()
        return dict(sha256=digest(raw), bytes=len(raw))

    released.update(checkpoint=ref("model"), durable=ref("event"), ack=ref("ack"))
    pins = dict(
        lineage_id="sample-run", policy_reference=ref("policy"), schema="sample.v1"
    )
    expected["single"] = pins
    refs = dict(
        checkpoint_reference=released["checkpoint"].copy(),
        durable_reference=released["durable"].copy(),
        serving_ACK_reference=released["ack"].copy(),
        policy_reference=pins["policy_reference"].copy(),
    )
    pins["lineage"] = seal(
        "lineage",
        dict(
            lineage_id=pins["lineage_id"],
            split=fixed.SPLIT,
            steps={str(step): dict(step=step, release=refs)},
        ),
    )
    plan = json.loads(records["plan"])
    intent = json.loads(records["intent"])
    plan["owner"]["identity"] = plan["host"]
    if step == 15:
        plan.update(workflow="sample", result="summary")
        pins["predecessor"] = seal("predecessor", plan.copy())
        plan.update(
            predecessor=pins["predecessor"]["sha256"],
            previous_resets=0,
            optimizer_calls=0,
            automatic_retry=False,
        )
        intent["predecessor"] = plan["predecessor"]
    expected["plan"] = seal("plan", plan)
    review = expected["plan"]["sha256"]
    intent["review"] = review
    expected["intent"] = seal("intent", intent)
    reply = seal(
        "reply",
        dict(
            operation="arm",
            passed=True,
            observed=95,
            identity=plan["host"],
            review=review,
        ),
    )
    expected["activation"] = seal("activation", dict(reply=reply))
    observer = json.loads(records["observer"])
    observer.update(
        stopped=stopped, schema=pins["schema"], automatic_retry=False, observed=105
    )
    state = observer["rows"][str(step)]
    host = json.loads(records["status"])
    host.update(review=review, device_count=8)
    if step == 15:
        host["active"]["phase"] = "incomplete"
        state["check"] = "interrupted"
    elif host["active"]["phase"] == "running":
        host["active"]["phase"] = "heldout_only"
    state.update(review=review, phase=host["active"]["phase"], packed=True, qualified=4)
    state["evidence"] = seal("status", host)
    if "audit" in records:
        peer = json.loads(records["audit"])
        peer["audit_request"]["review"] = review
        state["audit"] = seal("audit", peer)
    expected["observer"] = seal("observer", observer)
    if "proof" in records:
        proof = json.loads(records["proof"])
        proof["status"] = state
        expected["proof"] = seal("proof", proof)
    return split, panel


@pytest.mark.parametrize(
    "phase,label,graded",
    [
        ("waiting", "waiting", None),
        ("running", "running", 2),
        ("stopped", "stopped", 2),
        ("pending", "awaiting audit", 297),
        ("checking", "awaiting audit", 297),
        ("complete", "verified", 297),
    ],
)
@pytest.mark.parametrize("stopped", [False, True])
def test_single_observer_stop_is_independent(
    monkeypatch, phase, label, graded, stopped
):
    split, panel = single_panel(monkeypatch, phase, stopped=stopped)
    original = encoded(panel)
    view, score = audit.matched_evaluation(split, **panel)
    if stopped and phase not in ("complete", "stopped"):
        label = "observation stopped"
    assert view["state"] == label and view["observer_stopped"] is stopped
    assert view["graded"] == graded
    assert (score is not None) == view["score_verified"] == (phase == "complete")
    assert encoded(panel) == original


@pytest.mark.parametrize("stopped", [False, True])
def test_interrupted_recovery_and_audited_neighbor(monkeypatch, stopped):
    split, recovered = single_panel(monkeypatch, step=15, stopped=stopped)
    _, complete = single_panel(monkeypatch, "complete", stopped=stopped)
    data = dashboard.snapshot(matched=[complete, recovered], split_bytes=split)
    partial, verified = data["matched"]
    assert partial["state"] == "interrupted" and partial["graded"] == 2
    assert not partial["score_verified"] and "successes" not in partial
    assert verified["state"] == "verified"
    assert [item["checkpoint"] for item in data["trends"]] == [16]
    assert [item["checkpoint"] for item in data["evaluations"]] == [16]
    assert not any(
        term in json.dumps(data) + dashboard.render(data)
        for term in ("sample-run", "private-", "automatic_retry", "ledger_b64")
    )


@pytest.mark.parametrize(
    "edit",
    [
        ("lineage", lambda r: r.update(lineage_id="foreign")),
        ("lineage", lambda r: r.update(split="other")),
        ("lineage", lambda r: r["steps"].update(other={})),
        ("plan", lambda r: r["owner"].update(identity="foreign")),
        ("reply", lambda r: r.update(passed=False)),
        ("reply", lambda r: r.update(passed=1)),
        ("reply", lambda r: r.update(operation="status")),
        ("reply", lambda r: r.update(identity="other")),
        ("reply", lambda r: r.update(review="other")),
        ("reply", lambda r: r.update(observed=89)),
        ("reply", lambda r: r.update(observed=106)),
        ("observer", lambda r: r["rows"].update(other={})),
        ("observer", lambda r: r.update(observed=99)),
        ("observer", lambda r: r.update(observed=111)),
        ("observer", lambda r: r.update(automatic_retry=True)),
        ("observer", lambda r: r.update(stopped=1)),
        ("observer", lambda r: r.update(schema="another")),
        ("status", lambda r: r.update(device_count=7)),
        ("status", lambda r: r.update(device_count=8.0)),
        ("status", lambda r: r["active"].update(phase="unknown")),
    ],
)
@pytest.mark.parametrize("step", [15, 16])
def test_single_rejects_resealed_records(monkeypatch, edit, step):
    split, panel = single_panel(monkeypatch, step=step, edit=edit)
    with pytest.raises(ValueError):
        audit.matched_evaluation(split, **panel)


@pytest.mark.parametrize(
    "field,value",
    [("packed", 1), ("qualified", 4.0), ("qualified", 3), ("phase", "incomplete")],
)
def test_single_qualification_precedes_scores(monkeypatch, field, value):
    edit = ("observer", lambda r: r["rows"]["16"].update({field: value}))
    split, panel = single_panel(monkeypatch, "complete", edit=edit)
    with pytest.raises(ValueError, match="observation"):
        audit.matched_evaluation(split, **panel)
    data = dashboard.snapshot(matched=[panel], split_bytes=split)
    assert data["matched"][0]["state"] == "unverified"
    assert not data["evaluations"] and not data["trends"]


@pytest.mark.parametrize(
    "field",
    [
        "checkpoint_reference",
        "durable_reference",
        "serving_ACK_reference",
        "policy_reference",
    ],
)
def test_single_binds_each_release_reference(monkeypatch, field):
    def alter(record):
        record["steps"]["16"]["release"][field]["bytes"] += 1

    split, panel = single_panel(monkeypatch, "complete", edit=("lineage", alter))
    with pytest.raises(ValueError, match="release"):
        audit.matched_evaluation(split, **panel)


@pytest.mark.parametrize(
    "edit",
    [
        ("predecessor", lambda r: r.update(host="other")),
        ("predecessor", lambda r: r.update(workflow="other")),
        ("predecessor", lambda r: r.update(result="other")),
        ("predecessor", lambda r: r.update(deadline=120)),
        ("predecessor", lambda r: r.update(step=15.0)),
        ("predecessor", lambda r: r.update(split="other")),
        ("intent", lambda r: r.update(predecessor="other")),
        ("plan", lambda r: r.update(predecessor="other")),
        ("plan", lambda r: r.update(automatic_retry=True)),
        ("plan", lambda r: r.update(optimizer_calls=False)),
        ("plan", lambda r: r.update(optimizer_calls=1)),
        ("plan", lambda r: r.update(previous_resets=1)),
        ("plan", lambda r: r.update(previous_resets=False)),
        ("observer", lambda r: r["rows"]["15"].update(check=None)),
    ],
)
def test_single_recovery_retains_original_plan(monkeypatch, edit):
    split, panel = single_panel(monkeypatch, step=15, edit=edit)
    with pytest.raises(ValueError, match="recovery"):
        audit.matched_evaluation(split, **panel)


@pytest.mark.parametrize("name", ["lineage", "predecessor", "reply"])
def test_single_checks_exact_record_bytes(monkeypatch, name):
    split, panel = single_panel(monkeypatch, step=15)
    panel["records"][name] += " "
    with pytest.raises(ValueError, match="digest"):
        audit.matched_evaluation(split, **panel)


def test_single_recovery_cannot_produce_a_score(monkeypatch):
    split, panel = single_panel(monkeypatch, "complete", step=15)
    with pytest.raises(ValueError, match="recovery"):
        audit.matched_evaluation(split, **panel)


@pytest.mark.parametrize(
    "fault", ["missing row", "reorder", "token total", "proof", "birth"]
)
def test_single_observer_never_replaces_the_terminal_audit(monkeypatch, fault):
    split, panel = single_panel(monkeypatch, "complete", stopped=True, fault=fault)
    with pytest.raises(ValueError):
        audit.matched_evaluation(split, **panel)


@pytest.mark.parametrize("step", [14, 17])
def test_single_preserves_scope_of_existing_panels(monkeypatch, step):
    split, original = evidence(monkeypatch, step=step)
    assert audit.matched_evaluation(split, **original)[0]["score_verified"]
    split, panel = single_panel(monkeypatch, "complete", step=step)
    with pytest.raises(ValueError, match="lineage"):
        audit.matched_evaluation(split, **panel)


@pytest.mark.parametrize("bad", [None, False, {}, "off"])
def test_invalid_single_binding_never_falls_back_to_generic(monkeypatch, bad):
    split, panel = single_panel(monkeypatch, "complete")
    panel["expected"]["single"] = bad
    with pytest.raises(ValueError):
        audit.matched_evaluation(split, **panel)


def test_observation_stop_does_not_claim_an_evaluator_stop(monkeypatch):
    split, panel = single_panel(monkeypatch, stopped=True)
    data = dashboard.snapshot(matched=[panel], split_bytes=split)
    (view,) = data["matched"]
    assert view["state"] == "observation stopped" and view["observer_stopped"] is True
    assert view["graded"] == 2 and not view["score_verified"]
    assert not data["trends"] and not data["evaluations"]
    html = dashboard.render(data)
    assert "observation stopped" in html and "heldout-task.csv" not in html
    assert "successes" not in json.dumps(data)


def prompt_records():
    common = dict(case="scene", policy="policy", turns=2)
    return {
        "episode": dict(
            **common,
            status="infrastructure",
            closed=True,
            unresolved=0,
            grade=None,
            reward=None,
            retried=False,
            continued=False,
        ),
        "sample": dict(
            **common,
            prompt=50,
            completion=15,
            total=65,
            stopped=True,
            eos=True,
            usage_verified=True,
            newline_tokens=1,
        ),
        "history": dict(
            **common,
            tokens=90,
            request_limit=100,
            boundary_verified=True,
            truncated=False,
        ),
        "rejection": dict(
            **common,
            tokens=110,
            request_limit=100,
            reported_limit=100,
            bad_request=True,
            lower_bound=False,
        ),
    }


def prompt_packet(rows):
    expected = dict(
        case="scene", policy="policy", budget=100, render_limit=120, model_limit=128
    )
    records = {}
    for name, row in rows.items():
        data = encoded(row)
        expected[name] = dict(bytes=len(data), sha256=digest(data))
        records[name] = data.decode()
    return dict(records=records, expected=expected)


def test_rendered_prompt_preview_returns_only_counts_without_mutation():
    packet = prompt_packet(prompt_records())
    assert audit.compare_rendered_prompt(None, expected=None) is None
    with pytest.raises(ValueError, match="literal preview"):
        audit.compare_rendered_prompt(**packet, preview=1)
    for _ in range(2):
        assert audit.compare_rendered_prompt(**packet, preview=True) == {
            "suffix_tokens": 21,
            "prompt_tokens": 86,
            "remaining_tokens": 14,
        }
        assert packet == prompt_packet(prompt_records())


@pytest.mark.parametrize(
    ("newline", "history", "remaining"),
    [(0, 76, 1), (1, 77, 1), (0, 75, 0), (1, 76, 0), (1, 75, -1)],
)
def test_rendered_prompt_keeps_a_strict_episode_boundary(newline, history, remaining):
    rows = prompt_records()
    rows["history"]["tokens"] = history
    rows["sample"]["newline_tokens"] = newline
    packet = prompt_packet(rows)
    if remaining <= 0:
        with pytest.raises(ValueError, match="headroom"):
            audit.compare_rendered_prompt(**packet, preview=True)
    else:
        result = audit.compare_rendered_prompt(**packet, preview=True)
        assert result == dict(suffix_tokens=34, prompt_tokens=99, remaining_tokens=1)


@pytest.mark.parametrize("name", ["episode", "sample", "history", "rejection"])
@pytest.mark.parametrize(
    "fault", ["digest", "length", "absent", "case", "policy", "turns"]
)
def test_rendered_prompt_binds_each_record(name, fault):
    rows = prompt_records()
    if fault in {"case", "policy", "turns"}:
        rows[name][fault] = 3 if fault == "turns" else "unrelated"
    packet = prompt_packet(rows)
    if fault == "digest":
        packet["records"][name] = packet["records"][name].replace("scene", "other")
    elif fault == "length":
        packet["expected"][name]["bytes"] += 1
    elif fault == "absent":
        del packet["expected"][name]
    with pytest.raises(ValueError):
        audit.compare_rendered_prompt(**packet, preview=True)


@pytest.mark.parametrize(
    ("name", "field", "value"),
    [
        ("episode", "status", "complete"),
        ("episode", "closed", 1),
        ("episode", "unresolved", 1),
        ("episode", "unresolved", False),
        ("episode", "grade", 0),
        ("episode", "reward", 0),
        ("episode", "retried", True),
        ("episode", "continued", True),
        ("sample", "usage_verified", False),
        ("sample", "stopped", False),
        ("sample", "eos", False),
        ("sample", "total", 64),
        ("sample", "total", 65.0),
        ("sample", "prompt", 0),
        ("sample", "completion", -1),
        ("sample", "newline_tokens", 2),
        ("sample", "newline_tokens", -1),
        ("sample", "newline_tokens", True),
        ("history", "tokens", 0),
        ("history", "tokens", 110),
        ("history", "tokens", 111),
        ("history", "boundary_verified", False),
        ("history", "truncated", True),
        ("history", "request_limit", 101),
        ("rejection", "request_limit", 99),
        ("rejection", "reported_limit", 101),
        ("rejection", "bad_request", False),
        ("rejection", "lower_bound", True),
        ("rejection", "tokens", 100),
        ("rejection", "tokens", 120),
        ("rejection", "tokens", "110"),
    ],
)
def test_rendered_prompt_rejects_inconsistent_or_missing_evidence(name, field, value):
    rows = prompt_records()
    rows[name][field] = value
    with pytest.raises(ValueError):
        audit.compare_rendered_prompt(**prompt_packet(rows), preview=True)
    del rows[name][field]
    with pytest.raises(ValueError):
        audit.compare_rendered_prompt(**prompt_packet(rows), preview=True)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("budget", 101),
        ("render_limit", 110),
        ("model_limit", 119),
        ("model_limit", 120.0),
        ("render_limit", None),
    ],
)
def test_rendered_prompt_checks_independent_limits(field, value):
    packet = prompt_packet(prompt_records())
    packet["expected"][field] = value
    with pytest.raises(ValueError):
        audit.compare_rendered_prompt(**packet, preview=True)


def test_rendered_prompt_allows_equal_model_and_render_limits():
    packet = prompt_packet(prompt_records())
    packet["expected"].update(render_limit=111, model_limit=111)
    assert (
        audit.compare_rendered_prompt(**packet, preview=True)["remaining_tokens"] == 14
    )


def test_rendered_prompt_leaves_stopped_panel_ungraded(monkeypatch):
    split, panel = evidence(monkeypatch, "stopped")
    before, score = audit.matched_evaluation(split, **panel)
    assert score is None and before["ungraded"] == 1
    rows = prompt_records()
    policy = panel["released"]["policy_sha256"]
    for row in rows.values():
        row.update(case="2", policy=policy)
    packet = prompt_packet(rows)
    packet["expected"].update(case="2", policy=policy)
    result = audit.compare_rendered_prompt(**packet, preview=True)
    assert result["remaining_tokens"] == 14
    assert audit.matched_evaluation(split, **panel) == (before, None)


def lineage_packet():
    """Build an in-memory queue and a one-weight export for the same release."""

    def label(value):
        return digest(value.encode())

    def ref(data):
        return dict(bytes=len(data), sha256=digest(data))

    def release(step):
        return dict(
            scope="GSPO",
            step=step,
            checkpoint=ref(f"model {step}".encode()),
            durable=ref(f"event {step}".encode()),
            ack=ref(f"ack {step}".encode()),
        )

    prior, current = release(16), release(17)
    prior_policy = ref(b"prior")
    prior["policy_sha256"] = prior_policy["sha256"]
    part = dict(file="sample.safetensors", offset=0, elements=2, bytes=24)
    origin = dict(
        source_checkpoint_reference=current["checkpoint"],
        unmerged_checkpoint_reference=ref(b"source"),
        base_checkpoint_manifest_reference=ref(b"base"),
        model_revision="test",
        logical_step=17,
        context={"example": True},
        parameter_order=["unit"],
        weights=dict(unit=dict(dtype="float32", parts=[part])),
    )
    fingerprint = digest(encoded(origin))
    manifest = encoded(
        dict(
            **origin,
            tensor_count=1,
            total_elements=2,
            raw_FP32_weight_bytes=8,
            qualification_only=False,
            optimizer_moments_exported=False,
            merge_performed=False,
            dtype_cast_performed=False,
            inference_fingerprint_sha256=fingerprint,
        )
    )
    bundle = ref(manifest)
    marker = encoded(
        dict(
            checkpoint_reference=current["checkpoint"],
            inference_fingerprint_sha256=fingerprint,
        )
    )
    policy = encoded(
        dict(
            checkpoint_reference=current["checkpoint"],
            inference_bundle_reference=bundle,
            model_revision="test",
            adapter_step=17,
            logical_step=17,
            qualification_only=False,
            weights_fingerprint_sha256=fingerprint,
            inference_fingerprint_sha256=fingerprint,
        )
    )
    current.update(
        fingerprint=fingerprint,
        weights=origin["unmerged_checkpoint_reference"],
        served_id="example",
        inference_bundle=bundle,
        policy_sha256=digest(policy),
    )
    export = dict(
        released=current,
        policy=policy,
        marker=marker,
        manifest=manifest,
        readback=manifest,
        expected=dict(
            tensor_count=1, total_elements=2, part_count=1, marker_sha256=digest(marker)
        ),
        files=[
            dict(name="manifest", regular=True, bytes=len(manifest)),
            dict(name="marker", regular=True, bytes=len(marker)),
            dict(name=part["file"], regular=True, bytes=part["bytes"]),
        ],
    )

    prefix = [dict(step=i, checkpoint=label(f"model {i}")) for i in range(17)]
    observations = []
    final = []
    for step in range(8, 17):
        body = f"row {step}".encode()
        prefix[step]["observation"] = digest(body)
        observations.append(dict(step=step, registered=body, latest=body))
        final.append(digest(body))
    index = dict(
        step=17,
        prior=prefix[-1]["checkpoint"],
        checkpoint=current["checkpoint"]["sha256"],
        evidence=label("index"),
    )
    retention = dict(
        queue=prefix + [index],
        observations=observations,
        index=index,
        expected=dict(prefix=prefix, final=final, index=index),
    )

    def row(saved, policy_ref, result):
        refs = dict(
            policy_reference=policy_ref,
            checkpoint_reference=saved["checkpoint"],
            durable_reference=saved["durable"],
            serving_ACK_reference=saved["ack"],
        )
        return dict(step=saved["step"], release=refs, result=result)

    left = row(prior, prior_policy, "earlier")
    right = row(current, ref(policy), "later")
    right.update(
        previous_policy=prior_policy,
        parent=label("parent"),
        model="example",
        bundle=bundle,
        fingerprint=fingerprint,
    )
    common = dict(
        lineage_id="example", settings=label("fixed settings"), split=fixed.SPLIT
    )
    shared = dict(
        step=17,
        parent=right["parent"],
        update=label("update"),
        service=label("source"),
        release=right["release"],
    )
    rows = dict(
        prior=dict(**common, steps={"16": left}),
        current=dict(**common, steps={"17": right}),
        seal=dict(**shared, completed_updates=10, replay=False, released=80),
        capture=dict(
            **shared,
            observed=85,
            index=index,
            read_only=True,
            errors=[],
            fingerprint=fingerprint,
            bundle=bundle,
            result="later",
            metadata_only=True,
            stopped=False,
            prior_output=False,
            inventory=dict(
                checkpoint=17,
                files=3,
                bytes=len(manifest) + len(marker) + part["bytes"],
            ),
        ),
    )
    return dict(
        previous=prior,
        export=export,
        retention=retention,
        records={k: encoded(v).decode() for k, v in rows.items()},
        expected=dict(
            lineage_id="example", **{k: ref(encoded(v)) for k, v in rows.items()}
        ),
    )


def test_evaluation_lineage_is_separate_from_grading(monkeypatch):
    packet = lineage_packet()
    snapshot = repr(packet)
    assert audit.compare_evaluation_lineage(**dict(packet, export=None)) is None
    with pytest.raises(ValueError, match="literal preview"):
        audit.compare_evaluation_lineage(**packet, preview=1)
    assert audit.compare_evaluation_lineage(**packet, preview=True) == dict(
        previous=16, checkpoint=17
    )
    assert repr(packet) == snapshot
    split, panel = single_panel(monkeypatch, step=17)
    with pytest.raises(ValueError, match="single-checkpoint lineage"):
        audit.matched_evaluation(split, **panel)


@pytest.mark.parametrize("name", ["prior", "current", "seal", "capture"])
def test_evaluation_lineage_authenticates_each_record(name):
    packet = lineage_packet()
    packet["records"][name] += " "
    with pytest.raises(ValueError, match="digest changed"):
        audit.compare_evaluation_lineage(**packet, preview=True)


@pytest.mark.parametrize(
    "path,bad",
    [
        ("prior.lineage_id", "other"),
        ("prior.split", "other"),
        ("current.settings", "other"),
        ("current.steps", {}),
        ("prior.steps.16.step", 16.0),
        ("prior.steps.16.release.checkpoint_reference", {}),
        ("current.steps.17.result", "earlier"),
        ("current.steps.17.model", "other"),
        ("current.steps.17.previous_policy", {}),
        ("current.steps.17.parent", "other"),
        ("current.steps.17.release.durable_reference", {}),
        ("current.steps.17.release.serving_ACK_reference", {}),
        ("current.steps.17.release.policy_reference", {}),
        ("current.steps.17.bundle", {}),
        ("current.steps.17.fingerprint", "other"),
        ("seal.step", 16),
        ("seal.completed_updates", 10.0),
        ("seal.replay", True),
        ("seal.release", {}),
        ("seal.update", "changed"),
        ("seal.released", 86),
        ("capture.index", {}),
        ("capture.release", {}),
        ("capture.step", 16),
        ("capture.parent", "other"),
        ("capture.service", "other"),
        ("capture.update", "other"),
        ("capture.read_only", 1),
        ("capture.errors", ["incomplete"]),
        ("capture.observed", 79),
        ("capture.metadata_only", False),
        ("capture.prior_output", True),
        ("capture.stopped", True),
        ("capture.result", "other"),
        ("capture.inventory.bytes", 1),
        ("capture.inventory.files", 3.0),
        ("capture.bundle", {}),
        ("capture.fingerprint", "other"),
    ],
)
def test_evaluation_lineage_rejects_resealed_conflicts(path, bad):
    packet = lineage_packet()
    name, *fields = path.split(".")
    record = json.loads(packet["records"][name])
    target = record
    for field in fields[:-1]:
        target = target[field]
    target[fields[-1]] = bad
    data = encoded(record)
    packet["records"][name] = data.decode()
    packet["expected"][name] = dict(bytes=len(data), sha256=digest(data))
    with pytest.raises(ValueError):
        audit.compare_evaluation_lineage(**packet, preview=True)


@pytest.mark.parametrize(
    "bad",
    [
        "ahead",
        "other",
        "order",
        "observation",
        "manifest",
        "file",
        "previous",
        "policy",
    ],
)
def test_evaluation_lineage_rechecks_retention_and_export_inputs(bad):
    packet = lineage_packet()
    retained = packet["retention"]
    supplied = packet["export"]
    if bad == "ahead":
        retained["queue"].pop()
    elif bad == "other":
        retained["index"]["checkpoint"] = digest(b"a different successor")
    elif bad == "order":
        retained["queue"].reverse()
    elif bad == "observation":
        retained["observations"][-1]["latest"] = b"other"
    elif bad == "manifest":
        supplied["readback"] += b" "
    elif bad == "file":
        supplied["files"].pop()
    elif bad == "previous":
        packet["previous"]["checkpoint"]["sha256"] = digest(b"other")
    else:
        packet["previous"]["policy_sha256"] = supplied["released"]["policy_sha256"]
    with pytest.raises(ValueError):
        audit.compare_evaluation_lineage(**packet, preview=True)


def test_evaluation_lineage_rechecks_policy_size_even_when_reports_agree():
    packet = lineage_packet()
    for name in ("current", "seal", "capture"):
        obj = json.loads(packet["records"][name])
        row = obj["steps"]["17"] if name == "current" else obj
        row["release"]["policy_reference"]["bytes"] += 1
        raw = encoded(obj)
        packet["records"][name] = raw.decode()
        packet["expected"][name] = dict(bytes=len(raw), sha256=digest(raw))
    with pytest.raises(ValueError, match="policy parent"):
        audit.compare_evaluation_lineage(**packet, preview=True)


def incomplete_summary(monkeypatch, step, *, exhausted=True, defect=None):
    make = single_panel if step in (15, 16) else evidence
    split, panel = make(monkeypatch, "stopped", step=step)
    records = panel["records"]
    host = json.loads(records["status"])
    observer = json.loads(records["observer"])
    state = observer["rows"][str(step)]
    row = host["progress"]
    if exhausted:
        # All resets were observed. One produced no native grade.
        members = json.loads(split)["members"]
        planned = Counter(item["task"] for item in members)
        for task, counts in row["tasks"].items():
            counts["graded"] = planned[task]
        missing = row["errors"][0][0]
        task = next(item["task"] for item in members if item["config_id"] == missing)
        row["tasks"][task]["graded"] -= 1
        row.update(observed=297, graded=296, generated_tokens=592, stop=False)
    if defect == "active case":
        row["current"] = ["4"]
    payload = encoded(row) + b"\n"
    link = dict(bytes=len(payload), sha256=digest(payload))
    host.update(
        summary=row, progress=None, active=dict(phase="incomplete", summary=link)
    )
    state.update(graded=row["graded"], phase="incomplete", check="interrupted")
    if defect == "host phase":
        host["active"]["phase"] = "running"
    elif defect == "observer phase":
        state["phase"] = "heldout_only"
    elif defect == "check":
        state["check"] = None
    elif defect == "digest":
        link["sha256"] = digest(payload[:-1])
    elif defect == "size":
        link["bytes"] -= 1
    elif defect == "float":
        link["bytes"] = float(link["bytes"])
    elif defect == "missing":
        del link["bytes"]

    def save(key, value):
        raw = encoded(value)
        records[key] = raw.decode()
        return dict(bytes=len(raw), sha256=digest(raw))

    state["evidence"] = save("status", host)
    panel["expected"]["observer"] = save("observer", observer)
    return split, panel


@pytest.mark.parametrize("step", [10, 15, 16])
@pytest.mark.parametrize("exhausted", [False, True])
def test_incomplete_summary_stops_coverage_without_scoring(
    monkeypatch, step, exhausted
):
    split, panel = incomplete_summary(monkeypatch, step, exhausted=exhausted)
    original = encoded(panel)
    coverage, score = audit.matched_evaluation(split, **panel)
    assert coverage["state"] == "stopped"
    assert coverage["graded"] == (296 if exhausted else 2)
    assert coverage["ungraded"] == 1 and not coverage["score_verified"]
    assert score is None and encoded(panel) == original
    report = dashboard.snapshot(split_bytes=split, matched=[panel])
    assert report["matched"] == [coverage]
    assert not report["evaluations"] and not report["trends"]
    assert "successes" not in json.dumps(report)
    assert "heldout-task.csv" not in dashboard.render(report)


@pytest.mark.parametrize("step", [10, 16])
@pytest.mark.parametrize(
    "defect",
    [
        "host phase",
        "observer phase",
        "check",
        "active case",
        "digest",
        "size",
        "float",
        "missing",
    ],
)
def test_incomplete_summary_rejects_conflicting_bound_records(
    monkeypatch, step, defect
):
    split, panel = incomplete_summary(
        monkeypatch, step, exhausted=defect != "active case", defect=defect
    )
    with pytest.raises(ValueError):
        audit.matched_evaluation(split, **panel)
    _, valid = evidence(monkeypatch, step=12)
    report = dashboard.snapshot(split_bytes=split, matched=[panel, valid])
    assert {r["checkpoint"]: r["state"] for r in report["matched"]} == {
        step: "unverified",
        12: "verified",
    }
    assert [r["checkpoint"] for r in report["evaluations"]] == [12]
    assert [r["checkpoint"] for r in report["trends"]] == [12]
