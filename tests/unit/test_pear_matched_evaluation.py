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
