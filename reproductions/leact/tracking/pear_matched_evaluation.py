"""Audit matched LIBERO evaluation receipts in memory. Never follow a receipt path."""

import base64
import json
import re
import zlib
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256

from . import pear_fixed_evaluation as fixed
from .pear_collection_metrics import need, number

_RECORD_LIMIT = 1 << 20
_LEDGER_LIMIT = 512 << 10


def _digest(data):
    return sha256(data).hexdigest()


def _canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _unique(pairs):
    value = dict(pairs)
    need(len(value) == len(pairs), "duplicate object key")
    return value


def _document(data):
    value = json.loads(data, object_pairs_hook=_unique)
    need(isinstance(value, dict), "expected an object")
    _canonical(value)  # Reject non-finite numbers, including overflow in exponents.
    return value


def _checked(text, ref):
    need(isinstance(text, str) and len(text) < _RECORD_LIMIT, "oversized receipt")
    data = text.encode()
    need(
        type(ref["bytes"]) is int
        and 0 < len(data) == ref["bytes"] < _RECORD_LIMIT
        and _digest(data) == ref["sha256"],
        "receipt length or digest changed",
    )
    return _document(data)


def _stamp(value):
    if isinstance(value, str):
        date = datetime.fromisoformat(value.replace("Z", "+00:00"))
        need(date.tzinfo is not None, "timestamp needs a timezone")
        value = date.timestamp()
    need(number(value) and value > 0, "invalid observation time")
    datetime.fromtimestamp(value, timezone.utc)
    return value


def _unpack(audit):
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    compressed = base64.b64decode(audit["ledger_b64"], validate=True)
    data = decoder.decompress(compressed, _LEDGER_LIMIT + 1)
    need(
        len(data) <= _LEDGER_LIMIT
        and decoder.eof
        and not decoder.unused_data
        and not decoder.unconsumed_tail
        and _digest(data) == audit["raw_sha256"],
        "invalid compressed ledger",
    )
    return _document(data)


def _verify_grades(ledger, members, state, summary):
    rows = ledger["rows"]
    need(
        type(ledger["step"]) is int
        and ledger["step"] == state["step"]
        and ledger["policy"] == state["policy"]
        and ledger["split"] == fixed.SPLIT
        and isinstance(rows, list)
        and type(ledger["graded"]) is int
        and ledger["graded"] == len(rows) == fixed.TOTAL
        and ledger["checksum"] == state["ledger_sha256"] == _digest(_canonical(rows)),
        "wrong panel or row digest",
    )
    episodes = set()
    wins = Counter()
    tokens = 0
    for row, (config, member) in zip(rows, members.items(), strict=True):
        uid = row["episode_id"]
        need(
            row["config_id"] == config
            and isinstance(uid, str)
            and uid.strip()
            and uid not in episodes
            and type(row["reward"]) is int
            and row["reward"] in (0, 1)
            and type(row["tokens"]) is int
            and row["tokens"] > 0
            and re.fullmatch("[0-9a-f]{64}", row["evidence"]),
            "invalid or repeated native grade",
        )
        episodes.add(uid)
        wins[member["task"]] += row["reward"]
        tokens += row["tokens"]
    need(
        type(ledger["successes"]) is int
        and sum(wins.values()) == ledger["successes"] == summary["successes"]
        and all(
            wins[task] == result["successes"]
            for task, result in summary["tasks"].items()
        )
        and type(summary["generated_tokens"]) is int
        and tokens == summary["generated_tokens"]
        and number(ledger["macro_sr"])
        and ledger["macro_sr"] == summary["macro_sr"],
        "native grades disagree with the summary",
    )


def _terminal(records, expected, members, state, plan, host):
    proof = _checked(records["proof"], expected["proof"])
    audit = _checked(records["audit"], state["audit"])
    request = audit["audit_request"]
    summary = host["summary"]
    encoded = _canonical(summary)
    need(
        _canonical(proof["status"]) == _canonical(state)
        and _digest(_canonical(proof["ledger"]["rows"])) == state["ledger_sha256"]
        and request["step"] == state["step"]
        and request["review"] == state["review"]
        and request["identity"] == plan["host"]
        and request["birth"] == plan["owner"]["birth"]
        and request["keeper"] == plan["owner"]["keeper_pid"]
        and request["manifest"] == plan["manifest"]
        and request["split"] == fixed.SPLIT
        and request["summary"] == _digest(encoded)
        and _digest(encoded + b"\n")
        == state["terminal_sha256"]
        == audit["summary"]["sha256"]
        and host["active"]["phase"] == "complete"
        and host["active"]["summary"] == audit["summary"]
        and _canonical(state["summary"]) == encoded
        and not host["fault"]
        and not host["keeper"]["error"]
        and not summary["current"]
        and not summary["ungraded"]
        and not summary["stop"],
        "unverified terminal audit",
    )
    _verify_grades(_unpack(audit), members, state, summary)


def _single_release(released, records, pins):
    """Bind one normalized evaluation row to a previously verified release."""
    step = released["step"]
    lineage = _checked(records["lineage"], pins["lineage"])
    need(
        step in (15, 16)
        and type(pins["lineage_id"]) is str
        and pins["lineage_id"].strip()
        and lineage["lineage_id"] == pins["lineage_id"]
        and lineage["split"] == fixed.SPLIT
        and isinstance(lineage["steps"], dict)
        and set(lineage["steps"]) == {str(step)},
        "different single-checkpoint lineage",
    )
    entry = lineage["steps"][str(step)]
    refs = {
        "checkpoint_reference": released["checkpoint"],
        "policy_reference": pins["policy_reference"],
        "durable_reference": released["durable"],
        "serving_ACK_reference": released["ack"],
    }
    need(
        type(entry["step"]) is int
        and entry["step"] == step
        and all(
            re.fullmatch("[0-9a-f]{64}", ref["sha256"])
            and type(ref["bytes"]) is int
            and ref["bytes"] > 0
            for ref in refs.values()
        )
        and refs["policy_reference"]["sha256"] == released["policy_sha256"]
        and _canonical(entry["release"]) == _canonical(refs),
        "single-checkpoint release mismatch",
    )


def _single_activation(records, pins, plan, intent, activation, state):
    reply = _checked(records["reply"], activation["reply"])
    need(
        reply["operation"] == "arm"
        and reply["passed"] is True
        and _canonical(reply["identity"])
        == _canonical(plan["owner"]["identity"])
        == _canonical(plan["host"])
        and plan["host"]
        and reply["review"] == state["review"]
        and _stamp(intent["issued"])
        <= _stamp(reply["observed"])
        <= _stamp(state["observed"]),
        "unconfirmed activation",
    )
    if state["step"] == 15:
        original = _checked(records["predecessor"], pins["predecessor"])
        need(
            plan["predecessor"]
            == intent["predecessor"]
            == pins["predecessor"]["sha256"]
            and all(
                _canonical(plan[key]) == _canonical(original[key])
                for key in ("host", "workflow", "step", "split", "result", "deadline")
            )
            and type(plan["previous_resets"]) is int
            and plan["previous_resets"] == 0
            and type(plan["optimizer_calls"]) is int
            and plan["optimizer_calls"] == 0
            and plan["automatic_retry"] is False
            and state["phase"] == "incomplete"
            and state["check"] == "interrupted"
            and state["complete"] is False,
            "unverified interrupted recovery",
        )


def _single_observer(observer, schema, state, host, now):
    need(
        type(schema) is str
        and schema.strip()
        and observer["schema"] == schema
        and set(observer["rows"]) == {str(state["step"])}
        and observer["automatic_retry"] is False
        and type(observer["stopped"]) is bool
        and _stamp(state["observed"]) - 5
        <= _stamp(observer["observed"])
        <= _stamp(now) + 5
        and state["phase"] in ("heldout_only", "complete", "incomplete")
        and state["phase"] == host["active"]["phase"]
        and state["packed"] is True
        and type(state["qualified"]) is int
        and state["qualified"] == 4
        and type(host["device_count"]) is int
        and host["device_count"] == 8,
        "inconsistent single-checkpoint observation",
    )


def _evaluate(split_bytes, *, released, expected, records, now):
    """Return coverage and, only after a terminal audit, a fixed evaluation.

    Supply a trusted release, independent digest and length bindings, and exact
    JSON texts. The host and audit records are bound by the observer's links.
    """
    _, members = fixed.split_roster(split_bytes)
    step, policy = released["step"], released["policy_sha256"]
    need(
        type(step) is int
        and step >= 8
        and released["scope"] == "GSPO"
        and re.fullmatch("[0-9a-f]{64}", policy)
        and len({m["scene_sha256"] for m in members.values()}) == fixed.TOTAL,
        "unbound release or repeated scene",
    )
    plan = _checked(records["plan"], expected["plan"])
    intent = _checked(records["intent"], expected["intent"])
    activation = _checked(records["activation"], expected["activation"])
    observer = _checked(records["observer"], expected["observer"])
    state = observer["rows"][str(step)]
    review = expected["plan"]["sha256"]
    need(
        observer["read_only"] is True
        and observer["training"] is False
        and observer["source"] == expected["source"]
        and expected["source"]
        and state["policy"] == policy
        and type(state["step"]) is type(plan["step"]) is int
        and state["step"] == plan["step"] == step
        and state["split"] == plan["split"] == fixed.SPLIT
        and state["review"] == intent["review"] == review
        and intent["retry"] is False
        and plan["training"] is False
        and type(plan["max_launches"]) is int
        and plan["max_launches"] == 1
        and not state.get("errors")
        and type(state["complete"]) is bool,
        "different evaluation",
    )
    host = _checked(records["status"], state["evidence"])
    seen = _stamp(host["observed"])
    issued = _stamp(intent["issued"])
    need(
        host["review"] == review
        and host["identity"] == plan["host"]
        and host["desired"]
        and host["recorded"]
        and host["keeper"]["keeper_pid"] == plan["owner"]["keeper_pid"]
        and host["keeper"]["job_id"] == plan["manifest"]["id"]
        and issued <= seen <= _stamp(plan["deadline"])
        and seen == _stamp(state["observed"])
        and seen <= _stamp(now) + 5,
        "different owner or invalid observation window",
    )
    single = "single" in expected
    if single:
        pins = expected["single"]
        _single_release(released, records, pins)
        _single_activation(records, pins, plan, intent, activation, state)
        _single_observer(observer, pins["schema"], state, host, now)

    stopped = bool(host["fault"] or host["keeper"]["error"])

    def progress_state(default, *, halted=False):
        if stopped or halted:
            return "stopped"
        if single and state["phase"] == "incomplete":
            return "interrupted" if state["check"] == "interrupted" else "incomplete"
        # A stopped observer cannot establish whether the evaluator also stopped.
        if single and observer["stopped"]:
            return "observation stopped"
        return default

    coverage = dict(
        checkpoint=step,
        planned=fixed.TOTAL,
        observed_unix=seen,
        graded=None,
        ungraded=None,
        score_verified=False,
        state=progress_state("waiting"),
    )
    if single:
        coverage["observer_stopped"] = observer["stopped"]
    row = host["summary"] if host["summary"] is not None else host["progress"]
    if row is None:
        need(not state["complete"], "missing terminal summary")
        return coverage, None
    progress = _stamp(row["observed_unix"])
    need(
        host["packed"]
        and host["replicas"] == 4
        and issued <= progress <= seen + 5
        and progress <= _stamp(now) + 5
        and all(row[k] == state[k] for k in ("graded", "successes", "ungraded")),
        "inconsistent evaluation progress",
    )
    counts = fixed.fixed_evaluation(
        split_bytes, row, step=step, policy=policy, parallel=16
    )
    coverage.update(
        graded=counts["graded"], ungraded=counts["ungraded"], progress_unix=progress
    )
    if not counts["complete"]:
        need(not state["complete"], "premature completion")
        if host["summary"] is not None:
            # A final summary can exhaust the roster with an ungraded case
            # even when the evaluator never set an explicit stop reason.
            active = host["active"]
            ref = active["summary"]
            payload = _canonical(row) + b"\n"
            need(
                state["phase"] == "incomplete"
                and active["phase"] == "incomplete"
                and state["check"] == "interrupted"
                and not row["current"]
                and type(ref["bytes"]) is int
                and ref["bytes"] == len(payload)
                and ref["sha256"] == _digest(payload),
                "unverified incomplete evaluation summary",
            )
            coverage["state"] = "stopped"
            return coverage, None
        coverage["state"] = progress_state("running", halted=row["stop"])
        return coverage, None
    if not state["complete"] or state["check"] is not None:
        coverage["state"] = progress_state("awaiting audit", halted=row["stop"])
        return coverage, None
    _terminal(records, expected, members, state, plan, host)
    coverage.update(state="verified", score_verified=True)
    return coverage, counts


def matched_evaluation(split_bytes, **panel):
    """Validate one supplied panel or raise ValueError for malformed evidence."""
    try:
        return _evaluate(split_bytes, **panel)
    except (
        KeyError,
        TypeError,
        IndexError,
        ArithmeticError,
        OSError,
        RecursionError,
        zlib.error,
    ) as exc:
        raise ValueError("invalid matched evaluation receipt") from exc


def compare_startup_plans(original, proposed, status, *, preview=False):
    """Compare normalized evaluation records before the first reset.

    The caller authenticates both plans and the stopped attempt independently.
    A match gives no score or permission to start another attempt.
    """
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None

    def identifier(value):
        return type(value) is str and value == value.strip() and bool(value)

    def zero(value):
        return type(value) is int and value == 0

    need(
        all(isinstance(record, dict) for record in (original, proposed, status)),
        "expected evaluation records",
    )
    review = original.get("review")
    manifest = original.get("manifest")
    need(
        identifier(review)
        and status.get("review") == proposed.get("predecessor") == review
        and identifier(manifest)
        and status.get("manifest") == manifest
        and identifier(proposed.get("manifest"))
        and proposed["manifest"] != manifest,
        "different predecessor or unchanged manifest",
    )
    for key in (
        "workflow",
        "host",
        "owner",
        "placement",
        "simulator",
        "result",
        "proof",
    ):
        need(
            identifier(original.get(key)) and proposed.get(key) == original[key],
            f"different evaluation {key}",
        )
    for plan in (original, proposed):
        need(
            type(plan.get("step")) is int
            and plan["step"] == 15
            and plan.get("split") == fixed.SPLIT
            and number(plan.get("deadline"))
            and plan["deadline"] > 0
            and type(plan.get("max_launches")) is int
            and plan["max_launches"] == 1
            and plan.get("training") is False,
            "expected the fixed policy 15 evaluation",
        )
    workers = original.get("workers")
    need(
        proposed["deadline"] == original["deadline"]
        and isinstance(workers, list)
        and len(workers) == 16
        and all(identifier(worker) for worker in workers)
        and proposed.get("workers") == workers,
        "different deadline or worker roster",
    )
    need(
        status.get("identity") == original["host"] and status.get("packed") is True,
        "unconfirmed host identity or packing",
    )
    counts = status.get("worker_counts")
    need(
        status.get("stopped") is True
        and "progress" in status
        and status["progress"] is None
        and "summary" in status
        and status["summary"] is None
        and status.get("workers_idle") is True
        and status.get("active") == [None] * 16
        and zero(status.get("pending"))
        and isinstance(counts, list)
        and len(counts) == 16
        and all(map(zero, counts))
        and zero(proposed.get("previous_resets")),
        "expected a stopped attempt with no reset activity",
    )
    need(
        zero(proposed.get("optimizer_calls"))
        and proposed.get("policy_ack") is False
        and proposed.get("retry") is False,
        "unexpected optimizer, acknowledgement or retry",
    )
    return "panel_unchanged"


def compare_rendered_prompt(records, *, expected, preview=False):
    """Check a rejected rendering against the original sampled prefix, offline.

    The caller authenticates the four normalized records and limits independently.
    Only an exact rejection with strictly positive headroom yields counts.
    """
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None

    def count(value, *, minimum=1):
        need(type(value) is int and value >= minimum, "invalid token or turn count")
        return value

    try:
        episode, sample, history, rejection = (
            _checked(records[name], expected[name])
            for name in ("episode", "sample", "history", "rejection")
        )
        for field in ("case", "policy"):
            value = expected[field]
            need(
                type(value) is str
                and value
                and value.strip() == value
                and all(
                    row[field] == value for row in (episode, sample, history, rejection)
                ),
                f"different evaluation {field}",
            )
        turns = count(episode["turns"])
        need(
            all(count(row["turns"]) == turns for row in (sample, history, rejection)),
            "different observation turn",
        )
        need(
            episode["status"] == "infrastructure"
            and episode["closed"] is True
            and count(episode["unresolved"], minimum=0) == 0
            and episode["grade"] is None
            and episode["reward"] is None
            and episode["retried"] is False
            and episode["continued"] is False,
            "expected an ungraded, closed episode",
        )
        budget = count(expected["budget"])
        need(
            count(history["request_limit"])
            == count(rejection["request_limit"])
            == count(rejection["reported_limit"])
            == budget
            and history["truncated"] is False
            and history["boundary_verified"] is True
            and rejection["bad_request"] is True
            and rejection["lower_bound"] is False,
            "unverified rendering rejection",
        )
        accepted = count(sample["total"])
        newline = count(sample["newline_tokens"], minimum=0)
        need(
            sample["usage_verified"] is True
            and sample["stopped"] is True
            and sample["eos"] is True
            and count(sample["prompt"]) + count(sample["completion"])
            == accepted
            <= budget
            and newline <= 1,
            "inconsistent accepted sample",
        )
        previous = count(history["tokens"])
        rejected = count(rejection["tokens"])
        render_limit = count(expected["render_limit"])
        model_limit = count(expected["model_limit"])
        need(
            previous < rejected and budget < rejected < render_limit <= model_limit,
            "unverified rendering limits",
        )
    except (KeyError, TypeError, IndexError, RecursionError, ArithmeticError) as exc:
        raise ValueError("incomplete prompt evidence") from exc

    # Retain the verified boundary newline when replacing the rendered history.
    suffix = rejected - previous + newline
    prompt = accepted + suffix
    need(prompt < budget, "no positive episode headroom")
    return dict(
        suffix_tokens=suffix, prompt_tokens=prompt, remaining_tokens=budget - prompt
    )


def _lineage_row(document, release, step, lineage_id):
    rows = document["steps"]
    need(
        release["scope"] == "GSPO"
        and type(release["step"]) is int
        and release["step"] == step
        and document["split"] == fixed.SPLIT
        and document["lineage_id"] == lineage_id
        and isinstance(rows, dict)
        and rows.keys() == {str(step)},
        "expected one fixed checkpoint",
    )
    row = rows[str(step)]
    policy = row["release"]["policy_reference"]
    refs = dict(
        policy_reference=policy,
        checkpoint_reference=release["checkpoint"],
        durable_reference=release["durable"],
        serving_ACK_reference=release["ack"],
    )
    need(
        type(row["step"]) is int
        and row["step"] == step
        and all(
            type(r["bytes"]) is int
            and r["bytes"] > 0
            and re.fullmatch("[a-f0-9]{64}", r["sha256"])
            for r in refs.values()
        )
        and policy["sha256"] == release["policy_sha256"]
        and _canonical(row["release"]) == _canonical(refs)
        and isinstance(row["result"], str)
        and row["result"].strip(),
        "different evaluation release",
    )
    return row


def compare_evaluation_lineage(
    previous, *, export, retention, records, expected, preview=False
):
    """Compare a saved step 17 evaluation lineage with its step 16 predecessor.

    Supply independently authenticated release, retention and export inputs and
    four pinned normalized records. This check neither activates nor grades a panel.
    """
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None

    from .pear_checkpoint_ingestion import compare_retained_observations
    from .pear_matched_libero import compare_export_inventory

    try:
        released = export["released"]
        inventory = compare_export_inventory(**export, preview=True)
        progress = compare_retained_observations(**retention, preview=True)
        index = retention["index"]
        need(
            progress == dict(queue_through=17, index_step=17)
            and index["checkpoint"] == released["checkpoint"]["sha256"]
            and index["prior"] == previous["checkpoint"]["sha256"]
            and index["prior"] != index["checkpoint"],
            "missing or different retained release",
        )
        prior, current, seal, capture = (
            _checked(records[k], expected[k])
            for k in ("prior", "current", "seal", "capture")
        )
        run = expected["lineage_id"]
        need(isinstance(run, str) and run.strip(), "missing lineage")
        old = _lineage_row(prior, previous, 16, run)
        new = _lineage_row(current, released, 17, run)
        need(
            re.fullmatch("[a-f0-9]{64}", prior["settings"])
            and prior["settings"] == current["settings"]
            and _canonical(new["previous_policy"])
            == _canonical(old["release"]["policy_reference"])
            and previous["policy_sha256"] != released["policy_sha256"]
            and new["result"] != old["result"]
            and new["release"]["policy_reference"]["bytes"] == len(export["policy"])
            and isinstance(new["model"], str)
            and new["model"].strip()
            and new["model"] == released["served_id"],
            "different settings, policy parent or result identity",
        )
        need(
            type(seal["step"]) is type(seal["completed_updates"]) is int
            and seal["step"] == 17
            and seal["completed_updates"] == 10
            and seal["replay"] is False
            and seal["parent"] != seal["update"]
            and all(
                re.fullmatch("[a-f0-9]{64}", seal[k])
                for k in ("parent", "update", "service")
            )
            and new["parent"] == seal["parent"]
            and _canonical(new["release"]) == _canonical(seal["release"]),
            "different terminal release",
        )
        need(
            capture["read_only"] is True
            and capture["errors"] == []
            and type(capture["step"]) is int
            and capture["step"] == 17
            and _canonical(capture["index"]) == _canonical(index)
            and _canonical(capture["release"]) == _canonical(new["release"])
            and all(capture[k] == seal[k] for k in ("parent", "update", "service"))
            and _stamp(capture["observed"]) >= _stamp(seal["released"]),
            "different or stale retained observation",
        )
        need(
            capture["metadata_only"] is True
            and capture["stopped"] is False
            and capture["prior_output"] is False
            and capture["result"] == new["result"]
            and capture["fingerprint"] == new["fingerprint"] == released["fingerprint"]
            and _canonical(capture["bundle"])
            == _canonical(new["bundle"])
            == _canonical(released["inference_bundle"])
            and _canonical(capture["inventory"]) == _canonical(inventory),
            "held, reused or inconsistent export evidence",
        )
        return dict(previous=16, checkpoint=17)
    except (
        KeyError,
        TypeError,
        IndexError,
        ArithmeticError,
        OSError,
        RecursionError,
    ) as exc:
        raise ValueError("incomplete evaluation lineage") from exc
