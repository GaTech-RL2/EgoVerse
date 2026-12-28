"""Read-only checks for observed CP14 and successor update metadata.

The caller must supply trusted parent, owner and attempt bindings. The
projection has no scheduler client and never dereferences publication URIs.
"""

import base64
import json
import math
import re
from hashlib import sha256
from pathlib import Path


def need(value, reason):
    if not value:
        raise ValueError(reason)


def sha(raw):
    return sha256(raw).hexdigest()


def enc(v):
    return (
        json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def validate(row, parent, b, owner, now, step):
    """Check the current observation against independently supplied attempt bindings."""
    need(
        type(step) is int
        and step > 0
        and type(now) in (int, float)
        and math.isfinite(now)
        and type(row["observed_unix"]) in (int, float)
        and 0 < row["observed_unix"]
        and b["EXPECTED_PARENT"] == parent["parent"],
        "wrong observation time or parent",
    )
    x = row["successor_update"]
    v = row["journal"]
    need(
        row["read_only"] is True
        and row["errors"] == []
        and row["identity"] == owner["identity"]
        and -5 <= now - row["observed_unix"] <= 180
        and row["history"] == sha(enc(parent["history"]))
        and v["context"]
        == parent["parent"]["context"]
        == b["EXPECTED_PARENT"]["context"]
        and v["stages"]["collection"]["status"] == "completed"
        and type(x["step"]) is int
        and x["step"] == step == v["context"]["incoming_step"] + 1
        and x["update_id"] == b["UID"] == parent["parent"]["current_update_id"]
        and x["effect_id"] == sha(enc(dict(update_id=b["UID"], stage="gradient")))
        and x["key"] == b["KEY"] == owner["key"]
        and x["attempt_id"] == b["ATTEMPT"]
        and x["settings_sha256"] == b["SETTINGS"]
        and x["request_plan_reference"] == b["PLAN_REF"]
        and x["gradient_request_reference"] == b["REQUEST"]
        and x["dispatch_reference"] == b["DISPATCH"]
        and x["incoming"] == parent["parent"]["incoming_checkpoint_reference"]
        and x["layout"] == parent["parent"]["layout_reference"]
        and x["loss"] == b["LOSS_REF"]
        and x["cohort"] == b["ORIGINAL_COHORT"]
        and type(x["generated_tokens"]) is int
        and x["generated_tokens"] == b["COUNT"] > 0
        and row["verified_inputs"]["index"]["sha256"] == b["INDEX"]
        and row["verified_inputs"]["audit"] == b["PUBLISHED_AUDIT"],
        "unverified attempt or ledger",
    )
    return coherent(row)


PHASES = (
    "authorized",
    "aggregating",
    "released",
    "gradient_complete",
    "adam_intent",
    "adam_returned",
    "checkpoint",
    "serving_ack",
)


def full(h):
    return isinstance(h, str) and re.fullmatch("[a-f0-9]{64}", h)


def coherent(row):
    x = row["successor_update"]
    phase = x["phase"]
    pos = PHASES.index(phase)
    n = x["batch_acks"]
    a = x["ack_sha256s"]
    need(
        type(a) is list
        and type(n) is int
        and 0 <= n == len(a) == len(set(a)) <= 16
        and all(full(h) for h in a)
        and (pos == 0 and n == 0 or pos == 1 and n > 0 or pos > 1 and n == 16)
        and type(x["released"]) is int
        and x["released"] == (32 if pos >= 2 else 0)
        and type(x["adam_returned"]) is int
        and x["adam_returned"] == int(pos >= 5),
        "wrong progress counts",
    )
    for since, field in (
        (2, "release"),
        (3, "final_plan"),
        (4, "adam_started"),
        (5, "adam_returned"),
        (6, "checkpoint"),
        (6, "commit_artifact"),
        (7, "serving_ack"),
        (7, "serving_artifact"),
        (7, "policy"),
    ):
        name = field + "_sha256"
        need(
            full(x.get(name)) if pos >= since else name not in x,
            "inconsistent " + field,
        )
    stages = row["journal"]["stages"]
    for name, at in [("collection", 0), ("gradient", 3), ("commit", 6), ("serving", 7)]:
        status = stages[name]["status"]
        need(
            status == "completed" if pos >= at else status in ("waiting", "running"),
            "stale or wrong stage " + name,
        )
    if row["advance"] is not None:
        nxt = row["next_context"]
        record = row["collection_spec"]
        need(
            type(record["base64"]) is str
            and len(record["base64"]) <= 4 * (((2 << 20) + 2) // 3),
            "oversized collection spec",
        )
        body = base64.b64decode(record["base64"], validate=True)
        ref = record["reference"]
        cfg = json.loads(body)
        need(
            ref["bytes"] == len(body) <= 2 << 20
            and ref["sha256"] == sha(body)
            and Path(ref["uri"])
            == Path(x["cohort"]["uri"]).parents[1] / "collection/spec-original.json"
            and cfg["initial_checkpoint_step"] == x["step"] - 1
            and cfg["initial_checkpoint_reference"]
            == row["journal"]["context"]["checkpoint_reference"]
            and cfg["policy_identity_reference"]
            == row["journal"]["context"]["policy_reference"]
            and cfg["cohort_id"] == Path(x["cohort"]["uri"]).stem,
            "unrelated source spec",
        )
        need(
            pos == 7
            and nxt
            == dict(
                row["journal"]["context"],
                incoming_step=x["step"],
                checkpoint_reference=nxt["checkpoint_reference"],
                policy_reference=nxt["policy_reference"],
            )
            and nxt["checkpoint_reference"]["sha256"] == x["checkpoint_sha256"]
            and nxt["policy_reference"]["sha256"] == x["policy_sha256"]
            and full(row["advance"]["advance_event"]["sha256"])
            and full(row["advance"]["durable"]["sha256"])
            and type(row["advance"]["durable_unix"]) in (int, float)
            and 0 < row["advance"]["durable_unix"] <= row["observed_unix"] + 5,
            "different advance",
        )
    else:
        need(
            row["next_context"] is None and row.get("collection_spec") is None,
            "unexpected new context",
        )
    return x


def forward(old, row):
    """All existing durable markers, launch references and ACKs are immutable."""
    x = coherent(row)
    if old is None:
        return
    y = coherent(old)
    need(
        old["identity"] == row["identity"]
        and old["verified_inputs"] == row["verified_inputs"]
        and old["history"] == row["history"]
        and old["journal"]["context"] == row["journal"]["context"]
        and old["observed_unix"] <= row["observed_unix"]
        and PHASES.index(y["phase"]) <= PHASES.index(x["phase"])
        and x["ack_sha256s"][: y["batch_acks"]] == y["ack_sha256s"]
        and all(
            x[k] == v
            for k, v in y.items()
            if k
            not in ("phase", "ack_sha256s", "batch_acks", "released", "adam_returned")
        )
        and (
            old["advance"] is None
            or (
                old["advance"] == row["advance"]
                and old["next_context"] == row["next_context"]
                and old["collection_spec"] == row["collection_spec"]
            )
        ),
        "regressed or replaced training receipt",
    )


def project(row, *, parent, bindings, owner, step, now, previous=None):
    """Count only acknowledged WORLD32 work and actual optimizer returns."""
    x = validate(row, parent, bindings, owner, now, step)
    forward(previous, row)
    return dict(
        step=step,
        observed_unix=row["observed_unix"],
        tokens=x["generated_tokens"],
        phase=x["phase"],
        batches=x["batch_acks"],
        backwards=32 * x["batch_acks"],
        released=x["released"],
        adam=x["adam_returned"],
        checkpoint="checkpoint_sha256" in x,
        serving_ack="serving_ack_sha256" in x,
        advanced=row["advance"] is not None,
    )


def compare_status(before, after, *, ledger, expected_journal, preview=False):
    """Compare two saved status summaries against an independent ledger projection.

    The caller authenticates both observations and the journal ID separately.
    No file is opened and the result contains only the usual aggregate fields.
    """
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None
    need(
        type(expected_journal) is str and expected_journal.strip(),
        "missing independent journal ID",
    )
    report = project(**ledger)
    key = ledger["owner"]["key"]
    need(
        type(key) is str and key.strip() and type(report["phase"]) is str,
        "invalid attempt key or phase",
    )
    expected = {
        "journal": expected_journal,
        "key": key,
        "target": report["step"],
        "latest_verified_release": report["step"] - 1,
        "phase": report["phase"],
        "batches": report["batches"],
        "backwards": report["backwards"],
        "adam": report["adam"],
    }
    for observation in (before, after):
        need(
            type(observation) is dict
            and observation.keys() == expected.keys()
            and all(
                type(observation[name]) is type(value) and observation[name] == value
                for name, value in expected.items()
            ),
            "status differs from the expected journal or ledger progress",
        )
    return report


def service_window(*, ledger, expires_at, step=16, preview=False):
    """Check a saved step 16 or 17 observation against an independent expiration time.

    The caller authenticates the ledger inputs and the two clock readings.
    A match returns aggregate progress and cannot authorize serving.
    """
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None

    need(type(step) is int and step in (16, 17), "expected service step 16 or 17")
    row = ledger["row"]
    update = row["successor_update"]
    need(
        type(update["phase"]) is str and update["phase"] in PHASES[1:-1],
        f"outside the step {step} service window",
    )
    acks = update["ack_sha256s"]
    need(
        type(acks) is list and all(type(value) is str for value in acks),
        "invalid batch acknowledgements",
    )
    report = project(**ledger)
    now = ledger["now"]
    need(
        type(expires_at) in (int, float)
        and math.isfinite(expires_at)
        and report["observed_unix"] <= now < expires_at,
        "future observation or expired window",
    )
    need(
        report["step"] == step
        and 13 <= report["batches"] <= 16
        and row["journal"]["stages"]["serving"]["status"] == "waiting",
        f"outside the step {step} service window",
    )
    return report


def journal_read_sizes(records, *, journal_root, expected, preview=False):
    """Compare an ordered capture with independent file references.

    All paths are relative labels. The caller authenticates file type, link
    and stability observations separately. No paths are opened or resolved.
    """
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None

    def relative(label):
        return type(label) is str and all(
            part not in (".", "..") and re.fullmatch(r"[\w.-]+", part)
            for part in label.split("/")
        )

    need(relative(journal_root), "invalid journal root")
    need(
        type(records) in (list, tuple)
        and type(expected) in (list, tuple)
        and 0 < len(records) == len(expected) <= 512,
        "incomplete or excessive metadata reads",
    )
    state = journal_root + "/state"
    total = 0
    for record, ref in zip(records, expected):
        need(
            type(record) is dict
            and record.keys() == {"path", "body", "regular", "symlink_free", "stable"}
            and type(ref) is dict
            and ref.keys() - {"limit"} == {"path", "bytes", "sha256"},
            "invalid metadata record or reference",
        )
        path = record["path"]
        need(
            relative(path)
            and path.endswith(".json")
            and path.rsplit("/", 1)[-1] != ".json"
            and type(ref["path"]) is str
            and ref["path"] == path,
            "invalid or mismatched metadata path",
        )
        need(
            record["regular"] is True
            and record["symlink_free"] is True
            and record["stable"] is True,
            "unsafe metadata capture",
        )
        directory, _, name = path.rpartition("/")
        large = (directory == state and name == "state.json") or (
            directory == state + "/events" and re.fullmatch(r"[0-9]{8}\.json", name)
        )
        ceiling = (4 if large else 2) << 20
        limit = ref.get("limit", ceiling)
        body = record["body"]
        need(
            type(body) is bytes
            and type(limit) is int
            and 0 < len(body) <= min(limit, ceiling)
            and total + len(body) <= 48 << 20,
            "metadata size outside budget",
        )
        need(
            type(ref["bytes"]) is int
            and ref["bytes"] == len(body)
            and type(ref["sha256"]) is str
            and ref["sha256"] == sha(body),
            "metadata reference mismatch",
        )
        total += len(body)
    return {"reads": len(records), "bytes": total}
