"""Pure CP7 successor checks and evaluation selection, with no execution interface."""

import base64
import gzip
import hashlib
import io
import json
import re
from collections import Counter
from datetime import datetime, timezone

from .pear_collection_metrics import TARGETS, need, number
from .pear_fixed_evaluation import split_roster


def decode(record):
    """Read bounded, digest-checked JSON directly from an inline gzip receipt."""
    return json.loads(_record_bytes(record))


def _record_bytes(record):
    ref = record["reference"]
    size = ref["bytes"]
    need(
        type(size) is int
        and 0 < size <= 32_000_000
        and len(record["gzip"]) <= 44_000_000,
        "oversized record",
    )
    blob = base64.b64decode(record["gzip"], validate=True)
    with gzip.GzipFile(fileobj=io.BytesIO(blob)) as stream:
        raw = stream.read(size + 1)
    need(
        len(raw) == size and hashlib.sha256(raw).hexdigest() == ref["sha256"],
        "artifact digest mismatch",
    )
    return raw


def collected_state(raw, *, sha256, step):
    """Decode a pinned native capture. The caller still checks the sampled policy."""
    need(
        len(raw) <= 16_000_000 and hashlib.sha256(raw).hexdigest() == sha256,
        "changed snapshot",
    )
    capture = json.loads(raw)["successor"]
    need(capture["step"] == step and capture["status"] == "captured", "missing capture")
    return decode(capture["records"]["state"])


def check_reservations(
    split_bytes, configs, *, inventory_sha256, groups, dispatches, history
):
    """Apply the prospective training exclusion to reset IDs and scene aliases."""
    reserved, members = split_roster(split_bytes)
    digest = history["inventory_binding_sha256"]
    need(
        digest == inventory_sha256
        and re.fullmatch("[0-9a-f]{64}", digest)
        and len(configs) == 2012,
        "Frozen inventory binding required",
    )
    scenes = {name: configs[name]["scene_sha256"] for name in reserved}
    need(
        all(scenes[k] == v["scene_sha256"] for k, v in members.items()),
        "Evaluation scene changed",
    )
    excluded = frozenset(scenes.values())
    _state_check(groups, dispatches, history, excluded, reserved, configs)


def _allow(group, scenes, reserved):
    need(
        group["config_id"] not in reserved and group["scene_sha256"] not in scenes,
        "Reserved reset or scene",
    )


def _state_check(groups, dispatches, history, scenes, reserved, configs):
    actual = Counter(history["reset_dispatches"])
    for uid, g in groups.items():
        _allow(g, scenes, reserved)
        need(g["group_uid"] == uid, "Group identity")
        c = configs[g["config_id"]]
        need(
            g["scene_sha256"] == c["scene_sha256"] and g["suite"] == c["suite"],
            "Wrong scene or suite",
        )
        actual[g["config_id"]] += 1
        for draw in g.get("episodes", []):
            _allow(draw, scenes, reserved)
            need(
                all(
                    draw[k] == g[k]
                    for k in (
                        "suite",
                        "group_uid",
                        "config_id",
                        "scene_sha256",
                        "policy_snapshot_sha256",
                    )
                ),
                "Episode crossed reset or policy",
            )
    need(
        dict(actual) == dict(dispatches),
        "Dispatch counts must equal inherited counts plus new draws",
    )


def publication_counts(
    value, record, first, after, release, *, policy_step, expected_witness
):
    """Project folder activity. Only the verified publication admits all 512 episodes."""
    need(type(policy_step) is int and policy_step >= 7, "invalid policy step")
    w = value["witness"]
    need(
        value["read_only"] is True
        and value["identity"] == record["identity"] == release["active_service"]
        and value["update"] == release["update"]
        and value["stages"]
        == dict(
            collection="running",
            gradient="waiting",
            commit="waiting",
            serving="waiting",
            evaluation="waiting",
        )
        and first - 5 <= value["observed"] <= after + 5
        and 0 <= after - first <= 60
        and all(value["child"][f] == record["CHILD"][f] for f in ("pid", "birth"))
        and all(value["controller"][f] == record["OWNER"][f] for f in ("pid", "birth")),
        "collector owner or journal changed",
    )
    need(
        w
        and w["policy"] == release["policy"]["sha256"]
        and w["checkpoint"] == release["checkpoint"]["sha256"]
        and w["count"] == 512
        and w["groups"] == 64
        and type(w["tokens"]) is int
        and 512 <= w["tokens"] <= 512 * 256000,
        "await the original selection witness",
    )
    need(
        w == expected_witness
        and -5 <= value["observed"] - value["controller_time"] <= 120,
        "changed selection",
    )
    counts = [
        value["folders"].get(k, {}).get("count", 0)
        for k in ("learner-episodes", "sampler-heads", "freeze-verification")
    ]
    need(all(type(v) is int and 0 <= v <= 512 for v in counts), "invalid count")
    return dict(
        learner_records=counts[0],
        sampler_heads=counts[1],
        freeze_records=counts[2],
        selected=512,
        original_tokens=w["tokens"],
        authority=False,
        publication_verified=False,
        observed=value["observed"],
        policy=policy_step,
        step=policy_step + 1,
    )


def published(output, receipt, *, update, previous_cohort_sha256):
    """Recheck the selection proof against the original completion receipt."""
    need(
        output["phase"] == "collection_published" and not output.get("fault"),
        "collection incomplete",
    )
    proof = output["verified_512"]
    reference = proof["receipt"]
    need(
        len(receipt) == reference["bytes"]
        and hashlib.sha256(receipt).hexdigest() == reference["sha256"]
        and {k: v for k, v in proof.items() if k != "receipt"} == json.loads(receipt),
        "unbound receipt",
    )
    need(
        proof["verified"] is True
        and proof["episodes"] == 512
        and proof["optimizer_calls"] == 0
        and proof["groups"] == TARGETS
        and type(proof["tokens"]) is int
        and 512 <= proof["tokens"] <= 512 * 256000
        and proof["marker"] == output["completed"]
        and proof["marker"]["update"] == update
        and proof["cohort"] == proof["marker"]["cohort"]
        and proof["cohort"]["sha256"] != previous_cohort_sha256,
        "incomplete or reused cohort",
    )
    return proof


def recovered_publication(
    terminal,
    output,
    receipt,
    *,
    update,
    previous_cohort_sha256,
    preview=False,
):
    """Compare an authenticated terminal observation with a separate publication.

    Supply opaque identities from the same failed attempt and its recovery.
    This comparison never promotes the observation or changes either record.
    """
    need(type(preview) is bool, "literal preview flag")
    if not preview:
        return None

    proof = published(
        output, receipt, update=update, previous_cohort_sha256=previous_cohort_sha256
    )
    identities = (
        "attempt",
        "original_fault",
        "evidence",
        "physical_evidence",
        "physical_approval",
    )
    need(
        terminal.get("phase") == "collection_terminal_pending_verification"
        and all(
            type(terminal.get(k)) is str
            and terminal[k].strip()
            and terminal[k] == output.get(k)
            for k in identities
        )
        and all(
            row.get("retry") is False
            and type(row.get("replayed_draws")) is int
            and row["replayed_draws"] == 0
            and (row.get("fault") is None or row["fault"] is False)
            for row in (terminal, output)
        ),
        "different attempt, failure or recovery",
    )

    def canonical(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)

    recorded = {k: v for k, v in proof.items() if k != "receipt"}
    need(
        canonical(recorded) == canonical(json.loads(receipt)),
        "receipt field types differ",
    )
    event = terminal.get("event")
    marker = proof["marker"]
    need(
        isinstance(event, dict)
        and event
        and canonical(event) == canonical(proof.get("event"))
        and canonical(terminal.get("completed"))
        == canonical(output["completed"])
        == canonical(marker)
        and type(marker.get("optimizer_calls")) is int
        and marker["optimizer_calls"] == 0,
        "different terminal event or completion marker",
    )
    observed = terminal.get("observed")
    verified = proof.get("observed")
    need(
        all(number(t) and t >= 0 for t in (observed, output.get("observed"), verified))
        and output["observed"] == observed
        and verified >= observed - 5,
        "different observation or premature verification",
    )
    return "evidence_consistent"


def compare_published_storage(
    terminal,
    output,
    receipt,
    storage,
    *,
    expected,
    update,
    previous_cohort_sha256,
    preview=False,
):
    """Compare a recovered publication with a separately authenticated storage read."""
    need(type(preview) is bool, "literal preview flag")
    if not preview:
        return None
    need(
        type(receipt) is bytes
        and type(update) is str
        and update.strip()
        and type(previous_cohort_sha256) is str
        and re.fullmatch("[0-9a-f]{64}", previous_cohort_sha256),
        "expected original receipt, update and prior cohort digest",
    )
    recovered_publication(
        terminal,
        output,
        receipt,
        update=update,
        previous_cohort_sha256=previous_cohort_sha256,
        preview=True,
    )
    proof = output["verified_512"]
    need(
        isinstance(storage, dict)
        and isinstance(expected, dict)
        and storage.get("read_only") is storage.get("stable") is True
        and all(
            type(r.get("optimizer_calls")) is int and r["optimizer_calls"] == 0
            for r in (proof, storage)
        ),
        "expected a stable read without optimizer calls",
    )
    need(
        all(
            type(expected.get(k)) is str
            and expected[k].strip()
            and storage.get(k) == expected[k]
            for k in ("identity", "journal", "cohort_sha256")
        )
        and output.get("next_journal") == expected["journal"]
        and re.fullmatch("[0-9a-f]{64}", expected["cohort_sha256"])
        and proof["cohort"]["sha256"] == expected["cohort_sha256"],
        "different service, journal or cohort",
    )
    need(
        type(proof["episodes"]) is int
        and all(
            type(row.get("tokens")) is int and row["tokens"] == proof["tokens"]
            for row in (storage, expected)
        )
        and all(
            row.get("groups") == TARGETS
            and all(type(n) is int for n in row["groups"].values())
            for row in (storage, proof)
        ),
        "different episode, group or token counts",
    )

    def ids(row, key):
        values = row.get(key)
        need(
            isinstance(values, list)
            and values
            and all(type(uid) is str and uid.strip() for uid in values)
            and len(values) == len(set(values)),
            "missing or repeated ID",
        )
        return values

    order = ids(storage, "order")
    history = ids(expected, "prior_episode_ids")
    need(
        len(order) == proof["episodes"]
        and order == expected.get("order")
        and set(ids(storage, "predecessors")) == set(ids(expected, "predecessors"))
        and type(storage.get("historical_draws")) is int
        and storage["historical_draws"] == len(history)
        and type(storage.get("overlap")) is int
        and storage["overlap"] == 0
        and set(history).isdisjoint(order),
        "changed episode order, predecessors or historical overlap",
    )
    return "storage_consistent"


def compare_selected_histories(
    terminal,
    output,
    receipt,
    storage,
    history,
    *,
    expected,
    update,
    previous_cohort_sha256,
    preview=False,
):
    """Check per-suite totals for the filtered cohort against original selected draws."""
    need(type(preview) is bool, "literal preview flag")
    if not preview:
        return None
    compare_published_storage(
        terminal,
        output,
        receipt,
        storage,
        expected=expected,
        update=update,
        previous_cohort_sha256=previous_cohort_sha256,
        preview=True,
    )
    need(
        isinstance(history, dict)
        and history.get("read_only") is True
        and type(history.get("tokens")) is int
        and history["tokens"] == expected["tokens"]
        and all(
            type(history.get(k)) is int and history[k] == 0
            for k in ("model_calls", "optimizer_calls")
        )
        and all(
            history.get(k) == expected[k]
            for k in ("identity", "journal", "cohort_sha256")
        ),
        "different or active history observation",
    )
    order = storage["order"]
    selected, rows = expected.get("selected"), history.get("rows")
    need(
        isinstance(selected, dict)
        and selected.keys() == set(order)
        and isinstance(rows, list)
        and len(rows) == len(order),
        "incomplete selected histories",
    )
    totals = {
        suite: dict(episodes=0, successes=0, inputs=0, generated=0) for suite in TARGETS
    }
    for uid, row in zip(order, rows, strict=True):
        original = selected[uid]
        need(
            isinstance(row, dict)
            and row.get("episode_id") == uid
            and isinstance(original, dict),
            "missing or reordered history",
        )
        suite, success = row.get("suite"), row.get("success")
        inputs, generated = row.get("inputs"), row.get("generated")
        need(
            type(suite) is str
            and suite in totals
            and suite == original.get("suite")
            and type(success) is type(original.get("success")) is int
            and success in (0, 1)
            and success == original["success"]
            and type(inputs) is type(generated) is int
            and 0 < generated <= inputs <= 256000,
            "different selected draw or invalid token counts",
        )
        total = totals[suite]
        total["episodes"] += 1
        total["successes"] += success
        total["inputs"] += inputs
        total["generated"] += generated
    saved = history.get("by_suite")
    need(
        all(totals[s]["episodes"] == 8 * n for s, n in TARGETS.items())
        and sum(t["generated"] for t in totals.values()) == expected["tokens"]
        and saved == totals
        and all(type(n) is int for t in saved.values() for n in t.values()),
        "different suite totals or published token count",
    )
    return "selected_histories_consistent"


def slim(r):
    return {k: r[k] for k in ("sha256", "uri", "bytes")}


def _durable_fields(pairs):
    # The default JSON decoder would let a later count hide an earlier one.
    fields = {}
    for name, value in pairs:
        if name == "completed_updates":
            need(name not in fields, "duplicate completed update count")
        fields[name] = value
    return fields


def release(step, prev, records, obs, *, lineage, model, revision, checkpoint_sha256):
    """Reconcile six sealed records against one journal update and its predecessor.

    The returned structure is for private chaining. It contains checkpoint references.
    """
    need(
        type(step) is int
        and step >= 8
        and all(isinstance(x, str) and x for x in (lineage, model, revision)),
        "missing release identity",
    )
    refs = {
        k: slim(records[k]["reference"])
        for k in ["commit", "serving", "ACK", "policy", "checkpoint", "durable"]
    }

    def get(k):
        if k == "durable":
            return json.loads(
                _record_bytes(records[k]), object_pairs_hook=_durable_fields
            )
        return decode(records[k])

    commit, serve, ack, policy, cp, durable = map(get, refs)
    need(
        isinstance(durable, dict)
        and type(durable.get("completed_updates")) is int
        and durable["completed_updates"] == step - 7,
        "wrong completed update count",
    )
    journal = obs["readback"]["journal"]
    ctx = journal["context"]
    ref = refs["checkpoint"]
    parent = commit["context"]
    need(
        obs["readback"]["read_only"] is True
        and obs["readback"]["errors"] == []
        and obs["commit"] == commit
        and obs["serving"] == serve
        and serve["context"] == parent
        and parent["lineage_id"] == ctx["lineage_id"] == policy["lineage_id"] == lineage
        and parent["incoming_step"] == prev["step"] == step - 1
        and ctx["incoming_step"] == step
        and parent["checkpoint_reference"] == prev["checkpoint"]
        and parent["policy_reference"]["sha256"]
        == prev["policy_sha256"]
        == ack["previous_policy_snapshot_sha256"]
        and policy["previous_policy_reference"] == parent["policy_reference"],
        "journal or parent mismatch",
    )
    update = journal["completed_updates"][durable["previous_update_id"]]
    need(
        update["context"] == parent
        and update["commit"] == refs["commit"]
        and update["serving"] == refs["serving"],
        "journal stage mismatch",
    )
    need(
        commit["stage"] == "commit"
        and serve["stage"] == "serving"
        and commit["passed"] is True
        and serve["passed"] is True
        and commit["complete_unmerged_checkpoint_verified"] is True
        and serve["exact_ACK_verified"] is True
        and cp["qualification_only"] is False
        and policy["qualification_only"] is False
        and ack["qualification_only"] is False
        and type(cp["optimizer_calls"]) is type(commit["optimizer_calls"]) is int
        and cp["optimizer_calls"] == commit["optimizer_calls"] == 1
        and policy["model"] == model
        and policy["model_revision"] == revision
        and durable["actual_Adam"]
        == policy["logical_step"]
        == commit["logical_step"]
        == ack["adapter_step"]
        == cp["logical_step"]
        == step
        and durable["context"] == ctx,
        "update not completed",
    )
    need(
        all(
            d["checkpoint_reference"] == ref
            for d in (serve, commit, ctx, policy, ack, durable)
        )
        and ctx["policy_reference"]
        == refs["policy"]
        == serve["policy_reference"]
        == ack["policy_reference"]
        == durable["serving_policy_reference"]
        and serve["ACK_reference"] == refs["ACK"] == durable["parent_ACK_reference"]
        and durable["serving_artifact_reference"] == refs["serving"]
        and ack["policy_snapshot_sha256"] == refs["policy"]["sha256"],
        "release mismatch",
    )
    need(ref["sha256"] == checkpoint_sha256, "unexpected checkpoint")
    if step > 8:
        # A commit stores a relative filename, the next commit resolves its full URI.
        need(
            all(
                cp["incoming_checkpoint_reference"][k] == prev["weights"][k]
                for k in ("sha256", "bytes")
            ),
            "wrong incoming named weights",
        )
    need(
        policy["served_model"] == ack["served_model"]
        and policy["inference_fingerprint_sha256"]
        == ack["inference_fingerprint_sha256"]
        and policy["inference_bundle_reference"] == ack["inference_bundle_reference"],
        "serving fingerprint mismatch",
    )
    return dict(
        step=step,
        scope="GSPO",
        checkpoint=ref,
        policy_sha256=refs["policy"]["sha256"],
        fingerprint=ack["inference_fingerprint_sha256"],
        inference_bundle=ack["inference_bundle_reference"],
        served_id=ack["served_model"],
        weights=cp["unmerged_checkpoint_reference"],
        durable=refs["durable"],
        ack=refs["ACK"],
        released_utc=datetime.fromtimestamp(
            durable["observed"], timezone.utc
        ).isoformat(),
    )


def evaluation_order(step):
    # Keep the chronological journal intact. Sort only the presentation and eligible choices.
    if step in (7, 8, 9):
        return (0, step)
    if step > 9:
        return (1, -step)
    return (2, 0 if step == 0 else 7 - step)


def next_case(jobs, tasks, *, attempted, models, held_steps=(), held_tasks=()):
    """Plan one unissued DeepSWE case. The caller supplies the frozen task order.

    Attempt keys are pairs of checkpoint SHA and task ID. An unresolved worker
    blocks the choice. A returned plan has no ability to launch or retry work.
    """
    jobs = [j for j in jobs if j["benchmark"] == "deepswe"]
    if any(j["state"] in ("running", "needs_reconciliation") for j in jobs):
        return None
    need(
        len(tasks) == len(set(tasks)) and len(jobs) == len({j["step"] for j in jobs}),
        "duplicate job or case",
    )
    choices = []
    for job in jobs:
        step = job["step"]
        model = job.get("endpoint_model") or models.get(step)
        if (
            step in held_steps
            or not model
            or job["state"] not in ("queued", "infrastructure_error")
        ):
            continue
        digest = job["checkpoint_sha256"]
        need(
            type(step) is int and step >= 0 and re.fullmatch("[0-9a-f]{64}", digest),
            "bad checkpoint",
        )
        for rank, task in enumerate(tasks):
            if task not in held_tasks and (digest, task) not in attempted:
                group, order = evaluation_order(step)
                choices.append((group, rank, order, step, task, digest, model))
                break
    if not choices:
        return None
    _, _, _, step, task, digest, model = min(choices)
    return dict(step=step, task=task, model=model, sha256=digest)


def compare_retained_observations(
    queue, observations, *, index, expected, preview=False
):
    """Compare registered and latest observations without advancing a saved queue.

    The caller independently authenticates the ordered prefix, the final digests
    and any successor index. An index can be visible before the queue refreshes.
    """
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None

    def sequence(rows, size):
        return isinstance(rows, (list, tuple)) and len(rows) == size

    def numbered(row, step):
        return (
            isinstance(row, dict)
            and type(row.get("step")) is int
            and row["step"] == step
        )

    def digest(value):
        return type(value) is str and re.fullmatch("[0-9a-f]{64}", value)

    need(
        (sequence(queue, 17) or sequence(queue, 18))
        and isinstance(expected, dict)
        and sequence(expected.get("prefix"), 17)
        and sequence(expected.get("final"), 9)
        and sequence(observations, 9)
        and "index" in expected,
        "incomplete retention evidence",
    )
    for step, prior in enumerate(expected["prefix"]):
        row = queue[step]
        need(
            numbered(row, step)
            and numbered(prior, step)
            and digest(row.get("checkpoint"))
            and row == prior,
            "different registered release or queue order",
        )
        if step < 8:
            continue
        pair = observations[step - 8]
        need(numbered(pair, step), "missing or out-of-order observation")
        for field, pin in (
            ("registered", row.get("observation")),
            ("latest", expected["final"][step - 8]),
        ):
            body = pair.get(field)
            need(
                digest(pin)
                and type(body) is bytes
                and body
                and hashlib.sha256(body).hexdigest() == pin,
                f"different or missing {field} observation",
            )

    if index is None:
        need(expected["index"] is None and len(queue) == 17, "missing successor index")
    else:
        need(
            numbered(index, 17)
            and numbered(expected["index"], 17)
            and index == expected["index"]
            and index.get("prior") == queue[16]["checkpoint"]
            and digest(index.get("checkpoint"))
            and digest(index.get("evidence")),
            "unverified successor index or parent",
        )
        if len(queue) == 18:
            need(
                numbered(queue[17], 17) and queue[17] == index,
                "different queued successor",
            )
    return dict(queue_through=len(queue) - 1, index_step=None if index is None else 17)
