"""Read a saved native training capture and compare closed groups by policy.

Reports contain counts and rates only. A historical prefix is a descriptive
comparison of training populations, with no fixed-reset inference.
"""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

from .pear_checkpoint_ingestion import decode
from .pear_collection_metrics import need, number

LIB = "libero-pear-standard"
REASON = "procedural_reasoning"


def rate(rows):
    """Count ungraded outcomes separately from native failures."""
    need(
        all(
            type(r["successes"]) is type(r["graded"]) is int
            and 0 <= r["successes"] <= r["graded"] <= 8
            for r in rows
        ),
        "invalid denominator",
    )
    good = sum(r["successes"] for r in rows)
    total = sum(r["graded"] for r in rows)
    return dict(
        groups=len(rows),
        successes=good,
        graded=total,
        failures=total - good,
        ungraded=8 * len(rows) - total,
        pct=round(good * 100 / total, 3) if total else None,
    )


def _native(g, policy, ids):
    episodes = g["episodes"]
    need(
        len(episodes) == 8
        and all(type(e["sample_index"]) is int for e in episodes)
        and {e["sample_index"] for e in episodes} == set(range(8)),
        "incomplete group",
    )
    graded = []
    for e in episodes:
        uid = e["episode_id"]
        need(
            type(uid) is str
            and uid
            and uid not in ids
            and e["policy_snapshot_sha256"] == policy
            and e["group_uid"] == g["group_uid"]
            and e["config_id"] == g["config_id"]
            and e["suite"] == g["suite"]
            and e["is_training_data"] is True
            and e["qualification_only"] is e["diagnostic_only"] is False,
            "wrong episode population",
        )
        ids.add(uid)
        reward = e["native_reward"]
        if e["status"] == "native_complete":
            need(
                e["native_close_completed"] is True
                and number(reward)
                and reward in (0, 1),
                "missing verdict",
            )
            graded.append(int(reward))
        else:
            need(
                e["status"] == "infrastructure_error" and reward is None,
                "ungraded with reward",
            )
    flags = g["filter"]
    need(
        flags["infrastructure_errors_are_rewards"] is False
        and type(flags["usable"]) is bool
        and (not flags["usable"] or len(graded) == 8 and len(set(graded)) == 2),
        "filter or grade mismatch",
    )
    return dict(
        config=g["config_id"],
        graded=len(graded),
        successes=sum(graded),
        usable=flags["usable"],
    )


def observe(raw, *, archive_sha256, request, step):
    """Verify outer bytes, exact request, nested digest and fresh policy identity."""
    need(
        len(raw) <= 16_000_000 and sha256(raw).hexdigest() == archive_sha256,
        "changed capture",
    )
    doc = json.loads(raw)
    capture = doc["successor"]
    record = capture["records"]["state"]
    need(
        type(step) is int
        and step >= 0
        and doc["read_only"] is True
        and doc["request"] == request
        and capture["step"] == step
        and capture["status"] == "captured"
        and record["reference"]["uri"] == request["state_uri"]
        and number(capture["observed_unix"])
        and capture["observed_unix"] > 0,
        "wrong observation",
    )
    state = decode(record)
    need(
        state["policy_snapshot_sha256"] == request["policy"]
        and state["initial_checkpoint_sha256"] == request["checkpoint"]
        and state["old_episode_gradient_or_rng_state_imported"] is False,
        "wrong checkpoint or reused data",
    )
    return state, capture["observed_unix"]


def report(raw, *, archive_sha256, request, step, history=(), policies=None):
    """Compare against all closed groups and equal-count time prefixes, before selection."""
    state, at = observe(raw, archive_sha256=archive_sha256, request=request, step=step)
    by_suite = {LIB: [], REASON: []}
    ids = set()
    for uid, g in state["groups"].items():
        need(
            g["status"] in ("inflight", "complete") and g["group_uid"] == uid,
            "group identity",
        )
        if g["status"] == "complete":
            need(g["suite"] in by_suite, "suite")
            by_suite[g["suite"]].append(_native(g, request["policy"], ids))
    rows = by_suite[LIB]
    configs = {g["config"] for g in rows}
    earlier = {}
    for item in history:
        n = item["step"]
        need(
            type(n) is int
            and 0 <= n < step
            and str(n) not in earlier
            and policies
            and item["policy_sha256"] == policies[str(n)],
            "unverified historical policy",
        )
        groups = [g for g in item["groups"] if g["suite"] == LIB]
        need(
            len({g["uid"] for g in groups}) == len(groups)
            and all(
                g["optimizer_step"] == n
                and number(g["observed_unix"])
                and 0 < g["observed_unix"] <= at
                for g in groups
            ),
            "invalid history",
        )
        groups.sort(key=lambda g: g["observed_unix"])
        prefix = groups[: len(rows)]
        earlier[str(n)] = dict(
            whole=rate(groups),
            early=rate(prefix),
            same_group_count=len(prefix) == len(rows),
            exact_config_overlap=len(configs & {r["config"] for r in prefix}),
        )
    return dict(
        collector_policy=step,
        target_update=step + 1,
        observed_unix=at,
        libero=rate(rows),
        reasoning=rate(by_suite[REASON]),
        eligible_libero=sum(g["usable"] for g in rows),
        positive_libero_groups=sum(g["successes"] > 0 for g in rows),
        prior_by_policy=earlier,
    )


def _event_prefix(state):
    """Check dispatch and finish identities in the original unselected prefix."""
    groups = state["groups"]
    seen, finished = set(), set()
    for index, event in enumerate(state["events"]):
        uid = event["group_uid"]
        need(type(uid) is str and uid and uid in groups, "unknown group in event log")
        group = groups[uid]
        if event["event"] == "finish":
            need(uid in seen and uid not in finished, "unexpected finish")
            finished.add(uid)
        else:
            need(
                event["event"] == "dispatch"
                and uid not in seen
                and group["group_uid"] == uid
                and type(group["dispatch_index"])
                is type(group["routing_dispatch_ordinal"])
                is int
                and group["dispatch_index"] == index
                and group["routing_dispatch_ordinal"] == len(seen),
                "unexpected dispatch",
            )
            seen.add(uid)
    need(
        seen == groups.keys()
        and all(
            g["status"] == ("complete" if uid in finished else "inflight")
            and not g.get("selected", False)
            and (uid in finished or not g.get("episodes"))
            for uid, g in groups.items()
        ),
        "group status disagrees with event log",
    )
    return finished


def first_completion(before, after, *, prior_episode_ids, prior_ids_sha256):
    """Verify one usable, mixed-outcome LIBERO finish and its same-slot refill.

    The caller authenticates both captures, their order and the original
    assignments, and supplies an independent digest of sorted historical
    episode IDs. Only aggregate counts leave this check.
    """
    from ..cluster.efe_pear_rollout_replay import dispatch_key

    def canonical(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)

    identity = ("lineage_id", "initial_checkpoint_sha256", "policy_snapshot_sha256")
    need(
        all(
            type(before[k]) is str and before[k] and before[k] == after[k]
            for k in identity
        )
        and before["old_episode_gradient_or_rng_state_imported"]
        is after["old_episode_gradient_or_rng_state_imported"]
        is False,
        "different collection or imported state",
    )
    old, new = before["groups"], after["groups"]
    events, updated = before["events"], after["events"]
    need(
        len(updated) == len(events) + 2
        and canonical(updated[:-2]) == canonical(events)
        and [e["event"] for e in updated[-2:]] == ["finish", "dispatch"],
        "expected an intact event prefix, one finish and one dispatch",
    )
    done, added = (e["group_uid"] for e in updated[-2:])
    need(
        done in old
        and added not in old
        and new.keys() == old.keys() | {added}
        and all(canonical(g) == canonical(new[k]) for k, g in old.items() if k != done),
        "another assignment changed",
    )
    finished = _event_prefix(before)
    need(
        _event_prefix(after) == finished | {done} and done not in finished,
        "not a fresh finish",
    )
    policy = before["policy_snapshot_sha256"]
    original, closed, refill = old[done], new[done], new[added]
    slot = original["rollout_route"]["slot"]
    need(
        type(slot) is str
        and slot
        and dispatch_key(original) == dispatch_key(closed)
        and closed["serving_registry_reference"] == refill["serving_registry_reference"]
        and closed["family"] == refill["family"] == "manipulation"
        and canonical(original["sampling"]) == canonical(closed["sampling"])
        and all(
            g["suite"] == LIB
            and g["lineage_id"] == before["lineage_id"]
            and g["policy_snapshot_sha256"] == policy
            and g["rollout_route"]["slot"] == slot
            and g["rollout_route"]["group_uid"] == g["group_uid"]
            and g["rollout_route"]["policy_snapshot_sha256"] == policy
            and g["rollout_route"]["serving_registry_reference"]
            == g["serving_registry_reference"]
            and type(g["group_size"]) is int
            and g["group_size"] == 8
            and g["sampling"]["old_episodes_reused"] is False
            for g in (closed, refill)
        ),
        "changed assignment, policy or refill slot",
    )
    need(
        isinstance(prior_episode_ids, (list, tuple, set, frozenset)),
        "episode roster required",
    )
    ids = set(prior_episode_ids)
    need(
        len(ids) == len(prior_episode_ids)
        and all(type(uid) is str and uid for uid in ids)
        and sha256(canonical(sorted(ids)).encode()).hexdigest() == prior_ids_sha256,
        "invalid prior episode roster",
    )
    for uid in finished:
        _native(old[uid], policy, ids)
    result = _native(closed, policy, ids)
    need(
        result["usable"]
        and all(e["sampled_policy_episode"] is True for e in closed["episodes"]),
        "new group must have eight usable native draws",
    )
    return dict(
        preserved_events=len(events),
        preserved_episodes=8 * len(finished),
        prior_episodes_checked=len(prior_episode_ids),
        **rate([result]),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument(
        "binding",
        type=Path,
        help="Trusted capture digest, request, step and optional history",
    )
    args = parser.parse_args(argv)
    need(args.capture.stat().st_size <= 16_000_000, "oversized capture")
    data = report(args.capture.read_bytes(), **json.loads(args.binding.read_bytes()))
    print(json.dumps(data, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()


def _check_sibling_closures(group, rejection, closures):
    """Match three independently verified sibling losses to distinct native closes."""
    need(
        group["suite"] == LIB
        and isinstance(closures, (list, tuple))
        and len(closures) == 3,
        "expected three sibling closures for the disputed LIBERO group",
    )
    seen = set()
    siblings = {}
    for draw in group["episodes"]:
        ref = draw.get("native_close_reference")
        digest = ref.get("sha256") if isinstance(ref, dict) else None
        need(
            type(digest) is str
            and re.fullmatch("[0-9a-f]{64}", digest)
            and digest not in seen,
            "missing or reused native close",
        )
        seen.add(digest)
        if (
            draw["status"] == "infrastructure_error"
            and draw["sample_index"] != rejection["sample_index"]
        ):
            siblings[digest] = draw

    for proof in closures:
        need(
            isinstance(proof, dict)
            and type(proof.get("close_sha256")) is str
            and proof["close_sha256"] in siblings,
            "unmatched or repeated sibling closure",
        )
        draw = siblings.pop(proof["close_sha256"])
        need(
            type(proof.get("sample_index")) is int
            and all(
                key in proof and proof[key] == draw[key]
                for key in (
                    "sample_index",
                    "episode_id",
                    "group_uid",
                    "config_id",
                    "policy_snapshot_sha256",
                )
            )
            and proof.get("rejected_episode_id") == rejection["episode_id"]
            and proof.get("native_close_completed") is True
            and proof.get("native_slot_released") is True
            and proof.get("native_final_grade", False) is None
            and proof.get("unresolved_sessions") == []
            and proof.get("uncertain_requests") == [],
            "conflicting sibling closure",
        )


def _settled_group(group, policy, ids, rejection, sibling_closures=None):
    """Check one complete group, including the one withheld native release."""
    rows = group["episodes"]
    result = _native(group, policy, ids)
    verdict = group["filter"]
    held = group["group_uid"] == rejection["group_uid"]
    healthy = result["graded"] == 8
    need(
        group["native_lane_release_verified"] is (not held)
        and all(
            verdict[key] == group[key]
            for key in ("group_uid", "config_id", "policy_snapshot_sha256")
        )
        and verdict["infrastructure_ok"] is healthy
        and verdict["usable"] is (healthy and 0 < result["successes"] < 8)
        and type(verdict["disposition"]) is str
        and verdict["disposition"],
        "inconsistent release or filter",
    )
    if healthy:
        outcomes = [
            e["native_reward"] for e in sorted(rows, key=lambda e: e["sample_index"])
        ]
        need(
            outcomes == verdict["native_outcomes"]
            and all(number(value) for value in verdict["native_outcomes"])
            and type(verdict["native_successes"]) is int
            and result["successes"] == verdict["native_successes"],
            "changed filter outcomes",
        )
    if held:
        if sibling_closures is not None:
            _check_sibling_closures(group, rejection, sibling_closures)
        need(
            result["graded"] == (7 if sibling_closures is None else 4)
            and verdict["native_outcomes"] is None
            and verdict["disposition"] == rejection["filter_disposition"],
            "expected one excluded draw"
            if sibling_closures is None
            else "unexpected grades or disposition in the disputed group",
        )
    for draw in rows:
        rejected = held and draw["sample_index"] == rejection["sample_index"]
        need(
            draw["native_open_invoked"]
            is draw["native_close_completed"]
            is draw["sampled_policy_episode"]
            is True
            and draw["uncertain_requests"]
            == (rejection["uncertain_requests"] if rejected else [])
            and (draw["episode_id"] == rejection["episode_id"]) is rejected
            and (not rejected or draw["status"] == "infrastructure_error"),
            "changed rejection or outstanding draw",
        )
    return result


def _assignment(group):
    """Recover the original inflight assignment without completion fields."""
    annotations = {
        "episodes",
        "filter",
        "native_lane_release_verified",
        "rollout_verified_reference",
    }
    original = {k: v for k, v in group.items() if k not in annotations}
    original["status"] = "inflight"
    return original


def open_ledger_membership(
    episode_ids,
    earlier,
    later,
    *,
    expected_counts,
    evidence=(),
    evidence_sha256=None,
    preview=False,
):
    """Compare two authenticated open ledgers against the original draw IDs."""
    need(type(preview) is bool, "literal preview flag")
    if not preview:
        return None

    def roster(values):
        need(
            isinstance(values, (list, tuple))
            and all(type(uid) is str and uid.strip() for uid in values)
            and len(set(values)) == len(values),
            "invalid or repeated episode ID",
        )
        return set(values)

    draws, first, second = map(roster, (episode_ids, earlier, later))
    need(
        draws
        and isinstance(expected_counts, (list, tuple))
        and all(type(n) is int for n in expected_counts)
        and tuple(expected_counts) == (len(first), len(second))
        and first.isdisjoint(second),
        "empty roster, changed ledger sizes or overlapping opens",
    )
    need(
        isinstance(evidence, (list, tuple))
        and all(
            isinstance(row, dict)
            and row.keys() == {"episode_id", "ledger"}
            and type(row["ledger"]) is bool
            for row in evidence
        ),
        "invalid ledger evidence",
    )
    observed = roster([row["episode_id"] for row in evidence])
    if evidence or evidence_sha256 is not None:
        encoded = json.dumps(evidence, sort_keys=True).encode()
        need(
            sha256(encoded).hexdigest() == evidence_sha256, "unverified ledger evidence"
        )

    # An unclaimed draw can still have an open record.
    absent = {row["episode_id"] for row in evidence if not row["ledger"]}
    need(
        observed <= draws and first | second == draws - absent,
        "unknown, missing or contradictory open",
    )
    return dict(
        draws=len(draws), earlier=len(first), later=len(second), absent=len(absent)
    )


def compare_interrupted_draw(outcome, wire, close, *, verified, preview=False):
    """Compare saved bytes with independently verified facts about one draw."""
    need(type(preview) is bool, "literal preview flag")
    if not preview:
        return None

    def unique(pairs):
        value = dict(pairs)
        need(len(value) == len(pairs), "duplicate receipt field")
        return value

    def read(raw, digest):
        need(
            type(raw) is bytes
            and type(digest) is str
            and sha256(raw).hexdigest() == digest,
            "receipt changed",
        )
        value = json.loads(raw, object_pairs_hook=unique)
        need(type(value) is dict, "expected a receipt")
        json.dumps(value, allow_nan=False)
        return value

    # A ledger entry alone says nothing about a worker claim.
    fields = {
        "group_uid",
        "episode_id",
        "sample_index",
        "worker_claim",
        "ledger",
        "released",
        "rejected",
        "outcome_sha256",
        "wire_sha256",
        "close_sha256",
    }
    need(type(verified) is dict, "expected verified observations")
    claim = verified.get("worker_claim")
    if claim == "verified_absent":
        fields.update(("deadline", "observed"))
    need(
        verified.keys() == fields
        and type(claim) is str
        and claim in ("confirmed", "verified_absent")
        and type(verified["ledger"]) is bool
        and verified["released"] is verified["rejected"] is False,
        "missing or conflicting worker observations",
    )
    draw = read(outcome, verified["outcome_sha256"])
    requests = read(wire, verified["wire_sha256"])
    ref = draw.get("wire_reference")
    need(
        all(
            type(draw.get(k)) is str and draw[k].strip() and draw[k] == verified[k]
            for k in ("episode_id", "group_uid")
        )
        and type(draw.get("sample_index")) is type(verified["sample_index"]) is int
        and 0 <= draw["sample_index"] == verified["sample_index"] < 8
        and type(draw.get("group_size")) is int
        and draw["group_size"] == 8
        and draw.get("native_open_invoked") is True
        and draw.get("uncertain_requests") == requests.get("uncertain_requests") == []
        and isinstance(ref, dict)
        and ref.get("sha256") == verified["wire_sha256"]
        and all(draw.get(k, False) is False for k in ("released", "rejected"))
        and draw.keys().isdisjoint(
            {
                "status",
                "native_reward",
                "native_final_grade",
                "native_close_completed",
                "native_close_reference",
                "native_slot_released",
            }
        ),
        "changed or completed draw",
    )
    if claim == "verified_absent":
        need(
            close is verified["close_sha256"] is None
            and number(verified["deadline"])
            and number(verified["observed"])
            and verified["deadline"] < verified["observed"]
            and all(
                type(draw.get(k)) is int and draw[k] == 0
                for k in ("model_turns", "generated_tokens")
            ),
            "conflicting evidence for an unclaimed draw",
        )
    else:
        receipt = read(close, verified["close_sha256"])
        need(
            verified["ledger"]
            and receipt.get("file_rpc_uid") == draw["episode_id"]
            and type(receipt.get("sample_index")) is int
            and receipt["sample_index"] == draw["sample_index"]
            and type(receipt.get("group_size")) is int
            and receipt["group_size"] == draw["group_size"]
            and all(
                type(draw.get(k)) is str
                and draw[k].strip()
                and draw[k] == receipt.get(k)
                for k in (
                    "group_uid",
                    "config_id",
                    "scene_sha256",
                    "policy_snapshot_sha256",
                )
            )
            and receipt.get("native_close_completed") is True
            and receipt.get("native_final_grade", False) is None
            and receipt.get("native_reward") is None
            and receipt.get("native_slot_released", False) is False
            and all(receipt.get(k, False) is False for k in ("released", "rejected"))
            and receipt.get("unresolved_sessions") == [],
            "conflicting evidence for a claimed draw",
        )
    return {"consistent": True}


def draw_closure_counts(
    episode_ids, closes, interruptions, *, interrupted_ids, preview=False
):
    """Reconcile trusted rosters with saved interruptions, without assigning grades."""
    need(type(preview) is bool, "literal preview flag")
    if not preview:
        return None

    def roster(ids):
        need(
            isinstance(ids, (list, tuple))
            and all(type(uid) is str and uid.strip() for uid in ids)
            and len(ids) == len(set(ids)),
            "invalid or repeated draw",
        )
        return set(ids)

    draws, expected = roster(episode_ids), roster(interrupted_ids)
    need(
        draws
        and expected <= draws
        and isinstance(closes, (list, tuple))
        and isinstance(interruptions, (list, tuple)),
        "missing roster or unexpected interruption",
    )
    closed = {}
    for row in closes:
        need(
            type(row) is dict
            and row.keys() == {"episode_id", "close_sha256"}
            and type(row["episode_id"]) is str
            and row["episode_id"] in draws
            and row["episode_id"] not in closed
            and type(row["close_sha256"]) is str
            and re.fullmatch("[0-9a-f]{64}", row["close_sha256"]),
            "invalid or repeated close",
        )
        closed[row["episode_id"]] = row["close_sha256"]
    need(len(set(closed.values())) == len(closed), "reused close digest")

    seen, positions, absent = set(), set(), set()
    for packet in interruptions:
        need(
            type(packet) is dict
            and packet.keys() == {"outcome", "wire", "close", "verified"},
            "expected an interruption packet",
        )
        compare_interrupted_draw(**packet, preview=True)
        facts = packet["verified"]
        uid = facts["episode_id"]
        position = facts["group_uid"], facts["sample_index"]
        need(
            uid in expected and uid not in seen and position not in positions,
            "unexpected or repeated interruption",
        )
        seen.add(uid)
        positions.add(position)
        if facts["worker_claim"] == "verified_absent":
            absent.add(uid)
        else:
            need(
                closed.get(uid) == facts["close_sha256"], "unmatched interrupted close"
            )

    need(
        seen == expected
        and absent.isdisjoint(closed)
        and closed.keys() | absent == draws,
        "missing or conflicting draw evidence",
    )
    return dict(
        distinct_draws=len(draws),
        native_closes=len(closed),
        interrupted_ungraded_closes=len(seen) - len(absent),
        verified_unclaimed=len(absent),
    )


def settlement(
    before,
    after,
    *,
    rejection,
    prior_episode_ids,
    prior_ids_sha256,
    preview=False,
    sibling_closures=None,
):
    """Compare authenticated snapshots across a drain with one rejected draw.

    Require the independent rejection record and prior ID digest. Supply
    sibling_closures only for three additional verified losses in that group.
    Return only aggregate counts before selection.
    """
    need(type(preview) is bool, "literal preview flag")
    if not preview:
        return None

    def canonical(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)

    def context(state):
        return {
            k: v for k, v in state.items() if k not in ("groups", "events", "available")
        }

    old, new = before["groups"], after["groups"]
    policy = before["policy_snapshot_sha256"]
    need(
        all(
            type(k) is str and k
            for k in (before["lineage_id"], before["initial_checkpoint_sha256"], policy)
        )
        and before["old_episode_gradient_or_rng_state_imported"] is False
        and canonical(context(before)) == canonical(context(after))
        and list(old) == list(new),
        "different collection or dispatch order",
    )
    done = _event_prefix(before)
    held = rejection["group_uid"]
    need(
        _event_prefix(after) == new.keys()
        and held in old
        and held not in done
        and type(rejection["sample_index"]) is int
        and rejection["sample_index"] in range(8)
        and type(rejection["uncertain_requests"]) is list
        and rejection["uncertain_requests"]
        and all(type(v) is str and v for v in rejection["uncertain_requests"])
        and type(rejection["finish_disposition"]) is str
        and rejection["finish_disposition"],
        "missing completion or rejection",
    )
    need(
        isinstance(prior_episode_ids, (list, tuple, set, frozenset)),
        "episode roster required",
    )
    ids = set(prior_episode_ids)
    need(
        len(ids) == len(prior_episode_ids)
        and all(type(uid) is str and uid for uid in ids)
        and sha256(canonical(sorted(ids)).encode()).hexdigest() == prior_ids_sha256,
        "invalid prior episode roster",
    )
    finishes = []
    suites = {LIB: [], REASON: []}
    available, previous = {}, {}
    for index, (uid, group) in enumerate(new.items()):
        suite = group["suite"]
        family = group["family"]
        need(
            suite in suites
            and family == ("manipulation" if suite == LIB else "reasoning")
            and group["policy_snapshot_sha256"] == policy
            and group["lineage_id"] == before["lineage_id"]
            and type(group["group_size"]) is int
            and group["group_size"] == 8
            and group["routing_dispatch_ordinal"] == index
            and group.get("selected", False) is False,
            "crossed assignment",
        )
        prior = old[uid]
        if uid in done:
            need(canonical(prior) == canonical(group), "rewritten completed group")
        else:
            need(
                canonical(_assignment(group)) == canonical(prior),
                "changed inflight assignment",
            )
            disposition = (
                rejection["finish_disposition"]
                if uid == held
                else group["filter"]["disposition"]
            )
            finishes.append(
                dict(event="finish", group_uid=uid, disposition=disposition)
            )
        stats = _settled_group(group, policy, ids, rejection, sibling_closures)
        suites[suite].append(stats)
        if stats["usable"]:
            available[family] = available.get(family, 0) + 1
            if uid in done:
                previous[family] = previous.get(family, 0) + 1
    need(
        canonical(after["events"]) == canonical(before["events"] + finishes)
        and canonical(before["available"]) == canonical(previous)
        and canonical(after["available"]) == canonical(available),
        "unexpected events or availability",
    )
    return dict(
        preserved_events=len(before["events"]),
        finished_groups=len(finishes),
        quarantined_groups=1,
        usable_groups=available,
        libero=rate(suites[LIB]),
        reasoning=rate(suites[REASON]),
    )


def continued_groups(
    before,
    settled,
    continued,
    *,
    issued,
    verified,
    rejection,
    prior_episode_ids,
    prior_ids_sha256,
    sibling_closures=None,
    preview=False,
):
    """Compare a settled history with a later closed capture before selection.

    The caller authenticates all three captures in order and separately verifies
    the fresh assignments and completed groups. Only new draws enter the rate.
    """
    need(type(preview) is bool, "literal preview flag")
    if not preview:
        return None
    settlement(
        before,
        settled,
        rejection=rejection,
        prior_episode_ids=prior_episode_ids,
        prior_ids_sha256=prior_ids_sha256,
        sibling_closures=sibling_closures,
        preview=True,
    )

    def canonical(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)

    old, groups = settled["groups"], continued["groups"]
    events = settled["events"]
    need(
        all(
            continued[k] == settled[k]
            for k in (
                "lineage_id",
                "initial_checkpoint_sha256",
                "policy_snapshot_sha256",
            )
        )
        and continued["old_episode_gradient_or_rng_state_imported"] is False
        and list(groups)[: len(old)] == list(old)
        and canonical(continued["events"][: len(events)]) == canonical(events)
        and all(canonical(groups[k]) == canonical(g) for k, g in old.items())
        and _event_prefix(continued) == groups.keys(),
        "changed settlement or unfinished continuation",
    )
    fresh = list(groups)[len(old) :]

    def index(records):
        need(
            isinstance(records, (list, tuple)) and len(records) == len(fresh) > 0,
            "expected one record per new group",
        )
        by_id = {g["group_uid"]: g for g in records}
        need(by_id.keys() == set(fresh), "missing, repeated or historical group")
        return by_id

    assignments, results = index(issued), index(verified)
    withheld = old[rejection["group_uid"]]["rollout_route"]["slot"]
    need(type(withheld) is str and withheld, "missing withheld slot")
    policy = settled["policy_snapshot_sha256"]
    ids = set(prior_episode_ids)
    ids.update(e["episode_id"] for g in old.values() for e in g["episodes"])
    rows = []
    for ordinal, uid in enumerate(fresh, len(old)):
        group = groups[uid]
        route = group["rollout_route"]
        need(
            canonical(assignments[uid]) == canonical(_assignment(group))
            and canonical(results[uid]) == canonical(group)
            and group["suite"] == LIB
            and group["family"] == "manipulation"
            and type(group["group_size"]) is int
            and group["group_size"] == 8
            and group["lineage_id"] == settled["lineage_id"]
            and group["routing_dispatch_ordinal"] == ordinal
            and group.get("selected", False) is False
            and group["sampling"]["old_episodes_reused"] is False
            and route["group_uid"] == uid
            and route["policy_snapshot_sha256"]
            == group["policy_snapshot_sha256"]
            == policy
            and route["serving_registry_reference"]
            == group["serving_registry_reference"]
            and type(route["slot"]) is str
            and route["slot"]
            and route["slot"] != withheld,
            "wrong assignment, verification or route",
        )
        rows.append(_settled_group(group, policy, ids, rejection))

    available = dict(settled["available"])
    added = sum(row["usable"] for row in rows)
    if added:
        available["manipulation"] = available.get("manipulation", 0) + added
    need(
        canonical(continued["available"]) == canonical(available)
        and all(
            event["disposition"] == groups[event["group_uid"]]["filter"]["disposition"]
            for event in continued["events"][len(events) :]
            if event["event"] == "finish"
        ),
        "changed availability or finish disposition",
    )
    return dict(preserved_groups=len(old), usable_groups=added, libero=rate(rows))
