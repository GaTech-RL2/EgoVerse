"""Read a saved native training capture and compare closed groups by policy.

Reports contain counts and rates only. A historical prefix is a descriptive
comparison of training populations, with no fixed-reset inference.
"""

import argparse
import json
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
