"""Sampled training draws and group eligibility, separate from fixed evaluation."""

import math
import re
from collections import Counter

TARGETS = {"libero-pear-standard": 56, "procedural_reasoning": 8}
KEYS = ("group_uid", "suite", "config_id", "policy_snapshot_sha256")
DRAW_KEYS = (
    *KEYS,
    "episode_id",
    "sample_index",
    "sampled_policy_episode",
    "diagnostic_only",
    "qualification_only",
    "status",
    "native_reward",
)


def need(value, message):
    if not value:
        raise ValueError(message)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def metric(count, successes, identity, suite=None):
    need(
        type(count) is int and type(successes) is int and 0 <= successes <= count,
        "Original binary reward counts required",
    )
    mean = successes / count if count else None
    return {
        "id": identity,
        "suite": suite,
        "sample_count": count,
        "native_complete": count,
        "native_successes": successes,
        "mean_reward": mean,
        "reward_variance": mean * (1 - mean) if mean is not None else None,
        "reward_entropy_bits": -sum(
            probability * math.log2(probability)
            for probability in (mean, 1 - mean)
            if probability > 0
        )
        if mean is not None
        else None,
        "policy_entropy_bits": None,
        "within_group_variance": None,
    }


def summary(groups, identity):
    n = sum(g["graded"] for g in groups)
    wins = sum(g["successes"] for g in groups)
    output = metric(n, wins, identity)
    variances = [
        g["successes"] * (8 - g["successes"]) / 64 for g in groups if g["graded"] == 8
    ]
    output.update(
        success_rate=output["mean_reward"],
        closed=len(groups),
        admitted=sum(g["admitted"] for g in groups),
        ungraded=len(groups) * 8 - n,
        within_group_variance=sum(variances) / len(variances) if variances else None,
    )
    return output


def compact(state):
    """Discard traces and images before retaining native proof fields locally."""
    rows = []
    for uid, g in state["groups"].items():
        need(
            uid == g["group_uid"] and g["status"] in ("inflight", "complete"),
            "Unexpected group status or ID",
        )
        if g["status"] != "complete":
            continue
        info = {k: g[k] for k in (*KEYS, "lineage_id", "group_size")}
        info["selected"] = g.get("selected", False)
        info["filter"] = {
            k: g["filter"].get(k)
            for k in (
                "group_uid",
                "config_id",
                "policy_snapshot_sha256",
                "infrastructure_ok",
                "usable",
                "native_outcomes",
                "native_successes",
            )
        }
        info["episodes"] = [
            {
                **{k: e[k] for k in DRAW_KEYS},
                "native_close_completed": e.get("native_close_completed"),
            }
            for e in sorted(g["episodes"], key=lambda e: e["sample_index"])
        ]
        rows.append(info)
    previous = state["inherited_sampler_history"]
    return {
        **{
            k: state[k]
            for k in (
                "schema",
                "lineage_id",
                "initial_checkpoint_sha256",
                "policy_snapshot_sha256",
                "suite_targets",
                "group_size",
                "old_episode_gradient_or_rng_state_imported",
            )
        },
        "inherited_sampler_history": {
            k: previous[k]
            for k in ("prior_episodes_reused", "source_policy_snapshot_sha256")
        },
        "groups": rows,
    }


def collection(state, *, lineage, step, checkpoint, policy, prior_policy):
    """Validate a successor snapshot against the sampled checkpoint and prior sampler."""
    state = compact(state)
    prior = state["inherited_sampler_history"]
    need(
        type(step) is int
        and step >= 0
        and isinstance(lineage, str)
        and lineage
        and all(
            re.fullmatch("[0-9a-f]{64}", h) for h in (checkpoint, policy, prior_policy)
        )
        and state["schema"] == "pear.successor_collection_state.v1"
        and state["lineage_id"] == lineage
        and state["group_size"] == 8
        and state["suite_targets"] == TARGETS
        and state["initial_checkpoint_sha256"] == checkpoint
        and state["policy_snapshot_sha256"] == policy
        and state["old_episode_gradient_or_rng_state_imported"] is False
        and prior["prior_episodes_reused"] is False
        and prior["source_policy_snapshot_sha256"] == prior_policy,
        "Observed collection crossed the checkpoint or prior sampler boundary",
    )
    groups, ids, selected, usable = {}, set(), Counter(), Counter()
    for group in state["groups"]:
        uid, suite, config, policy = (group[k] for k in KEYS)
        need(
            uid.startswith(f"{lineage}-policy{step:06d}-")
            and uid not in groups
            and suite in TARGETS
            and group["lineage_id"] == lineage
            and group["group_size"] == 8
            and type(group["selected"]) is bool
            and isinstance(config, str)
            and config
            and policy == state["policy_snapshot_sha256"]
            and len(group["episodes"]) == 8,
            "Unexpected successor group",
        )
        outcomes = []
        for index, episode in enumerate(group["episodes"]):
            eid = episode["episode_id"]
            need(
                isinstance(eid, str)
                and eid
                and eid not in ids
                and type(episode["sample_index"]) is int
                and episode["sample_index"] == index
                and episode["sampled_policy_episode"] is True
                and episode["diagnostic_only"] is episode["qualification_only"] is False
                and all(episode[k] == group[k] for k in KEYS),
                "Foreign, repeated or diagnostic draw",
            )
            ids.add(eid)
            reward = episode["native_reward"]
            if episode["status"] == "native_complete":
                need(
                    episode["native_close_completed"] is True
                    and number(reward)
                    and reward in (0, 1),
                    "An original native binary reward is required",
                )
                outcomes.append(int(reward))
            else:
                need(
                    episode["status"] == "infrastructure_error" and reward is None,
                    "Invalid ungraded draw",
                )
        verdict = group["filter"]
        healthy, eligible = verdict["infrastructure_ok"], verdict["usable"]
        need(
            type(healthy) is bool
            and type(eligible) is bool
            and all(
                verdict[k] == group[k]
                for k in ("group_uid", "config_id", "policy_snapshot_sha256")
            )
            and (
                not healthy
                or (
                    len(outcomes) == 8
                    and outcomes == verdict["native_outcomes"]
                    and sum(outcomes) == verdict["native_successes"]
                )
            )
            and eligible == (healthy and len(set(outcomes)) > 1)
            and (not group["selected"] or eligible),
            "Native filter and admission disagree",
        )
        selected[suite] += int(group["selected"])
        usable[suite] += int(eligible)

        groups[uid] = dict(
            suite=suite,
            graded=len(outcomes),
            successes=sum(outcomes),
            admitted=group["selected"],
        )
    need(
        all(usable[k] <= n for k, n in TARGETS.items())
        and (not sum(selected.values()) or selected == TARGETS),
        "Admitted cohort must preserve the complete 56 plus 8 selection",
    )

    suites = {}
    for key, target in TARGETS.items():
        rows = [v for v in groups.values() if v["suite"] == key]
        suites[key] = dict(summary(rows, key), usable=usable[key], target=target)
    return dict(
        sampled_checkpoint=step,
        by_suite=suites,
        total=dict(
            summary(list(groups.values()), "all"),
            usable=sum(usable.values()),
            target=sum(TARGETS.values()),
        ),
    )


def cohort_membership(
    state, cohort, *, lineage, step, checkpoint, policy, prior_policy, preview=False
):
    """Compare selected group IDs in two separately authenticated snapshots.

    Episode entries in the cohort may be opaque references. Only their count
    is checked here. The collection state supplies the original native draws.
    """
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None
    counts = collection(
        state,
        lineage=lineage,
        step=step,
        checkpoint=checkpoint,
        policy=policy,
        prior_policy=prior_policy,
    )["total"]
    groups = state["groups"]
    selected = {uid for uid, row in groups.items() if row.get("selected") is True}
    roster = cohort["groups"]
    entries = cohort["episodes"]
    need(
        cohort["policy_snapshot_sha256"] == policy
        and counts["closed"] == len(groups)
        and type(roster) is list
        and len(roster) == len(selected) == counts["admitted"] == sum(TARGETS.values())
        and all(
            isinstance(row, dict) and type(row.get("group_uid")) is str
            for row in roster
        )
        and {row["group_uid"] for row in roster} == selected
        and type(entries) is list
        and len(entries) == 8 * len(selected),
        "different policy, incomplete collection or changed cohort membership",
    )
    return dict(
        sampled_checkpoint=step,
        closed_groups=counts["closed"],
        selected_groups=len(selected),
        cohort_entries=len(entries),
    )


def collection_activity(
    state,
    observation,
    *,
    expected,
    lineage,
    step,
    checkpoint,
    policy,
    prior_policy,
    preview=False,
):
    """Compare one fixed-width suite's counters with an authenticated group snapshot.

    Worker totals and durable releases can include draws from unfinished groups.
    Only collection() supplies graded outcomes and eligibility.
    """
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None

    def count(value):
        return type(value) is int and value >= 0

    def label(value):
        return type(value) is str and bool(value.strip())

    row = observation
    need(
        isinstance(row, dict)
        and isinstance(expected, dict)
        and row.get("read_only") is True
        and row.get("stopped") is False
        and count(row.get("training_actions"))
        and row["training_actions"] == 0
        and count(row.get("step"))
        and row["step"] == step
        and row.get("policy") == policy
        and all(
            label(expected.get(k)) and row.get(k) == expected[k]
            for k in ("suite", "attempt", "owner", "child")
        )
        and row["suite"] in TARGETS,
        "different collection or inactive observation",
    )
    suite = row["suite"]
    workers = row.get("workers")
    roster = expected.get("workers")
    need(
        isinstance(workers, dict)
        and type(roster) is list
        and roster
        and all(map(label, roster))
        and len(roster) == len(workers)
        and set(roster) == workers.keys()
        and all(map(count, workers.values())),
        "different workers or invalid episode counts",
    )
    capacity = expected.get("capacity")
    limit = expected.get("group_limit")
    need(
        count(capacity)
        and capacity >= 8
        and count(limit)
        and limit == capacity // 8
        and all(
            count(row.get(k))
            for k in (
                "assigned",
                "running",
                "verified",
                "capacity",
                "occupied",
                "free",
                "released_episodes",
                "release_rejections",
            )
        )
        and row["capacity"] == capacity == row["occupied"] + row["free"],
        "invalid fixed group limit or slot counts",
    )
    totals = collection(
        state,
        lineage=lineage,
        step=step,
        checkpoint=checkpoint,
        policy=policy,
        prior_policy=prior_policy,
    )["by_suite"][suite]
    active = 0
    for uid, group in state["groups"].items():
        if group["status"] == "inflight":
            need(
                label(uid)
                and uid.startswith(f"{lineage}-policy{step:06d}-")
                and group.get("lineage_id") == lineage
                and group.get("policy_snapshot_sha256") == policy
                and label(group.get("suite"))
                and group["suite"] in TARGETS
                and count(group.get("group_size"))
                and group["group_size"] == 8,
                "invalid active collection group",
            )
            active += int(group["suite"] == suite)
    need(
        row["verified"] == totals["closed"]
        and row["running"] == active <= limit
        and row["assigned"] == active + totals["closed"],
        "group counters differ from the collection",
    )
    return dict(
        closed_groups=totals["closed"],
        active_groups=active,
        group_limit=limit,
        native_complete=totals["native_complete"],
        native_successes=totals["native_successes"],
        usable=totals["usable"],
        worker_episodes=sum(workers.values()),
        released_episodes=row["released_episodes"],
        release_rejections=row["release_rejections"],
    )


def unfinished_draw_status(draws, *, preview=False):
    """Describe a saved eight-draw group in sample order without grading it."""
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None
    need(
        type(draws) in (tuple, list) and len(draws) == 8, "expected eight draw records"
    )
    labels = []
    for draw in draws:
        if draw is None:
            labels.append("unopened")
            continue
        need(
            type(draw) is dict and type(draw.get("opened")) is bool,
            "missing open status",
        )
        if not draw["opened"]:
            labels.append("unopened")
            continue
        need(
            type(draw.get("released")) is bool
            and type(draw.get("rejected")) is bool
            and "row" in draw
            and (draw["row"] is None or type(draw["row"]) is dict),
            "incomplete draw observation",
        )
        row = draw["row"]
        if row and draw["released"]:
            reward = row.get("native_reward")
            need(
                "native_reward" in row
                and (
                    reward is None
                    or (type(reward) in (float, int) and reward in (0, 1))
                ),
                "missing or invalid native reward",
            )
            labels.append(str(reward))
        elif draw["rejected"]:
            labels.append("reject")
        elif row:
            labels.append("w/o release")
        else:
            labels.append("pending")
    return tuple(labels)
