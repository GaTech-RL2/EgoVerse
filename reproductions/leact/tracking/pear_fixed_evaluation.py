"""Aggregate the independent, fixed 297-reset LIBERO evaluation."""

import hashlib
import json
import math
import re
from collections import Counter

from .pear_collection_metrics import need, number

SPLIT = "2750210adc7882cad228811d1b0c22736c270641e5f6b54b9e43bb681c10b1da"
SUITES = ("libero_goal", "libero_object", "libero_spatial")
TOTAL = 297


def count(value):
    need(type(value) is int and 0 <= value <= TOTAL, "Invalid count")
    return value


def fixed_evaluation(split_bytes, row, *, step, policy, parallel):
    """Verify raw split bytes and bound outcomes. Macro SR requires all 297 grades."""
    need(
        type(step) is int
        and step >= 0
        and type(parallel) is int
        and 0 < parallel <= TOTAL
        and re.fullmatch(r"[0-9a-f]{64}", policy),
        "Unbound checkpoint or evaluation split",
    )
    _, members = split_roster(split_bytes)
    return _results(row, members, parallel, step=step, policy=policy)


def split_roster(split_bytes):
    """The three prior dispatches stay reserved, outside the evaluation roster."""
    need(hashlib.sha256(split_bytes).hexdigest() == SPLIT, "Unbound evaluation split")
    split = json.loads(split_bytes)
    need(
        split["schema"] == "pear.fixed.libero.v1"
        and split["training_data"] is False
        and split["one_sample_per_reset"] is True
        and split["ungraded_as_failures"] is False
        and split["provisional_coverage_only_until_complete"] is True,
        "Wrong evaluation split",
    )
    members = {m["config_id"]: m for m in split["members"]}
    excluded = set(split["excluded_prior_dispatches"])
    need(
        len(excluded) == 3
        and not excluded.intersection(members)
        and len(members) == len(split["members"]) == TOTAL
        and set(members) | excluded == set(split["reserved_from_training"])
        and all(
            m["seed_namespace"] == split["seed_namespace"] + "/" + key
            for key, m in members.items()
        )
        and Counter(m["suite"] for m in members.values())
        == {suite: 99 for suite in SUITES},
        "Bad population or seed scope",
    )

    return frozenset(split["reserved_from_training"]), members


def _results(row, members, parallel, *, step, policy):
    need(
        row["schema"] == "pear.fixed.libero.results.v1"
        and row["split_sha256"] == SPLIT
        and row["policy_snapshot_sha256"] == policy
        and type(row["actual_optimizer_step"]) is int
        and row["actual_optimizer_step"] == step
        and row["is_training_data"] is False
        and count(row["planned"]) == TOTAL,
        "Foreign results",
    )
    observed, graded, successes = (
        count(row[k]) for k in ("observed", "graded", "successes")
    )
    ungraded = observed - graded
    need(
        successes <= graded <= observed
        and sum(count(n) for n in row["ungraded"].values()) == ungraded,
        "Inconsistent outcomes",
    )
    need(
        isinstance(row["current"], list)
        and isinstance(row["errors"], list)
        and all(isinstance(pair, list) and len(pair) == 2 for pair in row["errors"]),
        "Malformed case IDs",
    )
    current = set(row["current"])
    errors = [pair[0] for pair in row["errors"]]
    need(
        len(current) == len(row["current"]) <= min(parallel, TOTAL - observed)
        and current <= members.keys()
        and len(set(errors)) == len(errors) == min(3, ungraded)
        and set(errors) <= members.keys() - current,
        "Bad active or ungraded cases",
    )
    # The pinned evaluator records only the last three error IDs. When truncated,
    # retain the global ungraded count and never guess at the remaining tasks.
    by_task = Counter(members[key]["task"] for key in errors)
    active = Counter(members[key]["task"] for key in current)
    planned = Counter(m["task"] for m in members.values())
    task_suites = {m["task"]: m["suite"] for m in members.values()}
    need(
        all(m["suite"] == task_suites[m["task"]] for m in members.values())
        and len(planned) == 30
        and set(row["tasks"]) == set(planned)
        and Counter(task_suites.values()) == {suite: 10 for suite in SUITES},
        "Wrong task roster",
    )
    tasks = []
    for key, total in sorted(planned.items()):
        result = row["tasks"][key]
        n, won = count(result["graded"]), count(result["successes"])
        need(
            won <= n and n + active[key] + by_task[key] <= total,
            "Impossible task counts",
        )
        tasks.append(
            dict(
                task=key,
                suite=task_suites[key],
                planned=total,
                graded=n,
                successes=won,
                ungraded=by_task[key] if len(errors) == ungraded else None,
            )
        )
    need(
        sum(t["graded"] for t in tasks) == graded
        and sum(t["successes"] for t in tasks) == successes,
        "Task totals disagree",
    )
    suites = []
    for suite in SUITES:
        rows = [t for t in tasks if t["suite"] == suite]
        totals = {
            k: sum(t[k] for t in rows) for k in ("planned", "graded", "successes")
        }
        suites.append(
            dict(
                suite=suite,
                **totals,
                ungraded=sum(t["ungraded"] for t in rows)
                if len(errors) == ungraded
                else None,
            )
        )
    complete = graded == TOTAL
    need(row["complete"] is complete, "Premature completion")
    macro = None
    if complete:
        macro = sum(t["successes"] / t["planned"] for t in tasks) / len(tasks)
        need(
            number(row["macro_sr"])
            and math.isclose(row["macro_sr"], macro, rel_tol=0, abs_tol=1e-12),
            "Wrong task mean",
        )
    else:
        need(row["macro_sr"] is None, "Premature macro score")
    return dict(
        checkpoint=step,
        planned=TOTAL,
        graded=graded,
        successes=successes,
        ungraded=ungraded,
        pending=TOTAL - observed,
        complete=complete,
        macro_sr=macro,
        suites=suites,
        tasks=tasks,
        split_sha256=SPLIT,
    )
