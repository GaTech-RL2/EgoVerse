"""Checkpoint-aligned LIBERO training trends and held-out group comparisons."""

import csv
import io
import re
from collections import Counter

from .pear_collection_metrics import collection, need, number
from .pear_fixed_evaluation import SUITES

LIB = "libero-pear-standard"
TASKS = frozenset(
    f"libero-pear-{suite.removeprefix('libero_')}-task{i:02d}"
    for suite in SUITES
    for i in range(10)
)


def training_point(record, projection):
    """Count all completed LIBERO draws from the sampling policy before selection."""
    totals = projection["by_suite"][LIB]
    groups = [
        g
        for g in record["state"]["groups"].values()
        if g["status"] == "complete" and g["suite"] == LIB
    ]
    graded, wins = Counter(), Counter()
    tasks = set()
    tokens = []
    for g in groups:
        task = re.sub(r"-trial\d+$", "", g["config_id"])
        tasks.add(task)
        for episode in g["episodes"]:
            n = episode.get("generated_tokens")
            need(n is None or type(n) is int and n >= 0, "invalid generation cost")
            tokens.append(n)
            if episode["native_reward"] is not None:
                graded[task] += 1
                wins[task] += episode["native_reward"]
    equal = None
    if tasks == graded.keys() == TASKS:
        equal = sum(wins[t] / graded[t] for t in sorted(graded)) / 30
    # The first pulse is a baseline with unknown prior duration. Clock ties
    # belong to one observation and never count as elapsed work.
    times = [g.get("first_observed_unix") for g in groups]
    hourly = None
    if times and all(number(t) and t > 0 for t in times) and max(times) > min(times):
        first = min(times)
        after = sum(
            g["filter"]["usable"]
            for g, t in zip(groups, times, strict=True)
            if t > first
        )
        hourly = after * 3600 / (max(times) - first)
    token_count = sum(tokens) if tokens and None not in tokens else None
    return dict(
        graded=totals["native_complete"],
        successes=totals["native_successes"],
        ungraded=totals["ungraded"],
        closed=totals["closed"],
        training_sr=totals["success_rate"],
        equal_task_sr=equal,
        graded_tasks=len(graded),
        usable=totals["usable"],
        selected=totals["admitted"],
        usable_yield=totals["usable"] / len(groups) if groups else None,
        usable_per_hour=hourly,
        generated_tokens=token_count,
        usable_per_million=totals["usable"] * 1e6 / token_count
        if token_count
        else None,
    )


def history_rows(history, sampled, projection, fixed):
    """Join scores by the sampling step. A missing independent grade stays blank."""
    previous = None
    points = {}
    policies = {}
    for record in [*history, *([sampled] if sampled is not None else [])]:
        view = projection if record is sampled else collection(**record)
        step = record["step"]
        if previous is not None:
            need(
                step == previous["step"] + 1
                and record["lineage"] == previous["lineage"]
                and record["prior_policy"] == previous["policy"],
                "broken successor order",
            )
        need(record["policy"] not in policies.values(), "reused policy identity")
        points[step] = training_point(record, view)
        policies[step] = record["policy"]
        previous = record
    for receipt, result in fixed:
        step = receipt["step"]
        need(
            step not in policies or receipt["policy"] == policies[step],
            "evaluation policy differs from sampling policy",
        )
        points.setdefault(step, {})["heldout_macro"] = result["macro_sr"]
    return [dict(checkpoint=step, **points[step]) for step in sorted(points)]


def comparisons(evaluations, group):
    """Compare a suite or task only when both policies graded its full roster."""
    need(group in ("tasks", "suites"), "invalid evaluation grouping")
    if not evaluations:
        return []
    ordered = sorted(evaluations, key=lambda r: r["checkpoint"])
    indices = [{(r["suite"], r.get("task")): r for r in e[group]} for e in ordered]
    need(
        all(
            e["split_sha256"] == ordered[0]["split_sha256"]
            and idx.keys() == indices[0].keys()
            for e, idx in zip(ordered, indices, strict=True)
        ),
        "different fixed populations",
    )
    rows = []
    for key in sorted(indices[0]):
        previous = {}
        for result, index in zip(ordered, indices, strict=True):
            row = index[key]
            n = row["graded"]
            rate = row["successes"] / n if n else None
            complete = n == row["planned"]
            delta = {
                step: 100 * (rate - old) if complete and old is not None else None
                for step, old in previous.items()
            }
            pending = (
                None
                if row["ungraded"] is None
                else row["planned"] - n - row["ungraded"]
            )
            rows.append(
                dict(
                    population="heldout",
                    checkpoint=result["checkpoint"],
                    **row,
                    success_rate=rate,
                    provisional=not complete,
                    pending=pending,
                    split_sha256=result["split_sha256"],
                    changes=delta,
                )
            )
            previous[result["checkpoint"]] = rate if complete else None
    return rows


def csv_bytes(columns, rows):
    output = io.StringIO(newline="")
    writer = csv.writer(output, quoting=csv.QUOTE_ALL)
    writer.writerow(columns)
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


def task_csv(evaluations):
    cols = [
        "population",
        "checkpoint",
        "suite",
        "task",
        "graded",
        "planned",
        "successes",
        "success_rate",
        "provisional",
        "ungraded",
        "pending",
        "split_sha256",
    ]
    baselines = sorted(r["checkpoint"] for r in evaluations)[:-1]
    rows = comparisons(evaluations, "tasks")
    return csv_bytes(
        [*cols, *(f"change_vs_cp{step}_pp" for step in baselines)],
        [
            [*(r[c] for c in cols), *(r["changes"].get(step) for step in baselines)]
            for r in rows
        ],
    )


def history_csv(rows):
    cols = [
        "checkpoint",
        "successes",
        "graded",
        "ungraded",
        "training_sr",
        "equal_task_sr",
        "heldout_macro",
        "graded_tasks",
        "closed",
        "usable",
        "selected",
        "usable_yield",
        "usable_per_hour",
        "generated_tokens",
        "usable_per_million",
    ]
    return csv_bytes(cols, ([r.get(c) for c in cols] for r in rows))
