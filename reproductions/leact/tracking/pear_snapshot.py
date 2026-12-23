"""Build a private offline report from locally supplied PEAR metadata."""

import argparse
import base64
import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path

from .pear_checkpoint_trends import comparisons, history_csv, history_rows, task_csv
from .pear_collection_metrics import collection, need
from .pear_fixed_evaluation import fixed_evaluation
from .pear_matched_evaluation import matched_evaluation
from .pear_update_progress import project


def snapshot(
    *,
    ledger=None,
    sampled=None,
    split_bytes=None,
    evaluations=(),
    history=(),
    matched=(),
):
    """Project independent observations into an aggregate-only report."""
    need(
        ledger is not None or sampled is not None or evaluations or history or matched,
        "No observations supplied",
    )
    history = tuple(history)
    training = project(**ledger) if ledger is not None else None
    draws = collection(**sampled) if sampled is not None else None
    if ledger is not None and sampled is not None:
        context = ledger["parent"]["parent"]["context"]
        need(
            sampled["step"] == context["incoming_step"]
            and sampled["checkpoint"] == context["checkpoint_reference"]["sha256"]
            and sampled["policy"] == context["policy_reference"]["sha256"],
            "Sampled policy and incoming training checkpoint differ",
        )
    fixed = []
    joined = []
    coverage = []
    seen = set()
    for receipt in evaluations:
        need(
            split_bytes is not None and receipt["step"] not in seen,
            "Missing split or repeated checkpoint",
        )
        fixed.append(fixed_evaluation(split_bytes, **receipt))
        joined.append((receipt, fixed[-1]))
        seen.add(receipt["step"])
    samples = history + ((sampled,) if sampled is not None else ())
    for panel in matched:
        release = panel["released"]
        step = release["step"]
        need(
            split_bytes is not None
            and type(step) is int
            and step >= 8
            and step not in seen,
            "Missing split or repeated checkpoint",
        )
        seen.add(step)
        policy = release["policy_sha256"]
        need(
            all(
                record["step"] != step or record["policy"] == policy
                for record in samples
            ),
            "matched evaluation policy differs from sampling policy",
        )
        try:
            status, score = matched_evaluation(split_bytes, **panel)
        except ValueError:
            # Keep a corrupt optional observation isolated from other panels.
            status = dict(checkpoint=step, state="unverified", score_verified=False)
            score = None
        coverage.append(status)
        if score is not None:
            fixed.append(score)
            joined.append((dict(step=step, policy=policy), score))
    trends = history_rows(history, sampled, draws, joined)
    fixed.sort(key=lambda item: item["checkpoint"])
    report = dict(training=training, collection=draws, evaluations=fixed, trends=trends)
    if coverage:
        report["matched"] = sorted(coverage, key=lambda item: item["checkpoint"])
    return report


def table(columns, rows):
    def cells(values, tag):
        return (
            "<tr>"
            + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)
            + "</tr>"
        )

    return (
        "<div><table><thead>"
        + cells(columns, "th")
        + "</thead><tbody>"
        + "".join(cells(row, "td") for row in rows)
        + "</tbody></table></div>"
    )


def rate(x):
    return "—" if x is None else f"{x:.1%}"


def download(label, name, raw):
    payload = base64.b64encode(raw).decode("ascii")
    return f'<a download="{escape(name)}" href="data:text/csv;base64,{payload}">{escape(label)}</a>'


def plot(rows):
    series = [
        ("training_sr", "#09634f", "Training"),
        ("equal_task_sr", "#1667aa", "Equal tasks"),
        ("heldout_macro", "#813ea3", "Held-out"),
    ]
    start, end = rows[0]["checkpoint"], rows[-1]["checkpoint"]
    scores = [r[k] for r in rows for k, _, _ in series if r.get(k) is not None]
    if not scores:
        return "<p>Waiting for graded draws.</p>"
    ceiling = min(1, max(0.05, (int(max(scores) * 20) + 1) / 20))
    svg = [
        '<svg viewBox="0 0 820 245" role="img" aria-label="Success rates by checkpoint">'
    ]
    for i in range(5):
        y = 195 - 40 * i
        svg.append(
            f'<path d="M64 {y}H790" stroke="#d3e1e5"/><text x="4" y="{y + 5}">{ceiling * i / 4:.1%}</text>'
        )
    for i, (key, color, title) in enumerate(series):
        svg.append(
            f'<text x="{70 + i * 198}" y="20" fill="{color}" font-weight="bold">{title}</text>'
        )
        previous = None
        for row in rows:
            step = row["checkpoint"]
            x = 420 if start == end else 70 + 710 * (step - start) / (end - start)
            if not i:
                svg.append(
                    f'<text x="{x}" y="224" text-anchor="middle">CP{step}</text>'
                )
            value = row.get(key)
            if value is None:
                previous = None
                continue
            y = 195 - 160 * value / ceiling
            if previous and previous[0] + 1 == step:
                svg.append(
                    f'<path d="M{previous[1]} {previous[2]}L{x} {y}" stroke="{color}" stroke-width="2.5"/>'
                )
            svg.append(
                f'<circle cx="{x}" cy="{y}" r="4.5" fill="{color}"><title>CP{step} {title} {value:.2%}</title></circle>'
            )
            previous = (step, x, y)
    return "<div>" + "".join(svg) + "</svg></div>"


def trends(rows):
    content = ['<h2 id="cp7-trends">LIBERO checkpoint trends</h2>']
    if not rows:
        return content + ["<p>No sampled policy or evaluation supplied.</p>"]
    content.extend(
        [
            plot(rows),
            "<p>Training includes all graded LIBERO draws before selection. Equal weighting requires all 30 tasks. Gaps indicate missing grades.</p>",
            table(
                [
                    "Policy",
                    "Solved / graded",
                    "Training SR",
                    "Equal tasks",
                    "Held-out macro",
                    "Tasks graded",
                    "Usable / closed",
                    "Ungraded",
                ],
                (
                    [
                        f"CP{r['checkpoint']}",
                        f"{r['successes']} / {r['graded']}" if "graded" in r else "—",
                        rate(r.get("training_sr")),
                        rate(r.get("equal_task_sr")),
                        rate(r.get("heldout_macro")),
                        r.get("graded_tasks", "—"),
                        f"{r['usable']} / {r['closed']}" if "closed" in r else "—",
                        r.get("ungraded", "—"),
                    ]
                    for r in rows
                ),
            ),
            download(
                "Download checkpoint CSV", "pear-checkpoints.csv", history_csv(rows)
            ),
        ]
    )
    return content


def heldout_tables(evaluations):
    steps = [r["checkpoint"] for r in evaluations]
    content = []
    for key, title in [("suites", "Suite"), ("tasks", "Task")]:
        output = []
        for r in comparisons(evaluations, key):
            label = r.get("task", r["suite"])
            if r["checkpoint"] == steps[0]:
                output.append([label])
            count = f"{r['successes']} / {r['graded']}"
            if r["provisional"]:
                count += f" · {r['planned']} planned"
            output[-1].append(f"{rate(r['success_rate'])} ({count})")
            if r["changes"]:
                delta = list(r["changes"].values())[-1]
                output[-1].append("—" if delta is None else f"{delta:+.2f} pp")
        headers = [title]
        for i, step in enumerate(steps):
            headers.append(f"CP{step} SR")
            if i:
                headers.append(f"Δ {step}–{steps[i - 1]}")
        content.append(table(headers, output))
    name = "pear-" + "-".join(f"cp{k}" for k in steps) + "-heldout-task.csv"
    return [
        content[0],
        "<details><summary>All 30 held-out tasks</summary>",
        content[1],
        "</details>",
        download("Download held-out task CSV", name, task_csv(evaluations)),
    ]


def render(data):
    """Render a self-contained HTML report. No raw identities or images are embedded."""
    output = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PEAR training snapshot</title>
<style>
body{font:16px/1.55 system-ui,sans-serif;color:#142d3b;background:#f7fafb;max-width:68rem;margin:auto;padding:3vw}
h1,h2{line-height:1.25;letter-spacing:-.03em}h2{margin-top:2rem}p{color:#445b69}
div{overflow:auto;border:1px solid #cfdce1;border-radius:.6rem;background:white}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:.85rem;white-space:nowrap;text-align:right}th{background:#154756;color:white;font-size:.88rem}
th:first-child,td:first-child{text-align:left}tr+tr{border-top:1px solid #e3ecef}
svg{min-width:36rem;width:100%;display:block}div,details{margin:1rem 0}summary{cursor:pointer;font-weight:bold}a{color:#125f79}
</style><body><main><h1>PEAR training snapshot</h1>"""
    ]
    output.append(
        '<nav><a href="#cp7-trends">Checkpoint trends</a> · <a href="#cp7-heldout">Held-out groups</a></nav>'
    )
    train = data["training"]
    if train:
        timestamp = datetime.fromtimestamp(
            train["observed_unix"], timezone.utc
        ).strftime("%Y-%m-%d %H:%M:%S UTC")
        output.append(
            f"<h2>Optimizer update {int(train['step'])}</h2><p>{timestamp} · {int(train['tokens']):,} generated tokens</p>"
        )
        output.append(
            table(
                ["Phase", "Batch ACKs", "Backwards", "Ranks released", "Adam returns"],
                [
                    [
                        train["phase"],
                        f"{train['batches']} / 16",
                        f"{train['backwards']} / 512",
                        f"{train['released']} / 32",
                        train["adam"],
                    ]
                ],
            )
        )
        output.append(
            table(
                ["Checkpoint", "Serving ACK", "Durable advance"],
                [
                    [
                        "Recorded" if train[k] else "Pending"
                        for k in ("checkpoint", "serving_ack", "advanced")
                    ]
                ],
            )
        )
    sampled = data["collection"]
    if sampled:
        output.append(
            f"<h2>Training draws from checkpoint {int(sampled['sampled_checkpoint'])}</h2>"
        )
        rows = []
        for k, name in (
            ("libero-pear-standard", "LIBERO"),
            ("procedural_reasoning", "Reasoning"),
            ("all", "Total"),
        ):
            v = sampled["total"] if k == "all" else sampled["by_suite"][k]
            rows.append(
                [
                    name,
                    v["native_complete"],
                    v["native_successes"],
                    rate(v["success_rate"]),
                    v["ungraded"],
                    f"{v['usable']} / {v['target']}",
                    v["admitted"],
                ]
            )
        output.append(
            table(
                [
                    "Suite",
                    "Graded",
                    "Successes",
                    "Success rate",
                    "Ungraded",
                    "Usable groups",
                    "Selected groups",
                ],
                rows,
            )
        )
        output.append(
            "<p>Only closed groups are shown. Each usable group has eight graded draws with both outcomes.</p>"
        )
    output.extend(trends(data["trends"]))
    output.append('<h2 id="cp7-heldout">Independent LIBERO evaluation</h2>')
    if data.get("matched"):
        output.append("<h3>Matched evaluation coverage</h3>")
        output.append(
            table(
                ["Checkpoint", "Status", "Graded", "Ungraded", "Observed (UTC)"],
                (
                    [
                        f"CP{r['checkpoint']}",
                        r["state"],
                        "—"
                        if r.get("graded") is None
                        else f"{r['graded']} / {r['planned']}",
                        "—" if r.get("ungraded") is None else r["ungraded"],
                        datetime.fromtimestamp(
                            r["observed_unix"], timezone.utc
                        ).strftime("%Y-%m-%d %H:%M:%S")
                        if "observed_unix" in r
                        else "—",
                    ]
                    for r in data["matched"]
                ),
            )
        )
        output.append(
            "<p>Only a verified matched panel contributes to the score tables and downloads.</p>"
        )
    if data["evaluations"]:
        output.append(
            table(
                [
                    "Checkpoint",
                    "Graded",
                    "Successes",
                    "Ungraded",
                    "Pending",
                    "Task mean",
                ],
                (
                    [
                        v["checkpoint"],
                        f"{v['graded']} / {v['planned']}",
                        v["successes"],
                        v["ungraded"],
                        v["pending"],
                        rate(v["macro_sr"]),
                    ]
                    for v in data["evaluations"]
                ),
            )
        )
        output.append(
            "<p>The task mean requires grades for all 297 reserved resets across 30 tasks. Evaluation contributes no optimizer credit.</p>"
        )
        output.extend(heldout_tables(data["evaluations"]))
    else:
        output.append("<p>Waiting for verified held-out results.</p>")
    return "".join(output) + "</main></body></html>"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "packet",
        type=Path,
        help="Local JSON containing ledger, sampled, history, evaluations or matched panels",
    )
    parser.add_argument(
        "--fixed-split", type=Path, help="Original fixed-297 split bytes for evaluation"
    )
    parser.add_argument(
        "--json", action="store_true", help="Print aggregate JSON instead of HTML"
    )
    args = parser.parse_args(argv)
    data = snapshot(
        **json.loads(args.packet.read_bytes()),
        split_bytes=args.fixed_split.read_bytes() if args.fixed_split else None,
    )
    print(
        json.dumps(data, sort_keys=True, allow_nan=False) if args.json else render(data)
    )


if __name__ == "__main__":
    main()
