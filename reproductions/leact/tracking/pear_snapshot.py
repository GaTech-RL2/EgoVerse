"""Build a private offline report from locally supplied PEAR metadata."""

import argparse
import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path

from .pear_collection_metrics import collection, need
from .pear_fixed_evaluation import fixed_evaluation
from .pear_update_progress import project


def snapshot(*, ledger=None, sampled=None, split_bytes=None, evaluations=()):
    """Accept the arguments of the three validators. Return aggregate fields only."""
    need(
        ledger is not None or sampled is not None or evaluations,
        "No observations supplied",
    )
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
    seen = set()
    for receipt in evaluations:
        need(
            split_bytes is not None and receipt["step"] not in seen,
            "Missing split or repeated checkpoint",
        )
        fixed.append(fixed_evaluation(split_bytes, **receipt))
        seen.add(receipt["step"])
    fixed.sort(key=lambda item: item["checkpoint"])
    return dict(training=training, collection=draws, evaluations=fixed)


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
</style><body><main><h1>PEAR training snapshot</h1>"""
    ]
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
    if data["evaluations"]:
        output.append("<h2>Independent LIBERO evaluation</h2>")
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
    return "".join(output) + "</main></body></html>"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "packet",
        type=Path,
        help="Local JSON containing ledger, sampled and/or evaluations",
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
