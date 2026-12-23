"""Verify the CP10–14 fixed LIBERO chain and paired reset counts offline."""

import json
import re
from collections import Counter
from hashlib import sha256
from math import comb
from typing import Mapping

from .pear_checkpoint_ingestion import decode, release, slim
from .pear_collection_metrics import need
from .pear_fixed_evaluation import TOTAL, split_roster


def matched_chain(
    previous, items, *, lineage, model, revision, recipe_reference, checkpoints
):
    """Replay the original CP8–14 journal from a trusted CP7 predecessor.

    Each item holds the compressed release records and corresponding observation.
    The public projection contains only validated step numbers and update counts.
    """
    need(
        previous["step"] == 7 and len(items) == 7,
        "original predecessor and seven releases required",
    )
    accepted = []
    prior = None
    parent = None
    for step, item in enumerate(items, 8):
        records = item["records"]
        current = release(
            step,
            previous,
            records,
            item["observation"],
            lineage=lineage,
            model=model,
            revision=revision,
            checkpoint_sha256=checkpoints[str(step)],
        )
        delta = decode(records["durable"])
        policy = decode(records["policy"])
        if step >= 10:
            need(
                policy["previous_policy_reference"] == prior
                and policy["episode_recipe_reference"] == recipe_reference
                and delta["completed_updates"] == step - 7
                and delta["context"]["incoming_step"] == step
                and delta["previous_update_id"] == parent,
                "mismatched policy, recipe or parent",
            )
            accepted.append(dict(checkpoint=step, completed_updates=step - 7))
        prior = slim(records["policy"]["reference"])
        parent = delta["new_update_id"]
        previous = current
    return accepted


def export_metadata(
    released, records, *, export_reference, config_sha256, config, members, sources
):
    """Join a verified release to the original export without opening any URI.

    The caller supplies independent export and config pins, three inline gzip
    records, raw metadata bytes and a name-to-bytes mapping of exporter source.
    This checks recorded claims only. No source is executed or model data read.
    """
    step = released["step"]
    fingerprint = released["fingerprint"]
    need(
        type(step) is int
        and 10 <= step <= 14
        and released["scope"] == "GSPO"
        and re.fullmatch("[0-9a-f]{64}", fingerprint)
        and sha256(config).hexdigest() == config_sha256
        and sha256(members).hexdigest() == json.loads(config)["members"],
        "wrong release or configuration",
    )
    manifest = json.loads(members)
    need(
        isinstance(manifest, dict)
        and len(manifest) == 10
        and f"prepare_cp{step}.py" in manifest
        and sources.keys() == manifest.keys()
        and all(
            name not in ("", ".", "..")
            and "/" not in name
            and "\\" not in name
            and sha256(sources[name]).hexdigest() == digest
            for name, digest in manifest.items()
        ),
        "exporter source mismatch",
    )

    def bound(key, reference):
        record = records[key]
        need(record["reference"] == reference, "unexpected export record")
        return decode(record)

    export = bound("export", export_reference)
    bundle = bound("bundle", released["inference_bundle"])
    proposal = bound("proposal", export["proposal_reference"])
    need(
        export["config"] == config_sha256
        and export["model_step"]
        == bundle["logical_step"]
        == proposal["logical_step"]
        == step
        and export["checkpoint_reference"]
        == bundle["source_checkpoint_reference"]
        == proposal["checkpoint_reference"]
        == released["checkpoint"]
        and export["inference_bundle_reference"]
        == proposal["inference_bundle_reference"]
        == released["inference_bundle"]
        and export["inference_fingerprint_sha256"]
        == bundle["inference_fingerprint_sha256"]
        == proposal["inference_fingerprint_sha256"]
        == fingerprint
        and proposal["served_model"] == released["served_id"],
        "export and serving identities differ",
    )
    need(
        export["inverse"]["lossless_FP32"] is True
        and export["inverse"]["named"]
        == export["expert"]["full_factors"]
        == bundle["tensor_count"]
        == 1160
        and bundle["total_elements"] == 7_551_303_680
        and proposal["episodes_per_optimizer_update"] == 512
        and proposal["server_context_tokens"] == 256_000
        and proposal["sampler_top_k"] == 128,
        "incomplete factor or sampling metadata",
    )
    need(
        all(
            type(export[k]) is int and export[k] == 0
            for k in ("model_calls", "optimizer_calls")
        )
        and all(
            export[k] is False
            for k in (
                "serving_ACK",
                "policy_published",
                "training_enabled",
                "server_started",
            )
        )
        and all(
            bundle[k] is False
            for k in (
                "qualification_only",
                "merge_performed",
                "dtype_cast_performed",
                "optimizer_moments_exported",
            )
        )
        and all(
            proposal[k] is False
            for k in ("qualification_only", "execution_enabled", "ACK_emitted")
        ),
        "unexpected conversion, qualification or execution",
    )
    return dict(
        checkpoint=step,
        source_files=len(manifest),
        named_factors=bundle["tensor_count"],
    )


def paired(split_bytes: bytes, baseline: Mapping, candidate: Mapping):
    """Compare complete binary grades on the fixed roster with an exact paired test.

    Both mappings use the same reset keys from the pinned split. Counts remain
    private until every reset has exactly one native grade for each policy.
    """
    _, members = split_roster(split_bytes)
    need(
        len({m["scene_sha256"] for m in members.values()}) == TOTAL
        and len({m["task"] for m in members.values()}) == 30,
        "different scene or task roster",
    )
    for values in (baseline, candidate):
        need(
            values.keys() == members.keys()
            and all(type(n) is int and n in (0, 1) for n in values.values()),
            "complete matched native grades required",
        )
    pairs = Counter((baseline[k], candidate[k]) for k in members)
    gained, lost = pairs[0, 1], pairs[1, 0]
    discordant = gained + lost
    prob = min(
        1.0,
        2
        * sum(comb(discordant, k) for k in range(min(gained, lost) + 1))
        / (2**discordant),
    )
    return dict(
        paired=TOTAL,
        gained=gained,
        lost=lost,
        retained=pairs[1, 1],
        neither=pairs[0, 0],
        delta_pp=100 * (gained - lost) / TOTAL,
        discordant=discordant,
        two_sided_p=prob,
    )
