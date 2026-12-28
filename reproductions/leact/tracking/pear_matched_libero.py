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


def _export_document(raw, digest):
    def unique(pairs):
        result = dict(pairs)
        need(len(pairs) == len(result), "duplicate export metadata key")
        return result

    need(
        type(raw) is bytes and sha256(raw).hexdigest() == digest,
        "changed export metadata",
    )
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    need(isinstance(value, dict), "expected a metadata object")
    json.dumps(value, allow_nan=False)
    return value


def _export_sizes(bundle, expected):
    """Build the part inventory from the original order and contiguous FP32 spans."""
    count = expected["tensor_count"]
    total = expected["total_elements"]
    order = bundle["parameter_order"]
    weights = bundle["weights"]
    need(
        all(
            type(n) is int and n > 0
            for n in (
                count,
                total,
                expected["part_count"],
                bundle["tensor_count"],
                bundle["total_elements"],
                bundle["raw_FP32_weight_bytes"],
            )
        )
        and isinstance(order, list)
        and isinstance(weights, dict)
        and count == bundle["tensor_count"] == len(order) == len(weights)
        and all(isinstance(k, str) and k.strip() for k in order)
        and set(order) == weights.keys()
        and total == bundle["total_elements"]
        and bundle["raw_FP32_weight_bytes"] == total * 4,
        "different export geometry",
    )
    sizes = {}
    measured = 0
    for key in order:
        weight = weights[key]
        chunks = weight["parts"]
        need(
            weight["dtype"] == "float32" and isinstance(chunks, list) and chunks,
            "invalid FP32 weight",
        )
        cursor = 0
        for chunk in chunks:
            label, start, length, size = (
                chunk[k] for k in ("file", "offset", "elements", "bytes")
            )
            need(
                isinstance(label, str)
                and re.fullmatch(r"[a-z0-9][a-z0-9_-]*\.safetensors", label)
                and label not in sizes
                and type(start) is type(length) is type(size) is int
                and start == cursor
                and 1 <= length <= 2**24
                and length * 4 <= size <= 64 * 1024**2 + 4096,
                "invalid export part",
            )
            sizes[label] = size
            cursor += length
        measured += cursor
    need(
        measured == total and len(sizes) == expected["part_count"],
        "incomplete partition",
    )
    return sizes


def compare_export_inventory(
    released, files, *, policy, manifest, readback, marker, expected, preview=False
):
    """Compare independently saved metadata and file observations for one release.

    Pass a trusted release result, original JSON bytes, an independent marker
    pin and expected counts. The caller authenticates the complete file listing,
    including regular-file status without following links. No file is opened.
    """
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None

    try:
        step = released["step"]
        checkpoint = released["checkpoint"]
        reference = released["inference_bundle"]
        record = _export_document(policy, released["policy_sha256"])
        bundle = _export_document(manifest, reference["sha256"])
        owner = _export_document(marker, expected["marker_sha256"])
        need(
            type(readback) is bytes
            and readback == manifest
            and type(reference["bytes"]) is int
            and reference["bytes"] == len(manifest)
            and released["scope"] == "GSPO"
            and type(step) is int
            and step >= 8
            and all(
                type(n) is int and n == step
                for n in (
                    record["logical_step"],
                    record["adapter_step"],
                    bundle["logical_step"],
                )
            )
            and isinstance(bundle["model_revision"], str)
            and bundle["model_revision"].strip()
            and record["model_revision"] == bundle["model_revision"]
            and isinstance(bundle["context"], dict)
            and record["checkpoint_reference"]
            == bundle["source_checkpoint_reference"]
            == checkpoint
            and record["inference_bundle_reference"] == reference
            and record["qualification_only"] is False
            and all(
                bundle[k] is False
                for k in (
                    "merge_performed",
                    "dtype_cast_performed",
                    "qualification_only",
                    "optimizer_moments_exported",
                )
            ),
            "export does not match release",
        )
        for ref in (
            checkpoint,
            record["checkpoint_reference"],
            bundle["source_checkpoint_reference"],
            owner["checkpoint_reference"],
            record["inference_bundle_reference"],
            released["weights"],
            bundle["unmerged_checkpoint_reference"],
        ):
            need(
                isinstance(ref["sha256"], str)
                and re.fullmatch("[a-f0-9]{64}", ref["sha256"])
                and type(ref["bytes"]) is int
                and ref["bytes"] > 0,
                "incomplete checkpoint reference",
            )
        fields = (
            "source_checkpoint_reference",
            "unmerged_checkpoint_reference",
            "base_checkpoint_manifest_reference",
            "model_revision",
            "logical_step",
            "context",
            "parameter_order",
            "weights",
        )
        body = json.dumps(
            {k: bundle[k] for k in fields},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        fingerprint = sha256(body.encode()).hexdigest()
        need(
            all(
                released["weights"][k] == bundle["unmerged_checkpoint_reference"][k]
                for k in ("bytes", "sha256")
            )
            and fingerprint
            == released["fingerprint"]
            == bundle["inference_fingerprint_sha256"]
            == record["weights_fingerprint_sha256"]
            == record["inference_fingerprint_sha256"]
            and owner
            == dict(
                checkpoint_reference=checkpoint,
                inference_fingerprint_sha256=fingerprint,
            ),
            "different weights or export owner",
        )
        sizes = _export_sizes(bundle, expected)
        sizes.update(manifest=len(manifest), marker=len(marker))
        need(
            isinstance(files, list) and len(files) == len(sizes),
            "different inventory length",
        )
        names = set()
        for entry in files:
            name = entry["name"]
            need(
                name in sizes
                and name not in names
                and entry["regular"] is True
                and type(entry["bytes"]) is int
                and entry["bytes"] == sizes[name],
                "unexpected, repeated or incomplete export file",
            )
            names.add(name)
        return dict(checkpoint=step, files=len(sizes), bytes=sum(sizes.values()))
    except (KeyError, TypeError, RecursionError) as exc:
        raise ValueError("missing or invalid export evidence") from exc
