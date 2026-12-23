"""Verify the CP10–14 fixed LIBERO chain and paired reset counts offline."""

from collections import Counter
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
