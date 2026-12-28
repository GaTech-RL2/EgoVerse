"""Complete-episode GSPO and publisher checks for the CP14/CP15 recipe.

The loss uses original rollout-sampler probabilities for the entire response.
The current probabilities must be normalized over the full vocabulary.
This module has no controller, optimizer or model-loading side effects.
"""

import math
import re


def need(ok, message):
    if not ok:
        raise ValueError(message)


def original_head(episode, epref, proof, freeze, draw, *, revision, policy):
    """Check the publisher's metadata for every turn, without reopening model responses."""
    need(
        type(revision) is str and revision and re.fullmatch(r"[0-9a-f]{64}", policy),
        "model identity",
    )

    # The wire and each per-turn head are references. The publisher already
    # compared the payloads. This pass never opens a generation response.
    uid = episode["episode_id"]
    tokens = episode["generated_tokens"]
    need(
        proof["schema"] == "qwen4-original-episode-sampler-heads-v1"
        and freeze["schema"] == "qwen4-complete-original-sampler-verification-v1"
        and proof["episode_id"] == freeze["episode_uid"] == uid
        and proof["model_revision"]
        == episode["model_revision"]
        == freeze["model_revision"]
        == revision
        and proof["policy_snapshot_sha256"]
        == episode["policy_snapshot_sha256"]
        == freeze["policy_snapshot_sha256"]
        == policy
        and proof["generated_tokens"] == freeze["generated_tokens"] == tokens
        and proof["episode_reference"] == epref
        and freeze["wire_reference"]
        == draw["wire_reference"]
        == episode["provenance"]["wire_reference"]
        and freeze["original_response_full_readback_verified"] is True
        and freeze["original_head_recomputed_and_compared"] is True,
        "Unverified publisher receipt",
    )
    turns = proof["turns"]
    boundaries = episode["turn_boundaries"]
    need(
        turns == freeze["turns"] and len(turns) == len(boundaries) > 0,
        "Missing or changed turn",
    )
    total = last = 0
    inputs = len(episode["input_ids"])
    need(
        len(episode["generated_mask"]) == len(episode["rollout_logprobs"]) == inputs
        and type(tokens) is int
        and 0 < tokens <= inputs <= 256000,
        "History length",
    )
    for n, (turn, bound) in enumerate(zip(turns, boundaries, strict=True)):
        start, end = bound["sample_start"], bound["sample_end"]
        count = turn["generated_tokens"]
        need(
            type(count) is int
            and count > 0
            and type(start) is type(end) is int
            and turn["turn"] == n == bound["turn"]
            and last <= start < end <= inputs
            and end - start == count
            and re.fullmatch(r"[0-9a-f]{64}", turn["sampler_head_reference"]["sha256"]),
            "Turn alignment",
        )
        need(
            not any(episode["generated_mask"][last:start])
            and all(episode["generated_mask"][start:end]),
            "Generated mask differs from turn",
        )
        total += count
        last = end
    need(
        total == tokens and not any(episode["generated_mask"][last:]),
        "Missing generated positions",
    )


def metadata(draw, group, episode):
    """Project a native training draw after checking the eight-draw group advantage."""
    i = draw["sample_index"]
    outcomes = group["native_outcomes"]
    need(
        type(i) is int
        and 0 <= i < 8
        and episode["sample_index"] == i
        and len(outcomes) == 8
        and set(outcomes) == {0, 1}
        and episode["group_uid"] == group["group_uid"]
        and episode["native_success"] == outcomes[i] == draw["native_reward"]
        and episode["native_reward"] == outcomes[i]
        and episode["complete"] is episode["is_training_data"] is True
        and episode["native_close_completed"] is True
        and episode["qualification_only"] is False
        and episode["diagnostic_only"]
        is episode["history_truncated"]
        is episode["tokens_retokenized"]
        is False
        and episode["provenance"]["full_history_retained"] is True
        and episode["provenance"]["uncertain_requests"] == [],
        "Invalid draw or incomplete native response",
    )
    mean = sum(outcomes) / 8
    std = math.sqrt(sum((x - mean) ** 2 for x in outcomes) / 7) + 1e-6
    need(
        episode["advantage"] == episode["group_normalized_advantage"]
        and math.isclose(
            episode["advantage"],
            (outcomes[i] - mean) / std,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ),
        "Advantage differs from admitted eight draws",
    )
    return {
        k: episode[k]
        for k in (
            "episode_id",
            "suite",
            "group_uid",
            "sample_index",
            "config_id",
            "native_success",
            "advantage",
            "generated_tokens",
            "scene_sha256",
        )
    }


VERSION = "pear.libero_sequence_gspo_candidate.v1"


def gspo_sequence_loss(
    current_logp,
    behavior_logp,
    advantage,
    *,
    full_generated_token_count,
    global_episode_count=512,
    clip_low=3e-4,
    clip_high=4e-4,
    gradient_reduction="sum",
    data_parallel_size=1,
):
    """One complete response contributes to the globally averaged cohort loss.

    Current probabilities must use full-vocabulary normalization. Behavior
    probabilities are the immutable probabilities used to sample that response.
    All generated turns of an episode form one sequence. A chunk cannot compute
    its own ratio: clipping uses the complete response mean log likelihood ratio.
    """
    import torch

    if (
        current_logp.ndim != 1
        or behavior_logp.shape != current_logp.shape
        or current_logp.numel() == 0
        or type(full_generated_token_count) is not int
        or current_logp.numel() != full_generated_token_count
    ):
        raise ValueError("Complete aligned generated-token sequence required")
    if (
        current_logp.dtype not in (torch.float32, torch.float64)
        or behavior_logp.dtype not in (torch.float32, torch.float64)
        or behavior_logp.requires_grad
    ):
        raise ValueError(
            "FP32/64 current and frozen behavior log probabilities required"
        )
    if (
        type(advantage) not in (int, float)
        or not math.isfinite(advantage)
        or type(global_episode_count) is not int
        or global_episode_count <= 0
        or gradient_reduction not in ("sum", "mean")
        or type(data_parallel_size) is not int
        or data_parallel_size <= 0
        or not 0 < clip_low < 1
        or not 0 < clip_high < 1
    ):
        raise ValueError(
            "Finite advantage, global episode count and valid clipping/reduction required"
        )
    old = behavior_logp.to(device=current_logp.device, dtype=current_logp.dtype)
    if any(
        not torch.isfinite(x).all() or (x > 1e-5).any() for x in (current_logp, old)
    ):
        raise ValueError("Invalid normalized log probability")
    log_ratio = (current_logp - old).mean()
    if not torch.isfinite(log_ratio) or log_ratio.detach() > math.log(
        torch.finfo(current_logp.dtype).max
    ):
        raise ValueError("Sequence ratio cannot be represented; reject before backward")
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - clip_low, 1 + clip_high)
    surrogate = torch.minimum(ratio * float(advantage), clipped * float(advantage))
    scale = data_parallel_size if gradient_reduction == "mean" else 1
    loss = -surrogate * (scale / global_episode_count)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite GSPO loss")
    return loss


def world32_loss(scores, sampled_q, advantage, *, generated_tokens):
    """Apply the run's asymmetric clip and compensate once for DP mean reduction.

    Scores have one chosen token and the original 128 head entries per position.
    All 16 batches add into the same cohort mean. The denominator is episodes.
    """
    need(
        scores.shape == (generated_tokens, 129),
        "Original sampled/top128 score rows required",
    )
    return gspo_sequence_loss(
        scores[:, 0],
        sampled_q,
        advantage,
        full_generated_token_count=generated_tokens,
        global_episode_count=512,
        clip_low=0.015,
        clip_high=4e-4,
        gradient_reduction="mean",
        data_parallel_size=32,
    )


def ratio_metrics(current, behavior, advantage):
    """Log detached pre-step drift and sign-sensitive clipping, one record per real sequence."""
    value = float((current.detach() - behavior.detach().to(current)).mean())
    need(math.isfinite(value), "invalid log ratio")
    ratio = math.exp(value)
    return dict(
        sequence_ratio=ratio,
        mean_log_ratio=value,
        ratio_outside_clip=ratio < 1 - 0.015 or ratio > 1 + 0.0004,
        clipped_surrogate_active=(advantage > 0 and ratio > 1 + 0.0004)
        or (advantage < 0 and ratio < 1 - 0.015),
        generated_tokens=current.numel(),
    )


def suite_loss_preview(
    scores, sampled_q, advantage, *, generated_tokens, suite, weights, preview=False
):
    """Compare a single weighted episode with the fixed world32 objective.

    Supply an independently authenticated training suite and the entire recipe
    weight table. The returned gradient bounds apply to the pre-reduction loss
    and separate full-vocabulary logits at each generated position.
    """
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None

    recipe = {"libero-pear-standard": 1.0, "procedural_reasoning": 0.25}
    need(type(suite) is str and suite in recipe, "unknown training suite")
    need(
        type(weights) is dict
        and weights.keys() == recipe.keys()
        and all(type(v) in (int, float) and v == recipe[k] for k, v in weights.items()),
        "unexpected suite weights",
    )
    weight = recipe[suite]
    control = world32_loss(
        scores, sampled_q, advantage, generated_tokens=generated_tokens
    )

    # Use the loss dtype for the clamp comparison, including rounded ties.
    chosen = scores[:, 0].detach()
    ratio = (chosen - sampled_q.detach().to(chosen)).mean().exp()
    clipped = ratio.clamp(0.985, 1.0004)
    outside = bool(ratio != clipped)
    active = outside and bool(ratio * advantage > clipped * advantage)
    slope = 0.0 if active else float(control.detach()) / generated_tokens
    if outside and bool(ratio * advantage == clipped * advantage):
        # minimum shares the derivative at a tie. The clamped branch is flat here.
        slope *= 0.5

    # For a chosen probability p, the other probabilities sum to 1-p.
    # Their squared sum lies between zero and (1-p)^2.
    lower = slope * slope * float(chosen.double().expm1().square().sum())
    need(math.isfinite(2 * lower), "nonfinite gradient bound")
    weighted = lower * weight**2
    return control * weight, dict(
        suite=suite,
        weight=weight,
        clipped_surrogate_active=active,
        unweighted_logit_gradient_sq=(lower, 2 * lower),
        logit_gradient_sq=(weighted, 2 * weighted),
    )
