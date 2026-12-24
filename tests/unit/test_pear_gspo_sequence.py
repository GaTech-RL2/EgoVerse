"""Complete-episode loss parity, immutable sampler receipts and memory bounds."""

import math
import random

import pytest

from reproductions.leact.cluster import efe_pear_gspo_packing as p
from reproductions.leact.cluster import efe_pear_gspo_sequence as g


@pytest.mark.parametrize("advantage", [-1.0, 0.0, 1.0])
@pytest.mark.parametrize("ratio", [0.97, 0.99, 1.0, 1.0003, 1.02])
@pytest.mark.parametrize("length", [2, 17])
def test_world32_scales_once_and_clips_whole_sequence(advantage, ratio, length):
    torch = pytest.importorskip("torch")
    # Different token ratios. Their mean log-ratio is exactly log(ratio).
    scores = torch.full((length, 129), -3.0, dtype=torch.float64)
    scores[:, 0] += math.log(ratio)
    scores[0, 0] -= 0.5
    scores[-1, 0] += 0.5
    scores.requires_grad_()
    old = torch.full((length,), -3.0, dtype=torch.float64)
    loss = g.world32_loss(scores, old, advantage, generated_tokens=length)
    expected = min(advantage * ratio, advantage * min(1.0004, max(0.985, ratio)))
    assert loss.item() / 32 == pytest.approx(-expected / 512)
    loss.backward()
    clipped = (ratio > 1.0004 and advantage > 0) or (ratio < 0.985 and advantage < 0)
    gradient = 0 if clipped else -advantage * ratio * 32 / (length * 512)
    assert scores.grad[:, 0].tolist() == pytest.approx([gradient] * length)
    assert torch.count_nonzero(scores.grad[:, 1:]) == 0 and old.grad is None
    metrics = g.ratio_metrics(scores[:, 0], old, advantage)
    assert metrics["sequence_ratio"] == pytest.approx(ratio)
    assert metrics["clipped_surrogate_active"] is clipped
    assert metrics["generated_tokens"] == length


@pytest.mark.parametrize(
    "bad",
    [
        "short",
        "empty",
        "mismatch",
        "half",
        "heads",
        "infinite",
        "positive",
        "grad",
        "wrong_length",
        "nan",
    ],
)
def test_objective_rejects_partial_or_unfrozen_inputs(bad):
    torch = pytest.importorskip("torch")
    n = 0 if bad == "empty" else 4
    scores = -torch.ones(n, 128 if bad == "heads" else 129)
    old = -torch.ones(n - 1 if bad == "mismatch" else n)
    if bad == "half":
        scores = scores.half()
    if bad == "infinite":
        scores[2, 0] = -math.inf
    if bad == "positive":
        old[0] = 1.0
    if bad == "grad":
        old.requires_grad_()
    if bad == "short":
        scores = scores[:2]
    with pytest.raises(ValueError):
        g.world32_loss(
            scores,
            old,
            math.nan if bad == "nan" else 1.0,
            generated_tokens=float(n) if bad == "wrong_length" else n,
        )


def example():
    common = dict(
        model_revision="test", policy_snapshot_sha256="a" * 64, generated_tokens=3
    )
    wire = {"sha256": "b" * 64}
    epref = {"sha256": "c" * 64}
    draw = dict(wire_reference=wire, sample_index=0, native_reward=1)
    group = dict(group_uid="group", native_outcomes=[1, 0] * 4)
    adv = 0.5 / (math.sqrt(2 / 7) + 1e-6)
    episode = dict(
        **common,
        episode_id="episode",
        input_ids=[9] * 7,
        generated_mask=[0, 1, 1, 0, 0, 1, 0],
        rollout_logprobs=[-1.0] * 7,
        turn_boundaries=[
            dict(turn=0, sample_start=1, sample_end=3),
            dict(turn=1, sample_start=5, sample_end=6),
        ],
        provenance=dict(
            wire_reference=wire, full_history_retained=True, uncertain_requests=[]
        ),
        group_uid="group",
        sample_index=0,
        native_success=1,
        native_reward=1,
        complete=True,
        is_training_data=True,
        native_close_completed=True,
        qualification_only=False,
        diagnostic_only=False,
        history_truncated=False,
        tokens_retokenized=False,
        advantage=adv,
        group_normalized_advantage=adv,
        suite="libero-pear-standard",
        config_id="example",
        scene_sha256="d" * 64,
    )
    turns = [
        dict(turn=i, generated_tokens=n, sampler_head_reference={"sha256": "f" * 64})
        for i, n in enumerate([2, 1])
    ]
    proof = dict(
        **common,
        schema="qwen4-original-episode-sampler-heads-v1",
        episode_id="episode",
        episode_reference=epref,
        turns=turns,
    )
    freeze = dict(
        **common,
        schema="qwen4-complete-original-sampler-verification-v1",
        episode_uid="episode",
        wire_reference=wire,
        turns=turns,
        original_response_full_readback_verified=True,
        original_head_recomputed_and_compared=True,
    )
    return episode, epref, proof, freeze, draw, group


def test_publisher_evidence_checked_without_loading_images():
    episode, epref, proof, freeze, draw, group = example()
    g.original_head(
        episode, epref, proof, freeze, draw, revision="test", policy="a" * 64
    )
    assert g.metadata(draw, group, episode)["episode_id"] == "episode"


@pytest.mark.parametrize(
    "idx,key,value",
    [
        (0, "generated_mask", [0, 1, 0, 0, 1, 1, 0]),
        (0, "generated_tokens", 4),
        (0, "model_revision", "foreign"),
        (0, "rollout_logprobs", [-1.0]),
        (2, "turns", []),
        (2, "policy_snapshot_sha256", "d" * 64),
        (3, "original_head_recomputed_and_compared", False),
        (3, "episode_uid", "other"),
        (4, "wire_reference", {}),
    ],
)
def test_no_sampler_substitution(idx, key, value):
    args = example()
    args[idx][key] = value
    with pytest.raises(ValueError):
        g.original_head(*args[:5], revision="test", policy="a" * 64)


@pytest.mark.parametrize(
    "key,value",
    [
        ("advantage", 12),
        ("group_normalized_advantage", 0),
        ("native_close_completed", False),
        ("sample_index", 1),
        ("is_training_data", False),
        ("diagnostic_only", True),
        ("history_truncated", True),
        ("tokens_retokenized", True),
        ("qualification_only", True),
        ("complete", False),
        ("native_reward", 0),
    ],
)
def test_reject_nontraining_data(key, value):
    episode, _, _, _, draw, group = example()
    episode[key] = value
    with pytest.raises(ValueError):
        g.metadata(draw, group, episode)


@pytest.mark.parametrize("seed", range(20))
def test_packing_conserves_whole_episodes(seed):
    rng = random.Random(seed)
    mean = 50000 + seed % 7 * 10000
    lengths = [
        min(256000, max(1, int(mean * rng.lognormvariate(0, 0.74) * 0.755)))
        for _ in range(448)
    ]
    lengths.extend(rng.randint(100, 18500) for _ in range(64))
    rng.shuffle(lengths)
    original = lengths.copy()
    fixed = p.node_peak([1] * 8) - 8 * p.variable_bytes(1)
    if sum(map(p.variable_bytes, lengths)) > 64 * (p.NODE_LIMIT - fixed):
        with pytest.raises(ValueError, match="cannot fit total host charge"):
            p.packing(lengths)
        return
    try:
        reference = p._first_fit_packing(lengths)
    except ValueError:
        reference = p._rebalance_host_order(
            lengths, list(map(p.variable_bytes, lengths))
        )

    def peak(order):
        return max(
            p.node_peak([lengths[i] for i in order[j : j + 8]])
            for j in range(0, 512, 8)
        )

    def maxima(order):
        return [max(lengths[i] for i in order[j : j + 32]) for j in range(0, 512, 32)]

    if peak(reference) > p.NODE_LIMIT:
        with pytest.raises(ValueError):
            p.packing(lengths)
        return
    order = p.packing(lengths)
    assert (
        order == p.packing(lengths)
        and sorted(order) == list(range(512))
        and lengths == original
    )
    assert peak(order) <= peak(reference) <= 1152 << 30
    assert maxima(order)[0] == max(lengths)
    assert all(a <= b for a, b in zip(maxima(order), maxima(reference), strict=True))
    if order != reference:
        assert sum(maxima(order)) < sum(maxima(reference))


@pytest.mark.parametrize(
    "lengths",
    [
        [1] * 511,
        [1] * 513,
        [256000] * 512,
        [256001] * 512,
        [0] * 512,
        [True] * 512,
        [1.0] * 512,
    ],
)
def test_reject_invalid_count_length_and_capacity(lengths):
    with pytest.raises(ValueError):
        p.packing(lengths)


def test_geometry_at_chunk_boundary_and_balanced_fallback():
    assert p.variable_bytes(65) - p.variable_bytes(64) == 655360 + 524288 + 34603008
    assert p.variable_bytes(64) - p.variable_bytes(63) == 655360 + 524288
    lengths = [210000] * 64 + [80000] * 232 + [32000] * 216
    with pytest.raises(ValueError):
        p._first_fit_packing(lengths)
    assert p.packing(lengths) == p._rebalance_host_order(
        lengths, list(map(p.variable_bytes, lengths))
    )


def cost_example():
    lengths = list(range(1, 513))
    order = list(reversed(range(512)))
    blocks = [lengths[k : k + 8] for k in range(0, 512, 8)]
    mean = sum(p.node_peak(block) for block in blocks) // 64
    peak = p.node_peak(blocks[-1])
    return dict(
        lengths=lengths,
        order=order,
        lower_limit=mean - 1,
        proposed_limit=peak,
        reserve=9,
        sampled_free=[peak + n for n in (20, 14, 10, 18)],
    )


def test_packing_comparison_is_opt_in_and_preserves_the_existing_plan():
    packet = cost_example()
    before = p.packing(packet["lengths"])
    assert p.compare_limits(**packet) is None
    with pytest.raises(ValueError, match="literal preview"):
        p.compare_limits(**packet, preview=1)
    result = p.compare_limits(**packet, preview=True)
    assert result["planning_only"] is True
    assert result["input_tokens"] == sum(range(1, 513))
    costs = result["planned_bytes"]
    assert len(costs) == 64
    assert costs[0] == p.node_peak(list(range(505, 513)))
    assert costs[-1] == p.node_peak(list(range(1, 9)))
    fixed = p.node_peak([1] * 8) - 8 * p.variable_bytes(1)
    total = sum(map(p.variable_bytes, range(1, 513))) + 64 * fixed
    assert sum(costs) == total
    assert result["peak_lower_bound_bytes"] == (total + 63) // 64
    assert result["required_bytes"] == [cost + 9 for cost in costs]
    assert result["sampled_margin_bytes"] == 1
    assert packet == cost_example()
    assert p.packing(packet["lengths"]) == before


def test_aggregate_impossibility_differs_from_failure_of_one_order():
    packet = cost_example()
    packet["lower_limit"] = packet["proposed_limit"] - 1
    with pytest.raises(ValueError, match="not ruled out"):
        p.compare_limits(**packet, preview=True)
    packet = cost_example()
    packet["proposed_limit"] -= 1
    with pytest.raises(ValueError, match="order exceeds"):
        p.compare_limits(**packet, preview=True)


def test_packing_comparison_rejects_equality_at_both_strict_boundaries():
    packet = cost_example()
    packet["lengths"] = [1] * 512
    packet["lower_limit"] = p.node_peak([1] * 8)
    with pytest.raises(ValueError, match="not ruled out"):
        p.compare_limits(**packet, preview=True)
    packet = cost_example()
    packet["sampled_free"][2] -= 1
    with pytest.raises(ValueError, match="headroom"):
        p.compare_limits(**packet, preview=True)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("order", [0] * 512),
        ("order", [False, *range(1, 512)]),
        ("lengths", [1] * 511),
        ("lengths", [0] * 512),
        ("lower_limit", True),
        ("proposed_limit", 1.0),
        ("reserve", -1),
        ("sampled_free", [1] * 3),
        ("sampled_free", [1, 1, 1, False]),
    ],
)
def test_packing_comparison_rejects_incomplete_or_malformed_inputs(key, value):
    with pytest.raises(ValueError):
        p.compare_limits(**dict(cost_example(), **{key: value}), preview=True)
