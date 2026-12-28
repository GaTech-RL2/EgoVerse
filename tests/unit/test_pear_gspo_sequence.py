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


def test_host_budgets_are_opt_in_and_preserve_an_order_that_already_fits():
    lengths = list(range(1, 513))
    order = p.packing(lengths)
    original_limit = p.NODE_LIMIT
    budgets = tuple(
        max(
            p.node_peak([lengths[i] for i in order[j : j + 8]])
            for j in range(8 * host, 512, 32)
        )
        for host in range(4)
    )
    assert p.compare_host_budgets(lengths, order, budgets=budgets) is None
    with pytest.raises(ValueError, match="literal preview"):
        p.compare_host_budgets(lengths, order, budgets=budgets, preview=1)
    report = p.compare_host_budgets(lengths, order, budgets=budgets, preview=True)
    assert report["planning_only"] is True
    assert report["initial_peaks"] == report["proposed_peaks"] == list(budgets)
    assert report["proposed_order"] == order == p.packing(lengths)
    assert report["proposed_order"] is not order
    assert p.NODE_LIMIT == original_limit


@pytest.mark.parametrize("count", [1, 2, 3])
def test_host_budgets_swap_whole_histories_inside_each_batch(count):
    # At these lengths each token has the same cost. Only exchanging
    # exactly count histories can transfer one token's charge.
    source = [11] * 8
    peer = [11 - count] + [12] * 7
    unit = p.variable_bytes(11) - p.variable_bytes(10)
    light = p.node_peak([1] * 8)
    budgets = [light, p.node_peak(peer) + unit, light, p.node_peak(source) - unit]
    order = list(reversed(range(512)))
    lengths = ([1] * 8 + peer + [1] * 8 + source)[::-1] * 16
    snapshot = lengths.copy(), order.copy(), budgets.copy()
    report = p.compare_host_budgets(lengths, order, budgets=budgets, preview=True)
    assert report == p.compare_host_budgets(
        lengths, order, budgets=budgets, preview=True
    )
    assert (lengths, order, budgets) == snapshot
    assert report["blocked_batch"] is report["reason"] is None
    assert report["initial_peaks"] == [
        light,
        p.node_peak(peer),
        light,
        p.node_peak(source),
    ]
    assert report["proposed_peaks"] == budgets
    proposed = report["proposed_order"]
    assert sorted(proposed) == list(range(512))
    for start in range(0, 512, 32):
        given = order[start : start + 32]
        batch = proposed[start : start + 32]
        assert sorted(batch) == sorted(given)
        assert max(lengths[i] for i in batch) == max(lengths[i] for i in given)
        # Equal lengths still have distinct IDs. Ties favor earlier slots.
        expected = given.copy()
        expected[8 : 8 + count], expected[24 : 24 + count] = (
            given[24 : 24 + count],
            given[8 : 8 + count],
        )
        assert batch == expected
        assert [
            p.node_peak([lengths[i] for i in batch[k : k + 8]]) for k in range(0, 32, 8)
        ] == budgets


def test_host_budgets_repeat_moves_across_a_chunk_boundary():
    lengths = [65] * 8 + [64] * 8 + [1] * 496
    order = tuple(range(512))
    light = p.node_peak([1] * 8)
    budgets = [p.node_peak([65] * n + [64] * (8 - n)) for n in (3, 5)] + [light, light]
    result = p.compare_host_budgets(lengths, order, budgets=budgets, preview=True)
    proposed = result["proposed_order"]
    assert result["proposed_peaks"] == budgets
    assert sorted(proposed[:16]) == list(range(16))
    assert sum(i < 8 for i in proposed[:8]) == 3
    assert proposed[16:] == list(order[16:])


@pytest.mark.parametrize(
    "spare,reason", [(0, "batch exceeds total budget"), (2, "no safe exchange found")]
)
def test_host_budgets_late_failure_never_returns_a_partial_order(spare, reason):
    # The first batch can exchange a long history. The last has no unequal pair.
    lengths = [3] * 8 + [1] * 472 + [2] * 32
    order = list(range(512))
    peak = p.node_peak([2] * 8)
    budgets = [peak - 1, peak + spare, peak, peak]
    snapshot = lengths.copy(), order.copy(), budgets.copy()
    result = p.compare_host_budgets(lengths, order, budgets=budgets, preview=True)
    assert result["blocked_batch"] == 15
    assert result["reason"] == reason
    assert result["proposed_order"] is result["proposed_peaks"] is None
    assert (lengths, order, budgets) == snapshot


@pytest.mark.parametrize(
    "key,value",
    [
        ("order", [0] * 512),
        ("order", [False, *range(1, 512)]),
        ("order", [*range(511), 512]),
        ("lengths", [1] * 511),
        ("lengths", [0] * 512),
        ("lengths", [1.0] * 512),
        ("lengths", [True] * 512),
        ("lengths", [256001] * 512),
        ("lengths", [1] * 511 + [2]),
        ("budgets", [1] * 3),
        ("budgets", [1, 1, 1, True]),
        ("budgets", [1, 1, 1, 2.0]),
        ("budgets", [1, 1, 1, 0]),
    ],
)
def test_host_budgets_reject_invalid_inputs(key, value):
    args = dict(lengths=[1] * 512, order=list(range(512)), budgets=[p.NODE_LIMIT] * 4)
    args[key] = value
    with pytest.raises(ValueError):
        p.compare_host_budgets(**args, preview=True)


def margin_example(peer):
    # All lengths are in the same chunk. One token changes the charge by one unit.
    unit = p.variable_bytes(10) - p.variable_bytes(9)
    reserve = 7
    batch = [10] * 8 + [9] * 8 + peer * 2
    budgets = [
        p.node_peak([10] * 8) - unit,
        p.node_peak([9] * 8) + unit,
        p.node_peak(peer) + 4 * unit,
        p.node_peak(peer) + 4 * unit,
    ]
    return {
        "lengths": batch[::-1] * 16,
        "order": list(reversed(range(512))),
        "budgets": budgets,
        "sampled_free": [n + reserve + 1 for n in budgets],
        "reserve": reserve,
        "target": 2 * unit,
    }


@pytest.mark.parametrize(
    ("peer", "swaps"),
    [
        ([8] + [12] * 7, [(1, 16), (8, 24)]),
        # A pair can transfer the same charge. Prefer the single swap.
        ([8] + [10] * 7, [(1, 16), (8, 24)]),
        ([5, 11] + [12] * 6, [(0, 16), (1, 18), (8, 24), (9, 26)]),
    ],
)
def test_host_margins_preserve_batches_and_break_ties_by_host_then_slot(peer, swaps):
    packet = margin_example(peer)
    lengths, order = packet["lengths"], packet["order"]
    base = p.compare_host_budgets(
        lengths, order, budgets=packet["budgets"], preview=True
    )
    result = p.compare_host_margins(**packet, preview=True)
    assert packet == margin_example(peer)
    assert result == p.compare_host_margins(**packet, preview=True)
    assert result["planning_only"] is True
    assert result["baseline_order"] == base["proposed_order"] != order
    assert min(result["initial_margin_bytes"]) == 1
    assert min(result["proposed_margin_bytes"]) == packet["target"] + 1
    proposal = result["proposed_order"]
    assert sorted(proposal) == list(range(512))
    for start in range(0, 512, 32):
        before = order[start : start + 32]
        after = proposal[start : start + 32]
        expected = result["baseline_order"][start : start + 32]
        for i, j in swaps:
            expected[i], expected[j] = expected[j], expected[i]
        assert after == expected
        assert sorted(before) == sorted(after)
        for aggregate in (sum, max):
            assert aggregate(lengths[i] for i in before) == aggregate(
                lengths[i] for i in after
            )

    def charges(ids):
        return [
            p.node_peak([lengths[i] for i in ids[k : k + 8]]) for k in range(0, 512, 8)
        ]

    planned = result["planned_bytes"]
    assert planned == charges(proposal)
    assert sum(planned) == sum(charges(order))
    assert result["required_bytes"] == [n + packet["reserve"] for n in planned]
    for k, required in enumerate(result["required_bytes"]):
        assert required < packet["sampled_free"][k % 4]
        assert planned[k] <= packet["budgets"][k % 4]


def test_host_margins_are_opt_in_and_do_not_change_a_fitting_order():
    packet = margin_example([8] + [12] * 7)
    limit = p.NODE_LIMIT
    assert p.compare_host_margins(**packet) is None
    with pytest.raises(ValueError, match="literal preview"):
        p.compare_host_margins(**packet, preview=1)
    # This order fits, even though its minimum margin is below the target.
    packet["order"] = p.compare_host_margins(**packet, preview=True)["baseline_order"]
    result = p.compare_host_margins(**packet, preview=True)
    assert result["proposed_order"] == result["baseline_order"] == packet["order"]
    assert result["proposed_margin_bytes"] == result["initial_margin_bytes"]
    assert p.NODE_LIMIT == limit


def test_host_margins_keep_the_repair_when_no_exchange_helps():
    packet = margin_example([12] * 8)
    result = p.compare_host_margins(**packet, preview=True)
    assert result["proposed_order"] == result["baseline_order"] != packet["order"]
    assert result["proposed_margin_bytes"] == result["initial_margin_bytes"]


def test_host_margins_leave_high_margin_batches_untouched():
    packet = margin_example([8] + [12] * 7)
    packet["lengths"][:-32] = [1] * 480
    result = p.compare_host_margins(**packet, preview=True)
    assert result["proposed_order"][:32] != result["baseline_order"][:32]
    assert result["proposed_order"][32:] == packet["order"][32:]


def test_host_margins_never_reduce_spare_room_in_an_already_valid_batch():
    packet = margin_example([8] + [12] * 7)
    baseline = p.compare_host_margins(**packet, preview=True)["baseline_order"]
    packet["order"][32:] = baseline[32:]
    result = p.compare_host_margins(**packet, preview=True)
    assert result["baseline_order"] == baseline

    def minimum(order, start):
        return min(
            cap - p.node_peak([packet["lengths"][i] for i in order[j : j + 8]])
            for cap, j in zip(
                packet["budgets"], range(start, start + 32, 8), strict=True
            )
        )

    for offset in range(32, 512, 32):
        assert (
            minimum(result["proposed_order"], offset)
            >= minimum(packet["order"], offset)
            >= 0
        )


def test_host_margins_require_strict_headroom_and_reject_sampled_regression():
    packet = margin_example([8] + [12] * 7)
    packet["sampled_free"][0] -= 1
    with pytest.raises(ValueError, match="sampled headroom"):
        p.compare_host_margins(**packet, preview=True)
    # The margin under the planning caps improves, but the tightest sample would lose room.
    packet = margin_example([8] + [12] * 7)
    for j in (0, 1, 3):
        packet["sampled_free"][j] += 10 * packet["target"]
    with pytest.raises(ValueError, match="sampled margin"):
        p.compare_host_margins(**packet, preview=True)


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("budgets", [1] * 4),
        ("order", [0] * 512),
        ("lengths", [1] * 511 + [True]),
        ("target", 0),
        ("target", True),
        ("reserve", 1.0),
        ("sampled_free", [1] * 3),
        ("sampled_free", [1, 2, 3, False]),
    ],
)
def test_host_margins_require_valid_inputs_and_a_complete_repair(key, bad):
    packet = margin_example([8] + [12] * 7)
    packet[key] = bad
    with pytest.raises(ValueError):
        p.compare_host_margins(**packet, preview=True)


def projection_example():
    lengths = [1 + i for i in range(512)]
    order = list(reversed(range(512)))
    charges = [
        p.node_peak([lengths[i] for i in order[j : j + 8]]) for j in range(0, 512, 8)
    ]
    budgets = [max(charges[i::4]) for i in range(4)]
    required = [n + 7 for n in charges]
    common = dict(
        context="example",
        update="next",
        cohort="fresh",
        selection="draws",
        tokens=1024,
        objective=b"objective",
        loss=b"loss",
    )
    return dict(
        records=dict(
            publication=True,
            journal=True,
            profile=True,
            request=True,
            replies=1,
            plan=True,
        ),
        expected=dict(common, prior_cohort="prior", order=order),
        sample=dict(cohort="fresh", tokens=1024, lengths=lengths),
        plan=dict(
            common,
            lengths=lengths.copy(),
            order=order.copy(),
            planned_bytes=charges,
            required_bytes=required,
        ),
        reserve=7,
        budgets=budgets,
        sampled_free=[n + 8 for n in budgets],
    )


def test_packing_projection_all_receipt_patterns():
    packet = projection_example()
    keys = list(packet["records"])
    for mask in range(64):
        flags = {key: bool(mask & (1 << i)) for i, key in enumerate(keys)}
        flags["replies"] = int(flags["replies"])
        if mask == 63:
            report = p.audit_packing_projection(**packet, preview=True)
            assert report["missing"] is None
        elif mask & (mask + 1):
            with pytest.raises(ValueError, match="order"):
                p.audit_packing_projection(flags, preview=True)
        else:
            # No sample, plan, or budget is available yet.
            assert p.audit_packing_projection(flags, preview=True) == dict(
                planning_only=True, missing=keys[mask.bit_count()]
            )


def test_packing_projection_requires_opt_in_and_preserves_inputs():
    packet = projection_example()
    assert p.audit_packing_projection(None) is None
    with pytest.raises(ValueError, match="preview"):
        p.audit_packing_projection(None, preview=1)
    result = p.audit_packing_projection(**packet, preview=True)
    assert result == dict(
        planning_only=True,
        missing=None,
        generated_tokens=1024,
        planned_bytes=packet["plan"]["planned_bytes"],
    )
    result["planned_bytes"].clear()
    assert packet == projection_example()


def test_packing_projection_checks_the_corresponding_host_and_extra_reserve():
    packet = projection_example()
    required = packet["plan"]["required_bytes"]
    assert required[0] > min(packet["sampled_free"])
    required[62] += 1
    assert p.audit_packing_projection(**packet, preview=True)["missing"] is None
    packet["sampled_free"][2] = required[2]
    with pytest.raises(ValueError, match="headroom"):
        p.audit_packing_projection(**packet, preview=True)


def test_packing_projection_accepts_a_different_bound_token_total():
    packet = projection_example()
    for key in ("sample", "plan", "expected"):
        packet[key]["tokens"] = 900
    result = p.audit_packing_projection(**packet, preview=True)
    assert result["generated_tokens"] == 900
    assert result["planned_bytes"] == projection_example()["plan"]["planned_bytes"]


@pytest.mark.parametrize(
    "change",
    [
        lambda t: t["records"].update(replies=2),
        lambda t: t["records"].update(replies=True),
        lambda t: t["records"].update(request=1),
        lambda t: t["records"].pop("plan"),
        lambda t: t.update(plan=None),
        lambda t: t["sample"].update(cohort="other"),
        lambda t: t["expected"].update(prior_cohort="fresh"),
        lambda t: t["plan"].update(context="other"),
        lambda t: t["plan"].update(update="other"),
        lambda t: t["plan"].update(selection="other"),
        lambda t: t["plan"].update(cohort="other"),
        lambda t: t["plan"].update(objective=b"different"),
        lambda t: t["plan"].update(loss=b"different"),
        lambda t: t["expected"].pop("loss"),
        lambda t: t["plan"].update(tokens=1024.0),
        lambda t: t["sample"].update(tokens=900),
        lambda t: t["plan"]["lengths"].reverse(),
        lambda t: t["sample"]["lengths"].pop(),
        lambda t: t["sample"]["lengths"].__setitem__(0, True),
        lambda t: t["plan"]["order"].reverse(),
        lambda t: t["plan"]["order"].__setitem__(-1, False),
        lambda t: t["plan"]["planned_bytes"].pop(),
        lambda t: t["plan"]["planned_bytes"].__setitem__(47, 1),
        lambda t: t["plan"]["required_bytes"].__setitem__(63, 1),
        lambda t: t["plan"]["required_bytes"].pop(),
        lambda t: t["budgets"].reverse(),
        lambda t: t["sampled_free"].pop(),
        lambda t: t.update(reserve=8),
        lambda t: t.update(reserve=0),
    ],
)
def test_packing_projection_rejects_drift(change):
    packet = projection_example()
    change(packet)
    with pytest.raises(ValueError):
        p.audit_packing_projection(**packet, preview=True)


@pytest.mark.parametrize("host", range(4))
@pytest.mark.parametrize("room", [-1, 0, 1])
def test_startup_margin_is_strict_for_short_histories(host, room):
    peak = p.node_peak([1] * 8)
    reserve = 3
    replay = peak + reserve
    cold = [0] * 4
    cold[host] = replay + 11
    free = [replay + 20] * 4
    free[host] = cold[host] + room
    packet = dict(
        lengths=[1] * 512,
        order=list(range(512)),
        budgets=[peak] * 4,
        reserve=reserve,
        sampled_free=free,
        target=2,
    )
    legacy = p.compare_host_margins(**packet, preview=True)
    assert "replay_required_bytes" not in legacy
    assert min(legacy["initial_margin_bytes"]) == 11 + room
    packet["cold_required_bytes"] = cold
    assert p.compare_host_margins(**packet) is None
    if room <= 0:
        with pytest.raises(ValueError, match="headroom"):
            p.compare_host_margins(**packet, preview=True)
        return
    result = p.compare_host_margins(**packet, preview=True)
    assert result["baseline_order"] == result["proposed_order"] == packet["order"]
    assert result["planning_only"] is True
    assert result["replay_required_bytes"] == [replay] * 64
    assert result["required_bytes"][host::4] == [cold[host]] * 16
    assert result["initial_margin_bytes"] == result["proposed_margin_bytes"]
    assert min(result["initial_margin_bytes"]) == room


def test_startup_margin_uses_one_host_bound_across_actual_swaps():
    packet = margin_example([8] + [12] * 7)
    free = [n + 100 for n in packet["sampled_free"]]
    packet["sampled_free"] = free
    prior = p.compare_host_margins(**packet, preview=True)
    assert prior["proposed_order"] != prior["baseline_order"]
    assert min(prior["initial_margin_bytes"]) > 1
    # Host 0 is startup limited in both layouts. Host 2 receives longer histories.
    cold = (free[0] - 1, 0, free[2] - prior["initial_margin_bytes"][2] + 1, 0)
    result = p.compare_host_margins(**packet, cold_required_bytes=cold, preview=True)
    assert result["planning_only"] is True
    for key in ("baseline_order", "proposed_order", "planned_bytes"):
        assert result[key] == prior[key]
    assert result["replay_required_bytes"] == prior["required_bytes"]
    for layout, key in (
        ("baseline_order", "initial_margin_bytes"),
        ("proposed_order", "proposed_margin_bytes"),
    ):
        ranks = result[layout]
        requirements = [
            max(
                cold[i // 8 % 4],
                p.node_peak([packet["lengths"][j] for j in ranks[i : i + 8]])
                + packet["reserve"],
            )
            for i in range(0, 512, 8)
        ]
        assert result[key] == [free[j] - max(requirements[j::4]) for j in range(4)]
        assert min(result[key]) == 1
        if layout == "proposed_order":
            assert result["required_bytes"] == requirements
    assert free[2] - result["initial_margin_bytes"][2] == cold[2]
    assert free[2] - result["proposed_margin_bytes"][2] > cold[2]


def startup_example():
    packet = projection_example()
    replay = packet["plan"]["required_bytes"]
    cold = [replay[0] + 5, 0, replay[2], replay[7] + 1]
    packet["cold_required_bytes"] = cold
    packet["plan"]["replay_required_bytes"] = replay
    packet["plan"]["required_bytes"] = [
        max(cold[i % 4], n) for i, n in enumerate(replay)
    ]
    packet["sampled_free"] = [n + 30 for n in packet["sampled_free"]]
    return packet


@pytest.mark.parametrize("host", range(4))
@pytest.mark.parametrize("room", [-1, 0, 1])
def test_startup_projection_needs_strict_room_at_the_host_peak(host, room):
    packet = startup_example()
    peak = max(packet["plan"]["required_bytes"][host::4])
    packet["sampled_free"][host] = peak + room
    if room <= 0:
        with pytest.raises(ValueError, match="headroom"):
            p.audit_packing_projection(**packet, preview=True)
        return
    result = p.audit_packing_projection(**packet, preview=True)
    assert result["planning_only"] and result["missing"] is None


@pytest.mark.parametrize("index", [0, 1, 2, 3, 60, 63])
@pytest.mark.parametrize(
    "key", ["planned_bytes", "replay_required_bytes", "required_bytes"]
)
@pytest.mark.parametrize("delta", [-1, 1])
def test_startup_projection_rejects_understated_and_inflated_bytes(index, key, delta):
    packet = startup_example()
    packet["plan"][key][index] += delta
    with pytest.raises(ValueError, match=r"charge|requirement"):
        p.audit_packing_projection(**packet, preview=True)


@pytest.mark.parametrize(
    "bad", [[], [1] * 3, [1] * 5, [1, 2, 3, -1], [1, 2, 3, True], [1, 2, 3, 4.0]]
)
def test_startup_requirements_are_four_nonnegative_integer_counts(bad):
    margins = margin_example([8] + [12] * 7)
    with pytest.raises(ValueError, match="startup"):
        p.compare_host_margins(**margins, cold_required_bytes=bad, preview=True)
    packet = startup_example()
    packet["cold_required_bytes"] = bad
    with pytest.raises(ValueError, match="startup"):
        p.audit_packing_projection(**packet, preview=True)


@pytest.mark.parametrize("bad", [None, [1] * 63, [1] * 65, [True] * 64, [1.0] * 64])
def test_startup_projection_requires_complete_replay_charges(bad):
    packet = startup_example()
    plan = packet["plan"]
    if bad is None:
        del plan["replay_required_bytes"]
    else:
        plan["replay_required_bytes"] = bad
    with pytest.raises(ValueError, match="integer vector"):
        p.audit_packing_projection(**packet, preview=True)
    packet["records"]["plan"] = False
    assert p.audit_packing_projection(**packet, preview=True)["missing"] == "plan"


def test_startup_keeps_the_margin_regression_check():
    packet = margin_example([8] + [12] * 7)
    for host in (0, 1, 3):
        packet["sampled_free"][host] += 10 * packet["target"]
    with pytest.raises(ValueError, match="sampled margin"):
        p.compare_host_margins(**packet, cold_required_bytes=[1] * 4, preview=True)


@pytest.mark.parametrize("delta", [-1, 1])
def test_startup_rechecks_matching_edits_to_all_charge_vectors(delta):
    packet = startup_example()
    for name in ("planned_bytes", "replay_required_bytes", "required_bytes"):
        packet["plan"][name][61] += delta
    with pytest.raises(ValueError, match="charge"):
        p.audit_packing_projection(**packet, preview=True)


def suite_options(suite="libero-pear-standard"):
    return dict(
        suite=suite,
        weights={"libero-pear-standard": 1.0, "procedural_reasoning": 0.25},
    )


def test_suite_loss_preview_requires_explicit_selection():
    assert (
        g.suite_loss_preview(
            None, None, None, generated_tokens=None, suite=None, weights=None
        )
        is None
    )
    with pytest.raises(ValueError, match="preview"):
        g.suite_loss_preview(
            None, None, None, generated_tokens=None, preview=1, **suite_options()
        )


@pytest.mark.parametrize(
    "suite", [None, False, 2, "", "unseen", ["procedural_reasoning"]]
)
def test_suite_loss_preview_rejects_unknown_suites(suite):
    with pytest.raises(ValueError, match="suite"):
        g.suite_loss_preview(
            None, None, None, generated_tokens=1, preview=True, **suite_options(suite)
        )


@pytest.mark.parametrize(
    "change",
    [
        lambda w: w.pop("procedural_reasoning"),
        lambda w: w.update(extra=0.25),
        lambda w: w.update(procedural_reasoning=1),
        lambda w: w.update({"libero-pear-standard": True}),
    ],
)
def test_suite_loss_preview_binds_both_weights(change):
    opts = suite_options()
    change(opts["weights"])
    with pytest.raises(ValueError, match="weights"):
        g.suite_loss_preview(None, None, None, generated_tokens=1, preview=True, **opts)


@pytest.mark.parametrize(
    "suite,factor", [("procedural_reasoning", 0.25), ("libero-pear-standard", 1.0)]
)
@pytest.mark.parametrize("length", [1, 7, 513])
@pytest.mark.parametrize("advantage", [-0.75, 0.0, 1.5])
@pytest.mark.parametrize("ratio", [0.96, 0.999, 1.005])
def test_suite_loss_preview_scales_the_complete_logit_gradient(
    suite, factor, length, advantage, ratio
):
    torch = pytest.importorskip("torch")
    logits = (
        torch.arange(length * 3, dtype=torch.float64)
        .reshape(length, 3)
        .sin()
        .requires_grad_()
    )
    chosen = logits.log_softmax(dim=1)[:, 0]
    sampler = chosen.detach() - math.log(ratio)
    if length > 1:
        sampler[0] += 0.2
        sampler[-1] -= 0.2
    scores = chosen.unsqueeze(1).expand(length, 129)
    original = g.world32_loss(scores, sampler, advantage, generated_tokens=length)
    weighted, report = g.suite_loss_preview(
        scores,
        sampler,
        advantage,
        generated_tokens=length,
        preview=True,
        **suite_options(suite),
    )
    assert torch.equal(weighted, original * factor)
    (grad,) = torch.autograd.grad(weighted, logits, retain_graph=True)
    (control,) = torch.autograd.grad(original, logits)
    assert torch.equal(grad, control * factor)
    assert report["suite"] == suite and report["weight"] == factor
    expected = (advantage > 0 and ratio > 1.0004) or (advantage < 0 and ratio < 0.985)
    assert report["clipped_surrogate_active"] is expected
    bounds = report["logit_gradient_sq"]
    assert bounds == tuple(
        factor**2 * x for x in report["unweighted_logit_gradient_sq"]
    )
    assert bounds[0] <= grad.square().sum().item() <= bounds[1]


def test_suite_loss_preview_preserves_the_episode_denominator():
    torch = pytest.importorskip("torch")
    score = torch.tensor([-2.0], requires_grad=True)
    batch = []
    for suite in ["procedural_reasoning"] * 64 + ["libero-pear-standard"] * 448:
        value, _ = g.suite_loss_preview(
            score.expand(1, 129),
            score.detach(),
            1.0,
            generated_tokens=1,
            preview=True,
            **suite_options(suite),
        )
        batch.append(value)
    total = torch.stack(batch).reshape(16, 32).mean(dim=1).sum()
    assert total.item() == -(64 / 4 + 448) / 512
    assert torch.autograd.grad(total, score)[0].item() == total.item()


def test_credit_previews_are_opt_in():
    for func, kwargs in (
        (g.training_task_support, dict(tasks=None, seen=None, probabilities=None)),
        (
            g.dr_grpo_preview,
            dict(
                current_logp=None,
                behavior_logp=None,
                rewards=None,
                index=None,
                generated_tokens=None,
            ),
        ),
        (g.dr_grpo_credit, dict(groups=None, reports=None)),
    ):
        assert func(**kwargs) is None
        with pytest.raises(ValueError, match="preview"):
            func(**kwargs, preview=1)


def test_training_task_support_through_coverage():
    roster = [f"skill-{i}" for i in range(30)]
    tasks = set(roster)
    for count in range(len(tasks) + 1):
        seen = set(roster[:count])
        remaining = tasks - seen
        if remaining:
            probabilities = {t: int(t in remaining) / len(remaining) for t in tasks}
        else:
            probabilities = dict.fromkeys(tasks, 0.2 / len(tasks))
            probabilities[roster[-1]] += 0.8
        assert g.training_task_support(tasks, seen, probabilities, preview=True) == (
            "training_task_support_consistent"
        )


@pytest.mark.parametrize(
    "case", ["unknown", "missing", "extra", "mass", "nan", "seen", "floor"]
)
def test_training_task_support_rejects_drift(case):
    tasks = {str(i) for i in range(30)}
    seen = tasks.copy()
    probabilities = dict.fromkeys(tasks, 1 / 30)
    if case == "unknown":
        seen.add("other")
    elif case == "missing":
        del probabilities["0"]
    elif case == "extra":
        probabilities["other"] = 0.0
    elif case == "mass":
        probabilities["0"] += 0.01
    elif case == "nan":
        probabilities["0"] = math.nan
    elif case == "seen":
        seen.remove("0")
    else:
        probabilities["1"] += probabilities["0"]
        probabilities["0"] = 0
    with pytest.raises(ValueError):
        g.training_task_support(tasks, seen, probabilities, preview=True)


@pytest.mark.parametrize("length", [1, 13, 256000])
@pytest.mark.parametrize("world", [1, 32])
@pytest.mark.parametrize("wins, index", [(0, 3), (2, 1), (6, 7), (8, 1)])
def test_dr_grpo_constant_token_credit(length, world, wins, index):
    torch = pytest.importorskip("torch")
    current = torch.full((length,), -1.25, dtype=torch.double, requires_grad=True)
    rewards = [int(i < wins) for i in range(8)]
    loss, stats = g.dr_grpo_preview(
        current,
        current.detach(),
        rewards=rewards,
        index=index,
        generated_tokens=length,
        world_size=world,
        preview=True,
    )
    value = (wins / 8 - rewards[index]) * world / 512 / 256000
    assert loss.item() == pytest.approx(length * value, abs=1e-20)
    assert stats["clipped"] == 0
    assert stats["ratio_sum"] == stats["squared_ratio_sum"] == length
    (grad,) = torch.autograd.grad(loss, current)
    torch.testing.assert_close(
        grad, torch.full_like(current, value), rtol=1e-14, atol=0
    )


@pytest.mark.parametrize("world", [1, 32])
@pytest.mark.parametrize("index", [0, 5])
def test_dr_grpo_clips_only_the_improving_side(world, index):
    torch = pytest.importorskip("torch")
    old = torch.full((5,), -4.0, dtype=torch.double)
    ratios = torch.tensor([0.4, 0.67, 1.0, 1.05, 1.6], dtype=torch.double)
    current = (old + ratios.log()).requires_grad_()
    loss, stats = g.dr_grpo_preview(
        current,
        old,
        rewards=[1, 1, 0, 0, 0, 0, 0, 0],
        index=index,
        generated_tokens=5,
        world_size=world,
        preview=True,
    )
    advantage = 0.75 if index == 0 else -0.25
    expected = torch.minimum(ratios * advantage, ratios.clamp(0.8, 1.2) * advantage)
    scale = world / (512 * 256000)
    assert loss.item() == pytest.approx(-expected.sum().item() * scale, abs=1e-21)
    assert stats["clipped"] == (1 if index == 0 else 2)
    assert current.grad is None
    assert not any(torch.is_tensor(value) for value in stats.values())
    (grad,) = torch.autograd.grad(loss, current)
    reference = -ratios * advantage * scale
    if index == 0:
        reference[-1] = 0
    else:
        reference[:2] = 0
    torch.testing.assert_close(grad, reference, atol=0, rtol=1e-14)
    assert stats["ratio_sum"] * abs(advantage) * scale == pytest.approx(
        grad.abs().sum().item(), rel=1e-13, abs=0
    )
    assert stats["squared_ratio_sum"] * (advantage * scale) ** 2 == pytest.approx(
        grad.square().sum().item(), rel=1e-13, abs=0
    )


def test_dr_grpo_sequence_mean_cannot_identify_clipped_tokens():
    torch = pytest.importorskip("torch")
    old = torch.full((3,), -3.0)
    counts = []
    for shifts in ([0.0, 0.0, 0.0], [0.5, -1.0, 0.5]):
        current = old + torch.tensor(shifts)
        assert g.ratio_metrics(current, old, 1)["sequence_ratio"] == 1
        _, stats = g.dr_grpo_preview(
            current,
            old,
            rewards=[1, 0] * 4,
            index=0,
            generated_tokens=3,
            preview=True,
        )
        counts.append(stats["clipped"])
    assert counts == [0, 2]


@pytest.mark.parametrize(
    "fault",
    [
        "bool",
        "index",
        "count",
        "dim",
        "missing",
        "dtype",
        "nan",
        "positive",
        "behavior_grad",
        "reward",
        "group",
        "world",
        "ratio",
        "gradient",
    ],
)
def test_dr_grpo_rejects_invalid_inputs(fault):
    torch = pytest.importorskip("torch")
    old = torch.full((4,), -2.0)
    current = old.clone()
    args = dict(rewards=[0, 1] * 4, index=0, generated_tokens=4, preview=True)
    if fault == "bool":
        args["index"] = False
    elif fault == "index":
        args["index"] = -1
    elif fault == "count":
        args["generated_tokens"] = 3
    elif fault == "dim":
        current = current.reshape(2, 2)
    elif fault == "missing":
        old = old[:-1]
    elif fault == "dtype":
        old = old.half()
    elif fault == "nan":
        current[2] = math.nan
    elif fault == "positive":
        old[0] = 1e-4
    elif fault == "behavior_grad":
        old.requires_grad_()
    elif fault == "reward":
        args["rewards"][4] = 0.5
    elif fault == "group":
        args["rewards"].pop()
    elif fault == "world":
        args["world_size"] = 2
    else:
        old[0] = -1000 if fault == "ratio" else -120
    with pytest.raises(ValueError):
        g.dr_grpo_preview(current, old, **args)


def credit_cohort():
    groups, reports = [], []
    for i in range(64):
        suite = "procedural_reasoning" if i % 8 == 0 else "libero-pear-standard"
        draws = []
        for j in range(8):
            name = f"draw-{i}-{j}"
            length = 1 + (i + j) % 5
            draws.append(
                dict(episode_id=name, reward=int(j < 3), generated_tokens=length)
            )
            metrics = dict(
                available=True,
                generated_tokens=length,
                centered_reward=draws[-1]["reward"] - 3 / 8,
                clipped=0,
                ratio_sum=length,
                squared_ratio_sum=length,
            )
            reports.append(
                dict(
                    episode_id=name,
                    suite=suite,
                    backward_completed=True,
                    optimizer_calls=0,
                    metrics=metrics,
                )
            )
        groups.append(dict(suite=suite, draws=draws))
    return groups, reports


def test_dr_grpo_credit_agrees_with_mean_reduced_autograd():
    torch = pytest.importorskip("torch")
    groups, reports = credit_cohort()
    expected = {}
    for i, group in enumerate(groups):
        rewards = [d["reward"] for d in group["draws"]]
        total = expected.setdefault(
            group["suite"], dict(tokens=0, absolute=0.0, squared=0.0)
        )
        for j, draw in enumerate(group["draws"]):
            length = draw["generated_tokens"]
            old = torch.full((length,), -3.5, dtype=torch.double)
            shift = torch.linspace(-0.5, 0.5, length, dtype=torch.double)
            current = (old + (-shift if j % 2 == 0 else shift)).requires_grad_()
            loss, stats = g.dr_grpo_preview(
                current,
                old,
                rewards=rewards,
                index=j,
                generated_tokens=length,
                preview=True,
                world_size=32,
            )
            reports[8 * i + j]["metrics"] = stats
            (grad,) = torch.autograd.grad(loss / 32, current)
            total["tokens"] += length
            total["absolute"] += grad.abs().sum().item()
            total["squared"] += grad.square().sum().item()
    actual = g.dr_grpo_credit(groups, reports[::-1], preview=True)
    for suite, total in expected.items():
        assert actual[suite] == pytest.approx(total, rel=1e-12, abs=0)


@pytest.mark.parametrize(
    "fault",
    [
        "group",
        "draw",
        "duplicate_draw",
        "suite",
        "mix",
        "reward",
        "length",
        "missing",
        "duplicate",
        "unknown",
        "misplaced",
        "incomplete",
        "optimizer",
        "absent",
        "unavailable",
        "center",
        "clipped",
        "nan",
        "inconsistent",
        "bounds",
    ],
)
def test_dr_grpo_credit_checks_complete_reports(fault):
    groups, reports = credit_cohort()
    draw = groups[0]["draws"][0]
    report = reports[0]
    stats = report["metrics"]
    if fault == "group":
        groups.pop()
    elif fault == "draw":
        groups[0]["draws"].pop()
    elif fault == "duplicate_draw":
        draw["episode_id"] = reports[1]["episode_id"]
    elif fault == "suite":
        groups[0]["suite"] = "test"
    elif fault == "mix":
        groups[0]["suite"] = groups[1]["suite"]
    elif fault == "reward":
        draw["reward"] = 0
    elif fault == "length":
        draw["generated_tokens"] += 1
    elif fault == "missing":
        reports.pop()
    elif fault == "duplicate":
        reports[1] = report
    elif fault == "unknown":
        report["episode_id"] = "other"
    elif fault == "misplaced":
        report["suite"] = reports[8]["suite"]
    elif fault == "incomplete":
        report["backward_completed"] = False
    elif fault == "optimizer":
        report["optimizer_calls"] = 1
    elif fault == "absent":
        del stats["ratio_sum"]
    elif fault == "unavailable":
        report["metrics"] = {"available": False}
    elif fault == "center":
        stats["centered_reward"] = 1
    elif fault == "clipped":
        stats["clipped"] = 1
    elif fault == "nan":
        stats["squared_ratio_sum"] = math.nan
    elif fault == "inconsistent":
        stats["squared_ratio_sum"] = 0.2
    else:
        stats.update(ratio_sum=2, squared_ratio_sum=4)
    with pytest.raises(ValueError):
        g.dr_grpo_credit(groups, reports, preview=True)
