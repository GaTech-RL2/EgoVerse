"""Pack all 512 untruncated histories for a 16-batch WORLD32 update.

The bounds estimate the variable token charge plus the fixed per-host
reservation. They do not authorize an allocation or measure memory usage.
"""

GIB = 1 << 30
NODE_LIMIT = 1152 * GIB


def need(ok, message):
    if not ok:
        raise ValueError(message)


def variable_bytes(tokens):
    need(type(tokens) is int and 0 < tokens <= 256000, "complete Qwen4 input length")
    return tokens * (655360 + 524288) + ((tokens + 63) // 64) * 34603008


def node_peak(lengths):
    need(len(lengths) == 8, "one rank per GPU")
    return (
        sum(map(variable_bytes, lengths))
        + (24 + 32 + 8 + 64) * GIB
        + 8 * 248320 * 2048 * 4
    )


def _first_fit_packing(lengths):
    """All 512 original ordinals, eight per host and four hosts per synchronous batch."""
    need(len(lengths) == 512, "full fresh cohort")
    pending = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    ordered = []
    while pending:
        block = []
        for slot in range(8):
            needed = 7 - slot
            cheapest = pending[-needed:] if needed else []
            trial = block + [pending[0]] + cheapest
            i = pending.pop(
                0 if node_peak([lengths[j] for j in trial]) <= NODE_LIMIT else -1
            )
            block.append(i)
        need(
            node_peak([lengths[i] for i in block]) <= NODE_LIMIT,
            "cannot place without exceeding planning budget",
        )
        ordered += block
    need(sorted(ordered) == list(range(512)), "original ordinal permutation")
    return ordered


def _rebalance_host_order(lengths, charges):
    fixed = node_peak([1] * 8) - 8 * variable_bytes(1)
    budget = NODE_LIMIT - fixed
    need(
        sum(charges) <= 64 * budget,
        "cannot fit total host charge without exceeding planning budget",
    )
    seq = sorted(range(512), key=lambda i: (-charges[i], i))
    bins = [[] for _ in range(64)]
    loads = [0] * 64
    # One ordinal per host per stripe. Reassign the next stripe to the lightest hosts first.
    for offset in range(0, 512, 64):
        for h, i in zip(
            sorted(range(64), key=lambda k: (loads[k], k)),
            seq[offset : offset + 64],
            strict=True,
        ):
            bins[h].append(i)
            loads[h] += charges[i]
    # An accepted exchange strictly reduces the sum of squared host loads.
    for _ in range(512):
        if max(loads) <= budget:
            break
        high = loads.index(max(loads))
        best = None
        for low in sorted(range(64), key=lambda k: (loads[k], k)):
            gap = loads[high] - loads[low]
            if gap <= 0:
                break
            for i, x in enumerate(bins[high]):
                for j, y in enumerate(bins[low]):
                    diff = charges[x] - charges[y]
                    if 0 < diff < gap:
                        candidate = (
                            max(loads[high] - diff, loads[low] + diff),
                            -diff * (gap - diff),
                            low,
                            i,
                            j,
                            diff,
                        )
                        if best is None or candidate < best:
                            best = candidate
        if best is None:
            break
        _, _, low, i, j, diff = best
        bins[high][i], bins[low][j] = bins[low][j], bins[high][i]
        loads[high] -= diff
        loads[low] += diff
    for row in bins:
        row.sort(key=lambda k: (-lengths[k], k))
    bins.sort(key=lambda row: (-lengths[row[0]], row[0]))
    return [i for row in bins for i in row]


def _cluster_if_no_regression(lengths, charges, fallback):
    # At each slot, choose the largest remaining item that leaves room for
    # the shortest remaining fillers. If a row cannot be finished, use the
    # existing balanced order. Neither the memory cap nor a length changes.
    from bisect import bisect_right

    peak = max(sum(charges[i] for i in fallback[k : k + 8]) for k in range(0, 512, 8))
    available = sorted((charge, -i) for i, charge in enumerate(charges))
    rows = []
    for _ in range(64):
        remaining = peak
        row = []
        for need_left in range(7, -1, -1):
            reserve = sum(c for c, _ in available[:need_left])
            idx = bisect_right(available, (remaining - reserve, 0)) - 1
            if idx < need_left:
                return fallback
            charge, neg_i = available.pop(idx)
            row.append(-neg_i)
            remaining -= charge
        rows.append(sorted(row, key=lambda i: (-lengths[i], i)))
    rows.sort(key=lambda row: (-lengths[row[0]], row[0]))
    candidate = [i for row in rows for i in row]

    def slowest(order):
        return [max(lengths[i] for i in order[k : k + 32]) for k in range(0, 512, 32)]

    before, after = slowest(fallback), slowest(candidate)
    if sum(after) >= sum(before) or any(
        a > b for a, b in zip(after, before, strict=True)
    ):
        return fallback
    return candidate


def packing(lengths):
    """Return a permutation in batch, host, then rank order. Raise on overflow."""
    need(len(lengths) == 512, "full fresh cohort")
    charges = [variable_bytes(n) for n in lengths]
    try:
        result = _first_fit_packing(lengths)
    except ValueError as exc:
        if exc.args != ("cannot place without exceeding planning budget",):
            raise
        result = _rebalance_host_order(lengths, charges)
        need(
            all(type(i) is int for i in result) and sorted(result) == list(range(512)),
            "balanced ordinal permutation",
        )
        stripe_peak = max(
            node_peak([lengths[i] for i in result[k : k + 8]]) for k in range(0, 512, 8)
        )
        need(
            stripe_peak <= NODE_LIMIT, "cannot place without exceeding planning budget"
        )
        earlier = [
            max(lengths[i] for i in result[k : k + 32]) for k in range(0, 512, 32)
        ]
        result = _cluster_if_no_regression(lengths, charges, result)
        need(
            all(type(i) is int for i in result) and sorted(result) == list(range(512)),
            "clustered ordinal permutation",
        )
        need(
            all(
                node_peak([lengths[i] for i in result[k : k + 8]]) <= stripe_peak
                for k in range(0, 512, 8)
            ),
            "higher peak host charge",
        )
        need(
            all(
                max(lengths[i] for i in result[k : k + 32]) <= bound
                for k, bound in zip(range(0, 512, 32), earlier, strict=True)
            ),
            "longer synchronized batch",
        )
    need(
        all(type(i) is int for i in result) and sorted(result) == list(range(512)),
        "original ordinal permutation",
    )
    need(
        max(lengths[i] for i in result[:32]) == max(lengths),
        "longest history missing from first batch",
    )
    peaks = [
        node_peak([lengths[i] for i in result[k : k + 8]]) for k in range(0, 512, 8)
    ]
    need(
        len(peaks) == 64 and max(peaks) <= NODE_LIMIT,
        "cannot place without exceeding planning budget",
    )
    need(
        sum(peaks) == sum(charges) + 64 * (node_peak([1] * 8) - 8 * variable_bytes(1)),
        "changed total host charge",
    )
    return result


def compare_limits(
    lengths,
    order,
    *,
    lower_limit,
    proposed_limit,
    reserve,
    sampled_free,
    preview=False,
):
    """Audit a supplied permutation without changing the planner. All sizes are bytes.

    The aggregate charge can rule out a limit for every possible permutation.
    The peak charge tests only the supplied order. Samples are historical and
    cannot authorize a placement.
    """
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None
    need(
        isinstance(lengths, (tuple, list))
        and len(lengths) == 512
        and isinstance(order, (tuple, list))
        and len(order) == 512
        and all(type(i) is int for i in order)
        and sorted(order) == list(range(512)),
        "expected 512 complete histories and their ordinal permutation",
    )
    need(
        isinstance(sampled_free, (tuple, list))
        and len(sampled_free) == 4
        and all(
            type(n) is int and n > 0
            for n in (lower_limit, proposed_limit, reserve, *sampled_free)
        ),
        "positive byte counts and one sample per host required",
    )
    planned = [
        node_peak([lengths[i] for i in order[k : k + 8]]) for k in range(0, 512, 8)
    ]
    total = sum(planned)
    need(
        total > len(planned) * lower_limit, "lower limit not ruled out by total charge"
    )
    need(max(planned) <= proposed_limit, "order exceeds proposed planning limit")
    required = [charge + reserve for charge in planned]
    margin = min(sampled_free) - max(required)
    need(margin > 0, "insufficient sampled headroom after reserve")
    return {
        "planning_only": True,
        "input_tokens": sum(lengths),
        "planned_bytes": planned,
        "required_bytes": required,
        "peak_lower_bound_bytes": (total + len(planned) - 1) // len(planned),
        "sampled_margin_bytes": margin,
    }


def _best_exchange(charges, loads, limits, donor):
    """Find one equal-size swap that reduces excess without overloading its peer."""
    from itertools import combinations, product

    def groups(host, count):
        slots = range(8 * host, 8 * (host + 1))
        for group in combinations(slots, count):
            yield group, sum(charges[i] for i in group)

    excess = loads[donor] - limits[donor]
    best = None
    for host, load in enumerate(loads):
        room = limits[host] - load
        if room <= 0:
            continue
        for count in range(1, 4):
            for (left, a), (right, b) in product(
                groups(donor, count), groups(host, count)
            ):
                transfer = a - b
                if not 0 < transfer <= room:
                    continue
                # Prefer the smallest remaining excess, then the lightest
                # recipient. Break ties by size and the original rank positions.
                score = (max(0, excess - transfer), load + transfer, count, left, right)
                if best is None or score < best:
                    best = score
    return None if best is None else best[-2:]


def compare_host_budgets(lengths, order, *, budgets, preview=False):
    """Preview whole-history exchanges within each supplied batch of 32.

    Budgets are four independent byte limits after any safety reserves.
    A failed search never returns a partial order or changes the planner.
    """
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None
    need(
        isinstance(lengths, (list, tuple))
        and isinstance(order, (list, tuple))
        and len(lengths) == len(order) == 512
        and all(type(i) is int for i in order)
        and sorted(order) == list(range(512)),
        "expected 512 histories and their original permutation",
    )
    need(
        isinstance(budgets, (list, tuple))
        and len(budgets) == 4
        and all(type(b) is int and b > 0 for b in budgets),
        "expected four positive host budgets in bytes",
    )
    costs = [variable_bytes(n) for n in lengths]
    need(
        max(lengths[i] for i in order[:32]) == max(lengths),
        "longest history missing from first batch",
    )

    def charges_for(ids):
        return [
            node_peak([lengths[i] for i in ids[start : start + 8]])
            for start in range(0, len(ids), 8)
        ]

    def peaks(charges):
        return [max(charges[host::4]) for host in range(4)]

    original = charges_for(order)
    report = {
        "planning_only": True,
        "initial_peaks": peaks(original),
        "proposed_order": None,
        "proposed_peaks": None,
        "blocked_batch": None,
        "reason": None,
    }
    proposal = []
    for batch in range(16):
        start = 32 * batch
        given = order[start : start + 32]
        ids = list(given)
        loads = original[4 * batch : 4 * batch + 4]
        if sum(loads) > sum(budgets):
            return dict(
                report, blocked_batch=batch, reason="batch exceeds total budget"
            )
        for _ in range(128):
            donor = max(range(4), key=lambda host: loads[host] - budgets[host])
            if loads[donor] <= budgets[donor]:
                break
            move = _best_exchange([costs[i] for i in ids], loads, budgets, donor)
            if move is None:
                return dict(
                    report, blocked_batch=batch, reason="no safe exchange found"
                )
            for i, j in zip(*move, strict=True):
                ids[i], ids[j] = ids[j], ids[i]
            loads = charges_for(ids)
        if any(n > limit for n, limit in zip(loads, budgets, strict=True)):
            return dict(report, blocked_batch=batch, reason="exchange limit reached")
        need(sorted(ids) == sorted(given), "changed batch membership")
        proposal.extend(ids)

    final = charges_for(proposal)
    need(sum(final) == sum(original), "changed total host charge")
    need(
        all(load <= budgets[index % 4] for index, load in enumerate(final)),
        "proposed charge exceeds host budget",
    )
    return dict(report, proposed_order=proposal, proposed_peaks=peaks(final))


def _margin_exchange(costs, spare):
    """Choose the biggest strict improvement in the tighter host's margin."""
    from itertools import combinations, product

    def groups(host, size):
        for slots in combinations(range(8 * host, 8 * host + 8), size):
            yield slots, sum(costs[i] for i in slots)

    tight = spare.index(min(spare))
    best = None
    for peer, room in enumerate(spare):
        gap = room - spare[tight]
        if gap <= 0:
            continue
        for size in (1, 2):
            for (left, a), (right, b) in product(
                groups(tight, size), groups(peer, size)
            ):
                shift = a - b
                gain = min(shift, gap - shift)
                if gain > 0:
                    # For equal gains prefer fewer moves, then host and slot order.
                    score = (-gain, size, peer, left, right)
                    if best is None or score < best:
                        best = score
    return None if best is None else best[-2:]


def _cold_requirements(values):
    """Fixed startup peaks in host order, with zero for replay-only comparisons."""
    if values is None:
        return (0,) * 4
    need(
        isinstance(values, (list, tuple))
        and len(values) == 4
        and all(type(n) is int and n >= 0 for n in values),
        "expected four nonnegative startup requirements in bytes",
    )
    return tuple(values)


def compare_host_margins(
    lengths,
    order,
    *,
    budgets,
    sampled_free,
    reserve,
    target,
    cold_required_bytes=None,
    preview=False,
):
    """Preview extra room after a budget repair. All memory inputs are bytes.

    Optional startup requirements include their own reserves and apply to both layouts.
    The target stops the search. It is not a guarantee of physical capacity.
    """
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None
    need(
        isinstance(sampled_free, (list, tuple))
        and len(sampled_free) == 4
        and all(type(n) is int and n > 0 for n in (*sampled_free, reserve, target)),
        "expected four positive samples, a reserve and a target in bytes",
    )
    cold = _cold_requirements(cold_required_bytes)
    need(
        all(startup < free for startup, free in zip(cold, sampled_free, strict=True)),
        "insufficient sampled headroom for startup",
    )
    first = compare_host_budgets(lengths, order, budgets=budgets, preview=True)
    baseline = first["proposed_order"]
    need(baseline is not None, first["reason"])
    # Keep one byte beyond the reserve even when the planning cap is higher.
    caps = [
        min(limit, free - reserve - 1)
        for limit, free in zip(budgets, sampled_free, strict=True)
    ]
    repaired = baseline != list(order)
    costs = [variable_bytes(n) for n in lengths]

    def charges(ids):
        return [
            node_peak([lengths[i] for i in ids[start : start + 8]])
            for start in range(0, 32, 8)
        ]

    def spare(loads):
        return [cap - load for cap, load in zip(caps, loads, strict=True)]

    proposal = []
    planned = []
    initial_total = 0
    for start in range(0, 512, 32):
        batch = baseline[start : start + 32]
        loads = charges(batch)
        initial_total += sum(loads)
        room = spare(loads)
        minimum = min(room)
        need(minimum >= 0, "budget repair lacks sampled headroom")
        for _ in range(12):
            if not repaired or min(room) >= target:
                break
            move = _margin_exchange([costs[i] for i in batch], room)
            if move is None:
                break
            for i, j in zip(*move, strict=True):
                batch[i], batch[j] = batch[j], batch[i]
            loads = charges(batch)
            room = spare(loads)
        need(
            sorted(batch) == sorted(order[start : start + 32]),
            "changed batch membership",
        )
        need(min(room) >= minimum, "reduced minimum batch margin")
        proposal.extend(batch)
        planned.extend(loads)

    def margins(peaks):
        return [
            free - max(startup, peak + reserve)
            for free, startup, peak in zip(sampled_free, cold, peaks, strict=True)
        ]

    need(sum(planned) == initial_total, "changed total host charge")
    peaks = [max(planned[host::4]) for host in range(4)]
    before = margins(first["proposed_peaks"])
    after = margins(peaks)
    need(min(after) >= min(before) > 0, "reduced minimum sampled margin")
    replay = [n + reserve for n in planned]
    result = {
        "planning_only": True,
        "baseline_order": baseline,
        "proposed_order": proposal,
        "planned_bytes": planned,
        "required_bytes": [max(cold[i % 4], n) for i, n in enumerate(replay)],
        "initial_margin_bytes": before,
        "proposed_margin_bytes": after,
    }
    if cold_required_bytes is not None:
        result["replay_required_bytes"] = replay
    return result


def _projection_phase(records):
    labels = ("publication", "journal", "profile", "request", "replies", "plan")
    need(
        isinstance(records, dict) and set(records) == set(labels),
        "expected six receipt fields",
    )
    for key in labels:
        if key == "replies":
            need(
                type(records[key]) is int and records[key] in (0, 1),
                "ambiguous reply count",
            )
        else:
            need(type(records[key]) is bool, "expected a receipt flag")
    gap = None
    for key in labels:
        if records[key]:
            need(gap is None, "out-of-order receipts")
        elif gap is None:
            gap = key
    return gap


def audit_packing_projection(
    records,
    *,
    expected=None,
    sample=None,
    plan=None,
    budgets=None,
    sampled_free=None,
    reserve=None,
    cold_required_bytes=None,
    preview=False,
):
    """Compare an inert plan with independent selection, loss and packing evidence.

    A partial prefix reports the first missing record without touching the plan.
    With startup peaks, both replay and effective charges must match exactly.
    All memory values are bytes. This check has no scheduling effects.
    """
    need(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None
    gap = _projection_phase(records)
    if gap is not None:
        return dict(planning_only=True, missing=gap)

    need(
        all(isinstance(row, dict) for row in (expected, sample, plan)),
        "missing projection evidence",
    )
    for key in ("context", "update", "cohort", "selection"):
        value = expected.get(key)
        need(
            type(value) is str and value.strip() and plan.get(key) == value,
            "different selection binding",
        )
    previous = expected.get("prior_cohort")
    need(
        type(previous) is str
        and previous.strip()
        and previous != expected["cohort"] == sample.get("cohort"),
        "stale or mismatched cohort",
    )
    for key in ("objective", "loss"):
        value = expected.get(key)
        need(
            type(value) is bytes
            and value
            and type(plan.get(key)) is bytes
            and plan[key] == value,
            "different objective or loss",
        )

    def integers(values, count):
        need(
            isinstance(values, (tuple, list))
            and len(values) == count
            and all(type(v) is int for v in values),
            "invalid integer vector",
        )
        return tuple(values)

    lengths = integers(sample.get("lengths"), 512)
    order = integers(expected.get("order"), 512)
    need(
        integers(plan.get("lengths"), 512) == lengths
        and sorted(order) == list(range(512))
        and integers(plan.get("order"), 512) == order,
        "changed histories or ranks",
    )
    tokens = expected.get("tokens")
    need(
        type(tokens) is int
        and 512 <= tokens <= sum(lengths)
        and all(
            type(row.get("tokens")) is int and row["tokens"] == tokens
            for row in (sample, plan)
        ),
        "generated token mismatch",
    )

    limits = integers(budgets, 4)
    free = integers(sampled_free, 4)
    planned = integers(plan.get("planned_bytes"), 64)
    required = integers(plan.get("required_bytes"), 64)
    need(type(reserve) is int and reserve > 0, "positive reserve required")
    cold = _cold_requirements(cold_required_bytes)
    replay = (
        integers(plan.get("replay_required_bytes"), 64)
        if cold_required_bytes is not None
        else None
    )
    for i, charge in enumerate(planned):
        ranks = order[8 * i : 8 * i + 8]
        need(
            charge == node_peak([lengths[j] for j in ranks])
            and charge <= limits[i % 4],
            "wrong or excessive host charge",
        )
        if replay is not None:
            need(
                replay[i] == charge + reserve
                and required[i] == max(cold[i % 4], replay[i]),
                "incorrect replay or effective requirement",
            )
        need(
            charge + reserve <= required[i] < free[i % 4],
            "insufficient reserve or sampled headroom",
        )
    return dict(
        planning_only=True,
        missing=None,
        generated_tokens=tokens,
        planned_bytes=list(planned),
    )
