"""Offline CP15 assignment replay and conservative backfill simulation.

All identifiers come from callers. Decisions refer to a simulated instant.
No endpoint, deployment credential or scheduler is used.
"""

import hashlib
import json
import math
import re
from collections import Counter, deque
from dataclasses import dataclass
from math import isfinite

LIB = "libero-pear-standard"
HOSTS = ("primary", "peer1", "peer2", "peer3")
WIDTH = 16
SIZE = 8
ISSUE_FIELDS = (
    "group_uid",
    "lineage_id",
    "suite",
    "family",
    "group_size",
    "config_id",
    "scene_sha256",
    "policy_snapshot_sha256",
    "routing_dispatch_ordinal",
    "dispatch_index",
    "rollout_route",
    "serving_registry_reference",
)


def dispatch_key(row):
    """Immutable routing identity. No outcome, timing, or future grade in it."""
    return sha(
        json.dumps(
            {k: row[k] for k in ISSUE_FIELDS},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    )


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(test, why):
    if not test:
        raise ValueError(why)


@dataclass(frozen=True)
class Scope:
    """Expected assignment identity, independent of the observed owner and frame."""

    manifest: str
    policy: str
    cohort_prefix: str

    def __post_init__(self):
        require(
            all(
                type(h) is str and re.fullmatch("[0-9a-f]{64}", h)
                for h in (self.policy, self.manifest)
            ),
            "identity digest",
        )
        require(
            type(self.cohort_prefix) is str and self.cohort_prefix.endswith("-"),
            "group prefix",
        )

    def uid_ok(self, k):
        return type(k) is str and bool(
            re.fullmatch(re.escape(self.cohort_prefix) + r"[0-9a-f]{32}", k)
        )


def admission_view(row):
    """Strip future outcomes before computing an assignment."""
    return {**{k: row[k] for k in ISSUE_FIELDS}, "status": "inflight"}


@dataclass(frozen=True)
class Owner:
    # Pre-draw fence. Outstanding counts include issued work whose peer has not
    # started yet. The owner alone knows global debt, ordinal and issuer identity.
    slot: str
    active: tuple  # two (uid, routing ordinal) pairs on this host
    peer_issued: int  # cumulative assignments on this peer
    total_outstanding: int
    libero_outstanding: int
    libero_usable: int
    next_ordinal: int
    now: float
    owner: str
    actor: str
    expected_key: str  # pinned identity of the next archived group
    manifest: str
    policy: str
    width: int = 2
    global_limit: int = 16
    target: int = 56
    healthy: bool = True
    draining: bool = False
    pending_unaccounted: bool = False


@dataclass(frozen=True)
class Frame:
    # Local state copied under IncrementalNativeSlots.lock, or a simulation
    # thereof. A remote pulse is not a local frame. Receipts are represented by
    # slots.released, populated only after the original durable publish returns.
    slot: str
    owner: str
    actor: str
    at: float
    remaining: frozenset  # (uid, draw) still registered
    leased: frozenset
    released: frozenset  # cumulative, including earlier groups
    registered: frozenset  # all group IDs seen during this peer lifetime
    free: int
    waiting: int = 0
    unleased: int = 0
    capacity: int = WIDTH
    local: bool = False
    unresolved_fault: bool = False


def replicas(ordinal):
    return tuple((ordinal * SIZE + i) % 4 for i in range(SIZE))


def authorize_mirror(
    owner, lane, candidate, *, scope, experiment=False, per_replica=False
):
    """No effects. Only a synthetic fresh 3-slot review may yield 'simulate'.

    The replay uses an already assigned archival UID for the next event in its
    private sequence. No live capability or job is generated. Decisions refer to
    the instant *before* synthetic issue, so debt excludes the proposed group.
    """
    if experiment is not True:
        return "disabled"
    try:
        if (
            type(owner) is not Owner
            or type(lane) is not Frame
            or type(candidate) is not dict
            or type(per_replica) is not bool
        ):
            return "malformed"
        a, z, g = owner, lane, candidate
        if (
            type(scope) is not Scope
            or a.manifest != scope.manifest
            or a.policy != scope.policy
            or a.slot not in HOSTS[1:]
            or z.slot != a.slot
            or a.healthy is not True
            or a.draining is not False
            or a.pending_unaccounted is not False
            or z.local is not True
            or z.unresolved_fault is not False
            or (z.owner, z.actor) != (a.owner, a.actor)
            or a.actor == a.owner
            or any(not re.fullmatch("[0-9a-f]{64}", s) for s in (a.owner, a.actor))
        ):
            return "authority"
        if (
            not all(
                type(t) in (float, int) and isfinite(t) and t >= 0
                for t in (a.now, z.at)
            )
            or z.at != a.now
        ):
            return "stale"
        counts = (
            a.peer_issued,
            a.global_limit,
            a.libero_outstanding,
            a.total_outstanding,
            a.libero_usable,
            a.target,
            a.width,
            a.next_ordinal,
            z.capacity,
            z.free,
            z.waiting,
            z.unleased,
        )
        if not all(type(n) is int and n >= 0 for n in counts):
            return "invalid_counts"
        if (
            a.width != 3
            or a.target != 56
            or a.global_limit != 16
            or z.capacity != WIDTH
            or not 2 <= a.libero_outstanding <= a.total_outstanding < a.global_limit
            or a.peer_issued < 2
            or a.peer_issued > a.next_ordinal
            or a.total_outstanding > a.next_ordinal
            or a.libero_usable + a.libero_outstanding >= a.target
        ):
            return "limit_or_quota"
        if (
            g["suite"] != LIB
            or g["family"] != "manipulation"
            or g["status"] != "inflight"
            or g["group_size"] != SIZE
            or type(g["group_size"]) is not int
            or g["policy_snapshot_sha256"] != a.policy
            or g["rollout_route"]["slot"] != a.slot
            or g["rollout_route"]["group_uid"] != g["group_uid"]
            or g["rollout_route"]["policy_snapshot_sha256"] != a.policy
            or type(g["routing_dispatch_ordinal"]) is not int
            or g["routing_dispatch_ordinal"] != a.next_ordinal
            or g["rollout_route"]["serving_registry_reference"]
            != g["serving_registry_reference"]
            or not scope.uid_ok(g["group_uid"])
            or g["group_uid"] in z.registered
            or set(g) != set(ISSUE_FIELDS) | {"status"}
            or dispatch_key(g) != a.expected_key
        ):
            return "foreign_or_reordered"
        if any(
            type(f) is not frozenset
            for f in (z.leased, z.released, z.registered, z.remaining)
        ):
            return "malformed"
        if (
            type(a.active) is not tuple
            or len(a.active) != 2
            or len({k for k, n in a.active}) != 2
            or len({n for k, n in a.active}) != 2
        ):
            return "not_two_groups"
        for k, n in a.active:
            if not scope.uid_ok(k) or type(n) is not int or not 0 <= n < a.next_ordinal:
                return "active_identity"
        if z.waiting or z.unleased or z.remaining != z.leased:
            return "pending"
        if z.free + len(z.leased) != WIDTH or z.free < SIZE:
            return "capacity"
        if (
            len(z.registered) != a.peer_issued
            or not all(map(scope.uid_ok, z.registered))
            or {k for k, i in z.leased} != {k for k, n in a.active}
            or any(
                type(i) is not int or not 0 <= i < SIZE
                for k, i in z.leased | z.released
            )
            or not z.leased.isdisjoint(z.released)
            or z.leased | z.released
            != {(k, i) for k in z.registered for i in range(SIZE)}
        ):
            return "release_or_assignment"
        if per_replica is True and any(
            sum(i % 4 == j for k, i in z.leased) > 2 for j in range(4)
        ):
            return "replica_pressure"
        return "simulate"
    except (TypeError, ValueError, IndexError, KeyError, AttributeError, OverflowError):
        return "malformed"


def replay(
    rows,
    width=2,
    *,
    prior_groups,
    prior_usable,
    first_ordinal,
    peers_only=False,
    penalty=1.0,
    fifo=True,
    guard="logical",
    primary_only=False,
):
    """Prequeue logically. Physical occupancy <=16 per host, <=4 per replica.
    No reordering groups, skipping missing draws, relabeling or pre-reading outcomes.
    """
    require(
        type(width) is int
        and width in (2, 3, 4)
        and type(penalty) in (int, float)
        and penalty >= 1
        and math.isfinite(penalty),
        "width or pressure",
    )
    require(
        guard in ("logical", "one", "whole") and not (primary_only and peers_only),
        "guard",
    )
    require(
        type(prior_groups) is type(prior_usable) is type(first_ordinal) is int
        and 0 <= prior_usable <= prior_groups <= first_ordinal
        and prior_usable < 56,
        "invalid prefix",
    )
    require(
        all(type(flag) is bool for flag in (fifo, primary_only, peers_only)),
        "invalid mode",
    )
    available = {
        h: (
            2
            if ((peers_only and h == HOSTS[0]) or (primary_only and h != HOSTS[0]))
            else width
        )
        for h in HOSTS
    }
    issued = 0
    usable = prior_usable
    now = 0.0
    active = {}
    running = Counter()
    waits = Counter()
    q = {h: deque() for h in HOSTS}
    used = Counter()
    maximum = Counter()
    live = {}
    completed = set()
    tags = []
    prefix = []
    group_hours = Counter()
    draw_seconds = Counter()
    total_queue = 0.0
    max_wait = 0.0
    count_wait = 0
    while active or issued < len(rows):
        while issued < len(rows) and len(active) < 16 and usable + len(active) < 56:
            v = rows[issued]
            h = v["rollout_route"]["slot"]
            require(
                h in HOSTS
                and type(v["group_uid"]) is str
                and v["group_uid"]
                and v["group_uid"] not in tags,
                "unknown host or duplicate group",
            )
            if running[h] >= available[h]:
                break
            # Include issued draws that have not yet acquired a physical lane.
            outstanding = [
                used[h, r] + sum(i % 4 == r for _, i, _ in q[h]) for r in range(4)
            ]
            if guard == "one" and sum(outstanding) >= 16:
                break
            if guard == "whole" and max(outstanding) > 2:
                break
            require(
                v["routing_dispatch_ordinal"] == issued + first_ordinal,
                "original order required",
            )
            require(
                len(v["episodes"]) == 8
                and all(type(e["sample_index"]) is int for e in v["episodes"])
                and {e["sample_index"] for e in v["episodes"]} == set(range(8)),
                "eight distinct draws",
            )
            prefix.append(prior_groups + min(active, default=issued))
            active[issued] = 8
            running[h] += 1
            for i in range(8):
                q[h].append((issued, i, now))
            tags.append(v["group_uid"])
            issued += 1
        for h in HOSTS:
            for _ in range(len(q[h])):
                index, i, t = q[h][0]
                r = i % 4
                if used[h, r] == 4:
                    if fifo:
                        break
                    q[h].rotate(-1)
                    continue
                q[h].popleft()
                key = (index, i)
                require(
                    key not in live and key not in completed and used[h, r] < 4,
                    "duplicate or occupied",
                )
                duration = next(
                    e["seconds"]
                    for e in rows[index]["episodes"]
                    if e["sample_index"] == i
                )
                require(
                    type(duration) in (int, float)
                    and math.isfinite(duration)
                    and duration > 0,
                    "invalid draw time",
                )
                live[key] = (h, r, duration)
                used[h, r] += 1
                total_queue += now - t
                max_wait = max(max_wait, now - t)
                count_wait += int(now > t)
        require(
            live and sum(used.values()) == len(live) and max(used.values()) <= 4,
            "stalled",
        )
        maximum["groups"] = max(maximum["groups"], len(active))
        maximum["quota"] = max(maximum["quota"], usable + len(active))
        maximum["draws"] = max(maximum["draws"], len(live))
        maximum["per_replica"] = max(maximum["per_replica"], max(used.values()))
        maximum["group_queue_draws"] = max(
            maximum["group_queue_draws"], sum(map(len, q.values()))
        )
        scale = {h: (penalty if running[h] > 2 else 1.0) for h in HOSTS}
        dt = min(left * scale[h] for h, r, left in live.values())
        reason = (
            "draining"
            if issued == len(rows)
            else ("quota" if usable + len(active) >= 56 else "width_or_cap")
        )
        waits[reason] += dt
        for h in HOSTS:
            group_hours[running[h]] += dt
            for r in range(4):
                draw_seconds[used[h, r]] += dt
        now += dt
        for key, (h, r, left) in list(live.items()):
            duration = left - dt / scale[h]
            if duration > 1e-7:
                live[key] = (h, r, duration)
                continue
            completed.add(key)
            del live[key]
            used[h, r] -= 1
            index, i = key
            active[index] -= 1
            if not active[index]:
                require(type(rows[index]["filter"]["usable"]) is bool, "ungraded group")
                usable += int(rows[index]["filter"]["usable"])
                running[h] -= 1
                del active[index]
    require(
        len(completed) == len(rows) * 8
        and maximum["quota"] <= 56
        and maximum["groups"] <= 16
        and usable == 56
        and tags == [v["group_uid"] for v in rows]
        and not any(q.values()),
        "incomplete work",
    )
    return dict(
        width=width,
        primary_only=primary_only,
        peers_only=peers_only,
        guard=guard,
        excess_pressure=penalty,
        fifo=fifo,
        released=len(completed),
        eligible_added=usable - prior_usable,
        elapsed_s=now,
        peaks=maximum,
        blocked_seconds=waits,
        replica_seconds_by_live_draws=draw_seconds,
        host_seconds_by_outstanding_groups=group_hours,
        average_live_draws_per_replica=sum(k * v for k, v in draw_seconds.items())
        / now
        / 16,
        empty_replica_share=draw_seconds[0] / now / 16,
        deferred_draws=count_wait,
        total_lease_queue_s=total_queue,
        max_lease_queue_s=max_wait,
        issued_prefix=prefix,
    )


@dataclass(frozen=True)
class Occupancy:
    """One validated sample from a peer serving two groups on a common clock.

    The peer counts assignments and durable releases cumulatively. Each lease
    is a (group key, draw index) pair. Outstanding groups are fleet-wide.
    """

    at: float
    assignments: int
    released: int
    leased: frozenset
    outstanding: int
    waiting: int = 0
    unleased: int = 0


def _post_turnover(samples, totals, intervals):
    prior = None
    previous_pair = None
    seen, retired = set(), set()
    eligible_pairs = Counter()
    previous_complete = previous_fit = False
    kept = 0
    for row in samples:
        require(
            isinstance(row, Occupancy)
            and type(row.at) in (int, float)
            and math.isfinite(row.at)
            and all(
                type(n) is int and n >= 0
                for n in (
                    row.assignments,
                    row.released,
                    row.outstanding,
                    row.waiting,
                    row.unleased,
                )
            )
            and row.assignments >= 2
            and 2 <= row.outstanding <= 16
            and isinstance(row.leased, frozenset)
            and row.released + len(row.leased) + row.unleased <= SIZE * row.assignments,
            "invalid occupancy sample",
        )
        require(
            all(
                type(key) is tuple
                and len(key) == 2
                and type(key[0]) is str
                and key[0]
                and type(key[1]) is int
                and 0 <= key[1] < SIZE
                for key in row.leased
            )
            and retired.isdisjoint(row.leased),
            "invalid or reused lease",
        )
        groups = frozenset(uid for uid, _ in row.leased)
        load = Counter(i % 4 for _, i in row.leased)
        peak = max(load.values(), default=0)
        require(
            len(groups) <= 2 and len(seen | groups) <= row.assignments and peak <= 4,
            "impossible replica occupancy",
        )
        complete = (
            not row.waiting
            and not row.unleased
            and row.released + len(row.leased) == SIZE * row.assignments
        )
        pair = (
            groups if complete and len(groups) == 2 and row.outstanding < 16 else None
        )
        # The modulo-four route adds exactly two draws per replica.
        room = pair is not None and peak <= 2
        if prior is not None:
            dt = row.at - prior.at
            require(
                dt > 0
                and math.isfinite(dt)
                and row.assignments >= prior.assignments
                and row.released >= prior.released,
                "regressing clock or counters",
            )
            removed = prior.leased - row.leased
            retired.update(removed)
            added_groups = row.assignments - prior.assignments
            accounted = complete and previous_complete
            if accounted:
                # Newly seen draws must all belong to newly issued groups.
                arrivals = {uid for uid, _ in row.leased - prior.leased}
                require(
                    len(removed) <= row.released - prior.released
                    and len(arrivals) <= added_groups
                    and arrivals.isdisjoint(seen),
                    "lease changes exceed assignments or releases",
                )
            monotone = accounted and added_groups == 0
            # Skip the initial pair and the entire gap to its first replacement.
            if prior.assignments > 2:
                totals["peer_seconds"] += dt
                shared = prior.leased & row.leased
                totals["free_lane_seconds_max"] += dt * (WIDTH - len(shared))
                if monotone:
                    totals["free_lane_seconds_min"] += dt * (WIDTH - len(prior.leased))
                if monotone and pair is not None and pair == previous_pair:
                    # Only releases can occur between these two samples.
                    totals["stable_seconds"] += dt
                    if previous_fit:
                        intervals.append((prior.at, row.at))
                        totals["fit_seconds_min"] += dt
                    if room:
                        totals["stable_fit_seconds_max"] += dt
                else:
                    totals["uncertain_seconds"] += dt
        seen.update(groups)
        if row.assignments > 2:
            kept += 1
            if pair is not None:
                eligible_pairs[pair] += int(room)
            if WIDTH - len(row.leased) >= SIZE:
                totals["eight_free_samples"] += 1
                if pair is None:
                    totals["uncertain_samples"] += 1
                elif room:
                    totals["fit_samples"] += 1
                else:
                    totals["replica_rejections"] += 1
        prior, previous_pair, previous_complete, previous_fit = (
            row,
            pair,
            complete,
            room,
        )
    require(kept >= 2, "need two observations after the initial assignments")
    totals["samples"] += kept
    totals["pairs_seen"] += len(eligible_pairs)
    totals["pairs_fitting"] += sum(n > 0 for n in eligible_pairs.values())
    totals["pairs_repeated"] += sum(n >= 2 for n in eligible_pairs.values())


def turnover_bounds(streams):
    """Bound room for an entire eight-draw group from observed peer samples.

    Each stream must cover a single verified owner and policy. Pool durations
    in peer-seconds. The separate clock union counts overlapping intervals once.
    These are occupancy bounds only. They do not establish eligibility,
    admission, accelerator activity or a change in throughput.
    """
    require(streams and set(streams) <= set(HOSTS[1:]), "expected logical peer slots")
    totals = Counter(
        peer_seconds=0.0,
        stable_seconds=0.0,
        uncertain_seconds=0.0,
        fit_seconds_min=0.0,
        stable_fit_seconds_max=0.0,
        free_lane_seconds_min=0.0,
        free_lane_seconds_max=0.0,
        eight_free_samples=0,
        fit_samples=0,
        uncertain_samples=0,
        replica_rejections=0,
    )
    intervals = []
    for samples in streams.values():
        _post_turnover(samples, totals, intervals)
    duration = totals["peer_seconds"]
    require(math.isfinite(duration * WIDTH), "unbounded observation window")
    upper = min(
        duration, totals["stable_fit_seconds_max"] + totals["uncertain_seconds"]
    )
    union = 0.0
    end = -math.inf
    for start, stop in sorted(intervals):
        union += max(0, stop - max(end, start))
        end = max(end, stop)
    return dict(
        totals,
        fit_seconds_max=upper,
        fit_share_min=totals["fit_seconds_min"] / duration,
        fit_share_max=upper / duration,
        any_peer_fit_seconds_min=union,
        free_lane_share_min=totals["free_lane_seconds_min"] / (WIDTH * duration),
        free_lane_share_max=totals["free_lane_seconds_max"] / (WIDTH * duration),
    )


def _initial_intervals(samples, groups, outstanding):
    """Yield intervals on one clock while the original groups only lose leases."""
    capacity = SIZE * len(groups)
    previous = None
    for row in samples:
        require(
            isinstance(row, Occupancy)
            and type(row.at) in (int, float)
            and math.isfinite(row.at)
            and type(row.assignments) is type(row.outstanding) is int
            and row.assignments == len(groups)
            and row.outstanding == outstanding
            and row.waiting == row.unleased == 0
            and type(row.waiting) is type(row.unleased) is int
            and isinstance(row.leased, frozenset)
            and type(row.released) is int
            and row.released == capacity - len(row.leased)
            and all(
                type(key) is tuple
                and len(key) == 2
                and key[0] in groups
                and type(key[1]) is int
                and 0 <= key[1] < SIZE
                for key in row.leased
            ),
            "inconsistent initial assignments or releases",
        )
        if previous is not None:
            dt = row.at - previous.at
            require(
                dt > 0 and math.isfinite(dt) and row.leased <= previous.leased,
                "clock regression or new lease before first completion",
            )
            yield previous, row, dt
        previous = row


def _room_for_group(row):
    # Two draws must fit on each of the four replicas.
    return (
        len({k for k, _ in row.leased}) == 2
        and max(Counter(i % 4 for _, i in row.leased).values()) <= 2
    )


def initial_window_bounds(assignments, workers, peers):
    """Measure the two-group tail before the first replacement on separate clocks.

    The caller authenticates the fixed group-to-slot mapping and the fleet
    and peer Occupancy samples for one owner and policy. Counters start at
    the initial assignments. No scheduling or throughput claim follows.
    """
    slots = set(peers)
    require(
        slots
        and slots <= set(HOSTS[1:])
        and all(type(uid) is str and uid for uid in assignments)
        and Counter(assignments.values()) == {s: 2 for s in slots | {"primary"}},
        "expected two distinct assignments per slot",
    )
    count = len(assignments)
    elapsed = lower = upper = 0.0
    for left, right, dt in _initial_intervals(workers, assignments, count):
        elapsed += dt
        lower += left.released * dt
        upper += right.released * dt
    budget = elapsed * count * SIZE
    require(0 < budget and math.isfinite(budget), "invalid worker interval")
    fit = {}
    for slot, stream in peers.items():
        local = {uid for uid, owner in assignments.items() if owner == slot}
        seconds = duration = 0.0
        for left, right, dt in _initial_intervals(stream, local, count):
            duration += dt
            if _room_for_group(left) and _room_for_group(right):
                seconds += dt
        require(0 < duration and math.isfinite(duration), "invalid peer interval")
        fit[slot] = seconds
    return dict(
        worker_seconds=elapsed,
        free_lane_share_min=lower / budget,
        free_lane_share_max=upper / budget,
        peer_fit_seconds_min=fit,
    )


def _trace_seconds(rows, first_ordinal):
    """The slowest of eight simultaneous draws sets the group duration."""
    require(isinstance(rows, (tuple, list)) and rows, "empty rollout window")
    groups, draws = set(), set()
    durations = []
    for expected, row in enumerate(rows, start=first_ordinal):
        require(isinstance(row, dict), "invalid group")
        uid = row.get("group_uid")
        ordinal = row.get("routing_dispatch_ordinal")
        require(
            type(uid) is str
            and uid
            and uid not in groups
            and type(ordinal) is int
            and ordinal == expected,
            "duplicate or out-of-order group",
        )
        groups.add(uid)
        episodes = row.get("episodes")
        require(
            isinstance(episodes, (list, tuple)) and len(episodes) == SIZE,
            "incomplete group",
        )
        by_index = {}
        for episode in episodes:
            require(isinstance(episode, dict), "invalid draw")
            key = episode.get("episode_id")
            index = episode.get("sample_index")
            seconds = episode.get("seconds")
            require(
                type(key) is str
                and key
                and key not in draws
                and type(index) is int
                and 0 <= index < SIZE
                and index not in by_index,
                "duplicate or invalid draw",
            )
            require(_finite_number(seconds) and seconds > 0, "invalid duration")
            draws.add(key)
            by_index[index] = seconds
        durations.append(max(by_index.values()))
    return durations


def _finite_number(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def _host_window(
    rows, durations, prior_groups, prior_usable, initial, hosts, delay, scale
):
    from heapq import heappop, heappush

    ready = min(initial, hosts)
    active, prefixes = [], []
    usable = prior_usable
    peak = quota_peak = 0
    clock = 0.0
    while active or len(prefixes) < len(rows):
        if clock >= delay:
            ready = hosts
        while len(prefixes) < len(rows) and len(active) < min(2 * ready, 56 - usable):
            index = len(prefixes)
            # A finished group beyond the first gap cannot extend the prefix.
            first_open = min((i for _, i in active), default=index)
            prefixes.append(prior_groups + first_open)
            finish = clock + float(durations[index]) * float(scale)
            require(isfinite(finish) and finish > clock, "invalid completion time")
            heappush(active, (finish, index))
        require(active, "trace continues past the usable quota")
        peak = max(peak, len(active))
        quota_peak = max(quota_peak, usable + len(active))
        clock = active[0][0]
        if ready < hosts and delay < clock:
            clock = delay
            continue
        # All ties release together, before any more groups can start.
        while active and active[0][0] == clock:
            _, done = heappop(active)
            verdict = rows[done].get("filter")
            require(
                isinstance(verdict, dict) and type(verdict.get("usable")) is bool,
                "missing group verdict",
            )
            usable += verdict["usable"]
    return dict(
        hosts=hosts,
        elapsed_s=clock,
        issued_prefix=prefixes,
        peak_groups=peak,
        peak_usable_plus_active=quota_peak,
        eligible_added=usable - prior_usable,
    )


def compare_rollout_hosts(
    rows,
    *,
    baseline_hosts,
    hosts,
    prior_groups,
    prior_usable,
    first_ordinal,
    task_probabilities,
    delay_s=0.0,
    stretch=1.0,
    preview=False,
):
    """Compare two host counts on a fixed group window without changing routes.

    The supplied distributions describe selection after each complete prefix.
    Durations and saved grades stay fixed except for the proposed time factor.
    """
    require(type(preview) is bool, "literal preview flag required")
    if not preview:
        return None
    require(
        all(type(n) is int and 1 <= n <= 28 for n in (baseline_hosts, hosts)),
        "invalid host count",
    )
    require(
        type(prior_groups) is type(prior_usable) is type(first_ordinal) is int
        and 0 <= prior_usable <= prior_groups <= first_ordinal
        and prior_usable < 56,
        "invalid rollout prefix",
    )
    require(
        _finite_number(delay_s)
        and delay_s >= 0
        and _finite_number(stretch)
        and stretch >= 1,
        "invalid delay or stretch",
    )
    durations = _trace_seconds(rows, first_ordinal)
    args = rows, durations, prior_groups, prior_usable, baseline_hosts
    baseline = _host_window(*args, baseline_hosts, 0.0, 1.0)
    proposed = _host_window(*args, hosts, float(delay_s), stretch)

    require(
        isinstance(task_probabilities, dict)
        and all(type(n) is int for n in task_probabilities),
        "expected probabilities by prefix",
    )
    tasks = None
    for n in set(baseline["issued_prefix"]) | set(proposed["issued_prefix"]):
        table = task_probabilities.get(n)
        require(isinstance(table, dict) and table, "missing prefix distribution")
        if tasks is None:
            tasks = table.keys()
        require(
            table.keys() == tasks
            and all(type(k) is str and k for k in table)
            and all(_finite_number(p) and 0 <= p <= 1 for p in table.values())
            and abs(math.fsum(table.values()) - 1) <= 1e-12,
            "inconsistent task probabilities",
        )
    differences = []
    for a, b in zip(baseline["issued_prefix"], proposed["issued_prefix"], strict=True):
        left, right = task_probabilities[a], task_probabilities[b]
        differences.append(0.5 * math.fsum(abs(left[k] - right[k]) for k in left))
    return dict(
        planning_only=True,
        baseline=baseline,
        proposed=proposed,
        seconds_saved=baseline["elapsed_s"] - proposed["elapsed_s"],
        changed_distributions=sum(d > 1e-12 for d in differences),
        mean_total_variation=math.fsum(differences) / len(rows),
    )
