"""Synthetic CP15 replay, with no scheduler or deployment dependencies."""

from copy import deepcopy
from dataclasses import replace

import pytest

from reproductions.leact.cluster import efe_pear_rollout_replay as g

SCOPE = g.Scope(g.sha(b"source"), g.sha(b"policy"), "simulation-")


def group(i, slot):
    uid = f"{SCOPE.cohort_prefix}{i:032x}"
    registry = {"sha256": g.sha(b"registry")}
    return dict(
        group_uid=uid,
        lineage_id="synthetic",
        suite=g.LIB,
        family="manipulation",
        group_size=8,
        config_id=i,
        scene_sha256=g.sha(str(i).encode()),
        policy_snapshot_sha256=SCOPE.policy,
        routing_dispatch_ordinal=i,
        dispatch_index=i,
        serving_registry_reference=registry,
        rollout_route=dict(
            slot=slot,
            group_uid=uid,
            policy_snapshot_sha256=SCOPE.policy,
            serving_registry_reference=registry,
        ),
        filter={"usable": True},
        episodes=[dict(sample_index=j, seconds=1.0 + (i + j) % 11) for j in range(8)],
    )


@pytest.fixture
def groups():
    return [group(i, g.HOSTS[1]) for i in range(58, 61)]


def frame(groups, leases=((0, 1, 2, 3), (0, 1, 2, 3))):
    one, two, new = groups
    prior = (one, two)
    active = tuple((r["group_uid"], r["routing_dispatch_ordinal"]) for r in prior)
    leased = frozenset(
        (r["group_uid"], i) for r, idx in zip(prior, leases) for i in idx
    )
    known = frozenset(k for k, _ in active)
    returned = frozenset((k, i) for k in known for i in range(8)) - leased
    a = g.Owner(
        slot=g.HOSTS[1],
        active=active,
        peer_issued=2,
        total_outstanding=8,
        libero_outstanding=8,
        libero_usable=20,
        next_ordinal=new["routing_dispatch_ordinal"],
        now=777.0,
        owner=g.sha(b"simulation-owner"),
        actor=g.sha(b"simulation-actor"),
        expected_key=g.dispatch_key(new),
        width=3,
        manifest=SCOPE.manifest,
        policy=SCOPE.policy,
    )
    z = g.Frame(
        slot=a.slot,
        owner=a.owner,
        actor=a.actor,
        at=a.now,
        remaining=leased,
        leased=leased,
        released=returned,
        registered=known,
        free=16 - len(leased),
        local=True,
    )
    return a, z, deepcopy(g.admission_view(new))


def review(a, z, candidate, balanced=False):
    return g.authorize_mirror(
        a, z, candidate, scope=SCOPE, experiment=True, per_replica=balanced
    )


def test_default_off_and_authority(groups):
    a, z, row = frame(groups)
    assert g.authorize_mirror(a, z, row, scope=SCOPE) == "disabled"
    assert g.authorize_mirror(a, z, row, scope=SCOPE, experiment=1) == "disabled"
    assert review(replace(a, width=2), z, row) == "limit_or_quota"
    assert review(a, z, row) == review(a, z, row, balanced=True) == "simulate"
    assert review(a, z, row, balanced=1) == "malformed"


@pytest.mark.parametrize(
    "patch",
    [
        {"manifest": "0" * 64},
        {"policy": "0" * 64},
        {"owner": "0" * 64},
        {"actor": "0" * 64},
        {"width": 4},
        {"slot": g.HOSTS[0]},
        {"healthy": False},
        {"draining": True},
        {"pending_unaccounted": True},
        {"target": 57},
        {"global_limit": 17},
        {"peer_issued": 3},
        {"peer_issued": 1},
        {"peer_issued": True},
        {"now": float("nan")},
        {"next_ordinal": 61},
        {"next_ordinal": 60.0},
        {"libero_outstanding": 9},
        {"libero_outstanding": 1},
        {"libero_usable": -1},
        {"active": ()},
        {"expected_key": "0" * 64},
    ],
)
def test_owner_must_match(groups, patch):
    a, z, row = frame(groups)
    assert review(replace(a, **patch), z, row) != "simulate"


@pytest.mark.parametrize(
    "patch",
    [
        {"local": False},
        {"unresolved_fault": True},
        {"at": 776.99},
        {"at": 778},
        {"actor": "1" * 64},
        {"owner": "2" * 64},
        {"slot": g.HOSTS[2]},
        {"capacity": 24},
        {"waiting": 1},
        {"unleased": 1},
        {"free": 9},
        {"free": 8.0},
        {"remaining": frozenset()},
        {"released": frozenset()},
        {"registered": frozenset()},
        {"leased": ()},
    ],
)
def test_frame_must_match(groups, patch):
    a, z, row = frame(groups)
    assert review(replace(a), replace(z, **patch), row) != "simulate"


@pytest.mark.parametrize(
    "name",
    [
        "suite",
        "family",
        "group_uid",
        "config_id",
        "scene_sha256",
        "status",
        "policy_snapshot_sha256",
        "group_size",
        "dispatch_index",
        "routing_dispatch_ordinal",
        "lineage_id",
        "episodes",
        "filter",
        "future_duration",
        "serving_registry_reference",
        "rollout_route.group_uid",
        "rollout_route.slot",
        "rollout_route.policy_snapshot_sha256",
        "rollout_route.serving_registry_reference",
        "rollout_route.wire_qualification_reference",
        "rollout_route.service_evidence_reference",
        "rollout_route.native_backend_reference",
    ],
)
def test_crossed_task_identity_or_outcome_leakage(groups, name):
    a, z, row = frame(groups)
    if "." in name:
        field = name.split(".")[1]
        row["rollout_route"][field] = "changed"
    else:
        row[name] = "changed"
    assert review(a, z, row) != "simulate"


def test_replay_uid_and_invalid_draws_rejected(groups):
    a, z, row = frame(groups)
    assert (
        review(a, replace(z, released=z.released | z.leased), row)
        == "release_or_assignment"
    )
    k, n = a.active[0]
    assert (
        review(a, replace(z, released=z.released | {(k, 8)}), row)
        == "release_or_assignment"
    )
    assert review(replace(a, active=((k, n), (k, n))), z, row) == "not_two_groups"
    row["group_uid"] = row["rollout_route"]["group_uid"] = k
    assert (
        review(replace(a, expected_key=g.dispatch_key(row)), z, row)
        == "foreign_or_reordered"
    )


def test_eight_free_means_eight_durable_returns(groups):
    a, z, row = frame(groups, (range(5), range(4)))
    assert z.free == 7 and review(a, z, row) == "capacity"
    a, z, row = frame(groups)
    assert z.free == 8 and review(a, z, row, True) == "simulate"
    missing = next(iter(z.released))
    assert (
        review(a, replace(z, released=z.released - {missing}), row)
        == "release_or_assignment"
    )
    assert review(a, replace(z, remaining=z.remaining | {missing}), row) == "pending"


def test_occupancy_by_replica_is_a_separate_limit(groups):
    a, z, row = frame(groups, ((0, 1, 4, 5), (0, 1, 4, 5)))
    assert z.free == 8 and review(a, z, row) == "simulate"
    assert review(a, z, row, True) == "replica_pressure"
    assert g.replicas(a.next_ordinal) == (0, 1, 2, 3, 0, 1, 2, 3)


def test_once_only_global_and_suite_fences(groups):
    a, z, row = frame(groups)
    a = replace(a, total_outstanding=15, libero_outstanding=9, libero_usable=46)
    assert review(a, z, row) == "simulate"
    assert review(replace(a, total_outstanding=16), z, row) == "limit_or_quota"
    assert review(replace(a, libero_usable=47), z, row) == "limit_or_quota"
    assert (
        review(
            replace(a, libero_usable=54, libero_outstanding=2, total_outstanding=2),
            z,
            row,
        )
        == "limit_or_quota"
    )


def replay(rows, **kwargs):
    return g.replay(rows, prior_groups=30, prior_usable=11, first_ordinal=53, **kwargs)


@pytest.mark.parametrize("width", [2, 3, 4])
@pytest.mark.parametrize("guard", ["logical", "one", "whole"])
@pytest.mark.parametrize("fifo", [True, False])
def test_fifo_service_and_coverage(width, guard, fifo):
    rows = [group(i, g.HOSTS[i % 4]) for i in range(53, 100)]
    for i in [0, 6]:
        rows[i]["filter"]["usable"] = False
    original = deepcopy(rows)
    result = replay(rows, width=width, guard=guard, fifo=fifo)
    assert rows == original
    assert result["eligible_added"] == 45 and result["released"] == 47 * 8
    assert result["peaks"]["per_replica"] <= 4
    assert result["peaks"]["draws"] <= 64
    assert result["peaks"]["quota"] <= 56 and result["peaks"]["groups"] <= 16
    assert sum(result["replica_seconds_by_live_draws"].values()) == pytest.approx(
        16 * result["elapsed_s"]
    )
    assert sum(result["blocked_seconds"].values()) == pytest.approx(result["elapsed_s"])
    assert result["issued_prefix"] == sorted(result["issued_prefix"])


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows[0].update(routing_dispatch_ordinal=54),
        lambda rows: rows[1].update(group_uid=rows[0]["group_uid"]),
        lambda rows: rows[0]["episodes"][0].update(sample_index=1),
        lambda rows: rows[0]["episodes"][0].update(seconds=float("nan")),
        lambda rows: rows[0]["episodes"].pop(),
        lambda rows: rows[0]["filter"].update(usable=None),
        lambda rows: rows[0]["rollout_route"].update(slot="external"),
        lambda rows: rows.pop(),
    ],
)
def test_reject_partial_or_reordered_work(change):
    rows = [group(i, g.HOSTS[i % 4]) for i in range(53, 98)]
    change(rows)
    with pytest.raises(ValueError):
        replay(rows)


def test_balanced_work_preserves_service_cost():
    rows = [group(i, g.HOSTS[i % 4]) for i in range(53, 98)]
    for row in rows:
        for draw in row["episodes"]:
            draw["seconds"] = 2
    baseline = replay(rows)
    assert baseline["elapsed_s"] == 12
    assert baseline["deferred_draws"] == 0
    assert replay(rows, width=4)["elapsed_s"] == 12
    assert replay(rows, width=4, penalty=2.0)["elapsed_s"] > 12


def sample(
    at,
    *,
    assigned=3,
    groups=("B", "C"),
    first=(0, 1, 2, 3),
    second=(0, 1, 2, 3),
    **changes,
):
    leased = frozenset(
        (key, i)
        for key, indices in zip(groups, (first, second), strict=True)
        for i in indices
    )
    return replace(
        g.Occupancy(at, assigned, 8 * assigned - len(leased), leased, 8), **changes
    )


def test_turnover_excludes_initial_samples_and_first_gap():
    original = sample(0, assigned=2, groups=("A", "B"), first=range(8), second=range(8))
    rows = [
        original,
        sample(100, first=range(8)),
        sample(104),
        sample(107, first=(0, 1)),
    ]
    result = g.turnover_bounds({"peer1": rows})
    assert result["peer_seconds"] == result["stable_seconds"] == 7
    assert result["samples"] == 3 and result["fit_samples"] == 2
    assert (
        result["pairs_seen"] == result["pairs_fitting"] == result["pairs_repeated"] == 1
    )
    assert result["fit_seconds_min"] == 3
    assert result["fit_seconds_max"] == 7
    assert result["fit_share_min"] == pytest.approx(3 / 7)
    assert result["free_lane_seconds_min"] == 4 * 4 + 8 * 3
    assert result["free_lane_seconds_max"] == 8 * 4 + 10 * 3
    assert not any(
        k in result
        for k in ("speedup", "admissions", "gpu_utilization", "episodes_added")
    )
    assert "group_uid" not in result and "peer1" not in result


def test_eight_free_can_still_overload_one_replica():
    uneven = sample(0, first=(0, 1, 4, 5), second=(0, 1, 4, 5))
    result = g.turnover_bounds({"peer1": [uneven, replace(uneven, at=5)]})
    assert result["eight_free_samples"] == result["replica_rejections"] == 2
    assert result["fit_samples"] == result["fit_seconds_max"] == 0
    assert result["pairs_seen"] == 1 and result["pairs_fitting"] == 0


def test_changed_pairs_allow_an_entire_unobserved_gap():
    rows = [
        sample(1),
        sample(3),
        sample(12, assigned=4, groups=("C", "D")),
        sample(15, assigned=4, groups=("C", "D")),
    ]
    r = g.turnover_bounds({"peer1": rows})
    assert (
        r["peer_seconds"] == 14
        and r["stable_seconds"] == 5
        and r["uncertain_seconds"] == 9
    )
    assert r["fit_seconds_min"] == 5 and r["fit_seconds_max"] == 14
    assert r["free_lane_seconds_min"] == 5 * 8
    assert r["free_lane_seconds_max"] == 5 * 8 + 9 * 12
    assert r["pairs_seen"] == r["pairs_fitting"] == r["pairs_repeated"] == 2


def test_synchronized_peers_have_separate_dwell_and_clock_union():
    r = g.turnover_bounds(
        {
            "peer1": [sample(10), sample(19)],
            "peer2": [sample(14), sample(16)],
            "peer3": [sample(18), sample(22)],
        }
    )
    assert r["fit_seconds_min"] == r["peer_seconds"] == 15
    assert r["any_peer_fit_seconds_min"] == 12
    assert r["fit_share_min"] == r["fit_share_max"] == 1


@pytest.mark.parametrize(
    "patch",
    [
        {"outstanding": 16},
        {"waiting": 1},
        {"released": 15},
        {"unleased": 1, "released": 15},
    ],
)
def test_ambiguous_frames_never_supply_lower_bound(patch):
    r = g.turnover_bounds({"peer1": [sample(1, **patch), sample(5)]})
    assert r["uncertain_samples"] == 1 and r["uncertain_seconds"] == 4
    assert r["fit_share_min"] == 0 and r["fit_share_max"] == 1


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [sample(0, assigned=2), sample(8)],
        [sample(0), sample(0)],
        [sample(0), sample(float("nan"))],
        [sample(1), sample(2, assigned=2)],
        [sample(1), sample(2, released=15)],
        [sample(1), sample(2, released=17)],
        [sample(1), sample(2, waiting=True)],
        [sample(1), sample(2, first=(0, 1, 2, 8))],
        [sample(1), sample(2, first=(1, 2, 3, 4))],
        [
            sample(1),
            sample(2, first=(1, 2, 3)),
            sample(3, assigned=4, groups=("B", "D")),
        ],
    ],
)
def test_invalid_turnover_or_reused_lease(rows):
    with pytest.raises(ValueError):
        g.turnover_bounds({"peer1": rows})


def test_turnover_bounds_against_all_replica_loads():
    from itertools import product

    prospective = g.replicas(17)
    for loads in product(range(5), repeat=4):
        indices = [[], []]
        for replica, count in enumerate(loads):
            for offset in range(count):
                indices[offset % 2].append(replica + 4 * (offset // 2))
        row = sample(0, first=indices[0], second=indices[1])
        r = g.turnover_bounds({"peer1": [row, replace(row, at=1)]})
        both = all(indices)
        room = both and all(n + prospective.count(i) <= 4 for i, n in enumerate(loads))
        assert r["fit_samples"] == 2 * int(room)
        assert r["fit_seconds_min"] == int(room)
        assert r["fit_seconds_max"] == int(room or not both)
        assert (
            r["eight_free_samples"]
            == r["fit_samples"] + r["uncertain_samples"] + r["replica_rejections"]
        )


def test_synthetic_release_schedule_is_inside_the_sampled_bounds():
    # Each peer starts with sixteen leases. The first half of each group's
    # draws finish at 1 through 4, and the other half stay until time 12.
    releases = {
        (name, i): i + 1 if i < 4 else 12 for name in ("B", "C") for i in range(8)
    }
    samples = []
    for at in (0, 2, 3, 5, 10):
        held = frozenset(key for key, release in releases.items() if release > at)
        samples.append(g.Occupancy(at, 3, 24 - len(held), held, 6))
    r = g.turnover_bounds({"peer1": samples})
    # Two draws fit per replica starting at time 4, between observations 3 and 5.
    assert r["fit_seconds_min"] == 5 < 6 < r["fit_seconds_max"] == 7
    vacant = sum(max(0, 10 - t) for t in releases.values())
    assert r["free_lane_seconds_min"] <= vacant <= r["free_lane_seconds_max"]


def test_one_new_assignment_cannot_replace_both_observed_groups():
    rows = [sample(0), sample(1, assigned=4, groups=("D", "E"))]
    with pytest.raises(ValueError, match="assignments or releases"):
        g.turnover_bounds({"peer1": rows})
    rows[1] = sample(1, assigned=5, groups=("D", "E"))
    assert g.turnover_bounds({"peer1": rows})["uncertain_seconds"] == 1


def test_a_new_assignment_cannot_reopen_an_existing_group():
    # B gets an extra draw despite all its original draws being accounted for.
    rows = [sample(0), sample(1, assigned=5, groups=("B", "D"), first=range(5))]
    with pytest.raises(ValueError, match="assignments or releases"):
        g.turnover_bounds({"peer1": rows})


def test_incomplete_final_sample_cannot_exceed_cumulative_group_count():
    rows = [
        sample(1, first=range(8)),
        sample(2, groups=("D", "E"), released=15),
    ]
    with pytest.raises(ValueError, match="impossible replica occupancy"):
        g.turnover_bounds({"peer1": rows})


def initial():
    slots = {"A": "primary", "B": "primary", "C": "peer1", "D": "peer1"}

    def fleet(at, size):
        indices = (0, 1, 4, 5, 2, 3, 6, 7)[:size]
        leased = frozenset((uid, i) for uid in slots for i in indices)
        return g.Occupancy(at, 4, 32 - len(leased), leased, 4)

    def peer(at, indices):
        return sample(
            at,
            assigned=2,
            groups=("C", "D"),
            first=indices,
            second=indices,
            outstanding=4,
        )

    workers = [fleet(0, 8), fleet(2, 4), fleet(8, 2)]
    # Eight free on the first pulse, but the two active replicas are full.
    pulses = [peer(100, (0, 1, 4, 5)), peer(105, (0, 1)), peer(109, (1,))]
    return slots, workers, {"peer1": pulses}


def test_observe_initial_releases_on_independent_clocks():
    slots, workers, peers = initial()
    original = deepcopy((slots, workers, peers))
    result = g.initial_window_bounds(slots, workers, peers)
    assert (slots, workers, peers) == original
    assert result == dict(
        worker_seconds=8,
        free_lane_share_min=16 * 6 / (32 * 8),
        free_lane_share_max=(16 * 2 + 24 * 6) / (32 * 8),
        peer_fit_seconds_min={"peer1": 4},
    )
    with pytest.raises(ValueError, match="after the initial"):
        g.turnover_bounds(peers)


def test_initial_peers_keep_their_own_elapsed_seconds():
    slots, workers, peers = initial()
    slots.update(E="peer2", F="peer2")
    # The fleet clock and both pulse clocks have different origins and spacing.
    fleet = [
        g.Occupancy(row.at, 6, row.released + 14, row.leased | {("E", 0), ("F", 1)}, 6)
        for row in workers
    ]
    peers["peer1"] = [replace(r, outstanding=6) for r in peers["peer1"]]
    peers["peer2"] = [
        sample(t, assigned=2, groups=("E", "F"), first=(0,), second=(1,), outstanding=6)
        for t in (3, 15)
    ]
    result = g.initial_window_bounds(slots, fleet, peers)
    assert result["peer_fit_seconds_min"] == {"peer1": 4, "peer2": 12}
    assert result["free_lane_share_min"] == (14 * 2 + 30 * 6) / (48 * 8)
    assert result["free_lane_share_max"] == (30 * 2 + 38 * 6) / (48 * 8)


@pytest.mark.parametrize("stream", ["fleet", "peer1"])
@pytest.mark.parametrize(
    "change",
    [
        lambda r: replace(r, at=float("nan")),
        lambda r: replace(r, at=0),
        lambda r: replace(r, released=r.released + 1),
        lambda r: replace(r, assignments=r.assignments + 1),
        lambda r: replace(r, outstanding=3),
        lambda r: replace(r, waiting=1),
        lambda r: replace(r, unleased=1),
        lambda r: replace(r, leased=r.leased - {("C", 1)} | {("C", 8)}),
        lambda r: replace(r, leased=r.leased - {("C", 1)} | {("foreign", 1)}),
        lambda r: replace(r, leased=r.leased - {("C", 1)} | {("C", 7)}),
    ],
)
def test_initial_window_rejects_clock_debt_and_lease_changes(stream, change):
    slots, workers, peers = initial()
    rows = workers if stream == "fleet" else peers[stream]
    rows[-1] = change(rows[-1])
    with pytest.raises(ValueError):
        g.initial_window_bounds(slots, workers, peers)


def test_initial_window_requires_every_stream_and_the_same_owners():
    slots, workers, peers = initial()
    for streams in ({}, {"peer1": peers["peer1"][:1]}, {"peer2": peers["peer1"]}):
        with pytest.raises(ValueError):
            g.initial_window_bounds(slots, workers, streams)
    with pytest.raises(ValueError):
        g.initial_window_bounds(slots, workers[:1], peers)
    slots.update(A="peer1", C="primary")
    with pytest.raises(ValueError):
        g.initial_window_bounds(slots, workers, peers)


def host_window(times=(4, 4, 4, 4), *, prior=3, usable=1):
    rows = []
    for i, seconds in enumerate(times):
        row = group(60 + i, "primary")
        for j, draw in enumerate(row["episodes"]):
            draw["episode_id"] = f"draw-{i}-{j}"
            draw["seconds"] = seconds if j == 6 else 0.5
        rows.append(row)
    return dict(
        rows=rows,
        baseline_hosts=1,
        hosts=2,
        prior_groups=prior,
        prior_usable=usable,
        first_ordinal=60,
        task_probabilities={
            n: {"left": float(n == prior), "right": float(n != prior)}
            for n in range(prior, prior + len(rows))
        },
    )


def test_host_window_is_opt_in_and_preserves_the_trace():
    example = host_window()
    before = deepcopy(example)
    assert g.compare_rollout_hosts(**example) is None
    with pytest.raises(ValueError, match="preview"):
        g.compare_rollout_hosts(**example, preview=1)
    report = g.compare_rollout_hosts(**example, preview=True)
    assert report == g.compare_rollout_hosts(**example, preview=True)
    assert example == before and report["planning_only"] is True
    assert report["baseline"] == dict(
        hosts=1,
        issued_prefix=[3, 3, 5, 5],
        elapsed_s=8,
        peak_groups=2,
        peak_usable_plus_active=5,
        eligible_added=4,
    )
    assert report["proposed"] == dict(
        hosts=2,
        issued_prefix=[3, 3, 3, 3],
        elapsed_s=4,
        peak_groups=4,
        peak_usable_plus_active=5,
        eligible_added=4,
    )
    assert report["seconds_saved"] == 4
    assert report["changed_distributions"] == 2
    assert report["mean_total_variation"] == 0.5


@pytest.mark.parametrize(
    ("delay", "elapsed", "prefix", "peak"),
    [
        (2, 6, [3, 3, 3, 3], 4),
        (4, 8, [3, 3, 5, 5], 2),
        (6, 8, [3, 3, 5, 5], 2),
        (20, 8, [3, 3, 5, 5], 2),
    ],
)
def test_host_window_readiness_never_moves_active_groups(delay, elapsed, prefix, peak):
    report = g.compare_rollout_hosts(**host_window(), delay_s=delay, preview=True)
    assert report["proposed"]["elapsed_s"] == elapsed
    assert report["proposed"]["issued_prefix"] == prefix
    assert report["proposed"]["peak_groups"] == peak
    assert report["baseline"]["elapsed_s"] == 8


def test_host_window_releases_ties_before_using_new_capacity():
    trace = host_window((4,) * 6)
    result = g.compare_rollout_hosts(**trace, delay_s=4, preview=True)
    assert result["baseline"]["issued_prefix"] == [3, 3, 5, 5, 7, 7]
    assert result["proposed"]["issued_prefix"] == [3, 3, 5, 5, 5, 5]
    assert result["seconds_saved"] == 4
    # Distinct prefixes can have identical task probabilities.
    assert result["changed_distributions"] == result["mean_total_variation"] == 0


def test_host_window_keeps_the_first_gap_and_can_model_a_slowdown():
    result = g.compare_rollout_hosts(
        **host_window((10, 1, 1, 1)), stretch=2, preview=True
    )
    assert result["baseline"]["issued_prefix"] == [3] * 4
    assert result["proposed"]["elapsed_s"] == 20
    assert result["seconds_saved"] == -10
    assert result["baseline"]["eligible_added"] == 4


def test_host_window_fewer_hosts_are_available_immediately():
    trace = host_window()
    trace.update(baseline_hosts=2, hosts=1)
    result = g.compare_rollout_hosts(**trace, delay_s=10, preview=True)
    assert result["proposed"]["peak_groups"] == 2
    assert result["seconds_saved"] == -4


def test_host_window_reserves_quota_until_each_verdict():
    trace = host_window((2, 3, 5), prior=55, usable=55)
    for row in trace["rows"][:2]:
        row["filter"]["usable"] = False
    result = g.compare_rollout_hosts(**trace, preview=True)
    for scenario in (result["baseline"], result["proposed"]):
        assert scenario["issued_prefix"] == [55, 56, 57]
        assert scenario["elapsed_s"] == 10
        assert scenario["peak_usable_plus_active"] == 56
        assert scenario["peak_groups"] == scenario["eligible_added"] == 1
    trace["rows"][0]["filter"]["usable"] = True
    with pytest.raises(ValueError, match="quota"):
        g.compare_rollout_hosts(**trace, preview=True)


def test_host_window_can_fill_the_quota_in_one_wave():
    trace = host_window((2,) * 56, prior=0, usable=0)
    trace["hosts"] = 28
    result = g.compare_rollout_hosts(**trace, preview=True)
    assert result["proposed"]["eligible_added"] == 56
    assert result["proposed"]["peak_groups"] == 56
    assert result["proposed"]["elapsed_s"] == 2


@pytest.mark.parametrize(
    "mutate",
    [
        lambda x: x["rows"].clear(),
        lambda x: x["rows"][1].update(group_uid=x["rows"][0]["group_uid"]),
        lambda x: x["rows"][1].update(routing_dispatch_ordinal=70),
        lambda x: x["rows"][0]["episodes"].pop(),
        lambda x: x["rows"][0]["episodes"][1].update(sample_index=0),
        lambda x: x["rows"][1]["episodes"][1].update(episode_id="draw-0-0"),
        lambda x: x["rows"][0]["episodes"][1].pop("episode_id"),
        lambda x: x["rows"][1]["episodes"][0].update(seconds=False),
        lambda x: x["rows"][1]["episodes"][0].update(seconds=0),
        lambda x: x["rows"][1]["episodes"][0].update(seconds=float("inf")),
        lambda x: x["rows"][0].pop("filter"),
        lambda x: x["rows"][0]["filter"].update(usable=1),
        lambda x: x["task_probabilities"].pop(5),
        lambda x: x["task_probabilities"][5].update(extra=0),
        lambda x: x["task_probabilities"][5].update(left=0.3),
        lambda x: x["task_probabilities"][5].update(left=float("nan")),
        lambda x: x.update(prior_usable=4),
        lambda x: x.update(baseline_hosts=True),
        lambda x: x.update(hosts=29),
        lambda x: x.update(hosts=0),
        lambda x: x.update(stretch=0.5),
        lambda x: x.update(stretch=float("inf")),
        lambda x: x.update(delay_s=-1),
        lambda x: x.update(delay_s=float("nan")),
    ],
)
def test_host_window_rejects_incomplete_or_invalid_inputs(mutate):
    trace = host_window()
    mutate(trace)
    with pytest.raises(ValueError):
        g.compare_rollout_hosts(**trace, preview=True)
