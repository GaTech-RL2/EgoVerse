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
