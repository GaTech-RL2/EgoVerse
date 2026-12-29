"""No private captures are required by the offline v34 observer."""

import base64
import gzip
import json
from copy import deepcopy
from hashlib import sha256

import pytest

from reproductions.leact.tracking import pear_training_sr as sr


def capture():
    st = dict(
        policy_snapshot_sha256="policy",
        initial_checkpoint_sha256="checkpoint",
        old_episode_gradient_or_rng_state_imported=False,
        groups={},
    )
    for uid, suite, n in [
        ("one", sr.LIB, 1),
        ("two", sr.LIB, 0),
        ("other", sr.REASON, 4),
    ]:
        common = dict(group_uid=uid, config_id="private-" + uid, suite=suite)
        episodes = [
            dict(
                **common,
                episode_id=f"{uid}-{i}",
                sample_index=i,
                is_training_data=True,
                policy_snapshot_sha256="policy",
                diagnostic_only=False,
                qualification_only=False,
                native_close_completed=True,
                status="native_complete",
                native_reward=int(i < n),
            )
            for i in range(8)
        ]
        st["groups"][uid] = dict(
            **common,
            status="complete",
            episodes=episodes,
            filter=dict(infrastructure_errors_are_rewards=False, usable=bool(n)),
        )
    st["groups"]["two"]["episodes"][-1].update(
        status="infrastructure_error", native_reward=None, native_close_completed=False
    )
    st["groups"]["waiting"] = dict(status="inflight", group_uid="waiting")
    return st


def packet(state):
    raw = json.dumps(state).encode()
    req = dict(state_uri="private-source", policy="policy", checkpoint="checkpoint")
    blob = dict(
        gzip=base64.b64encode(gzip.compress(raw)).decode(),
        reference=dict(
            uri=req["state_uri"], sha256=sha256(raw).hexdigest(), bytes=len(raw)
        ),
    )
    doc = json.dumps(
        dict(
            request=req,
            read_only=True,
            successor=dict(
                step=14, status="captured", records=dict(state=blob), observed_unix=200
            ),
        )
    ).encode()
    history = [
        dict(
            step=13,
            policy_sha256="previous",
            groups=[
                dict(
                    suite=sr.LIB,
                    uid=str(i),
                    config="private-" + key,
                    graded=8,
                    successes=i,
                    optimizer_step=13,
                    observed_unix=100 + i,
                )
                for i, key in [(3, "late"), (1, "one"), (2, "new")]
            ],
        )
    ]
    return doc, dict(
        step=14,
        archive_sha256=sha256(doc).hexdigest(),
        request=req,
        history=history,
        policies={"13": "previous"},
    )


def test_no_reward_for_ungraded_or_inflight(tmp_path, capsys):
    raw, bindings = packet(capture())
    current = sr.report(raw, **bindings)
    assert current["libero"] == dict(
        groups=2, successes=1, graded=15, failures=14, ungraded=1, pct=6.667
    )
    assert current["reasoning"]["pct"] == 50
    assert current["eligible_libero"] == current["positive_libero_groups"] == 1
    old = current["prior_by_policy"]["13"]
    assert old["early"]["successes"] == 3 and old["whole"]["successes"] == 6
    assert old["exact_config_overlap"] == 1 and old["same_group_count"]
    source, config = tmp_path / "capture", tmp_path / "binding"
    source.write_bytes(raw)
    config.write_text(json.dumps(bindings))
    sr.main([str(source), str(config)])
    public = capsys.readouterr().out
    assert json.loads(public) == current
    assert "private-" not in public and "episode_id" not in public


@pytest.mark.parametrize(
    "change",
    [
        lambda g: g["episodes"].pop(),
        lambda g: g["episodes"][0].update(native_close_completed=False),
        lambda g: g["episodes"][0].update(diagnostic_only=True),
        lambda g: g["episodes"][0].update(qualification_only=True),
        lambda g: g["episodes"][0].update(native_reward=2),
        lambda g: g["episodes"][0].update(is_training_data=False),
        lambda g: g["episodes"][0].update(policy_snapshot_sha256="elsewhere"),
        lambda g: g["episodes"][0].update(sample_index=2),
        lambda g: g["episodes"][0].update(episode_id="one-2"),
        lambda g: g["filter"].update(infrastructure_errors_are_rewards=True),
    ],
)
def test_different_episode_population(change):
    state = capture()
    change(state["groups"]["one"])
    raw, bindings = packet(state)
    with pytest.raises(ValueError):
        sr.report(raw, **bindings)


@pytest.mark.parametrize(
    "key", ["request", "step", "history", "policies", "archive_sha256"]
)
def test_source_and_prior_identity(key):
    raw, original = packet(capture())
    options = deepcopy(original)
    if key == "request":
        options[key]["policy"] = "new"
    elif key == "history":
        options[key][0]["groups"][0]["optimizer_step"] = 14
    elif key == "policies":
        options[key]["13"] = "different"
    elif key == "step":
        options[key] = 15
    else:
        options[key] = "f" * 64
    with pytest.raises(ValueError):
        sr.report(raw, **options)


def test_no_grades_have_no_rate():
    assert sr.rate([])["pct"] is None
    assert sr.rate([dict(graded=0, successes=0)])["pct"] is None
    with pytest.raises(ValueError):
        sr.rate([dict(graded=2, successes=3)])


def completion_states():
    """Synthetic stand-ins for independently authenticated capture states."""
    baseline = capture()
    baseline.update(lineage_id="run", events=[])
    baseline["groups"].pop("waiting")
    done = baseline["groups"].pop("one")
    for uid, row in baseline["groups"].items():
        row.update(
            dispatch_index=len(baseline["events"]),
            routing_dispatch_ordinal=len(baseline["events"]) // 2,
        )
        baseline["events"].extend(
            [dict(event="dispatch", group_uid=uid), dict(event="finish", group_uid=uid)]
        )

    def dispatch(state, uid):
        route = dict(
            slot="primary",
            group_uid=uid,
            policy_snapshot_sha256="policy",
            serving_registry_reference="registry",
        )
        state["groups"][uid] = dict(
            group_uid=uid,
            config_id="private-" + uid,
            suite=sr.LIB,
            status="inflight",
            dispatch_index=len(state["events"]),
            routing_dispatch_ordinal=len(state["groups"]),
            lineage_id="run",
            policy_snapshot_sha256="policy",
            group_size=8,
            rollout_route=route,
            family="manipulation",
            scene_sha256="scene-" + uid,
            serving_registry_reference="registry",
            sampling=dict(old_episodes_reused=False),
        )
        state["events"].append(dict(event="dispatch", group_uid=uid))

    dispatch(baseline, "one")
    dispatch(baseline, "other-open")
    advanced = deepcopy(baseline)
    for episode in done["episodes"]:
        episode["sampled_policy_episode"] = True
    advanced["groups"]["one"].update(done)
    advanced["events"].append(dict(event="finish", group_uid="one"))
    dispatch(advanced, "next")
    return baseline, advanced


def completion(before, after, prior=("old-b", "old-a"), digest=None):
    return sr.first_completion(
        before,
        after,
        prior_episode_ids=prior,
        prior_ids_sha256=digest
        or sha256(json.dumps(sorted(prior)).encode()).hexdigest(),
    )


def test_first_usable_mixed_group_reports_only_the_fresh_draws():
    before, after = completion_states()
    inputs = deepcopy((before, after))
    assert completion(before, after) == dict(
        preserved_events=6,
        preserved_episodes=16,
        prior_episodes_checked=2,
        groups=1,
        successes=1,
        failures=7,
        graded=8,
        ungraded=0,
        pct=12.5,
    )
    assert (before, after) == inputs


@pytest.mark.parametrize("outcome", [0, 1])
def test_first_completion_is_only_for_usable_mixed_outcomes(outcome):
    before, after = completion_states()
    for row in after["groups"]["one"]["episodes"]:
        row.update(native_reward=outcome)
    with pytest.raises(ValueError):
        completion(before, after)


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.update(initial_checkpoint_sha256="different"),
        lambda s: s.update(lineage_id="different"),
        lambda s: s.update(policy_snapshot_sha256="different"),
        lambda s: s.update(old_episode_gradient_or_rng_state_imported=True),
        lambda s: s["events"][0].update(detail=True),
        lambda s: s["events"][-1].update(event="select"),
        lambda s: s["events"][-2].update(group_uid="other-open"),
        lambda s: s["events"].pop(),
        lambda s: s["groups"]["other-open"].update(status="complete"),
        lambda s: s["groups"]["two"]["episodes"][0].update(native_reward=1),
        lambda s: s["groups"]["one"].update(scene_sha256="different"),
        lambda s: s["groups"]["one"]["sampling"].update(extra=True),
        lambda s: s["groups"]["one"]["filter"].update(usable=False),
        lambda s: s["groups"]["one"]["episodes"].pop(),
        lambda s: s["groups"]["one"]["episodes"][0].update(episode_id="two-0"),
        lambda s: s["groups"]["one"]["episodes"][0].update(episode_id="one-1"),
        lambda s: s["groups"]["one"]["episodes"][0].update(
            native_close_completed=False
        ),
        lambda s: s["groups"]["one"]["episodes"][0].update(
            sampled_policy_episode=False
        ),
        lambda s: s["groups"]["next"].update(dispatch_index=42),
        lambda s: s["groups"]["next"].update(family="other"),
        lambda s: s["groups"]["next"].update(routing_dispatch_ordinal=1),
        lambda s: s["groups"]["next"].update(selected=True),
        lambda s: s["groups"]["next"].update(episodes=[{}]),
        lambda s: s["groups"]["next"]["sampling"].update(old_episodes_reused=True),
        lambda s: s["groups"]["next"]["rollout_route"].update(slot="peer1"),
        lambda s: s["groups"]["next"]["rollout_route"].update(group_uid="one"),
        lambda s: s["groups"]["next"]["rollout_route"].update(
            policy_snapshot_sha256="different"
        ),
    ],
)
def test_invalid_completion_or_refill(change):
    before, after = completion_states()
    change(after)
    with pytest.raises(ValueError):
        completion(before, after)


def test_refill_cannot_switch_serving_identity():
    before, after = completion_states()
    new = after["groups"]["next"]
    for row in (new, new["rollout_route"]):
        row["serving_registry_reference"] = "another"
    with pytest.raises(ValueError):
        completion(before, after)


def test_prior_episode_roster_covers_both_states():
    before, after = completion_states()
    for prior in (["two-2"], ["one-1"], ["old", "old"]):
        with pytest.raises(ValueError):
            completion(before, after, prior)
    with pytest.raises(ValueError):
        completion(before, after, digest="f" * 64)
    for state in (before, after):
        state["groups"]["two"]["episodes"].pop()
    with pytest.raises(ValueError):
        completion(before, after)


def settlement_example():
    """Two newly closed assignments and one previously finished group."""
    after = capture()
    after.update(
        lineage_id="run", events=[], available=dict(reasoning=1, manipulation=1)
    )
    groups = after["groups"]
    groups.pop("waiting")
    rejected = dict(
        group_uid="two",
        episode_id="two-7",
        sample_index=7,
        uncertain_requests=["pending"],
        filter_disposition="excluded",
        finish_disposition="withheld",
    )
    for index, (uid, group) in enumerate(groups.items()):
        group.update(
            family="reasoning" if group["suite"] == sr.REASON else "manipulation",
            lineage_id="run",
            policy_snapshot_sha256="policy",
            group_size=8,
            dispatch_index=index,
            routing_dispatch_ordinal=index,
            native_lane_release_verified=uid != "two",
            sampling=dict(draw=index),
            rollout_route=dict(group_uid=uid, slot="example"),
        )
        for row in group["episodes"]:
            row.update(
                native_open_invoked=True,
                native_close_completed=True,
                sampled_policy_episode=True,
                uncertain_requests=["pending"] if row["episode_id"] == "two-7" else [],
            )
        outcomes = [e["native_reward"] for e in group["episodes"]]
        group["filter"].update(
            group_uid=uid,
            config_id=group["config_id"],
            policy_snapshot_sha256="policy",
            disposition="excluded" if uid == "two" else "usable",
            infrastructure_ok=uid != "two",
            native_outcomes=outcomes if uid != "two" else None,
            native_successes=sum(outcomes) if uid != "two" else None,
        )
        after["events"].append(dict(event="dispatch", group_uid=uid))
    after["events"].append(
        dict(event="finish", group_uid="other", disposition="usable")
    )
    before = deepcopy(after)
    before["available"].pop("manipulation")
    for uid, disposition in [("one", "usable"), ("two", "withheld")]:
        assigned = before["groups"][uid]
        assigned.update(status="inflight")
        for key in ("episodes", "filter", "native_lane_release_verified"):
            assigned.pop(key)
        after["events"].append(
            dict(event="finish", group_uid=uid, disposition=disposition)
        )
    prior = ["earlier"]
    return (
        before,
        after,
        dict(
            rejection=rejected,
            prior_episode_ids=prior,
            prior_ids_sha256=sha256(json.dumps(prior).encode()).hexdigest(),
        ),
    )


def open_ledgers():
    evidence = [
        {"episode_id": "registered", "ledger": True},
        {"episode_id": "absent", "ledger": False},
    ]
    return dict(
        episode_ids=["old", "registered", "new", "absent"],
        earlier=["old"],
        later=["new", "registered"],
        expected_counts=(1, 2),
        evidence=evidence,
        evidence_sha256=sha256(
            json.dumps(evidence, sort_keys=True).encode()
        ).hexdigest(),
    )


def test_open_ledger_membership_requires_independent_evidence_for_missing_ids():
    assert sr.open_ledger_membership(None, None, None, expected_counts=None) is None
    inputs = open_ledgers()
    saved = deepcopy(inputs)
    assert sr.open_ledger_membership(**inputs, preview=True) == dict(
        draws=4, earlier=1, later=2, absent=1
    )
    assert inputs == saved
    assert sr.open_ledger_membership(
        ["b", "a"], ["a"], ["b"], expected_counts=(1, 1), preview=True
    ) == dict(draws=2, earlier=1, later=1, absent=0)
    with pytest.raises(ValueError):
        sr.open_ledger_membership(**inputs, preview=1)


@pytest.mark.parametrize(
    "change",
    [
        dict(episode_ids=["old", "new", "registered", "absent", "old"]),
        dict(episode_ids=["old", "new", "registered", "unknown"]),
        dict(earlier=["old", "old"], expected_counts=(2, 2)),
        dict(later=["new", "new"]),
        dict(later=["old", "registered"]),
        dict(later=["new", "unknown"]),
        dict(later=["new", "absent"]),
        dict(later=["new", " "]),
        dict(expected_counts=(2, 1)),
        dict(expected_counts=(True, 2)),
        dict(evidence=(), evidence_sha256=None),
        dict(evidence_sha256=None),
        dict(evidence_sha256="0" * 64),
    ],
)
def test_open_ledger_membership_rejects_drift(change):
    with pytest.raises(ValueError):
        sr.open_ledger_membership(**(open_ledgers() | change), preview=True)


@pytest.mark.parametrize(
    "record",
    [
        {"episode_id": "absent", "ledger": False},
        {"episode_id": "registered", "ledger": False},
        {"episode_id": "unknown", "ledger": False},
        {"episode_id": "unknown", "ledger": True},
        {"episode_id": "old", "ledger": False},
        {"episode_id": "old", "ledger": 1},
        {"episode_id": "old"},
    ],
)
def test_open_ledger_membership_rechecks_even_pinned_evidence(record):
    inputs = open_ledgers()
    inputs["evidence"].append(record)
    encoded = json.dumps(inputs["evidence"], sort_keys=True).encode()
    inputs["evidence_sha256"] = sha256(encoded).hexdigest()
    with pytest.raises(ValueError):
        sr.open_ledger_membership(**inputs, preview=True)


def interrupted_draw(claim="confirmed"):
    binding = dict(
        group_uid="group",
        sample_index=1,
        group_size=8,
        config_id="config",
        scene_sha256="c" * 64,
        policy_snapshot_sha256="d" * 64,
    )
    wire = json.dumps(dict(uncertain_requests=[])).encode()
    wire_sha256 = sha256(wire).hexdigest()
    draw = dict(
        **binding,
        episode_id="draw",
        native_open_invoked=True,
        wire_reference=dict(sha256=wire_sha256),
        uncertain_requests=[],
        model_turns=0,
        generated_tokens=0,
    )
    outcome = json.dumps(draw).encode()
    verified = dict(
        group_uid="group",
        episode_id="draw",
        sample_index=1,
        worker_claim=claim,
        released=False,
        rejected=False,
        ledger=True,
        wire_sha256=wire_sha256,
        outcome_sha256=sha256(outcome).hexdigest(),
    )
    if claim == "verified_absent":
        close = None
        verified.update(close_sha256=None, deadline=10, observed=11)
    else:
        close = json.dumps(
            dict(
                **binding,
                file_rpc_uid="draw",
                native_close_completed=True,
                native_final_grade=None,
                unresolved_sessions=[],
            )
        ).encode()
        verified.update(close_sha256=sha256(close).hexdigest())
    return dict(outcome=outcome, wire=wire, close=close, verified=verified)


def test_interrupted_draw_only_checks_agreement():
    assert sr.compare_interrupted_draw(None, None, None, verified=None) is None
    with pytest.raises(ValueError):
        sr.compare_interrupted_draw(**interrupted_draw(), preview=1)
    for claim, ledger in [
        ("confirmed", True),
        ("verified_absent", True),
        ("verified_absent", False),
    ]:
        packet = interrupted_draw(claim)
        packet["verified"]["ledger"] = ledger
        original = deepcopy(packet)
        assert sr.compare_interrupted_draw(**packet, preview=True) == {
            "consistent": True
        }
        assert packet == original


@pytest.mark.parametrize("claim", ["confirmed", "verified_absent"])
@pytest.mark.parametrize(
    "field", ["worker_claim", "released", "rejected", "ledger", "close_sha256"]
)
def test_missing_observations_never_prove_no_claim(claim, field):
    packet = interrupted_draw(claim)
    del packet["verified"][field]
    with pytest.raises(ValueError):
        sr.compare_interrupted_draw(**packet, preview=True)


@pytest.mark.parametrize("claim", ["confirmed", "verified_absent"])
@pytest.mark.parametrize(
    "change",
    [
        dict(released=True),
        dict(rejected=True),
        dict(ledger=0),
        dict(episode_id="other"),
        dict(group_uid="other"),
        dict(sample_index=True),
        dict(sample_index=2),
        dict(worker_claim="unknown"),
        dict(wire_sha256="a" * 64),
        dict(outcome_sha256="b" * 64),
        dict(close_sha256="e" * 64),
    ],
)
def test_interrupted_draw_rejects_unmatched_evidence(claim, change):
    packet = interrupted_draw(claim)
    packet["verified"].update(change)
    with pytest.raises(ValueError):
        sr.compare_interrupted_draw(**packet, preview=True)


@pytest.mark.parametrize(
    "part,change",
    [
        ("outcome", dict(group_size=4)),
        ("outcome", dict(rejected=True)),
        ("outcome", dict(status=None)),
        ("outcome", dict(native_reward=0)),
        ("outcome", dict(native_close_completed=None)),
        ("outcome", dict(native_close_reference=None)),
        ("outcome", dict(native_open_invoked=False)),
        ("outcome", dict(uncertain_requests=["pending"])),
        ("outcome", dict(wire_reference={"sha256": "a" * 64})),
        ("wire", dict(uncertain_requests=["pending"])),
        ("close", dict(file_rpc_uid="other")),
        ("close", dict(group_uid="other")),
        ("close", dict(sample_index=True)),
        ("close", dict(policy_snapshot_sha256="e" * 64)),
        ("close", dict(native_close_completed=False)),
        ("close", dict(native_final_grade=0)),
        ("close", dict(unresolved_sessions=["pending"])),
        ("close", dict(native_slot_released=True)),
        ("close", dict(released=True)),
        ("close", dict(rejected=True)),
    ],
)
def test_interrupted_draw_rejects_conflicts_even_with_matching_hashes(part, change):
    packet = interrupted_draw()
    packet[part] = json.dumps({**json.loads(packet[part]), **change}).encode()
    packet["verified"][part + "_sha256"] = sha256(packet[part]).hexdigest()
    if part == "wire":
        draw = json.loads(packet["outcome"])
        draw["wire_reference"]["sha256"] = packet["verified"]["wire_sha256"]
        packet["outcome"] = json.dumps(draw).encode()
        packet["verified"]["outcome_sha256"] = sha256(packet["outcome"]).hexdigest()
    with pytest.raises(ValueError):
        sr.compare_interrupted_draw(**packet, preview=True)


@pytest.mark.parametrize("change", ["ledger", "close", "duplicate", "grade"])
def test_claimed_draw_needs_one_unambiguous_ungraded_close(change):
    packet = interrupted_draw()
    if change == "ledger":
        packet["verified"]["ledger"] = False
    elif change == "close":
        packet["close"] = packet["verified"]["close_sha256"] = None
    else:
        receipt = json.loads(packet["close"])
        if change == "grade":
            del receipt["native_final_grade"]
        raw = json.dumps(receipt).encode()
        if change == "duplicate":
            raw = b'{"native_final_grade":1,' + raw[1:]
        packet["close"] = raw
        packet["verified"]["close_sha256"] = sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        sr.compare_interrupted_draw(**packet, preview=True)


@pytest.mark.parametrize(
    "change", ["close", "deadline", "observed", "model_turns", "generated_tokens"]
)
def test_verified_absence_still_needs_consistent_independent_facts(change):
    packet = interrupted_draw("verified_absent")
    if change == "close":
        packet["close"] = interrupted_draw()["close"]
    elif change in ("deadline", "observed"):
        packet["verified"][change] = 11 if change == "deadline" else 9
    else:
        raw = json.dumps({**json.loads(packet["outcome"]), change: 1}).encode()
        packet["outcome"] = raw
        packet["verified"]["outcome_sha256"] = sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        sr.compare_interrupted_draw(**packet, preview=True)


def closure_example():
    claimed = interrupted_draw()
    absent = interrupted_draw("verified_absent")
    draw = json.loads(absent["outcome"])
    draw.update(episode_id="absent", sample_index=2)
    absent["outcome"] = json.dumps(draw).encode()
    absent["verified"].update(
        episode_id="absent",
        sample_index=2,
        outcome_sha256=sha256(absent["outcome"]).hexdigest(),
    )
    return dict(
        episode_ids=["ordinary", "draw", "absent"],
        closes=[
            dict(episode_id="draw", close_sha256=claimed["verified"]["close_sha256"]),
            dict(episode_id="ordinary", close_sha256="b" * 64),
        ],
        interrupted_ids=["draw", "absent"],
        interruptions=[absent, claimed],
    )


def test_draw_closure_counts_separate_closes_from_draws():
    assert sr.draw_closure_counts(None, None, None, interrupted_ids=None) is None
    inputs = closure_example()
    saved = deepcopy(inputs)
    assert sr.draw_closure_counts(**inputs, preview=True) == dict(
        distinct_draws=3,
        native_closes=2,
        interrupted_ungraded_closes=1,
        verified_unclaimed=1,
    )
    assert inputs == saved
    with pytest.raises(ValueError):
        sr.draw_closure_counts(**inputs, preview=1)


def test_absent_draw_can_have_an_open_record_but_no_close():
    packet = closure_example()["interruptions"][0]
    for ledger in (True, False):
        packet["verified"]["ledger"] = ledger
        assert sr.draw_closure_counts(
            ["absent"], [], [packet], interrupted_ids=["absent"], preview=True
        ) == dict(
            distinct_draws=1,
            native_closes=0,
            interrupted_ungraded_closes=0,
            verified_unclaimed=1,
        )


@pytest.mark.parametrize(
    "change",
    [
        lambda x: x["episode_ids"].append("draw"),
        lambda x: x["episode_ids"].append("missing"),
        lambda x: x["episode_ids"].remove("absent"),
        lambda x: x["interrupted_ids"].append("absent"),
        lambda x: x["interrupted_ids"].remove("draw"),
        lambda x: x["interrupted_ids"].append("ordinary"),
        lambda x: x["interruptions"].pop(0),
        lambda x: x["interruptions"].pop(1),
        lambda x: x["interruptions"].append(x["interruptions"][0]),
        lambda x: x["interruptions"][1].update(preview=False),
        lambda x: x["interruptions"][0]["verified"].pop("worker_claim"),
        lambda x: x["interruptions"][1]["verified"].update(released=True),
        lambda x: x["interruptions"][1].update(close=None),
        lambda x: x["closes"].append(x["closes"][0]),
        lambda x: x["closes"].append(dict(episode_id="absent", close_sha256="a" * 64)),
        lambda x: x["closes"].pop(0),
        lambda x: x["closes"].pop(1),
        lambda x: x["closes"][1].update(episode_id="other"),
        lambda x: x["closes"][0].update(close_sha256="a" * 64),
        lambda x: x["closes"][1].update(close_sha256=x["closes"][0]["close_sha256"]),
        lambda x: x["closes"][1].update(close_sha256="invalid"),
    ],
)
def test_draw_closure_counts_reject_inconsistent_rosters(change):
    inputs = closure_example()
    change(inputs)
    with pytest.raises(ValueError):
        sr.draw_closure_counts(**inputs, preview=True)


def test_draw_closure_counts_reject_reused_position_across_distinct_ids():
    inputs = closure_example()
    packet = inputs["interruptions"][0]
    row = json.loads(packet["outcome"])
    row["sample_index"] = 1
    packet["outcome"] = json.dumps(row).encode()
    packet["verified"].update(
        sample_index=1, outcome_sha256=sha256(packet["outcome"]).hexdigest()
    )
    assert sr.compare_interrupted_draw(**packet, preview=True) == {"consistent": True}
    with pytest.raises(ValueError, match="repeated interruption"):
        sr.draw_closure_counts(**inputs, preview=True)


def test_settlement_preview_keeps_ungraded_draws():
    before, after, options = settlement_example()
    saved = deepcopy((before, after, options))
    assert sr.settlement(None, None, **options) is None
    with pytest.raises(ValueError):
        sr.settlement(before, after, preview=1, **options)
    assert sr.settlement(before, after, preview=True, **options) == dict(
        preserved_events=4,
        finished_groups=2,
        quarantined_groups=1,
        usable_groups=dict(reasoning=1, manipulation=1),
        libero=dict(
            groups=2, successes=1, graded=15, failures=14, ungraded=1, pct=6.667
        ),
        reasoning=dict(
            groups=1, successes=4, graded=8, failures=4, ungraded=0, pct=50.0
        ),
    )
    assert (before, after, options) == saved


@pytest.mark.parametrize(
    "change",
    [
        lambda a: a.update(lineage_id="other"),
        lambda a: a.update(initial_checkpoint_sha256="another"),
        lambda a: a.update(old_episode_gradient_or_rng_state_imported=True),
        lambda a: a.update(unexpected=True),
        lambda a: a.update(groups=dict(reversed(list(a["groups"].items())))),
        lambda a: a["groups"]["other"].update(note="rewritten"),
        lambda a: a["groups"]["one"].update(selected=True),
        lambda a: a["groups"]["one"]["sampling"].update(draw=False),
        lambda a: a["groups"]["one"]["rollout_route"].update(slot="changed"),
        lambda a: a["events"][0].update(extra=True),
        lambda a: a["events"][-1].update(disposition="usable"),
        lambda a: a["events"][-2].update(disposition="excluded"),
        lambda a: a["events"][-1].update(extra=True),
        lambda a: a["events"].pop(),
        lambda a: a["events"].append(dict(event="dispatch", group_uid="next")),
        lambda a: a.update(events=a["events"][:-2] + a["events"][-2:][::-1]),
        lambda a: a["available"].update(manipulation=True),
        lambda a: a["groups"]["one"]["episodes"].pop(),
        lambda a: a["groups"]["one"]["episodes"][0].update(episode_id="other-0"),
        lambda a: a["groups"]["one"]["episodes"][0].update(episode_id="earlier"),
        lambda a: a["groups"]["one"]["episodes"][0].update(
            policy_snapshot_sha256="other"
        ),
        lambda a: a["groups"]["one"]["episodes"][0].update(
            sampled_policy_episode=False
        ),
        lambda a: a["groups"]["one"]["episodes"][0].update(
            uncertain_requests=["another"]
        ),
        lambda a: a["groups"]["one"]["filter"].update(native_successes=7),
        lambda a: a["groups"]["one"]["filter"].update(native_successes=True),
        lambda a: a["groups"]["one"]["filter"].update(group_uid="two"),
        lambda a: a["groups"]["one"]["filter"].update(native_outcomes=[True] + [0] * 7),
        lambda a: a["groups"]["one"].update(native_lane_release_verified=False),
        lambda a: a["groups"]["two"].update(native_lane_release_verified=True),
        lambda a: a["groups"]["two"]["episodes"][-1].update(native_reward=0),
        lambda a: a["groups"]["two"]["episodes"][-1].update(native_open_invoked=False),
        lambda a: a["groups"]["two"]["episodes"][-1].update(
            native_close_completed=False
        ),
        lambda a: a["groups"]["two"]["episodes"][-1].update(uncertain_requests=[]),
        lambda a: a["groups"]["two"]["filter"].update(infrastructure_ok=True),
        lambda a: a["groups"]["two"]["filter"].update(usable=True),
        lambda a: a["groups"]["two"]["filter"].update(native_outcomes=[]),
    ],
)
def test_settlement_rejects_changes(change):
    before, after, options = settlement_example()
    change(after)
    with pytest.raises(ValueError):
        sr.settlement(before, after, preview=True, **options)


@pytest.mark.parametrize(
    "change",
    [
        lambda b, o: b["available"].update(manipulation=1),
        lambda b, o: o.update(prior_ids_sha256="different"),
        lambda b, o: o["rejection"].update(group_uid="other"),
        lambda b, o: o["rejection"].update(episode_id="two-0"),
        lambda b, o: o["rejection"].update(sample_index=0),
        lambda b, o: o["rejection"].update(filter_disposition="usable"),
        lambda b, o: o["rejection"].update(uncertain_requests=["another"]),
    ],
)
def test_settlement_checks_independent_inputs(change):
    before, after, options = settlement_example()
    change(before, options)
    with pytest.raises(ValueError):
        sr.settlement(before, after, preview=True, **options)


def sibling_example():
    """Three separately attested losses beside one disputed draw."""
    before, after, options = settlement_example()
    rows = after["groups"]["two"]["episodes"]
    closures = []
    for draw in rows:
        digest = sha256(draw["episode_id"].encode()).hexdigest()
        draw["native_close_reference"] = dict(sha256=digest)
        if draw["sample_index"] in (1, 3, 5):
            draw.update(status="infrastructure_error", native_reward=None)
            closures.append(
                dict(
                    close_sha256=digest,
                    sample_index=draw["sample_index"],
                    episode_id=draw["episode_id"],
                    group_uid="two",
                    config_id=draw["config_id"],
                    policy_snapshot_sha256="policy",
                    rejected_episode_id="two-7",
                    native_close_completed=True,
                    native_slot_released=True,
                    native_final_grade=None,
                    unresolved_sessions=[],
                    uncertain_requests=[],
                )
            )
    rows[0]["native_reward"] = 1
    options["sibling_closures"] = closures
    return before, after, options


def test_sibling_losses_require_explicit_proof_and_keep_group_ineligible():
    before, after, options = sibling_example()
    closures = options.pop("sibling_closures")
    with pytest.raises(ValueError):
        sr.settlement(before, after, preview=True, **options)
    options["sibling_closures"] = closures[::-1]
    saved = deepcopy((before, after, options))
    assert sr.settlement(before, after, **options) is None
    result = sr.settlement(before, after, preview=True, **options)
    assert result["libero"] == dict(
        groups=2, successes=2, graded=12, failures=10, ungraded=4, pct=16.667
    )
    assert result["usable_groups"] == dict(reasoning=1, manipulation=1)
    assert result["quarantined_groups"] == 1
    assert (before, after, options) == saved


@pytest.mark.parametrize(
    ("key", "conflict"),
    [
        ("close_sha256", "f" * 64),
        ("sample_index", True),
        ("episode_id", "two-7"),
        ("group_uid", "other"),
        ("config_id", "wrong"),
        ("policy_snapshot_sha256", "earlier"),
        ("rejected_episode_id", "two-0"),
        ("native_close_completed", 1),
        ("native_slot_released", False),
        ("native_final_grade", 0),
        ("unresolved_sessions", ["open"]),
        ("uncertain_requests", ["another"]),
    ],
)
def test_sibling_proof_rejects_missing_or_conflicting_fields(key, conflict):
    before, after, options = sibling_example()
    proof = options["sibling_closures"][0]
    proof.pop(key)
    with pytest.raises(ValueError):
        sr.settlement(before, after, preview=True, **options)
    proof[key] = conflict
    with pytest.raises(ValueError):
        sr.settlement(before, after, preview=True, **options)


@pytest.mark.parametrize(
    "change",
    [
        lambda proofs, rows: proofs.pop(),
        lambda proofs, rows: proofs.append(proofs[0]),
        lambda proofs, rows: proofs.__setitem__(1, proofs[0]),
        lambda proofs, rows: proofs[0].update(close_sha256=proofs[1]["close_sha256"]),
        lambda proofs, rows: rows[1].pop("native_close_reference"),
        lambda proofs, rows: rows[7].update(
            native_close_reference=rows[1]["native_close_reference"]
        ),
        lambda proofs, rows: rows[1].update(native_close_completed=False),
        lambda proofs, rows: rows[1].update(native_reward=0),
        lambda proofs, rows: rows[1].update(uncertain_requests=["second"]),
        lambda proofs, rows: rows[1].update(status="native_complete", native_reward=1),
        lambda proofs, rows: rows[2].update(
            status="infrastructure_error", native_reward=None
        ),
        lambda proofs, rows: rows[7].update(uncertain_requests=[]),
        lambda proofs, rows: rows[7].update(status="native_complete", native_reward=1),
    ],
)
def test_sibling_proof_cannot_replace_or_reuse_a_draw(change):
    before, after, options = sibling_example()
    change(options["sibling_closures"], after["groups"]["two"]["episodes"])
    with pytest.raises(ValueError):
        sr.settlement(before, after, preview=True, **options)


@pytest.mark.parametrize(
    "change",
    [
        lambda g: g.update(selected=True),
        lambda g: g.update(native_lane_release_verified=True),
        lambda g: g["filter"].update(infrastructure_ok=True),
        lambda g: g["filter"].update(usable=True),
        lambda g: g["filter"].update(native_outcomes=[1, 0, 0, 0]),
    ],
)
def test_sibling_proof_never_admits_the_group(change):
    before, after, options = sibling_example()
    change(after["groups"]["two"])
    with pytest.raises(ValueError):
        sr.settlement(before, after, preview=True, **options)


def continuation_example(example=sibling_example):
    before, settled, options = example()
    current = deepcopy(settled)
    current["random_state"] = "advanced"
    issued, verified = [], []
    for uid in ("fresh", "later"):
        group = deepcopy(settled["groups"]["one"])
        group.update(
            group_uid=uid,
            routing_dispatch_ordinal=len(current["groups"]),
            dispatch_index=len(current["events"]),
            sampling=dict(old_episodes_reused=False),
            serving_registry_reference="registry",
            rollout_route=dict(
                group_uid=uid,
                slot="retained",
                policy_snapshot_sha256="policy",
                serving_registry_reference="registry",
            ),
        )
        current["groups"][uid] = group
        current["events"].append(dict(event="dispatch", group_uid=uid))
        assigned = deepcopy(group)
        assigned["status"] = "inflight"
        for key in ("episodes", "filter", "native_lane_release_verified"):
            assigned.pop(key)
        issued.append(assigned)
        group["filter"]["group_uid"] = uid
        for row in group["episodes"]:
            row.update(group_uid=uid, episode_id=f"{uid}-{row['sample_index']}")
        if uid == "later":
            group["episodes"][-1].update(
                status="infrastructure_error", native_reward=None
            )
            group["filter"].update(
                disposition="excluded",
                usable=False,
                infrastructure_ok=False,
                native_outcomes=None,
                native_successes=None,
            )

    for uid in ("later", "fresh"):
        group = current["groups"][uid]
        verified.append(deepcopy(group))
        current["events"].append(
            dict(
                event="finish",
                group_uid=uid,
                disposition=group["filter"]["disposition"],
            )
        )
    current["available"]["manipulation"] += 1
    return (before, settled, current), dict(options, issued=issued, verified=verified)


@pytest.mark.parametrize("example", [settlement_example, sibling_example])
def test_continued_groups_count_only_new_draws_before_selection(example):
    states, options = continuation_example(example)
    saved = deepcopy((states, options))
    assert sr.continued_groups(None, None, None, **options) is None
    with pytest.raises(ValueError):
        sr.continued_groups(*states, preview=1, **options)
    assert sr.continued_groups(*states, preview=True, **options) == dict(
        preserved_groups=3,
        usable_groups=1,
        libero=dict(
            groups=2, successes=2, graded=15, failures=13, ungraded=1, pct=13.333
        ),
    )
    assert (states, options) == saved


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.update(policy_snapshot_sha256="other"),
        lambda s: s.update(initial_checkpoint_sha256="other"),
        lambda s: s.update(lineage_id="foreign"),
        lambda s: s.update(old_episode_gradient_or_rng_state_imported=True),
        lambda s: s.update(groups=dict(reversed(list(s["groups"].items())))),
        lambda s: s["groups"].pop("two"),
        lambda s: s["groups"]["two"].update(selected=True),
        lambda s: s["groups"]["two"].update(native_lane_release_verified=True),
        lambda s: s["groups"]["two"]["episodes"][7].update(uncertain_requests=[]),
        lambda s: s["groups"]["one"]["sampling"].update(draw=False),
        lambda s: s["events"][0].update(extra=True),
        lambda s: s["events"].pop(),
        lambda s: s["events"][-2].update(group_uid="fresh"),
        lambda s: s["events"][-1].update(disposition="excluded"),
        lambda s: s["available"].update(reasoning=2),
        lambda s: s["available"].update(manipulation=1),
    ],
)
def test_continued_groups_require_intact_history_and_closed_events(change):
    states, options = continuation_example()
    change(states[-1])
    with pytest.raises(ValueError):
        sr.continued_groups(*states, preview=True, **options)


@pytest.mark.parametrize("key", ["issued", "verified"])
@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows.clear(),
        lambda rows: rows.pop(),
        lambda rows: rows.append(rows[0]),
        lambda rows: rows.__setitem__(1, rows[0]),
        lambda rows: rows[0].update(group_uid="two"),
        lambda rows: rows[0]["rollout_route"].update(slot="other"),
        lambda rows: rows[0]["sampling"].update(rewritten=True),
    ],
)
def test_continued_groups_match_both_independent_records(key, change):
    states, options = continuation_example()
    change(options[key])
    with pytest.raises(ValueError):
        sr.continued_groups(*states, preview=True, **options)


@pytest.mark.parametrize(
    "change",
    [
        lambda g: g.update(suite=sr.REASON, family="reasoning"),
        lambda g: g.update(selected=True),
        lambda g: g.update(policy_snapshot_sha256="earlier"),
        lambda g: g.update(routing_dispatch_ordinal=2),
        lambda g: g.update(group_size=7),
        lambda g: g["sampling"].update(old_episodes_reused=True),
        lambda g: g["rollout_route"].update(slot="example"),
        lambda g: g["rollout_route"].update(group_uid="two"),
        lambda g: g["rollout_route"].update(serving_registry_reference="other"),
    ],
)
def test_continued_groups_reject_ineligible_assignments_even_if_records_agree(change):
    states, options = continuation_example()
    for row in (
        states[-1]["groups"]["fresh"],
        options["issued"][0],
        options["verified"][1],
    ):
        change(row)
    with pytest.raises(ValueError):
        sr.continued_groups(*states, preview=True, **options)


@pytest.mark.parametrize(
    "change",
    [
        lambda g: g.update(native_lane_release_verified=False),
        lambda g: g["episodes"].pop(),
        lambda g: g["episodes"][0].update(episode_id="earlier"),
        lambda g: g["episodes"][0].update(episode_id="one-0"),
        lambda g: g["episodes"][0].update(episode_id="two-7"),
        lambda g: g["episodes"][0].update(episode_id="fresh-1"),
        lambda g: g["episodes"][0].update(episode_id="later-0"),
        lambda g: g["episodes"][0].update(uncertain_requests=["pending"]),
        lambda g: g["episodes"][0].update(native_close_completed=False),
        lambda g: g["episodes"][0].update(native_reward=0),
    ],
)
def test_continued_groups_reject_missing_or_reused_draws_even_if_verified(change):
    states, options = continuation_example()
    change(states[-1]["groups"]["fresh"])
    change(options["verified"][1])
    with pytest.raises(ValueError):
        sr.continued_groups(*states, preview=True, **options)


def test_continued_groups_recheck_settlement_and_earlier_roster():
    states, options = continuation_example()
    for bad in (dict(sibling_closures=[]), dict(prior_ids_sha256="other")):
        with pytest.raises(ValueError):
            sr.continued_groups(*states, preview=True, **dict(options, **bad))
    with pytest.raises(ValueError):
        sr.continued_groups(
            *states[:2],
            states[1],
            preview=True,
            **dict(options, issued=[], verified=[]),
        )
