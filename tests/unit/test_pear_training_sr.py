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
