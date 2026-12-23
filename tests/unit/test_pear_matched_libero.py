"""Fixed-panel lineage and aggregate-level matched-pair checks."""

import base64
import gzip
import json
from hashlib import sha256

import pytest

from reproductions.leact.tracking import pear_fixed_evaluation as fixed
from reproductions.leact.tracking import pear_matched_libero as m


def panel(monkeypatch):
    members = [
        dict(
            config_id=str(i),
            task=f"task{i % 30}",
            suite=fixed.SUITES[i % 3],
            scene_sha256=str(i),
            seed_namespace=f"fixed/{i}",
        )
        for i in range(297)
    ]
    doc = dict(
        schema="pear.fixed.libero.v1",
        training_data=False,
        one_sample_per_reset=True,
        ungraded_as_failures=False,
        provisional_coverage_only_until_complete=True,
        members=members,
        excluded_prior_dispatches=["a", "b", "c"],
        reserved_from_training=[str(i) for i in range(297)] + ["a", "b", "c"],
        seed_namespace="fixed",
    )
    raw = json.dumps(doc).encode()
    monkeypatch.setattr(fixed, "SPLIT", sha256(raw).hexdigest())
    return raw


def test_exact_paired_comparison(monkeypatch):
    raw = panel(monkeypatch)
    a = {str(i): int(i < 2) for i in range(297)}
    b = {str(i): int(i < 7) for i in range(297)}
    result = m.paired(raw, a, b)
    assert result["retained"] == 2 and result["gained"] == 5 and not result["lost"]
    assert result["discordant"] == 5 and result["two_sided_p"] == pytest.approx(0.0625)
    assert m.paired(raw, b, a)["delta_pp"] == -result["delta_pp"]
    assert m.paired(raw, a, a)["two_sided_p"] == 1


@pytest.mark.parametrize("bad", [None, True, -1, 2])
def test_incomplete_or_wrong_panel(monkeypatch, bad):
    raw = panel(monkeypatch)
    a = {str(i): 0 for i in range(297)}
    with pytest.raises(ValueError):
        m.paired(raw, a, {**a, "1": bad})
    with pytest.raises(ValueError):
        m.paired(raw + b" ", a, a)
    b = a.copy()
    del b["1"]
    with pytest.raises(ValueError):
        m.paired(raw, a, b)


def chain(change=None):
    prev = dict(step=7, checkpoint={"sha256": "cp7"}, policy_sha256="policy7")
    context = dict(
        incoming_step=7,
        lineage_id="example",
        checkpoint_reference=prev["checkpoint"],
        policy_reference={"sha256": "policy7"},
    )
    checkpoints = {}
    source = []
    for n in range(8, 15):
        records = {}

        def put(name, value):
            if change and n == 12:
                change(name, value)
            raw = json.dumps(value, sort_keys=True).encode()
            ref = dict(
                sha256=sha256(raw).hexdigest(), uri=f"cp{n}/{name}", bytes=len(raw)
            )
            records[name] = dict(
                reference=ref, gzip=base64.b64encode(gzip.compress(raw)).decode()
            )
            return ref

        cp = put(
            "checkpoint",
            dict(
                logical_step=n,
                qualification_only=False,
                optimizer_calls=1,
                incoming_checkpoint_reference=dict(sha256=str(n - 1), bytes=64),
                unmerged_checkpoint_reference=dict(sha256=str(n), bytes=64),
            ),
        )
        checkpoints[str(n)] = cp["sha256"]
        shared = dict(
            checkpoint_reference=cp,
            served_model="test",
            inference_fingerprint_sha256="fingerprint",
            inference_bundle_reference={"sha256": "bundle"},
            qualification_only=False,
        )
        policy = put(
            "policy",
            dict(
                **shared,
                logical_step=n,
                model="test",
                model_revision="test",
                lineage_id="example",
                previous_policy_reference=context["policy_reference"],
                episode_recipe_reference="recipe",
            ),
        )
        ack = put(
            "ACK",
            dict(
                **shared,
                policy_reference=policy,
                adapter_step=n,
                previous_policy_snapshot_sha256=context["policy_reference"]["sha256"],
                policy_snapshot_sha256=policy["sha256"],
            ),
        )
        commit = dict(
            checkpoint_reference=cp,
            context=context,
            logical_step=n,
            stage="commit",
            passed=True,
            optimizer_calls=1,
            complete_unmerged_checkpoint_verified=True,
        )
        serving = dict(
            checkpoint_reference=cp,
            context=context,
            policy_reference=policy,
            stage="serving",
            passed=True,
            exact_ACK_verified=True,
            ACK_reference=ack,
        )
        entry = dict(
            context=context,
            commit=put("commit", commit),
            serving=put("serving", serving),
        )
        context = dict(
            incoming_step=n,
            lineage_id="example",
            checkpoint_reference=cp,
            policy_reference=policy,
        )
        put(
            "durable",
            dict(
                context=context,
                actual_Adam=n,
                completed_updates=n - 7,
                previous_update_id=str(n - 1),
                new_update_id=str(n),
                parent_ACK_reference=ack,
                checkpoint_reference=cp,
                serving_policy_reference=policy,
                serving_artifact_reference=entry["serving"],
                observed=n,
            ),
        )
        journal = dict(context=context, completed_updates={str(n - 1): entry})
        source.append(
            dict(
                records=records,
                observation=dict(
                    commit=commit,
                    serving=serving,
                    readback=dict(read_only=True, errors=[], journal=journal),
                ),
            )
        )
    return dict(
        previous=prev,
        items=source,
        lineage="example",
        model="test",
        revision="test",
        recipe_reference="recipe",
        checkpoints=checkpoints,
    )


def test_all_five_releases_require_complete_chain():
    result = m.matched_chain(**chain())
    assert result == [
        dict(checkpoint=n, completed_updates=n - 7) for n in range(10, 15)
    ]
    assert "sha256" not in json.dumps(result)


@pytest.mark.parametrize(
    "doc,key,value",
    [
        ("policy", "episode_recipe_reference", "new"),
        ("durable", "new_update_id", "different"),
        ("checkpoint", "optimizer_calls", 2),
        ("serving", "exact_ACK_verified", False),
        ("ACK", "inference_fingerprint_sha256", "other"),
    ],
)
def test_wrong_ancestry_or_qualification(doc, key, value):
    packet = chain(
        lambda kind, data: data.update({key: value}) if kind == doc else None
    )
    with pytest.raises(ValueError):
        m.matched_chain(**packet)
