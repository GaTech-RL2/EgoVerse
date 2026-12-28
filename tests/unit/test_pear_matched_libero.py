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


def export_packet(step=14, *, changes=None):
    def encode(value):
        return json.dumps(value, sort_keys=True).encode()

    def digest(content):
        return sha256(content).hexdigest()

    records = {}

    def put(name, **value):
        raw = encode({**value, **(changes or {}).get(name, {})})
        ref = dict(uri=name, bytes=len(raw), sha256=digest(raw))
        records[name] = dict(
            reference=ref, gzip=base64.b64encode(gzip.compress(raw)).decode()
        )
        return ref

    # Source bytes are for integrity checks only. Even the entry must never be imported.
    sources = {f"member_{i}.py": str(i).encode() for i in range(9)}
    sources[f"prepare_cp{step}.py"] = b"raise RuntimeError('unexpected execution')"
    members = encode({k: digest(v) for k, v in sources.items()})
    config = encode(dict(members=digest(members)))
    fingerprint = digest(b"test")
    cp = {"sha256": digest(b"checkpoint"), "bytes": 10, "uri": "candidate"}
    bundle = put(
        "bundle",
        logical_step=step,
        source_checkpoint_reference=cp,
        inference_fingerprint_sha256=fingerprint,
        qualification_only=False,
        merge_performed=False,
        dtype_cast_performed=False,
        optimizer_moments_exported=False,
        tensor_count=1160,
        total_elements=7_551_303_680,
    )
    common = dict(
        checkpoint_reference=cp,
        inference_fingerprint_sha256=fingerprint,
        inference_bundle_reference=bundle,
    )
    proposal = put(
        "proposal",
        **common,
        logical_step=step,
        served_model="example",
        episodes_per_optimizer_update=512,
        server_context_tokens=256000,
        sampler_top_k=128,
        qualification_only=False,
        execution_enabled=False,
        ACK_emitted=False,
    )
    export = put(
        "export",
        **common,
        model_step=step,
        config=digest(config),
        proposal_reference=proposal,
        inverse=dict(named=1160, lossless_FP32=True),
        expert=dict(full_factors=1160),
        model_calls=0,
        optimizer_calls=0,
        policy_published=False,
        serving_ACK=False,
        training_enabled=False,
        server_started=False,
    )
    return dict(
        released=dict(
            step=step,
            scope="GSPO",
            fingerprint=fingerprint,
            inference_bundle=bundle,
            checkpoint=cp,
            served_id="example",
        ),
        records=records,
        export_reference=export,
        config_sha256=digest(config),
        config=config,
        members=members,
        sources=sources,
    )


@pytest.mark.parametrize("step", range(10, 15))
def test_export_projection_only(step):
    assert m.export_metadata(**export_packet(step)) == dict(
        checkpoint=step,
        source_files=10,
        named_factors=1160,
    )


@pytest.mark.parametrize(
    "kind,key,value",
    [
        ("export", "model_step", 13),
        ("export", "inverse", dict(named=1160, lossless_FP32=False)),
        ("export", "expert", dict(full_factors=380)),
        ("export", "config", "unrelated"),
        ("export", "training_enabled", True),
        ("export", "optimizer_calls", 1),
        ("export", "serving_ACK", True),
        ("bundle", "total_elements", 1),
        ("bundle", "source_checkpoint_reference", {}),
        ("bundle", "optimizer_moments_exported", True),
        ("bundle", "dtype_cast_performed", True),
        ("bundle", "merge_performed", True),
        ("bundle", "qualification_only", True),
        ("proposal", "inference_fingerprint_sha256", "0" * 64),
        ("proposal", "inference_bundle_reference", {}),
        ("proposal", "served_model", "other"),
        ("proposal", "sampler_top_k", 64),
        ("proposal", "execution_enabled", True),
    ],
)
def test_unqualified_exports_rejected_even_if_resealed(kind, key, value):
    with pytest.raises(ValueError):
        m.export_metadata(**export_packet(changes={kind: {key: value}}))


@pytest.mark.parametrize(
    "kind",
    [
        "config",
        "members",
        "source",
        "extra",
        "missing",
        "pin",
        "export",
        "bundle",
        "proposal",
    ],
)
def test_export_inputs_remain_bound(kind):
    packet = export_packet()
    if kind in ("config", "members"):
        packet[kind] += b" "
    elif kind == "source":
        packet["sources"]["prepare_cp14.py"] += b" "
    elif kind == "extra":
        packet["sources"]["unlisted.py"] = b""
    elif kind == "missing":
        del packet["sources"]["member_0.py"]
    elif kind == "pin":
        packet["export_reference"] = {**packet["export_reference"], "uri": "different"}
    else:
        packet["records"][kind]["gzip"] = base64.b64encode(
            gzip.compress(b"{}")
        ).decode()
    with pytest.raises(ValueError):
        m.export_metadata(**packet)


def inventory_packet(*, edit=None):
    """Two synthetic weights with different partitions, no model or file access."""

    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()

    def reference(label, raw):
        return dict(uri=label, bytes=len(raw), sha256=sha256(raw).hexdigest())

    checkpoint = reference("candidate", b"example")
    weights = reference("original", b"original")
    files = [
        dict(name=name + ".safetensors", regular=True, bytes=size)
        for name, size in (("first", 28), ("second", 32), ("third", 40))
    ]

    def part(i, offset, length):
        entry = files[i]
        return dict(
            file=entry["name"], bytes=entry["bytes"], offset=offset, elements=length
        )

    identity = dict(
        logical_step=17,
        model_revision="example",
        source_checkpoint_reference=checkpoint.copy(),
        unmerged_checkpoint_reference=weights.copy(),
        base_checkpoint_manifest_reference=reference("base", b"base"),
        context={"note": "fixture"},
        parameter_order=["right", "left"],
        weights={
            "left": dict(dtype="float32", parts=[part(0, 0, 3), part(1, 3, 4)]),
            "right": dict(dtype="float32", parts=[part(2, 0, 5)]),
        },
    )

    def edited(stage, value):
        if edit:
            edit(stage, value)
        return value

    fingerprint = sha256(encode(edited("identity", identity))).hexdigest()
    details = dict(
        **identity,
        tensor_count=2,
        total_elements=12,
        raw_FP32_weight_bytes=48,
        merge_performed=False,
        dtype_cast_performed=False,
        qualification_only=False,
        optimizer_moments_exported=False,
        inference_fingerprint_sha256=fingerprint,
    )
    manifest = encode(edited("manifest", details))
    ref = reference("bundle", manifest)
    record = dict(
        logical_step=17,
        adapter_step=17,
        model_revision="example",
        qualification_only=False,
        checkpoint_reference=checkpoint.copy(),
        inference_bundle_reference=ref.copy(),
        inference_fingerprint_sha256=fingerprint,
        weights_fingerprint_sha256=fingerprint,
    )
    policy = encode(edited("policy", record))
    owner = dict(
        checkpoint_reference=checkpoint.copy(), inference_fingerprint_sha256=fingerprint
    )
    marker = encode(edited("marker", owner))
    files.extend(
        [
            dict(name="marker", regular=True, bytes=len(marker)),
            dict(name="manifest", regular=True, bytes=len(manifest)),
        ]
    )
    return dict(
        released=dict(
            step=17,
            checkpoint=checkpoint,
            weights=weights,
            scope="GSPO",
            fingerprint=fingerprint,
            policy_sha256=sha256(policy).hexdigest(),
            inference_bundle=ref,
        ),
        expected=dict(
            tensor_count=2,
            total_elements=12,
            part_count=3,
            marker_sha256=sha256(marker).hexdigest(),
        ),
        policy=policy,
        manifest=manifest,
        marker=marker,
        readback=manifest,
        files=files,
    )


def test_export_inventory_requires_opt_in_and_returns_only_counts():
    p = inventory_packet()
    assert m.compare_export_inventory(**dict(p, released=None)) is None
    with pytest.raises(ValueError, match="literal preview"):
        m.compare_export_inventory(**p, preview=1)
    p["files"].reverse()
    snapshot = repr(p)
    assert m.compare_export_inventory(**p, preview=True) == dict(
        checkpoint=17, files=5, bytes=sum(f["bytes"] for f in p["files"])
    )
    assert repr(p) == snapshot


@pytest.mark.parametrize("field", ["manifest", "policy", "marker", "readback"])
def test_export_inventory_requires_original_bytes(field):
    p = inventory_packet()
    p[field] += b" "
    with pytest.raises(
        ValueError, match="changed export metadata|export does not match release"
    ):
        m.compare_export_inventory(**p, preview=True)


@pytest.mark.parametrize(
    "where,field,bad",
    [
        ("identity", "logical_step", 16),
        ("identity", "source_checkpoint_reference", {}),
        ("identity", "unmerged_checkpoint_reference", {}),
        ("identity", "parameter_order", ["right", "right"]),
        ("identity", "parameter_order", ["left", "absent"]),
        ("identity", "weights", {}),
        ("manifest", "context", {"note": "different"}),
        ("manifest", "parameter_order", ["left", "right"]),
        ("manifest", "base_checkpoint_manifest_reference", {}),
        ("manifest", "inference_fingerprint_sha256", "different"),
        ("manifest", "total_elements", 12.0),
        ("manifest", "raw_FP32_weight_bytes", 24),
        ("manifest", "tensor_count", 1),
        ("manifest", "merge_performed", True),
        ("manifest", "dtype_cast_performed", True),
        ("manifest", "qualification_only", 0),
        ("manifest", "optimizer_moments_exported", True),
        ("policy", "adapter_step", 16),
        ("policy", "logical_step", 17.0),
        ("policy", "model_revision", "other"),
        ("policy", "checkpoint_reference", {}),
        ("policy", "inference_bundle_reference", {}),
        ("policy", "weights_fingerprint_sha256", "different"),
        ("policy", "inference_fingerprint_sha256", "different"),
        ("policy", "qualification_only", True),
        ("marker", "checkpoint_reference", {}),
        ("marker", "inference_fingerprint_sha256", "different"),
        ("marker", "extra", True),
    ],
)
def test_export_inventory_rejects_resealed_claims(where, field, bad):
    def edit(stage, data):
        if where == stage:
            data[field] = bad

    with pytest.raises(ValueError):
        m.compare_export_inventory(**inventory_packet(edit=edit), preview=True)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("offset", 2),
        ("offset", 4),
        ("offset", 3.0),
        ("elements", True),
        ("elements", 0),
        ("elements", 3),
        ("elements", 2**24 + 1),
        ("file", "first.safetensors"),
        ("file", "../second.safetensors"),
        ("file", "nested/second.safetensors"),
        ("file", "marker"),
        ("bytes", 15),
        ("bytes", 100_000_000),
        ("bytes", 32.0),
    ],
)
def test_export_inventory_checks_resealed_part_spans(field, bad):
    def edit(stage, data):
        if stage == "identity":
            data["weights"]["left"]["parts"][1][field] = bad

    with pytest.raises(ValueError):
        m.compare_export_inventory(**inventory_packet(edit=edit), preview=True)


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "extra",
        "duplicate",
        "linked",
        "nonboolean",
        "truncated",
        "size",
        "metadata",
        "unknown",
    ],
)
def test_export_inventory_needs_independent_file_observations(bad):
    p = inventory_packet()
    files = p["files"]
    if bad == "missing":
        files.pop()
    elif bad == "extra":
        files.append(dict(name="unexpected", regular=True, bytes=1))
    elif bad == "duplicate":
        files[-1] = files[0]
    elif bad == "metadata":
        files[-1]["bytes"] -= 1
    elif bad == "unknown":
        files[0]["name"] = "other.safetensors"
    elif bad in ("linked", "nonboolean"):
        files[0]["regular"] = False if bad == "linked" else 1
    else:
        files[0]["bytes"] = 27 if bad == "truncated" else 28.0
    with pytest.raises(ValueError):
        m.compare_export_inventory(**p, preview=True)


@pytest.mark.parametrize(
    "key", ["tensor_count", "part_count", "total_elements", "marker_sha256"]
)
def test_export_inventory_requires_independent_pins(key):
    p = inventory_packet()
    p["expected"][key] = 1
    with pytest.raises(ValueError):
        m.compare_export_inventory(**p, preview=True)


@pytest.mark.parametrize(
    "extra", [b'"other":NaN,', b'"other":1e999,', b'"logical_step":17,']
)
def test_export_inventory_requires_unambiguous_finite_json(extra):
    p = inventory_packet()
    p["policy"] = b"{" + extra + p["policy"][1:]
    p["released"]["policy_sha256"] = sha256(p["policy"]).hexdigest()
    with pytest.raises(ValueError):
        m.compare_export_inventory(**p, preview=True)


@pytest.mark.parametrize("change", ["dtype", "empty", "linked", "size_type"])
def test_export_inventory_checks_resealed_weight_and_owner_records(change):
    def edit(stage, data):
        if stage == "identity":
            item = data["weights"]["left"]
            if change == "dtype":
                item["dtype"] = "float16"
            if change == "empty":
                item["parts"] = []
            if change == "linked":
                data["unmerged_checkpoint_reference"]["sha256"] = "a" * 64
        if stage == "marker" and change == "size_type":
            ref = data["checkpoint_reference"]
            ref["bytes"] = float(ref["bytes"])

    with pytest.raises(ValueError, match="FP32|weights|reference"):
        m.compare_export_inventory(**inventory_packet(edit=edit), preview=True)


@pytest.mark.parametrize(
    "key",
    [
        "checkpoint",
        "fingerprint",
        "step",
        "scope",
        "policy_sha256",
        "inference_bundle",
        "weights",
    ],
)
def test_export_inventory_requires_verified_release_fields(key):
    p = inventory_packet()
    del p["released"][key]
    with pytest.raises(ValueError, match="missing or invalid"):
        m.compare_export_inventory(**p, preview=True)
