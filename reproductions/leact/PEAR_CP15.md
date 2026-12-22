# PEAR CP14 and CP15 offline checks

The code here preserves the complete-episode objective, packing, rollout experiments and checkpoint reporting used in the CP14 to CP15 transition. All entry points operate on caller-supplied inputs. They do not contact workers, start a job, change a sampler, restore a model, or step an optimizer.

The companion gr00t-vlm commit `79ef8d05e1d75639d10b02b1c1a79e6379dc34a8` contains the opt-in learner and collector source transforms under `groot/vlm/projects/embodied_agent/rl/pear_qwen4/cp15`. Neither repository needs the other to run its synthetic tests.

## Training

Use `cluster.efe_pear_gspo_sequence.world32_loss` for this recipe. Pass one complete, untruncated episode with current full-vocabulary log probabilities for the chosen tokens and original top-128 entries, frozen rollout log probabilities, and its group-normalized advantage. The low and high clipping widths are 0.015 and 0.0004. The helper compensates once for mean gradient reduction across 32 ranks. All 16 batches contribute to a single mean over 512 episodes and one planned AdamW update. Token counts are for accounting. The lower-level `gspo_sequence_loss` also supports other reductions and retains its separate candidate defaults.

Use `original_head` to check publisher receipts and generated spans against the expected policy and model revision. The producer remains responsible for comparing the underlying sampled responses. Use `metadata` to check the full-history flags and normalized advantage against the original eight native outcomes.

`cluster.efe_pear_gspo_packing.packing(lengths)` returns a permutation of all 512 input ordinals. Each consecutive 32 entries form a synchronous batch on four eight-rank hosts. The fallback rebalances host charges and accepts a clustered order only if it improves total synchronized lengths without increasing individual batch maxima or the peak host charge. The 1,152 GiB planning bound needs separate physical memory verification before use.

## Rollout experiments

`cluster.efe_pear_rollout_replay.replay` takes ordered LIBERO group dictionaries with a group UID, dispatch ordinal, logical route slot, eight indexed draw durations in seconds and a Boolean usability verdict. Use `primary`, `peer1`, `peer2`, and `peer3` as logical slots. Pass the frozen prefix using `prior_groups`, `prior_usable`, and `first_ordinal`. The replay waits for all eight releases before consulting the verdict. It limits outstanding groups to 16, draws per host to 16 and draws per replica to four. Elapsed seconds are a model of the supplied trace.

`authorize_mirror` defaults to disabled. An explicit experiment checks the next assignment against a separately supplied `Scope`, the owner and a simultaneous local release ledger. A successful result is the string `simulate`. It supplies no dispatch authority.

## Read-only report

From the repository root, pass a JSON object with one or more of the following sections. The keys match the validator arguments. The synthetic fixtures in `tests/unit/test_pear_snapshot.py` show each input shape.

| Section | Required inputs |
| --- | --- |
| `ledger` | The observed `row`, trusted `parent`, `bindings`, `owner`, expected update `step`, and independent observation time `now` in Unix seconds. An optional `previous` observation checks monotonicity within one attempt. |
| `sampled` | The raw successor collection `state`, expected `lineage`, sampled checkpoint `step`, and digests `checkpoint`, `policy`, `prior_policy`. |
| `history` | Earlier `sampled` records in increasing order. Supply a continuous chain from the same lineage, with the current record in `sampled` if present. |
| `evaluations` | A list of fixed LIBERO result records with `row`, `step`, `policy` and `parallel`. Supply the original digest-matched split file with `--fixed-split`. |

```sh
python -m reproductions.leact.tracking.pear_snapshot packet.json > snapshot.html
python -m reproductions.leact.tracking.pear_snapshot packet.json --fixed-split fixed-297.json --json > metrics.json
```

The report checks the supplied metadata against its expected bindings. Keep those trusted bindings independent of the observations. The report does not look up deployment identities or fetch referenced files. Only aggregate counts and metrics appear in the output. An observation represents its recorded time. A missing section means evidence was unavailable.

Each durable batch ACK credits 32 backwards. The report keeps the optimizer return, checkpoint, serving ACK and durable advance separate. Sampled rewards count closed native draws. Usable groups require both binary outcomes, with a final selection of 56 LIBERO and eight reasoning groups. Fixed evaluation has its own table and never contributes training credit. Its mean over 30 tasks requires all 297 grades. Ungraded resets remain visible.

### Checkpoint trends and held-out groups

Open `snapshot.html#cp7-trends` for the training and evaluation series. The raw training rate uses every graded LIBERO draw. The equal-task line appears only after all 30 canonical tasks have grades. The CSV includes usable groups per million generated tokens when every closed LIBERO draw has a known cost. Usable groups per hour uses the interval after the first recorded observation and requires observation times for all groups.

Open `snapshot.html#cp7-heldout` for the separate held-out report. Its tables compare the three suites and all 30 tasks on the same fixed split. Percentage-point differences require full coverage for the task or suite on both checkpoints. The CSV contains one row per checkpoint and task, with provisional coverage flagged. Unknown task-level error counts stay blank when the evaluator retains only its last three errors. The snapshot contains no embedded live results.

## Collection and evaluation automation

`tracking.pear_checkpoint_ingestion` contains the reusable decision and validation functions. It has no network, scheduler or launch dependency.

* `collected_state` decodes a pinned, size-limited capture. `check_reservations` checks the fixed split against the caller's trusted catalogue and inherited sampler history. All 300 reserved resets and their scene aliases remain excluded, including the three earlier dispatches outside the evaluation.
* `publication_counts` verifies the collection owner, freshness and exact selection witness. File counts measure publication activity. `published` checks the completed 56 plus 8 cohort against the original receipt and rejects reuse of the prior cohort.
* `release` checks the commit, serving record, ACK, policy, checkpoint and durable observation against the journal and previous checkpoint. Its return value retains private references for chaining. Keep it outside the report.
* `next_case` selects one unissued DeepSWE case from a supplied checkpoint queue, model availability, ordered task roster, attempt ledger and holds. It blocks on running or unresolved work. It does not dispatch or modify the queue.

## CPU tests

```sh
python -m pytest -q tests/unit/test_pear_gspo_sequence.py tests/unit/test_pear_rollout_replay.py tests/unit/test_pear_snapshot.py tests/unit/test_pear_checkpoint_ingestion.py
```

The tests use synthetic tensors and metadata. The loss checks require PyTorch. No saved episodes, model weights, deployment bindings, or split files are needed for the tests. Actual distributed parity, throughput, host memory and independent evaluation require separate run evidence.
