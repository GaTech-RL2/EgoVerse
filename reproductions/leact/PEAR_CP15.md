# PEAR CP14 and CP15 offline checks

The code here preserves the complete-episode objective, packing, rollout experiments and checkpoint reporting used in the CP14 to CP15 transition. All entry points operate on caller-supplied inputs. They do not contact workers, start a job, change a sampler, restore a model, or step an optimizer.

The companion gr00t-vlm commit `5a0581ec142a57ee53e05a028b50577cb9f57cf2` contains the opt-in learner and collector source transforms and continuation checks under `groot/vlm/projects/embodied_agent/rl/pear_qwen4/cp15`. Neither repository needs the other to run its synthetic tests.

## Training

Use `cluster.efe_pear_gspo_sequence.world32_loss` for this recipe. Pass one complete, untruncated episode with current full-vocabulary log probabilities for the chosen tokens and original top-128 entries, frozen rollout log probabilities, and its group-normalized advantage. The low and high clipping widths are 0.015 and 0.0004. The helper compensates once for mean gradient reduction across 32 ranks. All 16 batches contribute to a single mean over 512 episodes and one planned AdamW update. Token counts are for accounting. The lower-level `gspo_sequence_loss` also supports other reductions and retains its separate candidate defaults.

Use `original_head` to check publisher receipts and generated spans against the expected policy and model revision. The producer remains responsible for comparing the underlying sampled responses. Use `metadata` to check the full-history flags and normalized advantage against the original eight native outcomes.

`cluster.efe_pear_gspo_packing.packing(lengths)` returns a permutation of all 512 input ordinals. Each consecutive 32 entries form a synchronous batch on four eight-rank hosts. The fallback rebalances host charges and accepts a clustered order only if it improves total synchronized lengths without increasing individual batch maxima or the peak host charge. The 1,152 GiB planning bound needs separate physical memory verification before use.

### Previewing suite weights

Call `suite_loss_preview` in the sequence module with the same score matrix, sampling probabilities, advantage and generated length as `world32_loss`. Add the independently verified training `suite`, the complete `weights` mapping and `preview=True`. The default returns `None`. This preview accepts only `libero-pear-standard` at 1 and `procedural_reasoning` at 0.25. Authenticate the training split and recipe separately.

The preview multiplies the complete episode loss once after clipping. The original mean reduction across 32 ranks and denominator of 512 episodes remain in place. For 448 standard and 64 reasoning episodes with unit advantage and ratio, the cohort loss is `-(448 + 64 × 0.25) / 512`. The original objective is unchanged.

The second return value reports the weight, active clipping and lower and upper bounds on the squared norm of the episode’s logit gradient before rank averaging. The bounds assume full-vocabulary normalization and distinct logits per position. They scale with the square of the weight and describe neither a model parameter gradient nor a training result. See the synthetic examples in `test_pear_gspo_sequence.py`.

### Checking task support and token credit offline

The sequence module has three optional checks. Each returns `None` unless you set `preview=True`. They leave the sampler, sequence loss and suite weights unchanged. Authenticate the training roster, rollout records and report provenance separately.

- `training_task_support(tasks, seen, probabilities)` checks probabilities over exactly 30 training tasks. Supply two sets and a distribution keyed by the full roster. Until coverage is complete, all mass goes uniformly to unseen tasks. Afterwards each task gets at least `0.2 / 30`.
- `dr_grpo_preview(current_logp, behavior_logp, rewards=..., index=..., generated_tokens=...)` returns a Dr. GRPO comparison loss and detached metrics for one complete response. Pass aligned FP32 or FP64 vectors of chosen-token log probabilities, frozen behavior scores, eight binary rewards and the zero-based draw index. Use the default `world_size=1` locally or 32 when a subsequent reduction averages over 32 ranks.
- `dr_grpo_credit(groups, reports)` compares totals by suite. See `credit_cohort()` in `tests/unit/test_pear_gspo_sequence.py` for the input format. Supply 56 standard groups and eight reasoning groups with eight draws each. Each episode needs a unique ID, generated length and reward. Match each to one completed backward report with zero optimizer calls and the preview's detached `metrics`. Order does not matter.

The comparison subtracts the group mean reward from each draw and divides the token sum by `512 × 256000`. It caps token ratios above 1.2 for positive centered rewards and floors them below 0.8 for negative ones. Ratios of 2 and 0.5 have the same mean log ratio as two unit ratios, yet one token clips for a positive reward. A sequence ratio alone cannot reconstruct these metrics.

The reducer sums generated tokens, absolute gradients and squared gradients with respect to the chosen log probabilities after mean reduction. It uses the first and second sums of the ratios that survive clipping. These figures describe a hypothetical token loss. They cannot establish model parameter gradients, optimizer effects or historical token ratios.

### Comparing a rejected planning limit with a proposed limit

Use `cluster.efe_pear_gspo_packing.compare_limits(lengths, order, lower_limit=low, proposed_limit=high, reserve=extra, sampled_free=free, preview=True)` with complete lengths and an independently verified permutation. Supply positive byte counts and one effective free-memory sample for each of the four hosts. The default result is `None`.

The 64 host charges include the fixed reservation in `node_peak`. Their sum is independent of order. Only a total above `64 * low` rules out the lower limit by this argument. Every charge in the proposed order must fit `high`. After adding `extra` to each, the largest requirement must be strictly below the smallest sample. The report gives the lower bound on the peak and the remaining sampled margin in bytes.

This comparison leaves `packing` and its limit unchanged. Historical samples cannot establish current capacity or authorize a placement. See `cost_example()` in `tests/unit/test_pear_gspo_sequence.py` for synthetic inputs.

### Comparing four different host budgets

Call `cluster.efe_pear_gspo_packing.compare_host_budgets(lengths, order, budgets=limits, preview=True)` with the 512 complete lengths, an independently verified permutation and four positive byte limits in host order. Subtract any extra safety reserves before supplying the limits. Each eight-history charge already includes the fixed reservation in `node_peak`. The default result is `None`.

The comparison keeps the same 32 episode IDs in each synchronous batch. It can exchange one, two or three whole histories at a time between an overloaded host and a peer with room. A successful preview returns the original and proposed per-host peaks in bytes (`initial_peaks`, `proposed_peaks`) and a separate `proposed_order`. Neither the inputs nor the default planner change.

On failure, `blocked_batch` gives the zero-based batch index and `reason` explains why both proposed fields are `None`. A batch whose total charge exceeds the four limits combined cannot fit. If no safe exchange is found or the search reaches 128 exchanges in a batch, another permutation may still work. See the synthetic examples in `test_pear_gspo_sequence.py`. A preview gives no guarantee of physical capacity.

### Comparing spare memory after a repair

Use `cluster.efe_pear_gspo_packing.compare_host_margins(lengths, order, budgets=limits, sampled_free=free, reserve=extra, target=goal, preview=True)`. Supply the same complete lengths, original order and four planning limits as above. Give four free-memory samples in matching host order, an extra reserve and a target, all in positive bytes. Each effective limit is the smaller of the planning limit and the sample minus the reserve and one more byte.

The comparison first recomputes the budget repair. An order that already fits stays unchanged. After a repair, each batch can make up to 12 exchanges of one or two histories between its tightest host and a peer. Each exchange increases the smaller of those two margins. Equal gains favor fewer histories, then earlier hosts and slots. The search stops at the target or when no exchange helps. It preserves the episode IDs, token total and longest history of each batch.

The default result is `None`. A preview returns the repaired and proposed orders, 64 planned charges and their requirements including the reserve. The four margins for each order use the samples minus peak requirements. An unavailable repair, insufficient sampled headroom or a decrease in the minimum sampled margin raises `ValueError`. See `margin_example()` in `test_pear_gspo_sequence.py`. The target is a stopping rule. These estimates cannot establish current physical capacity.

If startup has its own memory peak, pass `cold_required_bytes` with four independently verified nonnegative byte counts in host order. Include each startup reserve in that value. The same four peaks apply to every batch in both layouts. Each host needs the larger of its startup value and its replay charge plus `reserve`. That requirement must stay strictly below the host’s free-memory sample. Startup does not affect the exchange search.

With this option, the report gives all 64 replay requirements in `replay_required_bytes` and the corresponding maxima in `required_bytes`. Both sets of margins use the effective peaks. Omitting the option keeps the original replay-only comparison.

### Checking a supplied packing projection

Call `audit_packing_projection` in the same module with `preview=True`. The default is disabled. See `projection_example()` in `tests/unit/test_pear_gspo_sequence.py` for a synthetic example. Supply Boolean flags for publication, journal, profile and request, then a reply count of zero or one and a Boolean plan flag. The preview reports the first missing record without reading the plan. Duplicate replies and records after a gap raise `ValueError`.

For a complete sequence, independently verify the expected context, update, prior and new cohort IDs, selection, generated token count and rank order. Supply canonical bytes for the expected projected objective and original loss. The audit compares those bytes with the plan and checks the sample’s cohort, token count and 512 complete lengths. It never parses or runs source.

In batch and host order, supply all 64 planned charges and requirements in bytes. Each charge must match `node_peak` for its eight ranks and fit that host’s budget. A requirement must include at least the supplied positive reserve and stay strictly below the corresponding free-memory sample. The caller authenticates the records and derives the expected values independently. A match cannot establish live capacity or authorize execution.

To check startup as well, pass `cold_required_bytes` as above and supply all 64 `replay_required_bytes` in the plan. Each must equal its planned charge plus the reserve. Each `required_bytes` entry must equal the larger of that replay requirement and the startup value for the same host. See `startup_example()` in the sequence tests.

## Rollout experiments

`cluster.efe_pear_rollout_replay.replay` takes ordered LIBERO group dictionaries with a group UID, dispatch ordinal, logical route slot, eight indexed draw durations in seconds and a Boolean usability verdict. Use `primary`, `peer1`, `peer2`, and `peer3` as logical slots. Pass the frozen prefix using `prior_groups`, `prior_usable`, and `first_ordinal`. The replay waits for all eight releases before consulting the verdict. It limits outstanding groups to 16, draws per host to 16 and draws per replica to four. Elapsed seconds are a model of the supplied trace.

`authorize_mirror` defaults to disabled. An explicit experiment checks the next assignment against a separately supplied `Scope`, the owner and a simultaneous local release ledger. A successful result is the string `simulate`. It supplies no dispatch authority.

### Comparing rollout host counts

Use `cluster.efe_pear_rollout_replay.compare_rollout_hosts(**trace, preview=True)` with the synthetic `host_window()` example in `test_pear_rollout_replay.py`. The default is disabled. Supply an ordered window of complete groups with the same prefix counts and ordinals as above. Each group needs a unique ID, a Boolean verdict and eight indexed draws with distinct `episode_id` values and positive durations. A window may end below 56 usable groups. Missing draws, gaps in dispatch order or work beyond the quota raise `ValueError`.

Set `baseline_hosts` and `hosts` to whole counts from 1 to 28. Each ready host contributes room for two groups. Extra hosts join after `delay_s` seconds without moving active work. The proposed `stretch` factor of at least one multiplies all group times. Each group takes as long as its slowest draw and reserves one place in the usable quota until its verdict arrives. All simultaneous completions count before the next issue.

Supply `task_probabilities` keyed by completed prefix length. Each value maps the same task names to probabilities summing to one. A gap holds back the prefix even if later groups finish first. The report compares the distributions seen at each issue, counts total variation distances above a trillionth and averages the distances across all groups.

Positive `seconds_saved` means the proposed replay ended sooner. Both replays reuse the same draws and verdicts. The model assumes interchangeable hosts, ignores specific routes and cannot predict new samples, verify worker readiness or measure live speedup.

### Before the first replacement

Use `cluster.efe_pear_rollout_replay.initial_window_bounds(assignments, workers, peers)` only while the initial two groups per slot stay assigned. Authenticate the original assignments, owner, policy and observations independently. Map each opaque group ID to a logical slot such as `primary` or `peer1`. Provide one time-ordered fleet sequence of `Occupancy` samples in `workers` and a separate sequence for each non-primary slot in `peers`.

Count assignments and durable releases within this initial set. Fleet samples cover all slots, while each peer counts only its own draws. Every sample uses the same fleet-wide outstanding group count. Every draw must be leased or durably released. Earlier and later release counts bound the fraction of free worker time. Each peer’s separate clock gives a lower bound on seconds with room for a whole group across all four replicas. These times can overlap. They measure observed capacity only and give no dispatch authority or estimate of throughput.

### Observed capacity after the first replacement

Use `cluster.efe_pear_rollout_replay.turnover_bounds` with a mapping from logical peer slot to time-ordered `Occupancy` samples. Verify a single owner, policy, common clock and two-group operating limit for each stream before supplying it. A sample carries cumulative assignments and durable releases for that peer, the set of leased group and draw pairs, fleet-wide outstanding groups, and any waiting or unleased counts. The first two assignments and the interval to the first visible replacement are excluded.

A whole eight-draw group requires two free slots on each of four replicas. Eight total vacancies alone can hide an overloaded replica. With the same two unfinished groups, full accounting and unchanged assignments, only releases can occur. The earlier sample supplies the lower time bound and the later sample supplies the upper bound. A change of groups or uncertain accounting contributes zero to the lower bound and its entire duration to the upper bound.

Totals use peer-seconds. `any_peer_fit_seconds_min` merges overlapping intervals on the shared clock. These bounds describe capacity for the original workload. They establish neither scheduling permission nor how many extra draws could finish. They cannot measure GPU use or predict end-to-end speedup.

## Read-only report

From the repository root, pass a JSON object with one or more of the following sections. The keys match the validator arguments. The synthetic fixtures in `tests/unit/test_pear_snapshot.py` show each input shape.

| Section | Required inputs |
| --- | --- |
| `ledger` | The observed `row`, trusted `parent`, `bindings`, `owner`, expected update `step`, and independent observation time `now` in Unix seconds. An optional `previous` observation checks monotonicity within one attempt. |
| `sampled` | The raw successor collection `state`, expected `lineage`, sampled checkpoint `step`, and digests `checkpoint`, `policy`, `prior_policy`. |
| `history` | Earlier `sampled` records in increasing order. Supply a continuous chain from the same lineage, with the current record in `sampled` if present. |
| `evaluations` | Previously verified aggregate LIBERO results with `row`, `step`, `policy` and `parallel`. Supply the original digest-matched split file with `--fixed-split`. |
| `matched` | A list of independent matched evaluation packets for the same `--fixed-split`. Only a terminal audit can add a matched score to the report. |

```sh
python -m reproductions.leact.tracking.pear_snapshot packet.json > snapshot.html
python -m reproductions.leact.tracking.pear_snapshot packet.json --fixed-split fixed-297.json --json > metrics.json
```

The report checks the supplied metadata against its expected bindings. Keep those trusted bindings independent of the observations. The report does not look up deployment identities or fetch referenced files. Only aggregate counts and metrics appear in the output. An observation represents its recorded time. A missing section means evidence was unavailable.

Each durable batch ACK credits 32 backwards. The report keeps the optimizer return, checkpoint, serving ACK and durable advance separate. Sampled rewards count closed native draws. Usable groups require both binary outcomes, with a final selection of 56 LIBERO and eight reasoning groups. Fixed evaluation has its own table and never contributes training credit. Its mean over 30 tasks requires all 297 grades. Ungraded resets remain visible.

### Comparing two saved status reports

Use `pear_update_progress.compare_status(before, after, ledger=packet, expected_journal=journal_id, preview=True)` to compare two error-free observations taken immediately before and after the ledger read. Authenticate each observation and supply the expected journal ID independently. The comparison cannot authenticate the ID or determine when the reports were captured.

Pass the same ledger inputs used by `project`. Each normalized status dictionary must contain exactly three strings (`journal`, attempt `key` and `phase`) and five integers (`target`, `latest_verified_release`, `batches`, `backwards` and `adam`). The last verified release must immediately precede the target. See `status_pair` in the snapshot tests for an example.

The default returns `None`. A preview checks both observations against the validated ledger, so identical reports with incorrect counts also fail. The result is the ordinary aggregate projection. Agreement at the two endpoints cannot establish continuous stability or live execution.

### Checking the size of saved journal reads

Use `pear_update_progress.journal_read_sizes(records, journal_root="run/log", expected=refs, preview=True)` to check an ordered capture without opening files. Each record supplies a relative `path`, raw `body` bytes and three verified flags set to true, `regular`, `symlink_free` and `stable`. The caller must establish these facts during capture, including checking parent directories for links. Supply a separate trusted reference for every read, in order, with its `path`, `bytes` count and `sha256` digest. An optional positive integer `limit` in each reference can lower the byte ceiling.

For that root, only `run/log/state/state.json` and direct children of `run/log/state/events/` named with eight ASCII digits followed by `.json` may use up to 4 MiB. Other JSON records retain the 2 MiB limit. Use slash-separated labels made of word characters, dots and hyphens. Empty components, `.` and `..` are invalid.

A capture may contain 1 to 512 reads totaling at most 48 MiB. Each repeated read counts again. The default returns `None`. A preview returns only `reads` and `bytes`. It checks the supplied bytes and references without parsing JSON, measuring elapsed time or replaying events. The collection specification still has its separate 2 MiB limit.

### Checking progress before serving

Use `pear_update_progress.service_window(ledger=packet, expires_at=cutoff, preview=True)` with the same authenticated ledger inputs as `project`. Supply `now` and the independent cutoff in Unix seconds. The observation must be between zero and 180 seconds old, inclusive. Even a fresh observation fails if `now` equals or exceeds the cutoff.

The default target is step 16. For a step 17 observation, pass `step=17` to `service_window`. Choose the expected step independently of the ledger. The ledger must name that step and the journal must identify its immediate predecessor. See `window_ledger(step=17)` in the snapshot tests for a synthetic example.

Serving must still be waiting. Aggregation requires 13 to 16 distinct batch acknowledgements. Later phases through checkpoint creation require all 16.

The default returns `None`. A successful preview returns the ordinary aggregate progress report. The check reads no clock or worker state and gives no authority to start serving.

### Checkpoint trends and held-out groups

Open `snapshot.html#cp7-trends` for the training and evaluation series. The raw training rate uses every graded LIBERO draw. The equal-task line appears only after all 30 canonical tasks have grades. The CSV includes usable groups per million generated tokens when every closed LIBERO draw has a known cost. Usable groups per hour uses the interval after the first recorded observation and requires observation times for all groups.

Open `snapshot.html#cp7-heldout` for the separate held-out report. Its tables compare the three suites and all 30 tasks on the same fixed split. Percentage-point differences require full coverage for the task or suite on both checkpoints. The CSV contains one row per checkpoint and task, with provisional coverage flagged. Unknown task-level error counts stay blank when the evaluator retains only its last three errors. The snapshot contains no embedded live results.

## Collection and evaluation automation

`tracking.pear_checkpoint_ingestion` contains the reusable decision and validation functions. It has no network, scheduler or launch dependency.

* `collected_state` decodes a pinned, size-limited capture. `check_reservations` checks the fixed split against the caller's trusted catalogue and inherited sampler history. All 300 reserved resets and their scene aliases remain excluded, including the three earlier dispatches outside the evaluation.
* `publication_counts` verifies the collection owner, freshness and exact selection witness. File counts measure publication activity. `published` checks the completed 56 plus 8 cohort against the original receipt and rejects reuse of the prior cohort.
* `release` checks the commit, serving record, ACK, policy, checkpoint and durable observation against the journal and previous checkpoint. Its return value retains private references for chaining. Keep it outside the report. The durable record must contain exactly one `completed_updates` field. Its value must be an integer equal to the release step minus seven, such as `10` at step 17 or `11` at step 18. Booleans, floats and numeric strings fail this check.
* `next_case` selects one unissued DeepSWE case from a supplied checkpoint queue, model availability, ordered task roster, attempt ledger and holds. It blocks on running or unresolved work. It does not dispatch or modify the queue.

### Comparing a recovered observation with a publication

Call `tracking.pear_checkpoint_ingestion.recovered_publication(terminal, output, receipt, preview=True, **bindings)` with the same `update` and `previous_cohort_sha256` bindings as `published`. Authenticate both records independently. Supply the original receipt bytes. See `recovery_example()` in the checkpoint ingestion tests for the normalized fields.

Use a terminal observation awaiting verification and a separately verified publication. Give each the same five opaque identities for the attempt, original failure, original evidence, recovered evidence and recovery approval. Both records must retain the observation time and completed marker with zero replay and no retry. The receipt must name the same journal event and completion marker. Its verification time may precede the observation by at most five seconds.

The default returns `None`. The preview returns only `"evidence_consistent"` on a match. It grants no authority and cannot turn an observation or a marker into a publication.

### Checking a saved cohort against independent storage evidence

Use `tracking.pear_checkpoint_ingestion.compare_published_storage(terminal, output, receipt, storage, expected=bindings, preview=True, **args)` with the inputs to `recovered_publication` above. Include the saved journal ID in `output["next_journal"]`. See `storage_example()` in the checkpoint ingestion tests for the normalized fields.

Authenticate the publication, storage read and expected values separately. Bind the service identity, journal ID, cohort digest and generated token count. Supply the expected episode IDs in order, the predecessor IDs and the complete prior episode roster. The storage record must report a stable, read-only observation with zero optimizer calls. It must match the published group counts, all 512 distinct episode IDs in order, the predecessor set and the historical draw count. A zero overlap report still fails if a prior ID appears in the new cohort.

The default returns `None`. A successful preview returns only `"storage_consistent"`. It cannot establish that the caller supplied complete history, check live storage or authorize a learner.

### Checking selected histories by suite

Call `tracking.pear_checkpoint_ingestion.compare_selected_histories(history=history, preview=True, **packet)` with the storage comparison inputs above. Add `expected["selected"]` from an independently verified roster mapping each episode ID to its suite and binary outcome. Supply the authenticated read-only history rows in publication order and the saved totals for both suites. See `selected_history_example()` in the checkpoint ingestion tests for synthetic data.

A preview checks each episode's identity, suite, outcome and token bounds. It recomputes episode counts, successes, input tokens and generated tokens for each suite and compares the generated total with the publication. Successes describe only the filtered cohort. They cannot establish a training trend or held-out performance.

The default returns `None`. A match returns only `"selected_histories_consistent"`. This check reads no live data and grants no authority.

### Comparing registration with the last collection observation

Use `tracking.pear_checkpoint_ingestion.compare_retained_observations(queue, observations, index=index, expected=expected, preview=True)` to check a saved queue around a refresh. The default returns `None`. The example in `retention_packet()` in the checkpoint ingestion tests uses synthetic data.

* Keep the original order of the queue from step 0 through step 16 or 17. Supply the independently authenticated rows through step 16 in `expected["prefix"]`. Each normalized row has an integer `step` and a `checkpoint` digest. Steps 8 through 16 also carry the digest of the `observation` used at registration.
* For each step from 8 through 16 in order, supply its `step` and the original `registered` and `latest` observation bytes. Registration can precede the end of collection, so the observations can differ. Authenticate the complete observation inventory separately before selecting the latest entry. Supply the independently pinned final digests in the same order in `expected["final"]`. Use lowercase SHA-256 throughout.
* Supply the candidate `index` and an independently reconstructed `expected["index"]` from verified ingestion evidence. Both contain step 17, its `checkpoint`, its `evidence` digest and the step 16 checkpoint digest in `prior`. If the queue includes step 17, the row must match. Use `None` for both indexes only for confirmed absence. Leave unknown evidence unresolved.

A preview with `queue_through=16` and `index_step=17` describes a visible index before queue refresh. A refreshed queue reports 17 for both. The comparison leaves the queue unchanged. It cannot publish a release, verify current availability or replace the separate release and journal checks.

### Comparing worker activity with completed groups

Use `tracking.pear_collection_metrics.collection_activity(observation=sample, expected=bindings, preview=True, **inputs)` with the same authenticated state and inputs as `collection`. This comparison covers one suite on a fixed route that reserves eight slots per group. Confirm that rule independently. Other routing policies need a separate interpretation. The default returns `None`.

Use opaque identifiers for the suite, attempt, owner, child and each worker generation. Supply the trusted identifiers, worker list, slot capacity and group limit in `bindings`. The limit is the whole number of groups that fit in the capacity. In the saved sample, include the same identifiers, checkpoint step, policy digest and slot counts. Match verified groups to closed groups, running groups to unfinished groups and assigned groups to both combined. Use a read-only observation from the same attempt and time as the state. See `activity_example()` in the snapshot tests.

Keep the worker episode counts, durable releases and rejected releases separate. A worker can finish a draw while its group is still open. Only native grades from closed groups contribute to the success count and denominator. Free slots do not establish group completion or permission to dispatch more work. This preview reports counts only.

### Inspecting an unfinished group

Use `tracking.pear_collection_metrics.unfinished_draw_status(draws, preview=True)` to inspect eight saved draw records in sample order. The default returns `None`. Authenticate the group, order and observations separately. See `unfinished_draws()` in `tests/unit/test_pear_snapshot.py` for a synthetic example.

Use `None` or `opened=False` for a draw without an observed open. For each open draw, supply Boolean `opened`, `released` and `rejected` flags and a `row` mapping or `None`. The tuple contains one label per position. An unopened draw reads `unopened`. A released row shows the binary `native_reward` as text, or `"None"` for an explicit missing grade. Otherwise a rejection reads `reject`, a row awaiting release reads `w/o release` and an open draw without a row reads `pending`.

These labels describe one observation. They leave group eligibility and success rates unchanged and cannot establish completion.

### Comparing selected groups with a cohort

A matching count can hide a substituted group. Pass an independently authenticated cohort and the same inputs used by `collection` to `tracking.pear_collection_metrics.cohort_membership(cohort=cohort, preview=True, **inputs)`. The comparison requires every collection group to be complete and the cohort to list each selected group exactly once under the same policy. Group order may differ.

The default returns `None`. The preview reports counts only. It counts 512 cohort entries without opening them or assuming each contains an episode ID. Verify individual episode references and publication separately.

## CPU tests

```sh
python -m pytest -q tests/unit/test_pear_gspo_sequence.py tests/unit/test_pear_rollout_replay.py tests/unit/test_pear_snapshot.py tests/unit/test_pear_checkpoint_ingestion.py
```

The tests use synthetic tensors and metadata. The loss checks require PyTorch. No saved episodes, model weights, deployment bindings, or split files are needed for the tests. Actual distributed parity, throughput, host memory and independent evaluation require separate run evidence.

## Independent success-rate review

For a saved collector capture, use the local observer with an independently supplied binding.

```sh
python -m reproductions.leact.tracking.pear_training_sr capture.json binding.json
```

The binding holds `archive_sha256`, the original `request` (including the policy, checkpoint and state URI), and the sampling `step`. Optional `history` entries use the previously verified dashboard policy groups. Supply the corresponding trusted digests in `policies`, keyed by decimal step strings. The observer checks the capture, bounded inner state, policy identity, eight distinct draws per closed group, and native verdicts before reporting aggregate counts. It never follows a URI. Keep the input capture and binding private.

Compare LIBERO and reasoning separately. Compare all graded training draws with the usable subset before interpreting a change. The historical comparison sorts closed groups by observation time, takes a prefix the size of the current sample when available, and reports the number of shared configuration IDs. Resets, task mix and assignment timing can differ. A change in this rate alone cannot establish generalization.

### First usable group after recovery

`tracking.pear_training_sr.first_completion(before, after, prior_episode_ids=ids, prior_ids_sha256=digest)` checks the specific case of a usable LIBERO group with both successes and failures, followed by one ordinary dispatch to the same slot. Authenticate both captures with `observe` and independently check their order, owner and original assignments. Pass the decoded states, the prior episode IDs from earlier policies and an independently trusted SHA-256 digest of `json.dumps(sorted(ids)).encode()`.

The event prefix and unrelated groups must stay intact. The eight new native draws must be distinct from one another, the baseline and earlier policies. The result contains counts and a success rate for this group only. It cannot establish cohort readiness or a policy-wide rate. Use the single-capture report for other outcomes.

### Comparing two open ledgers

Use `tracking.pear_training_sr.open_ledger_membership(episode_ids, earlier, later, expected_counts=(first_count, second_count), preview=True)` with an authenticated draw roster, the two lists of episode IDs with open records, and independently checked ledger sizes. Each ID must appear once across the two ledgers unless separate evidence confirms its absence. A draw can have an open record even when no worker claimed it.

For exceptions, supply `evidence` as an independently verified list of records with exactly `episode_id` and a boolean `ledger` indicating whether an open record exists. Supply the trusted SHA-256 digest of `json.dumps(evidence, sort_keys=True).encode()` as `evidence_sha256`. Only an explicit `False` accounts for a missing ID. See `open_ledgers()` in `tests/unit/test_pear_training_sr.py`.

The default returns `None`. The preview reports counts only. Verify individual assignments, worker claims and closure separately. Settlement and success rates remain unchanged.

### Comparing saved evidence for an interrupted draw

Use `tracking.pear_training_sr.compare_interrupted_draw(outcome, wire, close, verified=facts, preview=True)` with the original JSON bytes for a partial outcome from an eight-draw group, its model requests and any close. See `interrupted_draw()` in `tests/unit/test_pear_training_sr.py` for both cases.

Authenticate each observation independently. Supply the group, episode and sample index, trusted SHA-256 digests and open ledger membership. Set `released` and `rejected` to `False` only after verifying that neither event occurred. A `confirmed` worker claim requires a matching ledger entry and a completed close with an explicit null grade and no unresolved sessions.

Use `worker_claim="verified_absent"` only with independent proof that no worker claimed the draw. Supply the deadline and a later observation time, both in the same units. Pass `None` for the close and its digest. The draw must have zero model turns and generated tokens. Either ledger value is possible. Missing records or elapsed time alone cannot establish absence.

The default returns `None`. A successful preview returns only `{"consistent": True}`. It cannot establish what happened at a worker, settle a draw or authorize a release. Grades, success rates and group eligibility stay unchanged.

### Counting draws and native closes

Call `tracking.pear_training_sr.draw_closure_counts(episode_ids, closes, interruptions, interrupted_ids=ids, preview=True)` on one saved population. Authenticate the original episode IDs, complete list of interrupted IDs and native close roster independently. Each close record supplies exactly `episode_id` and `close_sha256`. Include every confirmed native close, even one without a grade. Supply one packet per interrupted ID using the four inputs to `compare_interrupted_draw` above.

In `closure_example()` in `tests/unit/test_pear_training_sr.py`, one ordinary close, one interrupted ungraded close and one verified absence give **three draws and two native closes**. Only an explicit, independently verified absence accounts for a draw without a close. Missing or conflicting evidence raises `ValueError`.

The default returns `None`. The preview checks consistency and counts draws, native closes, interrupted ungraded closes and verified absences. The caller verifies that the rosters are complete and authentic. These counts do not determine grades, eligibility, settlement or release.

### Finishing outstanding groups without replacement

Use `tracking.pear_training_sr.settlement(before, after, rejection=record, prior_episode_ids=ids, prior_ids_sha256=digest, preview=True)` for the case where every pending group finishes in dispatch order and one draw has an unresolved request. Authenticate the two captures, assignments, prior IDs and digest as above. Independently verify the native close and rejection evidence. Supply the rejected draw’s `group_uid`, `episode_id`, `sample_index`, `uncertain_requests`, `filter_disposition` and `finish_disposition` in `record`. See `settlement_example()` in `tests/unit/test_pear_training_sr.py` for synthetic inputs.

The comparison preserves all earlier events and completed groups. It checks that no group was replaced or selected and that the rejected draw closed without a grade or release. Its entire group stays ineligible. The suite rates count all graded draws across the resulting snapshot, including the other draws in that group. Ungraded draws are reported separately. The default returns `None`. A preview gives no authority to release a slot or resume collection.

### When a disputed draw also interrupts three siblings

Without extra evidence, the preview requires seven grades in the disputed group. For a LIBERO group with four grades, one disputed draw and three other draws that closed without grades, pass `sibling_closures=records` to `settlement` with `preview=True`. See `sibling_example()` in `tests/unit/test_pear_training_sr.py`.

Authenticate the eight distinct `native_close_reference` digests in the group and supply one independently verified record for each interrupted sibling. Each record binds the close digest (`close_sha256`), `episode_id`, `sample_index`, `group_uid`, `config_id` and `policy_snapshot_sha256` to the draw. Set `rejected_episode_id` to the disputed draw that interrupted it. Require explicit evidence of completed close and slot release, no final grade, no unresolved sessions and no uncertain requests for the sibling.

Only the disputed draw has an uncertain request and a withheld release. All four ungraded draws stay outside the success-rate denominator. The other four grades contribute to the reported rate even though the entire group stays ineligible. The preview reads only the supplied records and issues no releases.

### Checking new groups after settlement

Use `tracking.pear_training_sr.continued_groups(before, settled, continued, issued=assignments, verified=results, preview=True, **options)` to compare three independently authenticated captures in order. Use the same rejection, prior roster, digest and optional sibling evidence as for `settlement`. The third capture must contain all completed groups before selection. See `continuation_example()` in the unit tests.

Authenticate the new assignments and results separately. Supply one original inflight group in `issued` and one verified complete group in `verified` per new dispatch. Keep the same fields as in the captures. Records may arrive out of order. The check preserves earlier groups and events, excludes the disputed group’s slot from new assignments and requires eight distinct fresh draws per added LIBERO group. The sampler’s random state can advance.

The default returns `None`. A preview reports the number of preserved groups, the number of new usable groups and the LIBERO rate for new groups alone. It provides no selection, release or readiness decision.

### Matched CP10–14 handoff

1. Start with the verified CP7 predecessor. Pass the seven ordered CP8–14 records and their observations to `tracking.pear_matched_libero.matched_chain` with the expected lineage, model revision, recipe and checkpoint digests. Each observation needs the original journal and the bound commit, serving, ACK, policy, checkpoint and durable records. The five returned entries establish release lineage only.

   For each target, use `tracking.pear_matched_libero.export_metadata` with the private result of `release`. Supply the `export`, `bundle` and `proposal` inline gzip records, independently trusted `export_reference` and `config_sha256`, original `config` and `members` JSON bytes, and `sources` keyed by filename. The check authenticates the ten exporter source files against the configuration and compares the export metadata with the released checkpoint, serving identity, factor counts and sampling settings. It does not execute the exporter, load weights or verify physical tensor contents.

2. Keep all 300 reserved resets and their scene aliases out of training. Use the fixed panel of 297 unique scenes across 30 tasks. Preserve configuration, scene, task, seed namespace, per-turn seed derivation, public observation format, action prompt, parser and native verifier. Evaluate once per reset. A registered policy, a ready worker and an independent benchmark result each carry zero LIBERO grade credit.
3. Before comparing grades, independently join each checkpoint and serving ACK with its evaluation intent, reset configuration, model response, native close and final report. Verify the same split and one original grade per reset. Report missing or infrastructure outcomes separately. Keep both panels incomplete for paired analysis until every grade exists.
4. Give `paired(split_bytes, baseline, candidate)` the pinned split bytes and two verified mappings from reset ID to integer binary reward. It reports gains, losses, retained successes, shared failures, raw change in percentage points and the exact two-sided binomial test over discordant pairs. Report the 30-task mean from `fixed_evaluation` separately. A large p-value cannot establish equivalence.
5. Investigate shifts in task frequency, sequence lengths, termination and parser errors, selection bias, stale serving identities and actual optimizer changes separately. Keep held-out grades and trajectories outside learner inputs and sampler decisions.

These checks have no allocation, worker, publishing or training entry point. The independent reviewer needs the private evidence bundle and its original digests to draw conclusions about a real run. Only source and synthetic tests are included here.

```sh
python -m pytest -q tests/unit/test_pear_training_sr.py tests/unit/test_pear_matched_libero.py
```

### Comparing an export with a saved file inventory

Use `tracking.pear_matched_libero.compare_export_inventory` with the trusted result of `release` and `preview=True`. The default returns `None`. This is a separate comparison from the CP10–14 exporter check above. See `inventory_packet()` in `tests/unit/test_pear_matched_libero.py` for a synthetic example.

Supply the original UTF-8 JSON bytes for `policy`, `manifest` and the ownership `marker`, plus a second copy of the manifest as `readback` from after the inventory. Independently authenticate the release, the marker digest (`marker_sha256`), the expected geometry (`tensor_count`, `total_elements`, `part_count`) and the completeness of the file listing. Pass the digest and three positive counts in `expected`.

Pass `files` as a list of observations with `name`, `bytes` and Boolean `regular` measured without following links. Use the labels `manifest` and `marker` for those two entries and the original flat part filenames for the rest. The preview recomputes the inference fingerprint and checks FP32 offsets, sizes, ownership and exact inventory membership. It returns only the checkpoint number, file count and total file bytes. Inconsistent or missing evidence raises `ValueError`.

No paths are opened. Equal file sizes cannot establish tensor contents, current availability, permission to evaluate or a score.

### Matched coverage and grade audit

Use `matched` for observed panels. Give each checkpoint one input. The report rejects a duplicate across `matched` and `evaluations`. Keep private records outside the repository. The synthetic example in `tests/unit/test_pear_matched_evaluation.py` shows how to build a packet.

| Field | What to supply |
| --- | --- |
| `released` | The private result of `tracking.pear_checkpoint_ingestion.release` for this checkpoint. |
| `now` | An independent observation time in Unix seconds or a timestamp with a timezone. |
| `expected` | Independent `bytes` and `sha256` bindings for `plan`, `intent`, `activation` and `observer`, plus the trusted observer `source` identity. Include the `proof` binding for terminal results. |
| `records` | Exact UTF-8 JSON strings for those bound records and `status`. A completed audit also needs `audit` and `proof`. Keep original whitespace. The observer binds the status and audit bytes. |

The report displays graded and ungraded coverage while a panel runs. At 297 grades it still waits for an independent audit. The audit checks the final summary against the observer, the supplied proof and one bounded gzip ledger. The ledger must contain one distinct episode per reset in split order. Binary grades, task successes, generated token totals and the 30-task mean must agree. The check compares evidence digests without opening episode files.

A failed optional receipt appears as unverified. It cannot add a score to trends, task comparisons or CSV downloads. Other valid panels remain visible. For strict validation of one panel, call `tracking.pear_matched_evaluation.matched_evaluation(split_bytes, **panel)` directly. The function returns coverage and an optional scored result, and raises `ValueError` for inconsistent evidence.

An incomplete final summary can cover all 297 resets while leaving a case ungraded. The report shows **stopped** even without a stop reason when both the observer and host report the incomplete phase, the observer records an interruption and no reset remains active. The host’s summary reference must match the byte count and SHA-256 digest of the compact, sorted JSON summary with one trailing newline. Inconsistent evidence leaves that panel unverified. Neither outcome supplies a score. A progress record alone cannot establish this terminal state.

### Comparing evaluation plans before the first reset

Use `tracking.pear_matched_evaluation.compare_startup_plans(original, proposed, status, preview=True)` for two independently authenticated plans and the stopped attempt’s status. Supply normalized records as in `startup_plans()` in `test_pear_matched_evaluation.py`. Use opaque IDs for the original review, the two manifests and the evaluation bindings. Express deadlines as numbers on the same clock.

The proposed manifest must be new and refer back to the original review. The fixed policy 15 panel, deadline, ordered worker roster and single-launch limit must stay unchanged. The status must identify the original host and confirm packing. Supply explicit status evidence for all 16 workers. Set `workers_idle` only from verified worker observations. Missing progress or summary fields cannot establish that no reset occurred. Each must explicitly contain `None`, with zero resets, no pending work and no active assignments.

The default result is `None`. A successful preview returns `panel_unchanged`. This compares supplied records only. It gives no launch permission or score. The caller must verify the underlying files, cause of the stop and completeness of the observations. Terminal grades still require the independent audit above.

### Checking a single evaluation at CP15 or CP16

To check an independently observed checkpoint, include a `single` object in the trusted `expected` bindings above. The `single_panel` fixture in the matched evaluation tests shows the normalized records. Existing panels without this object retain the original checks. A malformed binding fails the single-checkpoint check.

* Put the expected observer `schema`, the trusted `lineage_id`, the full `policy_reference` and the byte count and digest of the `lineage` document in `expected.single`. Supply the exact document text in `records.lineage`. It must name the same lineage, the fixed split and one step. Its checkpoint, policy, durable and serving acknowledgement references must match the authenticated inputs.
* The activation record binds a `reply` by byte count and digest. Supply its text in `records.reply`. It must confirm the same review and owner between issue and observation. The observer needs one row, an explicit stop flag and no automatic retry. Its phase must match the host observation. Report four qualified replicas and the host’s eight devices as counts. Keep all identifiers private.
* For the interrupted CP15 recovery, supply the original plan in `records.predecessor` and its binding in `expected.single.predecessor`. The recovery plan and intent must agree on that predecessor. The host, workflow, checkpoint step, split, result and deadline stay fixed. This record requires zero prior resets, zero optimizer calls and no automatic retry. It can show coverage only.

The coverage field `observer_stopped` records whether observations ended. With no independent stop or interruption evidence, incomplete coverage displays **observation stopped**. The evaluator’s subsequent state is unknown. A worker fault or an explicit stop in the result still displays **stopped**. Only the existing audit of all 297 grades can verify a score.

### Comparing a saved CP17 lineage before evaluation

Use `tracking.pear_matched_evaluation.compare_evaluation_lineage` with `preview=True` to compare a proposed fixed panel with its CP16 predecessor. The default returns `None`. A match returns only the two checkpoint numbers. The existing single-panel activation and grade checks stay unchanged.

Supply the authenticated CP16 result of `release` as `previous`. Pass the full `compare_export_inventory` input packet for CP17 as `export` and the full `compare_retained_observations` packet as `retention`, omitting both preview flags. The index must already appear in the refreshed queue. The check compares its parent and current checkpoint digests with the two releases.

Supply four normalized UTF-8 JSON strings in `records`. Give each an independently trusted byte count and SHA-256 digest under the same key in `expected`, along with the trusted `lineage_id`. See `lineage_packet()` in `tests/unit/test_pear_matched_evaluation.py` for the field names.

- `prior` and `current` each describe one step on the fixed split. Use the same settings digest and distinct opaque result labels. Include the exact release references and the current row’s policy parent and export identity.
- `seal` binds the terminal update, parent, service digest, release references and time.
- `capture` records a read-only observation at or after release. It must link the same index, release, service and export, and confirm a fresh result with no stop or prior output.

Authenticate the underlying records and their normalization independently. Missing or inconsistent evidence raises `ValueError`. This comparison cannot verify tensor contents, authorize a launch or establish a score.

### Checking prompt length after a rendering rejection

Use `tracking.pear_matched_evaluation.compare_rendered_prompt(records, expected=expected, preview=True)` to check one closed infrastructure failure. The default returns `None`. The preview reports token counts only. It cannot issue a retry, change a limit, add a grade or prove that the episode would have finished.

Supply four normalized UTF-8 JSON strings in `records`. Authenticate the underlying evidence independently, including the accepted sample, end marker, intact history boundary, exact rejection length and final closure. In `expected`, provide a trusted `bytes` count and `sha256` for each named string, plus the expected opaque `case` and `policy` labels, original episode `budget`, comparison `render_limit` and text `model_limit`. Computing references from untrusted input alone establishes no provenance. See `prompt_records()` and `prompt_packet()` in the matched evaluation tests for synthetic examples.

All four records must agree on case, policy and the number of accepted assistant turns at the rejection. Use `episode` for explicit closure. Set `grade` and `reward` to null only when their absence is confirmed. Include uncertain requests in `unresolved` and confirm there was no retry or later generation. Use `sample` for the last verified prompt and completion. Use `history` for the full rendered history and `rejection` for the rejected prompt after adding the next observation. A lower bound cannot establish the exact count.

Subtract the rendered history from the rejected count, adding back one token only if the verified boundary retains a newline. Add this suffix to the accepted sample total. For example, a rejection at 110 tokens, history of 90 and one newline give 21 suffix tokens. A sample of 65 then yields 86 prompt tokens and 14 remaining out of 100. The rejected length must exceed the original budget and fall strictly below the comparison limit, which cannot exceed the model limit. Missing evidence, inconsistent counts and nonpositive remaining space raise `ValueError`. Missing evidence leaves the length unknown. Neither a rejection nor a successful comparison establishes a native success or failure.
