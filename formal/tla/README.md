# Formal Verification Suite (`formal/tla/`)

Exhaustive TLA+ model checking and live trace conformance (`everystate conform`) for `mindsdb/anton`'s stateful protocols, concurrency boundaries, retry/cancellation lifecycles, and persistence stores — powered by [`everystate`](https://github.com/mattzcarey/everystate) (`0.4.6`, native Rust TLC-compatible engine, zero JVM dependency).

**Last confirmed against code at commit:** `d42f1c9` (`staging`).

## Quick Local Run

```bash
# Install pinned everystate CLI (one-time, no JVM needed)
npm install --ignore-scripts --no-save --prefix /tmp/everystate everystate@0.4.6

# 1. Run all 14 TLA+ specs + 41 negative-mutation configs (~2 seconds)
EVERYSTATE_BIN=/tmp/everystate/node_modules/.bin/everystate \
  python3 scripts/check_formal_tla.py

# 2. Run the full pytest model-check + live `everystate conform` suite (~4 seconds)
ANTON_REQUIRE_FORMAL=1 \
EVERYSTATE_BIN=/tmp/everystate/node_modules/.bin/everystate \
  uv run --locked --group dev pytest tests/test_formal_tla.py tests/test_formal_conform.py -v -rs
```

## How CI Checks This

The `formal-verification` job in [`.github/workflows/tests.yml`](../../.github/workflows/tests.yml) runs on every pull request targeting `main` or `staging` (and inside `publish-staging.yml` / `release.yml` via `workflow_call`) and is required by `run-tests`:

1. **Manifest completeness (`test_formal_tla_manifest_covers_every_file`)**: Fails if any `.tla` or `.cfg` file under `formal/tla/` is missing from [`manifest.json`](manifest.json).
2. **Exhaustive model checking (`scripts/check_formal_tla.py` + `tests/test_formal_tla.py`)**:
   - Every canonical target-design config (`<Spec>.cfg`) must exit `0` (`status: "ok"`) across 100% of reachable states — verifying both safety invariants (`INVARIANT`) and temporal liveness properties (`PROPERTY`).
   - Every negative mutation config (`*Current_*.cfg`) must exit `12` (safety violation on the exact expected invariant name) or `13` (liveness violation), proving the specs are non-vacuous and catch real regressions.
3. **Live trace conformance (`tests/test_formal_conform.py`)**:
   - Covers **all 14/14 specs** by executing real Python classes in `anton` / `anton_state`, recording JSONL traces, and validating them with `everystate conform`.
   - Clean runs must conform (`exit 0`) to `<Spec>.cfg`.
   - Known current-code bugs (fixed in `#880`–`#893`) verify that the recorded real trace triggers `exit 12` against `*Current_*.cfg`, and track strict target conformance (`exit 0` against `<Spec>.cfg`) with `@pytest.mark.xfail(strict=True, ...)`. As each fix PR merges into `staging`, pytest reports `XPASS` and prompts removing the `xfail` marker to lock in permanent regression enforcement.
   - Standard `unit-tests` shards (which do not install Node/`everystate`) cleanly skip `everystate` invocations while `ANTON_REQUIRE_FORMAL=1` in `formal-verification` fails hard if the binary is absent.

## Verified Subsystem Coverage (14 Specs Across All 12 Stateful Subsystems)

| # | Spec | Target Code | Core Promises Checked | Confirmed Current-Code Bugs Modeled (`*Current_*.cfg`) |
| :-: | :--- | :--- | :--- | :--- |
| 1 | [`LiveAppSlots.tla`](LiveAppSlots.tla) | `anton/core/artifacts/live_app_slots.py` | `NoOrphanedClaim`, `NoUnapprovedClobber`, `HostSlotAgreement` | 409 `slot_busy` retry orphans `claim(slot)`; cold-start card clobbers newer v2; Stop right as `host.launched` commits wipes slot |
| 2 | [`WriteHold.tla`](WriteHold.tla) | `anton/core/utils/write_hold.py`, `scratchpad.py` | `AtMostOnceSent`, `NoFalseNothingSent`, `NoPostStopSend` | 2nd call (`unanswered_earlier` + `_UNCONFIRMED`) reports `"Nothing was sent"` while proxy approval is in flight; Stop in `_await_send` never cancels pending request |
| 3 | [`CloudAddons.tla`](CloudAddons.tla) | `anton/cloud_turn/addons.py`, `anton/core/session.py` | `NoContradictoryDisposition`, `NoReadWithoutRealCompletion`, `NoAlreadyReadOnRefusedOrWithdrawn`, `AllAcceptedResolvedAtEnd` | Withdraw while `in_flight` emits `already_read`, then failure emits `returned`; `retry_exhausted` apology marks unread addons `read`; withdrawing `refused`/`withdrawn` emits `already_read` |
| 4 | [`StateStore.tla`](StateStore.tla) | `anton_state/sqlite_driver.py`, `http_driver.py` | `NoABALostUpdate`, `UpdateIfVersionRequiresExisting`, `ConsistentZombieConditionals` | Same-ms unconditional `put` reuses epoch-ms `_v` (ABA lost update); `update(if_version=0)` creates absent/expired row; `put(if_version)` accepts expired zombie rows |
| 5 | [`ScratchpadLifecycle.tla`](ScratchpadLifecycle.tla) | `anton/core/backends/local.py`, `manager.py` | `NoLeakedSubprocess`, `CancelNeverKillsNewProc`, **`CrashLoopEventuallyResets` (liveness)** | `_auto_resume` zeroes `_consecutive_deaths` before boot ready (livelock, exit 13); `execute_streaming` old-pipe EOF kills newly restarted `_proc`; `GeneratorExit` leaks live child; concurrent `get_or_create` leaks pad |
| 6 | [`ArtifactPipeline.tla`](ArtifactPipeline.tla) | `anton/core/tools/generate_artifact/{engine,fast_static,orchestrator,spend}.py` | `ResumePreservesCheckpoint`, `PostCeilingBounded`, `FinishRequiresValidWrite` | `act_first` resume enters `fast_static` without checking `entry == ENTRY_FULL` and wipes checkpoint; retry loops ignore `state.winding_down()` and grant fresh `WIND_DOWN_ROUNDS`; `finish` accepted alongside failed `write_file` |
| 7 | [`ArtifactEditor.tla`](ArtifactEditor.tla) | `anton/core/artifact_editor/{editor,workspace}.py` | `CancelledEditLeavesDiskClean`, `OutcomeNotOverridden`, `RollbackTruthful` | `CancelledError` runs `_restore()` on event loop concurrently with `asyncio.to_thread(_apply_diff)`; `out_of_edits` overrides `Outcome("answered")` and passed `Outcome("applied")`; `_commit` rollback swallows errors under `_quiet()` |
| 8 | [`McpSession.tla`](McpSession.tla) | `anton/core/mcp/{client,egress,wiring}.py` | `PermanentErrorPreserved`, `NoDialAfterEgressRefusal`, `WriteToolAtMostOnce`, `SessionLoopAlive` | `_reconnect()` masks `McpEgressBlocked`/`McpTokenRejected` as `McpTransientError`; `PinnedHostTransport` dials after `guard.refused`; attempt-2 retry double-executes write tools; `discover_mcp_tools` closes event loop via `asyncio.run()` |
| 9 | [`ResidentHandoff.tla`](ResidentHandoff.tla) | `anton/cloud_turn/{resident,launcher}.py` | `TurnAtMostOnce`, `NoPendingCrashOnSigterm`, `NoOrphanedFork` | `SIGTERM` with empty `_turns` exits while `_pending` launchers were told `READY` (crashing `launcher.hand_off`); killed launcher orphans forked turn |
| 10 | [`CloudInteractive.tla`](CloudInteractive.tla) | `anton/cloud_turn/{elicitor,host_tools,__main__}.py` | `WireOrderConsistent`, `NoDroppedHostToolResult`, **`EofEventuallyWakesQuestion` (liveness)** | `CloudElicitor` omitted from stdin `on_close` closers (hangs 300s on EOF, exit 13); `CloudHostTools.call` drops result arriving during timed-out progress yield; synchronous reject overtakes queued `StreamAskUserAnswered` |
| 11 | [`MemoryMigrationAndCompaction.tla`](MemoryMigrationAndCompaction.tla) | `anton/memory/reconsolidator.py`, `anton/core/memory/{cortex,hippocampus}.py` | `MigrationCrashSafe`, `GlobalIdentityWins` | Crash after line 1 creates `lessons.md` so `needs_reconsolidation()` returns `False` forever; unlocked `_move_project_identity` overwrites concurrently written global identity |
| 12 | [`SessionAndEpisodeStore.tla`](SessionAndEpisodeStore.tla) | `anton/core/memory/episodes.py`, `anton/memory/store.py` | `EpisodeFlushUnderLock`, `SessionIndexNoLostUpdate` | `EpisodicMemory.log()` releases `flock(LOCK_EX)` before buffered flush on `close()`; `SessionStore` unlocked `index.json` RMW drops concurrent sessions |
| 13 | [`TurnLivenessAndHandback.tla`](TurnLivenessAndHandback.tla) | `anton/core/llm/liveness.py`, `anton/core/session.py`, `anton/core/turn_cost.py` | `HandbackBeforeApology`, `BackgroundDetachedFromTurn`, `LateFinalizerIsolated`, `VerifierLatchCleanReprobe` | `retry_exhausted` apology omits `phase="handback"`; `_maybe_consolidate_scratchpads` spawns while tracker is still armed; abandoned Turn 1 `finally` clears Turn 2 `browser.used`; concurrent `_VerifierLatch` re-probe race |
| 14 | [`LocalBackendAndVault.tla`](LocalBackendAndVault.tla) | `anton/core/artifacts/backend_launcher.py`, `anton/core/datasources/data_vault.py` | `NoOrphanLocalBackend`, `VaultNoTempCollision`, `TurnKeyNoPermNegCache` | `CancelledError` / concurrent relaunch leaks untracked local backend; `LocalDataVault.save` collides on fixed `.tmp` path; `TurnKeyDataVault` permanently caches `None` on transient 5xx |

## Scope Boundaries (What TLA+ Intentionally Leaves Out)

- **Model bounds:** Each `.cfg` uses small finite constants (2 workers, 2 slots, 2–3 retries, discrete clocks). A passing model check proves the promise holds across 100% of interleavings at those bounds, not unbounded inputs.
- **Pure functional modules:** Stateless parsers, AST classifiers, schema validators, and list transformations (`connector_auth_rules.py`, `write_check.py`, `idle_scratchpad.py`, `repeated_calls.py`, `side_effect.py`, `contract.py`, `wire.py`, `history_store.py`) have no interleavings and are better verified with unit tests, property-based testing (Hypothesis), or theorem provers (Lean 4) rather than TLA+.

## Updating Specs When Code Changes

When changing any module listed above:
1. Update the corresponding `.tla` action comments/transitions if the protocol changed, and update `verified_against_commit` in `manifest.json` + this README.
2. When fixing one of the tracked current-code bugs in a follow-up PR, delete or convert the whole conform pair in `tests/test_formal_conform.py`, not only the marker. The fix also breaks the paired `*_matches_current_bug_model` test (it expects exit `12` against the `*Current_*.cfg`), so drop that test or turn it into a plain target-spec test that expects exit `0`, and remove the `@pytest.mark.xfail(strict=True, ...)` from the `*_against_target_spec` test. If the fix takes a different design from the spec, change the spec's canonical config in the same PR.
3. `scripts/check_formal_tla.py` pins each canonical config's `distinct_states` in `manifest.json`, and requires every mutation's property to be checked by that config. When a spec change moves the state count on purpose, update `distinct_states` in the same PR.
