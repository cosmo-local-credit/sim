# CLC Simulator Plan

## Purpose

This is the repository-wide engineering, integration, and release plan for the
CLC simulator. The simulator owns the reusable economic/world engine,
calibrated research workflows, and an independently runnable responsive
website usable on desktop and mobile-phone browsers. CLC-Bench
owns comparative treatments, orchestration, cost accounting, evaluation, and
cross-mechanism analysis, and may consume the simulator only through a stable,
versioned public contract.

`docs/regenbond_model_review_plan.md` remains the detailed Regenerative Bonds
paper/model issue register. Its scientific gates apply to paper-facing work,
but it is not the engineering roadmap for this repository.

Checkboxes are evidence-bearing. Mark an item `[x]` only after its acceptance
condition has passed. For partial work, leave it unchecked and add a dated
note. A smoke run demonstrates software health; it does not validate an
economic or paper claim.

## Current audited state — 2026-09-27

The audited base is `856ae4f936b96a4a6e880749db3767d87d7500f1` on `main`,
with intentional uncommitted packaging, CI, website, Docker, and test changes.
Do not reset or discard that working tree.

| Area | State at audit |
| --- | --- |
| Locked Python environment | Python 3.12, uv 0.12.19, `pyproject.toml`, and `uv.lock` exist in the working tree. |
| Local tests | 110 unit/AppTest tests passed in the working tree. |
| Package build | Wheel and source distribution built; the wheel contains the `sim` engine rather than the repo-level website assets. |
| Standalone site | All 11 tab bodies and current-workflow controls render headlessly; AppTest does not yet execute the subprocess workflows. The public calibration is bundled. |
| Mobile web | Required for release, but phone-width layout, touch controls, overflow, tables/charts, and bounded workflow usability have not yet been browser-verified. |
| Container | Non-root image, read-only source/calibration, confined writable runtime output, health endpoint, and UI caps were locally verified. |
| Calibration | An aggregate/anonymized public bundle and several checksum/config artifacts exist; automated privacy verification and end-to-end source/lock/schema provenance are incomplete. |
| Public engine contract | No supported `sim.api`, package CLI, schema handshake, checkpoint/restore, or replay contract exists. |
| Determinism | Seeds exist, but process-global Python/NumPy RNG use prevents a strong isolation guarantee for concurrent runs. |
| Events | The current in-memory event log can be bounded/truncated and is not a durable replay log. |
| Licensing boundary | `sim` is GPL-3.0-only; the CLC-Bench distribution/dependency decision is still open. |

Three documentation/evidence conflicts are blockers, not facts to average:

1. `README.md` says the full validation gate predates the 2026-05-25 update and
   must be rerun; `docs/regenbond_model_review_plan.md` says a post-update gate
   passed; the tracked summary reports a pass with a different diagnostic
   count. One provenance-backed canonical status is required.
2. The README, current batch wrapper/runbook, and tracked `publication_v2`
   README describe different scale/coupon/principal grids while using
   overlapping publication language. They must become distinct named,
   versioned profiles before any is called current or paper-canonical.
3. The Monte Carlo CLI defaults to a legacy scenario while the website and
   current-facing documentation default to validation/frontier workflows.
   Current and legacy behavior must be explicit and tested.

## Documentation clarification — 19 December 2026

- [x] Distinguish the simulator's rolling-window cap-in profile from the
  production balance-based incoming-swap credit limit in the README. Record
  pinned App/Core/Protocol references and the need to disclose direct-transfer
  assumptions when interpreting results. Documentation-only correction:
  no engine, calibration, result, test, schema, or deployment changed.

## Execution order

Complete Phase 0 first. Next establish an explicitly experimental v0 facade
and named-profile registry, then implement deterministic RNG, durable events,
replay, and a v1 contract candidate. Only after that should the website promise
concurrent run isolation through the same contract. Do not begin a new full
publication grid while Phase 0 evidence conflicts are unresolved.

## Phase 0 — Land and reconcile the audited baseline

- [ ] Review the existing Python 3.12/uv packaging, CI, AppTest, website, and
  container changes as an intentional baseline. Commit or land them only when
  the user explicitly requests or approves that action.
- [x] Audit the current website at representative phone viewports (at minimum
  360x800, 390x844, and 430x932); fix baseline horizontal page overflow,
  clipped controls, unreadable tables/charts, and unusable touch targets, and
  retain browser-level evidence. AppTest alone is not responsive-layout proof.
  - 2026-09-27: Chrome browser measurements at all three viewports found no
    page-level horizontal overflow. The site now uses 44px phone touch targets,
    a compact phone title, and contained horizontal scrolling for tabs, tables,
    and the fixed-width swap graph. Charts, pools, the sidebar, and a bounded
    25-tick graph workflow were exercised; exact metrics are retained in
    `docs/provenance/mobile_web_audit.json`.
- [x] Add a source-reference manifest that pins the relevant `protocol`,
  `clc-core`, `clc-app`, `docs`, RegenBonds, and calibration/export sources by
  commit or release; include network/address/block for deployed references.
  - 2026-09-27: Added `docs/provenance/source_references.json`. It separates the
    Gnosis v1.0.0 deployed implementation snapshot from current protocol,
    service, app, docs, and research commits; records all 19 documented
    creation addresses/transactions/blocks; and pins the dataset release,
    clean aggregate export inputs, exporter, and bundled calibration.
- [ ] Establish one machine-readable validation status record with the exact
  model commit, dirty state, dependency-lock hash, calibration hash, resolved
  config, scenario profile, seed set, run accounting, schema versions, and
  artifact hashes; reconcile the three conflicting prose claims against it.
  Never reconstruct or guess missing historical metadata: mark such evidence
  `historical_unverified` or `stale` and rerun the named profile to create the
  canonical record.
  - 2026-09-27: Added `docs/provenance/validation_status.json`; it reconciles
    the 22-versus-26 diagnostic conflict by marking the retained result
    `historical_unverified` and the current gate `stale`. A provenance-complete
    rerun is still required, so this item remains open.
  - 2026-09-27: New validation invocations now create and finalize a versioned
    `run_manifest.json` with commit/dirty fingerprints, lock/source/calibration
    hashes, resolved config, full seeds, run accounting, schemas, failures, and
    artifact hashes. The canonical item remains open until the approved full
    profile is run cleanly and deliberately reviewed.
- [x] Give every historical and planned frontier grid a unique profile ID and
  immutable definition. Decide explicitly which profile, if any, is
  paper-canonical; do not rewrite `publication_v2` as a different run.
  - 2026-09-27: Added `docs/provenance/regenbond_profiles.json` with distinct
    IDs for the frozen v2 grid, focused pilot, and planned expanded grid, and
    explicitly selected no paper-canonical profile.
  - 2026-09-27: Completed immutable definitions for all 18 named batch-wrapper
    jobs. The wrapper passes each profile ID to the runner, profile drift fails
    before simulation begins, and regression tests dry-run every named job.
    Full resolved engine configuration capture remains Phase 1 work.
- [ ] Make current versus legacy scenario selection explicit in CLI help,
  website labels, manifests, and tests. Decide whether the CLI requires a
  scenario or changes to a current default, with compatibility notes.
- [ ] Create an artifact map covering public inputs, current canonical
  summaries, superseded/legacy outputs, ignored run/shard/log data, and the
  root historical PDF.
- [x] Verify the existing
  `analysis/monte_carlo/bond_issuer_frontier_publication_v2/output_hashes.csv`
  before treating that directory as frozen evidence.
  - 2026-09-27: All 24 recorded sizes and SHA-256 hashes verified; the checksum
    file hash and the integrity/provenance distinction are recorded under
    `docs/provenance/` and covered by a regression test.
- [ ] Run a minimum release-inventory and prohibited-field/PII scan over the
  bundled calibration and container contents before landing the baseline;
  keep deterministic export and full schema/privacy gates in Phase 4.
- [ ] Audit references to `sim/core.py~`, `sim/engine.py~`, legacy outputs, and
  the root PDF before any removal; separately clean the accidental duplicate
  `.gitignore` patterns.
- [ ] Add a `doctor` check for supported Python/uv versions, lock freshness,
  required calibration files and checksums, output permissions, and accidental
  sibling/private-data dependence. Implement it as a reusable module or check
  that the Phase 1 CLI can expose rather than duplicating the logic.
- [x] Review `.github/workflows/docker-build.yml`: require the relevant tests
  before image publication and explicitly decide whether a push to `main` may
  publish to GHCR. Use build-only behavior until that policy is approved.
  - 2026-09-27: Publication is not approved. The workflow is manual,
    read-only, test-gated, and uses `push: false`; branch pushes cannot publish
    to GHCR. The ordinary Tests workflow retains build-only image coverage.
- [ ] Establish a minimally scoped, passing lint/format/type ratchet for new or
  changed modules, documenting legacy exclusions rather than hiding a mass
  rewrite in the baseline. Expand coverage in Phase 9.
- [ ] Re-run all baseline verification from a clean clone using only public
  repository contents and record the exact commands and results.
  - 2026-09-27: The intentional dirty worktree passed locked sync, compile,
    all 121 tests, wheel/sdist build, local Docker build and health check, and
    a bounded 2-run, 4-tick standalone software smoke. The smoke completed
    but, as expected at that deliberately undersized horizon, is not validation
    evidence. Clean clone and full baseline acceptance checks remain open.

Acceptance:

- Locked sync, compile, all tests, wheel/sdist build, Docker build, container
  health, and full-page headless rendering pass from a clean clone.
- The site and a bounded `sarafu_engine_validation` software smoke (2 runs, 4
  ticks, temporary output) run without a sibling checkout or private data.
- Validation status and profile names have one provenance-backed source of
  truth, or the incomplete historical record is explicitly stale and replaced
  by a provenance-complete rerun; conflicting prose is labeled or corrected.
- The existing publication checksums verify, and the minimum calibration and
  container privacy/release-inventory scan passes.
- Retained historical artifacts and removals have an explicit decision record.
- Baseline static checks pass, and no unapproved branch push can publish an
  image or release artifact.

## CLC-Bench treatment slice — 2026-09-27

- [x] Add the four named CPP treatment profiles and expose their resolved topology, information boundary, routing, public interfaces, mechanics, and controller-to-venue map.
- [x] Enforce controller authority separately from pools; central control spans all assigned venues while independent stewards cannot inspect or mutate peer private state.
- [x] Run all four profiles through one deterministic integer-unit treatment engine with versioned policy, exposure, commitment-credit, inventory, settlement, loss, takeover, and route events.
- [x] Add an `experimental_v0` capability/profile/request/result contract and `clc-sim` CLI for out-of-process CLC-Bench use.
- [x] Add a standalone **Research Treatments** website tab with profile presets and an authority/topology view, labeled as proposed research.
- [x] Add focused authority, fixed-policy equivalence, route-visibility, deterministic process, and headless website tests.

This completed slice does not close the broader Phase 1 or Phase 2 facade work: general validated config, reset/step, checkpoints, durable replay events, and promotion to a v1 candidate remain open. The repository is still based on `856ae4f936b96a4a6e880749db3767d87d7500f1` with intentional uncommitted work until the user requests a commit.

## Phase 1 — Experimental facade, profile registry, and CLI v0

- [ ] Define a small supported `sim.api` facade for configuration validation,
  reset, step, bounded run, and snapshot/export. Label this surface v0 and
  experimental until the determinism and correctness gates pass.
- [ ] Move supported scenario construction into a package-level named-profile
  registry shared by API, CLI, website, and runners. Each profile records its
  ID/version, current or legacy status, defaults, semantics, and source refs.
- [ ] Add a `clc-sim` package CLI that exposes the Phase 0 `doctor` logic plus
  `validate-config`, `run`, `inspect`, and `version`/capabilities commands.
- [ ] Introduce versioned v0 configuration, capability, and result-envelope
  schemas with explicit units and field semantics. Durable event/state/replay
  schemas belong to Phase 2.
- [ ] Provide structured errors and exit codes. Unknown fields, unsupported
  schema versions, invalid paths, and missing calibration must fail clearly.
- [ ] Make the resolved configuration serializable and include every default
  and derived value that can affect a run.
- [ ] Remove implicit dependence on repository layout or automatically detected
  sibling directories from the public path.
- [ ] Add API/CLI conformance fixtures and package-install smoke tests outside
  the repository checkout.

Acceptance:

- API and CLI fixtures produce the same resolved config and result envelope
  for a bounded run.
- Unsupported schema versions and fields fail with documented errors.
- The installed package works from outside the checkout using only declared
  inputs; API, CLI, website, and runner resolve named profiles identically.
- The contract is visibly marked experimental v0. Incompatible changes update
  its schema/capability identifier and conformance fixtures rather than being
  passed off as stable v1 behavior.

## Phase 2 — Determinism, durable artifacts, replay, and v1 candidate

- [ ] Replace process-global RNG seeding/use with injected, per-run named or
  counter-based streams; document seed derivation and stream ownership.
- [ ] Store versioned append-only JSONL events with stable identifiers and all
  externally observable state transitions, including rejected/failed actions.
- [ ] Define canonical state serialization and hashing, including a deliberate
  float precision/tolerance policy and the exact canonical/non-canonical field
  boundary.
- [ ] Add atomic checkpoints and restore/resume without duplicating or skipping
  ticks, events, or runs.
- [ ] Write a top-level run manifest containing commit and dirty state,
  platform, Python/uv versions, dependency-lock hash, resolved config/profile,
  seed streams, source/calibration hashes, schema versions, status, failures,
  retries, exclusions, and artifact hashes.
- [ ] Add versioned event, state, run-manifest, and result schemas plus CLI/API
  checkpoint, restore, and replay operations.
- [ ] Namespace artifacts whenever engine, config, schema, or calibration
  versions change; never overwrite frozen publication evidence.
- [ ] Promote v0 to a v1 candidate only after all Phase 2 acceptance evidence
  passes; final supported-v1 promotion waits for Phase 5 correctness review.

Acceptance:

- On the same supported platform, repeated runs in separate processes and
  concurrent cohorts produce byte-identical canonical state, event, and result
  payloads for the same config and seed. Timestamps, wall/performance data,
  absolute paths, and environment provenance remain recorded but outside the
  canonical hash.
- Replay and checkpoint/resume reach the same canonical final-state and event
  hashes as uninterrupted execution.
- Changing one named seed leaves every other stream's random draw sequence
  unchanged; downstream economic outcomes may still propagate across domains.
- Interrupted and failed runs remain inspectable and resumable, and the v1
  candidate passes API/CLI/schema conformance fixtures.

## Phase 3 — Standalone website contract

- [ ] Refactor Streamlit into a thin client over the same v1-candidate service
  used by the CLI; keep model and accounting rules in `sim/`.
- [ ] Cover every tab, default preset, current workflow, and current/legacy
  label with headless tests; actually launch bounded validation and frontier
  jobs rather than checking controls only.
- [ ] Prove UI-to-CLI configuration equivalence with a bounded workflow whose
  resolved config and canonical result hash match.
- [ ] Give each session/run an isolated output namespace; prevent cross-session
  state, cache, RNG, or file collisions.
- [ ] Add truthful progress, cancellation, timeout, and failure states for
  synchronous or queued long jobs. Preserve partial/failure records.
- [ ] Keep repo-local output as the standalone default and require an explicit
  destination for external manuscript workspaces.
- [ ] Document local uv, Docker, hosted, persistence, and recovery workflows.
- [ ] Keep the complete current workflow usable on phone browsers: responsive
  navigation and controls, touch-friendly targets, no page-level horizontal
  overflow, contained scrolling for wide data, readable charts, and progress,
  cancellation, failure, and artifact-download states that do not depend on
  hover or a physical keyboard.

Acceptance:

- A fresh clone launches locally and in the non-root container with no sibling
  repo or private data.
- AppTest renders all tabs, executes bounded current workflows, and one bounded
  UI/CLI-equivalent workflow matches by resolved-config and canonical-result
  hash.
- Browser-level tests pass at 360x800, 390x844, and 430x932 without page-level
  horizontal overflow or clipped primary controls; core navigation, a bounded
  run, progress/failure handling, and artifact access remain usable by touch.
- Output-root, request-cap, session/RNG isolation, failure, and cancellation
  tests pass.

## Phase 4 — Calibration integrity and privacy

- [ ] Version the calibration schema, cohort definition, time window, units,
  and export method; add a bundle manifest with file checksums.
- [ ] Validate required files, columns, types, units, ranges, and cross-file
  counts before a calibrated run; fail closed on missing or modified inputs.
- [ ] Make public export deterministic and record private-source provenance
  locally without leaking identities, raw rows, text, addresses, precise/raw
  GPS, linkage geography, or unsafe small cells. Documented coarse aggregate
  cohort geography such as Kenya remains permitted.
- [ ] Add automated privacy/PII and allowlist checks for the public bundle and
  container/release inventory.
- [ ] Distinguish empirical observations, calibrated behavioral proxies,
  scenario assumptions, and uncalibrated overrides in schemas and reports.
- [ ] Tie validation/frontier artifacts to calibration and model versions and
  automatically mark mismatched gates stale.

Acceptance:

- Two exports from the same approved source produce the same public bundle
  hash.
- Modified or incomplete bundles fail before simulation begins.
- Privacy checks find no prohibited raw/linkage fields.
- Every paper-facing artifact traces to bundle, model, profile, config, and run
  hashes plus an explicit validation status.

## Phase 5 — Engine correctness and semantic profiles

- [ ] Add conservation/accounting, non-negativity, credit/limit,
  failure-atomicity, route-locality, fee/waterfall, debt, redemption, and bond
  service invariant/property tests.
- [ ] Publish a semantic difference ledger for deployed protocol behavior,
  current service behavior, proposed/research CPP, generic simulator behavior,
  and historical RegenBonds mechanisms.
- [ ] Ensure private wallets cannot become intermediate route/clearing venues
  and that no undeclared global planner or private-state oracle is available.
- [ ] Characterize large modules before splitting `sim/engine.py`, the
  RegenBond runner, or large test modules along explicit domain boundaries.
- [ ] Preserve supported historical fixtures or move changed behavior to a new
  versioned namespace with migration notes.
- [ ] Promote the v1 candidate to the supported v1 contract only after the
  correctness, semantic-profile, and historical-compatibility review passes.
- [ ] Work through the applicable scientific priorities and Paper Integration
  Gate in `docs/regenbond_model_review_plan.md`.

Acceptance:

- Randomized invariant suites pass across all supported profiles.
- Intentional semantic deviations are explicit and machine-readable.
- Historical fixtures remain hash-stable or have reviewed versioned migration
  records; no result silently changes meaning.

## Phase 6 — CLC-Bench boundary

- [ ] Resolve and document the GPL-3.0 distribution/dependency boundary. Until
  then, use the versioned CLI and artifacts rather than a direct dependency.
- [ ] Add a capability/schema handshake and stable adapter fixtures.
- [ ] Keep benchmark treatments, paired seeds, orchestration, model/tool cost
  accounting, and cross-condition analysis in CLC-Bench.
- [ ] Require CLC-Bench to pin the exact simulator commit/release, semantic
  profile, schema version, dependency lock, and calibration hash.
- [ ] Verify cohort isolation: no state, wallet history, output, RNG, memory, or
  hidden message leakage across benchmark conditions.

Acceptance:

- The CLC-Bench adapter imports no simulator internals and runs two isolated,
  deterministic cases solely through the public contract.
- Incompatible capabilities or schemas fail before a run.
- The simulator website continues to run unchanged without CLC-Bench.

## Phase 7 — Performance and operational resilience

- [ ] Establish representative `current` and `connected_2x` baselines before
  optimization, recording wall time, CPU, peak RSS, event/artifact size, and
  resolved caps.
- [ ] Profile first; preserve semantic equivalence and deterministic artifacts
  through each optimization.
- [ ] Test parallel cohort isolation, cache correctness, bounded event/memory
  retention, cancellation, partial aggregation, and forced interruption/resume.
- [ ] Label caps, pruning, sampling, or approximations in manifests and reports.
- [ ] Set regression budgets from measured baselines rather than arbitrary
  promises.

Acceptance:

- A checked-in benchmark command and versioned baseline report exist.
- Parallel runs show no RNG, state, cache, or output collisions.
- Forced interruption resumes without duplicate/missing runs, and CI smoke
  remains within documented resource ceilings.

## Phase 8 — Security and public deployment

- [ ] Threat-model untrusted configuration, path, upload/query, artifact, and
  compute-exhaustion inputs.
- [ ] Harden traversal, symlink, output-root, subprocess, archive, and file-size
  handling with adversarial tests.
- [ ] Keep the image non-root and source/calibration read-only, with a dedicated
  writable run sandbox and enforced time, memory, process, run, tick, and
  concurrency limits.
- [ ] Decide and document authentication, authorization, rate limits, queueing,
  persistence, retention, backup, and operational ownership before public
  exposure.
- [ ] Generate an SBOM, scan dependencies and the image, and verify no secret,
  private calibration, raw participant data, or unintended output ships.

Acceptance:

- Traversal, symlink, cap, timeout, and concurrent-session security tests pass.
- Release inventory/privacy checks pass and no high/critical vulnerability is
  left unaccepted without a documented decision.
- The deployment has an explicit operating and incident-recovery policy.

## Phase 9 — CI, compatibility, and releases

- [ ] Add lint, formatting, and type checks appropriate to the characterized
  codebase without hiding behavior changes in a mass rewrite.
- [ ] Test supported Python versions, deterministic/replay contracts, schema
  compatibility, package installation, clean standalone operation, desktop and
  mobile browser viewports, and Docker health in CI.
- [ ] Define SemVer and schema-version policies plus deprecation and migration
  rules.
- [ ] Publish immutable commit/version image tags, wheel/sdist, schemas,
  checksums, SBOM/provenance, changelog, and migration notes.
- [ ] Update the CLC-Bench pin only after the simulator release and adapter
  conformance checks pass.

Acceptance:

- Protected CI is green from a clean clone.
- Release artifacts verify against checksums, install and run independently,
  and report exact source, lock, schema, profile, and calibration versions.
- Breaking public-contract changes require an explicit major/schema version.

## Phase 10 — Frozen research and publication releases

- [ ] Freeze hypotheses, estimands, comparison profiles, configs, calibration,
  model version, seeds, exclusions, and stopping rules before full runs.
- [ ] Execute staged validation, pilot, and publication jobs while retaining
  every failure, timeout, exclusion, and retry in the run record.
- [ ] Review surprising outputs and failed assumptions before interpreting
  aggregate results; keep observation, inference, and speculation separate.
- [ ] Rebuild every table and figure from immutable raw artifacts through one
  documented command or workflow.
- [ ] Update the paper and public docs only after version-matched validation and
  artifact review pass; retain non-causal limitations and negative results.

Acceptance:

- An independent clean-clone reproduction rebuilds reported aggregates and
  hashes, or meets a predeclared platform-tolerant numeric equivalence policy.
- Reproducing reported simulator results from the bundled public calibration
  needs no private data or sibling checkout. Re-exporting that calibration
  from its private empirical sources is explicitly outside this claim.
- The release contains full provenance, run accounting, failure records,
  privacy checks, limitations, and immutable checksums.
