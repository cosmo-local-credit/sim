# Phase 0 Validation And Profile Provenance

The machine-readable sources of truth for the Phase 0 audit are:

- `validation_status.json` for the current validation decision and the retained
  historical claims;
- `regenbond_profiles.json` for versioned validation/frontier batch profiles;
- `mobile_web_audit.json` for browser-measured phone layout and interaction
  evidence;
- `source_references.json` for exact deployed, current-service, documentation,
  research, dataset-release, export-logic, and bundled-calibration pins.

## Source-reference decision

The deployed protocol snapshot is Gnosis Mainnet chain ID 100 at protocol
release `v1.0.0` and commit
`94e52d06d848e328fecd0999e7d28460381469db`. The manifest records the 19
documented implementation/plain-contract addresses plus their creation
transactions and blocks. Those coordinates do not claim to enumerate every
configured proxy, registry entry, upgrade, or current service dependency.

Current protocol, service, application, white-paper, and RegenBonds sources
are pinned separately by commit. The RegenBonds checkout was dirty during the
audit, so only its pinned commit and clean tracked calibration-export input
paths are authoritative. Uncommitted manuscript/package changes are excluded.
The public empirical dataset is pinned by its Zenodo version DOI, while its
archive checksum remains explicitly unverified in this Phase 0 audit.

## Current decision

As of 2026-09-27, there is no provenance-complete validation pass for the
current simulator and no selected paper-canonical frontier profile.

The tracked
`analysis/monte_carlo/engine_validation/engine_validation_summary.csv` reports
a 100-run, 260-tick pass with 32 binding pass rows and 26 diagnostic rows. It
does not record the model commit or dirty state, dependency-lock hash,
calibration hash, resolved configuration, complete seed set, schema versions,
or hashes for the underlying run artifacts. The file first appeared in commit
`08e5c6ff7c0f2d78f12a6e20597a8b365dd74179`, but that is not evidence that the
run used that exact clean commit. Later model changes also make it stale for
the current code. The specialist review plan's former claim of 22 diagnostic
rows conflicts with the tracked summary and has no separate provenance record.

The retained result is therefore `historical_unverified`, while the canonical
current validation status is `stale`. It must not gate a paper-facing claim.
A new `sarafu-engine-validation-full-v1` run must write the complete provenance
listed in `validation_status.json` before the status can become `pass`.

## Validation run manifests

Every new `sarafu_engine_validation` invocation writes `run_manifest.json` in
its selected output directory. Before trajectories begin, the manifest is
written with status `running` and records the model commit plus privacy-safe
dirty-state fingerprints, dependency-lock hash, source-reference record,
calibration file hashes, normalized arguments, complete derived seed list,
the fully resolved `ScenarioConfig`, and schema versions. On normal completion
it records completed, failed, retried, timed-out, excluded, and unaccounted run
counts; hashed failure identities; validation status; and hashes for every
retained output and shard artifact.

The manifest compares an explicitly supplied profile with that immutable
definition; an unbound direct validation run is characterized against
`sarafu-engine-validation-full-v1` without being silently promoted to it. An
undersized smoke, altered profile, dirty worktree run, incomplete execution,
or non-pass result is never paper-eligible.
Even a paper-eligible manifest does not mutate `validation_status.json`;
promoting the canonical status requires deliberate artifact review.

## Profile decision

Profile IDs and their referenced argument-set IDs are immutable definitions.
Changing a scale, grid, mechanism flag, seed policy, horizon, or other defined
field requires a new ID; it must not silently change an existing definition.
All 18 named jobs in `scripts/run_regenbond_remote_batch.sh` now map to an
explicit profile. The wrapper passes that ID to the runner, which refuses an
unknown profile or any mismatch in the registered arguments before simulation
work begins. Direct runner invocations may omit `--profile-id` only for
explicitly exploratory work.

- `bond-issuer-frontier-publication-v2-historical` identifies the frozen
  8-by-8 grid under
  `analysis/monte_carlo/bond_issuer_frontier_publication_v2/`.
- `bond-issuer-frontier-focused-pilot-v1` identifies the current-scale focused
  pilot in the batch wrapper.
- `bond-issuer-frontier-expanded-grid-v1` identifies the newer planned
  current-scale 13-by-10 grid in the batch wrapper.

The historical v2 run is not rewritten as either newer profile. No profile is
paper-canonical until a provenance-complete validation rerun and the applicable
pilot/publication review pass.

## Mobile website audit

The standalone Streamlit site was exercised with Chrome DevTools mobile
emulation at 360x800, 390x844, and 430x932, plus a 1440x1000 desktop
regression. The retained `mobile_web_audit.json` records exact client and
scroll widths, touch-target sizes, tab scrolling, chart/table sizing, the open
sidebar, and a swap graph produced by a bounded 25-tick UI smoke. All phone
viewports had document scroll width equal to client width. Primary actions,
number inputs, and number steppers measured at least 44 CSS pixels; tabs,
tables, and the fixed-size swap graph scroll within their own containers.

This is browser-level layout evidence, not a production-readiness claim.
Authentication, rate limits, job isolation, cancellation, persistence, and
operational policy remain future deployment work.

## Frozen evidence check

On 2026-09-27, all 24 entries in
`analysis/monte_carlo/bond_issuer_frontier_publication_v2/output_hashes.csv`
matched both their recorded byte sizes and SHA-256 hashes. The checksum file's
own SHA-256 is
`49992f7f6c55e880e06b7902095cec32b60bf85ddb76d0adc8220cdf1c50d11b`.
This verifies file integrity only; it does not fill the missing run provenance
or make the historical profile current.

## Audit verification

The 2026-09-27 dirty-worktree audit ran the repository-pinned uv 0.12.19 and
Python 3.12 environment with these canonical commands:

```bash
uv sync --locked
uv run --frozen python -m compileall -q app.py sim scripts
uv run --frozen python -m unittest discover -s tests -v
uv build --no-build-isolation
docker build -t clc-sim:phase0-local .
git diff --check
```

Compile, all 125 tests (including full-page AppTest), wheel/sdist build, the
local image build, and whitespace checks passed. The latest local-only image,
`clc-sim:phase0-mobile-profile-local`, returned `ok` from its Streamlit health
endpoint. No image was pushed.

A bounded software-health smoke used scenario `sarafu_engine_validation`, 2
runs, 4 weekly ticks, base seed 1 (derived run seeds 2 and 3), one worker, and
the bundled public calibration, writing only to
`/tmp/clc-phase0-validation-smoke`. It completed both runs and reported 28
binding passes, 1 review, 3 failures, and 26 diagnostics. As expected for this
deliberately undersized smoke, its aggregate status was `fail`; it is not
validation evidence and does not change the canonical `stale` status.

A second one-run, one-tick software-health smoke at base seed 1 verified the
new run-manifest lifecycle in `/tmp/clc-phase0-manifest-smoke-20260927-v2`.
Its derived seed was 2 and its validation status was `fail`, as expected for
the deliberately inadequate horizon. The finalized manifest recorded the
correct 29-file calibration checksum, verified hashes for all 24 retained
files, contained no absolute workstation paths, remained non-paper-eligible,
and counted a deliberate repeat execution as one retry. The local container
build included only the required provenance documentation subtree and its
Streamlit health endpoint returned `ok`.
