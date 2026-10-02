# AGENTS.md

## Mission

Build and maintain the public CLC simulator as both:

1. an independently runnable Streamlit website and container; and
2. a reproducible economic simulation engine exposed through a stable,
   versioned boundary that CLC-Bench can use.

Make assumptions, uncertainty, failure, and counterevidence visible. Do not
assume CLC, CPP, NOAM, or Regenerative Bonds succeeds. The simulator models
explicit mechanisms; it is not evidence that those mechanisms are deployed,
field-proven, or causally effective.

This repository is GPL-3.0-only. Keep the distribution boundary with consumers
such as CLC-Bench explicit until their licensing and integration approach is
decided.

## Working rule

Read only the material relevant to the task, but read that material fully
before making broad changes:

- Overall sequencing and acceptance criteria: `PLAN.md`
- Local setup and user-facing model overview: `README.md`
- Core configuration and model behavior: `sim/config.py`, `sim/core.py`,
  `sim/engine.py`, `sim/router.py`, `sim/metrics.py`
- Paper-facing model issues and validation gates:
  `docs/regenbond_model_review_plan.md`
- Remote and long-running batch operations:
  `docs/regenbond_remote_batches.md`
- Public calibration semantics: `analysis/sarafu_calibration/README.md`
- Frozen publication evidence:
  `analysis/monte_carlo/bond_issuer_frontier_publication_v2/README.md`
- Website and packaging: `app.py`, `pyproject.toml`, `Dockerfile`,
  `.dockerignore`, and `.github/workflows/`

The root `PLAN.md` is the repository engineering and integration roadmap.
`docs/regenbond_model_review_plan.md` remains the specialist paper/model issue
register; do not use it as a substitute for the repository plan.

## Source authority and profiles

Do not blend deployed behavior, current service behavior, public proposals,
and research mechanisms into one implicit definition of CLC. When sources
conflict, record the difference and resolve it for the named profile:

1. A pinned deployment snapshot and the matching pinned `protocol` source and
   tests define deployed contract semantics.
2. Pinned `clc-core` and `clc-app` commits define current service, API, and UX
   behavior.
3. The canonical white-paper sources in `docs` define public terminology and
   proposed behavior, subject to implementation verification.
4. This repository defines only its explicitly named simulation profiles and
   modeled behavior.
5. `RegenBonds` supplies historical research, calibration provenance, and
   paper-specific mechanisms; it does not define generic CPP semantics.
6. CLC-Bench defines benchmark treatments, orchestration, evaluation, and
   cross-mechanism comparison; it does not redefine simulator accounting.

Pin references by commit or release and, for deployed contracts, by network,
address, and block where relevant. A branch name such as `master` or `develop`
is not reproducible provenance. Keep deployed/current/research profiles
distinct, and never present a simulator extension as deployed behavior.

The PDF stored at the repository root is a tracked d25 reference snapshot
whose retention and external references still require the Phase 0 audit. It is
not editable source authority; the canonical white-paper source belongs to the
`docs` repository.

Treat `protocol`, `clc-core`, `clc-app`, `docs`, `RegenBonds`, `eth-tracker`,
and `clc-bench` as read-only references during simulator work unless the
current task explicitly includes changes to them. Never alter a sibling repo
as an incidental simulator fix.

## Architecture boundaries

- `sim/` owns reusable configuration, state, accounting, routing, settlement,
  metrics, and simulation behavior. It must not depend on Streamlit,
  benchmark-specific orchestration, sibling checkouts, or UI subprocesses.
- `app.py` is the independently runnable presentation and job-launch layer.
  Keep economic rules out of it and retain headless coverage for every tab and
  current workflow.
- `scripts/` owns reproducible experiment, calibration, batch, and artifact
  workflows. Scripts must not become the only location of hidden engine
  semantics.
- `analysis/sarafu_calibration/` is the bundled aggregate/anonymized public
  input used by a standalone clone. Its privacy claims still require the
  automated verification tracked in `PLAN.md`.
- Runtime results go to an explicit run-specific output directory. Tests and
  ordinary UI runs must not overwrite tracked validation or publication
  evidence.
- The Python wheel contains the reusable engine. The repository and container,
  not the wheel, are the complete website distribution.

Build a small, documented `sim.api` facade and versioned CLI/artifact contract
rather than exposing internal classes accidentally. CLC-Bench must not import
private helpers, runner internals, or UI code, and the simulator must not
import CLC-Bench. Until the GPL boundary is explicitly resolved, prefer an
out-of-process versioned CLI plus JSON/JSONL artifacts for CLC-Bench.

## Scientific integrity

1. Never manufacture results, fill missing cells with guesses, silently drop
   failed or timed-out runs, or select favorable seeds after inspection.
2. Record the resolved configuration, scenario/profile, seed and seed-stream
   derivation, code commit and dirty state, source-reference commits,
   dependency-lock hash, calibration identity/hash, schema versions, run
   status, exclusions, and artifact hashes.
3. Preserve the model-review labels exactly: `observed`, `calibrated proxy`,
   `scenario parameter`, `validation result`, and `counterfactual result`.
   Do not turn a proxy or modeled outcome into a field fact.
4. Use matched seeds, budgets, horizons, and baselines for causal comparisons.
   Change one institutional mechanism at a time; label bundled comparisons as
   ecological rather than causal.
5. Preserve raw/shard outputs and failure reasons outside Git as needed.
   Derived summaries must be reconstructible from the retained run record.
6. Treat routing, productive-credit feedback, debt recovery, redemption,
   affinity, and demand rules as declared mechanisms or proxies, not empirical
   truth.
7. Keep issuer obligations, pool liquidity, voucher obligations, recovered
   stable, fee cash, and bond service distinct. Do not hide a pool guarantee,
   automatic bailout, or global planner in the accounting.
8. Pools are autonomous. Routers may use only the information declared public
   for the selected profile. Perfect global or private state must be an
   explicit experimental condition, never an accidental advantage.
9. Producer, consumer, issuer, and bondholder wallets are private source/sink
   wallets unless a scenario explicitly says otherwise. Do not silently turn
   them into routable pools or clearing venues.
10. Smoke runs establish software health only. Do not promote a paper claim
    until the exact model, calibration, and configuration pass the staged
    validation and Paper Integration Gate in
    `docs/regenbond_model_review_plan.md`.
11. Add invariant and regression tests when accounting, routing, settlement,
    artifact schemas, calibration logic, or reported metrics change.
12. Changing accounting, calibration, topology, routing, dependency versions,
    or RNG behavior invalidates affected evidence until validation, pilot, and
    publication stages are rerun as required.

## Calibration, privacy, and artifact safety

- Never commit `RegenBonds/cleaned_data/`, row-level source records, addresses,
  report text, GPS data, participant identifiers, secrets, keys, local
  environments, or uncontrolled large outputs.
- The bundled calibration is documented and intended as a privacy-safe
  aggregate input, but automated verification is not yet complete. It lets the
  public simulator run independently; it does not make the private-source
  derivation independently reproducible. State both limitations in claims.
- Calibration exports need a versioned schema, cohort/window definition,
  source and export provenance, privacy checks, and checksums. Missing or
  modified required inputs must fail clearly rather than trigger guessed
  defaults.
- Treat tracked engine-validation and publication directories as evidence.
  Regenerate them only with a documented command/profile, full provenance,
  privacy review, checksum refresh, and deliberate review of failures and
  changed claims.
- Never use `git add -f` on a whole result directory. Commit only deliberately
  curated, privacy-safe aggregates and their provenance/checksum files.
- Do not delete or overwrite historical outputs, the root PDF, or tracked
  backup files until their references and retention purpose have been audited
  and the removal is explicitly in scope.
- Keep current, superseded, and legacy artifacts visibly labeled. A new run
  gets a new profile/version or run directory; it does not inherit an old
  artifact's authority by reusing its name.

## Standalone website and deployment

- A fresh public clone must run using the bundled calibration, with no sibling
  checkout, private dataset, or workstation-specific path.
- Repo-local output is the stable default. External manuscript or sibling
  output paths must be explicit; do not auto-select them merely because a
  directory exists on one machine.
- Current and legacy scenarios must be unmistakably labeled in the UI, CLI,
  manifests, and outputs. Avoid defaults that silently launch a legacy model.
- Keep output-root confinement, server-side run/tick caps, non-root container
  execution, read-only code/calibration inputs, and a dedicated writable
  runtime directory.
- The current synchronous site is suitable for controlled use. Do not call it
  production-ready until authentication, request/rate limits, job isolation,
  cancellation, time/memory/process limits, persistence, and operational
  policy are implemented and tested.
- Treat image/package publication and deployment as external state changes.
  CI must not publish merely because a branch was pushed unless the tested
  release policy explicitly authorizes that behavior.

Never transact, deploy contracts, move funds, or use a private key without
explicit human approval in the current task.

## Current documentation

For questions or code involving a library, framework, SDK, API, CLI tool, or
cloud service, use Context7 even when the API seems familiar:

1. Resolve the library ID using the library name and the full task question,
   unless an exact `/org/project` ID was supplied.
2. Select the best authoritative and version-appropriate result.
3. Query its documentation with the specific full question.
4. Implement against the retrieved documentation.

Do not use Context7 for simulator business logic, ordinary refactoring,
scripts written from scratch, code review, or general programming concepts.
For OpenAI APIs, Codex, or the Agents API, use the official OpenAI developer
documentation MCP server.

## Canonical commands

Use Python 3.12, uv 0.12.19, and the checked-in `uv.lock` as the canonical
environment:

```bash
uv sync --locked
uv run --frozen streamlit run app.py
uv run --frozen python -m unittest discover -s tests -p 'test_app.py' -v
uv run --frozen python -m unittest discover -s tests -v
uv run --frozen python -m compileall -q app.py sim scripts
uv build --no-build-isolation
docker build -t clc-sim:local .
git diff --check
```

Use a temporary or explicitly named untracked output directory for experiment
smokes. Do not start remote, full-validation, publication, or other expensive
batch jobs unless the task explicitly requests them and the intended output
and retention policy are clear.

## Change and completion discipline

- Preserve existing user changes. Never reset, clean, or rewrite a dirty work
  tree to make it convenient.
- Prefer small explicit modules and characterization tests before splitting
  large engine or runner files.
- Run the narrowest relevant test while iterating, then the complete
  CI-equivalent local suite before declaring a plan slice complete.
- Keep code, website behavior, CLI/API and artifact schemas, README semantics,
  and plan status synchronized.
- Work through `PLAN.md`. Mark `[x]` only after the stated acceptance evidence
  exists; leave partial work unchecked and add a dated note.
- Report commands run, outputs or evidence changed, exact scenario/config/seed
  for simulations, and anything not verified.
