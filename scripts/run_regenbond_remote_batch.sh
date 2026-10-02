#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

JOB="${1:-validation-full}"
PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x ".venv/bin/python" ]]; then
    PYTHON_BIN=".venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

CALIBRATION_DIR="${CALIBRATION_DIR:-analysis/sarafu_calibration}"
OUTPUT_ROOT="${OUTPUT_ROOT:-analysis/monte_carlo}"
WORKERS_VALUE="${WORKERS:-${MONTE_CARLO_WORKERS:-auto}}"
PARTIAL_AGGREGATE_STRIDE_VALUE="${PARTIAL_AGGREGATE_STRIDE:-1}"
MONTE_CARLO_EXTRA_ARGS=(
  --workers "$WORKERS_VALUE"
  --partial-aggregate-stride "$PARTIAL_AGGREGATE_STRIDE_VALUE"
)
if [[ -n "${SHARD_DIR:-}" ]]; then
  MONTE_CARLO_EXTRA_ARGS+=(--shard-dir "$SHARD_DIR")
fi
case "${RESUME:-1}" in
  0|false|FALSE|no|NO)
    MONTE_CARLO_EXTRA_ARGS+=(--no-resume)
    ;;
  *)
    MONTE_CARLO_EXTRA_ARGS+=(--resume)
    ;;
esac

append_optional_arg() {
  local env_name="$1"
  local cli_name="$2"
  local value="${!env_name:-}"
  if [[ -n "$value" ]]; then
    MONTE_CARLO_EXTRA_ARGS+=("$cli_name" "$value")
  fi
}

append_optional_arg MAX_HOPS --max-hops
append_optional_arg NOAM_MAX_HOPS --noam-max-hops
append_optional_arg NOAM_OVERLAY_ENABLED --noam-overlay-enabled
append_optional_arg NOAM_CLEARING_ENABLED --noam-clearing-enabled
append_optional_arg NOAM_CLEARING_STRIDE_TICKS --noam-clearing-stride-ticks
append_optional_arg NOAM_CLEARING_MAX_CYCLES --noam-clearing-max-cycles
append_optional_arg NOAM_CLEARING_MAX_HOPS --noam-clearing-max-hops
append_optional_arg NOAM_CLEARING_EDGE_CAP_PER_ASSET --noam-clearing-edge-cap-per-asset
append_optional_arg DECISION_BASED_ACTIVITY_ENABLED --decision-based-activity-enabled
append_optional_arg REPEAT_PARTNER_ROUTE_SHARE --repeat-partner-route-share
append_optional_arg AFFINITY_BUDDY_MIN_COUNT --affinity-buddy-min-count
append_optional_arg SWAP_SUSTAIN_MAX_EXTRA_ATTEMPTS --swap-sustain-max-extra-attempts
append_optional_arg SWAP_SUSTAIN_MAX_ROUNDS --swap-sustain-max-rounds
append_optional_arg SWAP_SUSTAIN_ATTEMPTS_PER_MISSING_SWAP --swap-sustain-attempts-per-missing-swap
append_optional_arg VOUCHER_FEE_CONVERSION_MAX_SWAPS_PER_EPOCH --voucher-fee-conversion-max-swaps-per-epoch
append_optional_arg VOUCHER_FEE_CONVERSION_MAX_USD_PER_EPOCH --voucher-fee-conversion-max-usd-per-epoch
append_optional_arg VOUCHER_SETTLEMENT_MODE --voucher-settlement-mode
append_optional_arg ISSUER_PAYMENT_STRIDE --issuer-payment-stride
append_optional_arg POOL_CLEARING_STRIDE --pool-clearing-stride
append_optional_arg PRODUCER_DEBT_MATURITY_TICKS --producer-debt-maturity-ticks
append_optional_arg PRODUCER_DEBT_PRESSURE_PERIOD_TICKS --producer-debt-pressure-period-ticks
append_optional_arg PRODUCER_DEBT_PRESSURE_CAPACITY_SHARE --producer-debt-pressure-capacity-share
append_optional_arg PRODUCER_DEBT_PRESSURE_PREPAY_SHARE --producer-debt-pressure-prepay-share
append_optional_arg PRODUCER_DEBT_PRESSURE_MIN_SWAP_USD --producer-debt-pressure-min-swap-usd
append_optional_arg PRODUCER_DEBT_ATTENTION_CROWDOUT_SCALE --producer-debt-attention-crowdout-scale
append_optional_arg PRODUCER_DEBT_ATTENTION_CROWDOUT_MAX_SHARE --producer-debt-attention-crowdout-max-share
append_optional_arg PRODUCER_DEBT_ATTENTION_REFERENCE_USD --producer-debt-attention-reference-usd
append_optional_arg PRODUCER_DEBT_ATTENTION_MIN_PRESSURE_USD --producer-debt-attention-min-pressure-usd
append_optional_arg PRODUCER_BOND_ASSESSMENT_PRESSURE_SCALE --producer-bond-assessment-pressure-scale
append_optional_arg PRODUCER_ACTIVITY_COMPOSITION_SHIFT_SCALE --producer-activity-composition-shift-scale
append_optional_arg PRODUCER_ACTIVITY_COMPOSITION_SHIFT_MAX_SHARE --producer-activity-composition-shift-max-share
append_optional_arg PRODUCER_ACTIVITY_COMPOSITION_SHIFT_MIN_PRESSURE_USD --producer-activity-composition-shift-min-pressure-usd
append_optional_arg PRODUCER_ACTIVITY_COMPOSITION_SHIFT_TO_V2S_SHARE --producer-activity-composition-shift-to-v2s-share
append_optional_arg PRODUCER_ACTIVITY_COMPOSITION_OWN_VOUCHER_STABLE_PROBABILITY_MAX --producer-activity-composition-own-voucher-stable-probability-max
append_optional_arg PRODUCER_DEBT_PENALTY_RATE_PER_PERIOD --producer-debt-penalty-rate-per-period
append_optional_arg ORDINARY_OWN_VOUCHER_STABLE_BORROWING_PROBABILITY --ordinary-own-voucher-stable-borrowing-probability
append_optional_arg PRODUCTIVE_CREDIT_DEBT_RETURN_SCHEDULE --productive-credit-debt-return-schedule
append_optional_arg PRODUCER_DEBT_CAPACITY_SOFT_THRESHOLD --producer-debt-capacity-soft-threshold
append_optional_arg PRODUCER_DEBT_CAPACITY_HARD_THRESHOLD --producer-debt-capacity-hard-threshold
append_optional_arg PRODUCER_DEBT_CAPACITY_BORROWING_SUPPRESSION_MAX_SHARE --producer-debt-capacity-borrowing-suppression-max-share
append_optional_arg LENDER_VOUCHER_CAP_DEPOSIT_MULTIPLE --lender-voucher-cap-deposit-multiple
case "${DISABLE_PRODUCER_DEBT_PRESSURE:-0}" in
  1|true|TRUE|yes|YES)
    MONTE_CARLO_EXTRA_ARGS+=(--disable-producer-debt-pressure)
    ;;
esac
case "${ENABLE_PRODUCER_DEBT_ATTENTION_CROWDOUT:-0}" in
  1|true|TRUE|yes|YES)
    MONTE_CARLO_EXTRA_ARGS+=(--enable-producer-debt-attention-crowdout)
    ;;
esac
case "${ENABLE_PRODUCER_BOND_ASSESSMENT_PRESSURE:-0}" in
  1|true|TRUE|yes|YES)
    MONTE_CARLO_EXTRA_ARGS+=(--enable-producer-bond-assessment-pressure)
    ;;
esac
case "${DISABLE_PRODUCER_BOND_ASSESSMENT_SUSTAIN_OFFSET:-0}" in
  1|true|TRUE|yes|YES)
    MONTE_CARLO_EXTRA_ARGS+=(--disable-producer-bond-assessment-sustain-offset)
    ;;
esac
case "${ENABLE_PRODUCER_ACTIVITY_COMPOSITION_SHIFT:-0}" in
  1|true|TRUE|yes|YES)
    MONTE_CARLO_EXTRA_ARGS+=(--enable-producer-activity-composition-shift)
    ;;
esac
case "${DISABLE_PRODUCER_ACTIVITY_COMPOSITION_SHIFT:-0}" in
  1|true|TRUE|yes|YES)
    MONTE_CARLO_EXTRA_ARGS+=(--disable-producer-activity-composition-shift)
    ;;
esac
case "${DISABLE_PRODUCER_DEBT_PRESSURE_BATCHING:-0}" in
  1|true|TRUE|yes|YES)
    MONTE_CARLO_EXTRA_ARGS+=(--disable-producer-debt-pressure-batching)
    ;;
esac
case "${DISABLE_PRODUCER_DEBT_PENALTY:-0}" in
  1|true|TRUE|yes|YES)
    MONTE_CARLO_EXTRA_ARGS+=(--disable-producer-debt-penalty)
    ;;
esac
case "${ENABLE_ORDINARY_OWN_VOUCHER_STABLE_BORROWING:-0}" in
  1|true|TRUE|yes|YES)
    MONTE_CARLO_EXTRA_ARGS+=(--enable-ordinary-own-voucher-stable-borrowing)
    ;;
esac
case "${ENABLE_PRODUCTIVE_CREDIT_ON_DEBT_ORIGINATION:-0}" in
  1|true|TRUE|yes|YES)
    MONTE_CARLO_EXTRA_ARGS+=(--enable-productive-credit-on-debt-origination)
    ;;
esac
case "${DISABLE_PRODUCTIVE_CREDIT_ON_DEBT_ORIGINATION:-0}" in
  1|true|TRUE|yes|YES)
    MONTE_CARLO_EXTRA_ARGS+=(--disable-productive-credit-on-debt-origination)
    ;;
esac
case "${ENABLE_PRODUCER_DEBT_CAPACITY_FEEDBACK:-0}" in
  1|true|TRUE|yes|YES)
    MONTE_CARLO_EXTRA_ARGS+=(--enable-producer-debt-capacity-feedback)
    ;;
esac
case "${DISABLE_PRODUCER_DEBT_CAPACITY_FEEDBACK:-0}" in
  1|true|TRUE|yes|YES)
    MONTE_CARLO_EXTRA_ARGS+=(--disable-producer-debt-capacity-feedback)
    ;;
esac
case "${ENABLE_PRODUCER_DEBT_STABLE_REPAYMENT_RESERVE:-0}" in
  1|true|TRUE|yes|YES)
    MONTE_CARLO_EXTRA_ARGS+=(--enable-producer-debt-stable-repayment-reserve)
    ;;
esac
case "${DISABLE_PRODUCER_DEBT_STABLE_REPAYMENT_RESERVE:-0}" in
  1|true|TRUE|yes|YES)
    MONTE_CARLO_EXTRA_ARGS+=(--disable-producer-debt-stable-repayment-reserve)
    ;;
esac

mkdir -p "$OUTPUT_ROOT"

REQUIRED_CALIBRATION_FILES=(
  monte_carlo_calibration_parameters.csv
  repayment_calibration_by_tier_asset.csv
  pool_report_activity.csv
  impact_projection_by_activity.csv
  stable_dependency_anchors.csv
  producer_deposit_calibration.csv
  productive_credit_calibration.csv
  debt_removal_calibration.csv
  fee_conversion_calibration.csv
  quarterly_clearing_calibration.csv
  pool_cohort_exclusion_summary.csv
  stable_actor_demographics.csv
  settlement_reliability_anchors.csv
  route_substitution_diagnostics.csv
  unit_normalization_calibration.csv
)
for required_file in "${REQUIRED_CALIBRATION_FILES[@]}"; do
  if [[ ! -f "$CALIBRATION_DIR/$required_file" ]]; then
    echo "[batch] missing calibration file: $CALIBRATION_DIR/$required_file" >&2
    echo "[batch] rerun/export the public Sarafu calibration bundle before this batch." >&2
    exit 2
  fi
done

KES_PER_USD="$(awk -F, '$1 == "kes_per_usd" { print $2; exit }' "$CALIBRATION_DIR/unit_normalization_calibration.csv")"
VOUCHER_KES_VALUE="$(awk -F, '$1 == "individual_voucher_kes_value_default" { print $2; exit }' "$CALIBRATION_DIR/unit_normalization_calibration.csv")"

echo "[batch] job=$JOB"
echo "[batch] python=$PYTHON_BIN"
echo "[batch] calibration_dir=$CALIBRATION_DIR"
echo "[batch] output_root=$OUTPUT_ROOT"
echo "[batch] workers=$WORKERS_VALUE"
echo "[batch] resume=${RESUME:-1}"
echo "[batch] dry_run=${DRY_RUN:-0}"
echo "[batch] progress_stride=${PROGRESS_STRIDE:-13} partial_aggregate_stride=$PARTIAL_AGGREGATE_STRIDE_VALUE heartbeat=60s"
echo "[batch] route_success_mode=${ROUTE_SUCCESS_MODE:-diagnostic}"
echo "[batch] routing_profile=max_hops:${MAX_HOPS:-3} noam_max_hops:${NOAM_MAX_HOPS:-3} overlay:${NOAM_OVERLAY_ENABLED:-1} clearing:${NOAM_CLEARING_ENABLED:-1} clearing_stride:${NOAM_CLEARING_STRIDE_TICKS:-13}"
echo "[batch] activity_profile=decision_based:${DECISION_BASED_ACTIVITY_ENABLED:-1} repeat_partner_share:${REPEAT_PARTNER_ROUTE_SHARE:-0.70} buddy_min:${AFFINITY_BUDDY_MIN_COUNT:-1}"
echo "[batch] voucher_settlement_mode=${VOUCHER_SETTLEMENT_MODE:-redeem_outputs}"
echo "[batch] cadence=producer_period:${PRODUCER_DEBT_PRESSURE_PERIOD_TICKS:-4} producer_maturity:${PRODUCER_DEBT_MATURITY_TICKS:-13} pool_clearing:${POOL_CLEARING_STRIDE:-13} issuer_payment:${ISSUER_PAYMENT_STRIDE:-26}"
echo "[batch] producer_debt_pressure=enabled:$([[ ${DISABLE_PRODUCER_DEBT_PRESSURE:-0} =~ ^(1|true|TRUE|yes|YES)$ ]] && echo 0 || echo 1) period:${PRODUCER_DEBT_PRESSURE_PERIOD_TICKS:-4} capacity_share:${PRODUCER_DEBT_PRESSURE_CAPACITY_SHARE:-1.0} prepay_share:${PRODUCER_DEBT_PRESSURE_PREPAY_SHARE:-0.10} batching_enabled:$([[ ${DISABLE_PRODUCER_DEBT_PRESSURE_BATCHING:-0} =~ ^(1|true|TRUE|yes|YES)$ ]] && echo 0 || echo 1) min_swap:${PRODUCER_DEBT_PRESSURE_MIN_SWAP_USD:-empirical_default} penalty_enabled:$([[ ${DISABLE_PRODUCER_DEBT_PENALTY:-0} =~ ^(1|true|TRUE|yes|YES)$ ]] && echo 0 || echo 1) penalty_rate:${PRODUCER_DEBT_PENALTY_RATE_PER_PERIOD:-pool_fee_rate} own_voucher_stable_borrowing:${ENABLE_ORDINARY_OWN_VOUCHER_STABLE_BORROWING:-scenario_default} own_voucher_stable_probability:${ORDINARY_OWN_VOUCHER_STABLE_BORROWING_PROBABILITY:-scenario_default}"
echo "[batch] producer_debt_attention=scenario_default_or:${ENABLE_PRODUCER_DEBT_ATTENTION_CROWDOUT:-0} scale:${PRODUCER_DEBT_ATTENTION_CROWDOUT_SCALE:-1.0} max_share:${PRODUCER_DEBT_ATTENTION_CROWDOUT_MAX_SHARE:-0.90} reference_usd:${PRODUCER_DEBT_ATTENTION_REFERENCE_USD:-dynamic} min_pressure:${PRODUCER_DEBT_ATTENTION_MIN_PRESSURE_USD:-0.0}"
echo "[batch] producer_bond_assessment=scenario_default_or:${ENABLE_PRODUCER_BOND_ASSESSMENT_PRESSURE:-0} scale:${PRODUCER_BOND_ASSESSMENT_PRESSURE_SCALE:-1.0} sustain_offset_enabled:$([[ ${DISABLE_PRODUCER_BOND_ASSESSMENT_SUSTAIN_OFFSET:-0} =~ ^(1|true|TRUE|yes|YES)$ ]] && echo 0 || echo scenario_default)"
echo "[batch] producer_activity_composition=scenario_default_or:${ENABLE_PRODUCER_ACTIVITY_COMPOSITION_SHIFT:-0} disabled:${DISABLE_PRODUCER_ACTIVITY_COMPOSITION_SHIFT:-0} scale:${PRODUCER_ACTIVITY_COMPOSITION_SHIFT_SCALE:-1.0} max_share:${PRODUCER_ACTIVITY_COMPOSITION_SHIFT_MAX_SHARE:-0.60} min_pressure:${PRODUCER_ACTIVITY_COMPOSITION_SHIFT_MIN_PRESSURE_USD:-0.0} to_v2s:${PRODUCER_ACTIVITY_COMPOSITION_SHIFT_TO_V2S_SHARE:-1.0} own_voucher_prob_max:${PRODUCER_ACTIVITY_COMPOSITION_OWN_VOUCHER_STABLE_PROBABILITY_MAX:-0.95}"
echo "[batch] producer_capacity_feedback=scenario_default_or:${ENABLE_PRODUCER_DEBT_CAPACITY_FEEDBACK:-0} disabled:${DISABLE_PRODUCER_DEBT_CAPACITY_FEEDBACK:-0} soft:${PRODUCER_DEBT_CAPACITY_SOFT_THRESHOLD:-0.80} hard:${PRODUCER_DEBT_CAPACITY_HARD_THRESHOLD:-0.98} suppression_max:${PRODUCER_DEBT_CAPACITY_BORROWING_SUPPRESSION_MAX_SHARE:-1.0} stable_repayment_reserve:${ENABLE_PRODUCER_DEBT_STABLE_REPAYMENT_RESERVE:-scenario_default} reserve_disabled:${DISABLE_PRODUCER_DEBT_STABLE_REPAYMENT_RESERVE:-0} lender_cap_multiple:${LENDER_VOUCHER_CAP_DEPOSIT_MULTIPLE:-scenario_default}"
echo "[batch] productive_credit_debt_returns=scenario_default_or:${ENABLE_PRODUCTIVE_CREDIT_ON_DEBT_ORIGINATION:-0} disabled:${DISABLE_PRODUCTIVE_CREDIT_ON_DEBT_ORIGINATION:-0} schedule:${PRODUCTIVE_CREDIT_DEBT_RETURN_SCHEDULE:-scenario_default}"
echo "[batch] kes_per_usd=${KES_PER_USD:-missing}"
echo "[batch] voucher_kes_value=${VOUCHER_KES_VALUE:-missing}"

is_dry_run() {
  case "${DRY_RUN:-0}" in
    1|true|TRUE|yes|YES)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

canonical_validation_status() {
  "$PYTHON_BIN" -c '
import json
from pathlib import Path

path = Path("docs/provenance/validation_status.json")
if not path.exists():
    print("missing")
else:
    record = json.loads(path.read_text(encoding="utf-8"))
    print(str(record.get("canonical", {}).get("status", "invalid")).strip().lower())
'
}

require_canonical_validation_pass() {
  if is_dry_run; then
    return 0
  fi
  local status
  if ! status="$(canonical_validation_status)"; then
    status="invalid"
  fi
  if [[ "$status" != "pass" ]]; then
    echo "[batch] refusing frontier-publication: canonical validation status is '$status', not 'pass'." >&2
    echo "[batch] update docs/provenance/validation_status.json only after a provenance-complete validation-full rerun." >&2
    exit 3
  fi
}

run_monte_carlo() {
  if is_dry_run; then
    printf '[batch] dry_run command:'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

run_engine_validation() {
  local default_runs="$1"
  local default_ticks="$2"
  local default_seed="$3"
  local default_output="$4"
  local profile_id="$5"
  shift 5
  local output_dir="${OUTPUT:-$OUTPUT_ROOT/$default_output}"
  echo "[batch] immutable profile: $profile_id"
  echo "[batch] writing engine validation artifacts to $output_dir"
  run_monte_carlo "${PYTHON_BIN}" scripts/run_regenbond_monte_carlo.py \
    --scenario sarafu_engine_validation \
    --profile-id "$profile_id" \
    --runs "${RUNS:-$default_runs}" \
    --ticks "${TICKS:-$default_ticks}" \
    --seed "${SEED:-$default_seed}" \
    --analysis-stride "${ANALYSIS_STRIDE:-13}" \
    --pool-metrics-stride "${POOL_METRICS_STRIDE:-13}" \
    --progress-stride "${PROGRESS_STRIDE:-13}" \
    --calibration-dir "$CALIBRATION_DIR" \
    --output "$output_dir" \
    "${MONTE_CARLO_EXTRA_ARGS[@]}" \
    "$@"
}

safe_decimal_label() {
  local value="$1"
  value="${value//./p}"
  value="${value//- /m}"
  value="${value//-/m}"
  echo "$value"
}

run_validation_debt_pressure_sensitivity() {
  local default_runs="$1"
  local default_ticks="$2"
  local default_seed="$3"
  local default_output="$4"
  local profile_id="$5"
  local base_output="${OUTPUT:-$OUTPUT_ROOT/$default_output}"
  local capacity_values="${PRODUCER_DEBT_PRESSURE_CAPACITY_SHARES:-0.25,0.50,1.0}"
  local prepay_values="${PRODUCER_DEBT_PRESSURE_PREPAY_SHARES:-0,0.10,0.25}"
  local old_output="${OUTPUT:-}"
  local old_capacity_share="${PRODUCER_DEBT_PRESSURE_CAPACITY_SHARE:-}"
  local old_prepay_share="${PRODUCER_DEBT_PRESSURE_PREPAY_SHARE:-}"

  echo "[sensitivity] base_output=$base_output"
  echo "[sensitivity] capacity_shares=$capacity_values"
  echo "[sensitivity] prepay_shares=$prepay_values"
  IFS=',' read -r -a capacity_grid <<< "$capacity_values"
  IFS=',' read -r -a prepay_grid <<< "$prepay_values"
  for capacity_share in "${capacity_grid[@]}"; do
    capacity_share="${capacity_share//[[:space:]]/}"
    if [[ -z "$capacity_share" ]]; then
      continue
    fi
    for prepay_share in "${prepay_grid[@]}"; do
      prepay_share="${prepay_share//[[:space:]]/}"
      if [[ -z "$prepay_share" ]]; then
        continue
      fi
      local capacity_label
      local prepay_label
      capacity_label="$(safe_decimal_label "$capacity_share")"
      prepay_label="$(safe_decimal_label "$prepay_share")"
      local cell_output="$base_output/capacity_${capacity_label}_prepay_${prepay_label}"
      echo "[sensitivity] cell capacity_share=$capacity_share prepay_share=$prepay_share output=$cell_output"
      OUTPUT="$cell_output" run_engine_validation \
        "$default_runs" "$default_ticks" "$default_seed" "$cell_output" "$profile_id" \
        --producer-debt-pressure-capacity-share "$capacity_share" \
        --producer-debt-pressure-prepay-share "$prepay_share"
    done
  done

  if [[ -n "$old_output" ]]; then
    OUTPUT="$old_output"
  else
    unset OUTPUT || true
  fi
  if [[ -n "$old_capacity_share" ]]; then
    PRODUCER_DEBT_PRESSURE_CAPACITY_SHARE="$old_capacity_share"
  else
    unset PRODUCER_DEBT_PRESSURE_CAPACITY_SHARE || true
  fi
  if [[ -n "$old_prepay_share" ]]; then
    PRODUCER_DEBT_PRESSURE_PREPAY_SHARE="$old_prepay_share"
  else
    unset PRODUCER_DEBT_PRESSURE_PREPAY_SHARE || true
  fi

  if ! is_dry_run; then
    "$PYTHON_BIN" scripts/summarize_debt_pressure_sensitivity.py "$base_output"
  fi
}

run_frontier() {
  local default_runs="$1"
  local default_ticks="$2"
  local default_output="$3"
  local default_scales="$4"
  local default_ratios="$5"
  local default_coupons="$6"
  local default_shares="$7"
  local profile_id="$8"
  local output_dir="${OUTPUT:-$OUTPUT_ROOT/$default_output}"
  local frontier_routing_abstraction="${FRONTIER_ROUTING_ABSTRACTION:-steward_shortlist}"
  local frontier_relationship_refresh_ticks="${FRONTIER_RELATIONSHIP_REFRESH_TICKS:-13}"
  local frontier_extra_args=()
  if [[ -n "${VOUCHER_SETTLEMENT_MODE:-}" ]]; then
    frontier_extra_args+=(--voucher-settlement-mode "$VOUCHER_SETTLEMENT_MODE")
  fi
  case "${ENABLE_PRODUCER_DEBT_ATTENTION_CROWDOUT:-0}" in
    1|true|TRUE|yes|YES)
      frontier_extra_args+=(--enable-producer-debt-attention-crowdout)
      ;;
  esac
  case "${ENABLE_PRODUCER_BOND_ASSESSMENT_PRESSURE:-0}" in
    1|true|TRUE|yes|YES)
      frontier_extra_args+=(--enable-producer-bond-assessment-pressure)
      ;;
  esac
  case "${ENABLE_PRODUCER_ACTIVITY_COMPOSITION_SHIFT:-0}" in
    1|true|TRUE|yes|YES)
      frontier_extra_args+=(--enable-producer-activity-composition-shift)
      ;;
  esac
  case "${ENABLE_PRODUCTIVE_CREDIT_ON_DEBT_ORIGINATION:-0}" in
    1|true|TRUE|yes|YES)
      frontier_extra_args+=(--enable-productive-credit-on-debt-origination)
      ;;
  esac
  if [[ -n "${PRODUCTIVE_CREDIT_DEBT_RETURN_SCHEDULE:-}" ]]; then
    frontier_extra_args+=(--productive-credit-debt-return-schedule "$PRODUCTIVE_CREDIT_DEBT_RETURN_SCHEDULE")
  fi
  if [[ -n "${LENDER_VOUCHER_CAP_DEPOSIT_MULTIPLE:-}" ]]; then
    frontier_extra_args+=(--lender-voucher-cap-deposit-multiple "$LENDER_VOUCHER_CAP_DEPOSIT_MULTIPLE")
  fi
  case "${ENABLE_PRODUCER_DEBT_CAPACITY_FEEDBACK:-0}" in
    1|true|TRUE|yes|YES)
      frontier_extra_args+=(--enable-producer-debt-capacity-feedback)
      ;;
  esac
  case "${ENABLE_PRODUCER_DEBT_STABLE_REPAYMENT_RESERVE:-0}" in
    1|true|TRUE|yes|YES)
      frontier_extra_args+=(--enable-producer-debt-stable-repayment-reserve)
      ;;
  esac
  case "${ENABLE_ORDINARY_OWN_VOUCHER_STABLE_BORROWING:-0}" in
    1|true|TRUE|yes|YES)
      frontier_extra_args+=(--enable-ordinary-own-voucher-stable-borrowing)
      ;;
  esac
  if [[ -n "${ORDINARY_OWN_VOUCHER_STABLE_BORROWING_PROBABILITY:-}" ]]; then
    frontier_extra_args+=(
      --ordinary-own-voucher-stable-borrowing-probability
      "$ORDINARY_OWN_VOUCHER_STABLE_BORROWING_PROBABILITY"
    )
  fi
  if [[ -n "${PRODUCTIVE_CREDIT_VOUCHER_DEPOSIT_SHARE:-}" ]]; then
    frontier_extra_args+=(--productive-credit-voucher-deposit-share "$PRODUCTIVE_CREDIT_VOUCHER_DEPOSIT_SHARE")
  fi
  if [[ -n "${PRODUCTIVE_CREDIT_VOUCHER_DEPOSIT_CAP_RATE_PER_MONTH:-}" ]]; then
    frontier_extra_args+=(
      --productive-credit-voucher-deposit-cap-rate-per-month
      "$PRODUCTIVE_CREDIT_VOUCHER_DEPOSIT_CAP_RATE_PER_MONTH"
    )
  fi
  case "${DISABLE_PRODUCTIVE_CREDIT_VOUCHER_ACTIVITY_BOOST:-0}" in
    1|true|TRUE|yes|YES)
      frontier_extra_args+=(--disable-productive-credit-voucher-activity-boost)
      ;;
  esac
  case "${DISABLE_ORDINARY_STABLE_SPEND_PROTECTION:-0}" in
    1|true|TRUE|yes|YES)
      frontier_extra_args+=(--disable-ordinary-stable-spend-protection)
      ;;
  esac
  case "${ENABLE_ORDINARY_STABLE_SPEND_PROTECTION:-0}" in
    1|true|TRUE|yes|YES)
      frontier_extra_args+=(--enable-ordinary-stable-spend-protection)
      ;;
  esac
  case "${DISABLE_PRODUCER_LOAN_FAILURE_BACKFILL:-0}" in
    1|true|TRUE|yes|YES)
      frontier_extra_args+=(--disable-producer-loan-failure-backfill)
      ;;
  esac
  case "${ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK:-0}" in
    1|true|TRUE|yes|YES)
      frontier_extra_args+=(--enable-producer-voucher-loan-fallback)
      ;;
  esac
  case "${ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST:-0}" in
    1|true|TRUE|yes|YES)
      frontier_extra_args+=(--enable-producer-voucher-loan-activity-boost)
      ;;
  esac
  case "${ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING:-0}" in
    1|true|TRUE|yes|YES)
      frontier_extra_args+=(--enable-producer-primary-voucher-borrowing)
      ;;
  esac
  if [[ -n "${PRODUCER_PRIMARY_VOUCHER_BORROWING_ATTEMPT_SHARE:-}" ]]; then
    frontier_extra_args+=(
      --producer-primary-voucher-borrowing-attempt-share
      "$PRODUCER_PRIMARY_VOUCHER_BORROWING_ATTEMPT_SHARE"
    )
  fi
  if [[ -n "${PRODUCER_CREDIT_REQUEST_BUDGET_SHARE:-}" ]]; then
    frontier_extra_args+=(
      --producer-credit-request-budget-share
      "$PRODUCER_CREDIT_REQUEST_BUDGET_SHARE"
    )
  fi
  if [[ -n "${PRODUCER_VOUCHER_OVERLAP_MODE:-}" ]]; then
    frontier_extra_args+=(--producer-voucher-overlap-mode "$PRODUCER_VOUCHER_OVERLAP_MODE")
  fi
  if [[ -n "${PRODUCER_VOUCHER_LOAN_MAX_TARGET_CANDIDATES:-}" ]]; then
    frontier_extra_args+=(
      --producer-voucher-loan-max-target-candidates
      "$PRODUCER_VOUCHER_LOAN_MAX_TARGET_CANDIDATES"
    )
  fi
  case "${ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND:-0}" in
    1|true|TRUE|yes|YES)
      frontier_extra_args+=(--enable-lender-voucher-purchase-demand)
      ;;
  esac
  if [[ -n "${LENDER_VOUCHER_PURCHASE_ATTEMPTS_PER_TICK:-}" ]]; then
    frontier_extra_args+=(
      --lender-voucher-purchase-attempts-per-tick
      "$LENDER_VOUCHER_PURCHASE_ATTEMPTS_PER_TICK"
    )
  fi
  if [[ -n "${LENDER_VOUCHER_PURCHASE_CONSUMER_SHARE:-}" ]]; then
    frontier_extra_args+=(
      --lender-voucher-purchase-consumer-share
      "$LENDER_VOUCHER_PURCHASE_CONSUMER_SHARE"
    )
  fi
  if [[ -n "${LENDER_VOUCHER_PURCHASE_INVENTORY_SHARE:-}" ]]; then
    frontier_extra_args+=(
      --lender-voucher-purchase-inventory-share
      "$LENDER_VOUCHER_PURCHASE_INVENTORY_SHARE"
    )
  fi
  if [[ -n "${LENDER_VOUCHER_PURCHASE_STABLE_BUDGET_USD_PER_TICK:-}" ]]; then
    frontier_extra_args+=(
      --lender-voucher-purchase-stable-budget-usd-per-tick
      "$LENDER_VOUCHER_PURCHASE_STABLE_BUDGET_USD_PER_TICK"
    )
  fi
  shared_debt_margin="${PRODUCER_DEBT_CONTRACT_SERVICE_MARGIN_RATE:-0.0}"
  stable_debt_margin="${PRODUCER_STABLE_DEBT_CONTRACT_SERVICE_MARGIN_RATE:-$shared_debt_margin}"
  voucher_debt_margin="${PRODUCER_VOUCHER_DEBT_CONTRACT_SERVICE_MARGIN_RATE:-$shared_debt_margin}"
  echo "[batch] writing frontier artifacts to $output_dir"
  echo "[batch] immutable profile: $profile_id"
  echo "[batch] bond service lockbox: mode=${BOND_SERVICE_LOCKBOX_MODE:-remaining_schedule} coverage=${BOND_SERVICE_LOCKBOX_COVERAGE_RATIO:-1.25}"
  echo "[batch] producer shared debt contract service margin: $shared_debt_margin"
  echo "[batch] producer stable debt contract service margin: $stable_debt_margin"
  echo "[batch] producer voucher debt contract service margin: $voucher_debt_margin"
  if [[ -n "${PRODUCER_DEBT_CONTRACT_SERVICE_MARGIN_RATE:-}" ]]; then
    echo "[batch] shared producer debt contract service margin override: $PRODUCER_DEBT_CONTRACT_SERVICE_MARGIN_RATE"
  fi
  echo "[batch] ablation/control flags: voucher_boost_disabled=${DISABLE_PRODUCTIVE_CREDIT_VOUCHER_ACTIVITY_BOOST:-0} stable_spend_protection_enabled=${ENABLE_ORDINARY_STABLE_SPEND_PROTECTION:-0} loan_backfill_disabled=${DISABLE_PRODUCER_LOAN_FAILURE_BACKFILL:-0}"
  echo "[batch] voucher-loan fallback: enabled=${ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK:-0} activity_boost=${ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST:-0} max_targets=${PRODUCER_VOUCHER_LOAN_MAX_TARGET_CANDIDATES:-3}"
  echo "[batch] primary voucher borrowing: enabled=${ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING:-0} attempt_share=${PRODUCER_PRIMARY_VOUCHER_BORROWING_ATTEMPT_SHARE:-calibrated} producer_credit_budget_share=${PRODUCER_CREDIT_REQUEST_BUDGET_SHARE:-calibrated}"
  echo "[batch] producer voucher overlap mode: ${PRODUCER_VOUCHER_OVERLAP_MODE:-single_lender}"
  echo "[batch] lender voucher purchase demand: enabled=${ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND:-0} attempts_per_tick=${LENDER_VOUCHER_PURCHASE_ATTEMPTS_PER_TICK:-calibrated} consumer_share=${LENDER_VOUCHER_PURCHASE_CONSUMER_SHARE:-calibrated} inventory_share=${LENDER_VOUCHER_PURCHASE_INVENTORY_SHARE:-calibrated} stable_budget_usd_per_tick=${LENDER_VOUCHER_PURCHASE_STABLE_BUDGET_USD_PER_TICK:-calibrated}"
  echo "[batch] frontier routing abstraction: $frontier_routing_abstraction refresh_ticks=$frontier_relationship_refresh_ticks"
  run_monte_carlo "${PYTHON_BIN}" scripts/run_regenbond_monte_carlo.py \
    --scenario bond_issuer_frontier \
    --profile-id "$profile_id" \
    --network-scales "${NETWORK_SCALES:-$default_scales}" \
    --principal-ratios "${PRINCIPAL_RATIOS:-$default_ratios}" \
    --coupon-targets "${COUPON_TARGETS:-$default_coupons}" \
    --bond-fee-service-shares "${BOND_FEE_SERVICE_SHARES:-$default_shares}" \
    --certification-policy "${CERTIFICATION_POLICY:-strong_moderate_capped}" \
    --frontier-mode "${FRONTIER_MODE:-grid}" \
    --frontier-refinement-rounds "${FRONTIER_REFINEMENT_ROUNDS:-0}" \
    --frontier-routing-abstraction "$frontier_routing_abstraction" \
    --frontier-relationship-refresh-ticks "$frontier_relationship_refresh_ticks" \
    --route-success-mode "${ROUTE_SUCCESS_MODE:-diagnostic}" \
    --route-success-floor "${ROUTE_SUCCESS_FLOOR:-0.85}" \
    --issuer-payment-stride "${ISSUER_PAYMENT_STRIDE:-26}" \
    --pool-clearing-stride "${POOL_CLEARING_STRIDE:-13}" \
    --producer-debt-maturity-ticks "${PRODUCER_DEBT_MATURITY_TICKS:-13}" \
    --bond-service-lockbox-mode "${BOND_SERVICE_LOCKBOX_MODE:-remaining_schedule}" \
    --bond-service-lockbox-coverage-ratio "${BOND_SERVICE_LOCKBOX_COVERAGE_RATIO:-1.25}" \
    --producer-debt-contract-service-margin-rate "$shared_debt_margin" \
    --producer-stable-debt-contract-service-margin-rate "$stable_debt_margin" \
    --producer-voucher-debt-contract-service-margin-rate "$voucher_debt_margin" \
    "${frontier_extra_args[@]}" \
    --runs "${RUNS:-$default_runs}" \
    --ticks "${TICKS:-$default_ticks}" \
    --term "${BOND_TERM:-260}" \
    --seed "${SEED:-1}" \
    --analysis-stride "${ANALYSIS_STRIDE:-13}" \
    --pool-metrics-stride "${POOL_METRICS_STRIDE:-13}" \
    --progress-stride "${PROGRESS_STRIDE:-13}" \
    --calibration-dir "$CALIBRATION_DIR" \
    --output "$output_dir" \
    "${MONTE_CARLO_EXTRA_ARGS[@]}"
}

case "$JOB" in
  validation-1mo)
    run_engine_validation 100 4 101 engine_validation_1mo_test sarafu-engine-validation-1mo-v1
    ;;
  validation-smoke)
    run_engine_validation 5 52 11 engine_validation_smoke sarafu-engine-validation-smoke-v1
    ;;
  validation-pilot)
    run_engine_validation 20 260 1 engine_validation_20run sarafu-engine-validation-pilot-v1
    ;;
  validation-full)
    run_engine_validation 100 260 1 engine_validation sarafu-engine-validation-full-v1
    ;;
  validation-debt-pressure-sensitivity)
    run_validation_debt_pressure_sensitivity 20 260 1 engine_validation_debt_pressure_sensitivity sarafu-engine-validation-debt-pressure-sensitivity-v1
    ;;
  validation-debt-pressure-sensitivity-full)
    run_validation_debt_pressure_sensitivity 100 260 1 engine_validation_debt_pressure_sensitivity_full sarafu-engine-validation-debt-pressure-sensitivity-full-v1
    ;;
  frontier-smoke)
    ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK="${ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK:-1}" \
      ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST="${ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST:-1}" \
      ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING="${ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING:-1}" \
      ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND="${ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND:-1}" \
      LENDER_VOUCHER_PURCHASE_ATTEMPTS_PER_TICK="${LENDER_VOUCHER_PURCHASE_ATTEMPTS_PER_TICK:-5}" \
      LENDER_VOUCHER_PURCHASE_CONSUMER_SHARE="${LENDER_VOUCHER_PURCHASE_CONSUMER_SHARE:-0.75}" \
      LENDER_VOUCHER_PURCHASE_INVENTORY_SHARE="${LENDER_VOUCHER_PURCHASE_INVENTORY_SHARE:-0.05}" \
      LENDER_VOUCHER_PURCHASE_STABLE_BUDGET_USD_PER_TICK="${LENDER_VOUCHER_PURCHASE_STABLE_BUDGET_USD_PER_TICK:-184.061305}" \
      PRODUCER_VOUCHER_OVERLAP_MODE="${PRODUCER_VOUCHER_OVERLAP_MODE:-empirical_overlap}" \
      run_frontier 5 52 bond_issuer_frontier_smoke current 0.05,0.10 0,0.06 1.0 bond-issuer-frontier-smoke-v1
    ;;
  frontier-maturity-smoke)
    ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK="${ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK:-1}" \
      ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST="${ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST:-1}" \
      ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING="${ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING:-1}" \
      ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND="${ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND:-1}" \
      LENDER_VOUCHER_PURCHASE_ATTEMPTS_PER_TICK="${LENDER_VOUCHER_PURCHASE_ATTEMPTS_PER_TICK:-5}" \
      LENDER_VOUCHER_PURCHASE_CONSUMER_SHARE="${LENDER_VOUCHER_PURCHASE_CONSUMER_SHARE:-0.75}" \
      LENDER_VOUCHER_PURCHASE_INVENTORY_SHARE="${LENDER_VOUCHER_PURCHASE_INVENTORY_SHARE:-0.05}" \
      LENDER_VOUCHER_PURCHASE_STABLE_BUDGET_USD_PER_TICK="${LENDER_VOUCHER_PURCHASE_STABLE_BUDGET_USD_PER_TICK:-184.061305}" \
      PRODUCER_VOUCHER_OVERLAP_MODE="${PRODUCER_VOUCHER_OVERLAP_MODE:-empirical_overlap}" \
      run_frontier 2 260 bond_issuer_frontier_maturity_smoke current 0.05 0 1.0 bond-issuer-frontier-maturity-smoke-v1
    ;;
  frontier-feedback-probe)
    FRONTIER_REFINEMENT_ROUNDS="${FRONTIER_REFINEMENT_ROUNDS:-0}" \
      run_frontier 2 260 bond_issuer_frontier_feedback_probe current 0,0.01,0.02,0.05,0.10,0.25,0.50,1.00,1.50 0 0.50 bond-issuer-frontier-feedback-probe-v1
    ;;
  frontier-low-principal-probe)
    FRONTIER_REFINEMENT_ROUNDS="${FRONTIER_REFINEMENT_ROUNDS:-0}" \
      run_frontier 5 260 bond_issuer_frontier_low_principal_probe current 0,0.005,0.01,0.02,0.03,0.04,0.05 0 0.25,0.50,0.75 bond-issuer-frontier-low-principal-probe-v1
    ;;
  frontier-activity-ablation-probe)
    FRONTIER_REFINEMENT_ROUNDS="${FRONTIER_REFINEMENT_ROUNDS:-0}" \
      DISABLE_PRODUCTIVE_CREDIT_VOUCHER_ACTIVITY_BOOST="${DISABLE_PRODUCTIVE_CREDIT_VOUCHER_ACTIVITY_BOOST:-1}" \
      DISABLE_ORDINARY_STABLE_SPEND_PROTECTION="${DISABLE_ORDINARY_STABLE_SPEND_PROTECTION:-1}" \
      DISABLE_PRODUCER_LOAN_FAILURE_BACKFILL="${DISABLE_PRODUCER_LOAN_FAILURE_BACKFILL:-1}" \
      OUTPUT="${OUTPUT:-$OUTPUT_ROOT/bond_issuer_frontier_activity_ablation_probe}" \
      run_frontier 5 260 bond_issuer_frontier_activity_ablation_probe current 0,0.005,0.01,0.02,0.03,0.04,0.05 0 0.50 bond-issuer-frontier-activity-ablation-probe-v1
    ;;
  frontier-rola-regeneration-probe)
    FRONTIER_REFINEMENT_ROUNDS="${FRONTIER_REFINEMENT_ROUNDS:-0}" \
      ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK="${ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK:-1}" \
      ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST="${ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST:-1}" \
      ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING="${ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING:-1}" \
      ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND="${ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND:-1}" \
      PRODUCER_VOUCHER_OVERLAP_MODE="${PRODUCER_VOUCHER_OVERLAP_MODE:-empirical_overlap}" \
      OUTPUT="${OUTPUT:-$OUTPUT_ROOT/bond_issuer_frontier_rola_regeneration_probe}" \
      run_frontier 5 260 bond_issuer_frontier_rola_regeneration_probe current 0,0.005,0.01,0.02,0.03,0.04,0.05 0 0.50 bond-issuer-frontier-rola-regeneration-probe-v1
    ;;
  frontier-pilot)
    ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK="${ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK:-1}" \
      ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST="${ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST:-1}" \
      ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING="${ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING:-1}" \
      ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND="${ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND:-1}" \
      PRODUCER_VOUCHER_OVERLAP_MODE="${PRODUCER_VOUCHER_OVERLAP_MODE:-empirical_overlap}" \
      run_frontier 20 260 bond_issuer_frontier_pilot current 0.05,0.10,0.15,0.20,0.25 0,0.02,0.04,0.06,0.08,0.10 1.0 bond-issuer-frontier-focused-pilot-v1
    ;;
  frontier-current-grid-pilot)
    FRONTIER_MODE="${FRONTIER_MODE:-grid}" \
      FRONTIER_REFINEMENT_ROUNDS="${FRONTIER_REFINEMENT_ROUNDS:-0}" \
      ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK="${ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK:-1}" \
      ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST="${ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST:-1}" \
      ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING="${ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING:-1}" \
      ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND="${ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND:-1}" \
      PRODUCER_VOUCHER_OVERLAP_MODE="${PRODUCER_VOUCHER_OVERLAP_MODE:-empirical_overlap}" \
      run_frontier 20 260 bond_issuer_frontier_current_grid_pilot current 0.10,0.20,0.30,0.40,0.50 0,0.02,0.04,0.06,0.08 1.0 bond-issuer-frontier-current-grid-pilot-v1
    ;;
  frontier-stress-pilot)
    FRONTIER_MODE="${FRONTIER_MODE:-grid}" \
      FRONTIER_REFINEMENT_ROUNDS="${FRONTIER_REFINEMENT_ROUNDS:-0}" \
      ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK="${ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK:-1}" \
      ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST="${ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST:-1}" \
      ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING="${ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING:-1}" \
      ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND="${ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND:-1}" \
      PRODUCER_VOUCHER_OVERLAP_MODE="${PRODUCER_VOUCHER_OVERLAP_MODE:-empirical_overlap}" \
      run_frontier 20 260 bond_issuer_frontier_stress_pilot current 0.05,0.50,1.00,2.00 0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45 1.0 bond-issuer-frontier-stress-pilot-v1
    ;;
  frontier-capacity-mechanism-smoke)
    FRONTIER_MODE="${FRONTIER_MODE:-grid}" \
      FRONTIER_REFINEMENT_ROUNDS="${FRONTIER_REFINEMENT_ROUNDS:-0}" \
      ISSUER_PAYMENT_STRIDE="${ISSUER_PAYMENT_STRIDE:-26}" \
      POOL_CLEARING_STRIDE="${POOL_CLEARING_STRIDE:-13}" \
      PRODUCER_DEBT_PRESSURE_PERIOD_TICKS="${PRODUCER_DEBT_PRESSURE_PERIOD_TICKS:-4}" \
      PRODUCER_DEBT_MATURITY_TICKS="${PRODUCER_DEBT_MATURITY_TICKS:-13}" \
      ENABLE_PRODUCER_DEBT_ATTENTION_CROWDOUT="${ENABLE_PRODUCER_DEBT_ATTENTION_CROWDOUT:-1}" \
      ENABLE_PRODUCER_BOND_ASSESSMENT_PRESSURE="${ENABLE_PRODUCER_BOND_ASSESSMENT_PRESSURE:-1}" \
      ENABLE_PRODUCER_ACTIVITY_COMPOSITION_SHIFT="${ENABLE_PRODUCER_ACTIVITY_COMPOSITION_SHIFT:-1}" \
      ENABLE_PRODUCTIVE_CREDIT_ON_DEBT_ORIGINATION="${ENABLE_PRODUCTIVE_CREDIT_ON_DEBT_ORIGINATION:-1}" \
      PRODUCTIVE_CREDIT_DEBT_RETURN_SCHEDULE="${PRODUCTIVE_CREDIT_DEBT_RETURN_SCHEDULE:-amortized_monthly}" \
      ENABLE_PRODUCER_DEBT_CAPACITY_FEEDBACK="${ENABLE_PRODUCER_DEBT_CAPACITY_FEEDBACK:-1}" \
      ENABLE_PRODUCER_DEBT_STABLE_REPAYMENT_RESERVE="${ENABLE_PRODUCER_DEBT_STABLE_REPAYMENT_RESERVE:-1}" \
      ENABLE_ORDINARY_OWN_VOUCHER_STABLE_BORROWING="${ENABLE_ORDINARY_OWN_VOUCHER_STABLE_BORROWING:-1}" \
      ORDINARY_OWN_VOUCHER_STABLE_BORROWING_PROBABILITY="${ORDINARY_OWN_VOUCHER_STABLE_BORROWING_PROBABILITY:-0.70}" \
      VOUCHER_SETTLEMENT_MODE="${VOUCHER_SETTLEMENT_MODE:-redeem_outputs}" \
      ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK="${ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK:-1}" \
      ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST="${ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST:-1}" \
      ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING="${ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING:-1}" \
      ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND="${ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND:-1}" \
      LENDER_VOUCHER_PURCHASE_ATTEMPTS_PER_TICK="${LENDER_VOUCHER_PURCHASE_ATTEMPTS_PER_TICK:-5}" \
      LENDER_VOUCHER_PURCHASE_CONSUMER_SHARE="${LENDER_VOUCHER_PURCHASE_CONSUMER_SHARE:-0.75}" \
      LENDER_VOUCHER_PURCHASE_INVENTORY_SHARE="${LENDER_VOUCHER_PURCHASE_INVENTORY_SHARE:-0.05}" \
      LENDER_VOUCHER_PURCHASE_STABLE_BUDGET_USD_PER_TICK="${LENDER_VOUCHER_PURCHASE_STABLE_BUDGET_USD_PER_TICK:-184.061305}" \
      PRODUCER_VOUCHER_OVERLAP_MODE="${PRODUCER_VOUCHER_OVERLAP_MODE:-empirical_overlap}" \
      run_frontier 3 52 bond_issuer_frontier_capacity_mechanism_smoke current 0.05,0.25,0.50,1.00,2.00 0,0.08,0.15,0.30 1.0 bond-issuer-frontier-capacity-mechanism-smoke-v1
    ;;
  frontier-cap-sensitivity-smoke)
    cap_sweep_output_root="${OUTPUT:-$OUTPUT_ROOT/bond_issuer_frontier_cap_sensitivity_smoke}"
    cap_sweep_dirs=()
    cap_sweep_multiples="${CAP_SWEEP_MULTIPLES:-5.0 3.0 2.0 1.0}"
    cap_sweep_multiples="${cap_sweep_multiples//,/ }"
    for cap_multiple in $cap_sweep_multiples; do
      cap_label="${cap_multiple//./p}"
      cap_output="$cap_sweep_output_root/multiple_${cap_label}"
      cap_sweep_dirs+=("$cap_output")
      echo "[batch] cap-sensitivity smoke: lender_voucher_cap_deposit_multiple=$cap_multiple output=$cap_output"
      (
        export OUTPUT="$cap_output"
        export LENDER_VOUCHER_CAP_DEPOSIT_MULTIPLE="$cap_multiple"
        export FRONTIER_MODE="${FRONTIER_MODE:-grid}"
        export FRONTIER_REFINEMENT_ROUNDS="${FRONTIER_REFINEMENT_ROUNDS:-0}"
        export ISSUER_PAYMENT_STRIDE="${ISSUER_PAYMENT_STRIDE:-26}"
        export POOL_CLEARING_STRIDE="${POOL_CLEARING_STRIDE:-13}"
        export PRODUCER_DEBT_PRESSURE_PERIOD_TICKS="${PRODUCER_DEBT_PRESSURE_PERIOD_TICKS:-4}"
        export PRODUCER_DEBT_MATURITY_TICKS="${PRODUCER_DEBT_MATURITY_TICKS:-13}"
        export ENABLE_PRODUCER_DEBT_ATTENTION_CROWDOUT="${ENABLE_PRODUCER_DEBT_ATTENTION_CROWDOUT:-1}"
        export ENABLE_PRODUCER_BOND_ASSESSMENT_PRESSURE="${ENABLE_PRODUCER_BOND_ASSESSMENT_PRESSURE:-1}"
        export ENABLE_PRODUCER_ACTIVITY_COMPOSITION_SHIFT="${ENABLE_PRODUCER_ACTIVITY_COMPOSITION_SHIFT:-1}"
        export ENABLE_PRODUCTIVE_CREDIT_ON_DEBT_ORIGINATION="${ENABLE_PRODUCTIVE_CREDIT_ON_DEBT_ORIGINATION:-1}"
        export PRODUCTIVE_CREDIT_DEBT_RETURN_SCHEDULE="${PRODUCTIVE_CREDIT_DEBT_RETURN_SCHEDULE:-amortized_monthly}"
        export ENABLE_PRODUCER_DEBT_CAPACITY_FEEDBACK="${ENABLE_PRODUCER_DEBT_CAPACITY_FEEDBACK:-1}"
        export ENABLE_PRODUCER_DEBT_STABLE_REPAYMENT_RESERVE="${ENABLE_PRODUCER_DEBT_STABLE_REPAYMENT_RESERVE:-1}"
        export ENABLE_ORDINARY_OWN_VOUCHER_STABLE_BORROWING="${ENABLE_ORDINARY_OWN_VOUCHER_STABLE_BORROWING:-1}"
        export ORDINARY_OWN_VOUCHER_STABLE_BORROWING_PROBABILITY="${ORDINARY_OWN_VOUCHER_STABLE_BORROWING_PROBABILITY:-0.70}"
        export VOUCHER_SETTLEMENT_MODE="${VOUCHER_SETTLEMENT_MODE:-redeem_outputs}"
        export ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK="${ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK:-1}"
        export ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST="${ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST:-1}"
        export ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING="${ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING:-1}"
        export ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND="${ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND:-1}"
        export LENDER_VOUCHER_PURCHASE_ATTEMPTS_PER_TICK="${LENDER_VOUCHER_PURCHASE_ATTEMPTS_PER_TICK:-5}"
        export LENDER_VOUCHER_PURCHASE_CONSUMER_SHARE="${LENDER_VOUCHER_PURCHASE_CONSUMER_SHARE:-0.75}"
        export LENDER_VOUCHER_PURCHASE_INVENTORY_SHARE="${LENDER_VOUCHER_PURCHASE_INVENTORY_SHARE:-0.05}"
        export LENDER_VOUCHER_PURCHASE_STABLE_BUDGET_USD_PER_TICK="${LENDER_VOUCHER_PURCHASE_STABLE_BUDGET_USD_PER_TICK:-184.061305}"
        export PRODUCER_VOUCHER_OVERLAP_MODE="${PRODUCER_VOUCHER_OVERLAP_MODE:-empirical_overlap}"
        run_frontier 3 52 bond_issuer_frontier_cap_sensitivity_smoke "current" "0.05,0.25,0.50,1.00,2.00" "0,0.08,0.15,0.30" "1.0" bond-issuer-frontier-cap-sensitivity-smoke-v1
      )
    done
    cap_analysis_args=()
    for cap_dir in "${cap_sweep_dirs[@]}"; do
      cap_analysis_args+=(--input-dir "$cap_dir")
    done
    if ! is_dry_run; then
      "$PYTHON_BIN" scripts/analyze_borrowing_cap_permissiveness.py \
        --output-dir "$cap_sweep_output_root/borrowing_cap_permissiveness" \
        "${cap_analysis_args[@]}"
    fi
    ;;
  frontier-publication)
    require_canonical_validation_pass
    FRONTIER_MODE="${FRONTIER_MODE:-grid}" \
      FRONTIER_REFINEMENT_ROUNDS="${FRONTIER_REFINEMENT_ROUNDS:-0}" \
      ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK="${ENABLE_PRODUCER_VOUCHER_LOAN_FALLBACK:-1}" \
      ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST="${ENABLE_PRODUCER_VOUCHER_LOAN_ACTIVITY_BOOST:-1}" \
      ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING="${ENABLE_PRODUCER_PRIMARY_VOUCHER_BORROWING:-1}" \
      ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND="${ENABLE_LENDER_VOUCHER_PURCHASE_DEMAND:-1}" \
      PRODUCER_VOUCHER_OVERLAP_MODE="${PRODUCER_VOUCHER_OVERLAP_MODE:-empirical_overlap}" \
      run_frontier 100 260 bond_issuer_frontier current 0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50 0,0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.10,0.11,0.12 1.0 bond-issuer-frontier-expanded-grid-v1
    ;;
  *)
    echo "Unknown job: $JOB" >&2
    echo "Use one of: validation-1mo, validation-smoke, validation-pilot, validation-full, validation-debt-pressure-sensitivity, validation-debt-pressure-sensitivity-full, frontier-smoke, frontier-maturity-smoke, frontier-feedback-probe, frontier-low-principal-probe, frontier-activity-ablation-probe, frontier-rola-regeneration-probe, frontier-pilot, frontier-current-grid-pilot, frontier-stress-pilot, frontier-capacity-mechanism-smoke, frontier-cap-sensitivity-smoke, frontier-publication" >&2
    exit 2
    ;;
esac
