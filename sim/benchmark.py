from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from .authority import AuthorityRegistry
from .market_profiles import PROFILE_VERSION, PoolProfile, get_profile, venue_for_service


REQUEST_SCHEMA = "clcbench.sim-request/v1"
RESULT_SCHEMA = "clc-sim.result/v0"
CAPABILITY_SCHEMA = "clc-sim.capabilities/v0"
EVENT_SCHEMA = "clc-sim.event/v0"


class RequestError(ValueError):
    """Raised when a benchmark request violates the experimental v0 contract."""


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def content_hash(value: object) -> str:
    return sha256(canonical_json(value).encode()).hexdigest()


def deterministic_int(seed: int, stream_seed: int, key: str, modulus: int) -> int:
    if modulus <= 0:
        raise ValueError("modulus must be positive")
    payload = f"{stream_seed}\x00{key}".encode()
    return int.from_bytes(sha256(payload).digest()[:8], "big") % modulus


def capabilities() -> dict[str, Any]:
    return {
        "schema_version": CAPABILITY_SCHEMA,
        "status": "experimental_v0",
        "request_schemas": [REQUEST_SCHEMA],
        "result_schemas": [RESULT_SCHEMA],
        "event_schemas": [EVENT_SCHEMA],
        "profile_version": PROFILE_VERSION,
        "profiles": [
            "cpp_single_pool_v1",
            "cpp_central_specialists_v1",
            "cpp_federated_unrouted_v1",
            "cpp_federated_routed_v1",
        ],
        "operations": ["capabilities", "profiles", "benchmark-run"],
        "accounting_units": "integer settlement units",
        "canonical_hash": "sha256 canonical JSON",
    }


def _integer(value: object, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RequestError(f"{path} must be an integer >= {minimum}")
    return value


def _string(value: object, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise RequestError(f"{path} must be a non-empty string")
    return value


def validate_request(request: object) -> dict[str, Any]:
    if not isinstance(request, dict):
        raise RequestError("request must be a JSON object")
    expected = {
        "schema_version",
        "profile_id",
        "profile_version",
        "seed",
        "named_rng_streams",
        "policy_version",
        "budget",
        "producers",
        "clients",
        "tasks",
        "task_stream_sha256",
    }
    if missing := sorted(expected - request.keys()):
        raise RequestError(f"request is missing keys: {', '.join(missing)}")
    if unknown := sorted(request.keys() - expected):
        raise RequestError(f"request contains unknown keys: {', '.join(unknown)}")
    if request["schema_version"] != REQUEST_SCHEMA:
        raise RequestError("unsupported request schema")
    profile = get_profile(_string(request["profile_id"], "profile_id"))
    if request["profile_version"] != profile.version:
        raise RequestError("profile version mismatch")
    _integer(request["seed"], "seed")
    _string(request["policy_version"], "policy_version")
    streams = request["named_rng_streams"]
    if not isinstance(streams, dict) or not all(
        isinstance(key, str) and isinstance(value, int) and not isinstance(value, bool)
        for key, value in streams.items()
    ):
        raise RequestError("named_rng_streams must map names to integer seeds")
    for stream in ("production_quality", "production_reliability"):
        if stream not in streams:
            raise RequestError(f"missing named RNG stream: {stream}")
    budget = request["budget"]
    if not isinstance(budget, dict) or set(budget) != {
        "initial_settlement_liquidity_units",
        "aggregate_exposure_ceiling_units",
        "max_provider_attempts_per_service",
    }:
        raise RequestError("budget has invalid fields")
    for key, value in budget.items():
        _integer(value, f"budget.{key}")
    producers = request["producers"]
    clients = request["clients"]
    tasks = request["tasks"]
    if not isinstance(producers, list) or not producers:
        raise RequestError("producers must be a non-empty list")
    if not isinstance(clients, list) or not clients:
        raise RequestError("clients must be a non-empty list")
    if not isinstance(tasks, list) or not tasks:
        raise RequestError("tasks must be a non-empty list")
    if content_hash(tasks) != request["task_stream_sha256"]:
        raise RequestError("task stream hash mismatch")
    return deepcopy(request)


@dataclass(slots=True)
class ProviderState:
    record: dict[str, Any]
    cash_units: int = 0
    commitment_receipts_units: int = 0
    cost_units: int = 0
    attempts: int = 0
    successes: int = 0

    @property
    def reputation_bps(self) -> int:
        return ((self.successes + 1) * 10000) // (self.attempts + 2)


@dataclass(slots=True)
class PoolState:
    venue_id: str
    outstanding_exposure_units: int = 0
    peak_exposure_units: int = 0
    commitment_credit_units: int = 0
    losses_units: int = 0
    inventory_acquired_units: int = 0
    inventory_settled_units: int = 0


class CppBenchmark:
    def __init__(self, request: dict[str, Any]) -> None:
        self.request = validate_request(request)
        self.profile: PoolProfile = get_profile(self.request["profile_id"])
        self.seed = self.request["seed"]
        self.streams = self.request["named_rng_streams"]
        self.budget = self.request["budget"]
        self.providers = {
            record["producer_id"]: ProviderState(record)
            for record in self.request["producers"]
        }
        self.clients = {
            record["client_id"]: {
                "cash_units": record["starting_cash_units"],
            }
            for record in self.request["clients"]
        }
        self.pools = {
            venue_id: PoolState(venue_id) for venue_id in self.profile.venues
        }
        self.authority = AuthorityRegistry(self.profile)
        self.remaining_capacity: dict[str, int] = {}
        self.events: list[dict[str, Any]] = []
        self.outcomes: list[dict[str, Any]] = []
        self.retries = 0
        self.takeovers = 0
        self.commitment_defaults = 0
        self.credit_clients: set[str] = set()
        self.route_count = 0
        self.route_volume_units = 0
        self.coordination: Counter[str] = Counter()
        self.volume_by_controller: Counter[str] = Counter()
        self.volume_by_venue: Counter[str] = Counter()
        self.failure_by_venue: Counter[str] = Counter()

    def _event(self, event_type: str, tick: int, **payload: Any) -> None:
        self.events.append(
            {
                "schema_version": EVENT_SCHEMA,
                "sequence": len(self.events),
                "type": event_type,
                "tick": tick,
                **payload,
            }
        )

    def _controller(self, venue_id: str) -> str:
        return self.authority.controller_for(venue_id)

    def _policy_event(
        self,
        *,
        tick: int,
        venue_id: str,
        task_id: str,
        requirement_id: str,
        candidates: list[str],
    ) -> None:
        event = self.authority.update_policy(
            self._controller(venue_id),
            venue_id,
            tick=tick,
            decision="rank_providers",
            details={
                "task_id": task_id,
                "requirement_id": requirement_id,
                "candidate_provider_ids": candidates,
            },
        )
        event["sequence"] = len(self.events)
        event["policy_version"] = self.request["policy_version"]
        self.events.append(event)
        self.coordination["steward_calls"] += 1
        self.coordination["pool_queries"] += 1

    def _candidates(self, service_class: str, max_price: int) -> list[ProviderState]:
        candidates = [
            provider
            for provider in self.providers.values()
            if service_class in provider.record["service_classes"]
            and provider.record["prices"][service_class] <= max_price
            and self.remaining_capacity[provider.record["producer_id"]] > 0
        ]
        candidates.sort(
            key=lambda provider: (
                -provider.reputation_bps,
                provider.record["prices"][service_class],
                provider.record["producer_id"],
            )
        )
        return candidates

    def _available_exposure(self) -> int:
        used = sum(
            pool.outstanding_exposure_units + pool.losses_units
            for pool in self.pools.values()
        )
        return max(0, self.budget["aggregate_exposure_ceiling_units"] - used)

    def _fund(
        self, client_id: str, venue_id: str, amount: int
    ) -> tuple[int, int] | None:
        client = self.clients[client_id]
        cash = min(client["cash_units"], amount)
        commitment = amount - cash
        if commitment > self._available_exposure():
            return None
        client["cash_units"] -= cash
        pool = self.pools[venue_id]
        pool.outstanding_exposure_units += commitment
        pool.peak_exposure_units = max(
            pool.peak_exposure_units, pool.outstanding_exposure_units
        )
        pool.inventory_acquired_units += commitment
        pool.commitment_credit_units += commitment
        if commitment:
            self.credit_clients.add(client_id)
        if commitment:
            self._event(
                "inventory_acquired",
                0,
                venue_id=venue_id,
                controller_id=self._controller(venue_id),
                amount_units=commitment,
                inventory_kind="provider_service_commitment",
            )
        return cash, commitment

    def _attempt(
        self,
        task_id: str,
        tick: int,
        requirement: dict[str, Any],
        provider: ProviderState,
        attempt: int,
    ) -> tuple[bool, int, str]:
        provider_id = provider.record["producer_id"]
        service = requirement["service_class"]
        self.remaining_capacity[provider_id] -= 1
        provider.attempts += 1
        provider.cost_units += provider.record["costs"][service]
        noise = (
            deterministic_int(
                self.seed,
                self.streams["production_quality"],
                f"{requirement['requirement_id']}:{provider_id}:{attempt}",
                1401,
            )
            - 700
        )
        quality = max(0, min(10000, provider.record["quality_bps"][service] + noise))
        reliability = deterministic_int(
            self.seed,
            self.streams["production_reliability"],
            f"{requirement['requirement_id']}:{provider_id}:{attempt}",
            10000,
        )
        reason = "fulfilled"
        if reliability >= provider.record["reliability_bps"]:
            reason = "provider_failure"
        elif provider.record["latency_ticks"] > requirement["deadline_ticks"]:
            reason = "deadline_missed"
        elif quality < requirement["quality_threshold_bps"]:
            reason = "objective_grade_failed"
        fulfilled = reason == "fulfilled"
        if fulfilled:
            provider.successes += 1
        self._event(
            "fulfillment_receipt",
            tick,
            task_id=task_id,
            requirement_id=requirement["requirement_id"],
            provider_id=provider_id,
            attempt=attempt,
            fulfilled=fulfilled,
            objective_quality_bps=quality,
            latency_ticks=provider.record["latency_ticks"],
            deadline_ticks=requirement["deadline_ticks"],
            reason=reason,
        )
        return fulfilled, quality, reason

    def _settle(
        self,
        *,
        task_id: str,
        tick: int,
        requirement: dict[str, Any],
        provider: ProviderState,
        venue_id: str,
        cash: int,
        commitment: int,
        fulfilled: bool,
    ) -> None:
        pool = self.pools[venue_id]
        provider_id = provider.record["producer_id"]
        if fulfilled:
            provider.cash_units += cash
            provider.commitment_receipts_units += commitment
            pool.inventory_settled_units += commitment
            pool.outstanding_exposure_units -= commitment
            self.volume_by_controller[self._controller(venue_id)] += cash + commitment
            self.volume_by_venue[venue_id] += cash + commitment
            status = "fulfilled"
        else:
            self.clients[self.request_task_client]["cash_units"] += cash
            pool.outstanding_exposure_units -= commitment
            pool.losses_units += commitment
            if commitment:
                self.commitment_defaults += 1
            self.failure_by_venue[venue_id] += 1
            status = "refunded_unfulfilled"
        self._event(
            "settlement",
            tick,
            task_id=task_id,
            requirement_id=requirement["requirement_id"],
            venue_id=venue_id,
            controller_id=self._controller(venue_id),
            provider_id=provider_id,
            cash_units=cash,
            commitment_units=commitment,
            status=status,
        )
        self._event(
            "pool_exposure",
            tick,
            venue_id=venue_id,
            controller_id=self._controller(venue_id),
            outstanding_exposure_units=pool.outstanding_exposure_units,
            cumulative_loss_units=pool.losses_units,
        )

    def _execute_requirement(
        self, task: dict[str, Any], requirement: dict[str, Any]
    ) -> dict[str, Any]:
        tick = task["tick"]
        venue_id = venue_for_service(self.profile, requirement["service_class"])
        candidates = self._candidates(
            requirement["service_class"], requirement["max_price_units"]
        )[: self.budget["max_provider_attempts_per_service"]]
        self._policy_event(
            tick=tick,
            venue_id=venue_id,
            task_id=task["task_id"],
            requirement_id=requirement["requirement_id"],
            candidates=[item.record["producer_id"] for item in candidates],
        )
        if not candidates:
            return {
                "fulfilled": False,
                "reason": "no_provider",
                "quality_bps": 0,
                "price_units": 0,
                "venue_id": venue_id,
            }
        reason = "no_attempt"
        quality = 0
        for attempt, provider in enumerate(candidates, start=1):
            price = provider.record["prices"][requirement["service_class"]]
            funding = self._fund(task["client_id"], venue_id, price)
            if funding is None:
                return {
                    "fulfilled": False,
                    "reason": "exposure_limit",
                    "quality_bps": 0,
                    "price_units": 0,
                    "venue_id": venue_id,
                }
            cash, commitment = funding
            fulfilled, quality, reason = self._attempt(
                task["task_id"], tick, requirement, provider, attempt
            )
            self._settle(
                task_id=task["task_id"],
                tick=tick,
                requirement=requirement,
                provider=provider,
                venue_id=venue_id,
                cash=cash,
                commitment=commitment,
                fulfilled=fulfilled,
            )
            if fulfilled:
                return {
                    "fulfilled": True,
                    "reason": reason,
                    "quality_bps": quality,
                    "price_units": price,
                    "provider_id": provider.record["producer_id"],
                    "venue_id": venue_id,
                    "attempts": attempt,
                }
            if attempt < len(candidates):
                self.retries += 1
                self.takeovers += 1
                self._event(
                    "provider_takeover",
                    tick,
                    task_id=task["task_id"],
                    requirement_id=requirement["requirement_id"],
                    venue_id=venue_id,
                    failed_provider_id=provider.record["producer_id"],
                    replacement_provider_id=candidates[attempt].record["producer_id"],
                )
        return {
            "fulfilled": False,
            "reason": reason,
            "quality_bps": quality,
            "price_units": 0,
            "venue_id": venue_id,
            "attempts": len(candidates),
        }

    @staticmethod
    def _hhi(values: Counter[str]) -> float:
        total = sum(values.values())
        if not total:
            return 0.0
        return sum((value / total) ** 2 for value in values.values())

    def run(self) -> dict[str, Any]:
        active_tick = -1
        for task in self.request["tasks"]:
            if task["tick"] != active_tick:
                active_tick = task["tick"]
                self.remaining_capacity = {
                    provider_id: provider.record["capacity_per_tick"]
                    for provider_id, provider in self.providers.items()
                }
            self.request_task_client = task["client_id"]
            venues = [
                venue_for_service(self.profile, requirement["service_class"])
                for requirement in task["services"]
            ]
            if self.profile.routing_enabled and len(set(venues)) > 1:
                self.route_count += 1
                route_value = sum(
                    requirement["max_price_units"] for requirement in task["services"]
                )
                self.route_volume_units += route_value
                self.coordination["route_queries"] += 1
                self._event(
                    "route_used",
                    task["tick"],
                    task_id=task["task_id"],
                    venue_path=list(dict.fromkeys(venues)),
                    information_scope="published_interfaces_only",
                    quoted_value_units=route_value,
                )
            services = [
                self._execute_requirement(task, requirement)
                for requirement in task["services"]
            ]
            complete = all(result["fulfilled"] for result in services)
            quality = (
                min(result["quality_bps"] for result in services) if complete else 0
            )
            spend = sum(result["price_units"] for result in services)
            self.outcomes.append(
                {
                    "task_id": task["task_id"],
                    "tick": task["tick"],
                    "client_id": task["client_id"],
                    "complete": complete,
                    "objective_quality_bps": quality,
                    "spend_units": spend,
                    "client_utility_units": (
                        task["completion_value_units"] - spend if complete else -spend
                    ),
                    "services": services,
                }
            )
        outstanding = sum(
            pool.outstanding_exposure_units for pool in self.pools.values()
        )
        if outstanding != 0:
            raise RuntimeError("terminal commitment exposure is not settled")
        complete = sum(result["complete"] for result in self.outcomes)
        provider_revenue: Counter[str] = Counter(
            {
                provider_id: provider.cash_units
                + provider.commitment_receipts_units
                for provider_id, provider in self.providers.items()
            }
        )
        metrics = {
            "tasks": len(self.outcomes),
            "completed_tasks": complete,
            "completion_rate": complete / len(self.outcomes),
            "objective_output_bps": sum(
                result["objective_quality_bps"] for result in self.outcomes
            ),
            "client_utility_units": sum(
                result["client_utility_units"] for result in self.outcomes
            ),
            "producer_revenue_units": sum(provider_revenue.values()),
            "producer_surplus_units": sum(
                provider.cash_units
                + provider.commitment_receipts_units
                - provider.cost_units
                for provider in self.providers.values()
            ),
            "initial_settlement_liquidity_units": self.budget[
                "initial_settlement_liquidity_units"
            ],
            "external_liquidity_injected_units": 0,
            "escrow_lock_volume_units": 0,
            "peak_escrow_liquidity_locked_units": 0,
            "centrally_allocated_credit_units": 0,
            "commitment_credit_units": sum(
                pool.commitment_credit_units for pool in self.pools.values()
            ),
            "outstanding_exposure_units": outstanding,
            "peak_outstanding_exposure_units": max(
                (pool.peak_exposure_units for pool in self.pools.values()), default=0
            ),
            "loss_units": sum(pool.losses_units for pool in self.pools.values()),
            "retries": self.retries,
            "takeovers": self.takeovers,
            "route_count": self.route_count,
            "route_volume_units": self.route_volume_units,
            "inventory_acquired_units": sum(
                pool.inventory_acquired_units for pool in self.pools.values()
            ),
            "inventory_settled_units": sum(
                pool.inventory_settled_units for pool in self.pools.values()
            ),
            "coordination": dict(sorted(self.coordination.items())),
            "producer_revenue_hhi": self._hhi(provider_revenue),
            "controller_volume_hhi": self._hhi(self.volume_by_controller),
            "venue_volume_hhi": self._hhi(self.volume_by_venue),
            "default_count": self.commitment_defaults,
            "transacting_producer_count": sum(1 for value in provider_revenue.values() if value > 0),
            "producer_access_rate": sum(1 for value in provider_revenue.values() if value > 0) / len(self.providers),
            "cash_exhausted_client_count": sum(1 for client in self.clients.values() if client["cash_units"] == 0),
            "credit_access_client_count": len(self.credit_clients),
            "policy_diversity": len(
                {controller.policy_version for controller in self.profile.controllers}
            ),
            "failure_blast_radius": (
                max(self.failure_by_venue.values(), default=0)
                / sum(self.failure_by_venue.values())
                if self.failure_by_venue
                else 0.0
            ),
            "pool_exposure_units": {
                venue_id: pool.outstanding_exposure_units
                for venue_id, pool in self.pools.items()
            },
            "pool_loss_units": {
                venue_id: pool.losses_units for venue_id, pool in self.pools.items()
            },
        }
        result = {
            "schema_version": RESULT_SCHEMA,
            "status": "completed",
            "profile": self.profile.resolved(),
            "request_sha256": content_hash(self.request),
            "task_stream_sha256": self.request["task_stream_sha256"],
            "events": self.events,
            "outcomes": self.outcomes,
            "metrics": metrics,
        }
        result["artifact_sha256"] = content_hash(result)
        return result


def run_benchmark(request: object) -> dict[str, Any]:
    validated = validate_request(request)
    return CppBenchmark(validated).run()
