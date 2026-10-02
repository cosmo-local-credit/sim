from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any


PROFILE_SCHEMA = "clc-sim.market-profile/v0"
PROFILE_VERSION = "1.0.0"
SERVICE_CLASSES = (
    "requirements",
    "architecture",
    "implementation",
    "testing",
    "security",
    "documentation",
)
SPECIALIST_VENUES = {
    "planning_pool": ("requirements", "architecture"),
    "build_pool": ("implementation",),
    "assurance_pool": ("testing", "security"),
    "documentation_pool": ("documentation",),
}


@dataclass(frozen=True, slots=True)
class ControllerSpec:
    controller_id: str
    venue_ids: tuple[str, ...]
    authority_scope: str = "assigned_venues"
    policy_version: str = "cpp_policy_v1"

    def resolved(self) -> dict[str, Any]:
        return {
            "id": self.controller_id,
            "venues": list(self.venue_ids),
            "authority_scope": self.authority_scope,
            "policy_version": self.policy_version,
        }


@dataclass(frozen=True, slots=True)
class PoolProfile:
    profile_id: str
    label: str
    topology: str
    information_scope: str
    routing_mode: str
    venues: dict[str, tuple[str, ...]]
    controllers: tuple[ControllerSpec, ...]
    semantics: str = "proposed_research"
    version: str = PROFILE_VERSION

    @property
    def routing_enabled(self) -> bool:
        return self.routing_mode != "none"

    def resolved(self) -> dict[str, Any]:
        return {
            "schema_version": PROFILE_SCHEMA,
            "id": self.profile_id,
            "version": self.version,
            "label": self.label,
            "status": "experimental_v0",
            "semantics": self.semantics,
            "topology": self.topology,
            "information_scope": self.information_scope,
            "routing": {
                "mode": self.routing_mode,
                "cross_venue": self.routing_enabled,
            },
            "venues": [
                {"id": venue_id, "service_classes": list(services)}
                for venue_id, services in self.venues.items()
            ],
            "controllers": [controller.resolved() for controller in self.controllers],
            "public_interfaces": [
                "capabilities",
                "prices",
                "availability",
                "fulfillment_reputation",
                "pool_quotes",
                "pool_limits",
            ],
            "mechanics": {
                "curation": "service_class_admission_v1",
                "valuation": "posted_integer_units_v1",
                "limitation": "aggregate_and_venue_exposure_v1",
                "exchange": "commitment_inventory_settlement_v1",
            },
        }


_PROFILES = (
    PoolProfile(
        profile_id="cpp_single_pool_v1",
        label="One global commitment pool",
        topology="single_global_pool",
        information_scope="declared_global_fulfillment",
        routing_mode="none",
        venues={"global_pool": SERVICE_CLASSES},
        controllers=(ControllerSpec("global_pool_controller", ("global_pool",)),),
    ),
    PoolProfile(
        profile_id="cpp_central_specialists_v1",
        label="Centrally controlled specialist pools",
        topology="specialist_pools",
        information_scope="declared_global_fulfillment",
        routing_mode="none",
        venues=deepcopy(SPECIALIST_VENUES),
        controllers=(
            ControllerSpec("specialist_pool_controller", tuple(SPECIALIST_VENUES)),
        ),
    ),
    PoolProfile(
        profile_id="cpp_federated_unrouted_v1",
        label="Independent specialist pools without routing",
        topology="specialist_pools",
        information_scope="controller_local_and_published",
        routing_mode="none",
        venues=deepcopy(SPECIALIST_VENUES),
        controllers=tuple(
            ControllerSpec(f"{venue_id.removesuffix('_pool')}_steward", (venue_id,))
            for venue_id in SPECIALIST_VENUES
        ),
    ),
    PoolProfile(
        profile_id="cpp_federated_routed_v1",
        label="Independent routed commitment pools",
        topology="specialist_pools",
        information_scope="controller_local_and_published",
        routing_mode="published_interface_pathfinding",
        venues=deepcopy(SPECIALIST_VENUES),
        controllers=tuple(
            ControllerSpec(f"{venue_id.removesuffix('_pool')}_steward", (venue_id,))
            for venue_id in SPECIALIST_VENUES
        ),
    ),
)


def list_profiles() -> list[PoolProfile]:
    return list(_PROFILES)


def get_profile(profile_id: str) -> PoolProfile:
    for profile in _PROFILES:
        if profile.profile_id == profile_id:
            return profile
    raise ValueError(f"unknown CLC-Bench pool profile: {profile_id}")


def venue_for_service(profile: PoolProfile, service_class: str) -> str:
    matches = [
        venue_id for venue_id, services in profile.venues.items() if service_class in services
    ]
    if len(matches) != 1:
        raise ValueError(
            f"profile {profile.profile_id} maps {service_class!r} to {len(matches)} venues"
        )
    return matches[0]
