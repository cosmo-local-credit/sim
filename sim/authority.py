from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from .market_profiles import PoolProfile


class AuthorityError(PermissionError):
    """Raised when a controller crosses its declared venue boundary."""


@dataclass(slots=True)
class AuthorityRegistry:
    profile: PoolProfile
    private_state: dict[str, dict[str, Any]] = field(default_factory=dict)
    public_state: dict[str, dict[str, Any]] = field(default_factory=dict)
    _owner: dict[str, str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._owner = {
            venue_id: controller.controller_id
            for controller in self.profile.controllers
            for venue_id in controller.venue_ids
        }
        if set(self._owner) != set(self.profile.venues):
            raise ValueError("every venue must have exactly one declared controller")
        self.private_state = {
            venue_id: deepcopy(self.private_state.get(venue_id, {}))
            for venue_id in self.profile.venues
        }
        self.public_state = {
            venue_id: deepcopy(self.public_state.get(venue_id, {}))
            for venue_id in self.profile.venues
        }

    def controller_for(self, venue_id: str) -> str:
        try:
            return self._owner[venue_id]
        except KeyError as error:
            raise ValueError(f"unknown venue: {venue_id}") from error

    def _require_owner(self, controller_id: str, venue_id: str) -> None:
        if self.controller_for(venue_id) != controller_id:
            raise AuthorityError(
                f"controller {controller_id!r} has no private authority over {venue_id!r}"
            )

    def inspect(
        self, controller_id: str, venue_id: str, *, private: bool
    ) -> dict[str, Any]:
        if private:
            self._require_owner(controller_id, venue_id)
            return deepcopy(self.private_state[venue_id])
        return deepcopy(self.public_state[venue_id])

    def publish(self, controller_id: str, venue_id: str, state: dict[str, Any]) -> None:
        self._require_owner(controller_id, venue_id)
        self.public_state[venue_id] = deepcopy(state)

    def update_policy(
        self,
        controller_id: str,
        venue_id: str,
        *,
        tick: int,
        decision: str,
        details: dict[str, Any],
    ) -> dict[str, Any]:
        self._require_owner(controller_id, venue_id)
        controller = next(
            item
            for item in self.profile.controllers
            if item.controller_id == controller_id
        )
        self.private_state[venue_id].update(deepcopy(details))
        return {
            "schema_version": "clc-sim.event/v0",
            "type": "policy_decision",
            "tick": tick,
            "controller_id": controller_id,
            "venue_id": venue_id,
            "policy_version": controller.policy_version,
            "authority_scope": controller.authority_scope,
            "decision": decision,
            "details": deepcopy(details),
        }
