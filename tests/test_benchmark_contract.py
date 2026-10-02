import unittest

from sim.authority import AuthorityError, AuthorityRegistry
from sim.benchmark import REQUEST_SCHEMA, capabilities, content_hash, run_benchmark
from sim.market_profiles import get_profile, list_profiles


def request_for(profile_id: str) -> dict:
    producers = [
        {
            "producer_id": "producer-requirements",
            "service_classes": ["requirements"],
            "quality_bps": {"requirements": 9500},
            "reliability_bps": 10000,
            "latency_ticks": 1,
            "capacity_per_tick": 2,
            "prices": {"requirements": 100},
            "costs": {"requirements": 50},
        },
        {
            "producer_id": "producer-implementation",
            "service_classes": ["implementation"],
            "quality_bps": {"implementation": 9500},
            "reliability_bps": 10000,
            "latency_ticks": 1,
            "capacity_per_tick": 2,
            "prices": {"implementation": 100},
            "costs": {"implementation": 50},
        },
    ]
    clients = [{"client_id": "client-00", "starting_cash_units": 0}]
    tasks = [
        {
            "task_id": "task-000-00",
            "tick": 0,
            "client_id": "client-00",
            "completion_value_units": 500,
            "services": [
                {
                    "requirement_id": "task-000-00:service-0",
                    "service_class": "requirements",
                    "quality_threshold_bps": 5000,
                    "max_price_units": 200,
                    "deadline_ticks": 2,
                },
                {
                    "requirement_id": "task-000-00:service-1",
                    "service_class": "implementation",
                    "quality_threshold_bps": 5000,
                    "max_price_units": 200,
                    "deadline_ticks": 2,
                },
            ],
        }
    ]
    return {
        "schema_version": REQUEST_SCHEMA,
        "profile_id": profile_id,
        "profile_version": "1.0.0",
        "seed": 11,
        "named_rng_streams": {
            "production_quality": 101,
            "production_reliability": 102,
        },
        "policy_version": "software_studio_policy_v1",
        "budget": {
            "initial_settlement_liquidity_units": 0,
            "aggregate_exposure_ceiling_units": 1000,
            "max_provider_attempts_per_service": 2,
        },
        "producers": producers,
        "clients": clients,
        "tasks": tasks,
        "task_stream_sha256": content_hash(tasks),
    }


class ProfileContractTests(unittest.TestCase):
    def test_registry_has_exact_four_cpp_profiles(self):
        self.assertEqual(
            [profile.profile_id for profile in list_profiles()],
            [
                "cpp_single_pool_v1",
                "cpp_central_specialists_v1",
                "cpp_federated_unrouted_v1",
                "cpp_federated_routed_v1",
            ],
        )
        self.assertEqual(capabilities()["status"], "experimental_v0")

    def test_central_controller_can_access_all_assigned_venues(self):
        registry = AuthorityRegistry(get_profile("cpp_central_specialists_v1"))
        for venue in registry.profile.venues:
            registry.inspect("specialist_pool_controller", venue, private=True)

    def test_federated_controller_cannot_inspect_or_mutate_peer_private_state(self):
        registry = AuthorityRegistry(get_profile("cpp_federated_unrouted_v1"))
        with self.assertRaises(AuthorityError):
            registry.inspect("planning_steward", "build_pool", private=True)
        with self.assertRaises(AuthorityError):
            registry.update_policy(
                "planning_steward",
                "build_pool",
                tick=0,
                decision="change_limit",
                details={"limit": 1},
            )
        registry.inspect("planning_steward", "build_pool", private=False)

    def test_fixed_policy_pool_mechanics_are_equivalent_before_routing(self):
        runs = {
            profile_id: run_benchmark(request_for(profile_id))
            for profile_id in (
                "cpp_central_specialists_v1",
                "cpp_federated_unrouted_v1",
            )
        }
        outcomes = [run["outcomes"] for run in runs.values()]
        self.assertTrue(all(outcome == outcomes[0] for outcome in outcomes[1:]))
        self.assertTrue(all(run["metrics"]["commitment_credit_units"] == 200 for run in runs.values()))

    def test_routed_profile_uses_only_published_cross_venue_route(self):
        run = run_benchmark(request_for("cpp_federated_routed_v1"))
        routes = [event for event in run["events"] if event["type"] == "route_used"]
        self.assertEqual(len(routes), 1)
        self.assertEqual(routes[0]["information_scope"], "published_interfaces_only")
        self.assertEqual(run["metrics"]["route_count"], 1)

    def test_every_policy_event_has_explicit_authority(self):
        run = run_benchmark(request_for("cpp_federated_unrouted_v1"))
        events = [event for event in run["events"] if event["type"] == "policy_decision"]
        self.assertTrue(events)
        self.assertTrue(
            all(
                {"controller_id", "venue_id", "policy_version", "authority_scope"}
                <= event.keys()
                for event in events
            )
        )


if __name__ == "__main__":
    unittest.main()
