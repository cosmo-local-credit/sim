import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

from scripts.run_regenbond_monte_carlo import (
    SHARD_CONFIG_KEYS,
    apply_network_context,
    apply_unit_normalization_context,
    configure_sarafu_activity_controls,
    initial_validation_run_manifest,
    load_calibration,
    parse_args,
    profile_binding_resolution,
    require_profile_match,
    scenario_config,
    validation_profile_resolution,
    write_shard_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
PROVENANCE = ROOT / "docs" / "provenance"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Phase0ProvenanceTest(unittest.TestCase):
    def test_source_references_pin_authorities_and_deployment_coordinates(self) -> None:
        record = json.loads((PROVENANCE / "source_references.json").read_text())
        references = {item["reference_id"]: item for item in record["references"]}

        self.assertEqual(record["schema_version"], "clc.source-references.v1")
        self.assertTrue(
            {
                "protocol-deployed-gnosis-v1.0.0",
                "protocol-current-v1.1.0",
                "clc-core-current-2026-09-21",
                "clc-app-current-2026-09-23",
                "docs-white-paper-current-2026-09-24",
                "regenbonds-research-base-2026-06-10",
                "sarafu-public-dataset-zenodo-20120190",
                "sim-calibration-exporter-current",
                "sim-public-calibration-bundle-current",
            }.issubset(references)
        )

        deployed = references["protocol-deployed-gnosis-v1.0.0"]
        self.assertEqual(deployed["release"], "v1.0.0")
        self.assertEqual(deployed["commit"], "94e52d06d848e328fecd0999e7d28460381469db")
        self.assertEqual(deployed["deployment"]["chain_id"], 100)
        contracts = deployed["deployment"]["contracts"]
        self.assertEqual(len(contracts), 19)
        self.assertEqual(len({item["address"].lower() for item in contracts}), 19)
        for contract in contracts:
            self.assertGreater(contract["creation_block"], 0)
            self.assertRegex(contract["address"], r"^0x[0-9A-Fa-f]{40}$")
            self.assertRegex(contract["creation_transaction"], r"^0x[0-9a-f]{64}$")

        exporter = references["sim-calibration-exporter-current"]
        self.assertEqual(sha256(ROOT / exporter["path"]), exporter["path_sha256"])
        bundle = references["sim-public-calibration-bundle-current"]
        self.assertEqual(
            bundle["csv_manifest_sha256"],
            json.loads((PROVENANCE / "validation_status.json").read_text())[
                "audit_snapshot"
            ]["calibration"]["manifest_sha256"],
        )

    def test_validation_status_is_explicitly_stale(self) -> None:
        record = json.loads((PROVENANCE / "validation_status.json").read_text())

        self.assertEqual(record["schema_version"], "clc.validation-status.v1")
        self.assertEqual(record["canonical"]["status"], "stale")
        self.assertFalse(record["canonical"]["paper_eligible"])

        evidence = record["historical_evidence"][0]
        artifact = ROOT / evidence["artifact"]
        self.assertEqual(evidence["provenance_status"], "historical_unverified")
        self.assertEqual(sha256(artifact), evidence["artifact_sha256"])
        dependency_lock = record["audit_snapshot"]["dependency_lock"]
        self.assertEqual(sha256(ROOT / dependency_lock["path"]), dependency_lock["sha256"])
        source_references = record["audit_snapshot"]["source_references"]
        self.assertEqual(
            sha256(ROOT / source_references["path"]),
            source_references["sha256"],
        )
        self.assertIsNone(evidence["model_commit"])
        self.assertIsNone(evidence["dirty_state"])

    def test_profile_ids_and_grid_dimensions_are_distinct(self) -> None:
        registry = json.loads((PROVENANCE / "regenbond_profiles.json").read_text())
        profiles = registry["profiles"]
        by_id = {profile["profile_id"]: profile for profile in profiles}

        self.assertEqual(len(by_id), len(profiles))
        self.assertTrue((ROOT / registry["source_reference_record"]).is_file())
        self.assertIsNone(registry["paper_canonical_profile_id"])
        self.assertTrue(all(not profile.get("paper_canonical", False) for profile in profiles))

        validation = json.loads((PROVENANCE / "validation_status.json").read_text())
        self.assertIn(validation["canonical"]["profile_id"], by_id)

        historical = by_id["bond-issuer-frontier-publication-v2-historical"]
        focused = by_id["bond-issuer-frontier-focused-pilot-v1"]
        expanded = by_id["bond-issuer-frontier-expanded-grid-v1"]
        self.assertEqual(historical["positive_principal_cell_count"], 8 * 8)
        self.assertEqual(focused["positive_principal_cell_count"], 5 * 6)
        self.assertEqual(expanded["positive_principal_cell_count"], 10 * 13)
        self.assertEqual(historical["network_scales"], ["current"])
        self.assertEqual(expanded["network_scales"], ["current"])
        self.assertNotEqual(historical["principal_ratios"], expanded["principal_ratios"])
        self.assertNotEqual(historical["coupon_targets_annual"], expanded["coupon_targets_annual"])

    def test_every_named_batch_job_has_an_enforced_immutable_profile(self) -> None:
        registry = json.loads((PROVENANCE / "regenbond_profiles.json").read_text())
        profiles = {profile["profile_id"]: profile for profile in registry["profiles"]}
        wrapper = ROOT / "scripts" / "run_regenbond_remote_batch.sh"

        covered_arguments = set(registry["argument_sets"]["runner-behavior-defaults-v1"])
        covered_arguments.update({"scenario", "profile_id", "runs", "ticks", "seed"})
        provenance_only_arguments = {"calibration_dir", "calibration_hash"}
        self.assertEqual(set(SHARD_CONFIG_KEYS), covered_arguments | provenance_only_arguments)

        self.assertEqual(len(registry["batch_jobs"]), 18)
        with tempfile.TemporaryDirectory() as tmp:
            for job, profile_id in registry["batch_jobs"].items():
                with self.subTest(job=job):
                    self.assertIn(profile_id, profiles)
                    env = {
                        **os.environ,
                        "DRY_RUN": "1",
                        "OUTPUT_ROOT": tmp,
                        "PYTHON_BIN": sys.executable,
                    }
                    result = subprocess.run(
                        ["bash", str(wrapper), job],
                        cwd=ROOT,
                        env=env,
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    commands = [
                        line.split("dry_run command:", 1)[1].strip()
                        for line in result.stdout.splitlines()
                        if "dry_run command:" in line
                    ]
                    self.assertTrue(commands)
                    checked = 0
                    for command in commands:
                        tokens = shlex.split(command)
                        if "scripts/run_regenbond_monte_carlo.py" not in tokens:
                            continue
                        script_index = tokens.index("scripts/run_regenbond_monte_carlo.py")
                        args = parse_args(tokens[script_index + 1 :])
                        resolution = profile_binding_resolution(args, str(args.profile_id))
                        self.assertEqual(args.profile_id, profile_id)
                        self.assertTrue(resolution["exact_match"], resolution["mismatches"])
                        checked += 1
                    self.assertGreater(checked, 0)

    def test_profile_binding_rejects_argument_drift(self) -> None:
        args = parse_args(
            [
                "--scenario",
                "sarafu_engine_validation",
                "--profile-id",
                "sarafu-engine-validation-full-v1",
                "--runs",
                "99",
                "--ticks",
                "260",
                "--seed",
                "1",
                "--analysis-stride",
                "13",
                "--pool-metrics-stride",
                "13",
                "--progress-stride",
                "13",
            ]
        )
        resolution = profile_binding_resolution(args, str(args.profile_id))

        self.assertFalse(resolution["exact_match"])
        self.assertEqual(resolution["mismatches"]["runs"]["expected"], 100)
        with self.assertRaisesRegex(ValueError, "immutable profile"):
            require_profile_match(resolution)

        args.runs = 100
        args.max_hops = 4
        resolution = profile_binding_resolution(args, str(args.profile_id))
        self.assertFalse(resolution["exact_match"])
        self.assertIn("max_hops", resolution["mismatches"])

    def test_calibration_snapshot_hash_matches(self) -> None:
        record = json.loads((PROVENANCE / "validation_status.json").read_text())
        calibration = record["audit_snapshot"]["calibration"]
        calibration_dir = ROOT / calibration["path"]
        lines = []
        for path in sorted(calibration_dir.glob("*.csv")):
            lines.append(f"{sha256(path)}  {path.name}\n")

        self.assertEqual(len(lines), calibration["file_count"])
        digest = hashlib.sha256("".join(lines).encode()).hexdigest()
        self.assertEqual(digest, calibration["manifest_sha256"])

    def test_frozen_publication_hashes_match(self) -> None:
        publication_dir = ROOT / "analysis" / "monte_carlo" / "bond_issuer_frontier_publication_v2"
        manifest = publication_dir / "output_hashes.csv"
        with manifest.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 24)
        for row in rows:
            with self.subTest(path=row["path"]):
                artifact = publication_dir / row["path"]
                self.assertEqual(artifact.stat().st_size, int(row["bytes"]))
                self.assertEqual(sha256(artifact), row["sha256"])

        registry = json.loads((PROVENANCE / "regenbond_profiles.json").read_text())
        historical = next(
            profile
            for profile in registry["profiles"]
            if profile["profile_id"] == "bond-issuer-frontier-publication-v2-historical"
        )
        self.assertEqual(sha256(manifest), historical["artifact_hash_manifest_sha256"])

    def test_docker_release_workflow_is_manual_build_only(self) -> None:
        workflow = (ROOT / ".github" / "workflows" / "docker-build.yml").read_text()

        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn("needs: tests", workflow)
        self.assertIn("push: false", workflow)
        self.assertNotIn("packages: write", workflow)
        self.assertNotIn("docker/login-action", workflow)
        self.assertNotIn("branches:", workflow)
        self.assertNotIn("\n  push:\n", workflow)

    def test_container_includes_only_required_provenance_docs(self) -> None:
        dockerfile = (ROOT / "Dockerfile").read_text()
        dockerignore = (ROOT / ".dockerignore").read_text()

        self.assertIn("COPY docs/provenance ./docs/provenance", dockerfile)
        self.assertIn("docs/*", dockerignore)
        self.assertIn("!docs/provenance/**", dockerignore)

    def test_mobile_browser_audit_covers_required_viewports(self) -> None:
        audit = json.loads((PROVENANCE / "mobile_web_audit.json").read_text())

        self.assertEqual(audit["schema_version"], "clc.mobile-web-audit.v1")
        self.assertEqual(audit["status"], "pass")
        self.assertEqual(
            {(row["width"], row["height"]) for row in audit["viewports"]},
            {(360, 800), (390, 844), (430, 932)},
        )
        for row in audit["viewports"]:
            with self.subTest(viewport=f'{row["width"]}x{row["height"]}'):
                self.assertEqual(row["document_scroll_width"], row["document_client_width"])
                self.assertEqual(row["number_input_height_css_px"], 44)
                self.assertEqual(row["number_stepper_width_css_px"], 44)
                self.assertEqual(row["action_button_height_css_px"], 44)
                self.assertEqual(row["tab_list_overflow_x"], "auto")

        graph = audit["workflow_checks"]["swap_graph_360_after_bounded_25_tick_ui_smoke"]
        self.assertGreater(graph["scroll_surface_scroll_width_css_px"], graph["scroll_surface_width_css_px"])
        self.assertEqual(graph["page_scroll_width_css_px"], 360)

    def test_full_publication_wrapper_requires_canonical_validation(self) -> None:
        wrapper = (ROOT / "scripts" / "run_regenbond_remote_batch.sh").read_text()

        self.assertIn("require_canonical_validation_pass", wrapper)
        publication_case = wrapper.split("  frontier-publication)", maxsplit=1)[1]
        self.assertIn("require_canonical_validation_pass", publication_case.split(";;", maxsplit=1)[0])

    def test_validation_manifest_captures_resolved_inputs_before_run(self) -> None:
        args = parse_args(
            [
                "--scenario",
                "sarafu_engine_validation",
                "--runs",
                "2",
                "--ticks",
                "4",
                "--seed",
                "1",
                "--analysis-stride",
                "4",
                "--pool-metrics-stride",
                "4",
                "--progress-stride",
                "4",
                "--calibration-dir",
                str(ROOT / "analysis" / "sarafu_calibration"),
            ]
        )
        calibration_dir = Path(args.calibration_dir).resolve()
        calibration = load_calibration(calibration_dir)
        args.calibration_hash = calibration.calibration_hash
        apply_unit_normalization_context(args, calibration)
        apply_network_context(
            args,
            calibration=calibration,
            network_scale="current",
            principal_ratio=0.0,
            principal_usd=0.0,
            service_share=0.0,
            certification_policy="none",
        )
        args._current_certified_pool_count = 0.0
        args._current_certified_capacity_usd = 0.0
        configure_sarafu_activity_controls(args, calibration, int(args.ticks), "validation")
        jobs = [
            {
                "job_id": f"validation_run_{run_idx:06d}",
                "seed": int(args.seed) + run_idx,
            }
            for run_idx in range(1, int(args.runs) + 1)
        ]
        config = asdict(scenario_config("sarafu_engine_validation", 0.0, 52, args))

        manifest = initial_validation_run_manifest(
            args=args,
            calibration=calibration,
            calibration_dir=calibration_dir,
            resolved_config=config,
            jobs=jobs,
            started_at_epoch_seconds=1.0,
        )

        self.assertEqual(manifest["schema_version"], "clc.validation-run-manifest.v1")
        self.assertEqual(manifest["manifest_status"], "running")
        self.assertEqual(manifest["invocation"]["derived_run_seeds"], [2, 3])
        self.assertEqual(manifest["calibration"]["csv_file_count"], 29)
        self.assertEqual(
            manifest["calibration"]["csv_manifest_sha256"],
            json.loads((PROVENANCE / "validation_status.json").read_text())[
                "audit_snapshot"
            ]["calibration"]["manifest_sha256"],
        )
        self.assertEqual(manifest["resolved_engine_config_sha256"], hashlib.sha256(
            json.dumps(config, sort_keys=True, separators=(",", ":"), default=str).encode()
        ).hexdigest())
        self.assertFalse(manifest["profile"]["exact_match"])
        self.assertFalse(manifest["paper_eligible"])

    def test_full_validation_defaults_match_named_profile(self) -> None:
        args = parse_args(
            [
                "--scenario",
                "sarafu_engine_validation",
                "--runs",
                "100",
                "--ticks",
                "260",
                "--seed",
                "1",
                "--analysis-stride",
                "13",
                "--pool-metrics-stride",
                "13",
                "--progress-stride",
                "13",
                "--calibration-dir",
                str(ROOT / "analysis" / "sarafu_calibration"),
            ]
        )
        calibration = load_calibration(Path(args.calibration_dir).resolve())
        args.calibration_hash = calibration.calibration_hash
        apply_unit_normalization_context(args, calibration)
        apply_network_context(
            args,
            calibration=calibration,
            network_scale="current",
            principal_ratio=0.0,
            principal_usd=0.0,
            service_share=0.0,
            certification_policy="none",
        )
        args._current_certified_pool_count = 0.0
        args._current_certified_capacity_usd = 0.0
        configure_sarafu_activity_controls(args, calibration, int(args.ticks), "validation")
        config = asdict(scenario_config("sarafu_engine_validation", 0.0, 52, args))

        resolution = validation_profile_resolution(args, config)

        self.assertTrue(resolution["exact_match"], resolution["mismatches"])
        self.assertEqual(resolution["candidate_profile_id"], "sarafu-engine-validation-full-v1")

    def test_shard_manifest_versions_schema_and_counts_retries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = Path(tmp)
            for _ in range(2):
                write_shard_manifest(
                    shard_dir,
                    job={"job_id": "validation_run_000001", "seed": 2},
                    config_hash="a" * 64,
                    status="completed",
                )

            manifest = json.loads((shard_dir / "manifest.json").read_text())

        self.assertEqual(manifest["schema_version"], "clc.monte-carlo-shard-manifest.v1")
        self.assertEqual(manifest["attempt_count"], 2)


if __name__ == "__main__":
    unittest.main()
