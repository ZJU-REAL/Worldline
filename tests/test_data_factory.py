from __future__ import annotations

import importlib.util
import contextlib
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from worldline.catalog import catalog_task_paths
from worldline.data_factory.generators import task_generators
from worldline.data_factory.pipeline import build_tasks, factory_status, run_factory
from worldline.data_factory.recipe import load_recipe
from worldline.storage import file_sha256, verify_package
from worldline.tasks import load_native_task


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/data-factory/rua"


def recipe(root):
    shutil.copyfile(EXAMPLE / "sources.json", root / "sources.json")
    path = root / "recipe.toml"
    path.write_text(
        (EXAMPLE / "recipe.toml")
        .read_text()
        .replace("../../../datasets/rua-factory-v1", "output")
        .replace("seeds = [7, 11]", "seeds = [7]")
    )
    return path


class DataFactoryTest(unittest.TestCase):
    def test_core_plan_and_cli_do_not_import_optional_backends_or_write_outputs(self):
        script = """
import importlib.abc, sys
class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'mujoco', 'numpy', 'torch', 'harbor', 'browsergym', 'transformers', 'pyarrow'}:
            raise AssertionError('optional import: ' + fullname)
sys.meta_path.insert(0, BlockOptional())
import worldline
from worldline.cli import main
main(['factory', 'generators'])
main(['factory', 'run', sys.argv[1], '--dry-run'])
"""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = recipe(root)
            result = subprocess.run([sys.executable, "-c", script, str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((root / "output").exists())
            self.assertEqual(factory_status(root / "output")["status"], "not-provisioned")

    def test_task_package_is_repeatable_and_preserves_lineage_budgets_and_groups(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = recipe(root)
            manifest = build_tasks(path)
            self.assertEqual(manifest["status"], "static-pass")
            self.assertEqual(manifest["counts"]["task_instances"], 3)
            self.assertEqual(manifest["counts"]["independent_demos"], 0)
            self.assertEqual(build_tasks(path), manifest)
            tasks = catalog_task_paths(root / "output/tasks/catalog.json")
            definitions = [load_native_task(task) for task in tasks]
            self.assertEqual({d.task.seed for d in definitions}, {7, 13})
            training = [d for d in definitions if d.task.split == "train"]
            self.assertEqual(len(training), 2)
            self.assertEqual(len({d.task.metadata["split_group"] for d in training}), 1)
            self.assertTrue(all(d.timeout_sec == 30 and d.max_actions == 80 for d in definitions))
            self.assertEqual(training[0].task.metadata["source"]["revision"], "authored-reach/1")
            verify_package(root / "output/tasks")
            # The portable catalog resolves relative to itself after relocation.
            shutil.copytree(root / "output/tasks", root / "moved")
            self.assertEqual(len(catalog_task_paths(root / "moved/catalog.json")), 3)

    def test_model_cli_uses_native_catalog_and_rejects_an_empty_selection(self):
        from worldline.cli import main

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = recipe(root)
            build_tasks(path)
            catalog = root / "output/tasks/catalog.json"
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(
                    main(
                        [
                            "run",
                            "--model",
                            "fixture-model",
                            "--harness",
                            "json",
                            "--catalog",
                            str(catalog),
                            "--runs-dir",
                            str(root / "plans"),
                            "--dry-run",
                        ]
                    ),
                    0,
                )
            result = json.loads(output.getvalue())
            self.assertEqual(len(result["tasks"]), 3)
            data = json.loads(catalog.read_text())
            data["tasks"] = []
            catalog.write_text(json.dumps(data))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["run", "--model", "fixture-model", "--catalog", str(catalog), "--dry-run"])

    def test_duplicate_sources_and_scene_aliases_cannot_hide_split_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = recipe(root)
            sources_path = root / "sources.json"
            data = json.loads(sources_path.read_text())
            data["sources"][1]["uri"] = data["sources"][0]["uri"]
            sources_path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "duplicate source identity"):
                load_recipe(path)
            data["sources"][1]["uri"] = "worldline://other"
            data["sources"][1]["scene_id"] = data["sources"][0]["scene_id"]
            sources_path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "same declared scene"):
                load_recipe(path)

    def test_held_out_sources_cannot_be_relabelled_and_demo_provenance_is_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = recipe(root)
            path.write_text(path.read_text().replace('id = "reach-test"', 'id = "reach-test"\nsplit = "train"'))
            with self.assertRaisesRegex(ValueError, "held-out"):
                load_recipe(path)
            path = recipe(root)
            data = json.loads((root / "sources.json").read_text())
            data["sources"][0]["kind"] = "official-demo"
            (root / "sources.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "episode_id"):
                load_recipe(path)

    def test_evidence_changes_and_moving_source_revisions_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = recipe(root)
            evidence = root / "initial.json"
            evidence.write_text('{"seed":7}')
            data = json.loads((root / "sources.json").read_text())
            data["sources"][0]["evidence"] = {
                "initial_state": {"path": "initial.json", "sha256": file_sha256(evidence)}
            }
            (root / "sources.json").write_text(json.dumps(data))
            load_recipe(path)
            evidence.write_text('{"seed":8}')
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                build_tasks(path)
            data["sources"][0]["revision"] = "main"
            (root / "sources.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "moving reference"):
                load_recipe(path)

    def test_invalid_targets_and_duplicate_generators_fail_before_collection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = recipe(root)
            path.write_text(path.read_text().replace("[0.4, 0.25]", "[100.0, 100.0]"))
            with self.assertRaisesRegex(ValueError, "reachable annulus"):
                load_recipe(path)

            class Entry:
                name = "rua.reach"

                def load(self):
                    return lambda: task_generators()["rua.reach"]

            plugin = task_generators()["rua.reach"]
            with patch("worldline.data_factory.generators.entry_points", return_value=[Entry()]):
                with patch.object(Entry, "load", return_value=lambda: plugin):
                    with self.assertRaisesRegex(ValueError, "duplicate task generator"):
                        task_generators()

    def test_native_template_pins_assets_and_rejects_held_out_relabeling(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = recipe(root)
            template = root / "template"
            shutil.copytree(ROOT / "examples/rua/reach-train", template)
            (template / "asset.txt").write_text("asset-v1")
            raw = path.read_text().split("[[task]]")[0]
            path.write_text(
                raw
                + """
[[task]]
id="template"
source="authored-reach-train"
generator="native-template"
[task.parameters]
template="template"
[task.initialization]
mode="seed-reset"
description="Template seed reset; no demo controller state is restored."
"""
            )
            manifest = build_tasks(path)
            self.assertTrue(any(name.endswith("asset.txt") for name in manifest["files"]))
            (template / "asset.txt").write_text("asset-v2")
            with self.assertRaisesRegex(ValueError, "different recipe/source version"):
                build_tasks(path)
            (template / "worldline.toml").write_text(
                (template / "worldline.toml").read_text().replace('split = "train"', 'split = "test"')
            )
            path.write_text(path.read_text().replace('output_dir = "output"', 'output_dir = "other"'))
            with self.assertRaisesRegex(ValueError, "held-out template"):
                build_tasks(path)
            self.assertFalse((root / "other/tasks").exists())
            self.assertTrue(list((root / "other").glob(".tasks.failed-*")))

    def test_incomplete_collection_does_not_publish_a_training_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = recipe(root)

            def incomplete(loaded, collector, tasks):
                return {
                    "id": collector["id"],
                    "status": "incomplete",
                    "batch_statuses": {"infra_error": 3},
                    "inputs": [],
                    "files": {},
                }

            with patch("worldline.data_factory.pipeline._collect", side_effect=incomplete):
                result = run_factory(path)
            self.assertEqual(result["status"], "incomplete")
            self.assertFalse((root / "output/dataset").exists())

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "install rua extra")
    def test_real_collection_failure_accounting_holdout_isolation_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = recipe(root)
            result = run_factory(path)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["samples"]["sft"], 2)
            self.assertEqual(result["samples"]["rl"], 4)
            self.assertEqual(result["summary"]["outcomes"]["success"], 3)
            self.assertEqual(result["summary"]["outcomes"]["failure"], 3)
            self.assertGreater(result["summary"]["metric_totals"]["n_turns"], 0)
            data = verify_package(root / "output/dataset")
            self.assertEqual(data["datasets"]["sft"]["export"]["load_stats"]["held_out"], 2)
            records = [
                json.loads(line) for line in (root / "output/dataset/splits/sft/train.jsonl").read_text().splitlines()
            ]
            self.assertEqual(records[0]["metadata"]["provenance"]["source"]["id"], "authored-reach-train")
            self.assertEqual(records[0]["metadata"]["provenance"]["data_factory"]["recipe_id"], "rua-factory-v1")
            self.assertEqual(records[0]["metadata"]["provenance"]["evaluation"]["max_actions"], 80)
            for manifest in (root / "output/executions").rglob("batches/*/manifest.json"):
                for row in json.loads(manifest.read_text())["runs"]:
                    self.assertEqual(len(row["attempts"]), 1)
            with patch("worldline.data_factory.pipeline._collect") as collect:
                self.assertEqual(run_factory(path, resume=True)["samples"], result["samples"])
                collect.assert_not_called()
            # An edited trajectory cannot be silently turned into new training data.
            trajectory = next((root / "output/executions").rglob("agent/trajectory.json"))
            trajectory.write_text("{}")
            with self.assertRaisesRegex(ValueError, "artifact missing or changed"):
                run_factory(path, resume=True)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "install rua extra")
    def test_model_collectors_produce_paired_data_and_resume_without_model_requests(self):
        from tests.test_model_entry import model_endpoint

        def respond(body):
            if len(body["messages"]) == 1:
                return 200, "OK"
            if body["model"] == "teacher-bad":
                return 200, '{"tool":"finish","arguments":{}}'
            obs = json.loads(body["messages"][-1]["content"])
            x, y = obs["target_position"]
            if (
                math.hypot(obs["tip_position"][0] - x, obs["tip_position"][1] - y) < 0.015
                and math.hypot(*obs["joint_velocities"]) < 0.1
            ):
                return 200, '{"tool":"finish","arguments":{}}'
            elbow = math.acos((x * x + y * y - 0.4**2 - 0.3**2) / (2 * 0.4 * 0.3))
            shoulder = math.atan2(y, x) - math.atan2(0.3 * math.sin(elbow), 0.4 + 0.3 * math.cos(elbow))
            return 200, json.dumps({"tool": "act", "arguments": {"action": {"joint_targets": [shoulder, elbow]}}})

        with (
            model_endpoint(respond, model_names=("teacher-good", "teacher-bad")) as (config, calls),
            tempfile.TemporaryDirectory() as temp,
        ):
            root = Path(temp)
            path = recipe(root)
            raw = path.read_text().split("[[collector]]")[0]
            for name in ("teacher-good", "teacher-bad"):
                raw += f'\n[[collector]]\nid="{name}"\nharness="json"\nmax_workers=2\n'
                raw += f'[collector.model]\nreference="{name}"\nbase_url={json.dumps(config.base_url)}\nrevision="fixture/1"\n'
            path.write_text(raw)
            result = run_factory(path)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["samples"], {"sft": 2, "rl": 4, "preference": 2})
            data_rows = [json.loads(line) for line in (root / "output/dataset/raw/sft.jsonl").read_text().splitlines()]
            self.assertEqual(data_rows[0]["metadata"]["provenance"]["model_source"]["reference"], "teacher-good")
            self.assertGreater(result["summary"]["usage_totals"]["total_tokens"], 0)
            count = len(calls)
            run_factory(path, resume=True)
            self.assertEqual(len(calls), count)
            data = root / "output/dataset/manifest.json"
            data.write_text(data.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "dataset manifest changed"):
                run_factory(path, resume=True)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "install rua extra")
    def test_resume_after_collector_checkpoint_failure_does_not_repeat_agent_failures(self):
        from worldline.data_factory.pipeline import _collect

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = recipe(root)
            path.write_text(path.read_text().split("[[collector]]")[0] + '\n[[collector]]\nid="noop"\nagent="noop"\n')

            def interrupted(*args):
                _collect(*args)
                raise RuntimeError("checkpoint write failed")

            with patch("worldline.data_factory.pipeline._collect", side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, "checkpoint write failed"):
                    run_factory(path)
            before = sorted((root / "output/executions").rglob("result.normalized.json"))
            result = run_factory(path, resume=True)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["samples"]["sft"], 0)
            self.assertEqual(sorted((root / "output/executions").rglob("result.normalized.json")), before)


if __name__ == "__main__":
    unittest.main()
