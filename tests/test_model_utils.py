import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import model_utils


class ModelPathTests(unittest.TestCase):
    def test_default_model_path_is_anchored_to_project(self):
        expected = Path(model_utils.__file__).resolve().parent / "AI_Models" / "Qwen3-0.6B"
        with tempfile.TemporaryDirectory() as temporary_directory:
            previous_directory = Path.cwd()
            try:
                os.chdir(temporary_directory)
                self.assertEqual(model_utils.resolve_model_path(), expected)
            finally:
                os.chdir(previous_directory)

    def test_relative_custom_path_is_anchored_to_current_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            previous_directory = Path.cwd()
            try:
                os.chdir(temporary_directory)
                expected = Path(temporary_directory).resolve() / "models" / "qwen"
                self.assertEqual(model_utils.resolve_model_path("models/qwen"), expected)
            finally:
                os.chdir(previous_directory)


class ModelInspectionTests(unittest.TestCase):
    def setUp(self):
        self.content = b"abc"
        self.manifest = {
            "sample.bin": {
                "size": len(self.content),
                "sha256": hashlib.sha256(self.content).hexdigest(),
            }
        }

    def test_valid_file_passes_size_and_hash_checks(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory)
            (model_path / "sample.bin").write_bytes(self.content)
            self.assertEqual(
                model_utils.inspect_model(
                    model_path,
                    verify_hashes=True,
                    manifest=self.manifest,
                ),
                [],
            )

    def test_size_mismatch_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory)
            (model_path / "sample.bin").write_bytes(b"wrong")
            issues = model_utils.inspect_model(model_path, manifest=self.manifest)
            self.assertEqual(len(issues), 1)
            self.assertIn("大小不符", issues[0].reason)

    def test_same_size_hash_mismatch_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory)
            (model_path / "sample.bin").write_bytes(b"xyz")
            issues = model_utils.inspect_model(
                model_path,
                verify_hashes=True,
                manifest=self.manifest,
            )
            self.assertEqual(len(issues), 1)
            self.assertIn("SHA-256 不符", issues[0].reason)

    def test_missing_directory_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_path = Path(temporary_directory) / "missing"
            issues = model_utils.inspect_model(missing_path, manifest=self.manifest)
            self.assertEqual(len(issues), 1)
            self.assertIn("目录不存在", issues[0].reason)


class CommandLineTests(unittest.TestCase):
    def test_app_reports_missing_model_before_importing_runtime(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_path = Path(temporary_directory) / "missing-model"
            environment = os.environ.copy()
            environment["PYTHONUTF8"] = "1"
            result = subprocess.run(
                [
                    sys.executable,
                    str(model_utils.PROJECT_ROOT / "HaHaBallBot.py"),
                    "--model-path",
                    str(missing_path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=environment,
                cwd=temporary_directory,
                check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("模型目录不存在", result.stderr)
            self.assertIn(str(model_utils.PROJECT_ROOT / "download_model.py"), result.stderr)
            self.assertIn(sys.executable, result.stderr)


if __name__ == "__main__":
    unittest.main()
