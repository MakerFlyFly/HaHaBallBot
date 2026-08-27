import contextlib
import io
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import download_model
from model_utils import ModelFileIssue


class DownloadFlowTests(unittest.TestCase):
    def test_download_uses_modelscope_supported_revision_and_manifest_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            snapshot_download = mock.Mock()
            fake_modelscope = types.SimpleNamespace(snapshot_download=snapshot_download)
            with mock.patch.dict("sys.modules", {"modelscope": fake_modelscope}):
                download_model._download(Path(temporary_directory) / "model")

            snapshot_download.assert_called_once()
            call_arguments = snapshot_download.call_args.kwargs
            self.assertEqual(call_arguments["revision"], "master")
            self.assertEqual(
                set(call_arguments["allow_file_pattern"]),
                set(download_model.MODEL_FILES),
            )

    def test_existing_invalid_files_are_not_overwritten_without_repair(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory)
            issue = ModelFileIssue(model_path / "config.json", "文件异常")
            with mock.patch.object(download_model, "inspect_model", return_value=[issue]), mock.patch.object(
                download_model, "_has_any_model_file", return_value=True
            ), mock.patch.object(download_model, "_download") as download:
                with contextlib.redirect_stderr(io.StringIO()):
                    result = download_model.main(["--output", str(model_path)])

            self.assertEqual(result, 2)
            download.assert_not_called()

    def test_repair_on_missing_directory_starts_a_fresh_download(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "new-model"
            initial_issue = ModelFileIssue(model_path, "模型目录不存在")
            with mock.patch.object(
                download_model,
                "inspect_model",
                side_effect=[[initial_issue], []],
            ), mock.patch.object(
                download_model, "_has_any_model_file", return_value=False
            ), mock.patch.object(download_model, "_download") as download:
                with contextlib.redirect_stdout(io.StringIO()):
                    result = download_model.main(
                        ["--output", str(model_path), "--repair"]
                    )

            self.assertEqual(result, 0)
            download.assert_called_once_with(model_path.resolve(strict=False))

    def test_repair_only_removes_known_files_inside_model_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory).resolve()
            invalid_file = model_path / "config.json"
            invalid_file.write_text("invalid", encoding="utf-8")

            with contextlib.redirect_stdout(io.StringIO()):
                download_model._remove_invalid_files(
                    [ModelFileIssue(invalid_file, "文件异常")],
                    model_path,
                )

            self.assertFalse(invalid_file.exists())

    def test_repair_refuses_to_remove_file_outside_model_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory).resolve()
            model_path = temporary_path / "model"
            model_path.mkdir()
            outside_file = temporary_path / "config.json"
            outside_file.write_text("keep", encoding="utf-8")

            with self.assertRaises(RuntimeError):
                download_model._remove_invalid_files(
                    [ModelFileIssue(outside_file, "文件异常")],
                    model_path,
                )

            self.assertTrue(outside_file.exists())

    def test_repair_refuses_to_recursively_delete_a_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory).resolve()
            unexpected_directory = model_path / "config.json"
            unexpected_directory.mkdir()
            (unexpected_directory / "keep.txt").write_text("keep", encoding="utf-8")

            with self.assertRaises(RuntimeError):
                download_model._remove_invalid_files(
                    [ModelFileIssue(unexpected_directory, "文件异常")],
                    model_path,
                )

            self.assertTrue((unexpected_directory / "keep.txt").exists())

    def test_repair_unlinks_symlink_without_deleting_its_target(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory).resolve()
            target_file = model_path / "vocab.json"
            target_file.write_text("valid target", encoding="utf-8")
            symlink = model_path / "config.json"
            try:
                symlink.symlink_to(target_file.name)
            except OSError:
                mocked_symlink = mock.MagicMock(spec=Path)
                mocked_symlink.name = "config.json"
                mocked_symlink.parent.resolve.return_value = model_path
                mocked_symlink.is_symlink.return_value = True
                download_model._remove_invalid_files(
                    [ModelFileIssue(mocked_symlink, "符号链接异常")],
                    model_path,
                )
                mocked_symlink.unlink.assert_called_once_with()
                mocked_symlink.resolve.assert_not_called()
                self.assertTrue(target_file.is_file())
                return

            with contextlib.redirect_stdout(io.StringIO()):
                download_model._remove_invalid_files(
                    [ModelFileIssue(symlink, "符号链接异常")],
                    model_path,
                )

            self.assertFalse(symlink.exists())
            self.assertTrue(target_file.is_file())
            self.assertEqual(target_file.read_text(encoding="utf-8"), "valid target")

    def test_verify_only_and_repair_are_mutually_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()):
            result = download_model.main(["--verify-only", "--repair"])
        self.assertEqual(result, 2)


if __name__ == "__main__":
    unittest.main()
