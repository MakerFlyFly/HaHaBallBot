"""Download and verify the pinned Qwen model used by HaHaBallBot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from model_utils import (
    MODEL_FILES,
    MODEL_ID,
    MODEL_REVISION,
    PROJECT_ROOT,
    ModelFileIssue,
    format_issues,
    inspect_model,
    resolve_model_path,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="下载或校验 HaHaBallBot 的本地模型。")
    parser.add_argument(
        "--output",
        type=Path,
        help="模型保存目录；默认是项目内的 AI_Models/Qwen3-0.6B。",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="只校验已有文件，不访问网络或下载。",
    )
    parser.add_argument(
        "--repair",
        action="store_true",
        help="明确允许删除并重新下载校验失败的模型文件。",
    )
    return parser


def _has_any_model_file(model_path: Path) -> bool:
    return any((model_path / name).exists() for name in MODEL_FILES)


def _print_failures(model_path: Path, issues: Sequence[ModelFileIssue]) -> None:
    print(f"模型校验失败：{model_path}", file=sys.stderr)
    print(format_issues(issues), file=sys.stderr)


def _remove_invalid_files(issues: Sequence[ModelFileIssue], model_path: Path) -> None:
    root = model_path.resolve(strict=False)
    for issue in issues:
        path = issue.path
        resolved_parent = path.parent.resolve(strict=False)
        if resolved_parent != root or path.name not in MODEL_FILES:
            raise RuntimeError(f"拒绝删除模型目录之外的文件：{path}")
        if path.is_symlink() or path.is_file():
            path.unlink()
            print(f"已移除异常文件：{path.name}")
        elif path.exists():
            raise RuntimeError(
                f"模型文件位置被目录占用，未自动递归删除，请手动检查：{path}"
            )


def _download(model_path: Path) -> None:
    try:
        from modelscope import snapshot_download
    except ImportError as error:
        requirements_path = PROJECT_ROOT / "requirements.txt"
        raise RuntimeError(
            f'缺少 modelscope；请先运行 "{sys.executable}" -m pip install '
            f'-r "{requirements_path}"'
        ) from error

    model_path.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        model_id=MODEL_ID,
        revision=MODEL_REVISION,
        local_dir=str(model_path),
        allow_file_pattern=list(MODEL_FILES),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify_only and args.repair:
        print("--verify-only 与 --repair 不能同时使用。", file=sys.stderr)
        return 2

    model_path = resolve_model_path(args.output)
    issues = inspect_model(model_path, verify_hashes=True)

    if args.verify_only:
        if issues:
            _print_failures(model_path, issues)
            return 1
        print(f"模型校验通过：{model_path}")
        return 0

    has_existing_files = _has_any_model_file(model_path)
    if not issues:
        print(f"模型已存在且校验通过：{model_path}")
        return 0

    if has_existing_files and not args.repair:
        _print_failures(model_path, issues)
        print(
            "检测到不完整或异常的现有文件，未进行覆盖。确认修复后请追加 --repair。",
            file=sys.stderr,
        )
        return 2

    if args.repair and has_existing_files:
        try:
            _remove_invalid_files(issues, model_path)
        except (OSError, RuntimeError) as error:
            print(f"无法安全清理异常文件：{error}", file=sys.stderr)
            return 2

    print(f"正在下载 {MODEL_ID}@{MODEL_REVISION} 到 {model_path}……")
    try:
        _download(model_path)
    except Exception as error:
        print(f"模型下载失败：{error}", file=sys.stderr)
        print("保留已下载文件，可使用 --repair 重试。", file=sys.stderr)
        return 3

    issues = inspect_model(model_path, verify_hashes=True)
    if issues:
        _print_failures(model_path, issues)
        return 1

    print(f"模型下载并校验完成：{model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
