"""Shared model location and integrity helpers for HaHaBallBot."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Union


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "AI_Models" / "Qwen3-0.6B"
MANIFEST_PATH = PROJECT_ROOT / "model_manifest.json"


def _load_manifest() -> Dict[str, object]:
    with MANIFEST_PATH.open("r", encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)

    if not isinstance(manifest.get("model_id"), str):
        raise ValueError("model_manifest.json 缺少 model_id")
    if not isinstance(manifest.get("revision"), str):
        raise ValueError("model_manifest.json 缺少 revision")
    if not isinstance(manifest.get("files"), dict):
        raise ValueError("model_manifest.json 缺少 files")
    return manifest


MODEL_MANIFEST = _load_manifest()
MODEL_ID = str(MODEL_MANIFEST["model_id"])
MODEL_REVISION = str(MODEL_MANIFEST["revision"])
MODEL_FILES: Mapping[str, Mapping[str, object]] = MODEL_MANIFEST["files"]  # type: ignore[assignment]

RUNTIME_MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


@dataclass(frozen=True)
class ModelFileIssue:
    """One missing or invalid model file."""

    path: Path
    reason: str

    def __str__(self) -> str:
        return f"{self.path}: {self.reason}"


def resolve_model_path(value: Optional[Union[str, Path]] = None) -> Path:
    """Resolve a CLI model path without depending on the process working directory."""

    if value is None:
        return DEFAULT_MODEL_PATH

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve(strict=False)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            chunk = source.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def inspect_model(
    model_path: Union[str, Path],
    *,
    verify_hashes: bool = False,
    file_names: Optional[Iterable[str]] = None,
    manifest: Optional[Mapping[str, Mapping[str, object]]] = None,
) -> List[ModelFileIssue]:
    """Inspect expected model files and return every problem found."""

    root = Path(model_path).expanduser().resolve(strict=False)
    expected_files = MODEL_FILES if manifest is None else manifest
    names = tuple(expected_files) if file_names is None else tuple(file_names)

    if not root.is_dir():
        return [ModelFileIssue(root, "模型目录不存在")]

    issues: List[ModelFileIssue] = []
    for name in names:
        spec = expected_files[name]
        path = root / name
        if not path.is_file():
            issues.append(ModelFileIssue(path, "文件缺失"))
            continue

        expected_size = int(spec["size"])
        try:
            actual_size = path.stat().st_size
        except OSError as error:
            issues.append(ModelFileIssue(path, f"无法读取文件信息：{error}"))
            continue
        if actual_size != expected_size:
            issues.append(
                ModelFileIssue(
                    path,
                    f"大小不符（应为 {expected_size} 字节，实际为 {actual_size} 字节）",
                )
            )
            continue

        if verify_hashes:
            expected_hash = str(spec["sha256"]).lower()
            try:
                actual_hash = sha256_file(path)
            except OSError as error:
                issues.append(ModelFileIssue(path, f"无法读取文件内容：{error}"))
                continue
            if actual_hash != expected_hash:
                issues.append(
                    ModelFileIssue(
                        path,
                        f"SHA-256 不符（应为 {expected_hash}，实际为 {actual_hash}）",
                    )
                )

    return issues


def format_issues(issues: Iterable[ModelFileIssue]) -> str:
    """Format validation issues as an indented human-readable list."""

    return "\n".join(f"  - {issue}" for issue in issues)
