"""Command-line entry point for HaHaBallBot."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

from model_utils import (
    PROJECT_ROOT,
    RUNTIME_MODEL_FILES,
    format_issues,
    inspect_model,
    resolve_model_path,
)


SYSTEM_PROMPT = """
你是一个“笑笑贡丸语气改写器”。

请将用户输入改写成魔性、无厘头的搞笑口吻：
1.使用简短口语句，情绪夸张，适当重复词语。
2.经常加入“哈哈哈哈”“我真的要笑死了啦”“笑死了啦”“笑啦”口头禅。

必须保留原意，不新增关键事实，不回答内容，也不解释改写过程，只输出改写后的文本。
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="使用本地 Qwen3-0.6B 将输入改写为 HaHaBall 风格。"
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        help="模型目录；相对路径按当前工作目录解析。",
    )
    return parser


def check_model_path(model_path: Path) -> bool:
    issues = inspect_model(model_path, file_names=RUNTIME_MODEL_FILES)
    if not issues:
        return True

    print(f"无法使用模型目录：{model_path}", file=sys.stderr)
    print(format_issues(issues), file=sys.stderr)
    print("\n请先下载或检查模型：", file=sys.stderr)
    print(
        f'  "{sys.executable}" "{PROJECT_ROOT / "download_model.py"}" '
        f'--output "{model_path}"',
        file=sys.stderr,
    )
    return False


def run_chat(model_path: Path) -> int:
    # This application is PyTorch-only. Explicitly disable optional backends so a
    # broken global TensorFlow/Flax install cannot interfere with Transformers.
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        print(f"缺少运行依赖：{error}", file=sys.stderr)
        print(
            f'请运行："{sys.executable}" -m pip install -r '
            f'"{PROJECT_ROOT / "requirements.txt"}"',
            file=sys.stderr,
        )
        return 3

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"正在从 {model_path} 加载模型（设备：{device}）……")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype="auto",
        ).to(device)
        model.eval()
    except Exception as error:
        print(f"模型加载失败：{error}", file=sys.stderr)
        print(
            f'请运行："{sys.executable}" "{PROJECT_ROOT / "download_model.py"}" '
            f'--output "{model_path}" --verify-only',
            file=sys.stderr,
        )
        return 4

    while True:
        try:
            user_input = input("\n你：")
        except EOFError:
            print("\n输入已结束，再见！")
            return 0
        except KeyboardInterrupt:
            print("\n已取消，再见！")
            return 0

        if user_input.strip().lower() == "exit":
            return 0

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_input},
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(text, return_tensors="pt").to(device)

        try:
            with torch.inference_mode():
                outputs = model.generate(**inputs, max_new_tokens=100)
        except KeyboardInterrupt:
            print("\n生成已取消，再见！")
            return 0

        new_tokens = outputs[0][inputs.input_ids.shape[1] :]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)
        print("\nHaHaBall：", response)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    model_path = resolve_model_path(args.model_path)
    if not check_model_path(model_path):
        return 2
    return run_chat(model_path)


if __name__ == "__main__":
    raise SystemExit(main())
