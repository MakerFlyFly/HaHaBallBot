# HaHaBallBot

<p align="center">
  <img src="Logo/HaHaBall.png" alt="HaHaBallBot Logo" width="220">
</p>


HaHaBallBot 是一个本地命令行文本改写工具。它使用 Qwen3-0.6B，把输入改写成夸张、魔性的“笑笑贡丸”风格。

```text
你：我是笑笑贡丸

HaHaBall： 哈哈，我是笑笑贡丸！真的要笑死了啦！笑啦！真的要笑死了啦！笑啦！

你：我今天要去公园

HaHaBall： 哈哈哈哈，我今天要去公园！真的要笑死了啦！毕竟今天是周末，我可是想看看风景的！笑啦！

你：看地上有个塑料袋

HaHaBall： 哈哈哈哈，地上有个塑料袋！我直接抓起它，扔进垃圾桶里，笑死了啦！

你：那是培根啦

HaHaBall： 哈哈哈哈，那是培根啦！真的要笑死了啦，我可没说错话！

```

## 环境要求

- Python 3.9 或更高版本
- 至少 4GB 可用磁盘空间用于模型、虚拟环境和运行缓存
- Windows、Linux 或 macOS

默认使用 CPU；如果当前 PyTorch 能识别 CUDA，则自动使用 NVIDIA GPU。

## 安装

建议使用虚拟环境。Windows PowerShell：

```powershell
py -3.9 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux 或 macOS：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

如果需要特定 CUDA 版本的 PyTorch，请先按照 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)安装对应版本，再安装其余依赖。

## 下载与校验模型

模型权重不会提交到 Git 仓库。首次使用前运行：

```bash
python download_model.py
```

模型默认保存到 `AI_Models/Qwen3-0.6B`。下载器从官方 ModelScope 仓库的 `master` 分支获取文件，并使用仓库内固定的文件大小和 SHA-256 清单锁定已验证内容。

只校验已有模型：

```bash
python download_model.py --verify-only
```

如果校验发现已有文件异常，下载器不会自动覆盖。确认需要重新下载异常文件后运行：

```bash
python download_model.py --repair
```

也可以下载到其他位置：

```bash
python download_model.py --output "D:/Models/Qwen3-0.6B"
```

## 使用

从仓库根目录启动：

```bash
python HaHaBallBot.py
```

输入内容后按回车即可生成改写。输入 `exit` 退出，也可以按 `Ctrl+C`。

使用其他模型目录：

```bash
python HaHaBallBot.py --model-path "D:/Models/Qwen3-0.6B"
```

`--model-path` 的相对路径按命令执行时的当前目录解析；不传参数时，默认路径始终相对于 `HaHaBallBot.py` 所在的仓库根目录，因此从其他工作目录启动也不会丢失模型路径。

## 模型与许可证

- 应用代码使用 [MIT License](LICENSE)。
- Qwen3-0.6B 来自 [Qwen 官方 ModelScope 仓库](https://modelscope.cn/models/Qwen/Qwen3-0.6B)，模型文件使用其 Apache-2.0 许可证。
- 模型权重、虚拟环境和运行缓存均由 `.gitignore` 排除，不会进入 Git 提交。
