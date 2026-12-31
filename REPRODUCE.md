# 复现指南

直接查看结果只需下载 [v1.0.0 私有附件](https://github.com/SkyAerope/minicpm-o-5-5-grounding/releases/tag/v1.0.0)。解压后打开 index.html，保留相邻的 screens、cases、audio 文件夹。附件使用预览图，模型输入使用原始 PNG。

## 1. 从结果离线复算

在项目根目录使用 Python 3.12 和 uv。运行以下命令不会申请 GPU。verify.py 将语音逐个与清单中的 SHA-256 比较，然后在隔离目录中读取已发布的 JSONL 并复算统计。默认不需要下载模型或截图。

```sh
uv sync --frozen
uv run --frozen python verify.py
uv run --frozen python -m unittest discover -s outputs
```

四个统计文件应分别显示 OK。这里验证的是固定预测的计算结果。即使关闭采样，跨机器推理也可能有数值差异。详见 [实验方法](METHODS.md)。

## 2. 重建原始输入

[输入清单](inputs/manifest.json) 是复现样本和顺序的依据。每个条目包含文件名、原图尺寸、原始指令、实验语言、最终指令、像素标注框及 PNG、WAV 的 SHA-256。模型从未收到标注，已知区域裁剪实验只用标注生成局部输入。所有音频均为本次合成，单声道 16 kHz。样本文件来自以下版本，请遵守各自的许可条款。

- [ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/tree/210e78d3844251110bff86c95835ebd37a6930fa) 在有中文指令的条目中以随机种子 55 打乱并按文件名去重，前 12 张用于选协议，其后 158 张用于正式评估。
- [ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c) 按平台和控件类型分层，各抽 20 条，统一转为 xyxy。原图压缩包约 1.33 GB。

```sh
uv run --frozen python prepare_inputs.py
```

只做第二轮可追加 `--pro-only`。已有以样本 ID 命名的 PNG 时，可追加 `--cache 路径`。缺图时会联网拉取。脚本在 work 目录生成 pairs.zip（170 张）、direct.zip（120 张）以及独立转写 work/asr.json。预期每个压缩包包括 rows.json 以及每个 ID 的一张 PNG 和一个 WAV。校验针对内容，不依赖 ZIP 写入时间。

独立 ASR 默认直接使用已发布的转写。若需从头转写，将 [SenseVoice 模型](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2) 解压到 work，再运行 `uv run --frozen --extra asr python outputs/asr.py`。Windows 合成脚本 speech.ps1 仅供了解生成过程，重合成的波形可能不同，严格复现使用仓库内音频。

## 3. 用自己的 Modal 账号重新推理

以下命令会产生费用。使用独立 Modal 环境并先核对预算和 GPU 配额。默认卷名为 minicpm-o55-grounding-v1。账户下如有同名卷，使用新环境避免覆盖。模型加载信任固定版本的 [MiniCPM-o 5.5 远端代码](https://huggingface.co/openbmb/MiniCPM-o-5_5/tree/22e33b1e4e59ae15bf1ea925605e6c79917dfd32)。权重约 67 GiB，卷内路径为 /o55。首次准备需要下载，已有正确权重即可跳过 prepare。仓库未包含密码、模型权重或原实验者的 Modal 卷访问权限。

```sh
uv run --frozen modal run outputs/bench.py::prepare
uv run --frozen modal volume put minicpm-o55-grounding-v1 work/pairs.zip /pairs.zip
uv run --frozen modal volume put minicpm-o55-grounding-v1 work/direct.zip /direct.zip
```

为避免覆盖快照，在仓库根目录创建独立运行目录。下例使用 PowerShell。只做专业集消融时可跳过 direct.zip 和第一轮两条推理命令，保留原始 direct.jsonl 用于跨轮比较。

```powershell
New-Item -ItemType Directory work/run/outputs, work/run/work
Copy-Item outputs/*.py, outputs/transcripts.json work/run/outputs/
Copy-Item work/asr.json work/run/work/
$python = (Resolve-Path .venv/Scripts/python.exe).Path
Set-Location work/run
& $python -m modal run outputs/bench.py::main
& $python -m modal run outputs/bench.py::supplement
& $python -m modal run outputs/ablate.py::main
& $python -m modal run outputs/zoom.py::main
```

分别生成 predictions.jsonl、direct.jsonl、ablation.jsonl、zoom.jsonl。建议核对条目数 328、278、158、158。若仅消融，请在 work/run 下执行 `Copy-Item ../../outputs/direct.jsonl outputs/`。消融脚本可按已完成 ID 续跑；其他三项使用独占创建避免覆盖。单次超时不能保证账单上限。GPU 镜像依赖安装记录见 [modal-environment.txt](modal-environment.txt)，本地环境由 uv.lock 锁定。远端镜像含浮动依赖，未验证全新账户的逐点复现。

## 4. 生成报告

在具有对应 JSONL 的目录运行。前两条仅生成统计，移除 --stats-only 时需先准备 work/data 中的原图。后两条会生成 HTML 并引用 outputs/screens 和 outputs/audio。若使用上方独立运行目录，可将根目录的 work/data、work/pairs.zip、work/direct.zip 复制到该运行目录的 work 下，再运行 outputs/media.py。原图及数据齐备后可用 outputs/audit.py 复核第一轮不同坐标规则。audit.html 的案例文字仅适用于发布快照。

```sh
python outputs/report.py --stats-only
python outputs/direct_report.py --stats-only
python outputs/ablation_report.py
python outputs/zoom_report.py
```

上面 python 指向项目虚拟环境。仓库中的快照与 HTML 展示按不同实验分开，切勿把裁剪诊断与实际自动选区合并计分。
