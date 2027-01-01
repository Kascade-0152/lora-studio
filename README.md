# LoRA Studio — SD1.5 / SDXL LoRA 训练工坊（WebUI）

**Local WebUI LoRA trainer for SD1.5 & SDXL on Intel Arc iGPU (PyTorch XPU) / NVIDIA CUDA / Apple Silicon (Metal / MPS, M1–M6) / CPU — with WD14 auto-tagging, official base-model downloader, time estimator and trigger-word Markdown export. Ships no model weights.**

一套开箱用的 LoRA 训练工具（Windows / macOS）：**SD1.5 与 SDXL 双模型族**，网页界面选素材文件夹 / 精度 / 步数，实时预估训练时间，支持 **WD14 自动打标**、从**官方地址自动下载底模**，训练完自动导出三种 LoRA 格式并生成一份包含**激活提示词**的 Markdown。**本项目不包含任何模型权重。**

> ⚠️ 关于「三个训练模式」：Vulkan / OpenVINO 是**推理**后端（stable-diffusion.cpp / OpenVINO GenAI 只做推理，PyTorch 训练没有 Vulkan 后端）；
> 本工具的训练后端是 **核显 XPU（Intel Arc，torch+xpu）· NVIDIA CUDA（cu118/cu126/cu130）· Apple Silicon MPS（Metal，M1–M6）· CPU**。
> Apple 芯片上没有 OpenVINO / Vulkan，训练走 PyTorch 的 **MPS（Metal GPU）** 后端（macOS 13+）。

## 功能

- **WebUI（127.0.0.1:8790，简约单页）**
  - 素材文件夹：原生「选择文件夹…」弹窗 / 浏览 / 粘贴路径 → 自动扫描（数量、有/无 .txt、分辨率、缩略图）
  - **自动打标（WD14 ONNX）**：一键给素材生成同名 `.txt`（触发词 + Danbooru 标签）；阈值 / 覆盖可调（约 0.5 秒/张，CPU）
  - 基底模型：`models/` 自动扫描（SD1.5 / SDXL 自动识别，diffusers 目录或单文件 .safetensors），模型族 / 底模下拉选择
  - 运行设备：核显 XPU / NVIDIA CUDA（cu130/cu126/cu118）/ **Apple Silicon MPS（Metal，M1–M6）** / CPU 六后端单选 + 可用性探测；**精度** auto / fp16 / bf16 / fp32
  - 训练配置：输出名、rank/alpha、lr、repeats、epochs、**手动指定总步数**、分桶分辨率（SD1.5 512/768，SDXL 1024）、保存/日志间隔、梯度检查点
  - **推算（随配置实时刷新）**：训练步数、内存/显存占用、需要多少张图、**预计训练耗时**；告警提示
  - 训练：进度条、**loss 曲线**、实时 s/步 与**剩余时间 ETA**、显存/可用内存、日志；可取消、可续训
  - **触发词 Markdown**：训练完成自动生成 `out/<名字>/<名字>.md`（激活提示词 + 负提示词 + 使用建议），页面内可复制/下载
- **导出三种格式**（`out/<名字>/export/`）：`<名字>-kohya.safetensors`（ComfyUI / A1111 / WebUI / Forge）、`<名字>-peft.safetensors`（HF peft）、`diffusers-adapter/…/pytorch_lora_weights.safetensors`（diffusers）
- **命令行**：`train_worker.py` 可直接跑训练（支持 `--resume auto` 断点续训）
- **模型下载脚本**：`scripts/download_models.py`（官方 HuggingFace 地址，支持 `--mirror` 国内镜像 / `--proxy` 代理 / 断点续传）

## 实测（Core Ultra 5 338H / Arc B370 核显 / 32 GB；torch 2.14.1+xpu · diffusers 0.40 · peft 0.22）

| 模型族 | 设备 | 精度 | 分辨率 | 训练速度（稳态） | 内存 / 共享显存峰值 |
|---|---|---|---|---|---|
| SD1.5 | 核显 XPU | bf16 | 512 | **0.6–0.8 秒/步**（每个新分辨率桶首次 ~7 秒编译） | ~5.3 GB |
| SD1.5 | CPU | fp32 | 512 | ~6 秒/步 | ~4–5 GB |
| SDXL | 核显 XPU | bf16 | 1024 | **2.1–2.4 秒/步**（每个新分辨率桶首次 ~10 秒编译） | ~10.8 GB |
| SDXL | CPU | fp32 | 1024 | 约 1–2 分钟/步（估算，仅验证流程用） | ~15 GB+ |

例：SDXL 30 张 × repeats 10 × epochs 7 = **2100 步 ≈ 1.3 小时**（XPU）；SD1.5 1200 步 ≈ 14 分钟（XPU）。
首次训练各分辨率桶会各花一次 7–10 秒做 XPU 内核编译，之后稳态。自动打标（WD14 swinv2-v3）：~0.5 秒/张（CPU）。

**Apple Silicon / M6（PyTorch MPS，Metal）**：作者没有 Mac，**未在真机实测**。估算器按 SD1.5 ≈1.8 秒/步 @512、SDXL ≈5.0 秒/步 @1024 起算，训练开始后按实测 s/步自动更新 ETA。
- M6 统一内存最高 32GB（170 GB/s）：SDXL 1024 + 梯度检查点统一内存占用约 11GB+ → 建议 24GB/32GB 版本；16GB 版本建议 SD1.5 或降低分辨率
- MPS 的 autocast 只支持 fp16：`auto` / `bf16` 在 MPS 上一律按 fp16 运行；个别算子未在 Metal 实现时自动回落 CPU（已默认设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`）

## 目录结构

```
lora-studio/
├─ app.py                 启动入口（--port / --no-browser）
├─ server.py              本地 Web 服务（stdlib http.server）
├─ train_worker.py        训练 worker（子进程 CLI；也可直接命令行）
├─ lora_studio/
│  ├─ config.py           配置 + 模型注册表（自动识别 SD1.5/SDXL、VAE、tagger）
│  ├─ devices.py          5 个后端定义 + torch 环境探测
│  ├─ estimator.py        步数 / 内存 / 图片数 / 预计耗时 推算（按模型族校准）
│  ├─ dataset_core.py     素材扫描 + 分桶预处理（512/768/1024 档）
│  ├─ train_core.py       训练核心（SD1.5 + SDXL；设备自适应、混合精度、检查点续训）
│  ├─ tagger.py           WD14 ONNX 自动打标
│  ├─ trigger_md.py       激活提示词 Markdown 生成
│  └─ export_core.py      peft → kohya / diffusers 导出
├─ web/index.html         简约 UI（单文件，无外部资源）
├─ scripts/download_models.py  官方底模 / VAE / 打标模型下载器
├─ setup/install_backend.ps1   安装训练后端（Windows：xpu / cu130 / cu126 / cu118 / cpu）
├─ setup/install_backend.sh    安装训练后端（macOS / Linux：mps / cpu / cu130 / cu126 / cu118）
├─ config.example.json    配置模板
├─ package.py             打包 dist/lora-studio-<ver>.zip
├─ start.bat              Windows 双击启动
├─ start.sh               macOS / Linux 启动脚本
├─ models/                （自行下载）底模 / VAE / tagger —— 不入库
├─ data/<name>/dataset/   预处理后的分桶数据
├─ out/<name>/            cache / ckpt-XXXXX / export / <name>.md（触发词）/ diffusers-adapter
└─ logs/ cache/           任务日志、缓存
```

## 快速开始

### 1) 安装后端（一次）

```powershell
.\setup\install_backend.ps1 -Backend xpu     # Intel Arc 核显（torch+xpu，本机 B370）
.\setup\install_backend.ps1 -Backend cu126   # NVIDIA CUDA（可选 cu130 / cu118 / cpu）
```
```bash
# macOS / Apple Silicon（M1–M6，Metal / MPS）
chmod +x setup/install_backend.sh start.sh
./setup/install_backend.sh mps               # 建 .venv + PyPI 默认 torch（macOS arm64 轮子自带 MPS）+ 依赖
```
脚本在应用目录建 `.venv`，安装 torch + diffusers / transformers / peft / accelerate / safetensors / pillow / numpy / huggingface_hub / onnxruntime。

### 2) 下载底模（官方地址，不含在项目里）

```powershell
python scripts\download_models.py --list                 # 查看清单（模型 / 许可 / 大小）
python scripts\download_models.py --set sd15             # SD1.5 官方 diffusers（fp16）→ models\sd15\
python scripts\download_models.py --set sdxl-base        # SDXL base 官方 diffusers（fp16）→ models\sdxl-base\
python scripts\download_models.py --set animagine        # Animagine XL 4.0 Opt（单文件 SDXL）
python scripts\download_models.py --set wai              # WAI-Illustrious v17.0（单文件 SDXL）
python scripts\download_models.py --set vae-fix          # SDXL fp16-fix VAE
python scripts\download_models.py --set tagger           # WD14 自动打标模型
# 国内镜像 / 代理（支持断点续传，重跑即可）
python scripts\download_models.py --set sd15 --mirror
python scripts\download_models.py --set sd15 --proxy http://127.0.0.1:7897
```
下载源均为官方仓库：`stable-diffusion-v1-5/stable-diffusion-v1-5`、`stabilityai/stable-diffusion-xl-base-1.0`、`cagliostrolab/animagine-xl-4.0`、`LyliaEngine/waiIllustriousSDXL_v170`、`madebyollin/sdxl-vae-fp16-fix`、`SmilingWolf/wd-swinv2-tagger-v3`（许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）。

### 3) 启动

```powershell
start.bat          # 或 .venv\Scripts\python.exe app.py --port 8790
```
```bash
./start.sh         # macOS / Linux（或 .venv/bin/python app.py --port 8790）
```
浏览器打开 `http://127.0.0.1:8790`。macOS 上下载底模同样用 `.venv/bin/python scripts/download_models.py --set sd15`（或 `sdxl-base` / `animagine` / `tagger` 等）。

### 4) WebUI 流程
1. **训练素材**：点「选择文件夹…」选放图片的文件夹 → 「扫描」（可先点 **自动打标（WD14）** 生成 .txt）
2. **基底模型**：选模型族（SD1.5 / SDXL）→ 选底模（`models/` 里自动列出）
3. **运行设备**：选 **核显 (Intel Xe3 核显 XPU)** / CUDA / CPU，精度 auto（GPU→fp16；SDXL→bf16；CPU→fp32）
4. **训练配置**：输出名、触发词、模板、rank、repeats/epochs 或**手动步数**
5. 右侧「推算」实时看步数 / 内存 / **预计耗时**
6. 点「**开始训练**」→ 看进度条 / loss 曲线 / 剩余时间；完成后自动导出 + 生成**触发词 Markdown**
7. 页面下方「触发词 Markdown（激活提示词）」可**复制 / 下载 .md**

## 命令行

```powershell
# SD1.5（diffusers 目录底模）
python train_worker.py --src "D:\pics\mycat" --name mycat --family sd15 --model sd15 --backend xpu --repeats 10 --epochs 5
# SDXL（单文件或 diffusers 目录底模，分辨率默认 1024）
python train_worker.py --src "D:\pics\reimu" --name reimu --family sdxl --model animagine-xl-4.0-opt --backend xpu --dtype bf16 --steps 1200
# 续训
python train_worker.py ... --resume auto
```

## 激活提示词 Markdown（自动生成）

训练完成后 `out/<名字>/<名字>.md`，示例：

```markdown
# inuyasha · LoRA 激活提示词
| 触发词 (trigger) | `inuyasha` |
| 模型族 | SDXL | 底模 | animagine-xl-4.0-opt | rank/alpha | 32/16 | 总步数 | 2100 |
## 推荐正提示词（激活提示词）
```text
1boy, inuyasha, silver hair, dog ears, red robe, anime screenshot, masterpiece, best quality
```
## 推荐负提示词
```text
lowres, bad anatomy, …
```
## 使用建议
- ComfyUI / A1111 / WebUI / Forge：加载 `inuyasha-kohya.safetensors`（不要用 peft / diffusers 版）
- LoRA 权重 0.6–1.0 …
```

## 原模型与许可

本仓库**不包含模型权重**；下列模型由用户通过 `scripts/download_models.py` 从官方地址下载，许可各自独立：

| 模型 | 原仓库（官方） | 许可 |
|---|---|---|
| Stable Diffusion v1.5 | https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5 | CreativeML OpenRAIL-M |
| Stable Diffusion XL Base 1.0 | https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0 | CreativeML OpenRAIL++-M |
| Animagine XL 4.0 | https://huggingface.co/cagliostrolab/animagine-xl-4.0 | OpenRAIL++ |
| WAI-Illustrious v17.0 | https://huggingface.co/LyliaEngine/waiIllustriousSDXL_v170 | CDLA-Permissive-2.0 |
| SDXL VAE fp16-fix | https://huggingface.co/madebyollin/sdxl-vae-fp16-fix | MIT |
| WD14 Tagger v3 (swinv2) | https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3 | Apache-2.0 |

## 已知限制

- SDXL 需要 32GB 内存（XPU 共享内存峰值约 11GB）；16GB 机器不建议 SDXL
- 每个**新分辨率桶**第一次训练会各花 7–10 秒做 XPU 内核编译（一次性）；之后稳态
- SDXL 在 CPU 上极慢（分钟级/步），仅用于验证流程
- SD1.5 训练需要 diffusers 格式底模目录（`download_models.py --set sd15` 提供）；SDXL 支持 diffusers 目录或单文件 `.safetensors`
- 自动打标模型为 CPU 推理（ONNX Runtime）；训练只用 UNet LoRA（不训练文本编码器）
- NVIDIA CUDA（cu130 / cu126 / cu118）与 XPU 共用同一套训练代码路径，但作者本机无 N 卡，**CUDA 未在真机实测**；估算器的 CUDA 速度/显存常数为经验值，训练开始后按实测 s/步 更新 ETA
- RTX 20 / GTX 16 等无原生 bf16 的旧卡：SDXL 精度选 `fp16`（选 `auto` 也会自动回落到 fp16）；`cu118` 轮子锁定 torch 2.7.1
- Apple Silicon（MPS / Metal）：作者没有 Mac，**未在真机实测**；仅 macOS 13+ 可用；MPS autocast 只支持 fp16（auto/bf16 按 fp16 运行）；16GB 统一内存的 M6 跑 SDXL 1024 容易内存不足（建议 24–32GB 或 SD1.5）；网页「选择文件夹…」弹窗需要带 Tk 的 Python（可用「浏览」/粘贴路径代替）
- WebUI 只监听 `127.0.0.1`，请勿暴露公网

## License

**MIT License**（见 [LICENSE](LICENSE)）。可自由使用、修改、再分发，保留版权与许可声明即可。

**NA (No Anthropic) 声明**：作者不授权 Anthropic PBC 及其关联公司、产品、模型或代理以任何目的使用、复制、修改或分发本仓库内容。本仓库为个人开源作品，与 Anthropic 无任何关联。
**NA (No Anthropic)**: The author does not grant Anthropic PBC, its affiliates, products, models or agents permission to use, copy, modify, or distribute any part of this repository for any purpose.

第三方组件许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
