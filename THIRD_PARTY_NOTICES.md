# Third-party notices

本仓库/发行包**不包含任何模型权重**。运行时依赖以下开源软件与模型（各自由用户安装/下载）：

| 组件 | 用途 | 许可 | 来源 |
|---|---|---|---|
| PyTorch（含 Intel XPU 版） | 训练框架 | BSD-3-Clause | https://pytorch.org |
| diffusers / transformers（Hugging Face） | SD1.5/SDXL 组件加载、VAE/CLIP | Apache-2.0 | https://github.com/huggingface/diffusers , https://github.com/huggingface/transformers |
| peft（Hugging Face） | LoRA 注入与保存 | Apache-2.0 | https://github.com/huggingface/peft |
| accelerate / safetensors / huggingface_hub | 模型加载与下载 | Apache-2.0 | https://github.com/huggingface |
| ONNX Runtime（Microsoft） | WD14 自动打标推理（CPU） | MIT | https://github.com/microsoft/onnxruntime |
| Pillow / NumPy | 图像处理 / 数组 | MIT-CMU / BSD-3-Clause | https://python-pillow.org , https://numpy.org |
| uv（Astral） | 可选：创建虚拟环境 | Apache-2.0 / MIT | https://github.com/astral-sh/uv |

## 可下载的模型（许可各自独立，以原仓库为准）

| 下载名 | 模型 | 许可 | 来源 |
|---|---|---|---|
| `sd15` | Stable Diffusion v1.5（diffusers fp16） | CreativeML OpenRAIL-M | https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5 |
| `sdxl-base` | Stable Diffusion XL Base 1.0（diffusers fp16） | CreativeML OpenRAIL++-M | https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0 |
| `animagine` | Animagine XL 4.0 Opt | OpenRAIL++ | https://huggingface.co/cagliostrolab/animagine-xl-4.0 |
| `wai` | WAI-Illustrious v17.0 | CDLA-Permissive-2.0 | https://huggingface.co/LyliaEngine/waiIllustriousSDXL_v170 |
| `vae-fix` | SDXL fp16-fix VAE | MIT | https://huggingface.co/madebyollin/sdxl-vae-fp16-fix |
| `tagger` | WD14 Tagger v3（wd-swinv2-tagger-v3） | Apache-2.0 | https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3 |

- 衍生的 LoRA 权重请遵守对应底模的许可（OpenRAIL 系列有使用限制条款）。
- LoRA Studio 的 WebUI 只在本机 `127.0.0.1` 提供服务，请勿暴露公网。
