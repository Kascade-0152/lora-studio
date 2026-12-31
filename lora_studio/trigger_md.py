# -*- coding: utf-8 -*-
"""生成包含「激活提示词」的 markdown 文件：out/<name>/<name>.md

训练完成后由 train_worker 自动调用；WebUI 训练结束会展示内容并可复制/下载。
"""
from __future__ import annotations

import time
from pathlib import Path

DEFAULT_NEGATIVE = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, "
    "cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, "
    "username, blurry"
)


def _fmt_dur(sec) -> str:
    try:
        sec = float(sec)
    except Exception:  # noqa: BLE001
        return str(sec)
    if sec < 90:
        return f"{sec:.0f} 秒"
    if sec < 3600:
        return f"{sec/60:.1f} 分钟"
    return f"{sec/3600:.2f} 小时"


def build_trigger_md(name: str, info: dict) -> str:
    info = info or {}
    family = str(info.get("family") or "sd15").lower()
    fam_label = "SDXL" if family == "sdxl" else "SD1.5"
    trigger = (info.get("trigger") or "").strip() or name
    template = (info.get("template") or "a photo of {trigger}, high quality").strip()
    filled = template.replace("{trigger}", trigger).replace(", ,", ",").strip(", ")
    negative = (info.get("negative") or DEFAULT_NEGATIVE).strip()
    extra = ("masterpiece, best quality, newest, absurdres, highres" if family == "sdxl"
             else "masterpiece, best quality, highres")
    fam_hint = ("本 LoRA 为 **SDXL** 训练：需搭配 SDXL 底模（SDXL base / Animagine / Illustrious 系）使用，SD1.5 底模不能加载。"
                if family == "sdxl" else
                "本 LoRA 为 **SD1.5** 训练：需搭配 SD1.5 底模使用（如 7th_anime / mistoon 等），SDXL 底模不能加载。")
    rank = info.get("rank", "?"); alpha = info.get("alpha", rank)
    steps = info.get("steps", "?")
    res = info.get("resolution", "?")
    lr = info.get("lr", "?")
    dtype = info.get("dtype", "?"); backend = info.get("backend", "?")
    sec = info.get("elapsed_seconds")
    base_model = info.get("base_model") or "(未记录)"
    images = info.get("images", "?")

    lines = [
        f"# {name} · LoRA 激活提示词",
        "",
        f"> 由 LoRA Studio 生成 · {time.strftime('%Y-%m-%d %H:%M')}",
        "",
        "## 基本信息",
        "| 项目 | 值 |",
        "|---|---|",
        f"| 触发词 (trigger) | `{trigger}` |",
        f"| 模型族 | {fam_label} |",
        f"| 底模 | {base_model} |",
        f"| rank / alpha | {rank} / {alpha} |",
        f"| 学习率 | {lr} |",
        f"| 总步数 | {steps} |",
        f"| 分桶分辨率 | {res} |",
        f"| 训练精度 / 设备 | {dtype} / {backend} |",
        f"| 训练耗时 | {_fmt_dur(sec) if sec is not None else '—'} |",
        f"| 数据集 | {images} 张 |",
        "",
        "## 推荐正提示词（激活提示词）",
        "```text",
        filled,
        "```",
        "",
        "## 加质量词 / 风格词",
        "```text",
        f"{filled}, {extra}",
        "```",
        "",
        "## 推荐负提示词",
        "```text",
        negative,
        "```",
        "",
        "## 使用建议",
        f"- ComfyUI / A1111 / WebUI / Forge：加载 `{name}-kohya.safetensors`（不要用 peft / diffusers 版）",
        f"- LoRA 权重 0.6–1.0（推荐 {0.8 if family == 'sdxl' else 0.9}）；多个 LoRA 叠加时各自降一点",
        f"- 触发词 `{trigger}` 放在提示词最前面；配合 `loras\\{name}.txt` 自动注入（sd-portable-kit 等工具可读取）",
        f"- {fam_hint}",
        "",
    ]
    return "\n".join(lines)


def write_trigger_md(work_dir: str | Path, name: str, info: dict) -> Path:
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    p = work / f"{name}.md"
    p.write_text(build_trigger_md(name, info), encoding="utf-8")
    return p
