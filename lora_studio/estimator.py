# -*- coding: utf-8 -*-
"""按配置推算：训练步数 / 内存占用 / 需要多少张图片 / 预计耗时（SD1.5 + SDXL）。

耗时口径（实测基准，±估算放大）：
  * SD1.5 CPU（i5-13500H 16GB，fp32，512，梯度检查点，batch 1）：~12.5 秒/步
  * SD1.5 XPU（Core Ultra 5 338H / Arc B370 核显，512，bf16）：见 XPU_SD15_512（本机实测）
  * SDXL XPU（Core Ultra 5 338H / Arc B370 核显，1024，bf16）：~1.4 秒/步（kohya sd-scripts 本机实测 3030 步 / 67.7 分钟）
  * 其它 GPU（CUDA）：给经验参考；训练开始后界面用实测 s/step 自动更新 ETA
"""
from __future__ import annotations

import math

# ---- 实测基准（秒/步，batch=1，梯度检查点开，基准分辨率）----
BASE_RES = {"sd15": 512, "sdxl": 1024}
SEC_PER_STEP = {
    ("sd15", "cpu"): 6.0,
    ("sd15", "xpu"): 0.70,
    ("sd15", "cuda"): 0.35,
    ("sd15", "mps"): 1.80,
    ("sdxl", "cpu"): 60.0,
    ("sdxl", "xpu"): 2.20,
    ("sdxl", "cuda"): 1.00,
    ("sdxl", "mps"): 5.00,
}
BASIS = {
    ("sd15", "cpu"): "本机实测换算（SD1.5 CPU @512 ≈ 6 秒/步，Core Ultra 5 338H；旧机 i5 约 12.5 秒/步）",
    ("sd15", "xpu"): "本机实测换算（SD1.5 XPU 核显 @512，bf16 ≈ 0.7 秒/步稳态；每个新分辨率桶首次约 7 秒编译）",
    ("sd15", "cuda"): "经验参考（N 卡未实测，开始训练后按实测 s/step 更新）",
    ("sd15", "mps"): "经验估算（Apple Silicon MPS fp16 未实测，开始训练后按实测 s/step 更新）",
    ("sdxl", "cpu"): "估算换算（SDXL CPU @1024 很慢，仅作参考）",
    ("sdxl", "xpu"): "本机实测换算（SDXL XPU 核显 @1024，bf16 ≈ 2.2 秒/步稳态；每个新分辨率桶首次约 10 秒编译）",
    ("sdxl", "cuda"): "经验参考（N 卡未实测，开始训练后按实测 s/step 更新）",
    ("sdxl", "mps"): "经验估算（Apple Silicon MPS fp16 未实测，开始训练后按实测 s/step 更新）",
}

# ---- 内存 / 显存模型（GB）----
# (基准权重) + (激活系数 × s) [+ context]
MEM = {
    # family, kind: (base_gb, act_ckpt_per_s, act_nockpt_per_s, context_gb)
    ("sd15", "cpu"): (3.7, 0.9, 2.9, 0.0),
    ("sd15", "gpu"): (2.3, 0.5, 2.4, 0.3),
    ("sdxl", "cpu"): (10.6, 2.6, 9.0, 0.0),
    ("sdxl", "gpu"): (5.6, 1.2, 5.0, 0.5),
}


def _num(v, default=0):
    try:
        return float(v)
    except Exception:  # noqa: BLE001
        return default


def _backend_kind(backend: str) -> str:
    return "cpu" if (backend or "").lower() == "cpu" else "gpu"


def estimate(cfg: dict, env: dict | None = None) -> dict:
    """输入配置，返回 步数/内存/图片数/耗时 推算 + 告警。"""
    cfg = cfg or {}
    family = str(cfg.get("family") or "sd15").lower()
    if family not in ("sd15", "sdxl"):
        family = "sd15"
    backend = str(cfg.get("backend") or "xpu").lower()
    kind = _backend_kind(backend)
    images = int(_num(cfg.get("images"), 0))
    repeats = max(1, int(_num(cfg.get("repeats"), 10)))
    epochs = max(1, int(_num(cfg.get("epochs"), 5)))
    rank = max(1, int(_num(cfg.get("rank"), 16)))
    batch = max(1, int(_num(cfg.get("batch"), 1)))
    default_res = 1024 if family == "sdxl" else 512
    resolution = int(_num(cfg.get("resolution"), default_res))
    grad_ckpt = bool(cfg.get("grad_checkpoint", True))
    manual_steps = cfg.get("manual_steps")
    target_steps = max(100, int(_num(cfg.get("target_steps"), 1200)))
    dtype = str(cfg.get("dtype") or "auto")
    fam_label = "SDXL" if family == "sdxl" else "SD1.5"

    # ---------- 1) 训练步数 ----------
    auto_steps = images * repeats * epochs if images > 0 else 0
    manual = bool(manual_steps) and int(_num(manual_steps, 0)) > 0
    total_steps = int(_num(manual_steps, 0)) if manual else auto_steps
    steps_per_image = (total_steps / images) if images > 0 else 0.0

    # ---------- 2) 需要多少张图片 ----------
    per_image_settings = repeats * epochs
    images_for_target = math.ceil(target_steps / per_image_settings) if per_image_settings else target_steps
    recommended = {
        "min": 8,
        "ideal": "15–30 张（单概念 / 角色 LoRA）",
        "note": "10–30 张最适合单个概念或角色；5–8 张也能训练，但容易过拟合 / 泛化差；"
                "超过 50 张时把 repeats 调低让总步数落在 800–1500。",
    }

    # ---------- 3) 显存 / 内存估算 ----------
    base_res = BASE_RES[family]
    s = (resolution / float(base_res)) ** 2 * batch
    # 基准分辨率 = s 1；SD1.5 768 档相当于 s=2.25，SDXL 1024 基准 s=1
    mem_base, act_ckpt, act_nockpt, ctx = MEM[(family, kind)]
    act = act_ckpt if grad_ckpt else act_nockpt
    mem_gb = mem_base + act * s + ctx + 0.002 * rank * s
    mem_gb = round(mem_gb, 1)
    if kind == "cpu":
        mem_unit = "GB 系统内存 (RAM)"
        mem_label = "内存占用"
        w_str = "10.3GB" if family == "sdxl" else "3.4GB"
        mem_detail = (f"{fam_label} fp32 权重 {w_str} + 激活"
                      + ("（梯度检查点）" if grad_ckpt else "（无梯度检查点）"))
        mem_basis = "实测基准 + 估算放大"
        mem_ok_hint = ("16GB 内存：SD1.5 512 可跑；SDXL 建议 24–32GB 空闲内存"
                       if family == "sdxl" else "16GB 内存机器：512 可跑；768 建议关掉其他程序")
    elif backend == "mps":
        mem_unit = "GB 统一内存 (Unified Memory，CPU 与 GPU 共用)"
        mem_label = "统一内存占用"
        mem_detail = ("fp16 UNet 权重 " + ("5.2GB" if family == "sdxl" else "1.75GB")
                      + " + 激活 + Metal 运行时；Apple 芯片 GPU 可用上限约为物理内存的 75%")
        mem_basis = "工程估算（Apple Silicon 未实测）"
        mem_ok_hint = ("M6 最高 32GB 统一内存：SDXL 1024 建议 24–32GB；16GB 版建议 SD1.5 或开梯度检查点"
                       if family == "sdxl" else "16GB 及以上：512/768 都可；8GB 机器请关掉其他程序")
    elif backend == "xpu":
        mem_unit = "GB 共享内存（核显与系统 RAM 共用）"
        mem_label = "共享内存占用"
        mem_detail = ("fp16/bf16 UNet 权重 " + ("5.2GB" if family == "sdxl" else "1.75GB")
                      + " + 激活 + 运行时；核显没有独立显存，这部分直接从系统内存里出。建议另留 ≥6GB 空闲")
        mem_basis = "工程估算（本机实测后校准）"
        mem_ok_hint = ("32GB 共享内存：SDXL 1024 可跑；16GB 机器不建议 SDXL"
                       if family == "sdxl" else "8GB 内存机器：512 可跑；768 建议 16GB 以上")
    else:
        mem_unit = "GB 显存 (VRAM)"
        mem_label = "显存占用"
        mem_detail = ("fp16/bf16 UNet 权重 " + ("5.2GB" if family == "sdxl" else "1.75GB")
                      + " + 激活 + CUDA 上下文；另需 ~2GB 系统内存做预计算缓存")
        mem_basis = "工程估算（N 卡未实测）"
        mem_ok_hint = ("SDXL 建议 ≥8GB 显存 + 梯度检查点" if family == "sdxl"
                       else "6GB 显存：512 + 梯度检查点可跑；8GB 显存：512/768 都轻松")
    mem_tier = "低" if mem_gb < 4 else ("中" if mem_gb < 8 else ("高" if mem_gb < 14 else "很高"))

    # ---------- 4) 耗时 ----------
    sec_step = SEC_PER_STEP.get((family, backend))
    if sec_step is None:
        # 未知后端：按 cuda 经验
        sec_step = SEC_PER_STEP[(family, "cuda")]
    sec_step = sec_step * max(0.05, s)
    if not grad_ckpt:
        sec_step *= 0.85
    eta_seconds = total_steps * sec_step if total_steps else 0
    eta_text = _fmt_duration(eta_seconds) if eta_seconds else "—"
    eta_basis = BASIS.get((family, backend), "经验估算")
    if backend.startswith("cu") or backend == "cuda":
        eta_text = f"{eta_text}（N 卡未实测，训练后按实测 s/step 更新）"

    # ---------- 告警 / 建议 ----------
    warnings: list[str] = []
    if images == 0:
        warnings.append("还没有选择训练图片：先在上方选一个素材文件夹并扫描。")
    elif images < recommended["min"]:
        warnings.append(f"图片只有 {images} 张（建议 ≥{recommended['min']} 张，理想 15–30 张），容易过拟合。")
    if manual and images > 0:
        warnings.append(f"已手动指定总步数 {total_steps}；当前 {images} 张图相当于每张 {steps_per_image:.1f} 步。")
    if not manual and total_steps:
        if total_steps < 400:
            warnings.append(f"总步数只有 {total_steps}（建议 800–1500 步），模型可能还没学会。")
        elif total_steps > 4000:
            warnings.append(f"总步数 {total_steps} 偏多，耗时很长且可能过拟合；建议 800–1500 步。")
        elif steps_per_image > 400:
            warnings.append(f"每张图 {steps_per_image:.0f} 步偏多（同一 concept 容易学死），可减少 epochs/repeats。")
    if family == "sdxl" and rank > 48:
        warnings.append(f"SDXL 常用 rank 16–32（当前 {rank}），再大显存和文件都会明显变大。")
    if family == "sd15" and rank > 32:
        warnings.append(f"rank={rank} 偏大（SD1.5 LoRA 常用 8–16），显存和文件都会变大。")
    if family == "sdxl" and backend == "cpu":
        warnings.append("SDXL 在 CPU 上非常慢（分钟级/步），仅建议验证流程用。")
    if backend == "mps" and family == "sdxl":
        warnings.append("SDXL 在 Apple 芯片上统一内存占用约 11GB+：16GB 内存的 Mac 容易内存不足，建议 24–32GB 或改用 SD1.5。")
    if not grad_ckpt and kind == "gpu" and mem_gb > 12:
        warnings.append(f"关闭梯度检查点后显存约需 {mem_gb} GB，容易 OOM，建议打开梯度检查点。")
    if dtype not in ("auto", "fp16", "bf16", "fp32"):
        warnings.append(f"未知精度 {dtype}，按 auto 处理。")

    return {
        "family": family,
        "steps": {
            "total": total_steps,
            "auto_total": auto_steps,
            "manual": manual,
            "steps_per_image": round(steps_per_image, 1),
            "formula": f"{images} 张 × 重复 {repeats} 次 × 轮数 {epochs}" if not manual
                       else f"手动指定 {total_steps} 步",
            "repeats": repeats, "epochs": epochs,
        },
        "memory": {
            "gb": mem_gb, "unit": mem_unit, "label": mem_label, "tier": mem_tier,
            "detail": mem_detail, "basis": mem_basis, "hint": mem_ok_hint,
            "grad_checkpoint": grad_ckpt, "resolution": resolution, "batch": batch,
        },
        "images": {
            "current": images,
            "for_target": images_for_target,
            "target_steps": target_steps,
            "per_image_settings": per_image_settings,
            "recommended": recommended,
            "text": (f"按目标 {target_steps} 步、每张重复 {repeats}×{epochs} = "
                     f"{per_image_settings} 步/张 → 需要 {images_for_target} 张"),
        },
        "time": {
            "eta_text": eta_text, "eta_seconds": round(eta_seconds, 1) if eta_seconds else None,
            "seconds_per_step": round(sec_step, 2), "basis": eta_basis,
        },
        "warnings": warnings,
        "backend": backend,
    }


def _fmt_duration(sec: float) -> str:
    sec = float(sec)
    if sec < 90:
        return f"{sec:.0f} 秒"
    if sec < 3600:
        return f"{sec/60:.0f} 分钟"
    if sec < 86400:
        return f"{sec/3600:.1f} 小时"
    return f"{sec/86400:.1f} 天"
