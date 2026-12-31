# -*- coding: utf-8 -*-
"""LoRA 导出：peft 原生 / diffusers 加载格式 / ComfyUI·WebUI(kohya) 格式（SD1.5 + SDXL）。

peft 键名 -> kohya 键名：lora_unet_<模块路径，点换下划线>.lora_down.weight / .lora_up.weight；
alpha 键由 export_all 按同一模块前缀追加为 .alpha。
SDXL 会写入 ss_base_model_version=sdxl_base_v1-0 与对应 architecture 元数据。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def to_kohya(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        k2 = k.replace("base_model.model.", "", 1)
        if not k2.startswith(("down_blocks", "up_blocks", "mid_block")):
            continue
        for src, dst in ((".lora_A.weight", ".lora_down.weight"),
                         (".lora_B.weight", ".lora_up.weight")):
            if k2.endswith(src):
                mod = k2[: -len(src)]
                out["lora_unet_" + mod.replace(".", "_") + dst] = v
                break
    return out


def to_diffusers(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        k2 = k.replace("base_model.model.", "", 1)
        k2 = k2.replace(".lora_A.weight", ".lora.down.weight")
        k2 = k2.replace(".lora_B.weight", ".lora.up.weight")
        out["unet." + k2] = v
    return out


def latest_ckpt(work: str | Path) -> Path | None:
    work = Path(work)
    cks = [p for p in work.glob("ckpt-*") if p.is_dir()]
    if not cks:
        return None
    return sorted(cks, key=lambda p: int(p.name.split("-")[1]))[-1]


def _read_meta(ck: Path) -> dict:
    for p in (ck / "meta.json", ck / "adapter_config.json"):
        try:
            if p.exists():
                return json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    return {}


def _read_alpha(ck: Path, default: float = 16.0) -> float:
    try:
        cfg = json.loads((ck / "adapter_config.json").read_text(encoding="utf-8"))
        if cfg.get("lora_alpha") is not None:
            return float(cfg["lora_alpha"])
    except Exception:  # noqa: BLE001
        pass
    meta = _read_meta(ck)
    if meta.get("alpha") is not None:
        return float(meta["alpha"])
    return default


def _read_family(work: Path, ck: Path, family: str | None) -> str:
    if family:
        return family
    for p in (ck / "meta.json", work / "adapter" / "meta.json"):
        try:
            if p.exists():
                fam = json.loads(p.read_text(encoding="utf-8")).get("family")
                if fam:
                    return fam
        except Exception:  # noqa: BLE001
            pass
    return "sd15"


def export_all(work: str | Path, name: str, ckpt: str | Path | None = None,
               log=print, family: str | None = None) -> dict:
    """导出某个检查点到三种格式。返回 {dir, files:[{kind,path,size_mb,keys}], ckpt, family}。"""
    work = Path(work)
    ck = Path(ckpt) if ckpt else latest_ckpt(work)
    if ck is None or not ck.exists():
        raise FileNotFoundError(f"找不到检查点目录: {work}/ckpt-*")
    ck = ck if ck.is_dir() else work / str(ckpt)
    src = ck / "adapter_model.safetensors"
    if not src.exists():
        raise FileNotFoundError(f"检查点里没有 adapter_model.safetensors: {src}")

    sd = load_file(str(src))
    alpha = _read_alpha(ck)
    fam = _read_family(work, ck, family)
    out_dir = work / "export"
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[dict] = []

    # 1) peft 原生（HF peft 加载）
    peft_path = out_dir / f"{name}-peft.safetensors"
    save_file(sd, str(peft_path), metadata={"format": "pt", "source": "lora-studio"})
    files.append({"kind": "peft", "label": "peft 原生 (HF peft)",
                  "path": str(peft_path), "size_mb": round(peft_path.stat().st_size / 1e6, 2),
                  "keys": len(sd)})

    # 2) kohya / ComfyUI / WebUI
    kohya = to_kohya(sd)
    if kohya:
        alphas = {}
        rank = None
        for k, v in kohya.items():
            if k.endswith(".lora_down.weight"):
                alphas[k[: -len(".lora_down.weight")] + ".alpha"] = torch.tensor(float(alpha))
                if rank is None and hasattr(v, "shape") and len(v.shape) == 2:
                    rank = int(v.shape[0])
        merged = dict(kohya)
        merged.update(alphas)
        kohya_path = out_dir / f"{name}-kohya.safetensors"
        meta = {
            "format": "pt",
            "ss_network_dim": str(rank if rank is not None else int(alpha)),
            "ss_network_alpha": str(alpha),
        }
        if fam == "sdxl":
            meta["modelspec.architecture"] = "stable-diffusion-xl-v1-base/lora"
            meta["ss_base_model_version"] = "sdxl_base_v1-0"
        else:
            meta["modelspec.architecture"] = "stable-diffusion-v1/lora"
        save_file(merged, str(kohya_path), metadata=meta)
        files.append({"kind": "kohya", "label": "kohya / ComfyUI / WebUI",
                      "path": str(kohya_path), "size_mb": round(kohya_path.stat().st_size / 1e6, 2),
                      "keys": len(kohya), "alpha_keys": len(alphas)})
    else:
        log("!! 没有匹配到 UNet LoRA 键（kohya 转换失败）")

    # 3) diffusers（load_lora_weights 用）
    diff = to_diffusers(sd)
    diff_dir = work / "diffusers-adapter" / "A_unet_lora.down"
    diff_dir.mkdir(parents=True, exist_ok=True)
    diff_path = diff_dir / "pytorch_lora_weights.safetensors"
    save_file(diff, str(diff_path))
    files.append({"kind": "diffusers", "label": "diffusers (load_lora_weights)",
                  "path": str(diff_path), "size_mb": round(diff_path.stat().st_size / 1e6, 2),
                  "keys": len(diff)})

    result = {"ckpt": ck.name, "alpha": alpha, "family": fam, "dir": str(out_dir),
              "files": files}
    (out_dir / "export_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for f in files:
        log(f"导出 [{f['kind']}] {f['path']}  ({f['size_mb']} MB, {f['keys']} 键)")
    return result
