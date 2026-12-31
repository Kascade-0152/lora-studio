# -*- coding: utf-8 -*-
"""应用配置：路径、默认值、模型注册表（SD1.5 / SDXL）。

模型注册表：自动扫描 <应用目录>/models（或 config.json 的 models_dir）：
  * diffusers 目录（含 model_index.json 或 unet/）→ 自动识别 SD1.5 / SDXL
  * 单文件 .safetensors（kohya/civitai 格式）→ 读文件头识别 SD1.5 / SDXL
  * *vae*.safetensors → 作为可选 VAE（如 sdxl_vae-fp16-fix）
  * tagger/<name>/model.onnx + selected_tags.csv → 自动打标模型（WD14）
模型权重不随项目发布，用 scripts/download_models.py 从官方地址下载。
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = APP_DIR / "config.json"
EXAMPLE_PATH = APP_DIR / "config.example.json"

DEFAULT_CONFIG = {
    "models_dir": "",                 # 留空 = <应用目录>/models
    "default_backend": "xpu",
    "default_dtype": "auto",
    "server_host": "127.0.0.1",
    "server_port": 8790,
    "threads_cpu": 10,
    "train": {
        "family": "sd15",
        "rank": 16,
        "alpha": 16,
        "lr": 1e-4,
        "repeats": 10,
        "epochs": 5,
        "resolution": 512,
        "save_every": 200,
        "log_every": 20,
        "grad_checkpoint": True,
        "target_steps": 1200,
    },
    "caption": {
        "trigger": "",
        "template": "a photo of {trigger}, high quality",
        "mode": "auto",
    },
    "tagger": {
        "threshold": 0.35,
    },
}


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config() -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if CONFIG_PATH.exists():
        try:
            cfg = _merge(cfg, json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001
            pass
    if os.environ.get("LORA_STUDIO_MODELS_DIR"):
        cfg["models_dir"] = os.environ["LORA_STUDIO_MODELS_DIR"]
    return cfg


def save_config(cfg: dict) -> None:
    CONFIG_PATH.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def ensure_example_config() -> None:
    if not EXAMPLE_PATH.exists():
        EXAMPLE_PATH.write_text(
            json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")


def models_dir(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    md = (cfg.get("models_dir") or "").strip()
    return Path(md) if md else APP_DIR / "models"


def work_root() -> Path:
    return APP_DIR


def datasets_dir() -> Path:
    p = APP_DIR / "data"
    p.mkdir(parents=True, exist_ok=True)
    return p


def outputs_dir() -> Path:
    p = APP_DIR / "out"
    p.mkdir(parents=True, exist_ok=True)
    return p


def logs_dir() -> Path:
    p = APP_DIR / "logs"
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- #
# 模型识别
# --------------------------------------------------------------------------- #
def _dir_family(d: Path) -> str | None:
    """diffusers 目录识别 SD1.5 / SDXL（看 unet/config.json 的 cross_attention_dim）。"""
    uj = d / "unet" / "config.json"
    if uj.is_file():
        try:
            c = json.loads(uj.read_text(encoding="utf-8"))
            cad = c.get("cross_attention_dim", 768)
            if isinstance(cad, list):
                cad = max(cad)
            return "sdxl" if int(cad) >= 2048 else "sd15"
        except Exception:  # noqa: BLE001
            return "sd15"
    if (d / "model_index.json").is_file() or (d / "text_encoder").is_dir():
        if (d / "text_encoder_2").is_dir():
            return "sdxl"
        if (d / "unet").is_dir() or (d / "text_encoder").is_dir():
            return "sd15"
    return None


def _file_family(path: Path) -> str | None:
    """单文件 safetensors 识别：读文件头前若干键。"""
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if not (0 < n < 50_000_000):
                return None
            hdr = json.loads(f.read(n).decode("utf-8", "ignore"))
        keys = [k for k in hdr.keys() if k != "__metadata__"]
        if any(k.startswith("conditioner.embedders.1") for k in keys):
            return "sdxl"
        if any(k.startswith("conditioner.embedders.0") for k in keys):
            return "sd15"
        if any(k.startswith("cond_stage_model") for k in keys) and not any(
                k.startswith("conditioner.embedders") for k in keys):
            return "sd15"
        k_probe = "model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight"
        if k_probe in hdr:
            shape = hdr[k_probe].get("shape", [])
            if len(shape) == 2:
                return "sdxl" if shape[1] >= 2048 else "sd15"
        # 不是底模（例如 VAE：encoder.down_blocks... / quant_conv）
        return None
    except Exception:  # noqa: BLE001
        return None


def scan_models(cfg: dict | None = None) -> dict:
    """扫描模型目录。返回 {dir, exists, models: [...], vaes: [...], tagger: {...}|None}。"""
    cfg = cfg or load_config()
    root = models_dir(cfg)
    res: dict = {"dir": str(root), "exists": root.is_dir(), "models": [], "vaes": [], "tagger": None}
    if not root.is_dir():
        return res
    for d in sorted(root.iterdir(), key=lambda x: x.name.lower()):
        if d.is_dir():
            if d.name == "tagger":
                for t in sorted(d.iterdir()):
                    if (t / "model.onnx").is_file() and (t / "selected_tags.csv").is_file():
                        res["tagger"] = {"id": t.name, "path": str(t)}
                        break
                continue
            fam = _dir_family(d)
            if fam:
                size = 0
                for p in d.rglob("*"):
                    if p.is_file() and p.suffix in (".safetensors", ".bin"):
                        size += p.stat().st_size
                res["models"].append({
                    "id": d.name, "kind": "diffusers", "family": fam,
                    "path": str(d), "label": d.name,
                    "size_gb": round(size / 1e9, 2),
                })
        elif d.suffix.lower() == ".safetensors":
            low = d.stem.lower()
            if "vae" in low:
                res["vaes"].append({"id": d.stem, "path": str(d),
                                    "size_gb": round(d.stat().st_size / 1e9, 2)})
                continue
            fam = _file_family(d)
            if fam:
                res["models"].append({
                    "id": d.stem, "kind": "single", "family": fam,
                    "path": str(d), "label": d.stem,
                    "size_gb": round(d.stat().st_size / 1e9, 2),
                })
    order = {"sd15": 0, "sdxl": 1}
    res["models"].sort(key=lambda m: (order.get(m["family"], 9), m["id"].lower()))
    return res


def find_model(cfg: dict, ref: str) -> dict | None:
    """按 id 或路径找模型。返回 {id, kind, family, path, label, size_gb} 或 None。"""
    if not ref:
        return None
    ref = str(ref).strip()
    for m in scan_models(cfg)["models"]:
        if m["id"] == ref or m["path"] == ref:
            return m
    p = Path(ref)
    if p.exists():
        if p.is_dir():
            fam = _dir_family(p)
            if fam:
                return {"id": p.name, "kind": "diffusers", "family": fam,
                        "path": str(p), "label": p.name, "size_gb": 0}
        elif p.suffix.lower() == ".safetensors":
            fam = _file_family(p)
            if fam:
                return {"id": p.stem, "kind": "single", "family": fam,
                        "path": str(p), "label": p.stem,
                        "size_gb": round(p.stat().st_size / 1e9, 2)}
    return None


def find_vae(cfg: dict, ref: str = "") -> str:
    """返回 VAE 路径（ref 为空 -> 自动找 models/*vae*.safetensors；找不到返回空串）。"""
    if ref and Path(ref).is_file():
        return str(ref)
    sc = scan_models(cfg)
    for v in sc["vaes"]:
        low = v["id"].lower()
        if "fp16-fix" in low or "sdxl_vae" in low:
            return v["path"]
    return sc["vaes"][0]["path"] if sc["vaes"] else ""
