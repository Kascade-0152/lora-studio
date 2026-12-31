# -*- coding: utf-8 -*-
"""训练素材：扫描 / 预览 / 分桶预处理（SD1.5 512·768 档 / SDXL 1024 档 + caption）。

  * 统一转 RGB / JPEG 质量 95
  * 按分桶归档（512 / 768 / 1024 档），保持比例、不拉伸
  * caption：已有 .txt 就用（auto 模式），否则写入模板（含触发词）
  * 输出 report.json
"""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

BUCKETS_512 = [(512, 512), (512, 768), (768, 512), (512, 640), (640, 512),
               (448, 576), (576, 448)]
BUCKETS_768 = [(768, 768), (768, 1152), (1152, 768), (768, 960), (960, 768),
               (672, 864), (864, 672)]
# SDXL 1024 档（对齐 kohya SDXL 常用桶，步长 64）
BUCKETS_1024 = [(1024, 1024), (896, 1152), (1152, 896), (832, 1216), (1216, 832),
                (768, 1344), (1344, 768), (640, 1536), (1536, 640)]


def list_images(folder: Path) -> list[Path]:
    """递归找素材目录里的图片（跳过隐藏目录与输出目录）。"""
    out = []
    if not folder.is_dir():
        return out
    for p in folder.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMG_EXTS:
            continue
        rel = p.relative_to(folder)
        if any(part.startswith(".") or part in ("__pycache__", "_dropped") for part in rel.parts):
            continue
        out.append(p)
    out.sort(key=lambda x: str(x).lower())
    return out


def scan_folder(folder: str, sample_limit: int = 24) -> dict:
    """扫描素材目录：数量、caption 覆盖、分辨率分布、缩略图候选。"""
    root = Path(folder)
    res = {
        "folder": str(root), "exists": root.is_dir(),
        "images": 0, "with_caption": 0, "without_caption": 0,
        "total_mb": 0.0, "min_side": None, "max_side": None,
        "too_small": 0, "samples": [], "error": "",
    }
    if not root.is_dir():
        res["error"] = "目录不存在"
        return res
    files = list_images(root)
    res["images"] = len(files)
    dims = []
    for i, p in enumerate(files):
        res["total_mb"] += p.stat().st_size / 1e6
        txt = p.with_suffix(".txt")
        has_txt = txt.exists() and txt.read_text(encoding="utf-8", errors="ignore").strip() != ""
        if has_txt:
            res["with_caption"] += 1
        else:
            res["without_caption"] += 1
        if i < 60:   # 只抽前 60 张读分辨率，避免大目录卡顿
            try:
                with Image.open(p) as im:
                    w, h = im.size
                dims.append((w, h))
            except Exception:  # noqa: BLE001
                pass
        if len(res["samples"]) < sample_limit:
            res["samples"].append({"path": str(p), "name": p.name, "has_txt": has_txt})
    if dims:
        res["min_side"] = min(min(w, h) for w, h in dims)
        res["max_side"] = max(max(w, h) for w, h in dims)
        res["too_small"] = sum(1 for w, h in dims if min(w, h) < 512)
        res["dims_probed"] = len(dims)
    res["total_mb"] = round(res["total_mb"], 1)
    return res


def pick_bucket(w: int, h: int, buckets: list[tuple[int, int]]) -> tuple[int, int]:
    ar = w / max(1, h)
    return min(buckets, key=lambda b: abs((b[0] / b[1]) - ar))


def fit(im: Image.Image, bw: int, bh: int) -> Image.Image:
    """保持比例缩放到能覆盖桶尺寸，再中心裁剪（不拉伸）。"""
    return ImageOps.fit(im, (bw, bh), method=Image.LANCZOS, centering=(0.5, 0.5))


def buckets_for(resolution: int) -> list[tuple[int, int]]:
    r = int(resolution)
    if r >= 1024:
        return BUCKETS_1024
    if r >= 768:
        return BUCKETS_768
    return BUCKETS_512


def prepare_dataset(src: str, out_dir: str, *, trigger: str = "",
                    caption_mode: str = "auto", template: str = "a photo of {trigger}, high quality",
                    resolution: int = 512, quality: int = 95,
                    progress=None) -> dict:
    """把原始图片标准化成训练数据集（分桶子目录 + caption .txt + report.json）。

    caption_mode:
      auto      —— 图片旁有 .txt 且非空就用它，否则用模板
      template  —— 全部用模板（忽略已有 .txt，但不会覆盖原素材目录里的 .txt）
      existing  —— 只用已有 .txt；没有描述的图片跳过
    """
    src_p = Path(src)
    out_p = Path(out_dir)
    if not src_p.is_dir():
        raise FileNotFoundError(f"素材目录不存在: {src}")
    files = list_images(src_p)
    if not files:
        raise ValueError(f"素材目录里没有图片: {src}")

    if out_p.exists():
        shutil.rmtree(out_p)
    out_p.mkdir(parents=True, exist_ok=True)

    buckets = buckets_for(resolution)
    trig = (trigger or "").strip()
    tpl = (template or "").strip() or "a photo of {trigger}, high quality"
    if "{trigger}" in tpl:
        tpl_filled = tpl.replace("{trigger}", trig or "subject")
    else:
        tpl_filled = tpl
    tpl_filled = tpl_filled.replace(", ,", ",").strip(", ")

    counts: Counter = Counter()
    cap_src_counter: Counter = Counter()
    upscaled = 0
    skipped = 0
    report = []
    errors = []

    for i, p in enumerate(files):
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                w, h = im.size
                bw, bh = pick_bucket(w, h, buckets)
                if min(w, h) < min(bw, bh):
                    upscaled += 1
                canvas = fit(im, bw, bh)
                d = out_p / f"{bw}x{bh}"
                d.mkdir(parents=True, exist_ok=True)
                stem = p.stem[:80]
                dst = d / (stem + ".jpg")
                n = 1
                while dst.exists():
                    dst = d / f"{stem}_{n}.jpg"
                    n += 1
                canvas.save(dst, "JPEG", quality=quality, optimize=True)

            src_txt = p.with_suffix(".txt")
            existing = ""
            if src_txt.exists():
                existing = src_txt.read_text(encoding="utf-8", errors="ignore").strip()
            if caption_mode == "template":
                cap, cap_src = tpl_filled, "template"
            elif caption_mode == "existing":
                if not existing:
                    skipped += 1
                    dst.unlink(missing_ok=True)
                    continue
                cap, cap_src = existing, "existing"
            else:  # auto
                if existing:
                    cap, cap_src = existing, "existing"
                else:
                    cap, cap_src = tpl_filled, "template"
            dst.with_suffix(".txt").write_text(cap, encoding="utf-8")
            counts[f"{bw}x{bh}"] += 1
            cap_src_counter[cap_src] += 1
            report.append({"src": p.name, "dst": str(dst.relative_to(out_p)),
                           "caption_source": cap_src, "orig": [w, h],
                           "bucket": [bw, bh], "caption": cap})
        except Exception as e:  # noqa: BLE001
            errors.append({"file": p.name, "error": f"{type(e).__name__}: {str(e)[:80]}"})
        if progress and (i % 20 == 0 or i == len(files) - 1):
            progress(i + 1, len(files))

    n_ok = sum(counts.values())
    rep = {
        "source": str(src_p), "n_source": len(files), "n_images": n_ok,
        "skipped": skipped, "buckets": dict(counts),
        "caption_sources": dict(cap_src_counter),
        "upscaled_images": upscaled, "trigger": trig,
        "template": tpl_filled, "resolution": int(resolution),
        "errors": errors, "items": report,
    }
    (out_p / "report.json").write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    if n_ok == 0:
        raise ValueError("没有任何图片通过预处理（检查素材或 caption 模式）")
    return rep


def collect_samples(dataset_dir: Path) -> list[tuple[Path, str]]:
    """读取分桶目录里的 (图片, caption)，按路径排序（供训练/预计算使用）。"""
    out: list[tuple[Path, str]] = []
    for d in sorted(Path(dataset_dir).iterdir()):
        if not d.is_dir():
            continue
        for jpg in sorted(d.glob("*.jpg")):
            t = jpg.with_suffix(".txt")
            out.append((jpg, t.read_text(encoding="utf-8", errors="ignore").strip()
                        if t.exists() else ""))
    return out
