# -*- coding: utf-8 -*-
"""自动打标：WD14 ONNX tagger（SmilingWolf，Apache-2.0）。

用法（由 WebUI / server 调用，或命令行）：
  python -m lora_studio.tagger <图片文件夹> --trigger mychar [--threshold 0.35] [--overwrite]

需要在 models/tagger/<name>/ 下放 model.onnx + selected_tags.csv
（由 scripts/download_models.py --set tagger 自动下载）。
输出：与图片同名的 .txt（触发词前缀 + Danbooru 标签，逗号分隔）。
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset_core import list_images

MAX_TAGS = 48
RATING_NAMES = {"general", "sensitive", "questionable", "explicit"}


def find_tagger(models_dir: str | Path) -> Path | None:
    base = Path(models_dir) / "tagger"
    if not base.is_dir():
        return None
    for d in sorted(base.iterdir()):
        if (d / "model.onnx").is_file() and (d / "selected_tags.csv").is_file():
            return d
    return None


class WD14Tagger:
    """WD14 v3 ONNX tagger（输入 448×448 BGR，NHWC 或 NCHW 自动适配）。"""

    def __init__(self, tagger_dir: str | Path):
        import onnxruntime as ort
        self.dir = Path(tagger_dir)
        self.sess = ort.InferenceSession(str(self.dir / "model.onnx"),
                                         providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        shape = [s if isinstance(s, int) else 0 for s in inp.shape]
        self.nhwc = (len(shape) == 4 and shape[-1] == 3)
        self.size = 448
        for s in shape:
            if s and s > 64:
                self.size = s
                break
        self.tags: list[str] = []
        self.categories: list[int] = []
        with open(self.dir / "selected_tags.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.tags.append(row["name"])
                self.categories.append(int(row.get("category", 0)))

    def _prep(self, img: Image.Image) -> np.ndarray:
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.paste(img, mask=img)
        img = bg.convert("RGB")
        w, h = img.size
        side = max(w, h)
        square = Image.new("RGB", (side, side), (255, 255, 255))
        square.paste(img, ((side - w) // 2, (side - h) // 2))
        square = square.resize((self.size, self.size), Image.BICUBIC)
        arr = np.asarray(square, dtype=np.float32)[:, :, ::-1]   # RGB → BGR
        arr = np.ascontiguousarray(arr)
        if self.nhwc:
            return arr[None, ...]                                  # (1,H,W,3)
        return np.transpose(arr, (2, 0, 1))[None, ...]             # (1,3,H,W)

    def tag_image(self, path: str | Path, threshold: float = 0.35,
                  max_tags: int = MAX_TAGS) -> list[tuple[str, float]]:
        with Image.open(path) as im:
            arr = self._prep(im)
        probs = self.sess.run(None, {self.input_name: arr})[0][0]
        out = []
        for name, cat, p in zip(self.tags, self.categories, probs):
            low = name.lower()
            if low.startswith("rating:") or low in RATING_NAMES:
                continue
            if float(p) >= threshold:
                out.append((name.replace("_", " "), float(p)))
        out.sort(key=lambda x: -x[1])
        return out[:max_tags]


def autotag_folder(folder: str | Path, trigger: str = "", threshold: float = 0.35,
                   overwrite: bool = False, models_dir: str | Path | None = None,
                   progress=None) -> dict:
    """给文件夹里的图片生成同名 .txt 打标文件。返回 {tagged, skipped, failed, total, tagger}。"""
    from . import config as C
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"素材目录不存在: {folder}")
    tdir = find_tagger(models_dir or C.models_dir())
    if tdir is None:
        raise FileNotFoundError(
            "未找到 WD14 打标模型（models/tagger/<name>/model.onnx + selected_tags.csv）。"
            "请先运行: python scripts\\download_models.py --set tagger")
    tagger = WD14Tagger(tdir)
    files = list_images(folder)
    trig = (trigger or "").strip()
    res = {"tagger": tdir.name, "total": len(files), "tagged": 0, "skipped": 0,
           "failed": 0, "errors": []}
    for i, p in enumerate(files):
        txt = p.with_suffix(".txt")
        if not overwrite and txt.exists() and txt.read_text(encoding="utf-8", errors="ignore").strip():
            res["skipped"] += 1
            if progress:
                progress(i + 1, len(files), p.name)
            continue
        try:
            tags = [t for t, _ in tagger.tag_image(p, threshold=threshold)]
            parts = ([trig] if trig else []) + [t for t in tags if t.lower() != trig.lower()]
            caption = ", ".join(dict.fromkeys(parts))
            txt.write_text(caption, encoding="utf-8")
            res["tagged"] += 1
        except Exception as e:  # noqa: BLE001
            res["failed"] += 1
            res["errors"].append(f"{p.name}: {type(e).__name__}: {str(e)[:80]}")
        if progress:
            progress(i + 1, len(files), p.name)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="WD14 自动打标（写同名 .txt）")
    ap.add_argument("folder")
    ap.add_argument("--trigger", default="")
    ap.add_argument("--threshold", type=float, default=0.35)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    r = autotag_folder(args.folder, args.trigger, args.threshold, args.overwrite,
                       progress=lambda i, n, name: print(f"  {i}/{n} {name}", flush=True))
    print(f"tagged={r['tagged']} skipped={r['skipped']} failed={r['failed']} (tagger={r['tagger']})")
    return 0 if r["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
