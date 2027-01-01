# -*- coding: utf-8 -*-
r"""训练 worker v2（由 Web UI 以子进程方式启动，也可以直接命令行运行）。

流程：素材文件夹 -> 分桶预处理 -> 训练（SD1.5 / SDXL）-> 自动导出三种格式 -> 生成触发词 .md。

例：
  python train_worker.py --src "D:\pics\mycat" --name mycat --family sd15 --backend xpu --repeats 10 --epochs 5
  python train_worker.py --src "D:\pics\reimu" --name reimu --family sdxl --model animagine-xl-4.0-opt --backend xpu --steps 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

# Apple Silicon (MPS)：个别算子未在 Metal 实现时自动回落到 CPU（须在 import torch 之前设置）
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from lora_studio import config as C  # noqa: E402
from lora_studio import dataset_core, export_core, train_core, trigger_md  # noqa: E402
from lora_studio.train_core import Logger  # noqa: E402


def emit(event: dict) -> None:
    print("@@EVENT " + json.dumps(event, ensure_ascii=False), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="", help="原始素材文件夹")
    ap.add_argument("--name", required=True, help="输出名称（data/<name>, out/<name>）")
    ap.add_argument("--family", default="auto", choices=["auto", "sd15", "sdxl"])
    ap.add_argument("--model", default="", help="模型 id（models/ 里扫描到的名字）或路径；空=按 family 自动选第一个")
    ap.add_argument("--vae", default="", help="SDXL 可选 VAE 路径（空=自动找 models/*vae*.safetensors）")
    ap.add_argument("--backend", default="xpu",
                    help="xpu | cu130 | cu126 | cu118 | mps | cpu")
    ap.add_argument("--dtype", default="auto", help="auto | fp16 | bf16 | fp32")
    ap.add_argument("--trigger", default="")
    ap.add_argument("--negative", default="", help="写进触发词 md 的推荐负提示词（空=默认）")
    ap.add_argument("--caption-mode", default="auto",
                    choices=["auto", "template", "existing"])
    ap.add_argument("--template", default="a photo of {trigger}, high quality")
    ap.add_argument("--resolution", type=int, default=0,
                    help="512 / 768 / 1024；0 = 按模型族默认（SD1.5:512, SDXL:1024）")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--steps", type=int, default=0,
                    help="手动指定总步数；0 = 图片数 × repeats × epochs")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=0, help="0 = 等于 rank")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--grad-checkpoint", dest="grad_checkpoint", action="store_true", default=True)
    ap.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    ap.add_argument("--max-seconds", type=int, default=0)
    ap.add_argument("--resume", default="", help="'auto' 或检查点步数如 600")
    ap.add_argument("--total-steps", type=int, default=0)
    ap.add_argument("--prepare-only", action="store_true", help="只做素材预处理")
    ap.add_argument("--skip-prepare", action="store_true", help="跳过预处理（用已有 data/<name>/dataset）")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--no-reuse-cache", dest="reuse_cache", action="store_false", default=True)
    ap.add_argument("--no-auto-export", action="store_true")
    ap.add_argument("--cache-only", action="store_true", help="只做预计算（debug）")
    args = ap.parse_args()

    log = Logger()
    cfg = C.load_config()
    data_dir = C.datasets_dir() / args.name / "dataset"
    work_dir = C.outputs_dir() / args.name

    try:
        # ---- 解析模型（注册表）----
        m = C.find_model(cfg, args.model) if args.model else None
        if args.model and m is None:
            raise ValueError(f"找不到模型: {args.model}（检查 models/ 目录或先运行 scripts\\download_models.py）")
        if m is None:
            sc = C.scan_models(cfg)
            want = args.family if args.family != "auto" else None
            cands = [x for x in sc["models"] if (want is None or x["family"] == want)]
            if not cands:
                raise ValueError(
                    "没有可用底模：先运行 scripts\\download_models.py（如 --set sd15 / --set sdxl-base / --set animagine）")
            m = cands[0]
        family = m["family"] if args.family == "auto" else args.family
        if family != m["family"]:
            log(f"注意：指定 family={family} 但模型识别为 {m['family']}，以模型为准")
            family = m["family"]
        if family == "sd15" and m["kind"] != "diffusers":
            raise ValueError("SD1.5 训练需要 diffusers 格式底模目录（如 download_models.py --set sd15 下载的 models/sd15）")
        base_name = m["id"]
        vae_path = C.find_vae(cfg, args.vae) if family == "sdxl" else ""
        resolution = args.resolution or (1024 if family == "sdxl" else 512)
        log(f"模型族: {family} | 底模: {base_name} ({m['kind']})" + (f" | VAE: {Path(vae_path).name}" if vae_path else ""))
        emit({"type": "model", "family": family, "model": base_name, "kind": m["kind"],
              "vae": Path(vae_path).name if vae_path else "", "resolution": resolution})

        emit({"type": "phase", "name": "prepare"})
        if args.skip_prepare:
            from lora_studio.dataset_core import list_images
            n_imgs = len(list_images(data_dir))
            log(f"跳过预处理，使用已有数据集 {data_dir} ({n_imgs} 张)")
        else:
            if not args.src:
                raise ValueError("缺少 --src（素材文件夹）")
            log(f"预处理素材: {args.src} -> {data_dir}")
            rep = dataset_core.prepare_dataset(
                args.src, str(data_dir), trigger=args.trigger,
                caption_mode=args.caption_mode, template=args.template,
                resolution=resolution,
                progress=lambda i, n: (log(f"  预处理 {i}/{n}") if i % 40 == 0 or i == n else None))
            n_imgs = rep["n_images"]
            log(f"预处理完成: {n_imgs} 张, 分桶 {rep['buckets']}, "
                f"caption 来源 {rep['caption_sources']}")
            emit({"type": "prepared", "images": n_imgs, "buckets": rep["buckets"],
                  "caption_sources": rep["caption_sources"],
                  "upscaled": rep["upscaled_images"], "skipped": rep["skipped"],
                  "errors": len(rep.get("errors", []))})

        steps = args.steps if args.steps > 0 else n_imgs * max(1, args.repeats) * max(1, args.epochs)
        alpha = args.alpha if args.alpha > 0 else args.rank

        if args.prepare_only:
            emit({"type": "done", "steps": steps, "images": n_imgs})
            return 0

        emit({"type": "phase", "name": "train", "steps": steps, "images": n_imgs})
        tcfg = {
            "data": str(data_dir), "work": str(work_dir),
            "family": family, "model_path": m["path"], "vae_path": vae_path,
            "sd15_dir": m["path"], "unet_dir": m["path"],
            "steps": steps, "rank": args.rank, "alpha": alpha,
            "lr": args.lr, "threads": args.threads,
            "log_every": args.log_every, "save_every": args.save_every,
            "grad_checkpoint": args.grad_checkpoint,
            "max_seconds": args.max_seconds, "resume": args.resume,
            "total_steps": args.total_steps, "backend": args.backend,
            "dtype": args.dtype, "reuse_cache": args.reuse_cache,
            "trigger": args.trigger, "template": args.template,
            "base_model": base_name, "resolution": resolution,
            "cache_only": args.cache_only,
        }
        t_train = time.time()
        rc = train_core.run_training(tcfg, log)
        train_elapsed = round(time.time() - t_train, 1)
        if rc != 0:
            emit({"type": "error", "message": f"训练返回码 {rc}"})
            return rc

        if not args.no_export and not args.no_auto_export:
            emit({"type": "phase", "name": "export"})
            res = export_core.export_all(work_dir, args.name, log=log, family=family)
            emit({"type": "export_done", "result": res})

        # ---- 触发词 markdown ----
        if not args.prepare_only and not args.cache_only:
            meta = {}
            try:
                mp = work_dir / "adapter" / "meta.json"
                if mp.exists():
                    meta = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                meta = {}
            info = dict(meta)
            info.update({
                "family": family, "trigger": args.trigger, "template": args.template,
                "negative": args.negative, "base_model": base_name,
                "images": n_imgs, "resolution": resolution,
                "lr": args.lr, "alpha": alpha, "rank": args.rank,
                "steps": steps, "dtype": meta.get("dtype") or args.dtype,
                "backend": meta.get("backend") or args.backend,
                "elapsed_seconds": train_elapsed,
            })
            md_path = trigger_md.write_trigger_md(work_dir, args.name, info)
            emit({"type": "trigger_md", "path": str(md_path),
                  "content": md_path.read_text(encoding="utf-8")})
            log(f"触发词已写入: {md_path}")

        emit({"type": "done", "steps": steps, "images": n_imgs, "work": str(work_dir),
              "family": family})
        return 0
    except Exception as e:  # noqa: BLE001
        print(traceback.format_exc(), flush=True)
        emit({"type": "error", "message": f"{type(e).__name__}: {str(e)[:300]}"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
