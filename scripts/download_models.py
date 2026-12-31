# -*- coding: utf-8 -*-
"""从官方地址下载 LoRA Studio 所需的底模 / VAE / 打标模型（本项目不包含任何模型权重）。

用法（在项目根目录用 .venv 的 python 运行）：
  python scripts\\download_models.py --list                  # 查看可下载清单
  python scripts\\download_models.py --set sd15             # → models\\sd15\\            SD1.5 diffusers(fp16)
  python scripts\\download_models.py --set sdxl-base        # → models\\sdxl-base\\       SDXL base diffusers(fp16)
  python scripts\\download_models.py --set animagine        # → models\\animagine-xl-4.0-opt.safetensors
  python scripts\\download_models.py --set wai              # → models\\waiIllustriousSDXL_v170.safetensors
  python scripts\\download_models.py --set vae-fix          # → models\\sdxl_vae-fp16-fix.safetensors
  python scripts\\download_models.py --set tagger           # → models\\tagger\\wd-swinv2-tagger-v3\\
  python scripts\\download_models.py --all                  # 全部
  python scripts\\download_models.py --set sdxl-base --mirror    # 走 hf-mirror.com（国内）
  python scripts\\download_models.py --set sdxl-base --proxy http://127.0.0.1:7897

说明：
  * 下载源均为官方 HuggingFace 仓库（见 --list 输出的链接），模型许可各自独立（以原仓库为准）。
  * 支持断点续传（重跑即可）。
  * --mirror 等价于设置 HF_ENDPOINT=https://hf-mirror.com 并禁用 xet（强制普通 HTTP 下载）。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent

# 下载清单（官方来源）
SETS: dict[str, dict] = {
    "sd15": {
        "repo": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "kind": "snapshot", "dest": "sd15",
        "allow": [
            "model_index.json", "scheduler/*", "tokenizer/*",
            "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
            "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
        ],
        "note": "SD1.5 官方 diffusers（fp16 变体）· CreativeML OpenRAIL-M · 约 2.2 GB",
    },
    "sdxl-base": {
        "repo": "stabilityai/stable-diffusion-xl-base-1.0",
        "kind": "snapshot", "dest": "sdxl-base",
        "allow": [
            "model_index.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*",
            "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
            "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors",
            "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
        ],
        "note": "SDXL 官方 base diffusers（fp16 变体）· CreativeML OpenRAIL++-M · 约 6.5 GB",
    },
    "animagine": {
        "repo": "cagliostrolab/animagine-xl-4.0", "kind": "file",
        "file": "animagine-xl-4.0-opt.safetensors",
        "dest_file": "animagine-xl-4.0-opt.safetensors",
        "note": "SDXL 动漫底模 Animagine XL 4.0 Opt · OpenRAIL++ · 6.46 GB",
    },
    "wai": {
        "repo": "LyliaEngine/waiIllustriousSDXL_v170", "kind": "file",
        "file": "waiIllustriousSDXL_v170.safetensors",
        "dest_file": "waiIllustriousSDXL_v170.safetensors",
        "note": "SDXL Illustrious 底模 WAI-Illustrious v17.0 · CDLA-Permissive-2.0 · 6.46 GB",
    },
    "vae-fix": {
        "repo": "madebyollin/sdxl-vae-fp16-fix", "kind": "file",
        "file": "sdxl.vae.safetensors", "dest_file": "sdxl_vae-fp16-fix.safetensors",
        "note": "SDXL fp16-fix VAE · 334 MB（单文件 SDXL 训练可选 VAE）",
    },
    "tagger": {
        "repo": "SmilingWolf/wd-swinv2-tagger-v3", "kind": "snapshot",
        "dest": "tagger/wd-swinv2-tagger-v3",
        "allow": ["model.onnx", "selected_tags.csv"],
        "note": "WD14 自动打标模型 (ONNX) · Apache-2.0 · 446 MB",
    },
}


def _models_dir(arg: str) -> Path:
    if arg:
        return Path(arg)
    return APP_DIR / "models"


def _dir_size_gb(p: Path) -> float:
    try:
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9 if p.is_dir() else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def cmd_list() -> int:
    print(f"{'名称':<11} {'来源（官方 HuggingFace 仓库）':<46} 说明")
    print("-" * 120)
    for k, v in SETS.items():
        print(f"{k:<11} https://huggingface.co/{v['repo']:<30} {v['note']}")
    return 0


def download_set(name: str, models_dir: Path) -> bool:
    from huggingface_hub import hf_hub_download, snapshot_download
    spec = SETS[name]
    tgt_dir = models_dir / (spec.get("dest") or "")
    if spec["kind"] == "snapshot":
        dest = models_dir / spec["dest"]
        before = _dir_size_gb(dest)
        print(f"\n== [{name}] {spec['repo']} -> {dest}")
        snapshot_download(repo_id=spec["repo"], local_dir=str(dest),
                          allow_patterns=spec["allow"])
        after = _dir_size_gb(dest)
        print(f"   完成：{dest}  ({after:.2f} GB" + (f"，本次新增 {after - before:.2f} GB" if after > before else "") + ")")
        return True
    # single file
    dest_file = spec.get("dest_file") or spec["file"]
    dest = models_dir / dest_file
    if dest.exists() and dest.stat().st_size > 0:
        print(f"\n== [{name}] 已存在：{dest} ({dest.stat().st_size / 1e9:.2f} GB)，跳过")
        return True
    print(f"\n== [{name}] {spec['repo']}/{spec['file']} -> {dest}")
    p = hf_hub_download(repo_id=spec["repo"], filename=spec["file"], local_dir=str(models_dir))
    src = Path(p)
    if src.resolve() != dest.resolve():
        if dest.exists():
            dest.unlink()
        src.replace(dest)
    # 清理 hf 的 .cache 元数据目录（占很小空间，保留亦可）；保持本地整洁
    print(f"   完成：{dest} ({dest.stat().st_size / 1e9:.2f} GB)")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="下载 LoRA Studio 底模 / VAE / 打标模型（官方来源）")
    ap.add_argument("--list", action="store_true", help="列出可下载清单")
    ap.add_argument("--set", action="append", default=[], choices=list(SETS.keys()),
                    help="要下载的集合（可重复）")
    ap.add_argument("--all", action="store_true", help="下载全部")
    ap.add_argument("--models-dir", default="", help="模型目录（默认 <项目>/models）")
    ap.add_argument("--mirror", action="store_true", help="走 hf-mirror.com（国内镜像）")
    ap.add_argument("--proxy", default="", help="代理，如 http://127.0.0.1:7897")
    args = ap.parse_args()

    if args.list or (not args.set and not args.all):
        return cmd_list()

    if args.mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        os.environ["HF_HUB_DISABLE_XET"] = "1"
    if args.proxy:
        os.environ["HTTPS_PROXY"] = args.proxy
        os.environ["HTTP_PROXY"] = args.proxy
        # 走代理时禁用 xet（普通 HTTP 下载通常更快且更稳）
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    names = list(SETS.keys()) if args.all else args.set
    models_dir = _models_dir(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    print(f"模型目录: {models_dir}  | HF_ENDPOINT={os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}")
    ok = fail = 0
    for n in names:
        try:
            download_set(n, models_dir)
            ok += 1
        except Exception as e:  # noqa: BLE001
            fail += 1
            msg = str(e)
            print(f"   !! 下载失败 [{n}]: {type(e).__name__}: {msg[:300]}")
            if "401" in msg or "403" in msg or "gated" in msg.lower() or "authorization" in msg.lower():
                print("      该仓库可能需要登录 HuggingFace 并同意许可：设置环境变量 HF_TOKEN=hf_xxx 后重试")
            elif "Connect" in msg or "timed out" in msg.lower() or "resolve" in msg.lower():
                print("      网络问题：试加 --mirror（国内镜像）或 --proxy 后重跑（支持断点续传）")
    print(f"\n完成 {ok} 项，失败 {fail} 项。")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
