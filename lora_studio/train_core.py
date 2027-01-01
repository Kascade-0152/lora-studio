# -*- coding: utf-8 -*-
r"""LoRA 训练核心 v2：SD1.5 + SDXL（Intel XPU 核显 / CUDA / CPU）。

保留 v1 全部踩坑修复：
  1. UNet 权重参数校验（防止权重缺失/损坏 -> 白训）
  2. peft LoRA（target = to_q/to_k/to_v/to_out.0，UNet attention）
  3. VAE / 文本编码器离线预计算缓存后卸载，训练时只留 UNet
  4. 独立检查点目录 ckpt-XXXXX + 优化器状态（续训不掉精度）
  5. 余弦调度分母沿用原始 total_steps
  6. 续训用 peft.set_peft_model_state_dict 加载 LoRA

v2 新增：
  * SDXL：双文本编码器（CLIP-L + OpenCLIP bigG，hidden_states[-2] 拼接 + pooled）、
    SDXL VAE（scaling 0.13025 / 可选 fp16-fix VAE）、added_cond_kwargs(text_embeds, time_ids)、
    diffusers 目录或单文件 .safetensors 两种底模；GPU 默认 bf16 / CPU fp32
  * 每步输出 @@PROGRESS JSON 行，UI 用来画 loss 曲线 / 进度条 / ETA
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

EXPECT_PARAMS = 859_520_964            # SD1.5 UNet
EXPECT_PARAMS_SDXL = 2_567_463_684     # SDXL UNet（约 2.57B）


# --------------------------------------------------------------------------- #
# 杂项工具
# --------------------------------------------------------------------------- #
class _MS(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def mem_info() -> dict:
    """返回 {avail_gb, total_gb}；非 Windows 时返回空。"""
    try:
        s = _MS()
        s.dwLength = ctypes.sizeof(s)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return {"avail_gb": round(s.ullAvailPhys / 1024 ** 3, 2),
                "total_gb": round(s.ullTotalPhys / 1024 ** 3, 2)}
    except Exception:  # noqa: BLE001
        return {}


def _emit(event: dict) -> None:
    print("@@EVENT " + json.dumps(event, ensure_ascii=False), flush=True)


def _progress(event: dict) -> None:
    print("@@PROGRESS " + json.dumps(event, ensure_ascii=False), flush=True)


class Logger:
    def __init__(self) -> None:
        self.t0 = time.time()

    def __call__(self, msg: str) -> None:
        m = mem_info()
        tail = f"   (可用 {m['avail_gb']:.2f} GB)" if m else ""
        print(f"[{time.strftime('%H:%M:%S')}] {msg}{tail}", flush=True)


# --------------------------------------------------------------------------- #
# 设备/精度解析
# --------------------------------------------------------------------------- #
def resolve_device(backend: str, dtype_pref: str = "auto", auto_gpu: str = "fp16") -> tuple[str, str, str]:
    """返回 (device_type, device_str, dtype_name)。device_type ∈ xpu/cuda/cpu。"""
    backend = (backend or "cpu").lower()
    if backend == "cpu":
        return "cpu", "cpu", "fp32"
    if backend == "xpu":
        if not hasattr(torch, "xpu") or not torch.xpu.is_available():
            raise RuntimeError(
                "XPU 不可用：请安装 XPU 版 torch（setup\\install_backend.ps1 -Backend xpu），"
                "并确认 Intel 显卡驱动已安装（Arc B370 / Xe3 核显）。")
        dt = dtype_pref if dtype_pref in ("fp16", "bf16", "fp32") else auto_gpu
        return "xpu", "xpu", dt
    if backend.startswith("cu") or backend == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA 不可用：当前 torch={torch.__version__}，请安装对应 CUDA 版 torch"
                f"（setup\\install_backend.ps1 -Backend {backend}）。")
        dt = dtype_pref if dtype_pref in ("fp16", "bf16", "fp32") else auto_gpu
        if dtype_pref not in ("fp16", "bf16", "fp32") and dt == "bf16":
            # Turing (sm_75) 及更早的 N 卡没有原生 bf16，auto 时回落到 fp16
            try:
                if torch.cuda.get_device_capability()[0] < 8:
                    dt = "fp16"
            except Exception:  # noqa: BLE001
                pass
        return "cuda", "cuda:0", dt
    if backend in ("mps", "metal", "apple"):
        mps_b = getattr(torch.backends, "mps", None)
        if mps_b is None or not mps_b.is_available():
            raise RuntimeError(
                "MPS 不可用：仅 macOS 13+ 的 Apple Silicon（M1–M6）可用。"
                "Apple 芯片上请安装 macOS 默认版 PyTorch：pip install torch（自带 MPS）。")
        # MPS autocast 只支持 fp16（auto / bf16 一律按 fp16）
        dt = dtype_pref if dtype_pref in ("fp16", "fp32") else "fp16"
        return "mps", "mps", dt
    raise ValueError(f"未知后端: {backend}")


def _torch_dtype(name: str) -> torch.dtype:
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[name]


def _empty_cache(dev_type: str) -> None:
    try:
        if dev_type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif dev_type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()
        elif dev_type == "mps":
            mps_b = getattr(torch.backends, "mps", None)
            if mps_b is not None and mps_b.is_available():
                torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _device_mem_gb(dev_type: str) -> float | None:
    try:
        if dev_type == "cuda":
            return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
        if dev_type == "xpu" and hasattr(torch, "xpu"):
            fn = getattr(torch.xpu, "max_memory_allocated", None)
            if fn:
                return round(fn() / 1024 ** 3, 2)
        if dev_type == "mps":
            fn = getattr(getattr(torch, "mps", None), "driver_allocated_memory", None)
            if fn:
                return round(fn() / 1024 ** 3, 2)
    except Exception:  # noqa: BLE001
        pass
    return None


def _from_pretrained_any(cls, path: str, subfolder: str, dtype, variant: str = "fp16"):
    """先按常规加载；失败（只有 fp16 变体文件时）回落到 variant 加载并转换。"""
    try:
        return cls.from_pretrained(path, subfolder=subfolder, torch_dtype=dtype)
    except Exception:  # noqa: BLE001
        return cls.from_pretrained(path, subfolder=subfolder, torch_dtype=dtype, variant=variant)


# --------------------------------------------------------------------------- #
# 预计算缓存（VAE latent + CLIP text embedding）
# --------------------------------------------------------------------------- #
def _fingerprint(samples: list[tuple[Path, str]], salt: str = "") -> str:
    h = hashlib.sha1()
    h.update(salt.encode("utf-8"))
    for p, cap in samples:
        h.update(f"{p.parent.name}/{p.name}:{p.stat().st_size}:{cap[:64]}".encode("utf-8"))
    return h.hexdigest()


def build_cache(samples, sd15_dir: str, work: Path, dev_type: str, dev: str,
                log: Logger, reuse: bool = True) -> list[dict]:
    cache_dir = work / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    idx_path = cache_dir / "index.json"
    fp = _fingerprint(samples)
    if reuse and idx_path.exists():
        try:
            old = json.loads(idx_path.read_text(encoding="utf-8"))
            if old and old.get("fingerprint") == fp and len(old.get("items", [])) == len(samples):
                log(f"缓存已存在且匹配 ({len(samples)} 条)，跳过预计算")
                return old["items"]
        except Exception:  # noqa: BLE001
            pass

    from diffusers import AutoencoderKL
    from transformers import CLIPTextModel, CLIPTokenizer
    from PIL import Image

    for f in cache_dir.glob("c*.npz"):
        f.unlink(missing_ok=True)

    log(f"加载 VAE + 文本编码器做预计算 ({dev_type})")
    tok = CLIPTokenizer.from_pretrained(f"{sd15_dir}/tokenizer")
    te = _from_pretrained_any(CLIPTextModel, sd15_dir, "text_encoder", torch.float32).eval().to(dev)
    vae = _from_pretrained_any(AutoencoderKL, sd15_dir, "vae", torch.float32).eval().to(dev)
    for m in (te, vae):
        m.requires_grad_(False)

    meta: list[dict] = []
    for i, (p, cap) in enumerate(samples):
        im = Image.open(p).convert("RGB")
        a = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        pix = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(dev)
        with torch.no_grad():
            lat = vae.encode(pix).latent_dist.sample() * 0.18215
            ids = tok([cap], padding="max_length", max_length=77,
                      truncation=True, return_tensors="pt").input_ids.to(dev)
            emb = te(ids)[0]
        np.savez(cache_dir / f"c{i:05d}.npz",
                 lat=lat.detach().cpu().flatten().numpy().astype(np.float16),
                 emb=emb.detach().cpu().numpy().astype(np.float16))
        meta.append({"file": p.name, "caption": cap,
                     "cache": f"c{i:05d}.npz", "lat_shape": list(lat.shape[1:])})
        if i % 40 == 0 or i == len(samples) - 1:
            log(f"  预计算 {i + 1}/{len(samples)}")
            _progress({"stage": "cache", "done": i + 1, "total": len(samples)})
    del te, vae, tok
    _empty_cache(dev_type)
    idx_path.write_text(json.dumps({"fingerprint": fp, "items": meta},
                                   ensure_ascii=False), encoding="utf-8")
    log(f"预计算完成 -> {cache_dir}")
    return meta


def _build_cache_sdxl(samples, tok1, tok2, te1, te2, vae, work: Path, dev_type: str,
                      dev: str, log: Logger, reuse: bool = True) -> list[dict]:
    """SDXL 预计算：latent + 双文本编码器拼接 embedding (77×2048) + pooled (1280)。"""
    from PIL import Image
    cache_dir = work / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    idx_path = cache_dir / "index.json"
    fp = _fingerprint(samples, salt="-sdxl")
    if reuse and idx_path.exists():
        try:
            old = json.loads(idx_path.read_text(encoding="utf-8"))
            if old and old.get("fingerprint") == fp and len(old.get("items", [])) == len(samples):
                log(f"缓存已存在且匹配 ({len(samples)} 条)，跳过预计算")
                return old["items"]
        except Exception:  # noqa: BLE001
            pass

    for f in cache_dir.glob("c*.npz"):
        f.unlink(missing_ok=True)
    log(f"SDXL 预计算：VAE latent + 双 CLIP 文本编码 ({dev_type})")
    scale = float(getattr(vae.config, "scaling_factor", 0.13025) or 0.13025)
    meta: list[dict] = []
    for i, (p, cap) in enumerate(samples):
        im = Image.open(p).convert("RGB")
        a = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        pix = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(dev)
        ids1 = tok1([cap], padding="max_length", max_length=77, truncation=True,
                    return_tensors="pt").input_ids.to(dev)
        ids2 = tok2([cap], padding="max_length", max_length=77, truncation=True,
                    return_tensors="pt").input_ids.to(dev)
        with torch.no_grad():
            lat = vae.encode(pix).latent_dist.sample() * scale
            o1 = te1(ids1, output_hidden_states=True)
            o2 = te2(ids2, output_hidden_states=True)
            emb = torch.cat([o1.hidden_states[-2], o2.hidden_states[-2]], dim=-1)  # (1,77,2048)
            pooled = o2[0]                                                          # (1,1280)
        np.savez(cache_dir / f"c{i:05d}.npz",
                 lat=lat.detach().cpu().flatten().numpy().astype(np.float16),
                 emb=emb.detach().cpu().numpy().astype(np.float16),
                 pooled=pooled.detach().cpu().numpy().astype(np.float16))
        meta.append({"file": p.name, "caption": cap,
                     "cache": f"c{i:05d}.npz", "lat_shape": list(lat.shape[1:])})
        if i % 20 == 0 or i == len(samples) - 1:
            log(f"  预计算 {i + 1}/{len(samples)}")
            _progress({"stage": "cache", "done": i + 1, "total": len(samples)})
    del tok1, tok2, te1, te2, vae
    _empty_cache(dev_type)
    idx_path.write_text(json.dumps({"fingerprint": fp, "items": meta},
                                   ensure_ascii=False), encoding="utf-8")
    log(f"预计算完成 -> {cache_dir}")
    return meta


# --------------------------------------------------------------------------- #
# UNet 加载 / 校验（SD1.5）
# --------------------------------------------------------------------------- #
def load_unet(unet_dir: str, dev_type: str, dev: str, dtype_name: str,
              log: Logger):
    from diffusers import UNet2DConditionModel

    want_dtype = _torch_dtype(dtype_name)
    unet = None
    if dev_type != "cpu" and dtype_name in ("fp16", "bf16"):
        try:
            unet = UNet2DConditionModel.from_pretrained(
                unet_dir, subfolder="unet", torch_dtype=torch.float16, variant="fp16")
            log("已加载 fp16 UNet 权重 (variant=fp16)")
        except Exception as e:  # noqa: BLE001
            log(f"fp16 variant 加载失败({type(e).__name__})，回落到常规权重")
            unet = None
    if unet is None:
        try:
            unet = UNet2DConditionModel.from_pretrained(
                unet_dir, subfolder="unet", torch_dtype=torch.float32)
            log(f"已加载 fp32 UNet 权重（目标精度 {dtype_name}）")
        except Exception:  # noqa: BLE001
            unet = UNet2DConditionModel.from_pretrained(
                unet_dir, subfolder="unet", torch_dtype=torch.float32, variant="fp16")
            log(f"已加载 fp16 变体 UNet 权重并转换（目标精度 {dtype_name}）")

    n = sum(p.numel() for p in unet.parameters())
    ok = abs(n - EXPECT_PARAMS) < 2e6
    log(f"UNet 参数 {n / 1e6:.1f}M  {'对' if ok else '!! 不对 !!'}")
    if not ok:
        raise RuntimeError("UNet 参数量不对：权重文件可能缺失或损坏（检查模型目录）")

    if want_dtype != torch.float32:
        unet = unet.to(dtype=want_dtype)
    unet = unet.to(dev)

    try:
        unet.eval()
        with torch.no_grad():
            if dev_type != "cpu" and dtype_name in ("fp16", "bf16"):
                with torch.amp.autocast(dev_type, dtype=want_dtype):
                    z = torch.randn(1, 4, 64, 64, device=dev).to(want_dtype)
                    t = torch.tensor([500], device=dev)
                    c = torch.zeros(1, 77, 768, device=dev, dtype=want_dtype)
                    out = unet(z, t, encoder_hidden_states=c).sample
            else:
                z = torch.randn(1, 4, 64, 64)
                t = torch.tensor([500])
                c = torch.zeros(1, 77, 768)
                out = unet(z, t, encoder_hidden_states=c).sample
        sd = float(out.float().std())
        log(f"前向探针 std={sd:.4f}")
        if not (0.05 < sd < 20.0):
            raise RuntimeError("UNet 输出异常，疑似权重未正确加载")
    except RuntimeError:
        raise
    except Exception as e:  # noqa: BLE001
        log(f"前向探针异常（忽略）：{type(e).__name__}: {str(e)[:120]}")
    unet.train()
    return unet


# --------------------------------------------------------------------------- #
# 检查点保存（共用）
# --------------------------------------------------------------------------- #
def _save_checkpoint(work: Path, unet, optim, step: int, tag: str, *, rank: int,
                     alpha: int, lr_base: float, total_steps: int, losses: list[float],
                     times: list[float], backend: str, dtype_name: str,
                     extra_meta: dict, log: Logger) -> None:
    d = work / "adapter"
    d.mkdir(parents=True, exist_ok=True)
    unet.save_pretrained(str(d))
    ck = work / ("ckpt-%05d" % step)
    ck.mkdir(parents=True, exist_ok=True)
    unet.save_pretrained(str(ck))
    state = {
        "optimizer": optim.state_dict(),
        "step": step, "rank": rank, "alpha": alpha, "lr": lr_base,
        "total_steps": total_steps,
        "losses": losses[-200:],
        "seconds_per_step": sum(times) / max(1, len(times)),
        "backend": backend, "dtype": dtype_name,
    }
    torch.save(state, ck / "trainer_state.pt")
    meta = {
        "rank": rank, "alpha": alpha, "tag": tag, "steps": step,
        "backend": backend, "dtype": dtype_name,
        "seconds_per_step": sum(times) / max(1, len(times)),
    }
    meta.update(extra_meta or {})
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (ck / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"已保存检查点 step {step} -> {ck.name}")


# --------------------------------------------------------------------------- #
# 主入口（按模型族分发）
# --------------------------------------------------------------------------- #
def run_training(cfg: dict, log: Logger | None = None) -> int:
    family = str(cfg.get("family") or "sd15").lower()
    log = log or Logger()
    if family == "sdxl":
        return _run_training_sdxl(cfg, log)
    return _run_training_sd15(cfg, log)


# --------------------------------------------------------------------------- #
# SD1.5 训练
# --------------------------------------------------------------------------- #
def _run_training_sd15(cfg: dict, log: Logger) -> int:
    data = Path(cfg["data"])
    work = Path(cfg["work"])
    sd15_dir = cfg["sd15_dir"]
    unet_dir = cfg["unet_dir"]
    steps = int(cfg.get("steps", 1200))
    rank = int(cfg.get("rank", 16))
    alpha = int(cfg.get("alpha", rank))
    lr_base = float(cfg.get("lr", 1e-4))
    grad_ckpt = bool(cfg.get("grad_checkpoint", True))
    backend = str(cfg.get("backend", "cpu"))
    dtype_pref = str(cfg.get("dtype", "auto"))

    dev_type, dev, dtype_name = resolve_device(backend, dtype_pref)
    log(f"[SD1.5] 设备: {dev}  后端: {backend}  精度: {dtype_name}  torch={torch.__version__}")
    if dev_type == "cpu":
        threads = int(cfg.get("threads", 10) or 10)
        torch.set_num_threads(max(1, threads))
        log(f"CPU 线程数: {threads}")
    _emit({"type": "device", "backend": backend, "device": dev,
           "dtype": dtype_name, "torch": torch.__version__, "family": "sd15"})

    work.mkdir(parents=True, exist_ok=True)
    from .dataset_core import collect_samples
    samples = collect_samples(data)
    log(f"数据集 {len(samples)} 张")
    if not samples:
        raise RuntimeError("数据集为空（data 目录里没有 bucketed 图片）")

    meta = build_cache(samples, sd15_dir, work, dev_type, dev, log,
                       reuse=bool(cfg.get("reuse_cache", True)))
    if cfg.get("cache_only"):
        log("仅预计算，退出")
        return 0

    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    log("加载 UNet…")
    unet = load_unet(unet_dir, dev_type, dev, dtype_name, log)
    unet.requires_grad_(False)
    if grad_ckpt:
        try:
            unet.enable_gradient_checkpointing()
            log("已启用梯度检查点")
        except Exception as e:  # noqa: BLE001
            log(f"梯度检查点不可用({type(e).__name__})，关闭")
            grad_ckpt = False

    lcfg = LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=0.0,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        init_lora_weights="gaussian",
    )
    unet = get_peft_model(unet, lcfg)
    unet.train()
    unet.print_trainable_parameters()

    use_amp = dev_type != "cpu" and dtype_name in ("fp16", "bf16")
    amp_dtype = _torch_dtype(dtype_name) if use_amp else None
    if use_amp:
        for _, p in unet.named_parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.float32)
        log(f"混合精度: autocast({dev_type}, {dtype_name}) + fp32 LoRA 主权重")

    params = [p for p in unet.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=lr_base, weight_decay=0.01, eps=1e-8)

    num_train_timesteps = 1000
    try:
        from diffusers import DDPMScheduler
        sched = DDPMScheduler.from_pretrained(f"{sd15_dir}/scheduler")
        num_train_timesteps = int(sched.config.num_train_timesteps)
        alphas_cumprod = sched.alphas_cumprod.to(dev).float()
        del sched
    except Exception as e:  # noqa: BLE001
        log(f"调度器读取失败，用默认 DDPM beta 表: {type(e).__name__}")
        betas = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0).to(dev).float()
    sqrt_ab = alphas_cumprod.sqrt()
    sqrt_1mab = (1.0 - alphas_cumprod).sqrt()

    def get(i):
        m = meta[i % len(meta)]
        z = np.load(work / "cache" / m["cache"])
        lat = torch.from_numpy(z["lat"].astype(np.float32)).view(1, *m["lat_shape"]).to(dev)
        emb = torch.from_numpy(z["emb"].astype(np.float32)).to(dev)
        return lat, emb

    losses: list[float] = []
    times: list[float] = []
    extra_meta = {
        "family": "sd15", "trigger": cfg.get("trigger", ""),
        "template": cfg.get("template", ""), "base_model": cfg.get("base_model", ""),
        "images": len(samples), "resolution": int(cfg.get("resolution", 512)),
    }

    def save(tag: str, step: int) -> None:
        _save_checkpoint(work, unet, optim, step, tag, rank=rank, alpha=alpha,
                         lr_base=lr_base, total_steps=total_steps, losses=losses,
                         times=times, backend=backend, dtype_name=dtype_name,
                         extra_meta=extra_meta, log=log)

    start_step = 1
    resume_from = 0
    total_steps = steps
    warmup_needed = False
    if cfg.get("resume"):
        rs = str(cfg["resume"])
        if rs == "auto":
            cks = sorted(work.glob("ckpt-*"), key=lambda p: int(p.name.split("-")[1]))
            ck = cks[-1] if cks else None
        else:
            ck = work / ("ckpt-%05d" % int(rs))
        if ck is None or not ck.exists():
            log(f"!! 找不到检查点 (--resume {rs})")
            return 4
        sd = load_file(str(ck / "adapter_model.safetensors"))
        set_peft_model_state_dict(unet, sd)
        for _, p in unet.named_parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
        n_lora = sum(1 for k in sd if "lora_" in k)
        log(f"加载 LoRA 权重: {n_lora} 个张量")
        st_path = ck / "trainer_state.pt"
        optim_restored = False
        if st_path.exists():
            st = torch.load(st_path, map_location="cpu", weights_only=False)
            try:
                osd = st["optimizer"]
                for state in osd.get("state", {}).values():
                    for k, v in list(state.items()):
                        if torch.is_tensor(v):
                            state[k] = v.to(dev)
                optim.load_state_dict(osd)
                optim_restored = True
                log("已恢复优化器状态 (含 AdamW 动量)")
            except Exception as e:  # noqa: BLE001
                log(f"!! 优化器状态恢复失败: {type(e).__name__}")
            losses = list(st.get("losses") or [])
            resume_from = int(st.get("step") or 0)
            total_steps = int(cfg.get("total_steps") or st.get("total_steps") or steps)
            warmup_needed = not optim_restored
        else:
            resume_from = int(ck.name.split("-")[1])
            total_steps = int(cfg.get("total_steps") or steps)
            warmup_needed = True
            log("该检查点没有优化器状态 -> 冷启动续训, lr 会重新 warmup")
        start_step = resume_from + 1
        steps = max(steps, start_step)
        log(f"从 step {resume_from} 续训 -> 目标 {steps} (余弦调度分母沿用 {total_steps})")

    log_every = max(1, int(cfg.get("log_every", 20)))
    save_every = int(cfg.get("save_every", 200))
    max_seconds = int(cfg.get("max_seconds", 0))
    warmup = max(1, int(steps * 0.03))

    log(f"训练 {steps} 步 (本次从 {start_step} 开始)  lr={lr_base}  r={rank}  batch=1")
    _emit({"type": "train_start", "steps": steps, "start_step": start_step,
           "rank": rank, "alpha": alpha, "backend": backend, "dtype": dtype_name,
           "family": "sd15"})

    t_start = time.time()
    step = start_step - 1
    for step in range(start_step, steps + 1):
        t0 = time.time()
        lat, emb = get(step - 1)
        ts = torch.randint(0, num_train_timesteps, (1,), device=dev).long()
        noise = torch.randn(lat.shape, device=dev, dtype=torch.float32)
        a = sqrt_ab[ts].view(-1, 1, 1, 1)
        b = sqrt_1mab[ts].view(-1, 1, 1, 1)
        noisy = (a * lat + b * noise).to(dtype=amp_dtype if use_amp else torch.float32)

        if use_amp:
            with torch.amp.autocast(dev_type, dtype=amp_dtype):
                pred = unet(noisy, ts, encoder_hidden_states=emb).sample
                loss = torch.nn.functional.mse_loss(pred.float(), noise)
        else:
            pred = unet(noisy, ts, encoder_hidden_states=emb).sample
            loss = torch.nn.functional.mse_loss(pred, noise)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)

        if warmup_needed:
            w = max(warmup, resume_from + warmup)
            prog = (step - resume_from) / max(1, w - resume_from) if step > resume_from else 1.0
            warm_frac = min(1.0, max(0.0, prog))
        else:
            warm_frac = min(1.0, step / warmup)
        lr = lr_base * warm_frac * (
            0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, total_steps)))))
        for g in optim.param_groups:
            g["lr"] = lr
        optim.step()
        optim.zero_grad(set_to_none=True)

        dt = time.time() - t0
        times.append(dt)
        losses.append(float(loss.item()))
        if step % log_every == 0 or step == start_step:
            k = min(log_every, len(losses))
            log(f"step {step}/{steps} loss={sum(losses[-k:]) / k:.4f} "
                f"lr={lr:.2e} {dt:.1f}s/step 已用 {(time.time() - t_start) / 60:.1f}min")
        _progress({
            "stage": "train", "step": step, "total": steps,
            "loss": round(float(loss.item()), 5), "lr": float(f"{lr:.3e}"),
            "sec_per_step": round(dt, 2),
            "avg_sec_per_step": round(sum(times) / max(1, len(times)), 2),
            "elapsed_s": round(time.time() - t_start, 1),
            "losses_tail": [round(x, 4) for x in losses[-120:]],
            "device_mem_gb": _device_mem_gb(dev_type),
            **(mem_info()),
        })
        if save_every and step % save_every == 0:
            save(f"step{step}", step)
        if max_seconds and (time.time() - t_start) > max_seconds:
            log("到达时间上限, 停止")
            break

    save("final", step)
    k = min(20, len(losses))
    log(f"完成 {len(losses)} 条 loss 记录, 末段 loss={sum(losses[-k:]) / k:.4f}")
    _emit({"type": "train_done", "step": step, "steps": steps, "family": "sd15",
           "final_loss": round(sum(losses[-k:]) / k, 4) if losses else None,
           "elapsed_s": round(time.time() - t_start, 1)})
    return 0


# --------------------------------------------------------------------------- #
# SDXL 加载（diffusers 目录 或 单文件 safetensors）
# --------------------------------------------------------------------------- #
def _load_sdxl_all(model_path: str, vae_path: str, dev_type: str, dev: str,
                   dtype_name: str, log: Logger):
    """返回 (unet, tok1, tok2, te1, te2, vae)。unet 为目标精度、on dev；TE/VAE 为 fp32、on dev。"""
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    want = _torch_dtype(dtype_name)
    p = Path(model_path)
    if p.is_dir():
        tok1 = CLIPTokenizer.from_pretrained(model_path, subfolder="tokenizer")
        tok2 = CLIPTokenizer.from_pretrained(model_path, subfolder="tokenizer_2")
        te1 = _from_pretrained_any(CLIPTextModel, model_path, "text_encoder", torch.float32).eval().to(dev)
        te2 = _from_pretrained_any(CLIPTextModelWithProjection, model_path, "text_encoder_2", torch.float32).eval().to(dev)
        if vae_path:
            vae = AutoencoderKL.from_single_file(vae_path, torch_dtype=torch.float32).eval().to(dev)
            log(f"VAE: 使用指定文件 {Path(vae_path).name}")
        else:
            vae = _from_pretrained_any(AutoencoderKL, model_path, "vae", torch.float32).eval().to(dev)
        unet = None
        if dev_type != "cpu" and dtype_name in ("fp16", "bf16"):
            try:
                unet = UNet2DConditionModel.from_pretrained(
                    model_path, subfolder="unet", torch_dtype=torch.float16, variant="fp16")
                log("SDXL UNet: 已加载 fp16 变体")
            except Exception as e:  # noqa: BLE001
                log(f"SDXL UNet fp16 变体加载失败({type(e).__name__})，回落")
                unet = None
        if unet is None:
            try:
                unet = UNet2DConditionModel.from_pretrained(
                    model_path, subfolder="unet", torch_dtype=torch.float32)
            except Exception:  # noqa: BLE001
                unet = UNet2DConditionModel.from_pretrained(
                    model_path, subfolder="unet", torch_dtype=torch.float32, variant="fp16")
            log("SDXL UNet: 已加载")
        if want != torch.float32 or unet.dtype != want:
            unet = unet.to(dtype=want)
        unet = unet.to(dev)
    else:
        from diffusers import StableDiffusionXLPipeline
        log("从单文件加载 SDXL pipeline（首次会联网获取架构配置并缓存）…")
        pipe = StableDiffusionXLPipeline.from_single_file(str(p), torch_dtype=torch.float16)
        tok1, tok2 = pipe.tokenizer, pipe.tokenizer_2
        te1 = pipe.text_encoder.to(torch.float32).to(dev).eval()
        te2 = pipe.text_encoder_2.to(torch.float32).to(dev).eval()
        if vae_path:
            vae = AutoencoderKL.from_single_file(vae_path, torch_dtype=torch.float32).eval().to(dev)
            log(f"VAE: 使用指定文件 {Path(vae_path).name}")
        else:
            vae = pipe.vae.to(torch.float32).to(dev).eval()
        unet = pipe.unet.to(dtype=want).to(dev)
        del pipe
        _empty_cache(dev_type)
    for m in (te1, te2, vae):
        m.requires_grad_(False)
    return unet, tok1, tok2, te1, te2, vae


# --------------------------------------------------------------------------- #
# SDXL 训练
# --------------------------------------------------------------------------- #
def _run_training_sdxl(cfg: dict, log: Logger) -> int:
    data = Path(cfg["data"])
    work = Path(cfg["work"])
    model_path = cfg.get("model_path") or cfg.get("sd15_dir") or ""
    vae_path = cfg.get("vae_path") or ""
    steps = int(cfg.get("steps", 1200))
    rank = int(cfg.get("rank", 16))
    alpha = int(cfg.get("alpha", rank))
    lr_base = float(cfg.get("lr", 1e-4))
    grad_ckpt = bool(cfg.get("grad_checkpoint", True))
    backend = str(cfg.get("backend", "cpu"))
    dtype_pref = str(cfg.get("dtype", "auto"))

    dev_type, dev, dtype_name = resolve_device(backend, dtype_pref, auto_gpu="bf16")
    log(f"[SDXL] 设备: {dev}  后端: {backend}  精度: {dtype_name}  torch={torch.__version__}")
    if dev_type == "cpu":
        threads = int(cfg.get("threads", 10) or 10)
        torch.set_num_threads(max(1, threads))
        log(f"CPU 线程数: {threads}")
    _emit({"type": "device", "backend": backend, "device": dev,
           "dtype": dtype_name, "torch": torch.__version__, "family": "sdxl"})

    work.mkdir(parents=True, exist_ok=True)
    from .dataset_core import collect_samples
    samples = collect_samples(data)
    log(f"数据集 {len(samples)} 张")
    if not samples:
        raise RuntimeError("数据集为空（data 目录里没有 bucketed 图片）")
    if not model_path:
        raise RuntimeError("缺少 SDXL 底模路径")

    log(f"加载 SDXL 组件：{Path(model_path).name} …")
    unet, tok1, tok2, te1, te2, vae = _load_sdxl_all(
        model_path, vae_path, dev_type, dev, dtype_name, log)

    meta = _build_cache_sdxl(samples, tok1, tok2, te1, te2, vae, work, dev_type, dev, log,
                             reuse=bool(cfg.get("reuse_cache", True)))
    if cfg.get("cache_only"):
        log("仅预计算，退出")
        return 0
    del tok1, tok2, te1, te2, vae
    _empty_cache(dev_type)

    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    n = sum(p.numel() for p in unet.parameters())
    ok = 2.3e9 < n < 2.9e9
    log(f"SDXL UNet 参数 {n / 1e9:.3f}B  {'对' if ok else '!! 不对 !!'}")
    if not ok:
        raise RuntimeError("SDXL UNet 参数量不对：权重文件可能缺失或损坏")
    unet.requires_grad_(False)
    if grad_ckpt:
        try:
            unet.enable_gradient_checkpointing()
            log("已启用梯度检查点")
        except Exception as e:  # noqa: BLE001
            log(f"梯度检查点不可用({type(e).__name__})，关闭")
            grad_ckpt = False

    # 前向探针（SDXL 需要 added_cond_kwargs）
    try:
        unet.eval()
        want_dtype = _torch_dtype(dtype_name)
        with torch.no_grad():
            if dev_type != "cpu" and dtype_name in ("fp16", "bf16"):
                with torch.amp.autocast(dev_type, dtype=want_dtype):
                    z = torch.randn(1, 4, 64, 64, device=dev).to(want_dtype)
                    t = torch.tensor([500], device=dev)
                    c = torch.zeros(1, 77, 2048, device=dev, dtype=want_dtype)
                    te = torch.zeros(1, 1280, device=dev, dtype=want_dtype)
                    ti = torch.tensor([[512, 512, 0, 0, 512, 512]], device=dev, dtype=want_dtype)
                    out = unet(z, t, encoder_hidden_states=c,
                               added_cond_kwargs={"text_embeds": te, "time_ids": ti}).sample
            else:
                z = torch.randn(1, 4, 64, 64)
                t = torch.tensor([500])
                c = torch.zeros(1, 77, 2048)
                te = torch.zeros(1, 1280)
                ti = torch.tensor([[512, 512, 0, 0, 512, 512]])
                out = unet(z, t, encoder_hidden_states=c,
                           added_cond_kwargs={"text_embeds": te, "time_ids": ti}).sample
        sd = float(out.float().std())
        log(f"前向探针 std={sd:.4f}")
        if not (1e-4 < sd < 50.0):
            raise RuntimeError("SDXL UNet 输出异常，疑似权重未正确加载")
    except RuntimeError:
        raise
    except Exception as e:  # noqa: BLE001
        log(f"前向探针异常（忽略）：{type(e).__name__}: {str(e)[:120]}")
    unet.train()

    lcfg = LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=0.0,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        init_lora_weights="gaussian",
    )
    unet = get_peft_model(unet, lcfg)
    unet.train()
    unet.print_trainable_parameters()

    use_amp = dev_type != "cpu" and dtype_name in ("fp16", "bf16")
    amp_dtype = _torch_dtype(dtype_name) if use_amp else None
    if use_amp:
        for _, p in unet.named_parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.float32)
        log(f"混合精度: autocast({dev_type}, {dtype_name}) + fp32 LoRA 主权重")

    params = [p for p in unet.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=lr_base, weight_decay=0.01, eps=1e-8)

    # SDXL 训练噪声表：scaled_linear 0.00085 → 0.012（与 stabilityai/sdxl-base 的 scheduler 一致）
    from diffusers import DDPMScheduler
    sched = DDPMScheduler(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
                          beta_schedule="scaled_linear")
    alphas_cumprod = sched.alphas_cumprod.to(dev).float()
    del sched
    num_train_timesteps = 1000
    sqrt_ab = alphas_cumprod.sqrt()
    sqrt_1mab = (1.0 - alphas_cumprod).sqrt()

    def get(i):
        m = meta[i % len(meta)]
        z = np.load(work / "cache" / m["cache"])
        lat = torch.from_numpy(z["lat"].astype(np.float32)).view(1, *m["lat_shape"]).to(dev)
        emb = torch.from_numpy(z["emb"].astype(np.float32)).to(dev)
        pooled = torch.from_numpy(z["pooled"].astype(np.float32)).to(dev)
        return lat, emb, pooled

    losses: list[float] = []
    times: list[float] = []
    extra_meta = {
        "family": "sdxl", "trigger": cfg.get("trigger", ""),
        "template": cfg.get("template", ""), "base_model": cfg.get("base_model", ""),
        "images": len(samples), "resolution": int(cfg.get("resolution", 1024)),
    }

    def save(tag: str, step: int) -> None:
        _save_checkpoint(work, unet, optim, step, tag, rank=rank, alpha=alpha,
                         lr_base=lr_base, total_steps=total_steps, losses=losses,
                         times=times, backend=backend, dtype_name=dtype_name,
                         extra_meta=extra_meta, log=log)

    start_step = 1
    resume_from = 0
    total_steps = steps
    warmup_needed = False
    if cfg.get("resume"):
        rs = str(cfg["resume"])
        if rs == "auto":
            cks = sorted(work.glob("ckpt-*"), key=lambda p: int(p.name.split("-")[1]))
            ck = cks[-1] if cks else None
        else:
            ck = work / ("ckpt-%05d" % int(rs))
        if ck is None or not ck.exists():
            log(f"!! 找不到检查点 (--resume {rs})")
            return 4
        sd = load_file(str(ck / "adapter_model.safetensors"))
        set_peft_model_state_dict(unet, sd)
        for _, p in unet.named_parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
        n_lora = sum(1 for k in sd if "lora_" in k)
        log(f"加载 LoRA 权重: {n_lora} 个张量")
        st_path = ck / "trainer_state.pt"
        optim_restored = False
        if st_path.exists():
            st = torch.load(st_path, map_location="cpu", weights_only=False)
            try:
                osd = st["optimizer"]
                for state in osd.get("state", {}).values():
                    for k, v in list(state.items()):
                        if torch.is_tensor(v):
                            state[k] = v.to(dev)
                optim.load_state_dict(osd)
                optim_restored = True
                log("已恢复优化器状态 (含 AdamW 动量)")
            except Exception as e:  # noqa: BLE001
                log(f"!! 优化器状态恢复失败: {type(e).__name__}")
            losses = list(st.get("losses") or [])
            resume_from = int(st.get("step") or 0)
            total_steps = int(cfg.get("total_steps") or st.get("total_steps") or steps)
            warmup_needed = not optim_restored
        else:
            resume_from = int(ck.name.split("-")[1])
            total_steps = int(cfg.get("total_steps") or steps)
            warmup_needed = True
            log("该检查点没有优化器状态 -> 冷启动续训, lr 会重新 warmup")
        start_step = resume_from + 1
        steps = max(steps, start_step)
        log(f"从 step {resume_from} 续训 -> 目标 {steps} (余弦调度分母沿用 {total_steps})")

    log_every = max(1, int(cfg.get("log_every", 20)))
    save_every = int(cfg.get("save_every", 200))
    max_seconds = int(cfg.get("max_seconds", 0))
    warmup = max(1, int(steps * 0.03))

    log(f"训练 {steps} 步 (本次从 {start_step} 开始)  lr={lr_base}  r={rank}  batch=1")
    _emit({"type": "train_start", "steps": steps, "start_step": start_step,
           "rank": rank, "alpha": alpha, "backend": backend, "dtype": dtype_name,
           "family": "sdxl"})

    t_start = time.time()
    step = start_step - 1
    cond_dtype = amp_dtype if use_amp else torch.float32
    for step in range(start_step, steps + 1):
        t0 = time.time()
        lat, emb, pooled = get(step - 1)
        ts = torch.randint(0, num_train_timesteps, (1,), device=dev).long()
        noise = torch.randn(lat.shape, device=dev, dtype=torch.float32)
        a = sqrt_ab[ts].view(-1, 1, 1, 1)
        b = sqrt_1mab[ts].view(-1, 1, 1, 1)
        noisy = (a * lat + b * noise).to(dtype=amp_dtype if use_amp else torch.float32)
        h = int(lat.shape[2]) * 8
        w = int(lat.shape[3]) * 8
        emb_in = emb.to(cond_dtype)
        pooled_in = pooled.to(cond_dtype)
        time_ids = torch.tensor([[h, w, 0, 0, h, w]], device=dev, dtype=cond_dtype)
        added = {"text_embeds": pooled_in, "time_ids": time_ids}

        if use_amp:
            with torch.amp.autocast(dev_type, dtype=amp_dtype):
                pred = unet(noisy, ts, encoder_hidden_states=emb_in, added_cond_kwargs=added).sample
                loss = torch.nn.functional.mse_loss(pred.float(), noise)
        else:
            pred = unet(noisy, ts, encoder_hidden_states=emb_in, added_cond_kwargs=added).sample
            loss = torch.nn.functional.mse_loss(pred, noise)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)

        if warmup_needed:
            ww = max(warmup, resume_from + warmup)
            prog = (step - resume_from) / max(1, ww - resume_from) if step > resume_from else 1.0
            warm_frac = min(1.0, max(0.0, prog))
        else:
            warm_frac = min(1.0, step / warmup)
        lr = lr_base * warm_frac * (
            0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, total_steps)))))
        for g in optim.param_groups:
            g["lr"] = lr
        optim.step()
        optim.zero_grad(set_to_none=True)

        dt = time.time() - t0
        times.append(dt)
        losses.append(float(loss.item()))
        if step % log_every == 0 or step == start_step:
            k = min(log_every, len(losses))
            log(f"[SDXL] step {step}/{steps} loss={sum(losses[-k:]) / k:.4f} "
                f"lr={lr:.2e} {dt:.1f}s/step 已用 {(time.time() - t_start) / 60:.1f}min")
        _progress({
            "stage": "train", "step": step, "total": steps,
            "loss": round(float(loss.item()), 5), "lr": float(f"{lr:.3e}"),
            "sec_per_step": round(dt, 2),
            "avg_sec_per_step": round(sum(times) / max(1, len(times)), 2),
            "elapsed_s": round(time.time() - t_start, 1),
            "losses_tail": [round(x, 4) for x in losses[-120:]],
            "device_mem_gb": _device_mem_gb(dev_type),
            **(mem_info()),
        })
        if save_every and step % save_every == 0:
            save(f"step{step}", step)
        if max_seconds and (time.time() - t_start) > max_seconds:
            log("到达时间上限, 停止")
            break

    save("final", step)
    k = min(20, len(losses))
    log(f"完成 {len(losses)} 条 loss 记录, 末段 loss={sum(losses[-k:]) / k:.4f}")
    _emit({"type": "train_done", "step": step, "steps": steps, "family": "sdxl",
           "final_loss": round(sum(losses[-k:]) / k, 4) if losses else None,
           "elapsed_s": round(time.time() - t_start, 1)})
    return 0
