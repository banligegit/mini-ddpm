"""Export the 16x16 conditional CIFAR-10 latent diffusion model, parity fixtures, web figures, and PDF reports."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
from torch import nn


EXPECTED_VAE16_SHA = "0ebb7aa8f6cc862798ecfea6f9bfc88614c73f9f928fc8e32e02b8d6b0fb5b87"
STEPS = 20
DEFAULT_SEED = 46182
DEFAULT_CLASS = 0  # 飞机 (Airplane, held-out seed B) — vivid s=6 sky blowout vs runway recovery
FIXTURE_SEED = 46182
FIXTURE_CLASS = 8  # 船 (Ship, held-out seed B) — ~21.5% saturation parity fixture

MODES = {
    "s6": {
        "label": "标准强引导 s = 6.0",
        "guidance": 6.0,
        "schedule": [6.0] * 20,
        "eta": 1.0,
        "rescale_phi": 0.0,
    },
    "late_2to6": {
        "label": "前弱后强 2(8)→6(12)",
        "guidance": 6.0,
        "schedule": [2.0] * 8 + [6.0] * 12,
        "eta": 1.0,
        "rescale_phi": 0.0,
    },
    "apg_x0": {
        "label": "正交重标定 APG + x̂₀",
        "guidance": 6.0,
        "schedule": [6.0] * 20,
        "eta": 0.0,
        "rescale_phi": 0.5,
    },
    "synergy": {
        "label": "协同组合 2→6 + APG + x̂₀",
        "guidance": 6.0,
        "schedule": [2.0] * 8 + [6.0] * 12,
        "eta": 0.0,
        "rescale_phi": 0.5,
    },
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def imul32(a: int, b: int) -> int:
    p = ((a & 0xFFFFFFFF) * (b & 0xFFFFFFFF)) & 0xFFFFFFFF
    return p - 0x100000000 if p & 0x80000000 else p


def js_compatible_noise(seed: int, length: int = 1024) -> torch.Tensor:
    """Exact IEEE-754 float64 Mulberry32 + Box-Muller matching JS engine.js."""
    state = seed & 0xFFFFFFFF

    def uniform() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t1 = (state ^ (state >> 15)) & 0xFFFFFFFF
        n = imul32(t1, 1 | state) & 0xFFFFFFFF
        t2 = imul32((n ^ (n >> 7)) & 0xFFFFFFFF, 61 | n) & 0xFFFFFFFF
        n = (n ^ ((n + t2) & 0xFFFFFFFF)) & 0xFFFFFFFF
        out = ((n ^ (n >> 14)) & 0xFFFFFFFF)
        return (out + 0.5) / 4294967296.0

    values = np.empty(length, dtype=np.float32)
    for i in range(0, length, 2):
        u1 = uniform()
        u2 = uniform()
        radius = math.sqrt(-2.0 * math.log(u1))
        angle = 2.0 * math.pi * u2
        values[i] = np.float32(radius * math.cos(angle))
        values[i + 1] = np.float32(radius * math.sin(angle))
    return torch.from_numpy(values.reshape(1, 4, 16, 16))


class ExportDenoiser(nn.Module):
    """Thin ONNX wrapper accepting float32 timestep t and int64 class label."""

    def __init__(self, denoiser: nn.Module):
        super().__init__()
        self.denoiser = denoiser

    def forward(self, x: torch.Tensor, t: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        return self.denoiser(x, t, label)


@torch.inference_mode()
def run_ddim_mode(
    predict_pair_fn,
    initial_noise: torch.Tensor,
    target_class: int,
    schedule_ab: torch.Tensor,
    indices: list[int],
    mode_cfg: dict,
) -> torch.Tensor:
    """20-step deterministic DDIM with optional APG orthogonal projection and x0 std rescaling."""
    x = initial_noise.clone().float()
    scales = mode_cfg["schedule"]
    eta = float(mode_cfg["eta"])
    phi = float(mode_cfg["rescale_phi"])

    for t_idx, prev_idx, cur_g in zip(indices, indices[1:] + [-1], scales):
        at = schedule_ab[t_idx]
        sqrt_at = at.sqrt()
        sqrt_1m = (1.0 - at).sqrt()

        eps_u, eps_c = predict_pair_fn(x, t_idx, target_class)
        x0_c = (x - sqrt_1m * eps_c) / sqrt_at
        delta_d = -(sqrt_1m / sqrt_at) * (eps_c - eps_u)
        diff_d = delta_d

        if eta != 1.0:
            norm = x0_c.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-8
            u_hat = x0_c / norm
            proj = (diff_d * u_hat).sum(dim=(1, 2, 3), keepdim=True) * u_hat
            diff_d = eta * proj + (diff_d - proj)

        clean = x0_c + (float(cur_g) - 1.0) * diff_d
        if phi > 0.0:
            # PyTorch .std(dim=(1,2,3)) uses unbiased=True (ddof=1, N-1=1023)
            sc = x0_c.std(dim=(1, 2, 3), keepdim=True)
            sg = clean.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
            clean = phi * (clean * (sc / sg)) + (1.0 - phi) * clean

        eps_eff = (x - sqrt_at * clean) / sqrt_1m
        if prev_idx >= 0:
            ap = schedule_ab[prev_idx]
            x = ap.sqrt() * clean + (1.0 - ap).sqrt() * eps_eff
        else:
            x = clean
    return x


def saturation_pct(rgb_u8: np.ndarray) -> float:
    """Fraction (%) of RGB channels <= 5 or >= 250 in uint8 [0..255]."""
    extreme = (rgb_u8 <= 5) | (rgb_u8 >= 250)
    return float(extreme.mean() * 100.0)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task678",
        type=Path,
        required=True,
        help="Path to task678 project directory",
    )
    parser.add_argument(
        "--site-cifar",
        type=Path,
        default=Path("site/cifar-vae"),
        help="Path to site/cifar-vae directory",
    )
    args = parser.parse_args()
    task_root = args.task678.resolve()
    site_cifar = args.site_cifar.resolve()
    out_dir = site_cifar / "latent-diffusion"
    assets_dir = out_dir / "assets"
    reports_dir = out_dir / "reports"
    fixture_dir = out_dir / "fixture"
    for d in (out_dir, assets_dir, reports_dir, fixture_dir):
        d.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(task_root))
    sys.path.insert(0, str(task_root / "deepdive_cfg_shortcut" / "scripts"))
    from codec import load_decoder
    from model_core import alpha_bars, ddim_indices, load_denoiser
    from run_c4_heldout_seeds_and_c8_models import sample_ddim_clean_universal

    # 1. Verify VAE SHA-256 provenance between task678 and deployed site/cifar-vae
    codec_meta = json.loads((task_root / "cache" / "codec16.json").read_text(encoding="utf-8"))
    site_best = json.loads((site_cifar / "best-results.json").read_text(encoding="utf-8"))
    decoder_onnx_path = site_cifar / "models" / "best-decoder16.onnx"
    if codec_meta["vae_sha256"] != EXPECTED_VAE16_SHA:
        raise ValueError(f"Unexpected codec16 VAE SHA: {codec_meta['vae_sha256']}")
    if site_best["models"]["16"]["checkpoint_sha256"] != EXPECTED_VAE16_SHA:
        raise ValueError("Deployed best-decoder16.onnx does not match task678 codec16 VAE SHA!")
    if not decoder_onnx_path.is_file():
        raise FileNotFoundError(f"Missing decoder ONNX: {decoder_onnx_path}")

    scale = float(codec_meta["scale"])
    if bool(codec_meta["subtract_mean"]):
        raise ValueError("Expected subtract_mean=False in codec16.json")

    # 2. Load 16k conditional 16x16 denoiser and PyTorch decoder
    ckpt_path = task_root / "optimization" / "runs" / "cond" / "ema-16000.pt"
    ckpt_sha = digest(ckpt_path)
    torch.set_num_threads(4)
    model_cl, state = load_denoiser(ckpt_path, device="cpu")
    # Convert to contiguous standard NCHW for clean ONNX export
    from model_core import Denoiser

    model = Denoiser(**state["architecture"]).eval()
    model.load_state_dict(state["ema"])
    if int(state.get("step", 16000)) != 16000:
        raise ValueError(f"Expected step=16000, got {state.get('step')}")

    pt_scaled_decoder = load_decoder(16, "cpu")

    # 3. Export cond-16x16.onnx with dynamic batch axis (supports B=1, B=2, B=8)
    onnx_path = out_dir / "cond-16x16.onnx"
    dummy_x = torch.randn(2, 4, 16, 16, generator=torch.Generator().manual_seed(2026))
    dummy_t = torch.tensor([999.0, 999.0], dtype=torch.float32)
    dummy_y = torch.tensor([10, 6], dtype=torch.int64)
    wrapper = ExportDenoiser(model).eval()
    torch.onnx.export(
        wrapper,
        (dummy_x, dummy_t, dummy_y),
        onnx_path,
        dynamo=False,
        opset_version=17,
        input_names=["x", "t", "label"],
        output_names=["eps"],
        dynamic_axes={
            "x": {0: "batch"},
            "t": {0: "batch"},
            "label": {0: "batch"},
            "eps": {0: "batch"},
        },
    )

    # 4. Verify PyTorch FP32 (including original sample_ddim_clean_universal) vs ONNX Runtime CPU (B=2 & B=8)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    cond_ort = ort.InferenceSession(str(onnx_path), sess_opts, providers=["CPUExecutionProvider"])
    dec_ort = ort.InferenceSession(str(decoder_onnx_path), sess_opts, providers=["CPUExecutionProvider"])

    sched = alpha_bars("cpu")
    idx_list = ddim_indices(STEPS)

    def pt_pair(x_in: torch.Tensor, t_val: int, cls: int):
        t_b = torch.tensor([t_val, t_val], dtype=torch.long)
        y_b = torch.tensor([10, cls], dtype=torch.long)
        out = model(torch.cat((x_in, x_in), dim=0), t_b, y_b).float()
        return out[0:1], out[1:2]

    def ort_pair(x_in: torch.Tensor, t_val: int, cls: int):
        feeds = {
            "x": np.concatenate([x_in.numpy(), x_in.numpy()], axis=0).astype(np.float32),
            "t": np.array([float(t_val), float(t_val)], dtype=np.float32),
            "label": np.array([10, cls], dtype=np.int64),
        }
        out = torch.from_numpy(cond_ort.run(["eps"], feeds)[0])
        return out[0:1], out[1:2]

    def save_f32(name: str, arr: torch.Tensor | np.ndarray) -> None:
        np_arr = arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) else arr
        np_arr.astype("<f4").tofile(fixture_dir / f"{name}.f32")

    errors: dict[str, float] = {}
    fixture_noise = js_compatible_noise(FIXTURE_SEED)
    save_f32("noise", fixture_noise)

    # Single-step denoiser check at t=999
    pt_u0, pt_c0 = pt_pair(fixture_noise, 999, FIXTURE_CLASS)
    ort_u0, ort_c0 = ort_pair(fixture_noise, 999, FIXTURE_CLASS)
    save_f32("step0-eps-uncond", pt_u0)
    save_f32("step0-eps-cond", pt_c0)
    errors["step0_eps_uncond_max"] = float((pt_u0 - ort_u0).abs().max())
    errors["step0_eps_cond_max"] = float((pt_c0 - ort_c0).abs().max())

    # Full 20-step trajectories across all 4 modes: verify against sample_ddim_clean_universal AND ORT
    pt_latents_all = {}
    for mode_key, mcfg in MODES.items():
        ref_latent = sample_ddim_clean_universal(
            model_cl,
            fixture_noise,
            steps=STEPS,
            labels=torch.tensor([FIXTURE_CLASS], dtype=torch.long),
            guidance=mcfg["guidance"],
            guidance_schedule=mcfg["schedule"],
            eta=mcfg["eta"],
            rescale_mode="x0" if mcfg["rescale_phi"] > 0 else "none",
            rescale_phi=mcfg["rescale_phi"],
        ).contiguous()
        pt_latent = run_ddim_mode(pt_pair, fixture_noise, FIXTURE_CLASS, sched, idx_list, mcfg)
        ort_latent = run_ddim_mode(ort_pair, fixture_noise, FIXTURE_CLASS, sched, idx_list, mcfg)

        errors[f"{mode_key}_universal_vs_pt_max"] = float((ref_latent - pt_latent).abs().max())
        errors[f"{mode_key}_latent_ort_max"] = float((ref_latent - ort_latent).abs().max())

        ref_rgb = pt_scaled_decoder(ref_latent)
        ort_z = (ort_latent / scale).numpy().astype(np.float32)
        ort_rgb = torch.from_numpy(dec_ort.run(["rgb"], {"z": ort_z})[0])
        errors[f"{mode_key}_rgb_ort_max"] = float((ref_rgb - ort_rgb).abs().max())

        save_f32(f"{mode_key}-z", ref_latent / scale)
        save_f32(f"{mode_key}-rgb", ref_rgb)
        pt_latents_all[mode_key] = ref_rgb

    # Also test B=8 batched ORT (4 modes x 2 branches simultaneously per step)
    xs_b8 = [fixture_noise.clone() for _ in MODES]
    mode_keys = list(MODES.keys())
    for step_i, (t_idx, prev_idx) in enumerate(zip(idx_list, idx_list[1:] + [-1])):
        at = sched[t_idx]
        sqrt_at = at.sqrt()
        sqrt_1m = (1.0 - at).sqrt()
        batch_x = np.concatenate(
            [np.concatenate([x.numpy(), x.numpy()], axis=0) for x in xs_b8], axis=0
        ).astype(np.float32)
        batch_t = np.full((8,), float(t_idx), dtype=np.float32)
        batch_y = np.array([10, FIXTURE_CLASS] * 4, dtype=np.int64)
        eps_all = torch.from_numpy(cond_ort.run(["eps"], {"x": batch_x, "t": batch_t, "label": batch_y})[0])
        for m_i, m_key in enumerate(mode_keys):
            mcfg = MODES[m_key]
            cur_g = float(mcfg["schedule"][step_i])
            eta = float(mcfg["eta"])
            phi = float(mcfg["rescale_phi"])
            x_cur = xs_b8[m_i]
            eps_u = eps_all[2 * m_i : 2 * m_i + 1]
            eps_c = eps_all[2 * m_i + 1 : 2 * m_i + 2]
            x0_c = (x_cur - sqrt_1m * eps_c) / sqrt_at
            diff_d = -(sqrt_1m / sqrt_at) * (eps_c - eps_u)
            if eta != 1.0:
                norm = x0_c.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-8
                u_hat = x0_c / norm
                proj = (diff_d * u_hat).sum(dim=(1, 2, 3), keepdim=True) * u_hat
                diff_d = eta * proj + (diff_d - proj)
            clean = x0_c + (cur_g - 1.0) * diff_d
            if phi > 0.0:
                sc = x0_c.std(dim=(1, 2, 3), keepdim=True)
                sg = clean.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
                clean = phi * (clean * (sc / sg)) + (1.0 - phi) * clean
            eps_eff = (x_cur - sqrt_at * clean) / sqrt_1m
            if prev_idx >= 0:
                ap = sched[prev_idx]
                xs_b8[m_i] = ap.sqrt() * clean + (1.0 - ap).sqrt() * eps_eff
            else:
                xs_b8[m_i] = clean

    for m_i, m_key in enumerate(mode_keys):
        ort_z8 = (xs_b8[m_i] / scale).numpy().astype(np.float32)
        ort_rgb8 = torch.from_numpy(dec_ort.run(["rgb"], {"z": ort_z8})[0])
        errors[f"{m_key}_rgb_ort_b8_max"] = float((pt_latents_all[m_key] - ort_rgb8).abs().max())

    if max(errors.values()) > 3e-4:
        raise RuntimeError(f"ONNX / PyTorch FP32 parity error exceeded 3e-4: {errors}")

    # 5. Pre-render default preview PNGs (DEFAULT_SEED=46182, DEFAULT_CLASS=0 Airplane) + record exact saturation %
    default_noise = js_compatible_noise(DEFAULT_SEED)
    default_previews = {}
    for mode_key, mcfg in MODES.items():
        lat = run_ddim_mode(pt_pair, default_noise, DEFAULT_CLASS, sched, idx_list, mcfg)
        rgb = pt_scaled_decoder(lat)[0]  # [3, 32, 32] in [0, 1]
        rgb_u8 = (rgb.clamp(0.0, 1.0) * 255.0).round().byte().permute(1, 2, 0).numpy()
        png_name = f"preview-{mode_key}.png"
        Image.fromarray(rgb_u8).save(assets_dir / png_name, optimize=True)
        default_previews[mode_key] = {
            "image": f"./assets/{png_name}",
            "saturation_pct": round(saturation_pct(rgb_u8), 2),
        }

    # 6. Copy curated experimental figures & 4 PDF reports with clean ASCII URLs
    figure_copies = {
        "enhancements/figures/task6-quality-ext.png": "task6-quality-ext.png",
        "reports/figures/task6-unfiltered-12.png": "task6-unfiltered-12.png",
        "enhancements/figures/task7-quality-ext.png": "task7-quality-ext.png",
        "enhancements/figures/task7-beta-tradeoff.png": "task7-beta-tradeoff.png",
        "optimization/conditional/results/confirm/selected-switch.png": "task8-class-switch.png",
        "enhancements/figures/task8-failures-6.png": "task8-failures-6.png",
        "deepdive_cfg_shortcut/figures/fig1_v4_anomaly_color_evaluators.png": "ext-fig1-anomaly-evaluators.png",
        "deepdive_cfg_shortcut/figures/fig2_v4_cas_scissors_and_scan.png": "ext-fig2-cas-scissors-scan.png",
        "deepdive_cfg_shortcut/figures/fig3_v4_heldout_visual_grid.png": "ext-fig3-heldout-grid.png",
    }
    for rel_src, dst_name in figure_copies.items():
        src_p = task_root / rel_src
        if not src_p.is_file():
            raise FileNotFoundError(f"Missing figure: {src_p}")
        shutil.copy2(src_p, assets_dir / dst_name)

    pdf_copies = {
        "题目 6 实验报告：像素空间扩散与潜空间扩散对比（配图版）.pdf": "task6-pixel-vs-latent.pdf",
        "题目 7 实验报告：16×16 与 8×8 潜空间对比（配图版）.pdf": "task7-latent-16-vs-8.pdf",
        "题目 8 实验报告：CIFAR-10 类别条件生成与 CFG 分析（配图版）.pdf": "task8-conditional-cfg.pdf",
        "题目 8 拓展实验报告：强 CFG 评估反常的捷径拆解与去过曝采样探索（配图版）.pdf": "task8-ext-cfg-shortcut.pdf",
    }
    pdf_manifest = {}
    for src_pdf_name, dst_pdf_name in pdf_copies.items():
        src_p = task_root / "output" / "pdf" / src_pdf_name
        if not src_p.is_file():
            raise FileNotFoundError(f"Missing PDF report: {src_p}")
        dst_p = reports_dir / dst_pdf_name
        shutil.copy2(src_p, dst_p)
        pdf_manifest[dst_pdf_name] = {
            "source_title": src_pdf_name,
            "bytes": dst_p.stat().st_size,
            "sha256": digest(dst_p),
        }

    # 7. Write config.json for browser ONNX Runtime Web engine
    alpha_bar_at_steps = [float(sched[idx].item()) for idx in idx_list]
    config = {
        "model_name": "mini-ddpm-cifar-cond-latent16",
        "ema_update": 16000,
        "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_sha256": ckpt_sha,
        "onnx_path": "cond-16x16.onnx",
        "onnx_sha256": digest(onnx_path),
        "onnx_bytes": onnx_path.stat().st_size,
        "decoder_path": "../models/best-decoder16.onnx",
        "decoder_checkpoint_sha256": EXPECTED_VAE16_SHA,
        "decoder_onnx_sha256": digest(decoder_onnx_path),
        "latent_scale": scale,
        "steps": STEPS,
        "null_label": 10,
        "ddim_indices": idx_list,
        "alpha_bar": alpha_bar_at_steps,
        "classes": ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车"],
        "default_seed": DEFAULT_SEED,
        "default_class": DEFAULT_CLASS,
        "default_previews": default_previews,
        "fixture_seed": FIXTURE_SEED,
        "fixture_class": FIXTURE_CLASS,
        "modes": MODES,
        "input_shape": [1, 4, 16, 16],
        "dynamic_batch": True,
        "python_fp32_ort_max_abs": errors,
        "reports": pdf_manifest,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"onnx_bytes": config["onnx_bytes"], "max_error": max(errors.values()), "errors": errors, "default_previews": default_previews}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
