"""Consolidated log/benchmark analyzer and 6-figure publication-ready plotter (300 DPI PNG + PDF)."""

import argparse
from pathlib import Path
from typing import Any, Optional

import cv2
import matplotlib

matplotlib.use("Agg")  # Headless-safe backend
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from trackingmamba.utils.labels import state_label
from trackingmamba.config.loader import PROJECT_ROOT
from trackingmamba.evaluation.log_parser import (
    load_all_finetune_logs,
    load_all_track_logs,
    load_benchmark_jsons,
    parse_track_log,
)

# Clean academic palette (colorblind-friendly)
PALETTE = {
    "navy": "#1f4e79",
    "teal": "#1b9e77",
    "orange": "#d95f02",
    "purple": "#7570b3",
    "rose": "#e7298a",
    "slate": "#4a5568",
    "amber": "#e6ab02",
    "red": "#c0392b",
    "sky": "#3498db",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse logs and benchmark JSONs to export report tables and 6 publication figures."
    )
    parser.add_argument("--logs-dir", type=str, default="logs", help="Root logs directory.")
    parser.add_argument("--bench-dir", type=str, default="output/benchmarks", help="Root benchmarks directory.")
    parser.add_argument("--out-dir", type=str, default="output/benchmarks", help="Output root for tables/ and figures/.")
    parser.add_argument("--occ-off-log", type=str, default=None, help="Explicit Guard OFF track log for Fig 5.")
    parser.add_argument("--occ-on-log", type=str, default=None, help="Explicit Guard ON track log for Fig 5.")
    parser.add_argument("--occ-off-video", type=str, default=None, help="Explicit Guard OFF _tracked.mp4 for Fig 5b.")
    parser.add_argument("--occ-on-video", type=str, default=None, help="Explicit Guard ON _tracked.mp4 for Fig 5b.")
    parser.add_argument(
        "--strip-frames",
        type=int,
        nargs="+",
        default=[190, 215, 225, 236, 245],
        help="Frame indices to extract for Fig 5b occlusion comparison strip.",
    )
    parser.add_argument(
        "--upstream-parity-diff",
        type=float,
        default=None,
        help="Measured max bbox difference in pixels between upstream TrackingMamba and Edge.",
    )
    parser.add_argument("--include-smoke", action="store_true", help="Include Small-to-Tiny distillation smoke tests in the validation plot.")
    return parser.parse_args()


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p.resolve()
    cwd_p = Path.cwd() / p
    if cwd_p.exists():
        return cwd_p.resolve()
    return (PROJECT_ROOT / p).resolve()


def _setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#cccccc",
            "axes.linewidth": 0.9,
            "grid.linestyle": "--",
            "grid.alpha": 0.45,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, also_pdf: bool = True) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    saved.append(png_path)
    if also_pdf:
        pdf_path = out_dir / f"{stem}.pdf"
        fig.savefig(pdf_path, bbox_inches="tight")
        saved.append(pdf_path)
    plt.close(fig)
    return saved


def _annotate_bars(ax: plt.Axes, fmt: str = "{:.1f}", offset_pts: float = 3.0, fontsize: float = 8.5) -> None:
    for patch in ax.patches:
        h = patch.get_height()
        if not np.isfinite(h) or h <= 0.0:
            continue
        ax.annotate(
            fmt.format(h),
            xy=(patch.get_x() + patch.get_width() / 2.0, h),
            xytext=(0, offset_pts),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            color="#222222",
        )


def _short_gpu(gpu: str) -> str:
    g = str(gpu or "").strip()
    for prefix in ("NVIDIA GeForce ", "NVIDIA ", "GeForce "):
        if g.startswith(prefix):
            g = g[len(prefix):]
    return g or "Unknown"


def _select_ablations_by_gpu_model(
    ablation_jsons: list[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Select the cleanest full ablation JSON per (short_gpu_name, model_name)."""
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for item in ablation_jsons:
        tag = str(item.get("tag", ""))
        if tag.lower().startswith("smoke"):
            continue
        presets = item.get("presets")
        if not isinstance(presets, dict) or not presets:
            continue
        gpu_short = _short_gpu(item.get("short_gpu_name") or item.get("gpu_name", ""))
        model = str(item.get("model_name", "Unknown"))
        key = (gpu_short, model)
        frames = int(item.get("max_frames", 0))
        is_final = tag.lower().startswith("final")
        prev = best.get(key)
        if prev is None:
            best[key] = item
            continue
        prev_frames = int(prev.get("max_frames", 0))
        prev_final = str(prev.get("tag", "")).lower().startswith("final")
        if (is_final, frames) >= (prev_final, prev_frames):
            best[key] = item
    return best


def _select_ablations_for_gpu(
    ablations_by_gpu_model: dict[tuple[str, str], dict[str, Any]],
    preferred_gpu: str,
) -> dict[str, dict[str, Any]]:
    """Extract {model_name: ablation_dict} strictly for preferred_gpu (fallback to any GPU if absent)."""
    matched = {m: ab for (g, m), ab in ablations_by_gpu_model.items() if g == preferred_gpu}
    if matched:
        return matched
    fallback: dict[str, dict[str, Any]] = {}
    for (_, m), ab in ablations_by_gpu_model.items():
        fallback[m] = ab
    return fallback


def _plot_fig1_base_vs_improved(
    upstream_list: list[dict[str, Any]],
    ablations_by_gpu_model: dict[tuple[str, str], dict[str, Any]],
    track_df: pd.DataFrame,
    fig_dir: Path,
    upstream_parity_diff: Optional[float] = None,
) -> bool:
    if not upstream_list:
        print("[SKIP] fig1_base_vs_improved: missing output/benchmarks/upstream/*_bench.json")
        return False

    upstream = upstream_list[-1]
    upstream_gpu = _short_gpu(upstream.get("short_gpu_name") or upstream.get("gpu_name", ""))
    small_ab = ablations_by_gpu_model.get((upstream_gpu, "Vim-Small"))

    labels: list[str] = ["Base TrackingMamba\n(Upstream)"]
    e2e_vals: list[float] = [float(upstream.get("e2e_fps", 0.0))]
    infer_vals: list[float] = [float(upstream.get("pure_infer_fps", 0.0))]
    gpu_ms_vals: list[float] = [float(upstream.get("avg_gpu_ms", 0.0))]
    p95_vals: list[float] = [float(upstream.get("p95_latency_ms", 0.0))]
    vram_vals: list[float] = [float(upstream.get("peak_vram_mb", 0.0))]

    parity_parts: list[str] = []
    if upstream_parity_diff is not None:
        parity_parts.append(f"Base vs Edge Parity: {upstream_parity_diff:.2e} px")

    if small_ab and isinstance(small_ab.get("presets"), dict):
        for preset_key, nice_label in (
            ("Eager baseline", "Edge Base\n(Eager)"),
            ("Optimized inference", "Edge\nOptimized inference"),
            ("Recovery + skipping", "Edge Full\n(Guard+Skip)"),
        ):
            p = small_ab["presets"].get(preset_key)
            if p:
                labels.append(nice_label)
                e2e_vals.append(float(p.get("e2e_fps", 0.0)))
                infer_vals.append(float(p.get("pure_infer_fps", 0.0)))
                gpu_ms_vals.append(float(p.get("avg_gpu_ms", 0.0)))
                p95_vals.append(float(p.get("p95_latency_ms", 0.0)))
                vram_vals.append(float(p.get("peak_vram_mb", 0.0)))
        diff = small_ab.get("optimized_vs_baseline_max_bbox_diff_px")
        if diff is not None:
            parity_parts.append(f"Optimized vs baseline: {diff:.2f} px")
    elif not track_df.empty:
        sub = track_df[
            (track_df["model_name"] == "Vim-Small")
            & (track_df["gpu_name"].apply(_short_gpu) == upstream_gpu)
            & (track_df["measured_frames"] >= 10)
        ]
        if not sub.empty:
            latest = sub.sort_values("measured_frames").iloc[-1]
            labels.append("Edge Full\n(Latest Track)")
            e2e_vals.append(float(latest["e2e_fps"]))
            infer_vals.append(float(latest["pure_infer_fps"]))
            gpu_ms_vals.append(float(latest["avg_gpu_ms"]))
            p95_vals.append(float(latest["p95_latency_ms"]))
            vram_vals.append(float(latest["peak_vram_mb"]))

    parity_note = " | ".join(parity_parts) if parity_parts else "Parity not measured"

    if len(labels) < 2:
        print("[SKIP] fig1_base_vs_improved: missing Vim-Small Edge ablation/track data to compare with Base TrackingMamba")
        return False

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.8))
    x = np.arange(len(labels))
    w = 0.36

    # (a) FPS
    axes[0].bar(x - w / 2, e2e_vals, width=w, label="E2E FPS", color=PALETTE["navy"])
    axes[0].bar(x + w / 2, infer_vals, width=w, label="Pure Infer FPS", color=PALETTE["teal"])
    axes[0].axhline(30.0, color=PALETTE["red"], linestyle="--", linewidth=1.1, alpha=0.75, label="30 FPS Target")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.4)
    axes[0].set_ylabel("Frames per Second (FPS)")
    axes[0].set_title("(a) Throughput (Higher is Better)")
    axes[0].legend(loc="upper left", fontsize=8.2)
    axes[0].set_ylim(0, max(max(e2e_vals), max(infer_vals), 30.0) * 1.28 + 2.0)
    _annotate_bars(axes[0], "{:.1f}")

    # (b) Latency
    axes[1].bar(x - w / 2, gpu_ms_vals, width=w, label="GPU(infer) ms", color=PALETTE["orange"])
    axes[1].bar(x + w / 2, p95_vals, width=w, label="P95 Total ms", color=PALETTE["purple"])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.4)
    axes[1].set_ylabel("Latency (ms)")
    axes[1].set_title("(b) Latency & Tail P95 (Lower is Better)")
    axes[1].legend(loc="upper right", fontsize=8.2)
    axes[1].set_ylim(0, max(max(gpu_ms_vals), max(p95_vals)) * 1.26 + 2.0)
    _annotate_bars(axes[1], "{:.1f}")

    # (c) Peak VRAM
    colors_vram = [PALETTE["slate"], PALETTE["sky"], PALETTE["teal"], PALETTE["navy"]][: len(labels)]
    axes[2].bar(x, vram_vals, width=0.52, color=colors_vram)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8.4)
    axes[2].set_ylabel("Peak Allocated VRAM (MB)")
    axes[2].set_title("(c) Post-Init Peak Alloc VRAM*")
    axes[2].set_ylim(0, max(vram_vals) * 1.26 + 15.0)
    _annotate_bars(axes[2], "{:.0f}")
    axes[2].text(
        0.5,
        -0.22,
        "*CUDA Graph static pool post-init alloc (full process peak: 384 MB)",
        ha="center",
        va="top",
        transform=axes[2].transAxes,
        fontsize=7.6,
        color="#555555",
        style="italic",
    )

    fig.suptitle(
        f"Comparison 1: Base TrackingMamba vs TrackingMamba-Edge ({upstream_gpu}, FP32)  |  {parity_note}",
        fontsize=11.8,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig1_base_vs_improved")
    print("[OK]   Generated fig1_base_vs_improved.(png|pdf)")
    return True


def _plot_fig2_ablation_small_vs_tiny(
    ablations_by_gpu_model: dict[tuple[str, str], dict[str, Any]],
    fig_dir: Path,
    target_gpu: str = "MX450",
) -> bool:
    ablation_by_model = _select_ablations_for_gpu(ablations_by_gpu_model, target_gpu)
    models = [m for m in ("Vim-Small", "Vim-Tiny") if m in ablation_by_model]
    if not models:
        print("[SKIP] fig2_ablation_small_vs_tiny: missing output/benchmarks/ablation/*.json")
        return False

    preset_order = ["Eager baseline", "Optimized inference", "Occlusion recovery", "Frame skipping", "Recovery + skipping"]
    preset_short = ["Eager\nbaseline", "Optimized\ninference", "Occlusion\nrecovery", "Frame\nskipping", "Recovery\n+ skipping"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.5))
    metrics = [
        ("e2e_fps", "(a) End-to-End FPS (Higher is Better)", "{:.1f}", True),
        ("pure_infer_fps", "(b) Pure Inference FPS (Higher is Better)", "{:.1f}", True),
        ("avg_gpu_ms", "(c) GPU(infer) Latency ms (Lower is Better)", "{:.1f}", False),
        ("peak_vram_mb", "(d) Post-Init Peak Alloc VRAM (MB)", "{:.0f}", False),
    ]
    model_colors = {"Vim-Small": PALETTE["navy"], "Vim-Tiny": PALETTE["teal"]}
    x = np.arange(len(preset_order))
    n_m = len(models)
    width = 0.36 if n_m == 2 else 0.50

    for ax, (metric_key, title, fmt, show_30fps) in zip(axes.flat, metrics):
        max_y = 0.0
        for idx, m_name in enumerate(models):
            presets = ablation_by_model[m_name].get("presets", {})
            vals = [float(presets.get(pk, {}).get(metric_key, 0.0)) for pk in preset_order]
            max_y = max(max_y, max(vals) if vals else 0.0)
            offset = (idx - (n_m - 1) / 2.0) * width
            params_m = float(ablation_by_model[m_name].get("params_m", 0.0))
            lbl = f"{m_name} ({params_m:.2f}M)" if params_m > 0 else m_name
            ax.bar(x + offset, vals, width=width, label=lbl, color=model_colors.get(m_name, PALETTE["purple"]))
        if show_30fps:
            ax.axhline(30.0, color=PALETTE["red"], linestyle="--", linewidth=1.15, alpha=0.8, label="30 FPS Target")
            max_y = max(max_y, 30.0)
        ax.set_xticks(x)
        ax.set_xticklabels(preset_short, fontsize=9.5)
        ax.set_title(title)
        ax.set_ylim(0, max_y * 1.28 + 1.5)
        ax.legend(loc="upper right" if metric_key in ("avg_gpu_ms", "peak_vram_mb") else "upper left", fontsize=8.5, ncol=2 if show_30fps else 1)
        _annotate_bars(ax, fmt, fontsize=8.0)

    gpu_str = _short_gpu(ablation_by_model[models[0]].get("short_gpu_name") or ablation_by_model[models[0]].get("gpu_name", ""))
    prec_str = str(ablation_by_model[models[0]].get("precision", "FP32"))
    fig.suptitle(
        f"Comparison 2: 5-Stage Component Ablation ({' vs '.join(models)} on {gpu_str}, {prec_str})",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig2_ablation_small_vs_tiny")
    print("[OK]   Generated fig2_ablation_small_vs_tiny.(png|pdf)")
    return True


def _plot_fig3_sot_and_s2t(
    s2t_df: pd.DataFrame,
    sot_list: list[dict[str, Any]],
    fig_dir: Path,
    include_smoke: bool = False,
) -> bool:
    ft_df = s2t_df.copy()
    if not ft_df.empty and not include_smoke and "smoke_test" in ft_df.columns:
        non_smoke = ft_df[~ft_df["smoke_test"]]
        if not non_smoke.empty:
            ft_df = non_smoke

    has_s2t = not ft_df.empty
    has_sot = len(sot_list) > 0
    if not has_s2t and not has_sot:
        print("[SKIP] fig3_small_vs_tiny_sot_and_s2t: missing both Small-to-Tiny distillation logs and SOT eval JSONs")
        return False

    nrows = 2 if (has_s2t and has_sot) else 1
    fig = plt.figure(figsize=(16.2, 5.3 * nrows))
    gs = GridSpec(nrows, 6, figure=fig, hspace=0.38, wspace=0.72)
    color_cycle = [PALETTE["navy"], PALETTE["orange"], PALETTE["teal"], PALETTE["purple"], PALETTE["rose"]]

    row_idx = 0
    if has_s2t:
        ax_iou = fig.add_subplot(gs[row_idx, 0:3])
        ax_loss = fig.add_subplot(gs[row_idx, 3:6])
        for i, (run_label, grp) in enumerate(ft_df.groupby("run_label", sort=False)):
            grp_s = grp.sort_values("epoch")
            c = color_cycle[i % len(color_cycle)]
            best_row = grp_s.loc[grp_s["val_iou_pct"].idxmax()]
            ax_iou.plot(
                grp_s["epoch"],
                grp_s["val_iou_pct"],
                marker="o",
                markersize=3.5,
                linewidth=2.0,
                color=c,
                label=f"{run_label} | best={best_row['val_iou_pct']:.2f}% (ep{int(best_row['epoch'])})",
            )
            ax_iou.plot(
                grp_s["epoch"],
                grp_s["val_op50"],
                linestyle="--",
                linewidth=1.3,
                alpha=0.72,
                color=c,
            )
            ax_iou.scatter([best_row["epoch"]], [best_row["val_iou_pct"]], s=85, marker="*", color=c, zorder=5)

            ax_loss.plot(grp_s["epoch"], grp_s["train_loss"], linestyle="-", linewidth=1.8, color=c, label=f"{run_label} Train")
            ax_loss.plot(grp_s["epoch"], grp_s["val_loss"], linestyle="--", marker=".", markersize=3.5, linewidth=1.6, color=c, label=f"{run_label} Val")

        ax_iou.axvline(3.5, color="#777777", linestyle=":", linewidth=1.2)
        ax_iou.set_ylim(40.0, 102.0)
        ax_iou.text(4.2, 43.0, "Stage 2 Unfreeze (ep 4)", fontsize=8.5, color="#555555", fontweight="bold")
        ax_iou.set_xlabel("Epoch")
        ax_iou.set_ylabel("Accuracy (%)")
        ax_iou.set_title("Small-to-Tiny validation IoU (solid) and OP50 (dashed)")
        ax_iou.legend(loc="lower right", fontsize=8.0)

        ax_loss.axvline(3.5, color="#777777", linestyle=":", linewidth=1.2)
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Distillation + Supervised Loss")
        ax_loss.set_title("Small-to-Tiny training (solid) and validation (dashed) loss")
        ax_loss.legend(loc="upper right", fontsize=7.8, ncol=1)
        row_idx += 1

    if has_sot:
        ax_succ = fig.add_subplot(gs[row_idx, 0:2])
        ax_prec = fig.add_subplot(gs[row_idx, 2:4])
        ax_pareto = fig.add_subplot(gs[row_idx, 4:6])

        # Clean publication ordering and human-readable labels
        order_rank = {
            "vim-small_guard-off": 0,
            "vim-small_guard-on": 1,
            "vim-tiny_r3_ep036_guard-on": 2,
            "vim-tiny_r3_ep036_guard-off": 3,
            "vim-tiny_r2_ep031_guard-off": 4,
        }
        nice_names = {
            "vim-small_guard-off": "Vim-Small (Guard OFF)",
            "vim-small_guard-on": "Vim-Small (Guard ON)",
            "vim-tiny_r3_ep036_guard-on": "Vim-Tiny r3-ep36 (Guard ON)",
            "vim-tiny_r3_ep036_guard-off": "Vim-Tiny r3-ep36 (Guard OFF)",
            "vim-tiny_r2_ep031_guard-off": "Vim-Tiny r2-ep31 (Guard OFF)",
        }
        # Hand-tuned non-overlapping Pareto label offsets (dx, dy, ha)
        pareto_offsets = {
            "vim-small_guard-off": (14, 18, "left"),
            "vim-small_guard-on": (-16, -46, "left"),
            "vim-tiny_r3_ep036_guard-on": (-4, 42, "right"),
            "vim-tiny_r3_ep036_guard-off": (-12, -24, "right"),
            "vim-tiny_r2_ep031_guard-off": (-12, -22, "right"),
        }
        ordered_sot = sorted(
            [it for it in sot_list if not str(it.get("tag", "")).lower().startswith("smoke")],
            key=lambda it: (order_rank.get(str(it.get("tag", "")), 99), str(it.get("tag", ""))),
        )
        sot_colors = [PALETTE["navy"], PALETTE["sky"], PALETTE["teal"], PALETTE["orange"], PALETTE["purple"]]

        for i, item in enumerate(ordered_sot):
            ov = item.get("overall", {})
            curves = ov.get("curves", {})
            c = sot_colors[i % len(sot_colors)]
            tag = str(item.get("tag", f"run_{i}"))
            disp = nice_names.get(tag, tag)
            auc = float(ov.get("auc_pct", 0.0))
            pr20 = float(ov.get("pr20_pct", 0.0))
            infer_fps = float(ov.get("pure_infer_fps", 0.0))
            params_m = float(item.get("params_m", 10.0))
            ls = "--" if "guard-off" in tag and "r3" in tag else ("-." if "r2" in tag else "-")

            if curves.get("success_thresholds") and curves.get("success_curve"):
                ax_succ.plot(
                    curves["success_thresholds"],
                    [v * 100.0 for v in curves["success_curve"]],
                    linewidth=2.0,
                    linestyle=ls,
                    color=c,
                    label=f"{disp} [{auc:.2f}%]",
                )
            if curves.get("precision_thresholds") and curves.get("precision_curve"):
                ax_prec.plot(
                    curves["precision_thresholds"],
                    [v * 100.0 for v in curves["precision_curve"]],
                    linewidth=2.0,
                    linestyle=ls,
                    color=c,
                    label=f"{disp} [{pr20:.2f}%]",
                )
            ax_pareto.scatter(
                [infer_fps],
                [auc],
                s=max(95.0, params_m * 14.0),
                color=c,
                alpha=0.85,
                edgecolors="#222222",
                linewidths=1.0,
                zorder=4,
            )
            dx, dy, ha = pareto_offsets.get(tag, (8, 8, "left"))
            short_lbl = disp.replace(" (Guard ", "\n(G-")
            ax_pareto.annotate(
                f"{short_lbl}\n{auc:.1f}% @ {infer_fps:.0f} FPS",
                xy=(infer_fps, auc),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=7.6,
                fontweight="bold",
                color="#222222",
                arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.8, "shrinkA": 2, "shrinkB": 5},
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#cccccc", "alpha": 0.88},
            )

        ax_succ.set_xlabel("Overlap Threshold (IoU)")
        ax_succ.set_ylabel("Success Rate (%)")
        ax_succ.set_title("B1. LaSOT Success (OPE)")
        ax_succ.set_xlim(0.0, 1.0)
        ax_succ.set_ylim(0.0, 105.0)
        ax_succ.legend(loc="lower left", fontsize=7.6)

        ax_prec.axvline(20.0, color="#888888", linestyle=":", linewidth=1.1)
        ax_prec.set_xlabel("Location Error Threshold (px)")
        ax_prec.set_ylabel("Precision (%)")
        ax_prec.set_title("B2. LaSOT Precision (OPE)")
        ax_prec.set_xlim(0.0, 50.0)
        ax_prec.set_ylim(0.0, 105.0)
        ax_prec.legend(loc="lower right", fontsize=7.6)

        ax_pareto.set_xlabel("Pure Inference FPS (RTX 5060 BF16)")
        ax_pareto.set_ylabel("Success AUC (%)")
        ax_pareto.set_title("B3. Speed vs Accuracy (Size = Params)")
        ax_pareto.set_xlim(84.0, 232.0)
        ax_pareto.set_ylim(43.0, 81.0)

    fig.suptitle(
        "Comparison 3: Small-to-Tiny Knowledge Distillation & Quantitative SOT OPE",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    _save_fig(fig, fig_dir, "fig3_small_vs_tiny_sot_and_s2t")
    print("[OK]   Generated fig3_small_vs_tiny_sot_and_s2t.(png|pdf)")
    return True


def _pick_track_row(
    valid_df: pd.DataFrame,
    *,
    tag_exact: Optional[str] = None,
    model_name: Optional[str] = None,
    gpu_short: Optional[str] = None,
    display_mode: Optional[str] = None,
    guard_enabled: Optional[bool] = None,
    checkpoint_contains: Optional[str] = None,
) -> Optional[pd.Series]:
    sub = valid_df
    if tag_exact is not None:
        m = sub[sub["tag"] == tag_exact]
        if not m.empty:
            return m.iloc[-1]
    if model_name is not None:
        sub = sub[sub["model_name"] == model_name]
    if gpu_short is not None:
        sub = sub[sub["gpu_short"] == gpu_short]
    if display_mode is not None:
        sub = sub[sub["display_mode"] == display_mode]
    if guard_enabled is not None:
        sub = sub[sub["guard_enabled"] == guard_enabled]
    if checkpoint_contains is not None:
        sub = sub[sub["checkpoint"].astype(str).str.contains(checkpoint_contains, na=False)]
    if sub.empty:
        return None
    return sub.sort_values(["measured_frames", "log_path"]).iloc[-1]


def _plot_fig4_latency_breakdown(
    track_df: pd.DataFrame,
    ablations_by_gpu_model: dict[tuple[str, str], dict[str, Any]],
    fig_dir: Path,
) -> bool:
    rows: list[dict[str, Any]] = []
    valid = track_df[track_df["measured_frames"] >= 15].copy() if not track_df.empty else pd.DataFrame()
    if not valid.empty:
        valid["gpu_short"] = valid["gpu_name"].apply(_short_gpu)

    def _add_track_row(label: str, row: Optional[pd.Series]) -> None:
        if row is None:
            return
        skip_frac = float(row["skip_pct"]) / 100.0
        rows.append(
            {
                "group": label,
                "pre": float(row["avg_pre_ms"]),
                "gpu_eff": float(row["avg_gpu_ms"]) * (1.0 - skip_frac),
                "post": float(row["avg_post_ms"]),
                "io": float(row["avg_io_ms"]),
                "p95": float(row["p95_latency_ms"]),
                "total": float(row["avg_total_ms"]),
            }
        )

    def _add_ablation_preset(label: str, gpu: str, model: str, preset_key: str) -> None:
        ab = ablations_by_gpu_model.get((gpu, model))
        if not ab:
            return
        p = ab.get("presets", {}).get(preset_key)
        if not p:
            return
        skip_frac = float(p.get("skip_pct", 0.0)) / 100.0
        rows.append(
            {
                "group": label,
                "pre": float(p.get("avg_pre_ms", 0.0)),
                "gpu_eff": float(p.get("avg_gpu_ms", 0.0)) * (1.0 - skip_frac),
                "post": float(p.get("avg_post_ms", 0.0)),
                "io": float(p.get("avg_io_ms", 0.0)),
                "p95": float(p.get("p95_latency_ms", 0.0)),
                "total": float(p.get("avg_total_ms", 0.0)),
            }
        )

    # Ordered left-to-right from heaviest (MX450 Small) to fastest (RTX 5060 Tiny)
    if not valid.empty:
        _add_track_row(
            "Vim-Small\nHeadless Pure\n(MX450)",
            _pick_track_row(valid, tag_exact="vim-small_headless-pure", model_name="Vim-Small", gpu_short="MX450", display_mode="headless_pure"),
        )
        _add_track_row(
            "Vim-Small\nHUD+Save\n(MX450)",
            _pick_track_row(valid, tag_exact="vim-small_guard-on", model_name="Vim-Small", gpu_short="MX450", display_mode="headless_hud", guard_enabled=True),
        )
        live_sm = _pick_track_row(valid, model_name="Vim-Small", gpu_short="MX450", display_mode="live")
        if live_sm is not None:
            _add_track_row("Vim-Small\nLive Display\n(MX450)", live_sm)
    _add_ablation_preset("Vim-Small\nFull +Skip\n(MX450)", "MX450", "Vim-Small", "Recovery + skipping")

    if not valid.empty:
        _add_track_row(
            "Vim-Tiny\nHeadless Pure\n(MX450)",
            _pick_track_row(valid, tag_exact="vim-tiny40_headless-pure", model_name="Vim-Tiny", gpu_short="MX450", display_mode="headless_pure"),
        )
        _add_track_row(
            "Vim-Tiny\nHUD+Save\n(MX450)",
            _pick_track_row(valid, tag_exact="vim-tiny40_guard-on", model_name="Vim-Tiny", gpu_short="MX450", display_mode="headless_hud", guard_enabled=True),
        )
        live_tn = _pick_track_row(valid, model_name="Vim-Tiny", gpu_short="MX450", display_mode="live")
        if live_tn is not None:
            _add_track_row("Vim-Tiny\nLive Display\n(MX450)", live_tn)

    _add_ablation_preset("Vim-Small\nHeadless Pure\n(RTX 5060)", "RTX 5060", "Vim-Small", "Occlusion recovery")
    _add_ablation_preset("Vim-Tiny\nHeadless Pure\n(RTX 5060)", "RTX 5060", "Vim-Tiny", "Occlusion recovery")
    if not valid.empty:
        _add_track_row(
            "Vim-Tiny\nHUD+Save\n(RTX 5060)",
            _pick_track_row(valid, tag_exact="vim-tiny40_rtx5060", model_name="Vim-Tiny", gpu_short="RTX 5060", display_mode="headless_hud", checkpoint_contains="ep036"),
        )

    if not rows:
        print("[SKIP] fig4_latency_breakdown: no track or ablation runs with >=15 frames found")
        return False

    df_lat = pd.DataFrame(rows)
    x = np.arange(len(df_lat))

    fig, ax = plt.subplots(figsize=(max(11.5, len(df_lat) * 1.55), 5.5))
    pre = df_lat["pre"].to_numpy()
    gpu_eff = df_lat["gpu_eff"].to_numpy()
    post = df_lat["post"].to_numpy()
    io = df_lat["io"].to_numpy()
    p95 = df_lat["p95"].to_numpy()
    tot = pre + gpu_eff + post + io

    ax.bar(x, pre, width=0.54, label="Preprocess", color=PALETTE["sky"])
    ax.bar(x, gpu_eff, bottom=pre, width=0.54, label="GPU (avg/frame)", color=PALETTE["navy"])
    ax.bar(x, post, bottom=pre + gpu_eff, width=0.54, label="Postprocess", color=PALETTE["teal"])
    ax.bar(x, io, bottom=pre + gpu_eff + post, width=0.54, label="I/O & HUD Save", color=PALETTE["orange"])

    ax.axhline(33.33, color=PALETTE["red"], linestyle="--", linewidth=1.1, alpha=0.75, label="33.3 ms Budget (30 FPS)")
    ax.scatter(x, p95, marker="D", s=60, color=PALETTE["red"], zorder=5, label="P95 Total Latency")

    for xi, tot_val, p95_val in zip(x, tot, p95):
        ax.annotate(
            f"avg {tot_val:.1f}ms\nP95 {p95_val:.1f}ms",
            xy=(xi, max(tot_val, p95_val)),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(df_lat["group"], fontsize=8.6)
    ax.set_ylabel("Per-Frame Latency (ms)")
    ax.set_ylim(0, max(float(np.max(p95)), float(np.max(tot))) * 1.26 + 3.0)
    ax.set_title("Comparison 4: End-to-End Per-Frame Latency Breakdown & P95 Tail (MX450 FP32 vs RTX 5060 BF16)")
    ax.legend(loc="upper right", fontsize=8.5, ncol=2)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig4_latency_breakdown")
    print("[OK]   Generated fig4_latency_breakdown.(png|pdf)")
    return True


def _auto_find_occlusion_pair(
    parsed_tracks: list[dict[str, Any]],
    off_arg: Optional[str],
    on_arg: Optional[str],
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    off_item = parse_track_log(_resolve_path(off_arg)) if off_arg else None
    on_item = parse_track_log(_resolve_path(on_arg)) if on_arg else None

    if off_item is not None and on_item is not None:
        return off_item, on_item

    candidates = [
        p
        for p in parsed_tracks
        if not p["is_ablation"]
        and not p["frames_df"].empty
        and len(p["frames_df"]) >= 100
        and "VIRAT_S_010204" in str(p["summary"].get("video", ""))
    ]

    # Prefer explicit paired vim-tiny40_guard-off & vim-tiny40_guard-on on MX450
    by_tag = {str(p["summary"].get("tag", "")): p for p in candidates if p["summary"].get("tag")}
    if off_item is None and "vim-tiny40_guard-off" in by_tag:
        off_item = by_tag["vim-tiny40_guard-off"]
    if on_item is None and "vim-tiny40_guard-on" in by_tag:
        on_item = by_tag["vim-tiny40_guard-on"]

    # Fallback: match latest pair with same model_name & gpu_name
    if off_item is None or on_item is None:
        off_cands = [p for p in candidates if p["config_flags"].get("guard_enabled") is False]
        on_cands = [p for p in candidates if p["config_flags"].get("guard_enabled") is True]
        if off_item is None and off_cands:
            off_item = off_cands[-1]
        if on_item is None and on_cands:
            if off_item is not None:
                m_target = off_item["summary"].get("model_name")
                g_target = _short_gpu(off_item["summary"].get("gpu_name", ""))
                same_pair = [
                    p
                    for p in on_cands
                    if p["summary"].get("model_name") == m_target
                    and _short_gpu(p["summary"].get("gpu_name", "")) == g_target
                ]
                on_item = same_pair[-1] if same_pair else on_cands[-1]
            else:
                on_item = on_cands[-1]
    return off_item, on_item


def _plot_fig5_occlusion_timeline(
    parsed_tracks: list[dict[str, Any]],
    off_arg: Optional[str],
    on_arg: Optional[str],
    fig_dir: Path,
) -> tuple[bool, Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    off_item, on_item = _auto_find_occlusion_pair(parsed_tracks, off_arg, on_arg)
    if off_item is None and on_item is None:
        print("[SKIP] fig5_occlusion_comparison: no VIRAT_S_010204 occlusion logs (>=100 frames) found")
        return False, None, None

    fig, (ax_scr, ax_dt) = plt.subplots(2, 1, figsize=(13.8, 7.0), sharex=True)

    if off_item is not None:
        df_off = off_item["frames_df"]
        off_tag = off_item["summary"].get("tag") or Path(off_item["log_path"]).name
        off_model = off_item["summary"].get("model_name") or off_item["header"].get("model_name") or "Tracker"
        ax_scr.plot(
            df_off["frame_id"],
            df_off["score"],
            color=PALETTE["rose"],
            linestyle="--",
            linewidth=1.5,
            alpha=0.85,
            label=f"Guard OFF ({off_model}, {off_tag})",
        )

    if on_item is not None:
        df_on = on_item["frames_df"]
        on_tag = on_item["summary"].get("tag") or Path(on_item["log_path"]).name
        on_model = on_item["summary"].get("model_name") or on_item["header"].get("model_name") or "Tracker"
        ax_scr.plot(
            df_on["frame_id"],
            df_on["score"],
            color=PALETTE["navy"],
            linewidth=1.9,
            label=f"Guard ON ({on_model}, {on_tag})",
        )

        # Shade OCCLUDED and RE-DETECT intervals
        occ_added = False
        redet_added = False
        for state_name, color, alpha in (("OCCLUDED", "#e74c3c", 0.24), ("RE-DETECT", "#f39c12", 0.20)):
            mask = df_on["state"] == state_name
            in_span = False
            start_f = 0
            f_ids = df_on["frame_id"].to_numpy()
            m_arr = mask.to_numpy()
            for idx in range(len(m_arr)):
                if m_arr[idx] and not in_span:
                    in_span = True
                    start_f = int(f_ids[idx])
                elif not m_arr[idx] and in_span:
                    end_f = int(f_ids[idx - 1])
                    lbl = None
                    if state_name == "OCCLUDED" and not occ_added:
                        lbl, occ_added = "OCCLUDED", True
                    elif state_name == "RE-DETECT" and not redet_added:
                        lbl, redet_added = "RE-DETECT", True
                    ax_scr.axvspan(start_f, end_f, color=color, alpha=alpha, label=lbl)
                    ax_dt.axvspan(start_f, end_f, color=color, alpha=alpha)
                    in_span = False
            if in_span:
                end_f = int(f_ids[-1])
                ax_scr.axvspan(start_f, end_f, color=color, alpha=alpha)
                ax_dt.axvspan(start_f, end_f, color=color, alpha=alpha)

        # Panel 2: dt_z (left) + search_scale (right)
        l1 = ax_dt.plot(
            df_on["frame_id"],
            df_on["dt_z"],
            color=PALETTE["purple"],
            linewidth=1.6,
            label="Mamba $\\Delta_t$ Selectivity Z-score",
        )
        l2 = ax_dt.axhline(2.5, color=PALETTE["red"], linestyle=":", linewidth=1.3, label="$\\Delta_t$ Anomaly Thresh (2.5)")
        ax_dt.set_ylabel("Mamba $\\Delta_t$ Z-score")
        ax_dt.set_xlabel("Video Frame Index")
        ax_dt.set_ylim(0, max(4.6, float(df_on["dt_z"].max()) * 1.18))

        ax_scl = ax_dt.twinx()
        l3 = ax_scl.step(
            df_on["frame_id"],
            df_on["search_scale"],
            where="post",
            color=PALETTE["teal"],
            linewidth=1.8,
            label="Search Scale (4x/5x/6x)",
        )
        ax_scl.set_ylabel("Search Area Scale (x)")
        ax_scl.set_ylim(3.5, 6.7)
        ax_scl.grid(False)

        lines_comb = l1 + [l2] + l3
        labels_comb = [ln.get_label() for ln in lines_comb]
        ax_dt.legend(lines_comb, labels_comb, loc="upper right", fontsize=8.3, ncol=3)
    else:
        ax_dt.text(0.5, 0.5, "Guard ON log not provided", ha="center", va="center", transform=ax_dt.transAxes)

    ax_scr.axhline(0.45, color=PALETTE["red"], linestyle=":", linewidth=1.1, label="Occ Thresh (0.45)")
    ax_scr.axhline(0.62, color=PALETTE["teal"], linestyle=":", linewidth=1.1, label="Recover Thresh (0.62)")
    ax_scr.set_ylabel("Peak Confidence Score")
    ax_scr.set_ylim(0.0, 1.08)
    ax_scr.legend(loc="lower left", fontsize=7.9, ncol=3)

    ref_item = on_item or off_item
    model_hdr = ref_item["summary"].get("model_name") or ref_item["header"].get("model_name") or "Tracker"
    gpu_hdr = _short_gpu(ref_item["summary"].get("gpu_name", ""))
    mode_tag = "Paired Guard OFF vs Guard ON" if (off_item and on_item) else "Guard ON Timeline"
    fig.suptitle(
        f"Comparison 5: Occlusion Dynamics on VIRAT_S_010204 ({model_hdr}, {gpu_hdr} — {mode_tag})",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig5_occlusion_comparison")
    print(f"[OK]   Generated fig5_occlusion_comparison.(png|pdf) [{mode_tag}]")
    return True, off_item, on_item


def _plot_fig5b_framestrip(
    off_video_arg: Optional[str],
    on_video_arg: Optional[str],
    strip_frames: list[int],
    fig_dir: Path,
    off_item: Optional[dict[str, Any]] = None,
    on_item: Optional[dict[str, Any]] = None,
) -> bool:
    off_vid = _resolve_path(off_video_arg) if off_video_arg else None
    on_vid = _resolve_path(on_video_arg) if on_video_arg else None

    if off_vid is None or on_vid is None:
        tr_dir = PROJECT_ROOT / "output/tracking_results"
        if tr_dir.is_dir():
            mp4s = sorted(tr_dir.glob("*VIRAT_S_010204*_tracked.mp4"))
            # Match the paired logs' tags first (e.g. vim-tiny40_guard-off / vim-tiny40_guard-on)
            off_tag = str(off_item["summary"].get("tag", "")) if off_item else ""
            on_tag = str(on_item["summary"].get("tag", "")) if on_item else ""
            if off_vid is None and off_tag:
                exact = [p for p in mp4s if p.name.startswith(f"{off_tag}_")]
                if exact:
                    off_vid = exact[-1]
            if on_vid is None and on_tag:
                exact = [p for p in mp4s if p.name.startswith(f"{on_tag}_")]
                if exact:
                    on_vid = exact[-1]
            if off_vid is None:
                cands = [p for p in mp4s if "guard-off" in p.name.lower() or "guard_off" in p.name.lower()]
                if cands:
                    off_vid = cands[-1]
            if on_vid is None:
                cands = [p for p in mp4s if "guard-on" in p.name.lower() or "guard_on" in p.name.lower()]
                if cands:
                    on_vid = cands[-1]

    if off_vid is None or on_vid is None or not off_vid.is_file() or not on_vid.is_file():
        print("[SKIP] fig5b_occlusion_framestrip: missing paired Guard OFF / Guard ON *_tracked.mp4 videos")
        return False

    # Zoomed ROI centered on the VIRAT_S_010204 occlusion corridor (1280x720 -> 360x280)
    roi_x1, roi_x2, roi_y1, roi_y2 = 350, 710, 220, 500

    def _grab_frames(video_path: Path, indices: list[int]) -> list[np.ndarray]:
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        imgs: list[np.ndarray] = []
        for f_id in indices:
            # Tracked video writes frame_id=1..N at 0-based index (frame_id - 1)
            safe_idx = min(max(0, f_id - 1), max(0, total - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, safe_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                imgs.append(np.zeros((roi_y2 - roi_y1, roi_x2 - roi_x1, 3), dtype=np.uint8))
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                if w >= roi_x2 and h >= roi_y2:
                    rgb = rgb[roi_y1:roi_y2, roi_x1:roi_x2]
                imgs.append(rgb)
        cap.release()
        return imgs

    off_imgs = _grab_frames(off_vid, strip_frames)
    on_imgs = _grab_frames(on_vid, strip_frames)

    df_off = off_item["frames_df"].set_index("frame_id") if (off_item and not off_item["frames_df"].empty) else None
    df_on = on_item["frames_df"].set_index("frame_id") if (on_item and not on_item["frames_df"].empty) else None

    ncols = len(strip_frames)
    fig, axes = plt.subplots(2, ncols, figsize=(3.3 * ncols, 6.0))
    for col, f_idx in enumerate(strip_frames):
        ax_top = axes[0, col] if ncols > 1 else axes[0]
        ax_bot = axes[1, col] if ncols > 1 else axes[1]
        ax_top.imshow(off_imgs[col])
        top_title = f"Frame {f_idx}"
        if df_off is not None and f_idx in df_off.index:
            r = df_off.loc[f_idx]
            top_title = f"Frame {f_idx}\nOFF: scr={r['score']:.2f} ({int(r['w'])}x{int(r['h'])})"
        ax_top.set_title(top_title, fontsize=8.8, fontweight="bold", pad=6)
        ax_top.set_xticks([])
        ax_top.set_yticks([])

        ax_bot.imshow(on_imgs[col])
        if df_on is not None and f_idx in df_on.index:
            r = df_on.loc[f_idx]
            ax_bot.set_xlabel(
                f"ON: {state_label(r['state'])} ({r['search_scale']:.0f}x) | scr={r['score']:.2f}",
                fontsize=8.6,
                fontweight="bold",
                color=PALETTE["navy"] if r["state"] == "TRACK" else PALETTE["orange"],
                labelpad=6,
            )
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])
        if col == 0:
            ax_top.set_ylabel("Guard OFF\n(No Sensor/Guard)", fontsize=10.0, fontweight="bold", color=PALETTE["rose"])
            ax_bot.set_ylabel("Guard ON\n($\\Delta_t$ + KF + Prog. Search)", fontsize=9.5, fontweight="bold", color=PALETTE["navy"])

    model_lbl = (on_item["summary"].get("model_name") or on_item["header"].get("model_name") or "Vim-Tiny") if on_item else "Vim-Tiny"
    fig.suptitle(
        f"Comparison 5b: Visual Occlusion Recovery Strip — {model_lbl} on VIRAT_S_010204 (Zoomed ROI [350:710, 220:500])",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94], h_pad=0.6)
    _save_fig(fig, fig_dir, "fig5b_occlusion_framestrip", also_pdf=False)
    print(f"[OK]   Generated fig5b_occlusion_framestrip.png (off={off_vid.name}, on={on_vid.name})")
    return True


def _plot_fig6_cross_hardware(
    track_df: pd.DataFrame,
    ablations_by_gpu_model: dict[tuple[str, str], dict[str, Any]],
    fig_dir: Path,
) -> bool:
    gpu_a, gpu_b = "MX450", "RTX 5060"
    valid = track_df[track_df["measured_frames"] >= 15].copy() if not track_df.empty else pd.DataFrame()
    if not valid.empty:
        valid["gpu_short"] = valid["gpu_name"].apply(_short_gpu)

    # Strictly matched cross-hardware workload pairs (same model, video, preset/mode)
    pairs: list[tuple[str, dict[str, float], dict[str, float]]] = []

    for label, model_name, preset_key in (
        ("Vim-Small\n(+Guard)", "Vim-Small", "Occlusion recovery"),
        ("Vim-Small\n(Full +Skip)", "Vim-Small", "Recovery + skipping"),
        ("Vim-Tiny\n(+Guard)", "Vim-Tiny", "Occlusion recovery"),
    ):
        ab_a = ablations_by_gpu_model.get((gpu_a, model_name))
        ab_b = ablations_by_gpu_model.get((gpu_b, model_name))
        if ab_a and ab_b:
            pa = ab_a.get("presets", {}).get(preset_key)
            pb = ab_b.get("presets", {}).get(preset_key)
            if pa and pb:
                pairs.append(
                    (
                        label,
                        {
                            "gpu_ms": float(pa["avg_gpu_ms"]),
                            "infer_fps": float(pa["pure_infer_fps"]),
                            "e2e_fps": float(pa["e2e_fps"]),
                            "prec": str(ab_a.get("precision", "FP32")),
                        },
                        {
                            "gpu_ms": float(pb["avg_gpu_ms"]),
                            "infer_fps": float(pb["pure_infer_fps"]),
                            "e2e_fps": float(pb["e2e_fps"]),
                            "prec": str(ab_b.get("precision", "BF16")),
                        },
                    )
                )

    # Also add matched VIRAT_S_010204 headless_hud pair for Vim-Tiny ep036
    if not valid.empty:
        row_a = _pick_track_row(valid, tag_exact="vim-tiny40_guard-on", model_name="Vim-Tiny", gpu_short=gpu_a, display_mode="headless_hud")
        row_b = _pick_track_row(valid, tag_exact="vim-tiny40_rtx5060", model_name="Vim-Tiny", gpu_short=gpu_b, display_mode="headless_hud", checkpoint_contains="ep036")
        if row_a is not None and row_b is not None:
            pairs.append(
                (
                    "Vim-Tiny\n(010204 HUD)",
                    {
                        "gpu_ms": float(row_a["avg_gpu_ms"]),
                        "infer_fps": float(row_a["pure_infer_fps"]),
                        "e2e_fps": float(row_a["e2e_fps"]),
                        "prec": str(row_a["precision"]),
                    },
                    {
                        "gpu_ms": float(row_b["avg_gpu_ms"]),
                        "infer_fps": float(row_b["pure_infer_fps"]),
                        "e2e_fps": float(row_b["e2e_fps"]),
                        "prec": str(row_b["precision"]),
                    },
                )
            )

    if not pairs:
        print("[SKIP] fig6_cross_hardware_scaling: no matched MX450 vs RTX 5060 workload pairs found")
        return False

    x_labels = [p[0] for p in pairs]
    prec_a = pairs[0][1]["prec"]
    prec_b = pairs[0][2]["prec"]
    x = np.arange(len(pairs))
    w = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))
    specs = [
        ("gpu_ms", "GPU(infer) Latency (ms)", "(a) GPU Latency (Lower is Better)", "{:.1f}"),
        ("infer_fps", "Pure Inference FPS", "(b) Pure Inference Throughput", "{:.1f}"),
        ("e2e_fps", "End-to-End FPS", "(c) End-to-End Throughput", "{:.1f}"),
    ]

    for ax, (col, ylabel, title, fmt) in zip(axes, specs):
        vals_a = [p[1][col] for p in pairs]
        vals_b = [p[2][col] for p in pairs]
        max_y = max(max(vals_a), max(vals_b))

        ax.bar(x - w / 2, vals_a, width=w, label=f"{gpu_a} ({prec_a}, TC=False)", color=PALETTE["slate"])
        ax.bar(x + w / 2, vals_b, width=w, label=f"{gpu_b} ({prec_b}, TC=True)", color=PALETTE["teal"])
        _annotate_bars(ax, fmt, fontsize=7.8)

        for idx, (va, vb) in enumerate(zip(vals_a, vals_b)):
            if va > 0 and vb > 0:
                ratio = (va / vb) if col == "gpu_ms" else (vb / va)
                top_v = max(va, vb)
                ax.annotate(
                    f"{ratio:.1f}x",
                    xy=(x[idx], top_v + max_y * 0.11),
                    ha="center",
                    va="bottom",
                    fontsize=9.2,
                    fontweight="bold",
                    color=PALETTE["orange"],
                )

        if col in ("infer_fps", "e2e_fps"):
            ax.axhline(30.0, color=PALETTE["red"], linestyle="--", linewidth=1.05, alpha=0.7, label="30 FPS Target")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.6)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, max_y * 1.40 + 1.5)
        ax.legend(loc="upper right" if col in ("gpu_ms", "e2e_fps") else "upper left", fontsize=8.0)

    fig.suptitle(
        f"Comparison 6: Matched Cross-Hardware Scaling ({gpu_a} {prec_a} TC=False vs {gpu_b} {prec_b} TC=True)",
        fontsize=12.8,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig6_cross_hardware_scaling")
    print("[OK]   Generated fig6_cross_hardware_scaling.(png|pdf)")
    return True


def _write_report_tables_md(
    tables_dir: Path,
    bench: dict[str, list[dict[str, Any]]],
    ablations_by_gpu_model: dict[tuple[str, str], dict[str, Any]],
    s2t_runs: list[dict[str, Any]],
    track_df: pd.DataFrame,
    upstream_parity_diff: Optional[float] = None,
) -> Path:
    md_lines: list[str] = ["# TrackingMamba-Edge Consolidated Evaluation Tables\n"]

    # Table 1: Base TrackingMamba
    md_lines.append("## 1. Upstream TrackingMamba baseline and parity\n")
    if bench["upstream"]:
        md_lines.append("| Model | GPU | Py / Torch / mamba-ssm | E2E FPS | Infer FPS | GPU ms | P95 ms | Peak VRAM (MB) | Max bbox diff vs Edge |")
        md_lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |")
        parity_str = f"{upstream_parity_diff:.2e} px" if upstream_parity_diff is not None else "Not reported"
        for item in bench["upstream"]:
            env = item.get("env", {})
            env_str = f"Py {env.get('python','?')} / {env.get('torch','?')} / {env.get('mamba_ssm','?')}"
            md_lines.append(
                f"| {item.get('model_name')} | {_short_gpu(item.get('gpu_name',''))} | {env_str} | "
                f"{item.get('e2e_fps',0):.1f} | {item.get('pure_infer_fps',0):.1f} | "
                f"{item.get('avg_gpu_ms',0):.1f} | {item.get('p95_latency_ms',0):.1f} | {item.get('peak_vram_mb',0):.0f} | {parity_str} |"
            )
    else:
        md_lines.append("*(No `upstream` benchmark JSON yet.)*")
    md_lines.append("")

    # Table 2: All Matched 5-Preset Ablations (MX450 + RTX 5060)
    md_lines.append("## 2. 5-Preset Ablation Breakdown (VIRAT_S_050201, 150f, Warmup=20)\n")
    if ablations_by_gpu_model:
        md_lines.append("| Model | GPU (Prec) | Preset | E2E FPS | Infer FPS | GPU ms | P95 ms | Post-Init VRAM (MB) | Skip % |")
        md_lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        ordered_keys = sorted(
            ablations_by_gpu_model.keys(),
            key=lambda k: (0 if k[0] == "MX450" else 1, 0 if k[1] == "Vim-Small" else 1),
        )
        for g_name, m_name in ordered_keys:
            ab = ablations_by_gpu_model[(g_name, m_name)]
            gpu_p = f"{g_name} ({ab.get('precision','')})"
            for pname, p in ab.get("presets", {}).items():
                md_lines.append(
                    f"| {m_name} | {gpu_p} | {pname} | {p.get('e2e_fps',0):.1f} | {p.get('pure_infer_fps',0):.1f} | "
                    f"{p.get('avg_gpu_ms',0):.1f} | {p.get('p95_latency_ms',0):.1f} | "
                    f"{p.get('peak_vram_mb',0):.0f} | {p.get('skip_pct',0):.1f}% |"
                )
    else:
        md_lines.append("*(No ablation JSONs yet.)*")
    md_lines.append("")

    # Table 3: Small-to-Tiny Distillation Runs
    md_lines.append("## 3. Small-to-Tiny Distillation Runs\n")
    if s2t_runs:
        md_lines.append("| Run | GPU (Prec) | Epochs | Eff BS | Best Val IoU % | Best OP50 % | Best CErr (px) | Best Checkpoint |")
        md_lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |")
        for r in s2t_runs:
            if r["smoke_test"] or r["epochs_df"].empty:
                continue
            df_e = r["epochs_df"]
            best = df_e.loc[df_e["val_iou_pct"].idxmax()]
            md_lines.append(
                f"| {r['run_label']} | {_short_gpu(r['summary'].get('gpu_name',''))} ({r['summary'].get('precision','')}) | "
                f"{len(df_e)} | {r['summary'].get('effective_batch_size',0)} | {best['val_iou_pct']:.2f}% | "
                f"{best['val_op50']:.1f}% | {best['val_cerr_px']:.1f} | `{best['checkpoint']}` |"
            )
    else:
        md_lines.append("*(No Small-to-Tiny distillation logs yet.)*")
    md_lines.append("")

    # Table 4: Quantitative SOT OPE
    md_lines.append("## 4. Quantitative SOT OPE (LaSOT Person, 5 seq / 14,146 frames, RTX 5060 BF16)\n")
    if bench["sot_eval"]:
        order_rank = {
            "vim-small_guard-off": 0,
            "vim-small_guard-on": 1,
            "vim-tiny_r3_ep036_guard-on": 2,
            "vim-tiny_r3_ep036_guard-off": 3,
            "vim-tiny_r2_ep031_guard-off": 4,
        }
        ordered_sot = sorted(
            [it for it in bench["sot_eval"] if not str(it.get("tag", "")).lower().startswith("smoke")],
            key=lambda it: (order_rank.get(str(it.get("tag", "")), 99), str(it.get("tag", ""))),
        )
        md_lines.append(
            "| Tag | Model | Params (M) | AUC % | PR@20px % | NPR % | mIoU % | OP50 % | OP75 % | Post-Occ Rec % | Post-Occ mIoU % | FPS | Infer FPS |"
        )
        md_lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for item in ordered_sot:
            ov = item.get("overall", {})
            rec = ov.get("post_occ_recovery_rate_pct")
            rec_s = f"{rec:.1f}%" if rec is not None else "-"
            pmiou = ov.get("post_occ_mean_iou_pct")
            pmiou_s = f"{pmiou:.2f}%" if pmiou is not None else "-"
            md_lines.append(
                f"| `{item.get('tag')}` | {item.get('model_name')} | {item.get('params_m',0):.2f} | "
                f"{ov.get('auc_pct',0):.2f} | {ov.get('pr20_pct',0):.2f} | {ov.get('npr_auc_pct',0):.2f} | "
                f"{ov.get('mean_iou_pct',0):.2f} | {ov.get('op50_pct',0):.1f} | {ov.get('op75_pct',0):.1f} | "
                f"{rec_s} | {pmiou_s} | {ov.get('avg_fps',0):.1f} | {ov.get('pure_infer_fps',0):.1f} |"
            )
    else:
        md_lines.append("*(No SOT evaluation JSONs yet.)*")
    md_lines.append("")

    # Table 5: Paired Occlusion & Headless Latency Runs (VIRAT_S_010204)
    md_lines.append("## 5. Paired Occlusion & Headless Latency Runs (VIRAT_S_010204)\n")
    if not track_df.empty:
        valid = track_df[track_df["measured_frames"] >= 15].copy()
        if not valid.empty:
            valid["gpu_short"] = valid["gpu_name"].apply(_short_gpu)
            target_tags = [
                "vim-small_guard-off",
                "vim-small_guard-on",
                "vim-small_headless-pure",
                "vim-tiny40_guard-off",
                "vim-tiny40_guard-on",
                "vim-tiny40_headless-pure",
                "vim-tiny40_rtx5060",
            ]
            sub = valid[valid["tag"].isin(target_tags)].copy()
            if sub.empty:
                sub = valid
            else:
                sub["_ord"] = sub["tag"].apply(lambda t: target_tags.index(t) if t in target_tags else 99)
                sub = sub.sort_values("_ord").drop_duplicates(subset=["tag"], keep="last")
            md_lines.append(
                "| Tag | GPU (Prec) | Model | Mode | Frames | E2E FPS | Infer FPS | Pre/GPU/Post/IO (ms) | P95 ms | VRAM (MB) | AvgScr | Occ/ReDet (Ep) |"
            )
            md_lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |")
            for _, row in sub.iterrows():
                lat_s = f"{row['avg_pre_ms']:.1f}/{row['avg_gpu_ms']:.1f}/{row['avg_post_ms']:.1f}/{row['avg_io_ms']:.2f}"
                occ_s = f"{int(row['occ_frames'])}/{int(row['redet_frames'])} ({int(row['occ_episodes'])})"
                md_lines.append(
                    f"| `{row['tag']}` | {row['gpu_short']} ({row['precision']}) | {row['model_name']} | {row['display_mode']} | "
                    f"{int(row['measured_frames'])} | {row['e2e_fps']:.1f} | {row['pure_infer_fps']:.1f} | {lat_s} | "
                    f"{row['p95_latency_ms']:.1f} | {row['peak_vram_mb']:.0f} | {row['avg_score']:.3f} | {occ_s} |"
                )
    else:
        md_lines.append("*(No track logs yet.)*")
    md_lines.append("")

    # Table 6: Matched Cross-Hardware Scaling
    md_lines.append("## 6. Matched Cross-Hardware Scaling (MX450 FP32 vs RTX 5060 BF16)\n")
    hw_rows: list[str] = []
    for label, model_name, preset_key in (
        ("Vim-Small (Optimized inference)", "Vim-Small", "Optimized inference"),
        ("Vim-Small (Occlusion recovery)", "Vim-Small", "Occlusion recovery"),
        ("Vim-Small (Recovery + skipping)", "Vim-Small", "Recovery + skipping"),
        ("Vim-Tiny (Optimized inference)", "Vim-Tiny", "Optimized inference"),
        ("Vim-Tiny (Occlusion recovery)", "Vim-Tiny", "Occlusion recovery"),
    ):
        ab_m = ablations_by_gpu_model.get(("MX450", model_name))
        ab_r = ablations_by_gpu_model.get(("RTX 5060", model_name))
        if ab_m and ab_r:
            pm = ab_m.get("presets", {}).get(preset_key)
            pr = ab_r.get("presets", {}).get(preset_key)
            if pm and pr:
                sp_gpu = pm["avg_gpu_ms"] / pr["avg_gpu_ms"] if pr["avg_gpu_ms"] > 0 else 0.0
                sp_e2e = pr["e2e_fps"] / pm["e2e_fps"] if pm["e2e_fps"] > 0 else 0.0
                hw_rows.append(
                    f"| {label} | {pm['avg_gpu_ms']:.1f} ms | {pr['avg_gpu_ms']:.1f} ms | {sp_gpu:.2f}x | "
                    f"{pm['pure_infer_fps']:.1f} | {pr['pure_infer_fps']:.1f} | "
                    f"{pm['e2e_fps']:.1f} | {pr['e2e_fps']:.1f} | {sp_e2e:.2f}x |"
                )
    if not track_df.empty:
        valid = track_df[track_df["measured_frames"] >= 15].copy()
        if not valid.empty:
            valid["gpu_short"] = valid["gpu_name"].apply(_short_gpu)
            rm = _pick_track_row(valid, tag_exact="vim-tiny40_guard-on", model_name="Vim-Tiny", gpu_short="MX450")
            rr = _pick_track_row(valid, tag_exact="vim-tiny40_rtx5060", model_name="Vim-Tiny", gpu_short="RTX 5060")
            if rm is not None and rr is not None:
                rr_gpu = float(rr["avg_gpu_ms"])
                rm_e2e = float(rm["e2e_fps"])
                sp_gpu = float(rm["avg_gpu_ms"]) / rr_gpu if rr_gpu > 0 else 0.0
                sp_e2e = float(rr["e2e_fps"]) / rm_e2e if rm_e2e > 0 else 0.0
                hw_rows.append(
                    f"| Vim-Tiny (VIRAT_010204 HUD+Save) | {rm['avg_gpu_ms']:.1f} ms | {rr['avg_gpu_ms']:.1f} ms | {sp_gpu:.2f}x | "
                    f"{rm['pure_infer_fps']:.1f} | {rr['pure_infer_fps']:.1f} | "
                    f"{rm['e2e_fps']:.1f} | {rr['e2e_fps']:.1f} | {sp_e2e:.2f}x |"
                )
    if hw_rows:
        md_lines.append("| Matched Workload | MX450 GPU | RTX 5060 GPU | GPU Speedup | MX450 Infer FPS | RTX 5060 Infer FPS | MX450 E2E FPS | RTX 5060 E2E FPS | E2E Speedup |")
        md_lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        md_lines.extend(hw_rows)
    else:
        md_lines.append("*(No matched cross-hardware workloads found.)*")

    out_path = tables_dir / "report_tables.md"
    out_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return out_path


def main() -> int:
    args = parse_args()
    _setup_style()

    logs_dir = _resolve_path(args.logs_dir)
    bench_dir = _resolve_path(args.bench_dir)
    out_dir = _resolve_path(args.out_dir)
    tables_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    track_df, parsed_tracks = load_all_track_logs(logs_dir)
    if not track_df.empty:
        track_df = track_df[track_df["measured_frames"] > 0].reset_index(drop=True)
    s2t_df, s2t_runs = load_all_finetune_logs(logs_dir)
    bench = load_benchmark_jsons(bench_dir)
    ablations_by_gpu_model = _select_ablations_by_gpu_model(bench["ablation"])

    print(
        f"Loaded logs & benchmarks | track_logs={len(parsed_tracks)} (valid_single={len(track_df)}) | "
        f"finetune_runs={len(s2t_runs)} ({len(s2t_df)} epochs) | "
        f"upstream={len(bench['upstream'])} | ablation={len(bench['ablation'])} (matched={len(ablations_by_gpu_model)}) | "
        f"sot_eval={len(bench['sot_eval'])}"
    )

    # Export consolidated CSV & Markdown tables
    track_csv = tables_dir / "all_track_runs.csv"
    s2t_csv = tables_dir / "s2t_epochs.csv"
    track_df.to_csv(track_csv, index=False)
    s2t_df.to_csv(s2t_csv, index=False)
    md_path = _write_report_tables_md(
        tables_dir, bench, ablations_by_gpu_model, s2t_runs, track_df, upstream_parity_diff=args.upstream_parity_diff
    )
    print(f"[OK]   Exported tables: {track_csv.name}, {s2t_csv.name}, {md_path.name}")

    # Generate all 6 figure suites + Fig 5b frame strip (gracefully skipping missing optional inputs)
    _plot_fig1_base_vs_improved(
        bench["upstream"], ablations_by_gpu_model, track_df, fig_dir, upstream_parity_diff=args.upstream_parity_diff
    )
    _plot_fig2_ablation_small_vs_tiny(ablations_by_gpu_model, fig_dir, target_gpu="MX450")
    _plot_fig3_sot_and_s2t(s2t_df, bench["sot_eval"], fig_dir, include_smoke=args.include_smoke)
    _plot_fig4_latency_breakdown(track_df, ablations_by_gpu_model, fig_dir)
    _, occ_off_item, occ_on_item = _plot_fig5_occlusion_timeline(parsed_tracks, args.occ_off_log, args.occ_on_log, fig_dir)
    _plot_fig5b_framestrip(
        args.occ_off_video,
        args.occ_on_video,
        list(args.strip_frames),
        fig_dir,
        off_item=occ_off_item,
        on_item=occ_on_item,
    )
    _plot_fig6_cross_hardware(track_df, ablations_by_gpu_model, fig_dir)

    print(f"\nTables dir  : {tables_dir}")
    print(f"Figures dir : {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
