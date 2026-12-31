"""Step 4: Generate publication-style figures from all benchmark CSVs.

Reads CSV files in `results/` and exports 4 clean high-DPI PNG figures into
`results/figures/` for embedding in README.md and research summaries:
    1. fig1_baseline_scaling.png  — KV cache memory scaling & prefill/decode throughput
    2. fig2_kv_outliers.png       — Layer-wise Key vs. Value outlier ratio & max magnitude
    3. fig3_decoupled_ppl.png     — Per-token vs. per-channel flip & Hybrid Pareto curve
    4. fig4_niah_heatmap.png      — Needle-in-a-Haystack recall heatmap (Quant vs. Eviction)

Usage:
    python -m src.plot_results
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def plot_fig1_baseline(results_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(results_dir / "baseline_results.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel (a): KV Cache memory scaling (Theory vs Actual)
    ax1.plot(
        df["seq_len"],
        df["kv_cache_theory_mb"],
        "o--",
        color="#2563eb",
        linewidth=2,
        markersize=7,
        label="Analytical KV Formula",
    )
    ax1.plot(
        df["seq_len"],
        df["kv_cache_actual_mb"],
        "s",
        color="#dc2626",
        markersize=6,
        label="Measured KV Cache",
    )
    for x, y in zip(df["seq_len"], df["kv_cache_actual_mb"]):
        ax1.annotate(f"{y:.0f} MB", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    ax1.set_title("(a) KV Cache Memory Scaling (FP16)")
    ax1.set_xlabel("Sequence Length (tokens)")
    ax1.set_ylabel("KV Cache Size (MB)")
    ax1.set_xticks(df["seq_len"])
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(frameon=False)

    # Panel (b): Prefill latency & Cached vs No-Cache decode speedup
    ax2.bar(
        [str(s) for s in df["seq_len"]],
        df["prefill_ms"],
        color="#0ea5e9",
        alpha=0.85,
        width=0.5,
        label="Prefill Latency (ms)",
    )
    for i, y in enumerate(df["prefill_ms"]):
        ax2.text(i, y + 25, f"{y:.0f} ms", ha="center", va="bottom", fontsize=8.5)
    ax2.set_title("(b) Prefill Latency vs. Context Length")
    ax2.set_xlabel("Sequence Length (tokens)")
    ax2.set_ylabel("Prefill Latency (ms)")
    ax2.set_ylim(0, df["prefill_ms"].max() * 1.18)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    # Annotate cached vs no-cache speedup at seq_len=512
    row512 = df[df["seq_len"] == 512].iloc[0]
    if pd.notna(row512["speedup_vs_nocache"]):
        ax2.text(
            0.03,
            0.86,
            f"@ 512 tok decode:\nCached: {row512['decode_tps_cached']:.1f} tok/s\n"
            f"No-Cache: {row512['decode_tps_nocache']:.1f} tok/s "
            f"({row512['speedup_vs_nocache']:.2f}x speedup)",
            transform=ax2.transAxes,
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        )

    fig.suptitle("Qwen2.5-1.5B FP16 Inference Baseline (RTX 4060 Laptop 8 GB)", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_baseline_scaling.png")
    plt.close(fig)


def plot_fig2_outliers(results_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(results_dir / "kv_stats.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))

    # Panel (a): Outlier ratio (max / median |x|)
    ax1.plot(df["layer"], df["k_outlier_ratio"], "o-", color="#dc2626", linewidth=2, markersize=4.5, label="Key (K)")
    ax1.plot(df["layer"], df["v_outlier_ratio"], "s-", color="#2563eb", linewidth=2, markersize=4.5, label="Value (V)")
    ax1.annotate(
        f"L0 Key: {df.loc[0, 'k_outlier_ratio']:.1f}x",
        xy=(0, df.loc[0, "k_outlier_ratio"]),
        xytext=(3.5, df.loc[0, "k_outlier_ratio"] - 25),
        arrowprops=dict(arrowstyle="->", color="#dc2626"),
        fontsize=8.5,
        color="#b91c1c",
        fontweight="bold",
    )
    ax1.set_title("(a) Outlier Ratio (max |x| / median |x|)")
    ax1.set_xlabel("Transformer Layer Index")
    ax1.set_ylabel("Outlier Ratio (x)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(frameon=False)

    # Panel (b): Max absolute magnitude (log scale)
    ax2.plot(df["layer"], df["k_max_abs"], "o-", color="#dc2626", linewidth=2, markersize=4.5, label="Key max |x|")
    ax2.plot(df["layer"], df["v_max_abs"], "s-", color="#2563eb", linewidth=2, markersize=4.5, label="Value max |x|")
    ax2.set_yscale("log")
    ax2.annotate(
        f"L0 Key max: {df.loc[0, 'k_max_abs']:.1f}",
        xy=(0, df.loc[0, "k_max_abs"]),
        xytext=(4, 200),
        arrowprops=dict(arrowstyle="->", color="#dc2626"),
        fontsize=8.5,
        color="#b91c1c",
        fontweight="bold",
    )
    ax2.set_title("(b) Maximum Activation Magnitude (Log Scale)")
    ax2.set_xlabel("Transformer Layer Index")
    ax2.set_ylabel("Max |x| (log scale)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(frameon=False)

    fig.suptitle("Why K and V Behave Differently: Extreme Channel-Wise Outliers in Keys", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_kv_outliers.png")
    plt.close(fig)


def plot_fig3_decoupled_ppl(results_dir: Path, fig_dir: Path) -> None:
    pt = pd.read_csv(results_dir / "decoupled_quant_per_token.csv").set_index("config")
    pc = pd.read_csv(results_dir / "decoupled_quant_per_channel.csv").set_index("config")
    hy = pd.read_csv(results_dir / "hybrid_decoupled_ppl.csv").set_index("config")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Panel (a): Asymmetric sensitivity flip (per_token vs per_channel, log scale)
    configs = ["K4 / V16", "K16 / V4", "K3 / V16", "K16 / V3", "K2 / V16", "K16 / V2"]
    x = np.arange(len(configs))
    w = 0.36
    pt_vals = [pt.loc[c, "ppl"] for c in configs]
    pc_vals = [pc.loc[c, "ppl"] for c in configs]

    b1 = ax1.bar(x - w / 2, pt_vals, width=w, color="#ef4444", alpha=0.85, label="Per-Token")
    b2 = ax1.bar(x + w / 2, pc_vals, width=w, color="#3b82f6", alpha=0.85, label="Per-Channel")
    ax1.axhline(pt.loc["FP16 (Baseline)", "ppl"], color="#111827", linestyle="--", linewidth=1.2, label="FP16 Baseline (10.16)")
    ax1.set_yscale("log")
    ax1.set_ylim(8, 60000)
    ax1.set_xticks(x)
    ax1.set_xticklabels(configs, rotation=20, ha="right")
    ax1.set_ylabel("WikiText-2 Perplexity (log scale, lower is better)")
    ax1.set_title("(a) K vs. V Axis Sensitivity Flip")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            lbl = f"{h/1000:.1f}k" if h >= 1000 else f"{h:.1f}"
            ax1.text(bar.get_x() + bar.get_width() / 2, h * 1.12, lbl, ha="center", va="bottom", fontsize=7.5)

    # Panel (b): Compression ratio vs PPL (Per-Channel vs Hybrid K_ch + V_tok)
    pc_pts = [
        (1.0, pc.loc["FP16 (Baseline)", "ppl"], "FP16"),
        (2.0, pc.loc["K8 / V8", "ppl"], "K8/V8"),
        (4.0, pc.loc["K4 / V4", "ppl"], "K4/V4"),
        (5.33, pc.loc["K4 / V2", "ppl"], "K4/V2"),
    ]
    hy_pts = [
        (1.0, hy.loc["FP16 (Baseline)", "ppl"], "FP16"),
        (4.0, hy.loc["Hybrid K4(ch) / V4(tok)", "ppl"], "K4/V4"),
        (4.57, hy.loc["Hybrid K4(ch) / V3(tok)", "ppl"], "K4/V3"),
        (5.33, hy.loc["Hybrid K3(ch) / V3(tok)", "ppl"], "K3/V3"),
        (5.33, hy.loc["Hybrid K4(ch) / V2(tok)", "ppl"], "K4/V2"),
        (6.40, hy.loc["Hybrid K3(ch) / V2(tok)", "ppl"], "K3/V2"),
    ]

    ax2.plot(
        [p[0] for p in pc_pts],
        [p[1] for p in pc_pts],
        "s--",
        color="#64748b",
        linewidth=2,
        markersize=6,
        label="Uniform Per-Channel",
    )
    # Sort hybrid frontier points by compression_ratio then ppl for a clean curve
    hy_frontier = [hy_pts[0], hy_pts[1], hy_pts[2], hy_pts[3], hy_pts[5]]
    ax2.plot(
        [p[0] for p in hy_frontier],
        [p[1] for p in hy_frontier],
        "o-",
        color="#10b981",
        linewidth=2.3,
        markersize=7,
        label="Hybrid: K(per-ch) + V(per-tok)",
    )
    # Also plot Hybrid K4/V2 explicitly
    ax2.scatter([hy_pts[4][0]], [hy_pts[4][1]], color="#f59e0b", s=55, zorder=5, label="Hybrid K4(ch)/V2(tok)")

    ax2.annotate("Per-Ch K4/V2: 27.1", xy=(5.33, 27.15), xytext=(3.7, 25.5), arrowprops=dict(arrowstyle="->", color="#64748b"), fontsize=8.5)
    ax2.annotate("Hybrid K4/V2: 13.6", xy=(5.33, 13.62), xytext=(3.6, 15.8), arrowprops=dict(arrowstyle="->", color="#d97706"), fontsize=8.5, color="#b45309")
    ax2.annotate("Hybrid K3/V3: 11.6", xy=(5.33, 11.58), xytext=(4.8, 8.6), arrowprops=dict(arrowstyle="->", color="#059669"), fontsize=8.5, color="#047857", fontweight="bold")

    ax2.set_title("(b) Compression vs. Perplexity Frontier")
    ax2.set_xlabel("Theoretical KV Compression Ratio (x vs. FP16)")
    ax2.set_ylabel("WikiText-2 Perplexity (lower is better)")
    ax2.set_ylim(8, 30)
    ax2.set_xlim(0.7, 6.9)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle("Decoupling Both Bit-Width & Axis Unlocks Near-Lossless 4x–5.3x KV Compression", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_decoupled_ppl.png")
    plt.close(fig)


def plot_fig4_niah(results_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(results_dir / "niah_results.csv")
    order = [
        "FP16 (1x)",
        "Hybrid K4(ch)/V4(tok) (4x)",
        "Hybrid K4(ch)/V2(tok) (5.3x)",
        "Sink+Window 50% (2x)",
        "Sink+Window 25% (4x)",
        "Per-Token K4/V4 (4x)",
    ]
    pivot = df.pivot(index="method", columns="depth_pct", values="accuracy").reindex(order)
    pivot["Avg"] = pivot.mean(axis=1)

    data = pivot.values * 100.0
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")

    cols = [f"{c}%" if isinstance(c, (int, np.integer)) else str(c) for c in pivot.columns]
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(order)
    ax.set_xlabel("Needle Depth in ~2048-Token Context")
    ax.set_title("Needle-in-a-Haystack Recall (%): Axis-Decoupled Quantization vs. Token Eviction")

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            txt_color = "white" if (val < 25 or val > 85) else "black"
            ax.text(j, i, f"{val:.0f}%", ha="center", va="center", color=txt_color, fontweight="bold", fontsize=9.5)

    # Vertical separator before Avg column
    ax.axvline(len(cols) - 1.5, color="white", linewidth=2.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Recall (%)")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_niah_heatmap.png")
    plt.close(fig)


def main() -> None:
    results_dir = Path("results")
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_baseline(results_dir, fig_dir)
    plot_fig2_outliers(results_dir, fig_dir)
    plot_fig3_decoupled_ppl(results_dir, fig_dir)
    plot_fig4_niah(results_dir, fig_dir)
    print(f"Generated 4 figures in {fig_dir.resolve()}")


if __name__ == "__main__":
    main()
