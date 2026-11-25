"""Generate publication-quality analytical figures for the repository README.

All plotted metrics are derived strictly from verified competition ablation logs
and closed-form geometric formulas — zero proprietary images or board IDs are read.

Outputs under `assets/`:
- assets/hero_evolution.png          : 17-step single-variable semi-final progression + Recall/mAP decomposition
- assets/geometry_scale_analysis.png : Theoretical single-window IoU upper bound & scale-ratio alignment
- assets/error_and_soup_analysis.png : Validation FN attribution & orthogonal Model Soup (R, mAP) landscape
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Editorial academic style
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "text.color": "#0F172A",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
)

INDIGO = "#4F46E5"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#DC2626"
SLATE = "#0F172A"
MUTED = "#64748B"


def plot_hero_evolution(out_path: Path) -> None:
    """Two-panel hero chart: leaderboard trajectory (left) & Recall/mAP split (right)."""
    steps = [
        ("Base\n(8-cls)",  66.65, 93.83, 51.75, 83),
        ("+qilie\n(v9A)",  67.80, 95.69, 51.94, 58),
        ("Soup\nep5+12",   68.30, 95.17, 55.97, 65),
        ("Soup2\nC2+E2",   68.49, 95.17, 56.94, 65),
        ("Soup3\n+v9A",    68.81, 95.76, 56.76, 57),
        ("+Long\n2048",    69.97, 97.47, 57.42, 34),
        ("Scale\n1.0x",    70.30, 97.99, 57.50, 27),
        ("+TZP\nTail",     71.15, 98.74, 59.50, 17),
        ("Bright\n->0",    71.29, 98.88, 59.78, 15),
        ("+Guard\nR05",    71.40, 98.88, 60.33, 15),
        ("+Edge\n& σ",     71.49, 98.88, 60.79, 15),
        ("+Board\nPrior",  71.64, 98.88, 61.54, 15),
        ("+X-Bin\nPrior",  71.71, 98.88, 61.90, 15),
        ("-Risk\nCls",     71.73, 98.88, 61.99, 15),
        ("+NB50\nPrior",   71.75, 98.88, 62.08, 15),
        ("+Coord\nVote",   71.78, 98.88, 62.23, 15),
        ("+Native\n3000",  71.87, 99.03, 62.23, 13),
    ]

    x = np.arange(len(steps))
    scores = [s[1] for s in steps]
    recalls = [s[2] for s in steps]
    maps = [s[3] for s in steps]
    labels = [s[0] for s in steps]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.85, 1.0]}, dpi=300
    )

    # --- Left Panel: Score progression with shaded methodological phases ---
    ax1.axvspan(-0.45, 4.5, color="#EEF2FF", alpha=0.65, lw=0)
    ax1.axvspan(4.5, 6.5, color="#F0FDFA", alpha=0.80, lw=0)
    ax1.axvspan(6.5, 15.5, color="#FFFBEB", alpha=0.75, lw=0)
    ax1.axvspan(15.5, 16.65, color="#ECFDF5", alpha=0.85, lw=0)

    ax1.text(2.0, 72.72, "Phase 1 · Data & Orthogonal Soup", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#3730A3")
    ax1.text(5.5, 72.72, "Phase 2\nGeometry", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0F766E")
    ax1.text(11.0, 72.72, "Phase 3 · Fragment Suppression, Priors & Consensus", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#B45309")
    ax1.text(16.08, 72.72, "P4", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#047857")

    ax1.plot(x, scores, color=SLATE, lw=2.3, zorder=3)
    colors_pts = [INDIGO] * 5 + [TEAL] * 2 + [AMBER] * 9 + ["#059669"]
    ax1.scatter(x, scores, c=colors_pts, s=54, edgecolors="#FFFFFF", linewidths=1.3, zorder=4)

    # Controlled negative ablations (X markers, cleanly placed in open space)
    ax1.scatter([5.35], [69.63], marker="X", s=82, color=CRIMSON, zorder=5)
    ax1.annotate(
        "Soup4 diluted\n69.63 (-0.34)",
        xy=(5.25, 69.63),
        xytext=(2.35, 69.72),
        fontsize=8.0,
        color=CRIMSON,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#FCA5A5", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.1),
    )

    ax1.scatter([15.35], [71.78], marker="X", s=74, color=CRIMSON, zorder=5)
    ax1.annotate(
        "Blind jitter (+840k)\n71.78 (+0 TP)",
        xy=(15.35, 71.72),
        xytext=(12.2, 69.65),
        fontsize=8.0,
        color=CRIMSON,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#FCA5A5", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.1, connectionstyle="arc3,rad=0.18"),
    )

    # Key milestone callouts (non-overlapping)
    callouts = [
        (0, 66.65, "66.65\nBaseline", (0.25, 66.08)),
        (1, 67.80, "+1.15\nqilie", (1.0, 68.42)),
        (4, 68.81, "68.81\nSoup3", (3.7, 67.82)),
        (5, 69.97, "69.97\n+23 TP", (5.0, 70.72)),
        (6, 70.30, "70.30\n+7 TP", (6.75, 69.42)),
        (7, 71.15, "71.15\n+10 TP", (7.4, 71.82)),
        (11, 71.64, "71.64\nBoard", (10.7, 70.78)),
        (16, 71.87, "71.87\nFN 83→13", (14.4, 72.18)),
    ]
    for xi, yi, txt, (tx, ty) in callouts:
        ax1.annotate(
            txt,
            xy=(xi, yi),
            xytext=(tx, ty),
            fontsize=8.0,
            fontweight="bold" if xi in (5, 6, 16) else "semibold",
            color="#047857" if xi == 16 else SLATE,
            ha="center",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.2)
    ax1.set_ylim(65.7, 73.15)
    ax1.set_xlim(-0.5, 16.75)
    ax1.set_ylabel("Official Semi-Final Score  (S = 0.2P + 0.6R + 0.2mAP@0.5)", fontsize=9.5, fontweight="bold")
    ax1.set_title("Single-Variable Leaderboard Trajectory (920 Test Plates · 1,345 GT)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Right Panel: Recall vs mAP@0.5 Decomposition ---
    ax2_r = ax2.twinx()
    l1 = ax2.plot(x, recalls, color=TEAL, lw=2.2, marker="o", ms=4.2, label="Recall (%)  [left]")
    l2 = ax2_r.plot(x, maps, color=INDIGO, lw=2.2, marker="s", ms=4.0, ls="-", label="mAP@0.5 (%)  [right]")

    ax2.axvspan(8, 15, color="#FFFBEB", alpha=0.85, zorder=0)
    ax2.annotate(
        "Pure Ranking Zone\nFN fixed at 15\nmAP +2.45 pp",
        xy=(11.5, 98.85),
        xytext=(11.2, 95.35),
        fontsize=8.0,
        fontweight="bold",
        color="#B45309",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF3C7", ec="#F59E0B", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.0),
    )

    ax2.set_ylim(93.0, 99.85)
    ax2_r.set_ylim(50.5, 64.2)
    ax2.set_xticks([0, 4, 6, 8, 12, 16])
    ax2.set_xticklabels(["Base", "Soup3", "1.0x", "B=0", "Priors", "Final"], fontsize=8.0)
    ax2.set_ylabel("Recall (%)", fontsize=9.5, fontweight="bold", color=TEAL)
    ax2_r.set_ylabel("mAP@0.5 (%)", fontsize=9.5, fontweight="bold", color=INDIGO)
    ax2.tick_params(axis="y", colors=TEAL)
    ax2_r.tick_params(axis="y", colors=INDIGO)
    ax2.set_title("Recall vs. mAP@0.5 Decoupling", fontsize=10.8, fontweight="bold", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)

    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.0)

    fig.tight_layout(w_pad=2.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_geometry_scale_analysis(out_path: Path) -> None:
    """Two-panel geometric diagnosis: single-window IoU upper bound & scale-ratio alignment."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.02, 1.08]}, dpi=300)

    # --- Panel A: Theoretical Single-Window IoU Upper Bound ---
    L = np.linspace(500, 3200, 400)
    iou_1024 = np.minimum(L, 1024.0) / L
    iou_2048 = np.minimum(L, 2048.0) / L

    ax1.plot(L, iou_1024, color=CRIMSON, lw=2.4, label="1024 px window (Main view)")
    ax1.plot(L, iou_2048, color=TEAL, lw=2.4, label="2048 px window (Long-context)")
    ax1.axhline(0.50, color=SLATE, ls="--", lw=1.2, label="Matching threshold (IoU = 0.50)")

    mask_fail = L >= 2048
    ax1.fill_between(L[mask_fail], iou_1024[mask_fail], 0.50, color="#FEE2E2", alpha=0.85)
    ax1.axvline(2048, color="#94A3B8", ls=":", lw=1.2)

    ax1.annotate(
        "Structural Dead Zone (L > 2048 px)\nIoU_max < 0.50 under 1024 window\n15 val FNs unsolvable → 0 under 2048",
        xy=(2580, 0.40),
        xytext=(2380, 0.21),
        ha="center",
        fontsize=8.0,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.32", fc="#FEF2F2", ec="#FCA5A5", lw=0.9),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.2),
    )
    ax1.annotate(
        "2048 window stays > 0.50\nacross full plate height (3000 px)\n→ 3072 window proven redundant",
        xy=(2780, 2048 / 2780),
        xytext=(2440, 0.88),
        ha="center",
        fontsize=8.0,
        fontweight="semibold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.32", fc="#F0FDFA", ec="#5EEAD4", lw=0.9),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
    )

    ax1.set_xlim(500, 3250)
    ax1.set_ylim(0.14, 1.08)
    ax1.set_xlabel("Ground-Truth Longitudinal Crack Length L (pixels)", fontsize=9.4, fontweight="bold")
    ax1.set_ylabel("Theoretical Single-Window IoU Upper Bound", fontsize=9.4, fontweight="bold")
    ax1.set_title("A. Why 2048 Window Unlocks +23 TP (and 3072 Does Not)", fontsize=10.5, fontweight="bold", pad=10)
    # Place legend cleanly in open left-bottom-middle zone
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.24), fontsize=7.9, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel B: Scale-Ratio Alignment ---
    configs = [
        "Main Branch\n(1024 → 1152)",
        "Long v1 (Mismatch)\n(2048 → 1152)",
        "Long v2 (Fixed 1.0×)\n(2048 → 2048)",
        "Long Probe (1.125×)\n(2048 → 2304)",
    ]
    ratios = [1.125, 0.5625, 1.000, 1.125]
    bar_colors = [INDIGO, CRIMSON, TEAL, "#64748B"]
    y_pos = np.arange(len(configs))[::-1]

    ax2.axvspan(0.97, 1.28, color="#EEF2FF", alpha=0.92, zorder=0)
    ax2.axvline(0.97, color="#818CF8", ls="--", lw=1.0)
    ax2.axvline(1.28, color="#818CF8", ls="--", lw=1.0)
    ax2.text(1.125, 3.45, "Training Multi-Scale Band\n[0.97× – 1.28×]", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#3730A3")

    bars = ax2.barh(y_pos, ratios, height=0.50, color=bar_colors, edgecolor="#FFFFFF", linewidth=1.2, zorder=3)
    notes = [
        "1.125×  (In-distribution)",
        "0.5625×  (OOD · 3,047 boxes · AP 0.329)",
        "1.000×  (In-dist · 1,563 boxes · AP 0.373 · +7 TP)",
        "1.125×  (AP 0.373 · +27% compute, tied)",
    ]
    for bar, note, c in zip(bars, notes, bar_colors):
        w = bar.get_width()
        ax2.text(
            w + 0.04,
            bar.get_y() + bar.get_height() / 2,
            note,
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if c in (CRIMSON, TEAL) else "normal",
            color=c if c in (CRIMSON, TEAL) else SLATE,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(configs, fontsize=8.5, fontweight="semibold")
    ax2.set_xlim(0.0, 2.85)
    ax2.set_ylim(-0.6, 3.98)
    ax2.set_xlabel("Effective Pixel Scale Ratio  (network_resolution / slice_size)", fontsize=9.4, fontweight="bold")
    ax2.set_title("B. Fixing Long-Window Scale Mismatch (0.5625× → 1.0×)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_error_and_soup_analysis(out_path: Path) -> None:
    """Two-panel insight chart: FN error attribution & orthogonal Model Soup trade-off."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=300)

    # --- Panel A: Validation FN Attribution (55 remaining FNs post-2048 window) ---
    cats = [
        "Localization Near-Miss\n(IoU 0.30 – 0.50)",
        "Class Confusion\n(correct box, wrong cls)",
        "No Same-Class\nCandidate",
        "Assignment Conflict\n(taken by another cls)",
        "Weak Overlap\n(IoU 0.10 – 0.30)",
    ]
    counts = [28, 16, 5, 4, 2]
    total_fn = sum(counts)
    y = np.arange(len(cats))[::-1]
    colors = [INDIGO, AMBER, CRIMSON, MUTED, "#94A3B8"]

    ax1.barh(y, counts, height=0.54, color=colors, edgecolor="#FFFFFF", lw=1.2, zorder=3)
    ax1.barh(
        [y[0]], [13], height=0.54, color="#312E81", hatch="///", edgecolor="#FFFFFF", lw=1.0, zorder=4,
        label="IoU 0.45–0.499 ('one-step-away': 13 / 28)",
    )

    for yi, cnt in zip(y, counts):
        pct = 100.0 * cnt / total_fn
        ax1.text(cnt + 0.6, yi, f"{cnt}  ({pct:.1f}%)", va="center", fontsize=8.5, fontweight="bold", color=SLATE)

    # Place callout cleanly in open right-middle area with a curved arrow avoiding '16 (29.1%)'
    ax1.annotate(
        "Drives 3-view consensus\ncoordinate voting (+0.15pp mAP)",
        xy=(11.5, y[0] - 0.27),
        xytext=(24.8, y[2] - 0.05),
        ha="center",
        fontsize=8.0,
        fontweight="semibold",
        color="#312E81",
        bbox=dict(boxstyle="round,pad=0.32", fc="#EEF2FF", ec="#A5B4FC", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#312E81", lw=1.1, connectionstyle="arc3,rad=-0.22"),
    )

    ax1.set_yticks(y)
    ax1.set_yticklabels(cats, fontsize=8.4)
    ax1.set_xlim(0, 36.8)
    ax1.set_xlabel("Missed Ground-Truth Defects (Total = 55 / 1,185 Val GT)", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Validation FN Attribution After Long-Window Fix", fontsize=10.5, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=7.9, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel B: Orthogonal Model Soup in (mAP@0.5, Recall) Space ---
    points = [
        ("v9A ep5\n(High-R Anchor)",    51.94, 95.69, INDIGO, "o",  (52.15, 95.36), "left"),
        ("Soup (ep5+12)\nSame-Run",      55.97, 95.17, MUTED,  "s",  (55.45, 94.88), "center"),
        ("Soup2 (C2+E2)\nNo Anchor",     56.94, 95.17, AMBER,  "D",  (57.25, 94.88), "center"),
        ("Soup3 (C2+E2+v9A)\nOrthogonal",56.76, 95.76, TEAL,   "*",  (55.05, 95.95), "center"),
        ("Soup3 + Long2048\n(Reference)",57.42, 97.47, "#047857","*", (57.30, 97.70), "center"),
        ("Soup4 (+C2E2)\nDiluted Anchor",57.06, 97.03, CRIMSON,"X",  (56.80, 96.65), "center"),
    ]

    for label, mx, ry, col, mk, (tx, ty), align in points:
        sz = 200 if mk == "*" else 88
        ax2.scatter([mx], [ry], color=col, marker=mk, s=sz, edgecolors="#FFFFFF", linewidths=1.2, zorder=5)
        ax2.text(
            tx, ty, label,
            fontsize=7.8,
            ha=align,
            va="center",
            fontweight="bold" if col in (TEAL, CRIMSON, "#047857") else "semibold",
            color=col,
        )

    # Connector line for Soup3 label
    ax2.annotate("", xy=(56.62, 95.78), xytext=(55.95, 95.92), arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8, alpha=0.7))

    # Arrow Soup2 -> Soup3 showing R ≈ max(R_i)
    ax2.annotate(
        "",
        xy=(56.78, 95.70),
        xytext=(56.92, 95.24),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.7),
    )
    ax2.text(57.10, 95.52, "+v9A Anchor\nR +0.59 pp", fontsize=7.8, color=TEAL, fontweight="bold")

    # Arrow Soup3+Long -> Soup4+Long showing anchor dilution
    ax2.annotate(
        "",
        xy=(57.09, 97.08),
        xytext=(57.39, 97.42),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.7, ls="--"),
    )
    ax2.annotate(
        "Anchor diluted 1/3 → 1/4\nR −0.44 pp & mAP −0.36 pp",
        xy=(57.22, 97.26),
        xytext=(54.25, 97.32),
        ha="center",
        va="center",
        fontsize=7.8,
        color=CRIMSON,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FEF2F2", ec="#FCA5A5", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0),
    )

    ax2.axhline(96.35, color="#CBD5E1", ls=":", lw=1.1)
    ax2.text(51.45, 96.44, "With 2048 Long Window  ▲", fontsize=7.6, color=MUTED, style="italic")
    ax2.text(51.45, 96.15, "Base 1024 View Only  ▼", fontsize=7.6, color=MUTED, style="italic")

    ax2.set_xlim(51.2, 58.65)
    ax2.set_ylim(94.65, 98.05)
    ax2.set_xlabel("Official Platform mAP@0.5 (%)", fontsize=9.4, fontweight="bold")
    ax2.set_ylabel("Official Platform Recall (%)", fontsize=9.4, fontweight="bold")
    ax2.set_title("B. Model Soups: Orthogonality & Recall Anchor Effect", fontsize=10.5, fontweight="bold", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assets_dir = repo_root / "assets"
    plot_hero_evolution(assets_dir / "hero_evolution.png")
    plot_geometry_scale_analysis(assets_dir / "geometry_scale_analysis.png")
    plot_error_and_soup_analysis(assets_dir / "error_and_soup_analysis.png")
    print(f"Generated 3 figures in {assets_dir}")


if __name__ == "__main__":
    main()
