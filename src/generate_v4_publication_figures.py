"""
Author: Wallelgn Melese (wallelgn.tema@student.pauwes.dz)
Co-authors: Abdelhadi Ammari, Alrashid Mahdi, Mousab Osman, Amina Balla
Institution: Pan African University Institute for Water and Energy Sciences (PAUWES), Tlemcen, Algeria
Manuscript: HWR-26090314 (Hydrology and Water Resources)
License: MIT
"""

"""
Generate all revised 300-DPI publication figures and maps for HWR-26090314 (V4 Revision)
directly from the verified V4 analysis workbook / CSV outputs.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import shutil
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import geopandas as gpd
import matplotlib.patheffects as pe
from matplotlib.path import Path
from matplotlib.patches import PathPatch, FancyBboxPatch
from scipy.spatial import cKDTree
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter
from shapely.geometry import Point

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9.2,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.linewidth": 0.85,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.environ.get("WADIMEKERRA_DATA_DIR", os.path.join(REPO_ROOT, "data"))
OUT_DIR = os.environ.get("WADIMEKERRA_OUT_DIR", os.path.join(REPO_ROOT, "outputs"))
CSV_DIR = os.path.join(OUT_DIR, "tables_csv")
ORIG_FIG_DIR = os.path.join(OUT_DIR, "figures")
OUT_FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(OUT_FIG_DIR, exist_ok=True)

GPKG_PATH = os.path.join(DATA_DIR, "basin_wgs84.gpkg")
MODELS = ["CNRM-CM6-1", "EC-Earth3", "GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0"]
SHORT_MODELS = ["CNRM", "EC", "GFDL", "IPSL", "MPI", "MRI"]

# Copy unchanged baseline/study-area figures
for fname in ["fig_study_area.png", "fig_study_area.pdf", "rId37.png", "rId41.png"]:
    src = os.path.join(ORIG_FIG_DIR, fname)
    dst = os.path.join(OUT_FIG_DIR, fname)
    if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(dst):
        shutil.copy2(src, dst)

# Load verified CSV tables
df_t6 = pd.read_csv(os.path.join(CSV_DIR, "Table6_Precip_Boutoutaou.csv"))
df_t8 = pd.read_csv(os.path.join(CSV_DIR, "Table8_Drought_Medians.csv"))
df_t9 = pd.read_csv(os.path.join(CSV_DIR, "Table9_ETCCDI_Indices.csv"))
df_t10 = pd.read_csv(os.path.join(CSV_DIR, "Table10_DirectGEV_Free.csv"))
df_t11 = pd.read_csv(os.path.join(CSV_DIR, "Table11_DirectGEV_Fixed.csv"))
df_t13 = pd.read_csv(os.path.join(CSV_DIR, "Table13_Compound_SPEI_SPI.csv"))
df_t14 = pd.read_csv(os.path.join(CSV_DIR, "Table14_Spatial_MoransI.csv"))
df_t15 = pd.read_csv(os.path.join(CSV_DIR, "Table15_Runoff_Elasticity.csv"))
df_s1 = pd.read_csv(os.path.join(CSV_DIR, "TableS1_SPEI12_ByModel.csv"))
df_cell = pd.read_csv(os.path.join(CSV_DIR, "PerCell_62Cells_Spatial.csv"))


# ==============================================================================
# 1. Figure 2: Updated Analysis Workflow Diagram (fig_workflow.png / .pdf)
# ==============================================================================
def make_workflow_figure():
    fig, ax = plt.subplots(figsize=(12.2, 3.8))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 3.8)
    ax.axis("off")

    cards = [
        ("1  Data", "#2b5c8f", [
            "ERA5-Land reference (0.10°)",
            "NEX-GDDP-CMIP6 (0.25°):",
            "  6 models, SSP2-4.5, SSP5-8.5",
            "ANRH gauge & flow benchmarks",
            "HydroBASINS outline (3,617 km²)",
            "Periods: 1985–2014, 2041–2060",
        ]),
        ("2  Pre-processing", "#2d7f7a", [
            "Common 0.08983° grid",
            "  62 active cells (5,073 km² boxes)",
            "PET: Thornthwaite & Hargreaves",
            "3-mo EQM / QDM bias correction",
            "  (calibrated 1985–2014)",
            "Two split-period validations",
        ]),
        ("3  Hazard analysis", "#b3861b", [
            "GEV baseline (30 yr, ξ = +0.182)",
            "Boutoutaou baseline test & scaling",
            "Direct GEV, 20-yr (fixed / free ξ)",
            "Capped SPI-3/12 & SPEI-1/3/12",
            "ETCCDI; SPEI-3 & SPI-3 hot–dry",
            "Fu–Budyko Q (2 PETs) & fixed-PET ε_P",
        ]),
        ("4  Uncertainty", "#a63a2b", [
            "Like-for-like model baselines",
            "Two-sample bootstrap (2,000)",
            "Symmetric ξ ± 1 SE sensitivity",
            "Per-model rows & ensemble median",
            "Two PET methods & two splits",
            "Open Python code & workbook",
        ]),
    ]

    xs = [0.25, 3.25, 6.25, 9.25]
    w_card, h_card, y0 = 2.70, 3.35, 0.22
    for idx, (hdr, col, lines) in enumerate(cards):
        x = xs[idx]
        body = FancyBboxPatch((x, y0), w_card, h_card, boxstyle="round,pad=0.04,rounding_size=0.12",
                              facecolor="white", edgecolor=col, linewidth=1.6, zorder=2)
        ax.add_patch(body)
        top = FancyBboxPatch((x, y0 + h_card - 0.58), w_card, 0.58, boxstyle="round,pad=0.04,rounding_size=0.12",
                             facecolor=col, edgecolor=col, linewidth=1.2, zorder=3)
        ax.add_patch(top)
        ax.text(x + w_card / 2, y0 + h_card - 0.29, hdr, color="white", fontsize=10.2,
                fontweight="bold", ha="center", va="center", zorder=4)
        for li, line in enumerate(lines):
            ax.text(x + 0.14, y0 + h_card - 0.88 - li * 0.41, line, color="#222222",
                    fontsize=8.2, ha="left", va="center", zorder=4)
        if idx < 3:
            ax.annotate("", xy=(xs[idx + 1] - 0.06, y0 + h_card / 2),
                        xytext=(x + w_card + 0.06, y0 + h_card / 2),
                        arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.5, mutation_scale=13))

    fig.savefig(os.path.join(OUT_FIG_DIR, "fig_workflow.png"), dpi=300)
    fig.savefig(os.path.join(OUT_FIG_DIR, "fig_workflow.pdf"))
    plt.close(fig)
    print("Saved fig_workflow")


# ==============================================================================
# 2. Figure 5: Heatmap of Change in 100-yr Rainfall (%) (fig_design_change.pdf/.png)
# ==============================================================================
def make_design_change_heatmap():
    rows_order = MODELS + ["Six-model median"]
    disp_rows = MODELS + ["Median"]

    def get_mat(sc):
        b = df_t6[df_t6["Scenario"] == sc].set_index("Model").loc[rows_order, "dP_ext_Boutoutaou_pct"].values
        fx = df_t11[df_t11["Scenario"] == sc].set_index("Model").loc[rows_order, "Change_at_xi_obs_pct"].values
        fr = df_t10[df_t10["Scenario"] == sc].set_index("Model").loc[rows_order, "Change_vs_20yrCtrl_pct"].values
        return np.column_stack([b, fx, fr])

    m245 = get_mat("SSP2-4.5")
    m585 = get_mat("SSP5-8.5")

    fig = plt.figure(figsize=(10.2, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[12, 0.7], hspace=0.22, wspace=0.14)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[1, :])

    cmap = plt.get_cmap("RdBu")
    col_labels = ["Boutoutaou\nscaling", "Direct GEV,\nfixed shape", "Direct GEV,\nfree shape"]

    for ax, mat, title, show_y in [(ax1, m245, "SSP2-4.5", True), (ax2, m585, "SSP5-8.5", False)]:
        im = ax.imshow(np.clip(mat, -30, 30), cmap=cmap, vmin=-30, vmax=30, aspect="auto")
        ax.set_xticks(range(3))
        ax.set_xticklabels(col_labels, fontsize=8.8)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(disp_rows)))
        ax.set_yticklabels(disp_rows if show_y else [""] * len(disp_rows), fontsize=8.8)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(disp_rows), 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=2.0)
        ax.tick_params(which="minor", bottom=False, left=False, top=False)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=12)

        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                txt = f"{val:+.1f}" if val > 0 else f"{val:.1f}"
                txt_col = "white" if abs(np.clip(val, -30, 30)) > 17 else "#111111"
                fw = "bold" if r == len(disp_rows) - 1 else "normal"
                ax.text(c, r, txt, ha="center", va="center", color=txt_col, fontsize=8.8, fontweight=fw)

    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-30, -20, -10, 0, 10, 20, 30])
    cb.set_label("Change in 100-year daily rainfall (%) — blue = increase, red = decrease (colour scale clipped at ±30%)", fontsize=8.6)
    fig.savefig(os.path.join(OUT_FIG_DIR, "fig_design_change.pdf"))
    fig.savefig(os.path.join(OUT_FIG_DIR, "fig_design_change.png"), dpi=300)
    plt.close(fig)
    print("Saved fig_design_change")


# ==============================================================================
# 3. Figure S1: Projected 100-yr Depths Bar & Dot Plot (fig_design_bars.pdf/.png)
# ==============================================================================
def make_design_bars_si():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    rng = np.random.default_rng(7)
    x = np.arange(3)
    xlbls = ["Boutoutaou\nscaling", "Direct GEV,\nfixed shape", "Direct GEV,\nfree shape"]
    bar_cols = ["#8c8c8c", "#4575b4", "#b85a32"]

    for ax, sc in zip(axes, ["SSP2-4.5", "SSP5-8.5"]):
        b_m = df_t6[(df_t6["Scenario"] == sc) & (df_t6["Model"].isin(MODELS))]["Design_100yr_mm"].values
        fx_m = df_t11[(df_t11["Scenario"] == sc) & (df_t11["Model"].isin(MODELS))]["Future_20yr_mm"].values
        fr_m = df_t10[(df_t10["Scenario"] == sc) & (df_t10["Model"].isin(MODELS))]["Future_20yr_mm"].values

        b_med = float(np.median(b_m))
        fx_med = float(np.median(fx_m))
        fr_med = float(np.median(fr_m))
        ctrl_fx = float(df_t11[(df_t11["Scenario"] == sc) & (df_t11["Model"] == "Six-model median")]["Control_20yr_mm"].iloc[0])
        ctrl_fr = float(df_t10[(df_t10["Scenario"] == sc) & (df_t10["Model"] == "Six-model median")]["Control_20yr_mm"].iloc[0])

        meds = [b_med, fx_med, fr_med]
        ax.bar(x, meds, width=0.55, color=bar_cols, alpha=0.9, zorder=2)
        for idx_c, vals in enumerate([b_m, fx_m, fr_m]):
            jit = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(np.full_like(vals, x[idx_c]) + jit, vals, color="#111111", s=16, zorder=4,
                       label="individual models" if (sc == "SSP5-8.5" and idx_c == 0) else None)
            ax.text(x[idx_c] + 0.31, meds[idx_c], f"{meds[idx_c]:.0f}", fontweight="bold", fontsize=9.0, va="center")

        # Estimator's own 20-yr control horizontal black segments
        ax.plot([x[1] - 0.28, x[1] + 0.28], [ctrl_fx, ctrl_fx], color="black", lw=2.2, zorder=5,
                label="estimator's own 20-year control (median)" if sc == "SSP5-8.5" else None)
        ax.plot([x[2] - 0.28, x[2] + 0.28], [ctrl_fr, ctrl_fr], color="black", lw=2.2, zorder=5)

        ax.axhline(77.3, color="#444444", ls="--", lw=1.0, zorder=3)
        ax.text(-0.42, 80.0, "observed baseline 77.3", fontsize=7.8, color="#333333")
        ax.set_xticks(x)
        ax.set_xticklabels(xlbls, fontsize=8.8)
        ax.set_ylim(0, 148)
        ax.set_title(sc, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", color="#e5e5e5", lw=0.7, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if sc == "SSP5-8.5":
            ax.legend(frameon=False, loc="upper right", fontsize=8.0)

    axes[0].set_ylabel("100-year daily rainfall (mm)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG_DIR, "fig_design_bars.pdf"))
    fig.savefig(os.path.join(OUT_FIG_DIR, "fig_design_bars.png"), dpi=300)
    plt.close(fig)
    print("Saved fig_design_bars")


# ==============================================================================
# 4. Figure 6: Drought Heatmap & Index Summary (rId52.png)
# ==============================================================================
def make_drought_figure():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.5), gridspec_kw={"width_ratios": [1.35, 1.0]})

    cols_spec = [
        ("SSP2-4.5", "Thornthwaite", "SSP2-4.5\nTh"),
        ("SSP2-4.5", "Hargreaves-Samani", "SSP2-4.5\nHg"),
        ("SSP5-8.5", "Thornthwaite", "SSP5-8.5\nTh"),
        ("SSP5-8.5", "Hargreaves-Samani", "SSP5-8.5\nHg"),
    ]
    mat = np.zeros((len(MODELS), 4))
    for r, m in enumerate(MODELS):
        for c, (per, pet, _) in enumerate(cols_spec):
            val = df_s1[(df_s1["Model"] == m) & (df_s1["Period"] == per) & (df_s1["PET_Method"] == pet)]["Months_in_Drought_pct"].iloc[0]
            mat[r, c] = val

    im = ax1.imshow(mat, cmap="YlOrRd", vmin=15, vmax=100, aspect="auto")
    ax1.set_xticks(range(4))
    ax1.set_xticklabels([c[2] for c in cols_spec], fontsize=8.4)
    ax1.set_yticks(range(len(MODELS)))
    ax1.set_yticklabels(MODELS, fontsize=8.6)
    ax1.set_title("(a) Months in 12-month drought (%), SPEI-12", fontsize=9.8, fontweight="bold")
    for r in range(len(MODELS)):
        for c in range(4):
            v = mat[r, c]
            ax1.text(c, r, f"{v:.0f}", ha="center", va="center",
                     color="white" if v >= 62 else "#111111", fontweight="bold", fontsize=8.8)
    cb = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=8.0)

    # Panel (b): Index summary (CMIP6 Historical vs SSP2-4.5 vs SSP5-8.5)
    indices = [("SPEI-1", "Thornthwaite"), ("SPEI-3", "Thornthwaite"), ("SPEI-12", "Thornthwaite"), ("SPI-12", "Precipitation only")]
    xi = np.arange(len(indices))
    w = 0.25
    for off, per, lbl, col in [
        (-w, "CMIP6 Historical (1985-2014)", "Historical", "#8c969e"),
        (0.0, "SSP2-4.5", "SSP2-4.5", "#1f78b4"),
        (w, "SSP5-8.5", "SSP5-8.5", "#bd2026"),
    ]:
        vals = [df_t8[(df_t8["Period"] == per) & (df_t8["Index"] == idx_n) & (df_t8["PET_Method"] == pet_n)]["Months_pct"].iloc[0]
                for idx_n, pet_n in indices]
        ax2.bar(xi + off, vals, width=w, color=col, label=lbl, zorder=3)

    ax2.set_xticks(xi)
    ax2.set_xticklabels([i[0] for i in indices], fontsize=8.6)
    ax2.set_ylabel("Months in drought (%)", fontsize=9.0)
    ax2.set_ylim(0, 102)
    ax2.set_title("(b) Index summary (like-for-like medians)", fontsize=9.8, fontweight="bold")
    ax2.grid(axis="y", color="#e5e5e5", lw=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG_DIR, "rId52.png"), dpi=300)
    plt.close(fig)
    print("Saved rId52.png (Figure 6)")


# ==============================================================================
# 5. Figure 7: Compound Hot-Dry Events — Dual SPEI-3 & SPI-3 Panels (rId57.png)
# ==============================================================================
def make_compound_figure():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), sharey=True)

    for ax, tag, h_col, f_col, lmf_col, title in [
        (ax1, "(a)", "Hist_CDHW_SPEI3_pct", "Fut_CDHW_SPEI3_pct", "LMF_SPEI3", "SPEI-3 ≤ −1 and T > Q90"),
        (ax2, "(b)", "Hist_CDHW_SPI3_pct", "Fut_CDHW_SPI3_pct", "LMF_SPI3", "SPI-3 ≤ −1 and T > Q90 (precip. only)"),
    ]:
        sub245 = df_t13[(df_t13["Period"] == "SSP2-4.5") & (df_t13["Model"].isin(MODELS))].set_index("Model").loc[MODELS]
        sub585 = df_t13[(df_t13["Period"] == "SSP5-8.5") & (df_t13["Model"].isin(MODELS))].set_index("Model").loc[MODELS]
        med245 = df_t13[(df_t13["Period"] == "SSP2-4.5") & (df_t13["Model"] == "Six-model median")].iloc[0]
        med585 = df_t13[(df_t13["Period"] == "SSP5-8.5") & (df_t13["Model"] == "Six-model median")].iloc[0]

        y = np.arange(len(MODELS))[::-1]
        for i, m in enumerate(MODELS):
            yi = y[i]
            hb = sub245.loc[m, h_col]
            f2 = sub245.loc[m, f_col]
            f5 = sub585.loc[m, f_col]
            ax.plot([hb, f2], [yi + 0.14, yi + 0.14], color="#7aa6c2", lw=1.6, zorder=2)
            ax.plot([hb, f5], [yi - 0.14, yi - 0.14], color="#d98c7a", lw=1.6, zorder=2)
            ax.scatter([hb, hb], [yi + 0.14, yi - 0.14], color="#8c8c8c", s=26, zorder=3,
                       label=f"Model hist. (med. {med245[h_col]:.1f}%)" if i == 0 else None)
            ax.scatter([f2], [yi + 0.14], color="#1f639b", s=34, zorder=4,
                       label=f"SSP2-4.5 (LMF {med245[lmf_col]:.1f}×)" if i == 0 else None)
            ax.scatter([f5], [yi - 0.14], color="#b82e1f", s=34, zorder=4,
                       label=f"SSP5-8.5 (LMF {med585[lmf_col]:.1f}×)" if i == 0 else None)

        ax.set_xscale("log")
        ax.set_xlim(1.2, 85)
        ax.set_yticks(y)
        ax.set_yticklabels(MODELS, fontsize=8.6)
        ax.set_xlabel("Compound hot–dry months (% of months, log scale)", fontsize=8.8)
        ax.set_title(f"{tag} {title}", fontsize=9.6, fontweight="bold")
        ax.grid(axis="x", which="both", color="#eaeaea", lw=0.6, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", loc="lower right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG_DIR, "rId57.png"), dpi=300)
    plt.close(fig)
    print("Saved rId57.png (Figure 7)")


# ==============================================================================
# 6. Figure 8: Fu-Budyko Runoff (Both PETs) & Storm Runoff (rId61.png)
# ==============================================================================
def make_runoff_figure():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0]})

    sub245 = df_t15[(df_t15["Period"] == "SSP2-4.5") & (df_t15["Model"].isin(MODELS))].set_index("Model").loc[MODELS]
    sub585 = df_t15[(df_t15["Period"] == "SSP5-8.5") & (df_t15["Model"].isin(MODELS))].set_index("Model").loc[MODELS]
    x = np.arange(len(MODELS))
    w = 0.34

    ax1.bar(x - w / 2, sub245["dQ_Th_CellAvg_pct"], width=w, color="#1f639b", label="SSP2-4.5 (Thornthwaite)", zorder=3)
    ax1.bar(x + w / 2, sub585["dQ_Th_CellAvg_pct"], width=w, color="#b82e1f", label="SSP5-8.5 (Thornthwaite)", zorder=3)
    ax1.scatter(x - w / 2, sub245["dQ_Hg_CellAvg_pct"], marker="D", s=26, facecolor="white", edgecolor="#08306b", lw=1.2, zorder=5, label="SSP2-4.5 (Hargreaves)")
    ax1.scatter(x + w / 2, sub585["dQ_Hg_CellAvg_pct"], marker="D", s=26, facecolor="white", edgecolor="#67000d", lw=1.2, zorder=5, label="SSP5-8.5 (Hargreaves)")
    ax1.axhline(0, color="#333333", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(SHORT_MODELS, fontsize=8.6)
    ax1.set_ylabel("Change in mean annual runoff (%)", fontsize=9.0)
    ax1.set_ylim(-82, 4)
    ax1.set_title("(a) Like-for-like cell-averaged Fu–Budyko runoff", fontsize=9.6, fontweight="bold")
    ax1.grid(axis="y", color="#e5e5e5", lw=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="lower left", fontsize=7.6)

    # Panel (b): 100-year storm runoff (AMC-II)
    med245 = df_t15[(df_t15["Period"] == "SSP2-4.5") & (df_t15["Model"] == "Six-model median")].iloc[0]
    med585 = df_t15[(df_t15["Period"] == "SSP5-8.5") & (df_t15["Model"] == "Six-model median")].iloc[0]
    q_bars = [
        29.5,
        med245["Q100_Boutoutaou_AMC2_mm"],
        med245["Q100_DirectFixed_AMC2_mm"],
        med585["Q100_Boutoutaou_AMC2_mm"],
        med585["Q100_DirectFixed_AMC2_mm"],
    ]
    q_lbls = ["Baseline\n(ERA5)", "SSP2-4.5\nBoutoutaou", "SSP2-4.5\nFixed GEV", "SSP5-8.5\nBoutoutaou", "SSP5-8.5\nFixed GEV"]
    q_cols = ["#8c8c8c", "#1f639b", "#8ab4d6", "#b82e1f", "#e39d8d"]
    xb = np.arange(len(q_bars))
    ax2.bar(xb, q_bars, width=0.56, color=q_cols, zorder=3)
    for xi_b, val_b in zip(xb, q_bars):
        ax2.text(xi_b, val_b + 0.9, f"{val_b:.1f}", ha="center", va="bottom", fontsize=8.4)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(q_lbls, fontsize=8.0)
    ax2.set_ylabel("100-yr storm runoff, AMC-II (mm)", fontsize=9.0)
    ax2.set_ylim(0, 46)
    ax2.set_title("(b) Storm runoff by rainfall estimate", fontsize=9.6, fontweight="bold")
    ax2.grid(axis="y", color="#e5e5e5", lw=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG_DIR, "rId61.png"), dpi=300)
    plt.close(fig)
    print("Saved rId61.png (Figure 8)")


# ==============================================================================
# 7. Figure 9: Synthesis Across Six Headline Hazard Indicators (rId64.png)
# ==============================================================================
def make_synthesis_figure():
    p_hist = float(df_t6[df_t6["Scenario"] == "SSP2-4.5"].set_index("Model").loc["Six-model median", "P_hist_mm_yr"])
    p_245 = float(df_t6[df_t6["Scenario"] == "SSP2-4.5"].set_index("Model").loc["Six-model median", "P_fut_mm_yr"])
    p_585 = float(df_t6[df_t6["Scenario"] == "SSP5-8.5"].set_index("Model").loc["Six-model median", "P_fut_mm_yr"])

    p100_base = 77.3
    p100_245 = float(df_t6[df_t6["Scenario"] == "SSP2-4.5"].set_index("Model").loc["Six-model median", "Design_100yr_mm"])
    p100_585 = float(df_t6[df_t6["Scenario"] == "SSP5-8.5"].set_index("Model").loc["Six-model median", "Design_100yr_mm"])

    dr_hist = float(df_t8[(df_t8["Period"] == "CMIP6 Historical (1985-2014)") & (df_t8["Index"] == "SPEI-12") & (df_t8["PET_Method"] == "Thornthwaite")]["Months_pct"].iloc[0])
    dr_245 = float(df_t8[(df_t8["Period"] == "SSP2-4.5") & (df_t8["Index"] == "SPEI-12") & (df_t8["PET_Method"] == "Thornthwaite")]["Months_pct"].iloc[0])
    dr_585 = float(df_t8[(df_t8["Period"] == "SSP5-8.5") & (df_t8["Index"] == "SPEI-12") & (df_t8["PET_Method"] == "Thornthwaite")]["Months_pct"].iloc[0])

    tx_hist = float(df_t9[(df_t9["Period"] == "Historical (1985-2014)") & (df_t9["Model"] == "Six-model median")]["TX35_days"].iloc[0])
    tx_245 = float(df_t9[(df_t9["Period"] == "SSP2-4.5") & (df_t9["Model"] == "Six-model median")]["TX35_days"].iloc[0])
    tx_585 = float(df_t9[(df_t9["Period"] == "SSP5-8.5") & (df_t9["Model"] == "Six-model median")]["TX35_days"].iloc[0])

    cd_hist = float(df_t13[(df_t13["Period"] == "Historical (1985-2014)") & (df_t13["Model"] == "Six-model median")]["Hist_CDHW_SPI3_pct"].iloc[0])
    cd_245 = float(df_t13[(df_t13["Period"] == "SSP2-4.5") & (df_t13["Model"] == "Six-model median")]["Fut_CDHW_SPI3_pct"].iloc[0])
    cd_585 = float(df_t13[(df_t13["Period"] == "SSP5-8.5") & (df_t13["Model"] == "Six-model median")]["Fut_CDHW_SPI3_pct"].iloc[0])

    q_hist = float(df_t15[(df_t15["Period"] == "Historical (1985-2014)") & (df_t15["Model"] == "Six-model median")]["Q_Th_CellAvg_mm_yr"].iloc[0])
    q_245 = float(df_t15[(df_t15["Period"] == "SSP2-4.5") & (df_t15["Model"] == "Six-model median")]["Q_Th_CellAvg_mm_yr"].iloc[0])
    q_585 = float(df_t15[(df_t15["Period"] == "SSP5-8.5") & (df_t15["Model"] == "Six-model median")]["Q_Th_CellAvg_mm_yr"].iloc[0])

    rows = [
        ("Basin precipitation\n(mm/yr)", p_hist, p_245, p_585, "{:.0f}"),
        ("100-yr rainfall, Boutoutaou\n(mm, scaled from 77.3)", p100_base, p100_245, p100_585, "{:.1f}"),
        ("Months in 12-mo drought\n(SPEI-12 Th, %)", dr_hist, dr_245, dr_585, "{:.0f}"),
        ("Hot days TX35\n(days/yr)", tx_hist, tx_245, tx_585, "{:.1f}"),
        ("Compound hot–dry\n(SPI-3 + T > Q90, %)", cd_hist, cd_245, cd_585, "{:.1f}"),
        ("Mean annual runoff\n(Thornthwaite, mm/yr)", q_hist, q_245, q_585, "{:.1f}"),
    ]

    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    y_pos = np.arange(len(rows))[::-1]
    for yi, (lbl, vh, v2, v5, fmt) in zip(y_pos, rows):
        vmin = min(vh, v2, v5)
        vmax = max(vh, v2, v5)
        span = max(vmax - vmin, 1e-6)
        nh = (vh - vmin) / span
        n2 = (v2 - vmin) / span
        n5 = (v5 - vmin) / span
        ax.plot([0, 1], [yi, yi], color="#e5e5e5", lw=6, solid_capstyle="round", zorder=1)
        ax.plot([min(nh, n2), max(nh, n2)], [yi, yi], color="#7aa6c2", lw=3.0, zorder=2)
        ax.plot([min(n2, n5), max(n2, n5)], [yi, yi], color="#d98c7a", lw=3.0, zorder=2)
        for nx, vx, col, lab in [
            (nh, vh, "#7f7f7f", "CMIP6 Historical (1985–2014)"),
            (n2, v2, "#1f639b", "SSP2-4.5 (2041–2060)"),
            (n5, v5, "#b82e1f", "SSP5-8.5 (2041–2060)"),
        ]:
            ax.scatter([nx], [yi], color=col, s=46, zorder=4, label=lab if yi == y_pos[0] else None)
            ax.text(nx, yi + 0.23, fmt.format(vx), ha="center", va="bottom", fontsize=8.2, color=col, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.6)
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xticks([])
    for sp in ["top", "right", "bottom", "left"]:
        ax.spines[sp].set_visible(False)
    ax.set_title("Six-model median like-for-like change across hazards", fontsize=10.2, fontweight="bold", pad=32)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.10), fontsize=8.4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG_DIR, "rId64.png"), dpi=300)
    plt.close(fig)
    print("Saved rId64.png (Figure 9)")


# ==============================================================================
# 8. Basin Maps (map01..map10 for Main Figures 10-15 & SI Figures S2-S5)
# ==============================================================================
def make_all_voronoi_maps():
    gdf_b = gpd.read_file(GPKG_PATH).to_crs("EPSG:4326")
    basin_geom = gdf_b.geometry.union_all().buffer(0)
    DX = DY = 0.08983152841195215

    df_cell["P_SSP245"] = df_cell["P_base_mm_yr"] * (1.0 + df_cell["SSP245_dP_pct"] / 100.0)
    df_cell["P_SSP585"] = df_cell["P_base_mm_yr"] * (1.0 + df_cell["SSP585_dP_pct"] / 100.0)
    df_cell["T_SSP245"] = df_cell["T_base_C"] + df_cell["SSP245_dT_C"]
    df_cell["T_SSP585"] = df_cell["T_base_C"] + df_cell["SSP585_dT_C"]
    df_cell["PET_SSP245"] = df_cell["PET_Th_base_mm_yr"] * (1.0 + df_cell["SSP245_dPET_pct"] / 100.0)
    df_cell["PET_SSP585"] = df_cell["PET_Th_base_mm_yr"] * (1.0 + df_cell["SSP585_dPET_pct"] / 100.0)
    df_cell["Q_SSP245"] = df_cell["Q_Th_base_mm_yr"] * (1.0 + df_cell["SSP245_dQ_pct"] / 100.0)
    df_cell["Q_SSP585"] = df_cell["Q_Th_base_mm_yr"] * (1.0 + df_cell["SSP585_dQ_pct"] / 100.0)
    df_cell["AI_base"] = df_cell["P_base_mm_yr"] / df_cell["PET_Th_base_mm_yr"]
    df_cell["AI_SSP245"] = df_cell["P_SSP245"] / df_cell["PET_SSP245"]
    df_cell["AI_SSP585"] = df_cell["P_SSP585"] / df_cell["PET_SSP585"]
    df_cell["CWD_base"] = df_cell["P_base_mm_yr"] - df_cell["PET_Th_base_mm_yr"]
    df_cell["CWD_SSP585"] = df_cell["P_SSP585"] - df_cell["PET_SSP585"]

    def apply_clip(artist, clip_patch):
        if hasattr(artist, "collections"):
            for c in artist.collections:
                c.set_clip_path(clip_patch)
        else:
            artist.set_clip_path(clip_patch)

    def poly_to_patch(geom, **kwargs):
        vertices, codes = [], []
        polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
        for poly in polys:
            ext = np.asarray(poly.exterior.coords)
            vertices.extend(ext)
            codes.extend([Path.MOVETO] + [Path.LINETO] * (len(ext) - 2) + [Path.CLOSEPOLY])
            for interior in poly.interiors:
                intr = np.asarray(interior.coords)
                vertices.extend(intr)
                codes.extend([Path.MOVETO] + [Path.LINETO] * (len(intr) - 2) + [Path.CLOSEPOLY])
        return PathPatch(Path(vertices, codes), **kwargs)

    minx, miny, maxx, maxy = basin_geom.bounds
    gx = np.linspace(minx - 0.03, maxx + 0.03, 240)
    gy = np.linspace(miny - 0.03, maxy + 0.03, 240)
    GX, GY = np.meshgrid(gx, gy)
    grid_pts = np.column_stack([GX.ravel(), GY.ravel()])
    inside_mask = np.array([basin_geom.contains(Point(px, py)) for px, py in grid_pts]).reshape(GX.shape)
    coords = df_cell[["lon", "lat"]].values
    _, nearest_idx = cKDTree(coords).query(grid_pts)

    def voronoi_smooth_surface(values, sigma=1.1):
        vals = np.asarray(values, dtype=float)
        Z_vor = vals[nearest_idx].reshape(GX.shape)
        rbf = RBFInterpolator(coords, vals, kernel="thin_plate_spline", smoothing=0.0005)
        Z_rbf = rbf(grid_pts).reshape(GX.shape)
        Z_blend = np.clip(0.65 * Z_rbf + 0.35 * Z_vor, vals.min(), vals.max())
        Z_smooth = gaussian_filter(Z_blend, sigma=sigma)
        return np.ma.masked_where(~inside_mask, Z_smooth)

    def render_panel(ax, tag, values, cmap, title, cbar_label, vmin, vmax, ticks, fmt="%.0f", show_strata=False):
        Z = voronoi_smooth_surface(values)
        lvls = np.linspace(vmin, vmax, 17)
        shadow = poly_to_patch(basin_geom, facecolor="#d9d9d9", edgecolor="none", zorder=1)
        shadow.set_transform(ax.transData + mpl.transforms.ScaledTranslation(2.0 / 72.0, -2.0 / 72.0, ax.figure.dpi_scale_trans))
        ax.add_patch(shadow)

        cf = ax.contourf(GX, GY, Z, levels=lvls, cmap=cmap, extend="both", zorder=2)
        clip_patch = poly_to_patch(basin_geom, facecolor="none", edgecolor="none", zorder=2)
        ax.add_patch(clip_patch)
        apply_clip(cf, clip_patch)

        c_lvls = ticks[1:-1] if len(ticks) > 3 else np.linspace(vmin, vmax, 5)[1:-1]
        cs = ax.contour(GX, GY, Z, levels=c_lvls, colors="#222222", linewidths=0.5, alpha=0.55, zorder=3)
        apply_clip(cs, clip_patch)
        clbls = ax.clabel(cs, inline=True, fontsize=6.4, fmt=fmt)
        for txt in clbls:
            txt.set_path_effects([pe.withStroke(linewidth=1.4, foreground="white")])

        if show_strata:
            s_max = df_cell[df_cell["Stratum"] == "Southern_n21"]["lat"].max() + DY / 2.0
            c_max = df_cell[df_cell["Stratum"] == "Central_n20"]["lat"].max() + DY / 2.0
            for y_d, lbl in [(s_max, "South / Central"), (c_max, "Central / North")]:
                ln = ax.axhline(y_d, color="#b2182b", ls="--", lw=1.0, zorder=4)
                ln.set_clip_path(clip_patch)
                ax.text(minx - 0.04, y_d + 0.008, lbl, fontsize=6.2, color="#b2182b", fontweight="bold",
                        path_effects=[pe.withStroke(linewidth=1.4, foreground="white")], zorder=6)

        ax.scatter(df_cell["lon"], df_cell["lat"], s=4.5, facecolor="white", edgecolor="#333333", linewidth=0.35, alpha=0.55, zorder=4)
        ax.add_patch(poly_to_patch(basin_geom, facecolor="none", edgecolor="#111111", linewidth=1.4, zorder=5))

        halo = [pe.withStroke(linewidth=1.8, foreground="white")]
        ax.plot(-0.633, 35.190, marker="^", markersize=5.5, color="#111111", markerfacecolor="#ffd92f", zorder=6)
        ax.text(-0.610, 35.196, "Sidi Bel Abbès", fontsize=6.6, fontweight="bold", color="#111111", path_effects=halo, zorder=6)
        ax.plot(-0.853, 34.650, marker="o", markersize=4.4, color="#111111", markerfacecolor="white", zorder=6)
        ax.text(-0.832, 34.642, "El Haçaiba", fontsize=6.4, color="#111111", path_effects=halo, zorder=6)

        ax.set_xlim(minx - 0.05, maxx + 0.05)
        ax.set_ylim(miny - 0.04, maxy + 0.04)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", linewidth=0.45, color="#bbbbbb", alpha=0.7, zorder=0)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_title(f"{tag}  {title}", loc="left", pad=5, fontsize=9.2)
        cbar = plt.colorbar(cf, ax=ax, ticks=ticks, fraction=0.044, pad=0.03, shrink=0.84)
        cbar.set_label(cbar_label, fontsize=8.0)

    def save_map(fname, suptitle, panels_spec):
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
        for idx, spec in enumerate(panels_spec):
            render_panel(axes[idx], f"({chr(97 + idx)})", **spec)
        fig.suptitle(suptitle, fontsize=11.2, fontweight="bold", y=1.01)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_FIG_DIR, fname), dpi=300)
        plt.close(fig)
        print(f"Saved {fname}")

    mi_245 = float(df_t14[(df_t14["Scenario"] == "SSP2-4.5") & (df_t14["Model"] == "Six-model median")]["Morans_I"].iloc[0])
    mi_585 = float(df_t14[(df_t14["Scenario"] == "SSP5-8.5") & (df_t14["Model"] == "Six-model median")]["Morans_I"].iloc[0])

    save_map("map01.png", "Wadi Mekerra Basin: Baseline Annual Precipitation (1985–2014) and Like-for-Like Ensemble-Median ΔP (2041–2060)", [
        dict(values=df_cell["P_base_mm_yr"], cmap="YlGnBu", title="Baseline P (1985–2014)", cbar_label="P (mm/yr)", vmin=325, vmax=510, ticks=[330, 375, 420, 465, 510], fmt="%.0f", show_strata=True),
        dict(values=df_cell["SSP245_dP_pct"], cmap="BrBG", title=f"SSP2-4.5 ΔP (Moran's I = {mi_245:.3f}*)", cbar_label="ΔP (%)", vmin=-17.0, vmax=-5.0, ticks=[-16.5, -13.5, -10.5, -7.5, -5.0], fmt="%.1f%%"),
        dict(values=df_cell["SSP585_dP_pct"], cmap="BrBG", title=f"SSP5-8.5 ΔP (Moran's I = {mi_585:.3f}*)", cbar_label="ΔP (%)", vmin=-29.5, vmax=-19.5, ticks=[-29.0, -26.5, -24.0, -21.5, -19.5], fmt="%.1f%%"),
    ])

    save_map("map02.png", "Wadi Mekerra Basin: Spatial Shift in Absolute Annual Rainfall Depth (mm/yr)", [
        dict(values=df_cell["P_base_mm_yr"], cmap="YlGnBu", title=f"Baseline (Mean {df_cell['P_base_mm_yr'].mean():.1f} mm/yr)", cbar_label="P (mm/yr)", vmin=230, vmax=510, ticks=[230, 300, 370, 440, 510], fmt="%.0f"),
        dict(values=df_cell["P_SSP245"], cmap="YlGnBu", title=f"SSP2-4.5 (Mean {df_cell['P_SSP245'].mean():.1f} mm/yr)", cbar_label="P (mm/yr)", vmin=230, vmax=510, ticks=[230, 300, 370, 440, 510], fmt="%.0f"),
        dict(values=df_cell["P_SSP585"], cmap="YlGnBu", title=f"SSP5-8.5 (Mean {df_cell['P_SSP585'].mean():.1f} mm/yr)", cbar_label="P (mm/yr)", vmin=230, vmax=510, ticks=[230, 300, 370, 440, 510], fmt="%.0f"),
    ])

    save_map("map03.png", "Wadi Mekerra Basin: Baseline Mean Temperature (1985–2014) and Like-for-Like Ensemble-Median Warming ΔT", [
        dict(values=df_cell["T_base_C"], cmap="YlOrRd", title="Baseline T (1985–2014)", cbar_label="T (°C)", vmin=13.8, vmax=17.5, ticks=[14.0, 14.9, 15.8, 16.7, 17.5], fmt="%.1f°"),
        dict(values=df_cell["SSP245_dT_C"], cmap="YlOrRd", title=f"SSP2-4.5 ΔT (Med +{df_cell['SSP245_dT_C'].median():.2f} °C)", cbar_label="ΔT (°C)", vmin=1.35, vmax=1.80, ticks=[1.35, 1.46, 1.57, 1.68, 1.80], fmt="+%.2f°"),
        dict(values=df_cell["SSP585_dT_C"], cmap="YlOrRd", title=f"SSP5-8.5 ΔT (Med +{df_cell['SSP585_dT_C'].median():.2f} °C)", cbar_label="ΔT (°C)", vmin=2.00, vmax=2.68, ticks=[2.00, 2.17, 2.34, 2.51, 2.68], fmt="+%.2f°"),
    ])

    save_map("map04.png", "Wadi Mekerra Basin: Absolute Mean Annual Temperature Across Climate Scenarios (°C)", [
        dict(values=df_cell["T_base_C"], cmap="YlOrRd", title=f"Baseline (Mean {df_cell['T_base_C'].mean():.2f} °C)", cbar_label="T (°C)", vmin=13.8, vmax=19.5, ticks=[14.0, 15.4, 16.8, 18.1, 19.5], fmt="%.1f°"),
        dict(values=df_cell["T_SSP245"], cmap="YlOrRd", title=f"SSP2-4.5 (Mean {df_cell['T_SSP245'].mean():.2f} °C)", cbar_label="T (°C)", vmin=13.8, vmax=19.5, ticks=[14.0, 15.4, 16.8, 18.1, 19.5], fmt="%.1f°"),
        dict(values=df_cell["T_SSP585"], cmap="YlOrRd", title=f"SSP5-8.5 (Mean {df_cell['T_SSP585'].mean():.2f} °C)", cbar_label="T (°C)", vmin=13.8, vmax=19.5, ticks=[14.0, 15.4, 16.8, 18.1, 19.5], fmt="%.1f°"),
    ])

    save_map("map05.png", "Wadi Mekerra Basin: Baseline Thornthwaite PET (1985–2014) and Like-for-Like Projected ΔPET (%)", [
        dict(values=df_cell["PET_Th_base_mm_yr"], cmap="Oranges", title="Baseline PET (1985–2014)", cbar_label="PET (mm/yr)", vmin=740, vmax=885, ticks=[740, 775, 810, 845, 885], fmt="%.0f"),
        dict(values=df_cell["SSP245_dPET_pct"], cmap="OrRd", title=f"SSP2-4.5 ΔPET (Mean +{df_cell['SSP245_dPET_pct'].mean():.1f}%)", cbar_label="ΔPET (%)", vmin=9.5, vmax=13.0, ticks=[9.5, 10.4, 11.2, 12.1, 13.0], fmt="+%.1f%%"),
        dict(values=df_cell["SSP585_dPET_pct"], cmap="OrRd", title=f"SSP5-8.5 ΔPET (Mean +{df_cell['SSP585_dPET_pct'].mean():.1f}%)", cbar_label="ΔPET (%)", vmin=15.8, vmax=20.6, ticks=[16.0, 17.1, 18.2, 19.4, 20.5], fmt="+%.1f%%"),
    ])

    save_map("map06.png", "Wadi Mekerra Basin: Absolute Annual Evaporative Demand (Thornthwaite PET, mm/yr)", [
        dict(values=df_cell["PET_Th_base_mm_yr"], cmap="OrRd", title=f"Baseline (Mean {df_cell['PET_Th_base_mm_yr'].mean():.1f} mm/yr)", cbar_label="PET (mm/yr)", vmin=740, vmax=1050, ticks=[740, 815, 895, 970, 1050], fmt="%.0f"),
        dict(values=df_cell["PET_SSP245"], cmap="OrRd", title=f"SSP2-4.5 (Mean {df_cell['PET_SSP245'].mean():.1f} mm/yr)", cbar_label="PET (mm/yr)", vmin=740, vmax=1050, ticks=[740, 815, 895, 970, 1050], fmt="%.0f"),
        dict(values=df_cell["PET_SSP585"], cmap="OrRd", title=f"SSP5-8.5 (Mean {df_cell['PET_SSP585'].mean():.1f} mm/yr)", cbar_label="PET (mm/yr)", vmin=740, vmax=1050, ticks=[740, 815, 895, 970, 1050], fmt="%.0f"),
    ])

    save_map("map07.png", "Wadi Mekerra Basin: Fu–Budyko (ω = 2.6) Baseline Runoff and Like-for-Like Projected ΔQ (%)", [
        dict(values=df_cell["Q_Th_base_mm_yr"], cmap="PuBuGn", title="Baseline Q (1985–2014)", cbar_label="Q (mm/yr)", vmin=29, vmax=100, ticks=[30, 47, 65, 82, 100], fmt="%.0f"),
        dict(values=df_cell["SSP245_dQ_pct"], cmap="RdYlBu", title=f"SSP2-4.5 ΔQ (Mean {df_cell['SSP245_dQ_pct'].mean():.1f}%)", cbar_label="ΔQ (%)", vmin=-48.0, vmax=-28.0, ticks=[-48, -43, -38, -33, -28], fmt="%.0f%%"),
        dict(values=df_cell["SSP585_dQ_pct"], cmap="RdYlBu", title=f"SSP5-8.5 ΔQ (Mean {df_cell['SSP585_dQ_pct'].mean():.1f}%)", cbar_label="ΔQ (%)", vmin=-67.0, vmax=-55.0, ticks=[-67, -64, -61, -58, -55], fmt="%.0f%%"),
    ])

    save_map("map08.png", "Wadi Mekerra Basin: Absolute Annual Water Yield Q (Thornthwaite Fu–Budyko, mm/yr)", [
        dict(values=df_cell["Q_Th_base_mm_yr"], cmap="PuBuGn", title=f"Baseline (Mean {df_cell['Q_Th_base_mm_yr'].mean():.1f} mm/yr)", cbar_label="Q (mm/yr)", vmin=10, vmax=100, ticks=[10, 32, 55, 78, 100], fmt="%.0f"),
        dict(values=df_cell["Q_SSP245"], cmap="PuBuGn", title=f"SSP2-4.5 (Mean {df_cell['Q_SSP245'].mean():.1f} mm/yr)", cbar_label="Q (mm/yr)", vmin=10, vmax=100, ticks=[10, 32, 55, 78, 100], fmt="%.0f"),
        dict(values=df_cell["Q_SSP585"], cmap="PuBuGn", title=f"SSP5-8.5 (Mean {df_cell['Q_SSP585'].mean():.1f} mm/yr)", cbar_label="Q (mm/yr)", vmin=10, vmax=100, ticks=[10, 32, 55, 78, 100], fmt="%.0f"),
    ])

    save_map("map09.png", "Wadi Mekerra Basin: UNESCO Aridity Index (AI = P / PET) Poleward Shift", [
        dict(values=df_cell["AI_base"], cmap="YlGnBu", title=f"Baseline AI (Mean {df_cell['AI_base'].mean():.3f})", cbar_label="AI (P / PET)", vmin=0.24, vmax=0.68, ticks=[0.25, 0.36, 0.47, 0.58, 0.68], fmt="%.2f"),
        dict(values=df_cell["AI_SSP245"], cmap="YlGnBu", title=f"SSP2-4.5 AI (Mean {df_cell['AI_SSP245'].mean():.3f})", cbar_label="AI (P / PET)", vmin=0.24, vmax=0.68, ticks=[0.25, 0.36, 0.47, 0.58, 0.68], fmt="%.2f"),
        dict(values=df_cell["AI_SSP585"], cmap="YlGnBu", title=f"SSP5-8.5 AI (Mean {df_cell['AI_SSP585'].mean():.3f})", cbar_label="AI (P / PET)", vmin=0.24, vmax=0.68, ticks=[0.25, 0.36, 0.47, 0.58, 0.68], fmt="%.2f"),
    ])

    save_map("map10.png", "Wadi Mekerra Basin: Climatic Water Deficit (P − PET) and Fixed-PET Runoff Elasticity (ε_P)", [
        dict(values=df_cell["CWD_base"], cmap="YlOrBr_r", title=f"Baseline Deficit (Mean {df_cell['CWD_base'].mean():.1f} mm/yr)", cbar_label="P − PET (mm/yr)", vmin=-760, vmax=-230, ticks=[-750, -620, -490, -360, -230], fmt="%.0f"),
        dict(values=df_cell["CWD_SSP585"], cmap="YlOrBr_r", title=f"SSP5-8.5 Deficit (Mean {df_cell['CWD_SSP585'].mean():.1f} mm/yr)", cbar_label="P − PET (mm/yr)", vmin=-760, vmax=-230, ticks=[-750, -620, -490, -360, -230], fmt="%.0f"),
        dict(values=df_cell["SSP245_FixedPET_Eps_P"], cmap="viridis_r", title=f"Fixed-PET Runoff Elasticity ε_P (Mean {df_cell['SSP245_FixedPET_Eps_P'].mean():.2f})", cbar_label="ε_P (ΔQ|_PET / ΔP)", vmin=2.0, vmax=2.7, ticks=[2.0, 2.18, 2.35, 2.52, 2.7], fmt="%.2f"),
    ])


if __name__ == "__main__":
    make_workflow_figure()
    make_design_change_heatmap()
    make_design_bars_si()
    make_drought_figure()
    make_compound_figure()
    make_runoff_figure()
    make_synthesis_figure()
    make_all_voronoi_maps()
    print("ALL V4 PUBLICATION FIGURES & MAPS GENERATED SUCCESSFULLY.")
