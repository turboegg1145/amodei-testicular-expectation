"""
Publication-grade vector figure generation (SVG with embedded font paths + 300 DPI PNG)
for the academic paper on Dario Amodei's residual testicular mathematical expectation.
"""

import os
from typing import Dict, Any
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.stats import gaussian_kde

from src.clinical_params import (
    SUBJECT_META,
    SUBTYPE_IDS,
    SUBTYPE_SHORT_ZH,
    get_baseline_params,
)
from src.bayesian_model import weibull_fraction_elapsed


# Harmonious academic palette (colorblind-safe)
C_NAVY = "#1B365D"
C_TEAL = "#2A7B88"
C_RUST = "#C85A32"
C_GOLD = "#D49B2A"
C_PLUM = "#6D4C7D"
C_SLATE = "#5B6770"
C_LIGHT = "#EDF2F7"
C_GREEN = "#2E7D5B"


def configure_matplotlib() -> None:
    """Configure clean academic typography with guaranteed CJK glyph paths in SVG."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "svg.fonttype": "path",       # Vectorize glyphs for 100% consistent Typst rendering
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.edgecolor": "#333F48",
        "axes.linewidth": 0.85,
        "axes.labelsize": 10.0,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
        "grid.color": "#D8DEE6",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _save_fig(fig: plt.Figure, out_dir: str, stem: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f"{stem}.svg"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, f"{stem}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_subtypes(analytical_m1: Dict[str, Any], out_dir: str) -> None:
    """Figure 1: Bayesian updating of 7 latent 2014 clinical subtypes (Prior -> Posterior & Bayes Factors)."""
    configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    labels = [SUBTYPE_SHORT_ZH[z] for z in SUBTYPE_IDS]
    prior = np.array([analytical_m1["prior_z"][z] for z in SUBTYPE_IDS]) * 100.0
    post = np.array([analytical_m1["post_z"][z] for z in SUBTYPE_IDS]) * 100.0
    bf = (post / np.maximum(prior, 1e-9))

    y = np.arange(len(SUBTYPE_IDS))[::-1]
    h = 0.36

    # Panel A: Grouped horizontal bars (Prior vs Posterior)
    bars_pr = ax1.barh(y + h / 2, prior, height=h, color="#9EB3C8", edgecolor=C_NAVY, linewidth=0.5, label="年龄31岁先验 P(Z)")
    bars_po = ax1.barh(y - h / 2, post, height=h, color=C_NAVY, edgecolor="#0E1D33", linewidth=0.5, label="条件后验 P(Z | 化疗, 12.4年生存)")

    for bar, val in zip(bars_pr, prior):
        ax1.text(val + 0.7, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", ha="left", fontsize=7.8, color=C_SLATE)
    for bar, val in zip(bars_po, post):
        ax1.text(val + 0.7, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_NAVY)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0, 50)
    ax1.set_xlabel("亚型概率占比 (%)")
    ax1.set_title("(A) 2014年潜临床亚型贝叶斯更新 (Prior → Posterior)")
    ax1.grid(axis="x", alpha=0.7)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Log2 Bayes Factor (information gain from chemotherapy + survival conditioning)
    log2_bf = np.log2(np.maximum(bf, 1e-6))
    colors_bf = [C_RUST if v > 0 else C_TEAL for v in log2_bf]
    ax2.axvline(0.0, color="#222222", linewidth=1.0, linestyle="-")
    bars_bf = ax2.barh(y, log2_bf, height=0.52, color=colors_bf, alpha=0.88, edgecolor="#222222", linewidth=0.5)

    for bar, val, raw_bf in zip(bars_bf, log2_bf, bf):
        if val >= 0:
            ax2.text(val + 0.08, bar.get_y() + bar.get_height() / 2, f"×{raw_bf:.2f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_RUST)
        else:
            ax2.text(val - 0.08, bar.get_y() + bar.get_height() / 2, f"×{raw_bf:.2f}", va="center", ha="right", fontsize=8.0, fontweight="bold", color=C_TEAL)

    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(-4.2, 2.2)
    ax2.set_xlabel(r"对数贝叶斯因子 $\log_2[P(Z \mid \mathcal{E}) / P(Z)]$")
    ax2.set_title("(B) “接受化疗+12.4年生存”证据更新倍率")
    ax2.grid(axis="x", alpha=0.7)

    fig.tight_layout(w_pad=1.8)
    _save_fig(fig, out_dir, "fig1_bayesian_subtypes")


def plot_fig2_pmf_and_ci(
    analytical_all: Dict[str, Dict[str, Any]],
    mc_all: Dict[str, Dict[str, Any]],
    out_dir: str,
) -> None:
    """Figure 2: Posterior PMF (log scale) and Epistemic KDE distributions across models."""
    configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Posterior PMF P(N=0,1,2,3) on log10 scale
    states = np.arange(4)
    w = 0.25
    m_list = [
        ("M1_clinical", "M1 基准临床模型", C_NAVY),
        ("M2_journalistic", "M2 媒体沉默贝叶斯模型", C_TEAL),
        ("M3_academic_bayarea", "M3 湾区顶级学术中心模型", C_RUST),
    ]
    offsets = [-w, 0.0, w]
    for (mkey, mlabel, col), off in zip(m_list, offsets):
        pmf = np.array(analytical_all[mkey]["pmf"]) * 100.0
        bars = ax1.bar(states + off, np.maximum(pmf, 1e-4), width=w, color=col, alpha=0.9, edgecolor="#222222", linewidth=0.45, label=mlabel)
        for idx, (bar, val) in enumerate(zip(bars, pmf)):
            if idx == 1:
                ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.18, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.9, rotation=40, color=col, fontweight="bold")
            elif idx in (0, 2):
                ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.20, f"{val:.2f}%", ha="center", va="bottom", fontsize=6.8, rotation=45, color=col)

    ax1.set_yscale("log")
    ax1.set_ylim(5e-4, 420)
    ax1.set_xticks(states)
    ax1.set_xticklabels(["N = 0\n(双侧缺失)", "N = 1\n(孤立单睾)", "N = 2\n(双侧保留)", "N = 3\n(多睾畸形)"])
    ax1.set_ylabel("后验概率 P(N = k | E) (%，对数坐标)")
    ax1.set_title("(A) 2026年12月剩余原生睾丸数量后验分布 (PMF)")
    ax1.grid(axis="y", which="both", alpha=0.55)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    # Panel B: Epistemic KDE of E[N_anat] across 1M Monte Carlo ensemble
    x_grid = np.linspace(0.976, 1.030, 400)
    ax2.axvline(1.000, color="#222222", linestyle="--", linewidth=1.2, label="临界基准线 E[N] = 1.000")

    max_dens = 0.0
    for mkey, mlabel, col in m_list:
        samp = mc_all[mkey]["E_anat_sample_plot"]
        kde = gaussian_kde(samp, bw_method=0.22)
        dens = kde(x_grid)
        max_dens = max(max_dens, float(np.max(dens)))
        summ = mc_all[mkey]["E_anat_summary"]
        ax2.plot(x_grid, dens, color=col, linewidth=2.0, label=f"{mlabel}: {summ['mean']:.4f} (95% CrI: [{summ['q025']:.4f}, {summ['q975']:.4f}])")
        ax2.fill_between(x_grid, 0, dens, color=col, alpha=0.14)

    # Add M0 (Naive) and M4 (Functional M1) vertical markers
    e_m0 = analytical_all["M0_naive"]["E_anat"]
    e_m4 = mc_all["M1_clinical"]["E_func_summary"]["mean"]
    ax2.axvline(e_m0, color=C_SLATE, linestyle=":", linewidth=1.6, label=f"M0 朴素教材模型: {e_m0:.4f}")
    ax2.axvline(e_m4, color=C_GOLD, linestyle="-.", linewidth=1.6, label=f"M4 功能实质体积期望 (M1): {e_m4:.4f}")

    ax2.set_xlim(0.976, 1.030)
    ax2.set_ylim(0, max_dens * 1.48)
    ax2.set_xlabel("数学期望 E[N(2026.12) | E] (枚)")
    ax2.set_ylabel("认识不确定性后验概率密度")
    ax2.set_title("(B) 100万次分层蒙特卡洛期望后验分布与多模型对比")
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.3)

    fig.tight_layout(w_pad=1.8)
    _save_fig(fig, out_dir, "fig2_pmf_and_epistemic_ci")


def plot_fig3_mctc_hazard(out_dir: str) -> None:
    """Figure 3: Calibrated Weibull MCTC cumulative incidence & hazard by cisplatin intensity."""
    configure_matplotlib()
    p = get_baseline_params("M1_clinical")
    t = np.linspace(0.01, 20.0, 400)
    H20 = -np.log(1.0 - p.cum20_mctc_sem_surg)
    frac = weibull_fraction_elapsed(t, p.mctc_weibull_k, p.mctc_weibull_scale, t_ref=20.0)
    cdf20 = 1.0 - np.exp(-((20.0 / p.mctc_weibull_scale) ** p.mctc_weibull_k))
    weib_pdf = (p.mctc_weibull_k / p.mctc_weibull_scale) * ((t / p.mctc_weibull_scale) ** (p.mctc_weibull_k - 1.0)) * np.exp(-((t / p.mctc_weibull_scale) ** p.mctc_weibull_k))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    curves = [
        ("仅手术监测 (精原无化疗对照, HR=1.00)", 1.00, C_RUST, "-"),
        ("I期精原辅助卡铂/挽救化疗 (HR=0.76)", p.hr_chemo_stage1_sem, C_GOLD, "--"),
        ("II/III期精原3–4周期BEP / I期非精原BEP (HR=0.48)", p.hr_chemo_stage23, C_NAVY, "-"),
        ("II/III期非精原3–4周期BEP/EP (综合HR=0.36)", p.hr_mctc_nsgct_vs_sem * p.hr_chemo_stage23, C_PLUM, ":"),
    ]

    dt_eval = SUBJECT_META["followup_years"]
    for label, hr, col, ls in curves:
        ci = (1.0 - np.exp(-H20 * hr * frac)) * 100.0
        ax1.plot(t, ci, color=col, linestyle=ls, linewidth=2.1, label=label)
        h_inst = H20 * hr * (weib_pdf / cdf20) * 1000.0  # per 1,000 person-years
        ax2.plot(t, h_inst, color=col, linestyle=ls, linewidth=2.1, label=label)

    # Overlay empirical benchmark reference points (Fosså JNCI 2005 & Hellesnes JCO 2021)
    ax1.scatter([15.0], [1.90], color="#111111", marker="D", s=46, zorder=6, label="Fosså (JNCI 2005, SEER全体15年=1.9%)")
    ax1.scatter([20.0], [1.70], color=C_GREEN, marker="s", s=48, zorder=6, label="Hellesnes (JCO 2021, ≥30岁化疗20年=1.7%)")

    ax1.axvline(dt_eval, color="#333333", linestyle="--", linewidth=1.1)
    ax1.annotate("2026年12月\n(Δt = 12.39年)", xy=(dt_eval, 2.24), xytext=(13.6, 2.52),
                 arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9), fontsize=8.2, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#8896A6", alpha=0.9))

    ax1.set_xlim(0, 20.8)
    ax1.set_ylim(0, 3.05)
    ax1.set_xlabel("初次确诊后随访时间 Δt (年)")
    ax1.set_ylabel("异时对侧睾丸癌累积发病率 (%)")
    ax1.set_title("(A) 异时对侧睾丸癌 (MCTC) 20年累积发病曲线与文献校准")
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.94)

    # Panel B: Instantaneous Weibull hazard function
    ax2.axvline(6.2, color=C_SLATE, linestyle=":", linewidth=1.1)
    ax2.text(6.45, 2.38, "文献中位潜伏期\n6.2年 (Hellesnes 2021)", fontsize=7.8, color=C_SLATE)
    ax2.axvline(dt_eval, color="#333333", linestyle="--", linewidth=1.1)
    ax2.axvspan(0, dt_eval, color=C_LIGHT, alpha=0.65, zorder=0)
    ax2.text(1.6, 0.14, "已度过窗口 (2014–2026)\n占20年总风险 ~81%", fontsize=8.0, color=C_NAVY, fontweight="bold")

    ax2.set_xlim(0, 20.0)
    ax2.set_ylim(0, 2.75)
    ax2.set_xlabel("初次确诊后随访时间 Δt (年)")
    ax2.set_ylabel(r"瞬时风险率 $h_{\mathrm{MCTC}}(t)$ (每千人年)")
    ax2.set_title("(B) 威布尔瞬时风险率函数与顺铂剂量保护效应")
    ax2.grid(True, alpha=0.6)

    fig.tight_layout(w_pad=1.8)
    _save_fig(fig, out_dir, "fig3_mctc_hazard_cisplatin")


def plot_fig4_markov_trajectory(traj_map: Dict[str, Dict[str, np.ndarray]], out_dir: str) -> None:
    """Figure 4: Continuous-time Markov chain trajectory 2014 -> 2053 (age 31.5 -> 70.0)."""
    configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    t_m1 = traj_map["M1_clinical"]
    t_m3 = traj_map["M3_academic_bayarea"]
    t_m0 = traj_map["M0_naive"]

    # Panel A: E[N(t)] trajectory
    ax1.axvspan(2014.5, 2026.92, color="#EBF3F9", alpha=0.65, label="已观测历史窗口 (2014–2026)")
    ax1.axhline(1.000, color="#555555", linestyle=":", linewidth=1.0)
    ax1.plot(t_m1["years"], t_m1["E_t"], color=C_NAVY, linewidth=2.2, label="M1 基准临床模型 E[N(t)]")
    ax1.plot(t_m3["years"], t_m3["E_t"], color=C_RUST, linewidth=2.0, linestyle="--", label="M3 湾区学术中心模型 E[N(t)]")
    ax1.plot(t_m0["years"], t_m0["E_t"], color=C_SLATE, linewidth=1.7, linestyle="-.", label="M0 朴素教材模型 E[N(t)]")

    idx_now = int(np.argmin(np.abs(t_m1["years"] - 2026.92)))
    ax1.axvline(2026.92, color="#222222", linestyle="--", linewidth=1.1)
    ax1.scatter([2026.92, 2026.92], [t_m1["E_t"][idx_now], t_m3["E_t"][idx_now]], color=[C_NAVY, C_RUST], s=42, zorder=6)
    ax1.annotate(f"2026.12 (43.9岁)\nM1: {t_m1['E_t'][idx_now]:.4f} | M3: {t_m3['E_t'][idx_now]:.4f}", xy=(2026.92, t_m1["E_t"][idx_now]),
                 xytext=(2031.2, t_m1["E_t"][idx_now] + 0.0065),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.9), fontsize=7.9, fontweight="bold", color=C_NAVY,
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_NAVY, alpha=0.9))

    ax1.set_xlim(2014.5, 2053.0)
    ax1.set_ylim(0.975, 1.022)
    ax1.set_xlabel("公历年份 (对应年龄 31.5 → 70.0 岁)")
    ax1.set_ylabel("剩余原生睾丸数学期望 E[N(t)]")
    ax1.set_title("(A) 连续时间非齐次马尔可夫演化轨迹 (2014–2053)")
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    # Secondary top axis for age
    ax1_top = ax1.twiny()
    ax1_top.set_xlim(31.5, 70.0)
    ax1_top.set_xlabel("达里奥年龄 (岁)", fontsize=8.8, color=C_SLATE)
    ax1_top.tick_params(labelsize=8.0, colors=C_SLATE)
    ax1_top.spines["top"].set_visible(True)
    ax1_top.spines["top"].set_color("#8896A6")

    # Panel B: Tail probabilities P(N=0) vs P(N=2) over time for M1 & M3
    ax2.axvline(2026.92, color="#222222", linestyle="--", linewidth=1.1)
    ax2.plot(t_m1["years"], t_m1["p2"] * 100.0, color=C_TEAL, linewidth=2.1, label="M1 上尾概率 P(N=2) [保睾/免手术/EGCT]")
    ax2.plot(t_m1["years"], t_m1["p0"] * 100.0, color=C_RUST, linewidth=2.1, label="M1 下尾概率 P(N=0) [双侧癌/MCTC]")
    ax2.plot(t_m3["years"], t_m3["p2"] * 100.0, color=C_TEAL, linewidth=1.6, linestyle="--", alpha=0.85, label="M3 上尾概率 P(N=2)")
    ax2.plot(t_m3["years"], t_m3["p0"] * 100.0, color=C_RUST, linewidth=1.6, linestyle="--", alpha=0.85, label="M3 下尾概率 P(N=0)")

    ax2.set_xlim(2014.5, 2053.0)
    ax2.set_ylim(0.3, 2.5)
    ax2.set_xlabel("公历年份")
    ax2.set_ylabel("尾部状态概率 (%)")
    ax2.set_title("(B) 上下尾部概率博弈：P(N=2) 衰减 vs P(N=0) 累积")
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(w_pad=1.8)
    _save_fig(fig, out_dir, "fig4_markov_trajectory_2014_2053")


def plot_fig5_sensitivity(sens: Dict[str, Any], out_dir: str) -> None:
    """Figure 5: One-way Tornado + Global PRCC & Sobol S1 variance decomposition."""
    from matplotlib.patches import Patch
    configure_matplotlib()
    rows = sens["rows"][:10]  # Top 10 drivers
    base_E = sens["base_E"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8), gridspec_kw={"width_ratios": [1.2, 1.0]})

    y = np.arange(len(rows))[::-1]
    labels = [r["label"].split(" (")[0] for r in rows]

    # Panel A: Tornado diagram
    ax1.axvline(base_E, color="#222222", linewidth=1.1, linestyle="-")
    ax1.axvline(1.000, color=C_SLATE, linewidth=1.0, linestyle=":")

    for idx, r in enumerate(rows):
        yi = y[idx]
        high_v = max(r["E_at_q05"], r["E_at_q95"])
        if r["E_at_q05"] < base_E:
            ax1.barh(yi, base_E - r["E_at_q05"], left=r["E_at_q05"], height=0.56, color=C_TEAL, alpha=0.88, edgecolor="#1F2933", linewidth=0.4)
            ax1.barh(yi, r["E_at_q95"] - base_E, left=base_E, height=0.56, color=C_RUST, alpha=0.88, edgecolor="#1F2933", linewidth=0.4)
        else:
            ax1.barh(yi, base_E - r["E_at_q95"], left=r["E_at_q95"], height=0.56, color=C_RUST, alpha=0.88, edgecolor="#1F2933", linewidth=0.4)
            ax1.barh(yi, r["E_at_q05"] - base_E, left=base_E, height=0.56, color=C_TEAL, alpha=0.88, edgecolor="#1F2933", linewidth=0.4)
        ax1.text(high_v + 0.0004, yi, f"Δ={r['swing']:.4f}", va="center", ha="left", fontsize=7.4, color="#222222")

    legend_handles = [
        Patch(facecolor=C_TEAL, edgecolor="#1F2933", linewidth=0.4, label="参数取 5% 分位"),
        Patch(facecolor=C_RUST, edgecolor="#1F2933", linewidth=0.4, label="参数取 95% 分位"),
    ]
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("数学期望 E[N(2026.12)] 单因素扰动区间")
    ax1.set_title("(A) 单因素龙卷风图 (5%–95% 认识分位扰动)")
    ax1.set_xlim(base_E - 0.0115, base_E + 0.0155)
    ax1.grid(axis="x", alpha=0.6)
    ax1.legend(handles=legend_handles, loc="lower right", fontsize=7.8, frameon=True, facecolor="white")

    # Panel B: Sobol S1 (%) and PRCC
    s1_pct = np.array([r["sobol_S1"] * 100.0 for r in rows])
    prcc = np.array([r["prcc"] for r in rows])
    ax2.barh(y, s1_pct, height=0.56, color=C_NAVY, alpha=0.88, edgecolor="#10223A", linewidth=0.4, label=r"一阶 Sobol 方差贡献 $S_1$ (%)")

    for yi, s_val, pr_val in zip(y, s1_pct, prcc):
        sign = "+" if pr_val >= 0 else "-"
        ax2.text(s_val + 0.8, yi, f"{s_val:.1f}%  (PRCC={sign}{abs(pr_val):.2f})", va="center", ha="left", fontsize=7.4, color=C_NAVY)

    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, max(s1_pct) * 1.68)
    ax2.set_xlabel(r"总认识方差贡献占比 $S_1$ (%)")
    ax2.set_title("(B) 全局 Sobol 方差分解与偏秩相关系数 (PRCC)")
    ax2.grid(axis="x", alpha=0.6)

    fig.tight_layout(w_pad=1.6)
    _save_fig(fig, out_dir, "fig5_sensitivity_tornado_prcc")


def plot_fig6_likelihood_surface(
    surf: Dict[str, Any],
    analytical_all: Dict[str, Dict[str, Any]],
    out_dir: str,
) -> None:
    """Figure 6: 2D Bayesian phase diagram over journalistic silence ratio vs Stage II/III no-RO rate."""
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(8.6, 4.9))

    rho = surf["rho_grid"]
    p_ns = surf["nosurg_grid"] * 100.0
    Z = surf["E_surface"]

    im = ax.contourf(rho, p_ns, Z, levels=22, cmap="RdYlBu", alpha=0.92)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"后验数学期望 $\mathbb{E}[N(2026.12) \mid \mathcal{E}]$ (枚)", fontsize=9.2)

    # Regular contours
    cs = ax.contour(rho, p_ns, Z, levels=[0.996, 1.004, 1.008, 1.012, 1.016], colors="#3A4754", linewidths=0.75, linestyles="--")
    ax.clabel(cs, inline=True, fmt="%.3f", fontsize=7.8)

    # Highlight the exact E[N] = 1.000 critical boundary!
    cs_crit = ax.contour(rho, p_ns, Z, levels=[1.000], colors="#111111", linewidths=2.4)
    ax.clabel(cs_crit, inline=True, fmt="临界线 E[N] = %.3f", fontsize=8.8)

    # Mark M1, M2, M3 positions (non-overlapping annotations)
    pts = [
        (1.00, 2.00, "M1 (纯临床基准)", C_NAVY, (-0.27, 0.55)),
        (0.45, 2.00, "M2 (媒体沉默更新)", C_TEAL, (-0.22, 0.55)),
        (1.00, 0.90, "M3 (湾区学术中心)", C_RUST, (-0.36, 0.55)),
    ]
    for rx, py, lbl, col, (dx, dy) in pts:
        ax.scatter([rx], [py], marker="*", s=165, color="white", edgecolor="#111111", linewidth=1.2, zorder=8)
        ax.annotate(lbl, xy=(rx, py), xytext=(rx + dx, py + dy),
                    fontsize=8.3, fontweight="bold", color="#111111",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.93),
                    arrowprops=dict(arrowstyle="->", color="#111111", lw=0.95), zorder=9)

    ax.text(0.79, 0.34, "亚单位区\nE[N] < 1.000", fontsize=8.6, fontweight="bold", color="#7B1E1E",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#C85A32", alpha=0.88))
    ax.text(0.14, 3.82, "超单位区\nE[N] > 1.000", fontsize=8.6, fontweight="bold", color="#103766",
            bbox=dict(boxstyle="round,pad=0.25", fc="#F0F7FF", ec="#1B365D", alpha=0.88))

    ax.set_xlabel(r"媒体沉默似然比 $\rho_{\mathrm{MCTC}}$ = P(未报道二次癌 | 2015–2026发生MCTC)")
    ax.set_ylabel(r"II/III期治愈者免睾丸切除率 $p_{\mathrm{noRO}}$ (%)")
    ax.set_title("二维贝叶斯相图：媒体观测似然比与晚期免手术率对 E[N] 的联合影响")
    ax.set_xlim(0.10, 1.03)
    ax.set_ylim(0.20, 4.50)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig6_likelihood_surface")
