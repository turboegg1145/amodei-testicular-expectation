#!/usr/bin/env python3
"""
Master reproducible pipeline for computing Dario Gabriele Amodei's
residual native testicular mathematical expectation E[N(2026-12-03) | E].

Outputs:
  - results/summary_results.json
  - results/table_subtypes.csv
  - results/table_models.csv
  - results/table_sensitivity.csv
  - figures/fig1..fig6.{svg,png}
  - paper/amodei_testicular_expectation.pdf (if paper/.typ exists)
"""

import os
import sys
import json
import time
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.clinical_params import SUBJECT_META, SUBTYPE_IDS, SUBTYPE_LABELS_ZH
from src.bayesian_model import evaluate_analytical, compute_markov_trajectory
from src.monte_carlo import (
    run_hierarchical_mc,
    run_sensitivity_analysis,
    compute_likelihood_surface,
)
from src.generate_figures import (
    plot_fig1_subtypes,
    plot_fig2_pmf_and_ci,
    plot_fig3_mctc_hazard,
    plot_fig4_markov_trajectory,
    plot_fig5_sensitivity,
    plot_fig6_likelihood_surface,
)


def main() -> None:
    t_start = time.time()
    results_dir = os.path.join(ROOT, "results")
    figures_dir = os.path.join(ROOT, "figures")
    paper_dir = os.path.join(ROOT, "paper")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    print("=" * 76)
    print("  Bayesian Clinical-Epidemiological Pipeline: E[N(2026-12-03) | E]")
    print("=" * 76)

    # 1. Exact Closed-Form Analytical Evaluations (M0, M1, M2, M3)
    variants = ["M0_naive", "M1_clinical", "M2_journalistic", "M3_academic_bayarea"]
    analytical_all = {}
    for v in variants:
        analytical_all[v] = evaluate_analytical(v)
        r = analytical_all[v]
        print(
            f"[Analytical] {v:20s} | E_anat = {r['E_anat']:.6f} | E_func = {r['E_func']:.6f} "
            f"| PMF = [{r['pmf'][0]*100:.3f}%, {r['pmf'][1]*100:.3f}%, {r['pmf'][2]*100:.3f}%, {r['pmf'][3]*100:.4f}%]"
        )

    # 2. Hierarchical Bayesian Monte Carlo (N = 1,000,000 per model)
    n_mc = 1_000_000
    mc_all = {}
    for idx, v in enumerate(["M1_clinical", "M2_journalistic", "M3_academic_bayarea"]):
        print(f"\n[Monte Carlo] Running N = {n_mc:,} hierarchical draws for {v}...")
        mc_res = run_hierarchical_mc(n_samples=n_mc, variant=v, seed=20261203 + idx * 100)
        mc_all[v] = mc_res
        s = mc_res["E_anat_summary"]
        sf = mc_res["E_func_summary"]
        print(
            f"  -> E_anat mean = {s['mean']:.6f} (SD = {s['sd']:.6f}), "
            f"95% CrI = [{s['q025']:.6f}, {s['q975']:.6f}], "
            f"P(E>1) = {mc_res['prob_E_gt_1']*100:.2f}%"
        )
        print(
            f"  -> E_func mean = {sf['mean']:.6f}, 95% CrI = [{sf['q025']:.6f}, {sf['q975']:.6f}]"
        )
        print(
            f"  -> Discrete Microsim (N=1M) mean = {mc_res['microsim_mean']:.6f} "
            f"(PMF: {[round(x*100, 3) for x in mc_res['microsim_pmf']]})"
        )

    # 3. Continuous-Time Markov Trajectories (2014.5 -> 2053.0)
    print("\n[Markov ODE] Integrating continuous-time state trajectories (2014–2053)...")
    traj_map = {
        v: compute_markov_trajectory(v, t_max=38.5, n_steps=386)
        for v in ["M0_naive", "M1_clinical", "M3_academic_bayarea"]
    }
    for v in ["M1_clinical", "M3_academic_bayarea"]:
        tr = traj_map[v]
        i_2026 = int(np.argmin(np.abs(tr["years"] - 2026.92)))
        i_2034 = int(np.argmin(np.abs(tr["years"] - 2034.5)))
        i_2053 = -1
        print(
            f"  -> {v:20s}: E(2014.5)={tr['E_t'][0]:.5f}, E(2026.12)={tr['E_t'][i_2026]:.5f}, "
            f"E(2034.5)={tr['E_t'][i_2034]:.5f}, E(2053.0)={tr['E_t'][i_2053]:.5f}"
        )

    # 4. Global Sensitivity Analysis (Tornado + PRCC + Sobol S1)
    print("\n[Sensitivity] Running Tornado, PRCC (N=120k), and Sobol S1 (N=50k)...")
    sens_m1 = run_sensitivity_analysis("M1_clinical", n_mc=120_000, seed=202699)
    for r in sens_m1["rows"][:8]:
        print(
            f"  -> {r['key']:26s} | S1 = {r['sobol_S1']*100:5.2f}% | PRCC = {r['prcc']:+.3f} "
            f"| Tornado swing = {r['swing']:.5f}"
        )

    # 5. 2D Journalistic-Silence vs No-Surgery Likelihood Surface
    print("\n[Surface] Computing 2D Bayesian phase diagram...")
    surf = compute_likelihood_surface()

    # 6. Export CSV tables & JSON Single-Source-of-Truth
    # Table 1: Subtype Bayesian Updating (M1)
    df_sub = pd.DataFrame([
        {
            "subtype_id": z,
            "label_zh": SUBTYPE_LABELS_ZH[z],
            "prior_pct": analytical_all["M1_clinical"]["prior_z"][z] * 100.0,
            "posterior_pct": analytical_all["M1_clinical"]["post_z"][z] * 100.0,
            "bayes_factor": analytical_all["M1_clinical"]["post_z"][z] / analytical_all["M1_clinical"]["prior_z"][z],
        }
        for z in SUBTYPE_IDS
    ])
    df_sub.to_csv(os.path.join(results_dir, "table_subtypes.csv"), index=False)

    # Table 2: Multi-model comparison
    model_rows = []
    for v in variants:
        a = analytical_all[v]
        row = {
            "model": v,
            "E_anat_point": a["E_anat"],
            "E_func_point": a["E_func"],
            "SD_anat_aleatory": a["SD_anat"],
            "P0_pct": a["pmf"][0] * 100.0,
            "P1_pct": a["pmf"][1] * 100.0,
            "P2_pct": a["pmf"][2] * 100.0,
            "P3_pct": a["pmf"][3] * 100.0,
            "MCTC_12y_pct": a["weighted_mctc_12y"] * 100.0,
        }
        if v in mc_all:
            s = mc_all[v]["E_anat_summary"]
            sf = mc_all[v]["E_func_summary"]
            row.update({
                "MC_E_anat_mean": s["mean"],
                "MC_E_anat_sd": s["sd"],
                "MC_CrI95_low": s["q025"],
                "MC_CrI95_high": s["q975"],
                "MC_P_E_gt_1_pct": mc_all[v]["prob_E_gt_1"] * 100.0,
                "MC_E_func_mean": sf["mean"],
            })
        model_rows.append(row)
    pd.DataFrame(model_rows).to_csv(os.path.join(results_dir, "table_models.csv"), index=False)

    # Table 3: Sensitivity summary
    pd.DataFrame(sens_m1["rows"]).to_csv(os.path.join(results_dir, "table_sensitivity.csv"), index=False)

    # Export clean JSON (excluding large numpy plot arrays)
    summary_json = {
        "subject": SUBJECT_META,
        "analytical": analytical_all,
        "monte_carlo": {
            k: {mk: mv for mk, mv in v.items() if not mk.endswith("_plot")}
            for k, v in mc_all.items()
        },
        "markov_milestones": {
            v: {
                "E_2014_5": float(traj_map[v]["E_t"][0]),
                "E_2026_12": float(traj_map[v]["E_t"][int(np.argmin(np.abs(traj_map[v]["years"] - 2026.92)))]),
                "E_2034_5": float(traj_map[v]["E_t"][int(np.argmin(np.abs(traj_map[v]["years"] - 2034.5)))]),
                "E_2044_5": float(traj_map[v]["E_t"][int(np.argmin(np.abs(traj_map[v]["years"] - 2044.5)))]),
                "E_2053_0": float(traj_map[v]["E_t"][-1]),
                "P0_2053_0": float(traj_map[v]["p0"][-1]),
                "P2_2053_0": float(traj_map[v]["p2"][-1]),
            }
            for v in ["M0_naive", "M1_clinical", "M3_academic_bayarea"]
        },
        "sensitivity": sens_m1,
    }
    with open(os.path.join(results_dir, "summary_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    # 7. Generate all 6 publication-grade vector figures
    print("\n[Figures] Generating 6 vector figures (SVG + 300 DPI PNG)...")
    plot_fig1_subtypes(analytical_all["M1_clinical"], figures_dir)
    plot_fig2_pmf_and_ci(analytical_all, mc_all, figures_dir)
    plot_fig3_mctc_hazard(figures_dir)
    plot_fig4_markov_trajectory(traj_map, figures_dir)
    plot_fig5_sensitivity(sens_m1, figures_dir)
    plot_fig6_likelihood_surface(surf, analytical_all, figures_dir)
    print("  -> All 6 figures written to figures/")

    # 8. Compile Typst PDF if source exists
    typ_path = os.path.join(paper_dir, "amodei_testicular_expectation.typ")
    pdf_path = os.path.join(paper_dir, "amodei_testicular_expectation.pdf")
    if os.path.exists(typ_path):
        import typst
        print(f"\n[Typst] Compiling {typ_path} -> {pdf_path} ...")
        typst.compile(typ_path, output=pdf_path, root=ROOT)
        import pymupdf
        doc = pymupdf.open(pdf_path)
        print(f"  -> Compiled PDF successfully: {len(doc)} pages!")
        doc.close()

    print(f"\nDone in {time.time() - t_start:.2f} s.")


if __name__ == "__main__":
    main()
