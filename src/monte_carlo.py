"""
Hierarchical Bayesian Monte Carlo simulation (N = 1,000,000),
discrete patient-level microsimulation cross-validation,
one-way Tornado sensitivity analysis, Partial Rank Correlation Coefficients (PRCC),
and Saltelli-Jansen First-Order Sobol variance decomposition.
"""

from typing import Dict, Any, List, Tuple
import numpy as np
from scipy.stats import rankdata
from src.clinical_params import (
    SUBJECT_META,
    SUBTYPE_IDS,
    get_baseline_params,
    sample_parameter_ensemble,
)
from src.bayesian_model import (
    _compute_core_vectorized,
    params_to_singleton_ensemble,
)


SENSITIVITY_PARAMS = [
    ("p_nosurg_stage23_nsgct", "II/III期非精原免手术率 (p_noRO,NSGCT)"),
    ("p_nosurg_stage23_sem", "II/III期精原免手术率 (p_noRO,Sem)"),
    ("cum20_mctc_sem_surg", "20年异时对侧癌基准风险 (F20,MCTC)"),
    ("hr_chemo_stage23", "II/III期顺铂保护风险比 (HR_cisplatin)"),
    ("p_ro_given_mctc_solitary", "孤立睾丸MCTC根治切除率 (p_RO|MCTC)"),
    ("pi_Z6_EGCT_Mis", "性腺外生殖细胞瘤误报先验 (pi_EGCT)"),
    ("p_delayed_ro_post_nosurg", "免手术后延迟根治切除率 (p_delRO)"),
    ("pi_Z5_SBTC", "同时性双侧睾丸癌先验 (pi_SBTC)"),
    ("p_bilat_ro_sbtc", "双侧同时性癌双侧根治率 (p_bilatRO)"),
    ("p_tss_stage1", "I期保睾部分切除率 (p_TSS,I)"),
    ("p_pre_monorchism", "2014年前单睾基线概率 (p_pre1)"),
    ("hr_mctc_nsgct_vs_sem", "非精原vs精原对侧风险比 (HR_NSGCT)"),
]


def run_hierarchical_mc(
    n_samples: int = 1_000_000,
    variant: str = "M1_clinical",
    seed: int = 20261203,
) -> Dict[str, Any]:
    """
    Run N = 1,000,000 hierarchical epistemic Monte Carlo draws for a given model variant,
    plus N = 1,000,000 individual discrete trajectory draws to cross-verify the PMF.
    """
    ens = sample_parameter_ensemble(n_samples=n_samples, variant=variant, seed=seed)
    res = _compute_core_vectorized(ens)

    e_anat = res["E_anat"]
    e_func = res["E_func"]
    p0, p1, p2, p3 = res["p0"], res["p1"], res["p2"], res["p3"]

    # Individual discrete microsimulation cross-validation (1 draw per epistemic sample)
    rng = np.random.default_rng(seed + 77)
    u = rng.random(n_samples)
    cdf0 = p0
    cdf1 = p0 + p1
    cdf2 = p0 + p1 + p2
    sim_n = np.where(u < cdf0, 0, np.where(u < cdf1, 1, np.where(u < cdf2, 2, 3)))
    micro_pmf = [float(np.mean(sim_n == k)) for k in range(4)]
    micro_mean = float(np.mean(sim_n))
    micro_sd = float(np.std(sim_n))

    def summarize(arr: np.ndarray) -> Dict[str, float]:
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "sd": float(np.std(arr)),
            "q005": float(np.quantile(arr, 0.005)),
            "q025": float(np.quantile(arr, 0.025)),
            "q050": float(np.quantile(arr, 0.050)),
            "q250": float(np.quantile(arr, 0.250)),
            "q750": float(np.quantile(arr, 0.750)),
            "q950": float(np.quantile(arr, 0.950)),
            "q975": float(np.quantile(arr, 0.975)),
            "q995": float(np.quantile(arr, 0.995)),
        }

    return {
        "variant": variant,
        "n_samples": int(n_samples),
        "E_anat_summary": summarize(e_anat),
        "E_func_summary": summarize(e_func),
        "p0_summary": summarize(p0),
        "p1_summary": summarize(p1),
        "p2_summary": summarize(p2),
        "p3_summary": summarize(p3),
        "weighted_mctc_12y_summary": summarize(res["weighted_mctc_12y"]),
        "prob_E_gt_1": float(np.mean(e_anat > 1.0)),
        "prob_E_lt_1": float(np.mean(e_anat < 1.0)),
        "microsim_pmf": micro_pmf,
        "microsim_mean": micro_mean,
        "microsim_sd": micro_sd,
        # Save thinned arrays (20,000 points) for fast histogram/KDE plotting
        "E_anat_sample_plot": e_anat[:40000].copy(),
        "E_func_sample_plot": e_func[:40000].copy(),
    }


def compute_prcc(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Compute Partial Rank Correlation Coefficients (PRCC) between each column
    of input matrix X (n x p) and output vector y (n,).
    """
    n, p = X.shape
    R = np.column_stack([rankdata(X[:, j]) for j in range(p)] + [rankdata(y)])
    corr = np.corrcoef(R, rowvar=False)
    # Precision matrix (inverse correlation matrix) gives exact partial correlations
    prec = np.linalg.pinv(corr)
    prcc = np.zeros(p, dtype=np.float64)
    for j in range(p):
        denom = np.sqrt(max(prec[j, j] * prec[p, p], 1e-18))
        prcc[j] = -prec[j, p] / denom
    return prcc


def run_sensitivity_analysis(
    variant: str = "M1_clinical",
    n_mc: int = 120_000,
    seed: int = 202699,
) -> Dict[str, Any]:
    """
    Run three complementary global/local sensitivity analyses on E[N_anat]:
      1) One-way deterministic Tornado (5th to 95th epistemic quantile of each parameter)
      2) Partial Rank Correlation Coefficients (PRCC) on n_mc ensemble
      3) First-order Sobol indices (S_i) via Saltelli-Jansen estimator
    """
    ens = sample_parameter_ensemble(n_samples=n_mc, variant=variant, seed=seed)
    res = _compute_core_vectorized(ens)
    y = res["E_anat"]

    # Base deterministic evaluation
    base_p = get_baseline_params(variant)
    base_single = params_to_singleton_ensemble(base_p)
    base_E = float(_compute_core_vectorized(base_single)["E_anat"][0])

    # 1. One-way Tornado using empirical 5th and 95th quantiles of each parameter
    tornado_rows = []
    X_cols = []
    param_keys = [k for k, _ in SENSITIVITY_PARAMS]

    for key, label in SENSITIVITY_PARAMS:
        vals = ens[key]
        X_cols.append(vals)
        q05 = float(np.quantile(vals, 0.05))
        q95 = float(np.quantile(vals, 0.95))

        def eval_at(val: float) -> float:
            mod = {k: v.copy() for k, v in base_single.items()}
            if key in ("pi_Z5_SBTC", "pi_Z6_EGCT_Mis"):
                # Maintain sum(pi)=1 by adjusting other categories proportionally
                old_val = mod[key][0]
                delta = val - old_val
                mod[key][0] = val
                others = [f"pi_{z}" for z in SUBTYPE_IDS if f"pi_{z}" != key]
                other_sum = sum(mod[ok][0] for ok in others)
                for ok in others:
                    mod[ok][0] = mod[ok][0] * (other_sum - delta) / other_sum
            else:
                mod[key][0] = val
            return float(_compute_core_vectorized(mod)["E_anat"][0])

        e_low = eval_at(q05)
        e_high = eval_at(q95)
        tornado_rows.append({
            "key": key,
            "label": label,
            "q05": q05,
            "q95": q95,
            "E_at_q05": e_low,
            "E_at_q95": e_high,
            "swing": abs(e_high - e_low),
            "direction": 1 if e_high >= e_low else -1,
        })

    # 2. PRCC across the 12 key parameters
    X_mat = np.column_stack(X_cols)
    prcc_vals = compute_prcc(X_mat, y)

    # 3. First-order Sobol S_i and Total-effect S_Ti via centered Saltelli-Jansen estimators
    n_sobol = 80_000
    ens_A = sample_parameter_ensemble(n_samples=n_sobol, variant=variant, seed=seed + 11)
    ens_B = sample_parameter_ensemble(n_samples=n_sobol, variant=variant, seed=seed + 22)
    y_A = _compute_core_vectorized(ens_A)["E_anat"]
    y_B = _compute_core_vectorized(ens_B)["E_anat"]
    mu_y = float(np.mean(np.concatenate([y_A, y_B])))
    yc_A = y_A - mu_y
    yc_B = y_B - mu_y
    var_y = float(np.var(np.concatenate([yc_A, yc_B])))

    sobol_S1 = {}
    sobol_ST = {}
    for key in param_keys:
        # Build A_B^(i): all columns from A except parameter i from B
        ens_AB = {k: v.copy() for k, v in ens_A.items()}
        ens_AB[key] = ens_B[key].copy()
        if key in ("pi_Z5_SBTC", "pi_Z6_EGCT_Mis"):
            # Renormalize non-selected pi columns to maintain simplex constraint
            other_keys = [f"pi_{z}" for z in SUBTYPE_IDS if f"pi_{z}" != key]
            other_sum = sum(ens_AB[ok] for ok in other_keys)
            target = 1.0 - ens_AB[key]
            for ok in other_keys:
                ens_AB[ok] = ens_AB[ok] / np.maximum(other_sum, 1e-12) * target
        yc_AB = _compute_core_vectorized(ens_AB)["E_anat"] - mu_y
        # Centered Saltelli (2010) first-order estimator: V_i = E[yc_B * (yc_AB - yc_A)]
        v_i = float(np.mean(yc_B * (yc_AB - yc_A)))
        # Jansen (1999) total-effect estimator: VT_i = 0.5 * E[(yc_A - yc_AB)^2]
        vt_i = float(0.5 * np.mean((yc_A - yc_AB) ** 2))
        sobol_S1[key] = float(np.clip(v_i / max(var_y, 1e-18), 0.0, 1.0))
        sobol_ST[key] = float(np.clip(vt_i / max(var_y, 1e-18), 0.0, 1.0))

    # Merge Tornado, PRCC, and Sobol S1/ST
    for idx, row in enumerate(tornado_rows):
        row["prcc"] = float(prcc_vals[idx])
        row["sobol_S1"] = float(sobol_S1[row["key"]])
        row["sobol_ST"] = float(sobol_ST[row["key"]])

    tornado_rows.sort(key=lambda r: r["sobol_ST"], reverse=True)

    return {
        "variant": variant,
        "base_E": base_E,
        "total_epistemic_var": var_y,
        "total_epistemic_sd": float(np.sqrt(var_y)),
        "rows": tornado_rows,
    }


def compute_likelihood_surface(
    rho_grid: np.ndarray = None,
    nosurg_grid: np.ndarray = None,
) -> Dict[str, Any]:
    """
    Evaluate 2D sensitivity surface of E[N_anat] over:
      - x-axis: journalistic silence likelihood ratio rho_silence_mctc in [0.10, 1.00]
      - y-axis: Stage II/III NSGCT/Sem average no-surgery rate p_noRO in [0.002, 0.045]
    Shows the exact iso-contour E[N] = 1.000 separating E[N] < 1 and E[N] > 1 regimes!
    """
    if rho_grid is None:
        rho_grid = np.linspace(0.10, 1.00, 46)
    if nosurg_grid is None:
        nosurg_grid = np.linspace(0.002, 0.045, 44)

    base_p = get_baseline_params("M1_clinical")
    base_single = params_to_singleton_ensemble(base_p)

    Z = np.zeros((len(nosurg_grid), len(rho_grid)), dtype=np.float64)
    for i, p_ns in enumerate(nosurg_grid):
        for j, rho in enumerate(rho_grid):
            mod = {k: v.copy() for k, v in base_single.items()}
            mod["rho_silence_mctc"][0] = rho
            mod["rho_silence_bilat2014"][0] = 0.55 + 0.45 * rho
            mod["p_nosurg_stage23_sem"][0] = p_ns * 0.90
            mod["p_nosurg_stage23_nsgct"][0] = p_ns * 1.10
            Z[i, j] = float(_compute_core_vectorized(mod)["E_anat"][0])

    return {
        "rho_grid": rho_grid,
        "nosurg_grid": nosurg_grid,
        "E_surface": Z,
    }
