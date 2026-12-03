"""
Exact closed-form Bayesian clinical-epidemiological solver, vectorized
ensemble evaluator, and continuous-time inhomogeneous Markov chain trajectory
engine for residual testicular expectation E[N(t) | E].
"""

from typing import Dict, Any, Tuple
import numpy as np
from src.clinical_params import (
    SUBJECT_META,
    SUBTYPE_IDS,
    ParameterVector,
    get_baseline_params,
)


def weibull_fraction_elapsed(dt: np.ndarray, k: np.ndarray, scale: np.ndarray, t_ref: float = 20.0) -> np.ndarray:
    """
    Fraction of t_ref-year cumulative MCTC hazard elapsed by follow-up time dt,
    under a Weibull latency distribution calibrated to Hellesnes et al. (JCO 2021)
    median latency of 6.2 years.
    """
    cdf_dt = 1.0 - np.exp(-((np.maximum(dt, 0.0) / scale) ** k))
    cdf_ref = 1.0 - np.exp(-((t_ref / scale) ** k))
    return cdf_dt / np.maximum(cdf_ref, 1e-12)


def _compute_core_vectorized(ens: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Core vectorized Bayesian engine evaluating M parameter vectors simultaneously.
    Returns exact posterior subtype probabilities, anatomical count PMF P(N=0,1,2,3),
    anatomical expectation E[N_anat], variance Var[N_anat], functional expectation E[N_func],
    and intermediate diagnostic quantities.
    """
    n = len(ens["p_pre_monorchism"])
    dt = ens["dt_followup"]

    # -------------------------------------------------------------------------
    # STAGE 1: Pre-2014 baseline testicular count N(t0-) in {1, 2, 3}
    # (N(t0-)=0 strictly excluded by gonadal TC diagnosis)
    # -------------------------------------------------------------------------
    p_pre1 = ens["p_pre_monorchism"]
    p_pre3 = ens["p_pre_polyorchidism"]
    p_pre2 = np.clip(1.0 - p_pre1 - p_pre3, 0.0, 1.0)

    # -------------------------------------------------------------------------
    # STAGE 2: Bayesian Posterior over 7 Latent Clinical Subtypes Z1..Z7
    # Conditioned on E_diag (age 31), E_chemo (received chemo), E_surv (12.4y OS)
    # -------------------------------------------------------------------------
    unnorm = np.zeros((n, len(SUBTYPE_IDS)), dtype=np.float64)
    for j, zid in enumerate(SUBTYPE_IDS):
        unnorm[:, j] = ens[f"pi_{zid}"] * ens[f"p_chemo_{zid}"] * ens[f"p_surv12_{zid}"]
    post_z = unnorm / np.sum(unnorm, axis=1, keepdims=True)  # shape (n, 7)

    # -------------------------------------------------------------------------
    # STAGE 3 & 4: Joint Propagation through 2014 Primary Surgery and
    # 2014 -> Dec 2026 (dt = 12.39 yr) Competing Risks + Journalistic Likelihood
    # -------------------------------------------------------------------------
    # Weibull elapsed fraction of 20-year MCTC cumulative risk by time dt
    frac_dt = weibull_fraction_elapsed(dt, ens["mctc_weibull_k"], ens["mctc_weibull_scale"], t_ref=20.0)
    # Convert 20-yr baseline cumulative risk to 20-yr cumulative hazard H20 = -ln(1 - F20)
    H20_base = -np.log(np.clip(1.0 - ens["cum20_mctc_sem_surg"], 1e-12, 1.0))

    # Subtype-specific 12.39-yr MCTC cumulative incidence (per intact contralateral testis)
    # Z1: Stage I Sem chemo; Z2: Stage II/III Sem chemo; Z3: Stage I NSGCT chemo;
    # Z4: Stage II/III NSGCT chemo; Z5: SBTC (already bilateral); Z6: EGCT (elevated ~3x vs gen pop, much lower than gonadal TC);
    # Z7: Non-GCT (low contralateral risk ~0.15x)
    hr_subtype = {
        "Z1_Sem_I": ens["hr_chemo_stage1_sem"],
        "Z2_Sem_II_III": ens["hr_chemo_stage23"],
        "Z3_NSGCT_I": ens["hr_mctc_nsgct_vs_sem"] * ens["hr_chemo_stage1_nsgct"],
        "Z4_NSGCT_II_III": ens["hr_mctc_nsgct_vs_sem"] * ens["hr_chemo_stage23"],
        "Z5_SBTC": np.zeros(n),  # Handled via post-TSS ipsilateral recurrence
        "Z6_EGCT_Mis": 0.25 * ens["hr_chemo_stage23"],  # Retroperitoneal EGCT has modest subsequent TC risk
        "Z7_NonGCT": 0.15 * np.ones(n),
    }

    # Non-cancer 12.39-yr loss probability per intact testis
    p_nc_loss = 1.0 - np.exp(-ens["lambda_noncancer_annual"] * dt)

    # Accumulate unnormalized joint weights for (N_anat = 0, 1, 2, 3) and functional sum
    # Including journalistic likelihood weight L(E_sil | pathway)
    w_n0 = np.zeros(n, dtype=np.float64)
    w_n1 = np.zeros(n, dtype=np.float64)
    w_n2 = np.zeros(n, dtype=np.float64)
    w_n3 = np.zeros(n, dtype=np.float64)
    w_func_sum = np.zeros(n, dtype=np.float64)

    # Diagnostic trackers (pre-journalistic-updating post-2014 probabilities & MCTC loss)
    post2014_n0 = np.zeros(n, dtype=np.float64)
    post2014_n1 = np.zeros(n, dtype=np.float64)
    post2014_n2 = np.zeros(n, dtype=np.float64)
    post2014_n3 = np.zeros(n, dtype=np.float64)
    weighted_mctc_12y = np.zeros(n, dtype=np.float64)

    rho_mctc = ens["rho_silence_mctc"]
    rho_bilat = ens["rho_silence_bilat2014"]
    phi_tss = ens["phi_tss_volume"]
    p_ro_mctc_sol = ens["p_ro_given_mctc_solitary"]
    p_salvage_tss = ens["p_salvage_ro_post_tss"]
    p_delayed_ns = ens["p_delayed_ro_post_nosurg"]

    for j, zid in enumerate(SUBTYPE_IDS):
        pz = post_z[:, j]
        p_mctc = 1.0 - np.exp(-H20_base * hr_subtype[zid] * frac_dt)
        weighted_mctc_12y += pz * p_mctc

        if zid in ("Z1_Sem_I", "Z2_Sem_II_III", "Z3_NSGCT_I", "Z4_NSGCT_II_III"):
            # Select stage-specific surgery probabilities when N(t0-) >= 2
            if zid in ("Z1_Sem_I", "Z3_NSGCT_I"):
                p_tss = ens["p_tss_stage1"]
                p_ns = ens["p_nosurg_stage1"]
            elif zid == "Z2_Sem_II_III":
                p_tss = ens["p_tss_stage23"]
                p_ns = ens["p_nosurg_stage23_sem"]
            else:
                p_tss = ens["p_tss_stage23"]
                p_ns = ens["p_nosurg_stage23_nsgct"]
            p_ro = np.clip(1.0 - p_tss - p_ns, 0.0, 1.0)

            # ---- Case 1: Pre-2014 N(t0-) = 2 (dominant ~99.84%) ----
            w_base2 = pz * p_pre2

            # Branch 1a: Unilateral RO -> N(t0+)=1 (intact solitary testis)
            b_ro = w_base2 * p_ro
            post2014_n1 += b_ro
            # Post-2014 evolution of solitary testis:
            #   (i) MCTC occurs (prob p_mctc): weighted by rho_mctc
            #       -> RO (prob p_ro_mctc_sol) -> N=0
            #       -> TSS preserved (prob 1 - p_ro_mctc_sol) -> N=1 (functional = phi_tss)
            #   (ii) No MCTC (1 - p_mctc):
            #       -> non-cancer loss (p_nc_loss) -> N=0
            #       -> survives intact (1 - p_nc_loss) -> N=1 (functional = 1.0)
            w_n0 += b_ro * (p_mctc * p_ro_mctc_sol * rho_mctc + (1.0 - p_mctc) * p_nc_loss)
            w_n1 += b_ro * (p_mctc * (1.0 - p_ro_mctc_sol) * rho_mctc + (1.0 - p_mctc) * (1.0 - p_nc_loss))
            w_func_sum += b_ro * (
                p_mctc * (1.0 - p_ro_mctc_sol) * rho_mctc * phi_tss
                + (1.0 - p_mctc) * (1.0 - p_nc_loss) * 1.0
            )

            # Branch 1b: 2014 Partial Orchiectomy (TSS) -> N(t0+)=2 (1 partial + 1 intact)
            b_tss = w_base2 * p_tss
            post2014_n2 += b_tss
            # Ipsilateral salvage RO prob = p_salvage_tss (if occurs -> loses partial testis)
            # Contralateral MCTC prob = p_mctc (with normal contralateral, usually RO)
            p_ip_loss = p_salvage_tss
            p_co_loss = p_mctc + (1.0 - p_mctc) * p_nc_loss
            # Approximate independence of ipsilateral recurrence & contralateral MCTC
            # Weight secondary cancer events by rho_mctc
            p_ip_stay = 1.0 - p_ip_loss
            p_co_stay = 1.0 - p_co_loss
            # Both stay -> N=2 (func = 1 + phi_tss)
            w_n2 += b_tss * p_ip_stay * p_co_stay
            w_func_sum += b_tss * p_ip_stay * p_co_stay * (1.0 + phi_tss)
            # Ipsilateral lost, contralateral stays -> N=1 (func = 1.0), recurrence weight rho_mctc
            w_n1 += b_tss * p_ip_loss * rho_mctc * p_co_stay
            w_func_sum += b_tss * p_ip_loss * rho_mctc * p_co_stay * 1.0
            # Contralateral lost, ipsilateral stays -> N=1 (func = phi_tss), MCTC weight rho_mctc
            w_n1 += b_tss * p_ip_stay * p_co_loss * rho_mctc
            w_func_sum += b_tss * p_ip_stay * p_co_loss * rho_mctc * phi_tss
            # Both lost -> N=0
            w_n0 += b_tss * p_ip_loss * p_co_loss * rho_mctc

            # Branch 1c: 2014 No Primary Testicular Surgery -> N(t0+)=2 (2 intact)
            b_ns = w_base2 * p_ns
            post2014_n2 += b_ns
            # Ipsilateral delayed RO over 12.4 yrs (prob p_delayed_ns)
            # Note: delayed RO is part of initial treatment course (not a separate 2nd cancer),
            # so silence likelihood = 1.0 for delayed RO, rho_mctc for contralateral MCTC
            p_ip_d = p_delayed_ns
            p_co_m = p_mctc
            # Neither lost -> N=2
            w_n2 += b_ns * (1.0 - p_ip_d) * (1.0 - p_co_m) * (1.0 - 2.0 * p_nc_loss)
            w_func_sum += b_ns * (1.0 - p_ip_d) * (1.0 - p_co_m) * (1.0 - 2.0 * p_nc_loss) * 2.0
            # Only ipsilateral delayed RO (or single non-cancer loss) -> N=1
            w_n1 += b_ns * (
                p_ip_d * (1.0 - p_co_m) * (1.0 - p_nc_loss)
                + (1.0 - p_ip_d) * (1.0 - p_co_m) * 2.0 * p_nc_loss
            )
            w_func_sum += b_ns * (
                p_ip_d * (1.0 - p_co_m) * (1.0 - p_nc_loss)
                + (1.0 - p_ip_d) * (1.0 - p_co_m) * 2.0 * p_nc_loss
            ) * 1.0
            # Contralateral MCTC without ipsilateral RO -> N=1 (weighted by rho_mctc)
            w_n1 += b_ns * (1.0 - p_ip_d) * p_co_m * rho_mctc
            w_func_sum += b_ns * (1.0 - p_ip_d) * p_co_m * rho_mctc * 1.0
            # Both lost -> N=0
            w_n0 += b_ns * (p_ip_d * p_co_m * p_ro_mctc_sol * rho_mctc + p_ip_d * (1.0 - p_co_m) * p_nc_loss)
            # If ip delayed RO + contra MCTC treated with TSS -> N=1 (func = phi_tss)
            w_n1 += b_ns * p_ip_d * p_co_m * (1.0 - p_ro_mctc_sol) * rho_mctc
            w_func_sum += b_ns * p_ip_d * p_co_m * (1.0 - p_ro_mctc_sol) * rho_mctc * phi_tss

            # ---- Case 2: Pre-2014 N(t0-) = 1 (solitary testis ~0.16%) ----
            w_base1 = pz * p_pre1
            p_tss_sol = ens["p_tss_solitary_2014"]
            p_ns_sol = ens["p_nosurg_solitary_2014"]
            p_ro_sol = np.clip(1.0 - p_tss_sol - p_ns_sol, 0.0, 1.0)
            # RO -> N=0 immediately (bilateral-equivalent anorchia, weight rho_bilat)
            post2014_n0 += w_base1 * p_ro_sol
            w_n0 += w_base1 * p_ro_sol * rho_bilat
            # TSS -> N=1 (func = phi_tss), subject to p_salvage_tss recurrence
            post2014_n1 += w_base1 * p_tss_sol
            w_n0 += w_base1 * p_tss_sol * (p_salvage_tss * rho_mctc + (1.0 - p_salvage_tss) * p_nc_loss)
            w_n1 += w_base1 * p_tss_sol * (1.0 - p_salvage_tss) * (1.0 - p_nc_loss)
            w_func_sum += w_base1 * p_tss_sol * (1.0 - p_salvage_tss) * (1.0 - p_nc_loss) * phi_tss
            # No surgery -> N=1, subject to p_delayed_ns
            post2014_n1 += w_base1 * p_ns_sol
            w_n0 += w_base1 * p_ns_sol * p_delayed_ns
            w_n1 += w_base1 * p_ns_sol * (1.0 - p_delayed_ns)
            w_func_sum += w_base1 * p_ns_sol * (1.0 - p_delayed_ns) * 1.0

            # ---- Case 3: Pre-2014 N(t0-) = 3 (polyorchidism ~0.002%) ----
            w_base3 = pz * p_pre3
            # RO removes 1 -> N=2 (then subject to MCTC)
            post2014_n2 += w_base3 * p_ro
            post2014_n3 += w_base3 * (p_tss + p_ns)
            w_n2 += w_base3 * p_ro * (1.0 - p_mctc)
            w_n1 += w_base3 * p_ro * p_mctc * rho_mctc
            w_n3 += w_base3 * (p_tss + p_ns)
            w_func_sum += w_base3 * (p_ro * (1.0 - p_mctc) * 2.0 + p_ro * p_mctc * rho_mctc * 1.0 + (p_tss + p_ns) * 3.0)

        elif zid == "Z5_SBTC":
            # Synchronous Bilateral Testicular Cancer (pre-2014 N=2 required)
            p_b_ro = ens["p_bilat_ro_sbtc"]
            p_u_tss = ens["p_uni_ro_tss_sbtc"]
            p_b_tss = np.clip(1.0 - p_b_ro - p_u_tss, 0.0, 1.0)

            # Bilateral RO -> N=0 (weight rho_bilat)
            post2014_n0 += pz * p_b_ro
            w_n0 += pz * p_b_ro * rho_bilat

            # Unilateral RO + Contralateral TSS -> N=1 (func = phi_tss), subject to salvage RO
            post2014_n1 += pz * p_u_tss
            w_n0 += pz * p_u_tss * (p_salvage_tss * rho_mctc + (1.0 - p_salvage_tss) * p_nc_loss)
            w_n1 += pz * p_u_tss * (1.0 - p_salvage_tss) * (1.0 - p_nc_loss)
            w_func_sum += pz * p_u_tss * (1.0 - p_salvage_tss) * (1.0 - p_nc_loss) * phi_tss

            # Bilateral TSS -> N=2 (func = 2*phi_tss), each subject to p_salvage_tss
            post2014_n2 += pz * p_b_tss
            w_n2 += pz * p_b_tss * ((1.0 - p_salvage_tss) ** 2)
            w_n1 += pz * p_b_tss * 2.0 * p_salvage_tss * (1.0 - p_salvage_tss) * rho_mctc
            w_n0 += pz * p_b_tss * (p_salvage_tss ** 2) * rho_mctc
            w_func_sum += pz * p_b_tss * (
                ((1.0 - p_salvage_tss) ** 2) * 2.0 * phi_tss
                + 2.0 * p_salvage_tss * (1.0 - p_salvage_tss) * rho_mctc * phi_tss
            )

        elif zid == "Z6_EGCT_Mis":
            # Extragonadal GCT mislabeled in lay press as "testicular cancer"
            p_ns_e = ens["p_nosurg_egct"]
            p_ro_e = 1.0 - p_ns_e
            # No surgery -> N=2 (intact, small subsequent gonadal TC hazard p_mctc)
            post2014_n2 += pz * p_ns_e * p_pre2
            post2014_n1 += pz * (p_ro_e * p_pre2 + p_ns_e * p_pre1)
            post2014_n0 += pz * p_ro_e * p_pre1

            # From N=2 (no surgery)
            b2 = pz * p_ns_e * p_pre2
            w_n2 += b2 * (1.0 - p_mctc) * (1.0 - 2.0 * p_nc_loss)
            w_n1 += b2 * (p_mctc * rho_mctc + (1.0 - p_mctc) * 2.0 * p_nc_loss)
            w_func_sum += b2 * (
                (1.0 - p_mctc) * (1.0 - 2.0 * p_nc_loss) * 2.0
                + (p_mctc * rho_mctc + (1.0 - p_mctc) * 2.0 * p_nc_loss) * 1.0
            )
            # From N=1 (burned-out unilateral RO)
            b1 = pz * (p_ro_e * p_pre2 + p_ns_e * p_pre1)
            w_n1 += b1 * (1.0 - p_mctc) * (1.0 - p_nc_loss)
            w_n0 += b1 * (p_mctc * p_ro_mctc_sol * rho_mctc + (1.0 - p_mctc) * p_nc_loss)
            w_n1 += b1 * p_mctc * (1.0 - p_ro_mctc_sol) * rho_mctc
            w_func_sum += b1 * (
                (1.0 - p_mctc) * (1.0 - p_nc_loss) * 1.0
                + p_mctc * (1.0 - p_ro_mctc_sol) * rho_mctc * phi_tss
            )
            w_n0 += pz * p_ro_e * p_pre1 * rho_bilat

        elif zid == "Z7_NonGCT":
            # Rare Non-GCT receiving chemo (PTL / malignant sex cord-stromal)
            p_b_ng = ens["p_bilat_ro_nongct"]
            p_ns_ng = ens["p_nosurg_nongct"]
            p_u_ng = np.clip(1.0 - p_b_ng - p_ns_ng, 0.0, 1.0)

            post2014_n0 += pz * p_b_ng
            post2014_n1 += pz * p_u_ng
            post2014_n2 += pz * p_ns_ng

            w_n0 += pz * p_b_ng * rho_bilat
            w_n1 += pz * p_u_ng * (1.0 - p_mctc) * (1.0 - p_nc_loss)
            w_n0 += pz * p_u_ng * (p_mctc * rho_mctc + (1.0 - p_mctc) * p_nc_loss)
            w_n2 += pz * p_ns_ng * (1.0 - p_nc_loss)
            w_n1 += pz * p_ns_ng * p_nc_loss
            w_func_sum += pz * (p_u_ng * (1.0 - p_mctc) * (1.0 - p_nc_loss) * 1.0 + p_ns_ng * 2.0)

    # Normalize posterior probabilities after Bayesian journalistic likelihood updating
    z_norm = w_n0 + w_n1 + w_n2 + w_n3
    p0 = w_n0 / z_norm
    p1 = w_n1 / z_norm
    p2 = w_n2 / z_norm
    p3 = w_n3 / z_norm

    e_anat = 0.0 * p0 + 1.0 * p1 + 2.0 * p2 + 3.0 * p3
    e_anat_sq = 0.0 * p0 + 1.0 * p1 + 4.0 * p2 + 9.0 * p3
    var_anat = np.maximum(e_anat_sq - e_anat ** 2, 0.0)
    e_func = w_func_sum / z_norm

    return {
        "post_z": post_z,
        "post2014_p0": post2014_n0,
        "post2014_p1": post2014_n1,
        "post2014_p2": post2014_n2,
        "post2014_p3": post2014_n3,
        "post2014_E": post2014_n1 + 2.0 * post2014_n2 + 3.0 * post2014_n3,
        "weighted_mctc_12y": weighted_mctc_12y,
        "p0": p0,
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "E_anat": e_anat,
        "Var_anat": var_anat,
        "SD_anat": np.sqrt(var_anat),
        "E_func": e_func,
    }


def params_to_singleton_ensemble(p: ParameterVector, dt_followup: float = SUBJECT_META["followup_years"]) -> Dict[str, np.ndarray]:
    """Convert a deterministic ParameterVector into a length-1 ensemble dict."""
    ens = {
        "p_pre_monorchism": np.array([p.p_pre_monorchism]),
        "p_pre_polyorchidism": np.array([p.p_pre_polyorchidism]),
        "p_tss_stage1": np.array([p.p_tss_stage1]),
        "p_nosurg_stage1": np.array([p.p_nosurg_stage1]),
        "p_tss_stage23": np.array([p.p_tss_stage23]),
        "p_nosurg_stage23_sem": np.array([p.p_nosurg_stage23_sem]),
        "p_nosurg_stage23_nsgct": np.array([p.p_nosurg_stage23_nsgct]),
        "p_tss_solitary_2014": np.array([p.p_tss_solitary_2014]),
        "p_nosurg_solitary_2014": np.array([p.p_nosurg_solitary_2014]),
        "p_bilat_ro_sbtc": np.array([p.p_bilat_ro_sbtc]),
        "p_uni_ro_tss_sbtc": np.array([p.p_uni_ro_tss_sbtc]),
        "p_nosurg_egct": np.array([p.p_nosurg_egct]),
        "p_bilat_ro_nongct": np.array([p.p_bilat_ro_nongct]),
        "p_nosurg_nongct": np.array([p.p_nosurg_nongct]),
        "cum20_mctc_sem_surg": np.array([p.cum20_mctc_sem_surg]),
        "hr_mctc_nsgct_vs_sem": np.array([p.hr_mctc_nsgct_vs_sem]),
        "hr_chemo_stage1_sem": np.array([p.hr_chemo_stage1_sem]),
        "hr_chemo_stage1_nsgct": np.array([p.hr_chemo_stage1_nsgct]),
        "hr_chemo_stage23": np.array([p.hr_chemo_stage23]),
        "mctc_weibull_k": np.array([p.mctc_weibull_k]),
        "mctc_weibull_scale": np.array([p.mctc_weibull_scale]),
        "p_ro_given_mctc_solitary": np.array([p.p_ro_given_mctc_solitary]),
        "p_salvage_ro_post_tss": np.array([p.p_salvage_ro_post_tss]),
        "p_delayed_ro_post_nosurg": np.array([p.p_delayed_ro_post_nosurg]),
        "lambda_noncancer_annual": np.array([p.lambda_noncancer_annual]),
        "rho_silence_mctc": np.array([p.rho_silence_mctc]),
        "rho_silence_bilat2014": np.array([p.rho_silence_bilat2014]),
        "phi_tss_volume": np.array([p.phi_tss_volume]),
        "dt_followup": np.array([dt_followup]),
    }
    for zid in SUBTYPE_IDS:
        ens[f"pi_{zid}"] = np.array([p.pi[zid]])
        ens[f"p_chemo_{zid}"] = np.array([p.p_chemo[zid]])
        ens[f"p_surv12_{zid}"] = np.array([p.p_surv12[zid]])
    return ens


def evaluate_analytical(variant: str = "M1_clinical", dt_followup: float = SUBJECT_META["followup_years"]) -> Dict[str, Any]:
    """Run exact closed-form analytical evaluation for a named model variant."""
    p = get_baseline_params(variant)
    ens = params_to_singleton_ensemble(p, dt_followup=dt_followup)
    res = _compute_core_vectorized(ens)
    return {
        "variant": variant,
        "dt_followup": float(dt_followup),
        "post_z": {zid: float(res["post_z"][0, j]) for j, zid in enumerate(SUBTYPE_IDS)},
        "prior_z": {zid: float(p.pi[zid]) for zid in SUBTYPE_IDS},
        "post2014_pmf": [
            float(res["post2014_p0"][0]),
            float(res["post2014_p1"][0]),
            float(res["post2014_p2"][0]),
            float(res["post2014_p3"][0]),
        ],
        "post2014_E": float(res["post2014_E"][0]),
        "weighted_mctc_12y": float(res["weighted_mctc_12y"][0]),
        "pmf": [float(res["p0"][0]), float(res["p1"][0]), float(res["p2"][0]), float(res["p3"][0])],
        "E_anat": float(res["E_anat"][0]),
        "Var_anat": float(res["Var_anat"][0]),
        "SD_anat": float(res["SD_anat"][0]),
        "E_func": float(res["E_func"][0]),
    }


def compute_markov_trajectory(
    variant: str = "M1_clinical",
    t_max: float = 38.5,   # 2014.5 -> 2053.0 (age 31.5 -> 70.0)
    n_steps: int = 386,
) -> Dict[str, np.ndarray]:
    """
    Solve the continuous-time inhomogeneous Markov chain (Kolmogorov forward ODE)
    for the state vector p(t) = [P(N=0), P(N=1), P(N=2), P(N=3)] from t=0 (2014.5)
    to t=t_max (age 70.0).

    Includes:
      - Weibull time-varying MCTC hazard h_MCTC(t) calibrated to Hellesnes (2021) & Fosså (2005)
      - Delayed salvage RO hazard for spared/unresected 2014 cases (concentrated in first 5 yrs)
      - Age-dependent non-cancer hazard (torsion/trauma + minor late-life surgical castration >60)
    """
    p = get_baseline_params(variant)
    t_grid = np.linspace(0.0, t_max, n_steps)
    dt_step = t_grid[1] - t_grid[0]
    years = 2014.5 + t_grid
    ages = SUBJECT_META["diagnosis_age_years"] + t_grid

    # Initial condition right after 2014 primary treatment: evaluate at dt=0
    init = evaluate_analytical(variant, dt_followup=0.0)
    # Effective weighted MCTC hazard multiplier across latent subtypes
    post_z = init["post_z"]
    hr_map = {
        "Z1_Sem_I": p.hr_chemo_stage1_sem,
        "Z2_Sem_II_III": p.hr_chemo_stage23,
        "Z3_NSGCT_I": p.hr_mctc_nsgct_vs_sem * p.hr_chemo_stage1_nsgct,
        "Z4_NSGCT_II_III": p.hr_mctc_nsgct_vs_sem * p.hr_chemo_stage23,
        "Z5_SBTC": 0.0,
        "Z6_EGCT_Mis": 0.25 * p.hr_chemo_stage23,
        "Z7_NonGCT": 0.15,
    }
    mean_hr = sum(post_z[z] * hr_map[z] for z in SUBTYPE_IDS)
    H20_base = -np.log(1.0 - p.cum20_mctc_sem_surg)
    cdf20 = 1.0 - np.exp(-((20.0 / p.mctc_weibull_scale) ** p.mctc_weibull_k))

    # Instantaneous Weibull MCTC hazard h_MCTC(t) = H20_eff * (pdf_W(t) / cdf20)
    # Note: exact derivative of H20_eff * (1 - exp(-(t/scale)^k)) / cdf20
    def h_mctc(t_val: float) -> float:
        if t_val <= 1e-6:
            return 0.0
        k = p.mctc_weibull_k
        sc = p.mctc_weibull_scale
        weib_pdf = (k / sc) * ((t_val / sc) ** (k - 1.0)) * np.exp(-((t_val / sc) ** k))
        return H20_base * mean_hr * (weib_pdf / cdf20)

    # Delayed RO hazard for post-2014 N=2 cohort (mostly early years 0..5)
    # Calibrated so cumulative probability over 12.4 yrs matches ~23%
    # H_del(t) = 0.26 * (1 - exp(-t / 2.8)) -> h_del(t) = (0.26/2.8)*exp(-t/2.8)
    def h_delayed_2to1(t_val: float) -> float:
        return (0.26 / 2.8) * np.exp(-t_val / 2.8)

    # Age-dependent non-cancer hazard per testis (adds mild >60 yr prostate/ischemic hazard)
    def h_noncancer(age_val: float) -> float:
        base_nc = p.lambda_noncancer_annual
        if age_val > 60.0:
            # Modern era surgical bilateral orchiectomy for advanced prostate cancer is rare (~3e-5/yr)
            base_nc += 3.0e-5 * ((age_val - 60.0) / 10.0) ** 1.5
        return base_nc

    # Integrate forward using 4th-order Runge-Kutta on state vector [p0, p1, p2, p3]
    states = np.zeros((n_steps, 4), dtype=np.float64)
    states[0] = np.array(init["post2014_pmf"], dtype=np.float64)

    def rhs(t_val: float, y: np.ndarray) -> np.ndarray:
        age_val = SUBJECT_META["diagnosis_age_years"] + t_val
        hm = h_mctc(t_val)
        hd = h_delayed_2to1(t_val)
        hnc = h_noncancer(age_val)

        # Transition rates:
        # 1 -> 0: MCTC * p_ro_solitary + non-cancer
        q10 = hm * p.p_ro_given_mctc_solitary + hnc
        # 2 -> 1: delayed RO (for gonadal unresected/TSS subset) + MCTC + 2*non-cancer
        # Note: among post2014 N=2, ~75% are gonadal (TSS/Stage II-III no-RO) and ~25% are EGCT
        q21 = 0.78 * hd + hm + 2.0 * hnc
        # 3 -> 2: MCTC + 3*non-cancer
        q32 = hm + 3.0 * hnc

        dy = np.zeros(4, dtype=np.float64)
        dy[3] = -q32 * y[3]
        dy[2] = q32 * y[3] - q21 * y[2]
        dy[1] = q21 * y[2] - q10 * y[1]
        dy[0] = q10 * y[1]
        return dy

    for i in range(n_steps - 1):
        t_i = t_grid[i]
        y_i = states[i]
        k1 = rhs(t_i, y_i)
        k2 = rhs(t_i + 0.5 * dt_step, y_i + 0.5 * dt_step * k1)
        k3 = rhs(t_i + 0.5 * dt_step, y_i + 0.5 * dt_step * k2)
        k4 = rhs(t_i + dt_step, y_i + dt_step * k3)
        y_next = y_i + (dt_step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        y_next = np.clip(y_next, 0.0, 1.0)
        y_next /= y_next.sum()
        states[i + 1] = y_next

    E_t = states[:, 1] + 2.0 * states[:, 2] + 3.0 * states[:, 3]
    haz_mctc_grid = np.array([h_mctc(tv) for tv in t_grid])

    return {
        "t_grid": t_grid,
        "years": years,
        "ages": ages,
        "p0": states[:, 0],
        "p1": states[:, 1],
        "p2": states[:, 2],
        "p3": states[:, 3],
        "E_t": E_t,
        "h_mctc": haz_mctc_grid,
    }
