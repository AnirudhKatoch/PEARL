"""
mother_function.py

Runs the DC-link capacitor lifetime and reliability module of PEARL over one mission profile:

    inputs and checks          Input_parameters_class, profile checks, lifetime model check
    lifetime model             Ea and n fitted to the datasheet lifetime curves, once per run
    operating points           samples with the same rounded P, Q, T_amb, VG_LL, VDC evaluated once
    lifetime                   Miner's rule over the profile for one can
    drift (optional)           parameters of the can follow its damage; life over the damage steps
    reliability                Monte Carlo (MC-SDP) over the whole profile, Weibull, one can and the bank
    results                    Results/<time stamp>/Dataframes (parquet) and Results/<time stamp>/Figures

Call mother_function(P_in, Q_in, T_amb_in, seconds_per_sample, VG_LL_in, VDC_in) from another file (main.py).
Physics in Calculation_functions.py, figures in Plotting_function.py, inputs in Input_parameters.py.
"""

import time

import numpy as np
import pandas as pd

from Input_parameters import Input_parameters_class
from Calculation_functions import Calculation_functions_class as CF
from Plotting_function import Plotting_functions_class as PF


def _apply_overrides(p, overrides):
    """
    Replace inputs of Input_parameters_class for this run (e.g. S_OFF, N_PARALLEL, MC_RUNS).
    Only names that exist are accepted. N_CANS follows N_SERIES and N_PARALLEL; other quantities
    derived inside Input_parameters (rated current, modulation index, ...) are not recomputed, so
    override only inputs they do not use.
    """
    for name, value in overrides.items():
        if not hasattr(p, name):
            raise AttributeError(f"Input_parameters_class has no input '{name}'.")
        setattr(p, name, value)
    if "N_SERIES" in overrides or "N_PARALLEL" in overrides:
        p.N_CANS = p.N_SERIES * p.N_PARALLEL


def _profile_frame(p, res, inverse):
    """One row per profile sample, the columns of Plotting_functions_class.COL."""
    C = PF.COL
    r = res.iloc[inverse].reset_index(drop=True)
    dt_h = p.SECONDS_PER_SAMPLE / 3600.0
    return pd.DataFrame({
        C["P"]: p.P, C["Q"]: p.Q, C["S"]: p.S, C["pf"]: p.PF, C["T_amb"]: p.T_AMB,
        C["V_LL"]: p.VG_LL, C["VDC"]: p.VDC, C["M"]: r["M [-]"], C["I_N"]: r["I_N [A]"],
        C["I_C"]: r["I_C total [A]"], C["I_can"]: r["I per can [A]"], C["I_max"]: r["I_max at T_amb [A]"],
        C["V_can"]: r["V per can [V]"], C["T_HS"]: r["T_HS [°C]"], C["P_can"]: r["P loss per can [W]"],
        C["P_bank"]: r["P loss bank [W]"], C["D"]: dt_h / r["Life [h]"],
        "Life [h]": r["Life [h]"], "Life extrapolated": r["Life extrapolated"],
    })


def _rated_point(p, m):
    """The bank at the rated point (S_RATED, unity power factor, rated voltages, T_AMB_DESIGN)."""
    pt = pd.DataFrame({"P [W]": [p.RATED_POINT["P"]], "Q [var]": [p.RATED_POINT["Q"]],
                       "T_amb [°C]": [p.T_AMB_DESIGN], "VG_LL [V]": [p.VG_LL_RATED],
                       "VDC [V]": [p.VDC_RATED], "off": [False], "count": [1]})
    return CF.assess_points(pt, m, p).T.rename(columns={0: "rated point"})


def _rating_checks(p, res):
    """Number of profile samples that break each rating (or whose life is an extrapolation)."""
    w = res["count"]
    checks = {
        f"V per can above V_R = {p.V_R:.0f} V  [B25694M] p.3": res["flag V > V_R"],
        f"V per can above {p.V_MAX_TABLE[0][0]:g} V_R  [B25694M] p.3": res["flag V > 1.1 V_R"],
        "I per can above I_max at T_amb  [B25694M] p.4, p.11": res["flag I > I_max"],
        f"Hot spot above {p.T_HS_MAX:.0f} °C  [B25694M] p.3": res["flag T_HS > T_HS,max"],
        f"Modulation index above {p.M_MAX[p.MODULATION]:.3g} ({p.MODULATION})  [KR06] Eq. (5)": res["flag M > M_max"],
        "Life extrapolated outside the datasheet curves  [B25694M] p.13": res["Life extrapolated"],
    }
    return pd.DataFrame({"samples [-]": {k: int(w[v.to_numpy(bool)].sum()) for k, v in checks.items()},
                         "share of profile [%]": {k: 100 * w[v.to_numpy(bool)].sum() / w.sum() for k, v in checks.items()}})


def _lifetime_model_table(p, m):
    """Constants of the lifetime model and the check of the fit."""
    keys = ["model", "Ea [eV]", "n [-]", "Ea fit [eV]", "n fit [-]", "fit max error [-]", "n in WB14 range",
            "free fit L0 / L_REF [-]", "free fit Ea [eV]", "free fit n [-]"]
    out = {k: m[k] for k in keys if k in m}
    out.update({"L_REF [h]": p.L_REF, "T_HS_REF [°C]": p.T_HS_REF, "V_REF [V]": p.V_REF})
    if "curve T range [°C]" in m:
        out["curve T range [°C]"] = "{:g} ... {:g}".format(*m["curve T range [°C]"])
        out["curve V / V_R range [-]"] = "{:g} ... {:g}".format(*m["curve V range [-]"])
    return pd.DataFrame({"value": {k: str(v) for k, v in out.items()}})


def _fit_curves(p, m):
    """Fitted lifetime law along V / V_R at the hot spots of the datasheet curves, for the figure."""
    if not p.LIFETIME_POINTS:
        return {}, None
    T_all = sorted({float(T) for d in p.LIFETIME_POINTS.values() for T in d["T"]})
    V = np.linspace(0.8, 1.2, 81)
    curves = {T: (V, CF.arrhenius_life(T, V, m["Ea [eV]"], m["n [-]"], p)) for T in T_all}
    text = f"Ea = {m['Ea [eV]']:.3g} eV, n = {m['n [-]']:.3g}"
    if "fit max error [-]" in m and p.LIFETIME_MODEL == "arrhenius_fit":
        text += f"\nlargest error {100 * m['fit max error [-]']:.1f} %"
    return curves, text


def _lifetime_and_reliability(p, res, m):
    """
    Miner's rule and Monte Carlo for one can; the bank of N_CANS cans in series. With drift (DRIFT) the
    life of one can and the Monte Carlo lives include the drift; the life of the new can without drift
    is kept as "Life of one can, no drift". Returns the table, the MC lives, the Weibull groups, the B_x
    lives and the drift path (empty without drift).
    """
    cnt = res["count"].to_numpy(float)
    bx = f"B{p.B_PERCENT:g}"
    mi = CF.miners_rule_lifetime(res["Life [h]"], cnt, p)
    w = cnt * p.SECONDS_PER_SAMPLE / 3600.0
    dmg = w / res["Life [h]"].to_numpy(float)
    extrap = res["Life extrapolated"].to_numpy(bool)
    drift, path = {}, pd.DataFrame()
    life = mi["life [years]"]
    if CF.drift_active(p):
        drift, path = CF.drift_lifetime(res, m, p)
        life = drift["Life of one can, with drift [years]"]
    s = {"Life of one can, Miner [years]": life,
         "Drift on [-]": 1.0 if drift else 0.0,
         "Life of one can, no drift [years]": mi["life [years]"],
         "Life consumed per profile [%]": 100 * mi["damage per profile [-]"],
         "Profile length [h]": mi["profile [h]"],
         "Damage from extrapolated points [%]": 100 * dmg[extrap].sum() / dmg.sum() if dmg.sum() > 0 else np.nan,
         "Cans in series [-]": p.N_CANS}
    s.update({k: v for k, v in drift.items() if k != "Life of one can, no drift [years]"})
    lives, groups, b_lives = None, {}, {}
    if p.MONTE_CARLO:
        lives = CF.mc_lives_can(res["T_HS [°C]"], res["T_amb [°C]"], res["V per can [V]"] / p.V_REF, cnt, m, p)
        r = CF.bank_reliability(lives, p)
        s.update(r)
        s.update(CF.reference_reliability(life, p))
        eta, beta = r["MC eta can [years]"], r["MC beta [-]"]
        groups = {"Can": (eta, beta, 1), "Bank": (eta, beta, p.N_CANS)}
        b_lives = {"Can": r[f"MC {bx} can [years]"], "Bank": r[f"MC {bx} bank of {p.N_CANS} [years]"],
                   "Bank, samples": r[f"MC {bx} bank of {p.N_CANS} from samples [years]"]}
    return pd.DataFrame({"DC-link bank": s}), lives, groups, b_lives, path


def mother_function(P_in, Q_in, T_amb_in, seconds_per_sample=1.0, VG_LL_in=None, VDC_in=None, **overrides):
    """
    DC-link capacitor lifetime and reliability over one mission profile.

    Parameters
    ----------
    P_in               [W]   active power per sample at the inverter AC terminals
    Q_in               [var] reactive power per sample, > 0 capacitive, < 0 inductive
    T_amb_in           [°C]  ambient temperature of the cans per sample, or one value for all
    seconds_per_sample [s]   duration of one sample
    VG_LL_in           [V]   grid line-to-line voltage (rms) per sample, or one value; None = rated
    VDC_in             [V]   DC-link voltage per sample, or one value; None = rated
    overrides                inputs of Input_parameters_class to replace for this run, e.g. N_PARALLEL=7

    Returns
    -------
    dict with the DataFrames (profile, points, lifetime, checks, lifetime model, rated point,
    MC lives) and the folders written.
    """
    t_start = time.time()
    p = Input_parameters_class(P_in, Q_in, T_amb_in, seconds_per_sample, VG_LL_in, VDC_in)
    _apply_overrides(p, overrides)

    # ----------------------------------------#
    # Checks
    # ----------------------------------------#
    for w in CF.validate_mission_profile(p):
        print("WARNING:", w)
    CF.validate_lifetime_model(p)
    run_dir, df_dir, fig_dir = CF.create_results_folders(p)
    print(f"Mission profile: {p.PROFILE_SIZE} samples of {p.SECONDS_PER_SAMPLE:g} s ({p.PROFILE_HOURS:.4g} h)")
    print(f"Bank: {p.N_SERIES} x {p.N_PARALLEL} {p.CAN_NAME}, lifetime model '{p.LIFETIME_MODEL}'")
    print(f"Results: {run_dir}")

    # ----------------------------------------#
    # Lifetime model and rated point
    # ----------------------------------------#
    m = CF.lifetime_constants(p)
    if "n in WB14 range" in m and not m["n in WB14 range"]:
        print(f"WARNING: fitted voltage exponent n = {m['n fit [-]']:.2f} outside {p.N_RANGE_WB} of [WB14].")
    df_model = _lifetime_model_table(p, m)
    df_rated = _rated_point(p, m)

    # ----------------------------------------#
    # Operating points
    # ----------------------------------------#
    points, inverse = CF.unique_operating_points(p)
    print(f"Unique operating points: {len(points)} ({(~points['off']).sum()} in operation)")
    res = CF.assess_points(points, m, p)
    df_profile = _profile_frame(p, res, inverse)
    df_checks = _rating_checks(p, res)

    # ----------------------------------------#
    # Lifetime and reliability
    # ----------------------------------------#
    df_life, lives, groups, b_lives, df_drift = _lifetime_and_reliability(p, res, m)
    df_mc = pd.DataFrame({"life of one can [years]": lives}) if lives is not None else pd.DataFrame()

    # ----------------------------------------#
    # Save and plot
    # ----------------------------------------#
    frames = {"df_1_profile": df_profile, "df_2_operating_points": res, "df_3_lifetime_reliability": df_life,
              "df_4_rating_checks": df_checks, "df_5_lifetime_model": df_model, "df_6_rated_point": df_rated,
              "df_7_MC_lives": df_mc, "df_8_drift": df_drift}
    if p.SAVE_DATAFRAMES:
        for name, df in frames.items():
            if not df.empty:
                out = df.astype(str) if name == "df_6_rated_point" else df
                out.to_parquet(f"{df_dir}/{name}.parquet", index=name in (
                    "df_3_lifetime_reliability", "df_4_rating_checks", "df_5_lifetime_model", "df_6_rated_point"))
    if p.SAVE_FIGURES:
        fit_curves, fit_text = _fit_curves(p, m)
        miner_life = {"life": df_life.at["Life of one can, no drift [years]", "DC-link bank"],
                      "rated": float(df_rated.at["Life [h]", "rated point"]) / p.HOURS_PER_YEAR}
        if not df_drift.empty:
            miner_life["drift"] = df_life.at["Life of one can, with drift [years]", "DC-link bank"]
        PF.plot_all(df_profile, p, fig_dir, fit_curves, fit_text, groups, b_lives, lives, miner_life,
                    drift_path=df_drift if not df_drift.empty else None)

    # ----------------------------------------#
    # Summary
    # ----------------------------------------#
    bx = f"B{p.B_PERCENT:g}"
    rp = df_rated["rated point"]
    print(f"\nRated point ({p.S_RATED / 1e6:g} MVA, pf 1, {p.VDC_RATED:g} V, {p.T_AMB_DESIGN:g} °C): "
          f"{rp['I per can [A]']:.1f} A per can, {rp['P loss per can [W]']:.2f} W, hot spot {rp['T_HS [°C]']:.1f} °C, "
          f"life {float(rp['Life [h]']) / p.HOURS_PER_YEAR:.4g} years (design {p.LIFE_DESIGN_YEARS:g} years)")
    print(f"Lifetime model: Ea = {m['Ea [eV]']:.3g} eV, n = {m['n [-]']:.3g}")
    if not df_drift.empty:
        dl = df_life["DC-link bank"]
        on = ", ".join(f"{k} {d['eol'] * 100:+g} %" for k, d in p.DRIFT_PARAMETERS.items() if d["on"])
        t_lim = dl["Hot-spot limit reached after [years]"]
        print(f"Drift on ({on} at end of life): life of one can {dl['Life of one can, no drift [years]']:.4g} -> "
              f"{dl['Life of one can, with drift [years]']:.4g} years ({dl['Life change by drift [%]']:+.3g} %), "
              f"hot spot at end of life {dl['T_HS max at end of life [°C]']:.1f} °C, limit "
              + (f"reached after {t_lim:.4g} years" if np.isfinite(t_lim) else "not reached"))
    cols = [c for c in ("Life of one can, Miner [years]", "Damage from extrapolated points [%]", "MC beta [-]",
                        f"MC {bx} can [years]", f"MC {bx} bank of {p.N_CANS} [years]") if c in df_life.index]
    print("\nLifetime and reliability" + (" (with drift)" if not df_drift.empty else ""))
    print(df_life.loc[cols].apply(pd.to_numeric).map(lambda v: f"{v:.4g}").to_string())
    bad = df_checks[df_checks["samples [-]"] > 0]
    print("\nRating checks:", "all met" if bad.empty else "\n" + bad.to_string())
    print(f"\nDone in {time.time() - t_start:.1f} s")

    return {**frames, "run_dir": run_dir, "dataframe_dir": df_dir, "figure_dir": fig_dir}
