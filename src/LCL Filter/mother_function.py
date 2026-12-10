"""
mother_function.py

Runs the LCL filter lifetime and reliability module of PEARL over one mission profile:

    inputs and checks          Input_parameters_class, LCL design check, profile and numerics checks
    designs                    inductors L1 and L2, capacitor life law, rated reference of the inductors
    operating points           samples with the same rounded P, Q, VG_LL, VDC, T_amb solved once; every
                               P, Q, VG_LL, VDC solved electrically once, then every ambient of it thermally
    lifetime                   Miner's rule over the profile, per component (with and without harmonics)
    drift (optional)           the filter solved at a few capacitor states; cans and inductors age along them
    reliability                Monte Carlo over the whole profile, Weibull, groups and the whole filter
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


COMPONENTS = ("L1", "C", "L2")


def _apply_overrides(p, overrides):
    """
    Replace inputs of Input_parameters_class for this run (e.g. S_OFF, CAPACITOR_RATING, MC_RUNS).
    Only names that exist are accepted. Quantities derived inside Input_parameters (rated current,
    modulation index, time step, ...) are not recomputed, so override only inputs they do not use.
    """
    for name, value in overrides.items():
        if not hasattr(p, name):
            raise AttributeError(f"Input_parameters_class has no input '{name}'.")
        setattr(p, name, value)


def _electrical_row(e, p):
    """Electrical results of one operating point kept per sample."""
    keys = ["M [-]", "I_L1 RMS [A]", "I_L1 fundamental [A]", "I_L1 harmonics [A]", "I_L1 peak [A]",
            "I_C RMS [A]", "I_C fundamental [A]", "I_C harmonics [A]", "I_C peak [A]",
            "I_L2 RMS [A]", "I_L2 fundamental [A]", "I_L2 harmonics [A]", "I_L2 peak [A]",
            "V_L1 RMS [V]", "V_L1 peak [V]", "V_C RMS [V]", "V_C harmonics [V]", "V_C peak [V]",
            "V_L2 RMS [V]", "V_L2 peak [V]", "V_s fundamental [V]", "P_R3, 3 phases [W]",
            "TRD [%]", "worst harmonic order [-]", "worst harmonic / limit [-]", "IEEE 1547 met",
            "P check [W]", "Q check [var]"]
    return {f"el | {k}": e[k] for k in keys}


def _evaluate_points(p, points, pq, designs, ref, kc, m):
    """
    Every unique operating point. Each P, Q, VG_LL, VDC is solved electrically once (its waveforms are
    dropped afterwards to keep the memory small), then each of its ambients thermally.
    Returns a DataFrame with one row per unique point.
    """
    rows = [None] * len(points)
    on = points[~points["off"]]
    groups = on.groupby("el_index").groups
    t0, n_el = time.time(), len(groups)
    for i, (k, idx) in enumerate(groups.items(), start=1):
        P, Q, VG, VDC = pq[k]
        op = CF.electrical_operating_point(P, Q, p, VG_LL=VG, VDC=VDC)
        el = _electrical_row(CF.electrical_summary(op, p), p)
        for j in idx:
            T_amb = points.at[j, "T_amb [°C]"]
            r = dict(el)
            for n in ("L1", "L2"):
                full = CF.assess_inductor(op, n, designs[n], ref[n], T_amb, kc, p)
                fund = CF.assess_inductor(op, n, designs[n], ref[n], T_amb, kc, p, fundamental_only=True)
                r.update({f"{n} | {key}": v for key, v in full.items()})
                r[f"{n} | fundamental only T_hs [°C]"] = fund["T_hs [°C]"]
                r[f"{n} | fundamental only Life [h]"] = fund["Life [h]"]
            full = CF.assess_capacitor(op, m, T_amb, p)
            fund = CF.assess_capacitor(op, m, T_amb, p, fundamental_only=True)
            r.update({f"C | {key}": v for key, v in full.items()})
            r["C | fundamental only T_hs [°C]"] = fund["T_hs [°C]"]
            r["C | fundamental only Life to 3 % [h]"] = fund["Life to 3 % [h]"]
            rows[j] = r
        if i % 50 == 0 or i == n_el:
            print(f"  electrical points {i}/{n_el}  ({time.time() - t0:.0f} s)")

    template = next((r for r in rows if r is not None), None)
    for j in points.index[points["off"]]:                       # inverter off: no stress, components at ambient
        T_amb = points.at[j, "T_amb [°C]"]
        r = {k: (np.nan if k.startswith("el |") else 0.0) for k in (template or {})}
        for n in ("L1", "L2"):
            off = CF.inductor_off(T_amb, kc, p)
            r.update({f"{n} | {key}": v for key, v in off.items()})
            r[f"{n} | fundamental only T_hs [°C]"] = T_amb
            r[f"{n} | fundamental only Life [h]"] = off["Life [h]"]
        off = CF.capacitor_off(T_amb, p)
        r.update({f"C | {key}": v for key, v in off.items()})
        r["C | fundamental only T_hs [°C]"] = T_amb
        r["C | fundamental only Life to 3 % [h]"] = np.inf
        rows[j] = r
    return pd.concat([points.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def _profile_frame(p, res, inverse):
    """One row per profile sample, the columns of Plotting_functions_class.COL."""
    C = PF.COL
    r = res.iloc[inverse].reset_index(drop=True)
    dt_h = p.SECONDS_PER_SAMPLE / 3600.0
    with np.errstate(divide="ignore"):
        df = pd.DataFrame({
            C["P"]: p.P, C["Q"]: p.Q, C["S"]: p.S, C["pf"]: p.PF, C["T_amb"]: p.T_AMB,
            C["V_LL"]: p.VG_LL, "VDC [V]": p.VDC,
            C["I_L1"]: r["el | I_L1 RMS [A]"].fillna(0.0), C["I_C"]: r["el | I_C RMS [A]"].fillna(0.0),
            C["I_L2"]: r["el | I_L2 RMS [A]"].fillna(0.0), C["V_C"]: r["el | V_C RMS [V]"].fillna(0.0),
            C["V_C_pk"]: r["el | V_C peak [V]"].fillna(0.0), C["M"]: r["el | M [-]"], C["TRD"]: r["el | TRD [%]"],
            C["L1_T"]: r["L1 | T_hs [°C]"], C["L2_T"]: r["L2 | T_hs [°C]"], C["C_T"]: r["C | T_hs [°C]"],
            C["L1_P"]: r["L1 | P_total [W]"], C["L2_P"]: r["L2 | P_total [W]"], C["C_P"]: r["C | P total [W]"],
            C["L1_D"]: dt_h / r["L1 | Life [h]"], C["L2_D"]: dt_h / r["L2 | Life [h]"],
            C["C_D"]: dt_h / r["C | Life to 3 % [h]"],
        })
    return df


def _last_cycle(p, op):
    """Waveforms of the last grid cycle, with their fundamentals, and the spectra of the last sample."""
    W = PF.WAVE
    N = len(op["t"])
    wave = pd.DataFrame({W["t"]: op["t"]})
    spec = pd.DataFrame({"order [-]": op["h"], "frequency [Hz]": op["h"] * p.F_GRID})
    for k in ("I_L1", "V_L1", "I_C", "V_C", "I_L2", "V_L2"):
        wave[W[k]] = op["wave"][k]
        wave[W[k] + " fundamental"] = CF.harmonic_waveform(op["phasors"][k][:1], [1], N)
        spec[f"{k} rms [{'A' if k[0] == 'I' else 'V'}]"] = np.abs(op["phasors"][k]) / np.sqrt(2.0)
    spec["V_s rms [V]"] = np.abs(op["phasors"]["V_s"]) / np.sqrt(2.0)
    return wave, spec


def _rating_checks(p, res):
    """Number of profile samples that break each rating, per component."""
    w = res["count"]
    checks = {
        f"L1 fundamental above I_rated (+{p.I_TOL*100:g} %)  [60076-6] 9.4.1": res["L1 | I_1 / I_rated [-]"] > 1 + p.I_TOL,
        f"L1 hot spot above class {p.INS_CLASS:.0f} °C": res["L1 | T_hs [°C]"] > p.INS_CLASS,
        "L1 B_peak above B_sat": res["L1 | B_peak / B_sat [-]"] > 1,
        "L1 turn voltage above V_bd": res["L1 | V_turn / V_bd [-]"] >= 1,
        f"L1 core above {p.T_CORE_MAX:.0f} °C  [Liu17]": res["L1 | T_core estimate [°C]"] > p.T_CORE_MAX,
        f"L2 fundamental above I_rated (+{p.I_TOL*100:g} %)  [60076-6] 9.4.1": res["L2 | I_1 / I_rated [-]"] > 1 + p.I_TOL,
        f"L2 hot spot above class {p.INS_CLASS:.0f} °C": res["L2 | T_hs [°C]"] > p.INS_CLASS,
        "L2 B_peak above B_sat": res["L2 | B_peak / B_sat [-]"] > 1,
        "L2 turn voltage above V_bd": res["L2 | V_turn / V_bd [-]"] >= 1,
        f"L2 core above {p.T_CORE_MAX:.0f} °C  [Liu17]": res["L2 | T_core estimate [°C]"] > p.T_CORE_MAX,
        f"C current above I_max {p.I_MAX:.0f} A  [B3237X]": res["C | I / I_max [-]"] > 1,
        f"C peak voltage above V_N {p.V_N:.0f} V  [B3237X]": res["C | V_peak / V_N [-]"] > 1,
        f"C hot spot above {p.T_HS_MAX:.0f} °C  [B3237X]": res["C | T_hs [°C]"] > p.T_HS_MAX,
        "Grid current above IEEE 1547 limits  [1547] 7.3": res["el | IEEE 1547 met"].eq(False) & ~res["off"],
    }
    return pd.DataFrame({"samples [-]": {k: int(w[v.fillna(False).to_numpy(bool)].sum()) for k, v in checks.items()}})


def _drift(p, points, pq, designs, ref, kc, m, res):
    """
    Capacitor drift: the operating points solved again with the cans at the damage levels
    (drift_levels, level 0 is res), then the lives along the path of the cans (drift_lifetime).
    """
    levels = CF.drift_levels(p)
    states = [res]
    for D in levels[1:]:
        q, mq = CF.drift_state(p, m, D)
        print(f"Drift state of the cans D = {D:g}: C x {q.CAPACITOR_RATING / p.CAPACITOR_RATING:.4g}, "
              f"R_s x {q.RS_20 / p.RS_20:.4g}, R_th x {mq['Rth'] / m['Rth']:.4g}")
        states.append(_evaluate_points(q, points, pq, designs, ref, kc, mq))
    T = {n: np.array([st[f"{n} | T_hs [°C]"].to_numpy(float) for st in states]) for n in COMPONENTS}
    V = np.array([st["C | V_rms / V_RMS [-]"].to_numpy(float) for st in states])
    return CF.drift_lifetime(levels, T, V, res["count"].to_numpy(float), res["T_amb [°C]"].to_numpy(float),
                             kc, m, p)


def _lifetime_and_reliability(p, res, kc, m, drift=None):
    """
    Miner's rule and Monte Carlo per component; groups and the whole filter. With drift (dict of
    Calculation_functions.drift_lifetime) "Life, Miner" and the Monte Carlo lives include the drift; the life
    of the new filter is kept as "Life, no drift".
    """
    cnt = res["count"].to_numpy(float)
    T_amb = res["T_amb [°C]"].to_numpy(float)
    life_col = {"L1": "L1 | Life [h]", "L2": "L2 | Life [h]", "C": "C | Life to 3 % [h]"}
    fund_col = {"L1": "L1 | fundamental only Life [h]", "L2": "L2 | fundamental only Life [h]",
                "C": "C | fundamental only Life to 3 % [h]"}
    n_units = {"L1": p.N_PER_GROUP, "L2": p.N_PER_GROUP, "C": p.N_CANS}
    bx = f"B{p.B_PERCENT:g}"

    summary, lives, groups = {}, {}, {}
    for n in COMPONENTS:
        mi = CF.miners_rule_lifetime(res[life_col[n]], cnt, p)
        mf = CF.miners_rule_lifetime(res[fund_col[n]], cnt, p)
        life = drift["summary"][n]["Life, with drift [years]"] if drift else mi["life [years]"]
        s = {"Life, Miner [years]": life,
             "Drift on [-]": 1.0 if drift else 0.0,
             "Life, no drift [years]": mi["life [years]"],
             "Life, fundamental only [years]": mf["life [years]"],
             "Life lost to harmonics [%]": 100 * (1 - mi["life [h]"] / mf["life [h]"]) if np.isfinite(mf["life [h]"]) else np.nan,
             "Life consumed per profile [%]": 100 * mi["damage per profile [-]"],
             "Profile length [h]": mi["profile [h]"],
             "Units in series [-]": n_units[n]}
        if drift:
            s.update({k: v for k, v in drift["summary"][n].items() if k != "Life, no drift [years]"})
        if n in ("L1", "L2"):
            s["Equivalent constant hot spot [°C]"] = CF.inductor_equivalent_hot_spot(mi["life [h]"], kc)
        if p.MONTE_CARLO:
            if drift:
                lv = drift["lives"][n]
            elif n == "C":
                lv = CF.mc_lives_capacitor(res["C | T_hs [°C]"], T_amb, res["C | V_rms / V_RMS [-]"], cnt, m, p)
            else:
                lv = CF.mc_lives_inductor(n, res[f"{n} | T_hs [°C]"], T_amb, cnt, kc, p)
            g = CF.group_reliability(lv, n_units[n], p)
            s.update({k.replace(f"group of {n_units[n]}", "group"): v for k, v in g.items()})
            if n == "C":
                s.update(CF.capacitor_reference_reliability(life, p))
            lives[n] = lv
            groups[n] = (g["MC eta [years]"], g["MC beta [-]"], n_units[n])
        summary[n] = s

    b_lives = {}
    if p.MONTE_CARLO:
        b_lives = {n: summary[n][f"MC {bx} group [years]"] for n in COMPONENTS}
        b_lives["Filter"] = CF.filter_b_life(list(groups.values()), p.B_PERCENT)
        summary["Filter"] = {
            "Units in series [-]": sum(n_units.values()),
            f"MC {bx} group [years]": b_lives["Filter"],
            f"MC {bx} group from samples [years]": CF.filter_b_life_from_samples(
                [(lives[n], n_units[n]) for n in COMPONENTS], p.B_PERCENT, seed=p.MC_SEED_CAP),
            "Life, Miner [years]": min(summary[n]["Life, Miner [years]"] for n in COMPONENTS),
        }
    return pd.DataFrame(summary).T, lives, groups, b_lives


def mother_function(P_in, Q_in, T_amb_in, seconds_per_sample=1.0, VG_LL_in=None, VDC_in=None, **overrides):
    """
    LCL filter lifetime and reliability over one mission profile.

    Parameters
    ----------
    P_in               [W]   active power per sample at the grid-side terminals of L2
    Q_in               [var] reactive power per sample, > 0 capacitive, < 0 inductive
    T_amb_in           [°C]  ambient temperature per sample, or one value for all
    seconds_per_sample [s]   duration of one sample
    VG_LL_in           [V]   grid line-to-line voltage (rms) per sample, or one value; None = rated
    VDC_in             [V]   DC-link voltage per sample, or one value; None = rated
    overrides                inputs of Input_parameters_class to replace for this run, e.g. S_OFF=10e3

    Returns
    -------
    dict with the DataFrames (profile, points, lifetime, checks, design, LCL design, last cycle,
    spectrum, MC lives) and the folders written.
    """
    t_start = time.time()
    p = Input_parameters_class(P_in, Q_in, T_amb_in, seconds_per_sample, VG_LL_in, VDC_in)
    _apply_overrides(p, overrides)

    # ----------------------------------------#
    # Checks
    # ----------------------------------------#
    CF.validate_numerics(p)
    for w in CF.validate_mission_profile(p):
        print("WARNING:", w)
    design = CF.LCL_filter_design(p)
    df_lcl = CF.check_LCL_design(p, design) if p.CHECK_DESIGN else pd.DataFrame()
    run_dir, df_dir, fig_dir = CF.create_results_folders(p)
    print(f"Mission profile: {p.PROFILE_SIZE} samples of {p.SECONDS_PER_SAMPLE:g} s ({p.PROFILE_HOURS:.4g} h)")
    print(f"Results: {run_dir}")

    # ----------------------------------------#
    # Designs and constants
    # ----------------------------------------#
    designs = CF.design_inductors(p)
    kc = CF.inductor_constants(p)
    m = CF.capacitor_constants(p)
    if not m["n_in_range"]:
        print(f"WARNING: fitted voltage exponent n = {m['n']:.2f} outside {p.N_RANGE_WB} of [WB14].")
    op_rated = CF.electrical_operating_point(p.RATED_POINT["P"], p.RATED_POINT["Q"], p, capacitor_rating=1.0)
    ref = CF.inductor_rated_reference(op_rated, designs, kc, p)
    df_design = CF.inductor_design_table(designs, ref, kc, p)

    # ----------------------------------------#
    # Operating points
    # ----------------------------------------#
    points, inverse, pq = CF.unique_operating_points(p)
    print(f"Unique operating points: {len(points)} ({(~points['off']).sum()} in operation, "
          f"{points.loc[~points['off'], 'el_index'].nunique()} electrical points (P, Q, VG_LL, VDC) to solve)")
    res = _evaluate_points(p, points, pq, designs, ref, kc, m)
    df_profile = _profile_frame(p, res, inverse)
    df_checks = _rating_checks(p, res)

    # ----------------------------------------#
    # Lifetime and reliability
    # ----------------------------------------#
    drift = _drift(p, points, pq, designs, ref, kc, m, res) if CF.drift_active(p) else None
    df_drift = drift["path"] if drift else pd.DataFrame()
    df_life, lives, groups, b_lives = _lifetime_and_reliability(p, res, kc, m, drift)
    df_mc = pd.DataFrame({f"{n} life of one unit [years]": lv for n, lv in lives.items()})

    # ----------------------------------------#
    # Last grid cycle (last sample of the profile)
    # ----------------------------------------#
    last = points.loc[inverse[-1]]
    if last["off"]:
        print("Last sample: inverter off, the last-cycle waveforms are taken at the last sample in operation.")
        on = np.flatnonzero(~points["off"].to_numpy()[inverse])
        last = points.loc[inverse[on[-1]]] if on.size else None
    df_wave, df_spec = (pd.DataFrame(), pd.DataFrame())
    if last is not None:
        P, Q, VG, VDC = pq[int(last["el_index"])]
        df_wave, df_spec = _last_cycle(p, CF.electrical_operating_point(P, Q, p, VG_LL=VG, VDC=VDC))

    # ----------------------------------------#
    # Save and plot
    # ----------------------------------------#
    frames = {"df_1_profile": df_profile, "df_2_operating_points": res, "df_3_lifetime_reliability": df_life,
              "df_4_rating_checks": df_checks, "df_5_inductor_design": df_design, "df_6_LCL_design_check": df_lcl,
              "df_7_last_grid_cycle": df_wave, "df_8_last_spectrum": df_spec, "df_9_MC_lives": df_mc,
              "df_10_drift": df_drift}
    if p.SAVE_DATAFRAMES:
        for name, df in frames.items():
            if not df.empty:
                df.to_parquet(f"{df_dir}/{name}.parquet", index=name in ("df_3_lifetime_reliability",
                              "df_4_rating_checks", "df_5_inductor_design", "df_6_LCL_design_check"))
    if p.SAVE_FIGURES:
        PF.apply_style(p)
        for f in (PF.plot_profile_operating_point, PF.plot_profile_electrical, PF.plot_profile_hot_spots,
                  PF.plot_profile_losses, PF.plot_profile_life_consumed):
            f(df_profile, p, fig_dir)
        if not df_wave.empty:
            PF.plot_last_grid_cycle(df_wave, p, fig_dir)
        if groups:
            PF.plot_unreliability(groups, b_lives, p, fig_dir, samples=lives)
            PF.plot_b10_bar(groups, b_lives, p, fig_dir)
        PF.plot_miner_life({n: float(df_life.at[n, "Life, Miner [years]"]) for n in COMPONENTS}, p, fig_dir,
                           no_drift={n: float(df_life.at[n, "Life, no drift [years]"]) for n in COMPONENTS}
                           if drift else None)
        if drift:
            PF.plot_drift(df_drift, {n: float(df_life.at[n, "Life, no drift [years]"]) for n in COMPONENTS},
                          {n: float(df_life.at[n, "Life, Miner [years]"]) for n in COMPONENTS}, p, fig_dir)

    # ----------------------------------------#
    # Summary
    # ----------------------------------------#
    bx = f"B{p.B_PERCENT:g}"
    rC = CF.assess_capacitor(op_rated, m, p.T_AMB_DESIGN, p)
    print(f"\nRated point ({p.S_RATED / 1e6:g} MVA, pf 1, {p.T_AMB_DESIGN:g} °C, design life {p.LIFE_DESIGN_YEARS:g} years): "
          f"L1, L2 hot spot {kc['theta_hs_design']:.2f} °C, "
          f"life {CF.inductor_life_hours(kc['theta_hs_design'], kc) / p.HOURS_PER_YEAR:.4g} years; "
          f"can {rC['I per can [A]']:.1f} A, hot spot {rC['T_hs [°C]']:.2f} °C, "
          f"life {rC['Life to 3 % [h]'] / p.HOURS_PER_YEAR:.4g} years (K_CAL {p.K_CAL:g})")
    if drift:
        on = ", ".join(f"{k} {d['eol'] * 100:+g} %" for k, d in p.DRIFT_PARAMETERS.items() if d["on"])
        print(f"\nDrift of the cans on ({on} at end of life)")
        for n in COMPONENTS:
            r = df_life.loc[n]
            t_lim = r["Hot-spot limit reached after [years]"]
            print(f"  {n}: life {r['Life, no drift [years]']:.4g} -> {r['Life, Miner [years]']:.4g} years "
                  f"({r['Life change by drift [%]']:+.3g} %), hot-spot limit "
                  + (f"reached after {t_lim:.4g} years" if np.isfinite(t_lim) else "not reached"))
    cols = [c for c in ("Life, Miner [years]", "Life lost to harmonics [%]", "Life consumed per profile [%]",
                        "MC beta [-]", f"MC {bx} group [years]") if c in df_life.columns]
    print("\nLifetime and reliability (groups: 3 L1, 6 cans, 3 L2 in series; Filter: all 12)"
          + (", with drift" if drift else ""))
    print(df_life[cols].apply(pd.to_numeric).map(lambda v: f"{v:.4g}").to_string())
    bad = df_checks[df_checks["samples [-]"] > 0]
    print("\nRating checks:", "all met" if bad.empty else "\n" + bad.to_string())
    print(f"\nDone in {time.time() - t_start:.0f} s")

    return {**frames, "run_dir": run_dir, "dataframe_dir": df_dir, "figure_dir": fig_dir}
