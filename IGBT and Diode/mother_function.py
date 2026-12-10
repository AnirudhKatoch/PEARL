"""
mother_function.py

Runs the IGBT and diode lifetime and reliability module of PEARL over one mission profile:

    inputs and checks          Input_parameters_class, profile, device data and lifetime model checks
    device data                on-state fits and switching energies per datasheet temperature, once per run
    heat sink                  R_th,ha sized at the rated point (switch life = LIFE_DESIGN_YEARS or hottest
                               T_vj = TJ_DESIGN), unless given
    operating points           samples with the same rounded P, Q, VG_LL, VDC evaluated once: losses over
                               one 50 Hz period at every datasheet temperature
    temperatures               losses <-> T_vj iterated over the whole profile (exact thermal steps)
    cycles                     50 Hz cycles of every operating point; slow cycles by rainflow
    lifetime                   Miner's rule for the IGBT and the diode
    reliability                Monte Carlo (MC-SDP) on the stored cycles, Weibull, switch and inverter
    drift (DRIFT = True)       the chain from the device data to the Monte Carlo solved again at DRIFT_LEVELS
                               states of V_CE, V_F and R_th, with the heat sink sized for the new device;
                               the lives with drift replace the lives of Miner's rule and of the Monte Carlo
    results                    Results/<time stamp>/Dataframes (parquet) and Results/<time stamp>/Figures

Call mother_function(P_in, Q_in, T_amb_in, seconds_per_sample, VG_LL_in, VDC_in) from another file (main.py).
Physics in Calculation_functions.py, figures in Plotting_function.py, inputs in Input_parameters.py.
"""

import time
import warnings

import numpy as np
import pandas as pd

from Input_parameters import Input_parameters_class
from Calculation_functions import Calculation_functions_class as CF
from Plotting_function import Plotting_functions_class as PF

DEVICES = (("IGBT", "I"), ("Diode", "D"))


def _apply_overrides(p, overrides):
    """
    Replace inputs of Input_parameters_class for this run (e.g. FSW, R_TH_HA, MC_RUNS).
    Only names that exist are accepted. N_SWITCHES follows N_PHASES and N_PARALLEL; other quantities
    derived inside Input_parameters (rated current, modulation index, ...) are not recomputed, so
    override only inputs they do not use.
    """
    for name, value in overrides.items():
        if not hasattr(p, name):
            raise AttributeError(f"Input_parameters_class has no input '{name}'.")
        setattr(p, name, value)
    if "N_PARALLEL" in overrides or "N_PHASES" in overrides:
        p.N_SWITCHES = 2 * p.N_PHASES * p.N_PARALLEL


def _check_lifetime_models(p):
    """The main model and every comparison model must be admissible."""
    main = p.LIFETIME_MODEL
    models = [main] + [m for m in p.LIFETIME_COMPARE if m != main]
    for m in models:
        p.LIFETIME_MODEL = m
        CF.validate_lifetime_model(p)
    p.LIFETIME_MODEL = main
    return models


def _edges(p):
    """Bin edges of the rainflow matrices (dT_j [K], T_jm [°C])."""
    a, b, s = p.MATRIX_DT
    c, d, t = p.MATRIX_TJM
    return np.arange(a, b + 0.5 * s, s), np.arange(c, d + 0.5 * t, t)


def _rated_table(p, R_ha, rated):
    """The module at the rated point (S_RATED, pf 1, rated voltages, T_AMB_DESIGN) with the heat sink used."""
    P_inv = p.N_SWITCHES * (rated["P_I"] + rated["P_D"] + rated["P_lead"])
    life = CF.rated_point_life(p, rated)
    out = {
        "R_th,ha per module [K/kW]": 1e3 * R_ha,
        "R_th,ha one heat sink for all modules [K/kW]": 1e3 * R_ha / (p.N_PHASES * p.MODULES_PER_PHASE),
        "heat sink sized by the model": p.R_TH_HA is None,
        "heat sink sized for": ("given" if p.R_TH_HA is not None else
                                f"switch life {p.LIFE_DESIGN_YEARS:g} years" if p.HEAT_SINK_SIZING == "life"
                                else f"T_vj {p.TJ_DESIGN:g} °C"),
        "Life IGBT at the rated point [years]": life["IGBT"],
        "Life diode at the rated point [years]": life["Diode"],
        "Life switch at the rated point [years]": life["Switch"],
        "phase current per module [A]": rated["op"]["I [A]"][0],
        "modulation index [-]": rated["op"]["M [-]"][0],
        "P loss IGBT [W]": rated["P_I"], "P loss diode [W]": rated["P_D"],
        "P lead loss per switch [W]": rated["P_lead"], "P loss inverter [W]": P_inv,
        "efficiency of the semiconductors [%]": 100 * p.RATED_POINT["P"] / (p.RATED_POINT["P"] + P_inv),
        "T_vj IGBT, mean [°C]": rated["Tj_I"], "T_vj IGBT, ripple peak [°C]": rated["Tj_I_max"],
        "T_vj diode, mean [°C]": rated["Tj_D"], "T_vj diode, ripple peak [°C]": rated["Tj_D_max"],
        "dT_vj 50 Hz IGBT [K]": rated["dTj_I_50Hz"], "dT_vj 50 Hz diode [K]": rated["dTj_D_50Hz"],
        "T heat sink [°C]": rated["T_hs"], "T_amb [°C]": p.T_AMB_DESIGN,
        "electro-thermal iterations [-]": rated["iterations"],
    }
    return pd.DataFrame({"rated point": out})


def _device_table(c):
    """On-state fits and switching energies at every datasheet temperature."""
    return pd.DataFrame({
        "T_vj [°C]": c["T"], "V_CE0 [V]": c["V0_I"], "r_CE [mOhm]": 1e3 * c["r_I"],
        "V_F0 [V]": c["V0_D"], "r_F [mOhm]": 1e3 * c["r_D"],
        "E_on [mJ]": 1e3 * c["E_on"], "E_off [mJ]": 1e3 * c["E_off"], "E_rec [mJ]": 1e3 * c["E_rec"],
        "energy source": c["energy_source"],
        "largest fit error IGBT [mV]": 1e3 * c["fit_error_I_V"], "largest fit error diode [mV]": 1e3 * c["fit_error_D_V"]})


def _switching_energies_both(p):
    """Switching energies from the datasheet and from the switching times (Fig_08); None where data are missing."""
    out, src = {}, p.SWITCHING_ENERGY_SOURCE
    for s in ("datasheet", "times"):
        p.SWITCHING_ENERGY_SOURCE = s
        try:
            out[s] = CF.switching_energies(p)
        except (TypeError, ValueError):
            out[s] = None
    p.SWITCHING_ENERGY_SOURCE = src
    return out


def _slow_series(p, Tb, up, dn, ton):
    """
    T_vj at the sample boundaries for the slow-cycle rainflow, with the 50 Hz ripple and its t_on at
    every boundary (boundary k carries the sample that ends there, boundary 0 the first sample).
    "periodic": the profile repeats, so the series is rotated to start and end at its hottest boundary
    and every cycle closes. Returns series, up, dn, t_on and the sample that every point belongs to.
    """
    N = up.size
    if p.THERMAL_INIT == "periodic":
        k0 = int(np.argmax(Tb[:N]))
        b = np.r_[np.arange(k0, N), np.arange(0, k0), k0]
        samp = (b - 1) % N
    else:
        b = np.arange(N + 1)
        samp = np.maximum(b - 1, 0)
    u, d = up[samp].copy(), dn[samp].copy()
    if p.THERMAL_INIT == "ambient":
        u[0] = d[0] = 0.0                                     # cold start: no ripple before the first sample
    return Tb[b], u, d, ton[samp], samp


def _cycles(p, tab, inverse, temps, rip):
    """50 Hz cycles of every operating point and the slow-cycle series of both devices."""
    out = {}
    for dev, k in DEVICES:
        R, s, Tj = rip[f"R_{k}"], rip[f"s_{k}"], temps[f"Tj_{k}"]
        cyc = CF.periodic_cycles(R, 1.0 / p.F_GRID)
        main_ton = cyc[2][np.arange(R.shape[0]), np.argmax(cyc[0], axis=1)]
        up, dn = R.max(axis=1)[inverse] * s, R.min(axis=1)[inverse] * s
        series, su, sd, ston, samp = _slow_series(p, temps[f"Tb_{k}"], up, dn, main_ton[inverse])
        out[dev] = {"cycles": cyc, "Tj": Tj, "scale": s, "up": up, "dn": dn,
                    "series": series, "s_up": su, "s_dn": sd, "s_ton": ston, "s_samp": samp,
                    "Ta_series": p.T_AMB[samp]}
    return out


def _damage(p, inverse, cyc, model, edges):
    """
    Miner damage of one pass of the profile with one lifetime model, IGBT and diode: 50 Hz cycles per
    sample and slow cycles (booked at the sample where they close), rainflow matrices, cycle cells.
    """
    main, p.LIFETIME_MODEL = p.LIFETIME_MODEL, model
    try:
        out = {}
        for dev, _ in DEVICES:
            c = cyc[dev]
            fast = CF.fast_cycle_damage(inverse, c["Tj"], c["scale"], c["cycles"], p.T_AMB, dev, p, edges)
            slow = CF.slow_cycle_damage(c["series"], c["s_up"], c["s_dn"], c["Ta_series"], c["s_ton"], dev, p, edges)
            D = fast["per_sample"].copy()
            if slow["damage"].size:
                np.add.at(D, c["s_samp"][slow["end_index"]], slow["damage"])
            total = fast["total"] + slow["total"]
            cells = CF.merge_cells([fast["cells"], slow["cells_merged"], slow["cells_absorbed"]])
            cd = float(np.sum(cells["count"] * CF.damage_per_cycle(cells["dT"], cells["Tjm"], cells["ton"], dev, p)))
            out[dev] = {"fast": fast, "slow": slow, "per_sample": D, "total": total, "cells": cells,
                        "calibration": total / cd if cd > 0 else 1.0,
                        "miner": CF.miners_rule_lifetime(total, p.PROFILE_HOURS, p)}
        return out
    finally:
        p.LIFETIME_MODEL = main


def _reliability(p, dmg, model, seed_offset=0):
    """Monte Carlo lives of the IGBT and the diode with one lifetime model; Weibull of switch and inverter."""
    main, p.LIFETIME_MODEL = p.LIFETIME_MODEL, model
    try:
        lives = {dev: CF.mc_lives(dmg[dev]["cells"], p.PROFILE_HOURS, dev, p, p.MC_SEED + seed_offset + i,
                                  dmg[dev]["calibration"]) for i, (dev, _) in enumerate(DEVICES)}
    finally:
        p.LIFETIME_MODEL = main
    rel, sw = CF.system_reliability(lives["IGBT"], lives["Diode"], p)
    lives["Switch"] = sw
    return rel, lives


def _drift(p, R_ha, op, inverse, edges, base):
    """
    Lives and hottest junctions at every drift level (Calculation_functions section 12). Level 0 is the
    new device of the main run (base = (dmg, temps, cyc, lives)); every other level solves the device data,
    losses, temperatures, cycles, Miner damage and Monte Carlo again with the main lifetime model and the
    heat sink R_ha. The Monte Carlo uses the seeds of the main run, so every sample is the same device at
    every level.
    Returns levels, Miner lives, hottest T_vj and Monte Carlo lives (or None), per device and level.
    """
    levels = CF.drift_levels(p)
    life = {dev: [] for dev, _ in DEVICES}
    Tmax = {dev: [] for dev, _ in DEVICES}
    mc = {dev: [] for dev, _ in DEVICES} if p.MONTE_CARLO else None
    for D in levels:
        if D == 0.0:
            dmg, temps, cyc, lives = base
        else:
            q = CF.drift_state(p, D, R_ha)
            c = CF.device_constants(q)
            net = CF.thermal_network(q, R_ha)
            tab = CF.loss_table(op, c, q)
            tab["T"] = c["T"]
            temps = CF.profile_temperatures(q, net, tab, inverse, c)
            rip = CF.point_ripple(q, net, tab, inverse, temps, c)
            cyc = _cycles(q, tab, inverse, temps, rip)
            dmg = _damage(q, inverse, cyc, q.LIFETIME_MODEL, edges)
            lives = _reliability(q, dmg, q.LIFETIME_MODEL)[1] if p.MONTE_CARLO else None
        for dev, k in DEVICES:
            life[dev].append(dmg[dev]["miner"]["life [years]"])
            Tmax[dev].append(float(np.max(temps[f"Tj_{k}"] + cyc[dev]["up"])))
            if mc is not None:
                mc[dev].append(lives[dev])
    return (levels, {d: np.array(v) for d, v in life.items()}, {d: np.array(v) for d, v in Tmax.items()},
            {d: np.array(v) for d, v in mc.items()} if mc is not None else None)


def _groups(p, rel):
    """Weibull groups and B_x lives for the figures."""
    bx, N = f"B{p.B_PERCENT:g}", p.N_SWITCHES
    groups = {k: (rel[f"MC eta {k} [years]"], rel[f"MC beta {k} [-]"], 1) for k in ("IGBT", "Diode", "Switch")}
    groups["Inverter"] = (rel["MC eta Switch [years]"], rel["MC beta Switch [-]"], N)
    b = {k: rel[f"MC {bx} {k} [years]"] for k in ("IGBT", "Diode", "Switch")}
    b["Inverter"] = rel[f"MC {bx} inverter of {N} [years]"]
    b["Inverter, samples"] = rel[f"MC {bx} inverter of {N} from samples [years]"]
    return groups, b


def _profile_frame(p, op_s, temps, cyc, dmg, tab, inverse):
    """One row per profile sample, the columns of Plotting_functions_class.COL."""
    C = PF.COL
    return pd.DataFrame({
        C["P"]: p.P, C["Q"]: p.Q, C["S"]: p.S, C["pf"]: p.PF, C["T_amb"]: p.T_AMB,
        C["V_LL"]: p.VG_LL, C["VDC"]: p.VDC, C["M"]: op_s["M [-]"], C["I"]: op_s["I [A]"], C["I_pk"]: op_s["I_pk [A]"],
        C["P_I"]: temps["P_I"], C["P_D"]: temps["P_D"],
        C["P_inv"]: p.N_SWITCHES * (temps["P_I"] + temps["P_D"] + tab["P_lead"][inverse]),
        C["Tj_I"]: temps["Tj_I"], C["Tj_D"]: temps["Tj_D"],
        C["Tj_I_max"]: temps["Tj_I"] + cyc["IGBT"]["up"], C["Tj_D_max"]: temps["Tj_D"] + cyc["Diode"]["up"],
        C["T_hs"]: temps["T_hs"], C["D_I"]: dmg["IGBT"]["per_sample"], C["D_D"]: dmg["Diode"]["per_sample"],
        "dTj 50 Hz IGBT [K]": cyc["IGBT"]["up"] - cyc["IGBT"]["dn"],
        "dTj 50 Hz diode [K]": cyc["Diode"]["up"] - cyc["Diode"]["dn"],
        "operating point [-]": inverse,
    })


def _points_frame(points, op, tab, rip, cyc):
    """One row per operating point: electrical point, losses at its representative T_vj, 50 Hz swing."""
    df = points.copy()
    for k in ("I [A]", "I_pk [A]", "phi [rad]", "cos_phi [-]", "M [-]"):
        df[k] = op[k]
    for dev, k in DEVICES:
        T = rip[f"T_rep_{k}"]
        df[f"T_vj rep. {dev} [°C]"] = T
        df[f"P loss {dev} at T_vj rep. [W]"] = CF.interp_rows(tab[f"P_{k}_mean"], T, tab["T"])
        R = rip[f"R_{k}"]
        df[f"dTj 50 Hz {dev} at T_vj rep. [K]"] = R.max(axis=1) - R.min(axis=1)
        df[f"50 Hz cycles per period {dev} [-]"] = cyc[dev]["cycles"][3].sum(axis=1)
    df["P lead loss per switch [W]"] = tab["P_lead"]
    return df


def _rating_checks(p, op_s, df):
    """Number of profile samples that break each rating."""
    C = PF.COL
    flags = CF.rating_checks(op_s, df[C["Tj_I_max"]].to_numpy(), df[C["Tj_D_max"]].to_numpy(),
                             df[C["T_hs"]].to_numpy(), p)
    src = {"flag V_DC > V_SC": f"V_DC above V_SC = {p.V_SC:.0f} V  [FF1800] p.2",
           "flag I_pk > I_CRM": f"Peak current above I_CRM = {p.IC_RM:,.0f} A  [FF1800] p.2",
           "flag I > I_C,DC": f"rms current above I_C,DC = {p.IC_DC:,.0f} A  [FF1800] p.2",
           "flag Tvj IGBT > Tvj,op,max": f"T_vj IGBT above {p.TVJ_OP_MAX:.0f} °C  [FF1800] p.3",
           "flag Tvj diode > Tvj,op,max": f"T_vj diode above {p.TVJ_OP_MAX:.0f} °C  [FF1800] p.4",
           "flag T_hs > T_BP,max": f"Heat sink above T_BP,max = {p.T_BP_MAX:.0f} °C  [FF1800] p.4",
           "flag M > M_max": f"Modulation index above {p.M_MAX[p.MODULATION]:.3g} ({p.MODULATION})  [Hol03]"}
    n = p.PROFILE_SIZE
    cnt = {src[k]: int(np.count_nonzero(np.broadcast_to(v, (n,)))) for k, v in flags.items()}
    return pd.DataFrame({"samples [-]": cnt, "share of profile [%]": {k: 100 * v / n for k, v in cnt.items()}})


def _lifetime_table(p, dmg, rel, temps, cyc, drift=None):
    """
    Miner and Monte Carlo results of the main lifetime model, one column per device. With drift, the life
    of Miner's rule and the Monte Carlo are the lives with drift; the life without drift is kept beside them.
    Life consumed and temperatures are those of the new device.
    """
    bx, N = f"B{p.B_PERCENT:g}", p.N_SWITCHES
    rows = {}
    for dev, k in DEVICES:
        d = dmg[dev]
        rows[dev] = {
            "Life, Miner [years]": drift["summary"][dev]["Life, with drift [years]"] if drift else d["miner"]["life [years]"],
            "Drift on [-]": 1.0 if drift else 0.0,
            "Life, no drift [years]": d["miner"]["life [years]"],
            "Life consumed per profile [%]": 100 * d["total"],
            "Damage share of 50 Hz cycles [%]": 100 * d["fast"]["total"] / d["total"] if d["total"] > 0 else np.nan,
            "Slow cycles counted [-]": d["slow"]["n_cycles"],
            "T_vj mean [°C]": float(np.mean(temps[f"Tj_{k}"])),
            "T_vj max incl. 50 Hz ripple [°C]": float(np.max(temps[f"Tj_{k}"] + cyc[dev]["up"])),
            "dT_vj 50 Hz max [K]": float(np.max(cyc[dev]["up"] - cyc[dev]["dn"])),
        }
    rows["Switch"] = {k: min(rows["IGBT"][k], rows["Diode"][k]) for k in ("Life, Miner [years]", "Life, no drift [years]")}
    rows["Switch"]["Drift on [-]"] = rows["IGBT"]["Drift on [-]"]
    if drift:
        for dev in ("IGBT", "Diode", "Switch"):
            s = drift["summary"][dev]
            rows[dev]["T_vj max at the end of life [°C]"] = s["T_vj max at the end of life [°C]"]
            rows[dev]["T_vj,op,max reached after [years]"] = s["T_vj,op,max reached after [years]"]
    rows["Inverter"] = {}
    if rel is not None:
        for dev in ("IGBT", "Diode", "Switch"):
            rows[dev].update({"MC eta [years]": rel[f"MC eta {dev} [years]"], "MC beta [-]": rel[f"MC beta {dev} [-]"],
                              f"MC {bx} [years]": rel[f"MC {bx} {dev} [years]"]})
        rows["Inverter"] = {"MC eta [years]": rel[f"MC eta inverter of {N} [years]"],
                            "MC beta [-]": rel["MC beta Switch [-]"],
                            f"MC {bx} [years]": rel[f"MC {bx} inverter of {N} [years]"],
                            f"MC {bx} from samples [years]": rel[f"MC {bx} inverter of {N} from samples [years]"],
                            "Switches in series [-]": N}
    rows["Inverter"]["Profile length [h]"] = p.PROFILE_HOURS
    return pd.DataFrame(rows)


def _matrix_frame(dmg, edges):
    """Rainflow matrices as a long table: one row per non-empty cell, device and cycle type."""
    ex, ey = edges
    rows = []
    for dev, _ in DEVICES:
        for kind, src in (("50 Hz", dmg[dev]["fast"]), ("slow", dmg[dev]["slow"])):
            H, Dm = src["matrix_counts"], src["matrix_damage"]
            i, j = np.nonzero((H != 0) | (Dm != 0))
            rows.append(pd.DataFrame({"device": dev, "cycles": kind, "dT_j from [K]": ex[i], "dT_j to [K]": ex[i + 1],
                                      "T_jm from [°C]": ey[j], "T_jm to [°C]": ey[j + 1],
                                      "count [-]": H[i, j], "damage [-]": Dm[i, j]}))
    return pd.concat(rows, ignore_index=True)


def _period(p, df, op_s, tab, inverse, rip, c):
    """Current, losses and T_vj over one period of the profile sample with the hottest IGBT junction (Fig_06)."""
    C = PF.COL
    s = int(np.argmax(df[C["Tj_I_max"]].to_numpy()))
    j = inverse[s]
    Np = p.SAMPLES_PER_PERIOD
    th = 2.0 * np.pi * np.arange(Np) / Np
    wI = CF.interp_rows(tab["P_I"][[j]], [df[C["Tj_I"]].iloc[s]], c["T"])[0]
    wD = CF.interp_rows(tab["P_D"][[j]], [df[C["Tj_D"]].iloc[s]], c["T"])[0]
    sc, pre = PF._power_scale(p)
    return {"t_ms": 1e3 * th / (2.0 * np.pi * p.F_GRID), "i": op_s["I_pk [A]"][s] * np.sin(th), "P_I": wI, "P_D": wD,
            "Tj_I": df[C["Tj_I"]].iloc[s] + rip["R_I"][j] * rip["s_I"][s],
            "Tj_D": df[C["Tj_D"]].iloc[s] + rip["R_D"][j] * rip["s_D"][s],
            "label": (f"Hottest sample: P {p.P[s] / sc:.3g} {pre}W, Q {p.Q[s] / sc:.3g} {pre}var, "
                      f"T_amb {p.T_AMB[s]:.1f} °C")}


def _lifetime_curves(p):
    """N_f over dT_j of the main lifetime model (Fig_12): IGBT at three T_jm and two heating times, one diode line."""
    dT = np.logspace(np.log10(5.0), np.log10(150.0), 120)
    t50 = 0.5 / p.F_GRID
    curves = {}
    for Tjm in (60.0, 90.0, 120.0):
        for ton, lab in ((t50, f"{1e3 * t50:g} ms"), (60.0, "60 s")):
            curves[f"IGBT, T_jm {Tjm:g} °C, t_on {lab}"] = (dT, CF.cycles_to_failure(dT, Tjm, ton, "IGBT", p))
    curves["diode, T_jm 90 °C, t_on 60 s"] = (dT, CF.cycles_to_failure(dT, 90.0, 60.0, "Diode", p))
    return {"model": p.LIFETIME_MODEL, "curves": curves}


def mother_function(P_in, Q_in, T_amb_in, seconds_per_sample=1.0, VG_LL_in=None, VDC_in=None, **overrides):
    """
    IGBT and diode lifetime and reliability over one mission profile.

    Parameters
    ----------
    P_in               [W]   active power per sample at the inverter AC terminals
    Q_in               [var] reactive power per sample, > 0 capacitive, < 0 inductive
    T_amb_in           [°C]  ambient (cooling air) temperature per sample, or one value for all
    seconds_per_sample [s]   duration of one sample
    VG_LL_in           [V]   grid line-to-line voltage (rms) per sample, or one value; None = rated
    VDC_in             [V]   DC-link voltage per sample, or one value; None = rated
    overrides                inputs of Input_parameters_class to replace for this run, e.g. FSW=4e3

    Returns
    -------
    dict with the DataFrames (profile, operating points, lifetime, checks, lifetime models, rated point,
    device data, rainflow matrices, MC lives), the timing and the folders written.
    """
    t_start = time.time()
    timing = {}
    p = Input_parameters_class(P_in, Q_in, T_amb_in, seconds_per_sample, VG_LL_in, VDC_in)
    _apply_overrides(p, overrides)

    # ----------------------------------------#
    # Checks
    # ----------------------------------------#
    for w in CF.validate_mission_profile(p):
        print("WARNING:", w)
    models = _check_lifetime_models(p)
    c = CF.device_constants(p)                       # also checks the device data
    run_dir, df_dir, fig_dir = CF.create_results_folders(p)
    print(f"Mission profile: {p.PROFILE_SIZE} samples of {p.SECONDS_PER_SAMPLE:g} s ({p.PROFILE_HOURS:.4g} h)")
    print(f"Inverter: {p.N_SWITCHES} switches, {p.MODULE_NAME}, {p.MODULATION}, f_sw {p.FSW / 1e3:g} kHz, "
          f"lifetime model '{p.LIFETIME_MODEL}'")
    print(f"Results: {run_dir}")
    timing["checks and device data"] = time.time() - t_start

    # ----------------------------------------#
    # Heat sink at the rated point
    # ----------------------------------------#
    t = time.time()
    R_ha, rated = CF.size_heat_sink(p, c)
    net = CF.thermal_network(p, R_ha)
    df_rated = _rated_table(p, R_ha, rated)
    timing["heat sink"] = time.time() - t

    # ----------------------------------------#
    # Operating points: losses over one period
    # ----------------------------------------#
    t = time.time()
    points, inverse = CF.unique_operating_points(p)
    print(f"Unique operating points: {len(points)} ({(~points['off']).sum()} in operation)")
    op = CF.inverter_operating_point(points["P [W]"].to_numpy(), points["Q [var]"].to_numpy(),
                                     points["VG_LL [V]"].to_numpy(), points["VDC [V]"].to_numpy(), p)
    tab = CF.loss_table(op, c, p)
    tab["T"] = c["T"]
    op_s = {k: np.asarray(v)[inverse] for k, v in op.items()}
    timing["losses"] = time.time() - t

    # ----------------------------------------#
    # Temperatures and cycles
    # ----------------------------------------#
    t = time.time()
    temps = CF.profile_temperatures(p, net, tab, inverse, c)
    rip = CF.point_ripple(p, net, tab, inverse, temps, c)
    cyc = _cycles(p, tab, inverse, temps, rip)
    for dev, _ in DEVICES:
        over = np.mean(cyc[dev]["Tj"] + cyc[dev]["up"] > p.TVJ_OP_MAX)
        if over > 0:
            warnings.warn(f"{dev}: T_vj above {p.TVJ_OP_MAX:.0f} °C in {100 * over:.2f} % of the profile; "
                          f"the device would not survive and its life is not meaningful.")
    timing["temperatures and cycles"] = time.time() - t

    # ----------------------------------------#
    # Lifetime and reliability
    # ----------------------------------------#
    t = time.time()
    edges = _edges(p)
    bx = f"B{p.B_PERCENT:g}"
    results, model_results, rows = {}, {}, []
    for i, model in enumerate(models):
        dmg = _damage(p, inverse, cyc, model, edges)
        rel, lives = _reliability(p, dmg, model, seed_offset=10 * i) if p.MONTE_CARLO else (None, None)
        results[model] = (dmg, rel, lives)
        model_results[model] = {dev: dmg[dev]["miner"]["life [years]"] for dev, _ in DEVICES}
        for dev, _ in DEVICES:
            rows.append({"lifetime model": model, "main model": model == p.LIFETIME_MODEL, "device": dev,
                         "Life, Miner [years]": dmg[dev]["miner"]["life [years]"],
                         "Damage share of 50 Hz cycles [%]": 100 * dmg[dev]["fast"]["total"] / dmg[dev]["total"]
                         if dmg[dev]["total"] > 0 else np.nan,
                         f"MC {bx} [years]": rel[f"MC {bx} {dev} [years]"] if rel else np.nan})
        if rel:
            rows.append({"lifetime model": model, "main model": model == p.LIFETIME_MODEL,
                         "device": f"Inverter ({p.N_SWITCHES} switches)",
                         f"MC {bx} [years]": rel[f"MC {bx} inverter of {p.N_SWITCHES} [years]"]})
    dmg, rel, lives = results[p.LIFETIME_MODEL]
    timing["lifetime and reliability"] = time.time() - t

    # ----------------------------------------#
    # Parameter drift (heat sink kept)
    # ----------------------------------------#
    drift = None
    if CF.drift_active(p):
        t = time.time()
        levels, life_lv, Tmax_lv, mc_lv = _drift(p, R_ha, op, inverse, edges, (dmg, temps, cyc, lives))
        drift = CF.drift_lifetime(levels, life_lv, Tmax_lv, p, mc_lv)
        if rel:
            rel, sw = CF.system_reliability(drift["lives"]["IGBT"], drift["lives"]["Diode"], p)
            lives = {"IGBT": drift["lives"]["IGBT"], "Diode": drift["lives"]["Diode"], "Switch": sw}
        timing["drift"] = time.time() - t

    # ----------------------------------------#
    # DataFrames
    # ----------------------------------------#
    df_profile = _profile_frame(p, op_s, temps, cyc, dmg, tab, inverse)
    frames = {"df_1_profile": df_profile,
              "df_2_operating_points": _points_frame(points, op, tab, rip, cyc),
              "df_3_lifetime_reliability": _lifetime_table(p, dmg, rel, temps, cyc, drift),
              "df_4_rating_checks": _rating_checks(p, op_s, df_profile),
              "df_5_lifetime_models": pd.DataFrame(rows),
              "df_6_rated_point": df_rated,
              "df_7_device_data": _device_table(c),
              "df_8_rainflow_matrices": _matrix_frame(dmg, edges),
              "df_9_MC_lives": pd.DataFrame({f"life of one {k.lower()} [years]": v for k, v in lives.items()})
              if lives else pd.DataFrame(),
              "df_10_drift": drift["path"] if drift else pd.DataFrame()}

    # ----------------------------------------#
    # Save and plot
    # ----------------------------------------#
    t = time.time()
    indexed = ("df_3_lifetime_reliability", "df_4_rating_checks", "df_6_rated_point")
    if p.SAVE_DATAFRAMES:
        for name, df in frames.items():
            if not df.empty:
                out = df.astype(str) if name == "df_6_rated_point" else df
                out.to_parquet(f"{df_dir}/{name}.parquet", index=name in indexed)
    if p.SAVE_FIGURES:
        groups, b_lives = _groups(p, rel) if rel else (None, None)
        rainflow = {"edges": edges}
        for dev, _ in DEVICES:
            f_, s_ = dmg[dev]["fast"], dmg[dev]["slow"]
            rainflow[dev] = {"counts_50Hz": f_["matrix_counts"], "damage_50Hz": f_["matrix_damage"],
                             "counts_slow": s_["matrix_counts"], "damage_slow": s_["matrix_damage"]}
        PF.plot_all(df_profile, p, fig_dir, device=c, energies=_switching_energies_both(p),
                    period=_period(p, df_profile, op_s, tab, inverse, rip, c),
                    zth=CF.thermal_impedance_curves(net, p), rainflow=rainflow,
                    lifetime_curves=_lifetime_curves(p), groups=groups, b_lives=b_lives, samples=lives,
                    model_results=model_results,
                    miner_lives={"model": p.LIFETIME_MODEL,
                                 **({dev: drift["summary"][dev]["Life, with drift [years]"] for dev, _ in DEVICES}
                                    if drift else model_results[p.LIFETIME_MODEL]),
                                 "rated": float(df_rated.at["Life switch at the rated point [years]", "rated point"])},
                    no_drift=model_results[p.LIFETIME_MODEL] if drift else None,
                    drift=drift)
    timing["save and plot"] = time.time() - t
    timing["total"] = time.time() - t_start

    # ----------------------------------------#
    # Summary
    # ----------------------------------------#
    rp = df_rated["rated point"]
    print(f"\nRated point ({p.S_RATED / 1e6:g} MVA, pf 1, {p.VDC_RATED:g} V, {p.T_AMB_DESIGN:g} °C): "
          f"R_th,ha {rp['R_th,ha per module [K/kW]']:.3g} K/kW per module"
          f"{' (sized)' if p.R_TH_HA is None else ''}, IGBT {rp['P loss IGBT [W]']:,.0f} W, "
          f"diode {rp['P loss diode [W]']:,.0f} W, inverter {rp['P loss inverter [W]'] / 1e3:.3g} kW")
    print(f"  T_vj IGBT {rp['T_vj IGBT, mean [°C]']:.1f} °C (peak {rp['T_vj IGBT, ripple peak [°C]']:.1f} °C), "
          f"diode {rp['T_vj diode, mean [°C]']:.1f} °C (peak {rp['T_vj diode, ripple peak [°C]']:.1f} °C), "
          f"heat sink {rp['T heat sink [°C]']:.1f} °C")
    print(f"  Life of the switch {float(rp['Life switch at the rated point [years]']):.4g} years "
          f"(design {p.LIFE_DESIGN_YEARS:g} years), heat sink sized for {rp['heat sink sized for']}")
    print(f"Electro-thermal iterations over the profile: {temps['iterations']}")
    print("\nLifetime and reliability")
    print(frames["df_3_lifetime_reliability"].map(lambda v: f"{v:.4g}" if np.isfinite(v) else "").to_string())
    if len(models) > 1:
        print("\nLifetime models")
        print(frames["df_5_lifetime_models"].drop(columns="main model").to_string(index=False, float_format="%.4g"))
    if drift:
        sm, sw = drift["summary"], drift["summary"]["Switch"]
        reach = sw["T_vj,op,max reached after [years]"]
        on = ", ".join(f"{n} {100 * d['eol']:+g} %" for n, d in p.DRIFT_PARAMETERS.items() if d["on"])
        print(f"\nDrift ({on} at the end of life, led by the {drift['lead']}, "
              f"heat sink kept at {1e3 * R_ha:.4g} K/kW):")
        for dev in ("IGBT", "Diode", "Switch"):
            s_ = sm[dev]
            print(f"  {dev}: life {s_['Life, no drift [years]']:.4g} -> {s_['Life, with drift [years]']:.4g} years "
                  f"({s_['Life change by drift [%]']:+.3g} %), T_vj max at the end of life "
                  f"{s_['T_vj max at the end of life [°C]']:.1f} °C")
        print(f"  T_vj,op,max = {p.TVJ_OP_MAX:.0f} °C " + ("not reached" if not np.isfinite(reach)
                                                          else f"reached after {reach:.4g} years"))
    chk = frames["df_4_rating_checks"]
    bad = chk[chk["samples [-]"] > 0]
    print("\nRating checks:", "all met" if bad.empty else "\n" + bad.to_string())
    print(f"\nDone in {timing['total']:.1f} s")

    return {**frames, "timing [s]": timing, "run_dir": run_dir, "dataframe_dir": df_dir, "figure_dir": fig_dir}