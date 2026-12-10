"""
main.py

Runs the IGBT and diode module of PEARL. Three cases, chosen with RUN:

"pf_sweep"  Reactive power sweep, 21 scenarios, each a constant one-hour mission profile:
                S      = S_RATED (1 pu)
                pf     = 1, and 0.9, 0.8, ..., 0 both inductive (Q absorbed, Q < 0) and
                         capacitive (Q injected, Q > 0)
                P      = S pf,   Q = +/- S sqrt(1 - pf^2)
                T_amb  = 40 °C, the design ambient; rated grid and DC-link voltage
            One sample per minute (60 samples). A constant profile has no slow cycles: the damage comes
            from the 50 Hz cycles alone, so the lives compare the operating points with each other.
            The heat sink is sized once at the rated point (Input_parameters), so it is the same in every
            scenario.
            Every scenario is one call of mother_function and writes its own Results/<time stamp>
            folder. The main results of all scenarios are collected in one table,
            Results/pf_sweep_<time stamp>.parquet.
"pv_day"    One-day PV profile (illustrative, made-up data, the same as in the LCL filter and DC-link
            modules), one sample per minute.
"rated_day" One day at the rated point, constant over 24 h, one sample per minute:
                S      = S_RATED (1 pu), pf = 1 (P = S_RATED, Q = 0)
                T_amb  = T_AMB_RATED_DAY (40 °C, the design ambient of the heat sink)
                rated grid and DC-link voltage
            A constant profile has no slow cycles: the damage comes from the 50 Hz cycles alone.
            The heat sink is sized for a switch life of 20 years at this point (Input_parameters, section 8b).

The heat sink is sized by mother_function at the rated point (Input_parameters, R_TH_HA = None), so it
is the same in every scenario; give R_TH_HA there to use a fixed heat sink.
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd

from mother_function import mother_function

RUN                = "rated_day" # "pv_day" (one-day example), "pf_sweep" (21 scenarios) or "rated_day" (24 h at 1 pu, pf 1)

S_RATED            = 1e6         # [VA] must match Input_parameters
T_AMB              = 40.0        # [°C] ambient of the sweep, the design ambient T_AMB_DESIGN
HOURS              = 1.0         # [h]  length of each scenario
SECONDS_PER_SAMPLE = 60.0        # [s]  one sample per minute
PF_STEP            = 0.1         # [-]
VG_LL              = None        # [V]  grid voltage of the sweep; None = rated (Input_parameters)
VDC                = None        # [V]  DC-link voltage of the sweep; None = rated (Input_parameters)
SWEEP_FIGURES      = True        # figures of every sweep scenario (16 per scenario)
T_AMB_RATED_DAY    = 40.0        # [°C] ambient of the rated day (the design ambient T_AMB_DESIGN)
HOURS_RATED_DAY    = 24.0        # [h]  length of the rated day

# =====================================================================
# Power factor sweep
# =====================================================================

def pf_sweep_scenarios():
    """
    The 21 operating points: pf 1 once, then pf 0.9 ... 0 inductive and capacitive.
    Returns a list of dicts: name, pf, mode, P [W], Q [var].
    """
    pfs = np.round(np.arange(1.0 - PF_STEP, -1e-9, -PF_STEP), 10)          # 0.9 ... 0
    out = [{"name": "pf_1.0", "pf": 1.0, "mode": "unity", "P": S_RATED, "Q": 0.0}]
    for mode, sign in (("inductive", -1.0), ("capacitive", +1.0)):
        for pf in pfs:
            out.append({"name": f"pf_{pf:.1f}_{mode}", "pf": pf, "mode": mode,
                        "P": S_RATED * pf, "Q": sign * S_RATED * np.sqrt(1.0 - pf ** 2)})
    return out


def constant_profile(P, Q, hours=None, t_amb=None):
    """Constant profile: P, Q, T_amb arrays of `hours` (default HOURS) at SECONDS_PER_SAMPLE, ambient t_amb
    (default T_AMB)."""
    hours = HOURS if hours is None else hours
    t_amb = T_AMB if t_amb is None else t_amb
    n = int(round(hours * 3600 / SECONDS_PER_SAMPLE))
    return np.full(n, P), np.full(n, Q), np.full(n, t_amb)


def scenario_summary(sc, res):
    """One row of the sweep table from the scenario and the results of mother_function."""
    life = res["df_3_lifetime_reliability"]
    pt = res["df_2_operating_points"]
    pt = pt[~pt["off"]].iloc[0]                                            # the constant operating point
    row = {"scenario": sc["name"], "pf [-]": sc["pf"], "mode": sc["mode"], "P [W]": sc["P"], "Q [var]": sc["Q"],
           "T_amb [°C]": T_AMB, "run_dir": res["run_dir"],
           "R_th,ha per module [K/kW]": float(res["df_6_rated_point"].loc["R_th,ha per module [K/kW]", "rated point"])}
    for col in ("VG_LL [V]", "VDC [V]", "I [A]", "phi [rad]", "M [-]"):
        row[col] = pt[col]
    row["phi [deg]"] = np.degrees(pt["phi [rad]"])
    for dev in ("IGBT", "Diode"):
        row[f"P loss {dev} [W]"] = pt[f"P loss {dev} at T_vj rep. [W]"]
        row[f"T_vj {dev} [°C]"] = pt[f"T_vj rep. {dev} [°C]"]
        row[f"dTj 50 Hz {dev} [K]"] = pt[f"dTj 50 Hz {dev} at T_vj rep. [K]"]
        row[f"T_vj max {dev} [°C]"] = life.loc["T_vj max incl. 50 Hz ripple [°C]", dev]
    row["P loss inverter [W]"] = res["df_1_profile"]["P loss inverter [W]"].mean()
    for dev in ("IGBT", "Diode", "Switch"):
        row[f"Life {dev}, Miner [years]"] = life.loc["Life, Miner [years]", dev]
    for r in life.index:
        if r.startswith("MC B"):
            for dev in ("IGBT", "Diode", "Switch", "Inverter"):
                if np.isfinite(life.loc[r, dev]):
                    row[f"{r.replace('[years]', '').strip()} {dev} [years]"] = life.loc[r, dev]
    return row


def run_pf_sweep():
    rows = []
    scenarios = pf_sweep_scenarios()
    for i, sc in enumerate(scenarios, start=1):
        print(f"\n######## Scenario {i}/{len(scenarios)}: {sc['name']}  "
              f"(P = {sc['P']/1e3:.0f} kW, Q = {sc['Q']/1e3:+.0f} kvar)")
        P, Q, T = constant_profile(sc["P"], sc["Q"])
        res = mother_function(P, Q, T, SECONDS_PER_SAMPLE, VG_LL, VDC, SAVE_FIGURES=SWEEP_FIGURES)
        rows.append(scenario_summary(sc, res))

    df = pd.DataFrame(rows)
    results_dir = os.path.dirname(rows[0]["run_dir"])
    stamp = datetime.now().strftime("%d.%m.%Y_%H.%M.%S")
    path = os.path.join(results_dir, f"pf_sweep_{stamp}.parquet")
    df.to_parquet(path, index=False)

    show = ["scenario", "I [A]", "P loss IGBT [W]", "P loss Diode [W]", "T_vj max IGBT [°C]", "T_vj max Diode [°C]",
            "dTj 50 Hz IGBT [K]", "dTj 50 Hz Diode [K]", "Life Switch, Miner [years]",
            [c for c in df.columns if c.startswith("MC B") and c.endswith("Inverter [years]")
             and "samples" not in c][:1]]
    show = [c for s in show for c in (s if isinstance(s, list) else [s])]
    print(f"\nPower factor sweep, S = 1 pu, T_amb = {T_AMB:.0f} °C")
    print(df[[c for c in show if c in df.columns]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nSweep table saved to {path}")
    return df


# =====================================================================
# One day at the rated point
# =====================================================================

def run_rated_day():
    """24 h at S = S_RATED, pf = 1 (Q = 0), T_amb = T_AMB_RATED_DAY, rated voltages, one sample per minute."""
    P, Q, T = constant_profile(S_RATED, 0.0, hours=HOURS_RATED_DAY, t_amb=T_AMB_RATED_DAY)
    print(f"Rated day: {HOURS_RATED_DAY:g} h at S = {S_RATED / 1e6:g} MVA, pf 1, T_amb = {T_AMB_RATED_DAY:g} °C, "
          f"{len(P)} samples of {SECONDS_PER_SAMPLE:g} s")
    return mother_function(P, Q, T, SECONDS_PER_SAMPLE, VG_LL, VDC)


# =====================================================================
# One-day PV example (illustrative, made-up data)
# =====================================================================

def example_pv_day():
    """
    P [W], Q [var], T_amb [°C] of an illustrative PV day, one sample per minute:
      P      clear-sky bell 05:30-20:30, peak 0.95 MW, cloudy spell 11:00-14:00 (seed 1)
      Q      pf 1 up to 0.5 S_RATED, then inductive, pf 0.95 at S_RATED
      T_amb  cabinet air, 22 °C before sunrise to 40 °C at 15:00
    Run with S_OFF = 1 % of S_RATED: the inverter is disconnected at night.
    """
    dt = 60.0
    n = int(24 * 3600 / dt)
    t_h = np.arange(n) * dt / 3600.0

    sunrise, sunset, P_peak = 5.5, 20.5, 0.95 * S_RATED
    x = np.clip((t_h - sunrise) / (sunset - sunrise), 0.0, 1.0)
    P = P_peak * np.sin(np.pi * x) ** 1.5

    rng = np.random.default_rng(1)
    dips = np.convolve(rng.uniform(0.4, 1.0, n), np.ones(15) / 15, mode="same")
    P = np.where((t_h > 11.0) & (t_h < 14.0), P * dips, P)

    share = np.clip((P / S_RATED - 0.5) / 0.5, 0.0, 1.0)
    Q = -P * np.tan(np.arccos(0.95)) * share

    T_amb = 31.0 + 9.0 * np.sin(2 * np.pi * (t_h - 9.0) / 24.0)
    return P, Q, T_amb, dt


if __name__ == "__main__":
    if RUN == "pf_sweep":
        sweep = run_pf_sweep()
    elif RUN == "pv_day":
        P, Q, T_amb, dt = example_pv_day()
        results = mother_function(P, Q, T_amb, dt, S_OFF=0.01 * S_RATED)
    elif RUN == "rated_day":
        results = run_rated_day()
    else:
        raise ValueError("RUN must be 'pf_sweep', 'pv_day' or 'rated_day'.")