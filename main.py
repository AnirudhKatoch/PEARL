"""
main.py

Runs PEARL as one inverter: the DC-link capacitor, IGBT and diode, and LCL filter modules over the
same mission profile, combined into the reliability of the whole inverter (Inverter_functions.py).

Inputs
    S      [VA]   apparent power, one value per sample (mission profile, RUN below)
    PF     [-]    power factor, one value for all samples (constant), 0 ... 1, with PF_MODE
                  "inductive" (Q absorbed, Q < 0) or "capacitive" (Q injected, Q > 0)
                      P = S PF,   Q = -/+ S sqrt(1 - PF^2)
    T_AMB  [°C]   ambient temperature, one value for all samples (constant)
    VDC    [V]    DC-link voltage, 800 V, one value for all samples
    VG_LL  [V]    grid line-to-line voltage (rms), 400 V, one value for all samples
and the duration of one sample, SECONDS_PER_SAMPLE. All other inputs are in the Input_parameters.py
of each module.

Parameter drift: DRIFT switches the drift on or off in every module at once. Which parameters drift and
by how much at the end of life is set in each module (DRIFT_PARAMETERS in its Input_parameters.py):
    DC Link Capacitor   ESR, C (R_TH)
    IGBT and Diode      V_CE, V_F, R_TH (the heat sink keeps the value sized for the new device)
    LCL Filter          C, R_S (R_TH) of the filter capacitors

Results: Results/<time stamp>/
    Inverter/            inverter tables and figures
    DC Link Capacitor/   results of the module, as when it runs on its own
    IGBT and Diode/
    LCL Filter/

Profiles of S, chosen with RUN:
"pv_day"     one-day PV profile (illustrative, made-up data, the bell of the modules' PV day)
"rated_day"  24 h at the rated apparent power, S = 1 MVA (with PF = 1: the rated point)
"""

import numpy as np

from Inverter_functions import run_inverter


# =====================================================================
# Settings
# =====================================================================

RUN = "rated_day"            # "pv_day" or "rated_day"

# Modules in the inverter (False: the module is not run and its components are left out)
RUN_DC_LINK = True
RUN_IGBT    = True
RUN_LCL     = True

# Folder of every module under D:\PEARL
FOLDERS = {"DC-link capacitor": "DC Link Capacitor",
           "IGBT and Diode":    "IGBT and Diode",
           "LCL filter":        "LCL Filter"}

S_RATED            = 1e6     # [VA] must match the Input_parameters of the modules
PF                 = 1     # [-]  power factor, constant over the profile, 0 ... 1
PF_MODE            = "capacitive"   # "inductive" (Q < 0, absorbed) or "capacitive" (Q > 0, injected); no effect at PF = 1
T_AMB              = 25.0    # [°C] ambient temperature, constant over the profile (40 °C = design ambient)
VDC                = 800.0   # [V]  DC-link voltage
VG_LL              = 400.0   # [V]  grid line-to-line voltage (rms)
SECONDS_PER_SAMPLE = 60.0    # [s]  one sample per minute
DRIFT              = True   # [-]  True: parameter drift in every module (settings in each Input_parameters.py)

# Inputs replaced in one module only. Distinct Monte Carlo seeds keep the random numbers of the
# modules independent (the DC-link and the LCL filter capacitors use seed 2 on their own).
OVERRIDES = {"DC-link capacitor": {"MC_SEED": 101},
             "IGBT and Diode":    {"MC_SEED": 201},
             "LCL filter":        {"MC_SEED_IND": 301, "MC_SEED_CAP": 401}}


# =====================================================================
# Mission profiles
# =====================================================================

def rated_day(hours=8760.0):
    """S [VA]: rated apparent power over `hours`."""
    n = int(round(hours * 3600 / SECONDS_PER_SAMPLE))
    return np.full(n, S_RATED)


def pv_day():
    """
    S [VA] of an illustrative PV day, one sample per minute: clear-sky bell 05:30-20:30, peak
    0.95 MVA, cloudy spell 11:00-14:00 (seed 1).
    """
    n = int(24 * 3600 / SECONDS_PER_SAMPLE)
    t_h = np.arange(n) * SECONDS_PER_SAMPLE / 3600.0

    sunrise, sunset, S_peak = 5.5, 20.5, 0.95 * S_RATED
    x = np.clip((t_h - sunrise) / (sunset - sunrise), 0.0, 1.0)
    S = S_peak * np.sin(np.pi * x) ** 1.5

    rng = np.random.default_rng(1)
    dips = np.convolve(rng.uniform(0.4, 1.0, n), np.ones(15) / 15, mode="same")
    return np.where((t_h > 11.0) & (t_h < 14.0), S * dips, S)


def split_power(S, pf, mode):
    """P [W] and Q [var] from the apparent power S and a constant power factor:
    P = S pf, Q = -S sqrt(1 - pf^2) inductive (absorbed), +S sqrt(1 - pf^2) capacitive (injected)."""
    if not 0.0 <= pf <= 1.0:
        raise ValueError(f"PF must lie between 0 and 1, not {pf}.")
    if mode not in ("inductive", "capacitive"):
        raise ValueError("PF_MODE must be 'inductive' or 'capacitive'.")
    sign = -1.0 if mode == "inductive" else 1.0
    S = np.asarray(S, float)
    return S * pf, sign * S * np.sqrt(1.0 - pf ** 2)


# =====================================================================
# Run
# =====================================================================

if __name__ == "__main__":
    run = {"DC-link capacitor": RUN_DC_LINK, "IGBT and Diode": RUN_IGBT, "LCL filter": RUN_LCL}
    if RUN == "rated_day":
        S = rated_day()
        common = {}
    elif RUN == "pv_day":
        S = pv_day()
        common = {"S_OFF": 0.01 * S_RATED}          # inverter disconnected at night
    else:
        raise ValueError("RUN must be 'rated_day' or 'pv_day'.")
    common["DRIFT"] = DRIFT
    P, Q = split_power(S, PF, PF_MODE)
    print(f"Mission profile '{RUN}': {len(S)} samples of {SECONDS_PER_SAMPLE:g} s, "
          f"pf {PF:g}{'' if PF == 1.0 else ' ' + PF_MODE}, T_amb {T_AMB:g} °C, VDC {VDC:g} V, VG_LL {VG_LL:g} V, "
          f"drift {'on' if DRIFT else 'off'}")

    results = run_inverter(P, Q, T_AMB, SECONDS_PER_SAMPLE, VG_LL, VDC, FOLDERS, run,
                           overrides=OVERRIDES, common_overrides=common)