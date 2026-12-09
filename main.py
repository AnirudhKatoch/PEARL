"""
main.py

Runs PEARL as one inverter: the DC-link capacitor, IGBT and diode, and LCL filter modules over the
same mission profile, combined into the reliability of the whole inverter (Inverter_functions.py).

Inputs: five profiles, one value per sample (or one value for all samples)
    P      [W]    active power
    Q      [var]  reactive power, > 0 capacitive (Q injected), < 0 inductive (Q absorbed)
    T_amb  [°C]   ambient temperature
    VDC    [V]    DC-link voltage, 800 V
    VG_LL  [V]    grid line-to-line voltage (rms), 400 V
and the duration of one sample, SECONDS_PER_SAMPLE. All other inputs are in the Input_parameters.py
of each module.

Results: Results/<time stamp>/
    Inverter/            inverter tables and figures
    DC-link capacitor/   results of the module, as when it runs on its own
    IGBT and Diode/
    LCL filter/

Profiles, chosen with RUN:
"pv_day"     one-day PV profile (illustrative, made-up data, the same as in the modules)
"rated_day"  24 h at the rated point: S = 1 MVA, pf 1, T_amb = 40 °C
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
FOLDERS = {"DC-link capacitor": "DC-link capacitor",
           "IGBT and Diode":    "IGBT and Diode",
           "LCL filter":        "LCL filter"}

S_RATED            = 1e6     # [VA] must match the Input_parameters of the modules
VDC                = 800.0   # [V]  DC-link voltage
VG_LL              = 400.0   # [V]  grid line-to-line voltage (rms)
SECONDS_PER_SAMPLE = 60.0    # [s]  one sample per minute

# Inputs replaced in one module only. Distinct Monte Carlo seeds keep the random numbers of the
# modules independent (the DC-link and the LCL filter capacitors use seed 2 on their own).
OVERRIDES = {"DC-link capacitor": {"MC_SEED": 101},
             "IGBT and Diode":    {"MC_SEED": 201},
             "LCL filter":        {"MC_SEED_IND": 301, "MC_SEED_CAP": 401}}


# =====================================================================
# Mission profiles
# =====================================================================

def rated_day(hours=24.0, T_amb=40.0):
    """P [W], Q [var], T_amb [°C]: rated apparent power at unity power factor, constant ambient."""
    n = int(round(hours * 3600 / SECONDS_PER_SAMPLE))
    return np.full(n, S_RATED), np.zeros(n), np.full(n, T_amb)


def pv_day():
    """
    P [W], Q [var], T_amb [°C] of an illustrative PV day, one sample per minute:
      P      clear-sky bell 05:30-20:30, peak 0.95 MW, cloudy spell 11:00-14:00 (seed 1)
      Q      pf 1 up to 0.5 S_RATED, then inductive, pf 0.95 at S_RATED
      T_amb  cabinet air, 22 °C before sunrise to 40 °C at 15:00
    """
    n = int(24 * 3600 / SECONDS_PER_SAMPLE)
    t_h = np.arange(n) * SECONDS_PER_SAMPLE / 3600.0

    sunrise, sunset, P_peak = 5.5, 20.5, 0.95 * S_RATED
    x = np.clip((t_h - sunrise) / (sunset - sunrise), 0.0, 1.0)
    P = P_peak * np.sin(np.pi * x) ** 1.5

    rng = np.random.default_rng(1)
    dips = np.convolve(rng.uniform(0.4, 1.0, n), np.ones(15) / 15, mode="same")
    P = np.where((t_h > 11.0) & (t_h < 14.0), P * dips, P)

    share = np.clip((P / S_RATED - 0.5) / 0.5, 0.0, 1.0)
    Q = -P * np.tan(np.arccos(0.95)) * share

    T_amb = 31.0 + 9.0 * np.sin(2 * np.pi * (t_h - 9.0) / 24.0)
    return P, Q, T_amb


# =====================================================================
# Run
# =====================================================================

if __name__ == "__main__":
    run = {"DC-link capacitor": RUN_DC_LINK, "IGBT and Diode": RUN_IGBT, "LCL filter": RUN_LCL}
    if RUN == "rated_day":
        P, Q, T_amb = rated_day()
        common = {}
    elif RUN == "pv_day":
        P, Q, T_amb = pv_day()
        common = {"S_OFF": 0.01 * S_RATED}          # inverter disconnected at night
    else:
        raise ValueError("RUN must be 'rated_day' or 'pv_day'.")

    results = run_inverter(P, Q, T_amb, SECONDS_PER_SAMPLE, VG_LL, VDC, FOLDERS, run,
                           overrides=OVERRIDES, common_overrides=common)
