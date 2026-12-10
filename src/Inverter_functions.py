"""
Inverter_functions.py

Inverter level of PEARL: runs the DC-link capacitor, IGBT and diode, and LCL filter modules over
one mission profile and combines their units into the reliability of the whole inverter.
Called from main.py; the physics stays in the three module folders, which are not changed and
still run on their own.

    loading          each module folder is imported in turn; the four file names the modules share
                     (Input_parameters, Calculation_functions, Plotting_function, mother_function)
                     are cleared between folders, so every module keeps its own code
    checks           the ratings that must be the same in every module (S, V_DC, V_LL, f, f_sw,
                     modulation, B_x) are compared before anything runs
    modules          every enabled module runs into Results/<time stamp>/<module folder>
    drift            DRIFT (main.py) switches the parameter drift of every module; each module then
                     reports its lives with drift (Miner and Monte Carlo) and keeps its life without drift
    inverter         all units in series, any unit ends the inverter                       [Mad] Eq. (19)
                         R_inv(t) = prod_k R_k(t)^n_k
                         DC-link cans (8), switches (6, IGBT + diode), L1 (3), filter cans (6), L2 (3)
                     B_x of the inverter from the Weibull fits of the groups (fitted by each module
                     to its Monte Carlo lives); the share of the inverter failures caused by each group
    results          Results/<time stamp>/Inverter/Dataframes and Figures

Units: lifetimes in years, temperatures in °C.
Sources
    [Mad]  V. Madonna et al., "System-level reliability assessment of short duty electric drives for
           aerospace," IEEE Trans. Transp. Electrific., vol. 7, no. 3, pp. 1888-1900, 2021
    [Nov]  M. Novak, A. Sangwongwanich and F. Blaabjerg, "Monte Carlo-based reliability estimation
           methods for power devices in power electronics systems," IEEE Open J. Power Electron.,
           vol. 2, pp. 523-534, 2021
"""

import importlib
import logging
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # files only, no windows
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from scipy.optimize import brentq

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # silent font fallback


# =====================================================================
# 0. Settings of the inverter level
# =====================================================================

BASE_DIR         = os.path.dirname(os.path.abspath(__file__))           # D:\PEARL
RESULTS_DIR      = os.path.join(BASE_DIR, "Results")
TIMESTAMP_FORMAT = "%d.%m.%Y_%H.%M.%S"
INVERTER_FOLDER  = "Inverter"

# The four files every module has; they are cleared from sys.modules between modules
MODULE_FILES = ("Input_parameters", "Calculation_functions", "Plotting_function", "mother_function")

# Inputs that must be equal in every enabled module
SHARED_INPUTS = ("S_RATED", "VG_LL_RATED", "VDC_RATED", "F_GRID", "FSW", "N_PHASES", "MODULATION",
                 "B_PERCENT", "HOURS_PER_YEAR")
# Inputs that may differ but are reported
REPORTED_INPUTS = ("T_AMB_DESIGN", "MC_RUNS", "MC_SIGMA", "DRIFT")

# Group colours (Okabe-Ito); L1, C and L2 as in the LCL filter module
COLORS = {"DC-link can": "#CC79A7", "Switch": "#E69F00", "L1": "#0072B2", "Filter can": "#D55E00",
          "L2": "#009E73", "Inverter": "#000000"}
FIG_FORMAT, FIG_DPI, FONT_SIZE, FIG_WIDTH = "png", 300, 15, 6.4
FONT_FAMILY = ["Calibri", "Carlito", "Arial", "DejaVu Sans"]


# =====================================================================
# 1. Loading the modules
# =====================================================================

def _clear_module_files():
    for name in MODULE_FILES:
        sys.modules.pop(name, None)


def load_module(folder):
    """
    Import mother_function and Input_parameters_class of one module folder. The folder is put first
    on the path only while it is imported; the shared file names are cleared before and after, so the
    next module imports its own files. The returned objects keep their own module code.
    Returns dict: folder, mother_function, Input_parameters_class.
    """
    path = os.path.join(BASE_DIR, folder)
    if not os.path.isfile(os.path.join(path, "mother_function.py")):
        raise FileNotFoundError(f"No mother_function.py in {path}.")
    _clear_module_files()
    sys.path.insert(0, path)
    try:
        mf = importlib.import_module("mother_function")
        ip = importlib.import_module("Input_parameters")
        return {"folder": folder, "mother_function": mf.mother_function,
                "Input_parameters_class": ip.Input_parameters_class}
    finally:
        sys.path.remove(path)
        _clear_module_files()


# =====================================================================
# 2. Checks
# =====================================================================

def _value(v):
    return v.item() if isinstance(v, np.generic) else v


def check_inputs(modules, P, Q, T_amb, seconds_per_sample, VG_LL, VDC, overrides):
    """
    Build Input_parameters_class of every module with the profile and its overrides and compare the
    shared inputs. Raises when a shared input differs; returns a table of all compared inputs.
    """
    rows = {}
    for key, m in modules.items():
        p = m["Input_parameters_class"](P, Q, T_amb, seconds_per_sample, VG_LL, VDC)
        for name, value in overrides[key].items():
            if not hasattr(p, name):
                raise AttributeError(f"{m['folder']}: Input_parameters_class has no input '{name}'.")
            setattr(p, name, value)
        rows[m["folder"]] = {n: _value(getattr(p, n, np.nan)) for n in SHARED_INPUTS + REPORTED_INPUTS}
    df = pd.DataFrame(rows)
    bad = [n for n in SHARED_INPUTS if df.loc[n].astype(str).nunique() > 1]
    if bad:
        raise ValueError("The modules use different values of " + ", ".join(bad) + ":\n"
                         + df.loc[bad].to_string() + "\nMake them equal in the Input_parameters.py files.")
    rep = [n for n in REPORTED_INPUTS if df.loc[n].astype(str).nunique() > 1]
    for n in rep:
        print(f"NOTE: {n} differs between the modules: "
              + ", ".join(f"{c} {df.at[n, c]}" for c in df.columns))
    return df


# =====================================================================
# 3. Running the modules
# =====================================================================

def run_module(m, P, Q, T_amb, seconds_per_sample, VG_LL, VDC, run_dir, overrides):
    """One module into run_dir/<module folder>: RESULTS_DIR and TIMESTAMP_FORMAT are replaced for this run."""
    print(f"\n{'#' * 70}\n# {m['folder']}\n{'#' * 70}")
    t = time.time()
    res = m["mother_function"](P, Q, T_amb, seconds_per_sample, VG_LL, VDC, RESULTS_DIR=run_dir,
                               TIMESTAMP_FORMAT=m["folder"], **overrides)
    res["run time [s]"] = time.time() - t
    return res


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def groups_dc_link(res):
    """
    One DC-link can: Weibull, Monte Carlo lives, Miner life; N_CANS in the inverter. Every reader also
    returns the life without drift and whether the module ran with drift (then eta, beta, the samples and
    the Miner life are those with drift).
    """
    d = res["df_3_lifetime_reliability"]["DC-link bank"]
    return [{"group": "DC-link can", "module": "DC-link capacitor", "n": int(_num(d["Cans in series [-]"])),
             "eta": _num(d["MC eta can [years]"]), "beta": _num(d["MC beta [-]"]),
             "miner": _num(d["Life of one can, Miner [years]"]),
             "miner_no_drift": _num(d.get("Life of one can, no drift [years]", d["Life of one can, Miner [years]"])),
             "drift": _num(d.get("Drift on [-]", 0.0)) > 0,
             "samples": res["df_7_MC_lives"]["life of one can [years]"].to_numpy(float)}]


def groups_igbt(res):
    """One switch (IGBT + diode): Weibull, Monte Carlo lives, Miner life; N_SWITCHES in the inverter."""
    d = res["df_3_lifetime_reliability"]
    return [{"group": "Switch", "module": "IGBT and Diode", "n": int(_num(d.at["Switches in series [-]", "Inverter"])),
             "eta": _num(d.at["MC eta [years]", "Switch"]), "beta": _num(d.at["MC beta [-]", "Switch"]),
             "miner": _num(d.at["Life, Miner [years]", "Switch"]),
             "miner_no_drift": _num(d.at["Life, no drift [years]", "Switch"]) if "Life, no drift [years]" in d.index
             else _num(d.at["Life, Miner [years]", "Switch"]),
             "drift": "Drift on [-]" in d.index and _num(d.at["Drift on [-]", "Switch"]) > 0,
             "samples": res["df_9_MC_lives"]["life of one switch [years]"].to_numpy(float)}]


def groups_lcl(res):
    """One L1, one filter can and one L2: Weibull, Monte Carlo lives, Miner life; units in the inverter."""
    d = res["df_3_lifetime_reliability"]
    out = []
    for n, name in (("L1", "L1"), ("C", "Filter can"), ("L2", "L2")):
        out.append({"group": name, "module": "LCL filter", "n": int(_num(d.at[n, "Units in series [-]"])),
                    "eta": _num(d.at[n, "MC eta [years]"]), "beta": _num(d.at[n, "MC beta [-]"]),
                    "miner": _num(d.at[n, "Life, Miner [years]"]),
                    "miner_no_drift": _num(d.at[n, "Life, no drift [years]"]) if "Life, no drift [years]" in d.columns
                    else _num(d.at[n, "Life, Miner [years]"]),
                    "drift": "Drift on [-]" in d.columns and _num(d.at[n, "Drift on [-]"]) > 0,
                    "samples": res["df_9_MC_lives"][f"{n} life of one unit [years]"].to_numpy(float)})
    return out


# =====================================================================
# 4. Inverter reliability                                            [Mad], [Nov]
# =====================================================================

def _cum_hazard(t, g):
    """n (t / eta)^beta of one group; 0 for a unit without damage."""
    if not (np.isfinite(g["eta"]) and np.isfinite(g["beta"])):
        return np.zeros_like(np.asarray(t, float))
    return g["n"] * (np.asarray(t, float) / g["eta"]) ** g["beta"]


def reliability(t, groups):
    """R(t) = exp(-sum_k n_k (t/eta_k)^beta_k) of the groups in series."""
    return np.exp(-sum(_cum_hazard(t, g) for g in groups))


def b_life_weibull(groups, x):
    """Time at which x % of the inverters have failed: sum_k n_k (t/eta_k)^beta_k = -ln(1 - x/100)."""
    target = -np.log(1.0 - x / 100.0)
    fin = [g for g in groups if np.isfinite(g["eta"]) and np.isfinite(g["beta"])]
    if not fin:
        return np.inf
    b_groups = [g["eta"] * (target / g["n"]) ** (1.0 / g["beta"]) for g in fin]  # B_x of every group alone
    if len(fin) == 1:
        return float(b_groups[0])                                                  # closed form
    f = lambda lt: float(sum(_cum_hazard(np.exp(lt), g) for g in fin) - target)
    hi = np.log(min(b_groups)) + 1e-6          # just past the weakest group: f(hi) > 0
    lo = hi - np.log(10.0)
    while f(lo) >= 0.0:                        # step down by decades until f(lo) < 0
        lo -= np.log(10.0)
    return float(np.exp(brentq(f, lo, hi, xtol=1e-12)))


def inverter_reliability(groups, x):
    """
    B_x of every group and of the inverter from the Weibull fits, failure shares, Miner lives.
    Share of the inverter failures at B_x caused by group k (cumulative hazard):
        n_k (t/eta_k)^beta_k / sum_j n_j (t/eta_j)^beta_j,   t = B_x of the inverter
    """
    bx = f"B{x:g}"
    B_inv = b_life_weibull(groups, x)
    H = np.array([float(_cum_hazard(B_inv, g)) for g in groups]) if np.isfinite(B_inv) else np.zeros(len(groups))

    rows = {}
    for k, g in enumerate(groups):
        fin_g = np.isfinite(g["eta"]) and np.isfinite(g["beta"])
        rows[g["group"]] = {
            "module": g["module"], "units in the inverter [-]": g["n"],
            "Drift on [-]": float(g.get("drift", False)),
            "Life of one unit, Miner [years]": g["miner"],
            "Life of one unit, no drift [years]": g.get("miner_no_drift", g["miner"]),
            "MC eta of one unit [years]": g["eta"], "MC beta [-]": g["beta"],
            f"MC {bx} of one unit [years]": g["eta"] * (-np.log(1 - x / 100)) ** (1 / g["beta"]) if fin_g else np.inf,
            f"MC {bx} of the group [years]": b_life_weibull([g], x),
            f"Share of the failures at {bx} [%]": 100 * H[k] / H.sum() if H.sum() > 0 else np.nan,
        }
    df_groups = pd.DataFrame(rows).T
    for c in df_groups.columns.drop("module"):
        df_groups[c] = df_groups[c].astype(float)
    miner = min(g["miner"] for g in groups)
    drift = [g["group"] for g in groups if g.get("drift", False)]
    weakest = df_groups[f"Share of the failures at {bx} [%]"].astype(float)
    summary = {
        "groups included": ", ".join(f"{g['n']} x {g['group']}" for g in groups),
        "units in series [-]": sum(g["n"] for g in groups),
        "Life, Miner [years]": miner,
        "Miner life set by": min(groups, key=lambda g: g["miner"])["group"],
        "Life, Miner, no drift [years]": min(g.get("miner_no_drift", g["miner"]) for g in groups),
        "groups with drift": ", ".join(drift) if drift else "none",
        f"MC {bx} inverter [years]": B_inv,
        f"Weakest group at {bx}": weakest.idxmax() if weakest.notna().any() else "none",
    }
    return df_groups, pd.Series(summary, name="Inverter")


# =====================================================================
# 5. Figures
# =====================================================================

def _style():
    s = FONT_SIZE
    plt.rcParams.update({
        "font.family": FONT_FAMILY, "font.size": s, "axes.labelsize": s, "axes.titlesize": s,
        "legend.fontsize": s - 1, "xtick.labelsize": s - 2, "ytick.labelsize": s - 2,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out", "lines.linewidth": 1.5,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.6,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.formatter.useoffset": False})


def _fmt(v):
    if not np.isfinite(v):
        return "n.a."
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3g}"


def _save(fig, fig_dir, name):
    path = os.path.join(fig_dir, f"{name}.{FIG_FORMAT}")
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)
    return path


def plot_unreliability(groups, B_inv, x, fig_dir, title):
    """Unreliability of every group (n units in series) and of the inverter; log time and early failures."""
    bx = f"B{x:g}"
    fin = [g for g in groups if np.isfinite(g["eta"]) and np.isfinite(g["beta"])]
    if not fin:
        raise ValueError("No finite Weibull parameters to plot.")
    t_hi = max(g["eta"] * (-np.log(0.01) / g["n"]) ** (1 / g["beta"]) for g in fin)
    t_lo = min(g["eta"] * (-np.log(1 - 1e-3) / g["n"]) ** (1 / g["beta"]) for g in fin)
    t_log = np.logspace(np.log10(min(t_lo, B_inv / 10)), np.log10(t_hi), 600)
    t_lin = np.linspace(0, 2.5 * B_inv, 600)
    fig, ax = plt.subplots(1, 2, figsize=(2 * FIG_WIDTH, 4.8))
    for g in fin:
        lab = f"{g['n']} x {g['group']}, {bx} {_fmt(b_life_weibull([g], x))} y"
        for a, t in ((ax[0], t_log), (ax[1], t_lin)):
            a.plot(t, 100 * (1 - reliability(t, [g])), color=COLORS.get(g["group"], "grey"),
                   label=lab if a is ax[0] else None)
    for a, t in ((ax[0], t_log), (ax[1], t_lin)):
        a.plot(t, 100 * (1 - reliability(t, fin)), color=COLORS["Inverter"], linewidth=2.4,
               label=f"Inverter, {bx} {_fmt(B_inv)} y" if a is ax[0] else None)
    ax[1].plot(B_inv, x, "o", color=COLORS["Inverter"], markersize=7, zorder=5)
    ax[0].set_xscale("log")
    ax[0].set_xlim(t_log[0], t_log[-1])
    ax[0].xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax[0].xaxis.set_minor_formatter(NullFormatter())
    ax[0].set_ylim(0, 100)
    ax[1].axhline(x, color="black", linestyle="--", linewidth=1.0)
    ax[1].set_xlim(0, t_lin[-1])
    ax[1].set_ylim(0, 2.5 * x)
    for a in ax:
        a.set_xlabel("Operating time [years]")
    ax[0].set_ylabel("Unreliability [%]")
    ax[0].set_title("All failures, logarithmic time", loc="left")
    ax[1].set_title(f"Early failures and {bx}", loc="left")
    fig.suptitle(title, x=0.01, ha="left", fontsize=FONT_SIZE - 1)
    fig.tight_layout()
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    return _save(fig, fig_dir, "Fig_01_unreliability")


def plot_b10(df_groups, summary, x, fig_dir, title):
    """B_x of every group (n units in series) and of the inverter."""
    bx = f"B{x:g}"
    names = list(df_groups.index) + ["Inverter"]
    vals = np.array(list(df_groups[f"MC {bx} of the group [years]"].astype(float))
                    + [summary[f"MC {bx} inverter [years]"]], float)
    labels = [f"{int(df_groups.at[n, 'units in the inverter [-]'])} x\n{n}" for n in df_groups.index] \
        + ["Inverter"]
    ok = np.isfinite(vals) & (vals > 0)
    top, low = (vals[ok].max(), vals[ok].min()) if ok.any() else (1.0, 1.0)
    log = ok.any() and top / low > 20.0
    base = 10 ** np.floor(np.log10(low)) if log else 0.0
    fig, ax = plt.subplots(figsize=(max(1.4, 0.25 * len(names)) * FIG_WIDTH, 4.8))
    xpos = np.arange(len(names))
    bars = ax.bar(xpos, np.where(ok, vals, base), width=0.6, color=[COLORS.get(n, "grey") for n in names])
    for b, v, good in zip(bars, vals, ok):
        ax.annotate(_fmt(v) if good else "n.a.", xy=(b.get_x() + b.get_width() / 2, v if good else base),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels)
    ax.set_ylabel(f"{bx} life [years]")
    ax.set_title(title, loc="left", fontsize=FONT_SIZE - 1)
    if log:
        ax.set_yscale("log")
        ax.set_ylim(base, 3.0 * top)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.set_ylim(0, 1.15 * top)
    ax.grid(axis="x", visible=False)
    return _save(fig, fig_dir, "Fig_02_B10")


def plot_failure_share(df_groups, x, fig_dir, title):
    """Share of the inverter failures at B_x caused by each group (cumulative hazard of the Weibull fits)."""
    bx = f"B{x:g}"
    names = list(df_groups.index)
    v = df_groups[f"Share of the failures at {bx} [%]"].astype(float).to_numpy()
    fig, ax = plt.subplots(figsize=(1.2 * FIG_WIDTH, 4.8))
    xpos = np.arange(len(names))
    bars = ax.bar(xpos, np.nan_to_num(v), width=0.6, color=[COLORS.get(n, "grey") for n in names])
    for b, val in zip(bars, v):
        txt = "n.a." if not np.isfinite(val) else f"{val:.0f} %" if val >= 1 or val == 0 else "< 1 %"
        ax.annotate(txt, xy=(b.get_x() + b.get_width() / 2, np.nan_to_num(val)), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom")
    ax.set_xticks(xpos)
    ax.set_xticklabels(names)
    ax.set_ylabel(f"Share of the inverter\nfailures at {bx} [%]")
    ax.set_ylim(0, 110)
    ax.set_title(title, loc="left", fontsize=FONT_SIZE - 1)
    ax.grid(axis="x", visible=False)
    return _save(fig, fig_dir, "Fig_03_failure_share")


def plot_miner(df_groups, summary, fig_dir, title):
    """
    Life of one unit of every group by Miner's rule and of the inverter (the shortest), logarithmic axis.
    When a group ran with drift, its life with drift is drawn next to its life without drift (light bar).
    """
    names = list(df_groups.index) + ["Inverter"]
    vals = np.array(list(df_groups["Life of one unit, Miner [years]"].astype(float))
                    + [summary["Life, Miner [years]"]], float)
    vals0 = np.array(list(df_groups["Life of one unit, no drift [years]"].astype(float))
                     + [summary["Life, Miner, no drift [years]"]], float)
    drifted = np.r_[df_groups["Drift on [-]"].astype(float).to_numpy() > 0, False]
    drifted[-1] = drifted[:-1].any()
    ok, ok0 = np.isfinite(vals) & (vals > 0), np.isfinite(vals0) & (vals0 > 0)
    span = np.r_[vals[ok], vals0[ok0 & drifted]]
    fig, ax = plt.subplots(figsize=((1.6 if drifted.any() else 1.3) * FIG_WIDTH, 4.8))
    xpos = np.arange(len(names))
    base = 10 ** np.floor(np.log10(span.min() / 2.0)) if span.size else 1.0     # bars stay visible above a decade
    small = FONT_SIZE - 3 if drifted.any() else None
    for i, n in enumerate(names):
        w = 0.38 if drifted[i] else 0.6
        pairs = (((xpos[i] - w / 2, vals0[i], ok0[i], 0.35), (xpos[i] + w / 2, vals[i], ok[i], 1.0)) if drifted[i]
                 else ((xpos[i], vals[i], ok[i], 1.0),))
        for xx, v, good, alpha in pairs:
            ax.bar(xx, v if good else base, width=w, color=COLORS.get(n, "grey"), alpha=alpha)
            ax.annotate(_fmt(v) if good else "no damage", xy=(xx, v if good else base),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=small)
    if drifted.any():
        ax.legend([Patch(color="grey", alpha=0.35), Patch(color="grey")], ["no drift", "with drift"],
                  loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_yscale("log")
    if span.size:
        ax.set_ylim(base, 10 ** (np.log10(span.max()) + 0.5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(xpos)
    ax.set_xticklabels(names)
    ax.set_ylabel("Life, Miner's rule [years]")
    ax.set_title(title, loc="left", fontsize=FONT_SIZE - 1)
    ax.grid(axis="x", visible=False)
    return _save(fig, fig_dir, "Fig_04_life_Miner")


def plot_all(groups, df_groups, summary, x, fig_dir, title):
    """Every inverter figure; a figure that fails is reported and skipped."""
    _style()
    files = []
    for fn, args in ((plot_unreliability, (groups, summary[f"MC B{x:g} inverter [years]"], x, fig_dir, title)),
                     (plot_b10, (df_groups, summary, x, fig_dir, title)),
                     (plot_failure_share, (df_groups, x, fig_dir, title)),
                     (plot_miner, (df_groups, summary, fig_dir, title))):
        try:
            files.append(fn(*args))
        except Exception as exc:
            plt.close("all")
            print(f"[Inverter_functions] {fn.__name__} skipped: {exc}")
    return files


# =====================================================================
# 6. The whole inverter
# =====================================================================

GROUP_READERS = {"DC-link capacitor": groups_dc_link, "IGBT and Diode": groups_igbt, "LCL filter": groups_lcl}


def run_inverter(P, Q, T_amb, seconds_per_sample, VG_LL, VDC, folders, run, overrides=None,
                 common_overrides=None):
    """
    Run the enabled modules over one mission profile and combine them into the inverter.

    P, Q, T_amb, seconds_per_sample, VG_LL, VDC   mission profile, as for every mother_function
    folders            {key: folder name under D:\\PEARL}, keys "DC-link capacitor", "IGBT and Diode", "LCL filter"
    run                {key: True / False}, which modules run
    overrides          {key: {input name: value}} replaced in that module only (e.g. distinct MC seeds)
    common_overrides   {input name: value} replaced in every module (e.g. S_OFF)

    Returns dict: the results of every module, the inverter tables and the folders written.
    """
    t0 = time.time()
    unknown = [k for k in list(run) + list(overrides or {}) if k not in GROUP_READERS]
    if unknown:
        raise KeyError(f"Unknown module name(s) {unknown}; use {list(GROUP_READERS)}.")
    keys = [k for k in GROUP_READERS if run.get(k, False)]
    for k in GROUP_READERS:
        if k not in keys:
            print(f"NOTE: {k} is switched off in main.py: its components are left out of the inverter.")
    if not keys:
        raise ValueError("No module is enabled: set at least one of RUN_DC_LINK, RUN_IGBT, RUN_LCL to True.")
    ov = {k: {**(common_overrides or {}), **((overrides or {}).get(k, {}))} for k in keys}

    # Loading and checks
    modules = {k: load_module(folders[k]) for k in keys}
    df_inputs = check_inputs(modules, P, Q, T_amb, seconds_per_sample, VG_LL, VDC, ov)
    x = float(df_inputs.loc["B_PERCENT"].iloc[0])
    bx = f"B{x:g}"

    stamp = datetime.now().strftime(TIMESTAMP_FORMAT)
    run_dir, k = os.path.join(RESULTS_DIR, stamp), 2
    while os.path.exists(run_dir):
        run_dir, k = os.path.join(RESULTS_DIR, f"{stamp}_{k}"), k + 1
    inv_dir = os.path.join(run_dir, INVERTER_FOLDER)
    df_dir, fig_dir = os.path.join(inv_dir, "Dataframes"), os.path.join(inv_dir, "Figures")
    os.makedirs(df_dir)
    os.makedirs(fig_dir)
    print(f"Inverter run: {', '.join(folders[k] for k in keys)}")
    print(f"Results: {run_dir}")

    # Modules
    results, groups, times, checks = {}, [], {}, []
    for key in keys:
        res = run_module(modules[key], P, Q, T_amb, seconds_per_sample, VG_LL, VDC, run_dir, ov[key])
        results[key] = res
        times[folders[key]] = res["run time [s]"]
        groups += GROUP_READERS[key](res)
        chk = res["df_4_rating_checks"]
        checks.append(pd.DataFrame({"module": folders[key], "check": chk.index,
                                    "samples [-]": chk["samples [-]"].to_numpy()}))

    # Inverter
    missing = [g["group"] for g in groups if g["samples"].size == 0]
    if missing:
        raise ValueError(f"No Monte Carlo lives for {missing}: MONTE_CARLO must be True in every module.")
    df_groups, summary = inverter_reliability(groups, x)
    excluded = [k for k in GROUP_READERS if k not in keys]
    title = "Inverter" if not excluded else f"Inverter without {', '.join(excluded)}"
    summary["modules not included"] = ", ".join(excluded) if excluded else "none"
    summary["profile [h]"] = len(np.atleast_1d(P)) * seconds_per_sample / 3600.0
    df_summary = summary.to_frame()
    df_checks = pd.concat(checks, ignore_index=True)

    frames = {"df_1_inverter": df_summary, "df_2_groups": df_groups, "df_3_rating_checks": df_checks,
              "df_4_module_inputs": df_inputs}
    for name, df in frames.items():
        out = df.astype(str) if name in ("df_1_inverter", "df_4_module_inputs") else df   # mixed text and numbers
        out.to_parquet(os.path.join(df_dir, f"{name}.parquet"),
                       index=name in ("df_1_inverter", "df_2_groups", "df_4_module_inputs"))
    plot_all(groups, df_groups, summary, x, fig_dir, title)

    # Summary
    print(f"\n{'#' * 70}\n# {title}\n{'#' * 70}")
    show = ["units in the inverter [-]", "Life of one unit, Miner [years]"] \
        + (["Life of one unit, no drift [years]"] if summary["groups with drift"] != "none" else []) + ["MC beta [-]",
            f"MC {bx} of the group [years]", f"Share of the failures at {bx} [%]"]
    print(df_groups[show].apply(pd.to_numeric).map(lambda v: f"{v:.4g}").to_string())
    print(f"\n{title}: {summary['groups included']} in series ({summary['units in series [-]']} units)")
    print(f"  {bx} {summary[f'MC {bx} inverter [years]']:.4g} years, "
          f"weakest group: {summary[f'Weakest group at {bx}']}")
    print(f"  Life by Miner's rule {summary['Life, Miner [years]']:.4g} years, set by {summary['Miner life set by']}")
    if summary["groups with drift"] != "none":
        print(f"  With parameter drift ({summary['groups with drift']}); life by Miner's rule without drift "
              f"{summary['Life, Miner, no drift [years]']:.4g} years")
    bad = df_checks[df_checks["samples [-]"] > 0]
    print("\nRating checks:", "all met" if bad.empty else "\n" + bad.to_string(index=False))
    print("\nRun time: " + ", ".join(f"{k} {v:.0f} s" for k, v in times.items())
          + f", total {time.time() - t0:.0f} s")

    return {"modules": results, **frames, "run_dir": run_dir, "inverter_dir": inv_dir}