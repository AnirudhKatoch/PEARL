"""
plot_pf_sweep.py

Figure of the power factor sweep run by main.py (RUN = "pf_sweep"): one panel per quantity,
over the power factor at S = 1 pu, inductive and capacitive operation as two lines that meet at
pf = 1, and the value at pf = 1 as a dotted reference. Default panels:
    ripple current of the bank, hot spot of one can, life of one can (Miner), B10 of the bank.

Reads the newest Results/pf_sweep_*.parquet next to this file (or the file given) and saves the
figure in the folder of this file. Colours, font and file format come from Input_parameters.py.

Run directly:  python plot_pf_sweep.py
               python plot_pf_sweep.py Results/pf_sweep_08.12.2026_12.47.03.parquet
"""

import glob
import logging
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Input_parameters import Input_parameters_class

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # silent font fallback

HERE = os.path.dirname(os.path.abspath(__file__))


def latest_sweep(results_dir=os.path.join(HERE, "Results")):
    """Path of the newest pf_sweep_*.parquet in results_dir."""
    files = glob.glob(os.path.join(results_dir, "pf_sweep_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No pf_sweep_*.parquet in {results_dir}. Run main.py with RUN = 'pf_sweep' first.")
    return max(files, key=os.path.getmtime)


def default_panels(df):
    """(column, y label) of the default panels; the bank B10 column carries the number of cans."""
    bank = next((c for c in df.columns if c.startswith("MC B10 bank of") and "samples" not in c), None)
    n = bank.split("bank of ")[1].split(" ")[0] if bank else "?"
    panels = [("I_C total [A]", "Bank ripple\ncurrent (A)"),
              ("T_HS [°C]", "Hot spot of\none can (°C)"),
              ("Life of one can, Miner [years]", "Life of one\ncan (years)")]
    if bank:
        panels.append((bank, f"B10 of the bank,\n{n} cans (years)"))
    return panels


def plot_pf_sweep(df, panels=None, name="pf_sweep_DC_link", out_dir=HERE):
    """
    One panel per quantity, over the power factor.
    df:     the sweep table of main.py
    panels: [(column, y label), ...]; None = default_panels(df)
    Returns the path of the saved figure.
    """
    p = Input_parameters_class([0.0], [0.0], 40.0)                 # styling inputs only
    s = p.FONT_SIZE
    plt.rcParams.update({"font.family": p.FONT_FAMILY, "font.size": s, "axes.labelsize": s,
                         "axes.titlesize": s, "legend.fontsize": s - 1, "xtick.labelsize": s - 2,
                         "ytick.labelsize": s - 2, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
                         "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.6})
    panels = default_panels(df) if panels is None else panels
    missing = [c for c, _ in panels if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not in the sweep table: {missing}")

    ncol = 2 if len(panels) > 2 else len(panels)
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2 * p.FIG_WIDTH, 0.6 + 3.2 * nrow), squeeze=False)
    unity = df[df["mode"] == "unity"]
    for ax, (col, label) in zip(axes.ravel(), panels):
        y1 = unity[col].iloc[0] if not unity.empty else np.nan
        for mode, color, marker, ls in (("inductive", p.COLOR_IND, "o", "-"), ("capacitive", p.COLOR_CAP, "s", "--")):
            d = df[df["mode"] == mode].sort_values("pf [-]")
            x = np.append(d["pf [-]"].to_numpy(), 1.0)              # both lines end at pf = 1
            y = np.append(d[col].to_numpy(float), y1)
            ax.plot(x, y, color=color, marker=marker, markersize=4, markerfacecolor="none", linestyle=ls,
                    label=mode)                                      # dashed: stays visible where they coincide
        ax.axhline(y1, color=p.COLOR_RATED, linestyle=":", linewidth=1.5, label="pf = 1")
        ax.set_ylabel(label)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.margins(y=0.1)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Power factor (-)")
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)

    path = os.path.join(out_dir, f"{name}.{p.FIG_FORMAT}")
    fig.savefig(path, dpi=p.FIG_DPI)
    plt.close(fig)
    return path


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else latest_sweep()
    df = pd.read_parquet(src)
    print(f"Sweep table: {src}")
    print("Saved:", plot_pf_sweep(df))
