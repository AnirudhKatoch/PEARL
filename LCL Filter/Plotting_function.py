"""
Plotting_function.py

Figures of the LCL filter lifetime and reliability module of PEARL. Plotting only: every
number is computed in Calculation_functions.py and handed over by mother_function.py.
Colours, sizes, font and file format come from Input_parameters.py (section 10).

Figures
    Fig_01_profile_operating_point   P, Q, S; power factor; grid voltage; ambient temperature
    Fig_02_profile_electrical        rms currents of L1, C, L2; capacitor voltage; modulation index;
                                     grid current distortion (TRD) against IEEE 1547
    Fig_03_profile_hot_spots         hot spots of L1, L2 and C with their limits
    Fig_04_profile_losses            losses of one L1, one L2 and one can
    Fig_05_profile_life_consumed     life consumed over one pass of the profile (Miner's rule)
    Fig_06_last_grid_cycle           current and voltage of L1, C and L2 in the last grid cycle
    Fig_07_unreliability             unreliability of the L1 group, the L2 group, the capacitor
                                     bank and the whole filter over the years
    Fig_08_B10                       B10 of the L1 group, the capacitor bank, the L2 group and the filter
    Fig_09_life_Miner                life from Miner's rule of one L1, one can, one L2 and the filter,
                                     with the design life; with drift, without (light) and with drift
    Fig_10_drift                     with drift only: life consumed, capacitor parameter changes and the
                                     largest hot spots over the life of the cans

Time axis of the profile figures: the unit follows the length of the profile (seconds,
minutes, hours, days, months, years). Each sample holds for SECONDS_PER_SAMPLE, so profiles
up to PLOT_MAX_POINTS samples are drawn as steps. Longer profiles are binned in a calendar
unit (minute ... year, at most PLOT_BINS bins): the line is the mean of each bin, the band of
the same colour its minimum to maximum, e.g. daily mean and daily range for a year of hours.

Inputs
    df_profile  one row per profile sample, columns named as in COL below
    df_wave     one grid period of the last sample, columns named as in WAVE below
                (optional columns "<name> fundamental" are drawn dashed)
    groups      {"L1": (eta, beta, n), "C": (eta, beta, n), "L2": (eta, beta, n)}, eta in years:
                Weibull of one unit and the number of units in series
    b_lives     {"L1": B_x, "C": B_x, "L2": B_x, "Filter": B_x} in years, groups and filter
    samples     optional {"L1": lives, "C": lives, "L2": lives}: Monte Carlo lives of one unit [years],
                drawn as the empirical unreliability to check the Weibull fit
"""

import logging
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # files only, no windows
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # silent font fallback


class Plotting_functions_class:

    # Column names shared with mother_function.py
    COL = {
        "P": "P [W]", "Q": "Q [var]", "S": "S [VA]", "pf": "pf [-]", "T_amb": "T_amb [°C]",
        "V_LL": "V_LL [V]", "I_L1": "I_L1 RMS [A]", "I_C": "I_C RMS [A]", "I_L2": "I_L2 RMS [A]",
        "V_C": "V_C RMS [V]", "V_C_pk": "V_C peak [V]", "M": "M [-]", "TRD": "TRD [%]",
        "L1_T": "L1 T_hs [°C]", "L2_T": "L2 T_hs [°C]", "C_T": "C T_hs [°C]",
        "L1_P": "L1 P_total [W]", "L2_P": "L2 P_total [W]", "C_P": "C P_total [W]",
        "L1_D": "L1 damage [-]", "L2_D": "L2 damage [-]", "C_D": "C damage [-]",
    }
    WAVE = {"t": "t [s]", "I_L1": "I_L1 [A]", "V_L1": "V_L1 [V]", "I_C": "I_C [A]", "V_C": "V_C [V]",
            "I_L2": "I_L2 [A]", "V_L2": "V_L2 [V]"}

    # =====================================================================
    # 1. Style, time axis and drawing helpers
    # =====================================================================

    @staticmethod
    def apply_style(p):
        """Font and three text sizes (labels, legend one step down, ticks one further), open frame."""
        s = p.FONT_SIZE
        plt.rcParams.update({
            "font.family": p.FONT_FAMILY, "font.size": s, "axes.labelsize": s, "axes.titlesize": s,
            "legend.fontsize": s - 1, "xtick.labelsize": s - 2, "ytick.labelsize": s - 2,
            "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
            "xtick.direction": "out", "ytick.direction": "out", "lines.linewidth": 1.5,
            "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.6,
            "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
            "axes.formatter.useoffset": False,
        })

    @staticmethod
    def time_axis(n_samples, seconds_per_sample):
        """
        Unit of the profile time axis from the profile length.
        Returns (sample start times in that unit, profile end in that unit, axis label).
        """
        total = n_samples * seconds_per_sample
        for limit, unit, name in ((120.0, 1.0, "s"), (2 * 3600.0, 60.0, "min"), (3 * 86400.0, 3600.0, "h"),
                                  (90 * 86400.0, 86400.0, "days"), (2 * 365.25 * 86400.0, 30.4375 * 86400.0, "months"),
                                  (np.inf, 365.25 * 86400.0, "years")):
            if total <= limit:
                break
        x = np.arange(n_samples) * seconds_per_sample / unit
        return x, total / unit, f"Time [{name}]"

    BIN_UNITS = ((60.0, "minute"), (600.0, "10-minute"), (3600.0, "hourly"), (6 * 3600.0, "6-hour"),
                 (86400.0, "daily"), (7 * 86400.0, "weekly"), (30.4375 * 86400.0, "monthly"),
                 (365.25 * 86400.0, "yearly"))

    @staticmethod
    def profile_axis(n_samples, p):
        """
        Time axis and binning of the profile figures.
        Returns dict: x (sample start times), x_end, label, k (samples per bin, 1 = no binning),
        bin (name of the bin unit or None).
        """
        PF = Plotting_functions_class
        dt = p.SECONDS_PER_SAMPLE
        x, x_end, label = PF.time_axis(n_samples, dt)
        k, name = 1, None
        if n_samples > p.PLOT_MAX_POINTS:
            target = n_samples * dt / p.PLOT_BINS
            sec, name = next(((s_, n_) for s_, n_ in PF.BIN_UNITS if s_ >= target and s_ >= dt), PF.BIN_UNITS[-1])
            k = max(1, int(round(sec / dt)))
            if k == 1:
                name = None
        return {"x": x, "x_end": x_end, "label": label, "k": k, "bin": name}

    @staticmethod
    def _bins(y, k):
        """Mean, minimum and maximum of y in consecutive bins of k samples."""
        y = np.asarray(y, float)
        pad = (-y.size) % k
        Y = np.concatenate([y, np.full(pad, np.nan)]).reshape(-1, k)
        with np.errstate(all="ignore"), np.testing.suppress_warnings() as sup:
            sup.filter(RuntimeWarning)
            return np.nanmean(Y, axis=1), np.nanmin(Y, axis=1), np.nanmax(Y, axis=1)

    @staticmethod
    def _series(ax, ta, y, color, label, **kw):
        """
        One profile series on the time axis ta (profile_axis). Without binning: steps, each
        sample held for its duration. With binning: mean per bin as a line at the bin centre,
        the bin's minimum to maximum as a band of the same colour.
        """
        y = np.asarray(y, float)
        x, k = ta["x"], ta["k"]
        if k == 1:
            ax.step(np.append(x, ta["x_end"]), np.append(y, y[-1]), where="post", color=color, label=label, **kw)
            return
        mean, lo, hi = Plotting_functions_class._bins(y, k)
        w = k * (ta["x_end"] / x.size)
        xc = x[::k][:mean.size] + 0.5 * w
        ax.fill_between(xc, lo, hi, color=color, alpha=0.2, linewidth=0)
        ax.plot(xc, mean, color=color, label=label, **kw)

    @staticmethod
    def _limit(ax, value, text, x_end, color="black", below=False):
        """Dashed horizontal limit line, named at its right end, above it (or below)."""
        ax.axhline(value, color=color, linestyle="--", linewidth=1.0)
        ax.annotate(text, xy=(x_end, value), xytext=(-2, -2 if below else 2), textcoords="offset points",
                    ha="right", va="top" if below else "bottom",
                    fontsize=plt.rcParams["legend.fontsize"], color=color)

    @staticmethod
    def _stack(n_panels, p, width=None):
        width = p.FIG_WIDTH if width is None else width
        fig, axes = plt.subplots(n_panels, 1, figsize=(width, 0.8 + p.FIG_PANEL_H * n_panels),
                                 sharex=True, squeeze=False)
        return fig, axes[:, 0]

    @staticmethod
    def _finish_profile(fig, axes, ta):
        axes[-1].set_xlabel(ta["label"])
        axes[-1].set_xlim(0, ta["x_end"])
        for ax in axes:
            ax.margins(y=0.08)
        if ta["bin"]:
            axes[-1].annotate(f"Line: {ta['bin']} mean. Band: {ta['bin']} minimum to maximum.",
                              xy=(0.5, 0.0), xycoords=axes[-1].xaxis.label, xytext=(0, -4),
                              textcoords="offset points", ha="center", va="top",
                              fontsize=plt.rcParams["legend.fontsize"])
        fig.align_ylabels(axes)

    @staticmethod
    def _save(fig, fig_dir, name, p):
        path = os.path.join(fig_dir, f"{name}.{p.FIG_FORMAT}")
        fig.savefig(path, dpi=p.FIG_DPI)
        plt.close(fig)
        return path

    @staticmethod
    def _power_scale(p):
        """Unit prefix of the power axis from the rated power."""
        return (1e6, "M") if p.S_RATED >= 1e6 else (1e3, "k") if p.S_RATED >= 1e3 else (1.0, "")

    # =====================================================================
    # 2. Mission profile
    # =====================================================================

    @staticmethod
    def plot_profile_operating_point(df, p, fig_dir):
        """Active power; reactive power (Q > 0 capacitive); power factor; grid line-to-line voltage; ambient."""
        PF, C = Plotting_functions_class, Plotting_functions_class.COL
        ta = PF.profile_axis(len(df), p)
        sc, pre = PF._power_scale(p)
        fig, ax = PF._stack(5, p)
        PF._series(ax[0], ta, df[C["P"]] / sc, p.COLOR_P, None)
        ax[0].set_ylabel(f"Active power\n[{pre}W]")
        PF._series(ax[1], ta, df[C["Q"]] / sc, p.COLOR_Q, None)
        ax[1].axhline(0, color="black", linewidth=0.6)
        ax[1].set_ylabel(f"Reactive power\n[{pre}var]")
        ax[1].annotate("Q > 0 capacitive, Q < 0 inductive", xy=(0.0, 1.0), xycoords="axes fraction",
                       xytext=(2, 2), textcoords="offset points", ha="left", va="bottom",
                       fontsize=plt.rcParams["legend.fontsize"])
        PF._series(ax[2], ta, df[C["pf"]], p.COLOR_S, None)
        ax[2].set_ylabel("Power factor [-]")
        PF._series(ax[3], ta, df[C["V_LL"]], p.COLOR_S, None)
        ax[3].set_ylabel("Grid voltage,\nline-to-line [V]")
        PF._series(ax[4], ta, df[C["T_amb"]], p.COLOR_AMB, None)
        ax[4].set_ylabel("Ambient [°C]")
        PF._finish_profile(fig, ax, ta)
        return PF._save(fig, fig_dir, "Fig_01_profile_operating_point", p)

    @staticmethod
    def plot_profile_electrical(df, p, fig_dir):
        """
        rms currents of L1 and L2; rms current of the capacitor bank (one phase); capacitor
        voltage, rms and peak, with the rated recurrent peak V_N; modulation index; TRD of the
        grid current with the IEEE 1547 limit.
        """
        PF, C = Plotting_functions_class, Plotting_functions_class.COL
        ta = PF.profile_axis(len(df), p)
        fig, ax = PF._stack(5, p)
        PF._series(ax[0], ta, df[C["I_L1"]], p.COLOR_L1, "L1")
        PF._series(ax[0], ta, df[C["I_L2"]], p.COLOR_L2, "L2")
        ax[0].set_ylabel("Inductor\ncurrent [A]")
        ax[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        PF._series(ax[1], ta, df[C["I_C"]], p.COLOR_C, None)
        ax[1].set_ylabel("Capacitor bank\ncurrent [A]")
        PF._series(ax[2], ta, df[C["V_C_pk"]], p.COLOR_C, "peak", linestyle="--")
        PF._series(ax[2], ta, df[C["V_C"]], p.COLOR_C, "rms")
        PF._limit(ax[2], p.V_N, f"V_N = {p.V_N:.0f} V", ta['x_end'])
        ax[2].set_ylabel("Capacitor\nvoltage [V]")
        ax[2].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        PF._series(ax[3], ta, df[C["M"]], p.COLOR_S, None)
        ax[3].set_ylabel("Modulation\nindex [-]")
        PF._series(ax[4], ta, df[C["TRD"]], p.COLOR_L2, None)
        PF._limit(ax[4], 100 * p.IEEE1547["TRD"], "IEEE 1547 limit", ta['x_end'])
        ax[4].set_ylabel("Grid current\nTRD [%]")
        ax[4].set_ylim(bottom=0)
        PF._finish_profile(fig, ax, ta)
        return PF._save(fig, fig_dir, "Fig_02_profile_electrical", p)

    @staticmethod
    def plot_profile_hot_spots(df, p, fig_dir):
        """Hot spots of L1 and L2 with the rated hot spot and the insulation class; capacitor hot spot with its limit."""
        PF, C = Plotting_functions_class, Plotting_functions_class.COL
        ta = PF.profile_axis(len(df), p)
        fig, ax = PF._stack(2, p)
        PF._series(ax[0], ta, df[C["L1_T"]], p.COLOR_L1, "L1")
        PF._series(ax[0], ta, df[C["L2_T"]], p.COLOR_L2, "L2")
        PF._series(ax[0], ta, df[C["T_amb"]], p.COLOR_AMB, "ambient", linestyle=":")
        PF._limit(ax[0], p.INS_CLASS, f"class {p.INS_CLASS:.0f} °C", ta['x_end'])
        PF._limit(ax[0], p.THETA_HS_RATED, f"rated {p.THETA_HS_RATED:.0f} °C", ta['x_end'], color=p.COLOR_RATED, below=True)
        ax[0].set_ylabel("Inductor\nhot spot [°C]")
        ax[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        PF._series(ax[1], ta, df[C["C_T"]], p.COLOR_C, "capacitor")
        PF._series(ax[1], ta, df[C["T_amb"]], p.COLOR_AMB, "ambient", linestyle=":")
        PF._limit(ax[1], p.T_HS_MAX, f"limit {p.T_HS_MAX:.0f} °C", ta['x_end'])
        ax[1].set_ylabel("Capacitor\nhot spot [°C]")
        ax[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        PF._finish_profile(fig, ax, ta)
        return PF._save(fig, fig_dir, "Fig_03_profile_hot_spots", p)

    @staticmethod
    def plot_profile_losses(df, p, fig_dir):
        """Total losses of one L1, one L2 (winding and core) and one can."""
        PF, C = Plotting_functions_class, Plotting_functions_class.COL
        ta = PF.profile_axis(len(df), p)
        fig, ax = PF._stack(2, p)
        PF._series(ax[0], ta, df[C["L1_P"]], p.COLOR_L1, "L1")
        PF._series(ax[0], ta, df[C["L2_P"]], p.COLOR_L2, "L2")
        ax[0].set_ylabel("Loss of one\ninductor [W]")
        ax[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        PF._series(ax[1], ta, df[C["C_P"]], p.COLOR_C, None)
        ax[1].set_ylabel("Loss of one\ncan [W]")
        for a in ax:
            a.set_ylim(bottom=0)
        PF._finish_profile(fig, ax, ta)
        return PF._save(fig, fig_dir, "Fig_04_profile_losses", p)

    @staticmethod
    def plot_profile_life_consumed(df, p, fig_dir):
        """
        Life consumed over one pass of the profile, cumulative Miner damage sum(dt_i / L_i) of one
        unit in %, each component named at the end of its line with its final value.
        """
        PF, C = Plotting_functions_class, Plotting_functions_class.COL
        ta = PF.profile_axis(len(df), p)
        x, x_end = ta["x"], ta["x_end"]
        dx = x_end / x.size
        fig, ax = plt.subplots(figsize=(p.FIG_WIDTH, 4.8))
        for key, name, color in (("L1_D", "L1", p.COLOR_L1), ("C_D", "C", p.COLOR_C), ("L2_D", "L2", p.COLOR_L2)):
            consumed = 100 * np.cumsum(np.asarray(df[C[key]], float))
            idx = np.unique(np.linspace(0, consumed.size - 1, min(consumed.size, p.PLOT_MAX_POINTS)).astype(int))
            xs, ys = np.append(0, x[idx] + dx), np.append(0, consumed[idx])     # monotone: thinning is enough
            ax.plot(xs, ys, color=color)
            ax.annotate(f"{name}  {ys[-1]:.3g} %" if ys[-1] >= 1e-3 else f"{name}  {ys[-1]:.2e} %",
                        xy=(xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", va="center", color=color)
        ax.set_xlabel(ta["label"])
        ax.set_ylabel("Life consumed by one unit [%]")
        ax.set_xlim(0, x_end)
        ax.set_ylim(bottom=0)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4))
        return PF._save(fig, fig_dir, "Fig_05_profile_life_consumed", p)

    # =====================================================================
    # 3. Last grid cycle
    # =====================================================================

    @staticmethod
    def plot_last_grid_cycle(df_wave, p, fig_dir):
        """
        Current (left) and voltage (right) of L1, C and L2 over the last grid period of the
        profile. Columns "<name> fundamental", if present, are drawn dashed. Time in ms.
        """
        PF, W = Plotting_functions_class, Plotting_functions_class.WAVE
        t = np.asarray(df_wave[W["t"]], float) * 1e3
        T_ms = 1e3 / p.F_GRID
        rows = (("L1", "I_L1", "V_L1", p.COLOR_L1), ("C", "I_C", "V_C", p.COLOR_C), ("L2", "I_L2", "V_L2", p.COLOR_L2))
        fig, ax = plt.subplots(3, 2, figsize=(2 * p.FIG_WIDTH, 0.8 + 3 * p.FIG_PANEL_H), sharex=True)
        for r, (name, ik, vk, color) in enumerate(rows):
            for c, (key, q, unit) in enumerate(((ik, "current", "A"), (vk, "voltage", "V"))):
                a = ax[r, c]
                a.plot(t, df_wave[W[key]], color=color, linewidth=0.8)
                fund = f"{W[key]} fundamental"
                if fund in df_wave.columns:
                    a.plot(t, df_wave[fund], color="black", linewidth=1.0, linestyle="--")
                a.set_ylabel(f"{name} {q} [{unit}]")
                a.margins(y=0.06)
        for a in ax[-1]:
            a.set_xlabel("Time in the last grid cycle [ms]")
            a.set_xlim(0, T_ms)
            a.set_xticks(np.linspace(0, T_ms, 5))
        if any(f"{W[k]} fundamental" in df_wave.columns for k in ("I_L1", "V_L1")):
            fig.text(0.01, 0.0, "Solid: waveform. Dashed: fundamental.",
                     fontsize=plt.rcParams["legend.fontsize"], ha="left", va="top")
        fig.align_ylabels(ax[:, 0])
        fig.align_ylabels(ax[:, 1])
        fig.tight_layout()
        return PF._save(fig, fig_dir, "Fig_06_last_grid_cycle", p)

    # =====================================================================
    # 4. Reliability
    # =====================================================================

    @staticmethod
    def plot_unreliability(groups, b_lives, p, fig_dir, samples=None):
        """
        Unreliability F(t) = 1 - exp(-n (t/eta)^beta) of each component group (n units in series)
        and of the whole filter (every unit in series), over the years of repeated mission profile.
          left:  full curves, logarithmic time
          right: early failures, linear time, with the B_x points
        With samples, the empirical F of each group, 1 - (1 - F_unit)^n from the Monte Carlo
        lives, is drawn dotted as a check of the Weibull fit.
        """
        PF = Plotting_functions_class
        x = p.B_PERCENT
        colors = {"L1": p.COLOR_L1, "C": p.COLOR_C, "L2": p.COLOR_L2, "Filter": p.COLOR_FILTER}
        names = {"L1": "L1", "C": "C", "L2": "L2", "Filter": "Filter"}
        bx = f"B{x:g}"
        def fmt(B):
            return f"{bx} {B:.3g} y" if np.isfinite(B) else f"{bx} > 1000 y"
        labels = {k: f"{names[k]} ({g[2]} in series), {fmt(b_lives.get(k, np.nan))}" for k, g in groups.items()}
        labels["Filter"] = f"Filter (all units), {fmt(b_lives.get('Filter', np.nan))}"
        fin = {k: g for k, g in groups.items() if np.isfinite(g[0]) and np.isfinite(g[1])}
        if not fin:
            raise ValueError("No finite Weibull parameters to plot.")

        # time where every group has (nearly) failed, and where the earliest starts
        t99 = max(e * (-np.log(0.01) / n) ** (1 / b) for e, b, n in fin.values())
        t001 = min(e * (-np.log(1 - 1e-3) / n) ** (1 / b) for e, b, n in fin.values())
        t_log = np.logspace(np.log10(t001), np.log10(t99), 600)
        B_f = b_lives.get("Filter", np.nan)
        t_lin = np.linspace(0, 2.0 * B_f if np.isfinite(B_f) else t99, 600)

        def F(t, keys):
            return 1 - np.exp(-sum(n * (t / e) ** b for k, (e, b, n) in fin.items() if k in keys))

        fig, ax = plt.subplots(1, 2, figsize=(2 * p.FIG_WIDTH, 4.8))
        for k in list(fin) + ["Filter"]:
            keys = list(fin) if k == "Filter" else [k]
            lw = 2.2 if k == "Filter" else 1.5
            ax[0].plot(t_log, 100 * F(t_log, keys), color=colors[k], linewidth=lw, label=labels[k])
            ax[1].plot(t_lin, 100 * F(t_lin, keys), color=colors[k], linewidth=lw)
            B = b_lives.get(k, np.nan)
            if np.isfinite(B) and B <= t_lin[-1]:
                ax[1].plot(B, x, "o", color=colors[k], markersize=6, zorder=5)
        if samples:
            for k, lv in samples.items():
                if k not in fin:
                    continue
                lv = np.sort(np.asarray(lv, float)[np.isfinite(lv)])
                F_unit = np.arange(1, lv.size + 1) / lv.size
                F_grp = 1 - (1 - F_unit) ** fin[k][2]
                for a in ax:
                    a.plot(lv, 100 * F_grp, color=colors[k], linestyle=":", linewidth=1.2)
            ax[0].plot([], [], color="grey", linestyle=":", label="Monte Carlo samples")

        ax[0].set_xscale("log")
        ax[0].set_xlim(t_log[0], t_log[-1])
        ax[0].xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax[0].xaxis.set_minor_formatter(NullFormatter())
        ax[0].set_ylim(0, 100)
        ax[1].axhline(x, color="black", linestyle="--", linewidth=1.0)
        ax[1].annotate(bx, xy=(0, x), xytext=(2, 2), textcoords="offset points",
                       fontsize=plt.rcParams["legend.fontsize"])
        ax[1].set_xlim(0, t_lin[-1])
        ax[1].set_ylim(0, 2.5 * x)
        for a in ax:
            a.set_xlabel("Operating time [years]")
        ax[0].set_ylabel("Unreliability [%]")
        ax[0].set_title("All failures, logarithmic time", loc="left")
        ax[1].set_title(f"Early failures and {bx}", loc="left")
        fig.tight_layout()
        handles, labs = ax[0].get_legend_handles_labels()
        fig.legend(handles, labs, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
        return PF._save(fig, fig_dir, "Fig_07_unreliability", p)

    @staticmethod
    def plot_b10_bar(groups, b_lives, p, fig_dir):
        """
        B_x life of each component group (units in series) and of the whole filter, one bar each,
        the value printed on top. A group without a finite B_x is marked "n.a." at zero.
        """
        PF = Plotting_functions_class
        bx = f"B{p.B_PERCENT:g}"
        keys = [k for k in ("L1", "C", "L2") if k in groups] + ["Filter"]
        units = {k: groups[k][2] for k in keys if k in groups}
        units["Filter"] = sum(units.values())
        names = {"L1": "L1", "C": "C", "L2": "L2", "Filter": "Filter"}
        colors = {"L1": p.COLOR_L1, "C": p.COLOR_C, "L2": p.COLOR_L2, "Filter": p.COLOR_FILTER}
        vals = np.array([b_lives.get(k, np.nan) for k in keys], float)
        ok = np.isfinite(vals)

        fig, ax = plt.subplots(figsize=(p.FIG_WIDTH, 4.8))
        xpos = np.arange(len(keys))
        bars = ax.bar(xpos, np.where(ok, vals, 0.0), width=0.6, color=[colors[k] for k in keys])
        top = np.nanmax(vals[ok]) if ok.any() else 1.0
        for b, v, good in zip(bars, vals, ok):
            ax.annotate(f"{v:.3g}" if good else "n.a.", xy=(b.get_x() + b.get_width() / 2, v if good else 0.0),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom")
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"{names[k]}\n({units[k]} in series)" for k in keys])
        ax.set_ylabel(f"{bx} life [years]")
        ax.set_ylim(0, 1.15 * top)
        ax.grid(axis="x", visible=False)
        return PF._save(fig, fig_dir, "Fig_08_B10", p)

    @staticmethod
    def plot_miner_life(miner_lives, p, fig_dir, no_drift=None):
        """
        Life from Miner's rule with the nominal parameters (no Monte Carlo), one bar each, the value on
        top: one L1, one can, one L2, and the filter, which fails with the shortest-lived unit (every unit
        of a kind carries the same stress). The dashed line is the design life LIFE_DESIGN_YEARS.
        Logarithmic axis when the values span more than a factor 20.
        miner_lives: {"L1": years, "C": years, "L2": years}. With no_drift (same keys), miner_lives are the
        lives with drift and each is drawn next to its life without drift (light bar).
        """
        PF = Plotting_functions_class
        keys = [k for k in ("L1", "C", "L2") if k in miner_lives] + ["Filter"]
        life = dict(miner_lives)
        life["Filter"] = min(miner_lives[k] for k in keys[:-1])
        if no_drift:
            life0 = dict(no_drift)
            life0["Filter"] = min(no_drift[k] for k in keys[:-1])
        labels = {"L1": "One L1", "C": "One can", "L2": "One L2", "Filter": "Filter\n(all units)"}
        colors = {"L1": p.COLOR_L1, "C": p.COLOR_C, "L2": p.COLOR_L2, "Filter": p.COLOR_FILTER}
        vals = np.array([life[k] for k in keys], float)
        vals0 = np.array([life0[k] for k in keys], float) if no_drift else np.full(len(keys), np.nan)
        ok = np.isfinite(vals) & (vals > 0)
        ok0 = np.isfinite(vals0) & (vals0 > 0)
        ref = getattr(p, "LIFE_DESIGN_YEARS", np.nan)
        span = np.r_[vals[ok], vals0[ok0], ref] if np.isfinite(ref) else np.r_[vals[ok], vals0[ok0]]
        top, low = (span.max(), span.min()) if span.size else (1.0, 1.0)
        log = top / low > 20.0
        base = 10 ** np.floor(np.log10(low)) if log else 0.0

        def txt(v, good):
            return (f"{v:,.0f}" if v >= 1000 else f"{v:.3g}") if good else "no damage"

        fig, ax = plt.subplots(figsize=(p.FIG_WIDTH * (1.25 if no_drift else 1.0), 4.8))
        xpos = np.arange(len(keys))
        if no_drift:
            w = 0.38
            b0 = ax.bar(xpos - w / 2, np.where(ok0, vals0, base), width=w, color=[colors[k] for k in keys], alpha=0.35)
            b1 = ax.bar(xpos + w / 2, np.where(ok, vals, base), width=w, color=[colors[k] for k in keys])
            for bars, vv, oo in ((b0, vals0, ok0), (b1, vals, ok)):
                for b, v, good in zip(bars, vv, oo):
                    ax.annotate(txt(v, good), xy=(b.get_x() + b.get_width() / 2, v if good else base), xytext=(0, 3),
                                textcoords="offset points", ha="center", va="bottom",
                                fontsize=plt.rcParams["legend.fontsize"] - 2)
        else:
            bars = ax.bar(xpos, np.where(ok, vals, base), width=0.6, color=[colors[k] for k in keys])
            for b, v, good in zip(bars, vals, ok):
                ax.annotate(txt(v, good), xy=(b.get_x() + b.get_width() / 2, v if good else base),
                            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom")
        if np.isfinite(ref):
            ax.axhline(ref, color="black", linestyle="--", linewidth=1.0, label=f"design life {ref:g} years")
        if np.isfinite(ref) or no_drift:
            handles, labs = ax.get_legend_handles_labels()
            if no_drift:                                               # grey legend entries for the two bars
                handles += [Patch(color="grey", alpha=0.35), Patch(color="grey")]
                labs += ["no drift", "with drift"]
            ax.legend(handles, labs, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax.set_xticks(xpos)
        ax.set_xticklabels([labels[k] for k in keys])
        ax.set_ylabel("Life, Miner's rule [years]")
        if log:
            ax.set_yscale("log")
            ax.set_ylim(base, 10 ** (np.log10(top) + 0.08 * np.log10(top / base) + 0.3))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.set_ylim(0, 1.2 * top)
        ax.grid(axis="x", visible=False)
        return PF._save(fig, fig_dir, "Fig_09_life_Miner", p)

    @staticmethod
    def plot_drift(path, life_no_drift, life_drift, p, fig_dir):
        """
        The nominal filter over the life of its cans with capacitor drift, four panels on one time axis [years]:
          life consumed by one L1, one can and one L2 with drift (solid) and without drift (dashed)
          change of every drifting capacitor parameter [%]
          largest hot spot of the can over the profile, with its limit
          largest hot spots of L1 and L2 over the profile, with the insulation class
        The inductors are drawn over the life of the cans; their life with drift is in the legend.
        """
        PF = Plotting_functions_class
        t = path["time [years]"].to_numpy(float)
        t_end = max([t[-1]] + [v for v in life_no_drift.values() if np.isfinite(v) and v < 5 * t[-1]])
        colors = {"L1": p.COLOR_L1, "C": p.COLOR_C, "L2": p.COLOR_L2}
        fig, ax = PF._stack(4, p)
        for n, col in (("L1", "L1 damage [-]"), ("C", "D of the cans [-]"), ("L2", "L2 damage [-]")):
            ax[0].plot(t, 100 * path[col], color=colors[n],
                       label=f"{n}, life {life_no_drift[n]:.3g} -> {life_drift[n]:.3g} y")
            L0 = life_no_drift[n]
            if np.isfinite(L0) and L0 > 0:
                tt = np.array([0.0, min(L0, t_end)])
                ax[0].plot(tt, 100 * tt / L0, color=colors[n], linestyle="--", linewidth=1.0)
        ax[0].plot([], [], color="grey", linestyle="--", linewidth=1.0, label="no drift")
        ax[0].set_ylabel("Life consumed\nby one unit [%]")
        ax[0].set_ylim(0, 105)
        ax[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        pcol = {"C": p.COLOR_C, "R_S": "#E69F00", "R_TH": "#56B4E9"}
        for name, d in p.DRIFT_PARAMETERS.items():
            if d["on"]:
                ax[1].plot(t, path[f"{name} change [%]"], color=pcol.get(name, "grey"),
                           label=f"{name}, {d['eol'] * 100:+g} % at end of life")
        ax[1].axhline(0, color="black", linewidth=0.6)
        ax[1].set_ylabel("Capacitor\nparameter change [%]")
        ax[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax[2].plot(t, path["C T_hs max [°C]"], color=p.COLOR_C, label="can")
        PF._limit(ax[2], p.T_HS_MAX, f"limit {p.T_HS_MAX:.0f} °C", t_end)
        ax[2].set_ylabel("Capacitor\nhot spot [°C]")
        ax[2].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax[3].plot(t, path["L1 T_hs max [°C]"], color=p.COLOR_L1, label="L1")
        ax[3].plot(t, path["L2 T_hs max [°C]"], color=p.COLOR_L2, label="L2")
        PF._limit(ax[3], p.INS_CLASS, f"class {p.INS_CLASS:.0f} °C", t_end)
        ax[3].set_ylabel("Inductor\nhot spot [°C]")
        ax[3].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        for a in ax[2:]:
            a.margins(y=0.15)
        ax[-1].set_xlabel("Operating time [years]")
        ax[-1].set_xlim(0, t_end)
        fig.align_ylabels(ax)
        return PF._save(fig, fig_dir, "Fig_10_drift", p)

    # =====================================================================
    # 5. All figures
    # =====================================================================

    @staticmethod
    def plot_all(df_profile, df_wave, groups, b_lives, p, fig_dir, samples=None):
        """Every figure; returns the list of files written."""
        PF = Plotting_functions_class
        PF.apply_style(p)
        files = [PF.plot_profile_operating_point(df_profile, p, fig_dir),
                 PF.plot_profile_electrical(df_profile, p, fig_dir),
                 PF.plot_profile_hot_spots(df_profile, p, fig_dir),
                 PF.plot_profile_losses(df_profile, p, fig_dir),
                 PF.plot_profile_life_consumed(df_profile, p, fig_dir),
                 PF.plot_last_grid_cycle(df_wave, p, fig_dir)]
        if groups:
            files.append(PF.plot_unreliability(groups, b_lives, p, fig_dir, samples))
            files.append(PF.plot_b10_bar(groups, b_lives, p, fig_dir))
        return files