"""
Plotting_function.py

Figures of the DC-link capacitor lifetime and reliability module of PEARL. Plotting only: every
number is computed in Calculation_functions.py and handed over by mother_function.py.
Colours, sizes, font and file format come from Input_parameters.py (section 10). Style, time
axis and binning are the same as in the LCL filter module of PEARL.

Figures
    Fig_01_profile_operating_point   P, Q, power factor, ambient temperature
    Fig_02_profile_voltages          grid voltage; voltage of one can with V_R; modulation index
    Fig_03_profile_currents          inverter phase current; bank ripple current; current of one
                                     can with I_max at the sample's ambient
    Fig_04_profile_hot_spot          hot spot of one can and ambient, with the limit, the hot spot of
                                     the rated life and the lowest datasheet lifetime curve
    Fig_05_profile_losses            loss of one can and of the bank
    Fig_06_profile_life_consumed     life consumed by one can over one pass of the profile (Miner's rule)
    Fig_07_lifetime_model            datasheet lifetime curves (points) and the fitted law (lines)
    Fig_08_unreliability             unreliability of one can and of the bank over the years
    Fig_09_B10                       B10 of one can, of the bank, and of the bank from the MC samples
    Fig_10_MC_lives                  histogram of the Monte Carlo lives of one can with the Weibull fit
    Fig_11_life_Miner                life of one can (= the bank) from Miner's rule, with the design life;
                                     with drift also the life with drift
    Fig_12_drift                     with drift only: damage, parameter changes and largest hot spot of
                                     the nominal can over its life, with and without drift

Time axis of the profile figures: the unit follows the length of the profile (seconds,
minutes, hours, days, months, years). Each sample holds for SECONDS_PER_SAMPLE, so profiles
up to PLOT_MAX_POINTS samples are drawn as steps. Longer profiles are binned in a calendar
unit (minute ... year, at most PLOT_BINS bins): the line is the mean of each bin, the band of
the same colour its minimum to maximum.

Inputs
    df_profile  one row per profile sample, columns named as in COL below
    fit_curves  {T_HS [°C]: (V / V_R array, life [h] array)} of the fitted lifetime law
    groups      {"Can": (eta, beta, 1), "Bank": (eta, beta, N_CANS)}, eta in years
    b_lives     {"Can": B_x, "Bank": B_x, "Bank, samples": B_x} in years
    samples     Monte Carlo lives of one can [years]
    miner_life  {"life": life of one can from Miner's rule [years], "rated": life at the rated point [years],
                 optionally "drift": life with drift [years]}
    drift_path  DataFrame of Calculation_functions.drift_lifetime: D [-], time [years], "<name> change [%]",
                T_HS max [°C], Life in this state [years]
"""

import logging
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # files only, no windows
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # silent font fallback


class Plotting_functions_class:

    # Column names shared with mother_function.py
    COL = {
        "P": "P [W]", "Q": "Q [var]", "S": "S [VA]", "pf": "pf [-]", "T_amb": "T_amb [°C]",
        "V_LL": "V_LL [V]", "VDC": "VDC [V]", "M": "M [-]", "I_N": "I_N [A]",
        "I_C": "I_C bank [A]", "I_can": "I per can [A]", "I_max": "I_max at T_amb [A]",
        "V_can": "V per can [V]", "T_HS": "T_HS [°C]", "P_can": "P loss per can [W]",
        "P_bank": "P loss bank [W]", "D": "damage per can [-]",
    }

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
    def _num(v):
        """Number for labels: 3 significant digits, no exponent from 1000 up (2,420 not 2.42e+03)."""
        if not np.isfinite(v):
            return "n.a."
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3g}"

    @staticmethod
    def _power_scale(p):
        """Unit prefix of the power axis from the rated power."""
        return (1e6, "M") if p.S_RATED >= 1e6 else (1e3, "k") if p.S_RATED >= 1e3 else (1.0, "")

    # =====================================================================
    # 2. Mission profile
    # =====================================================================

    @staticmethod
    def plot_profile_operating_point(df, p, fig_dir):
        """Active power; reactive power (Q > 0 capacitive); power factor; ambient temperature."""
        PF, C = Plotting_functions_class, Plotting_functions_class.COL
        ta = PF.profile_axis(len(df), p)
        sc, pre = PF._power_scale(p)
        fig, ax = PF._stack(4, p)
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
        PF._series(ax[3], ta, df[C["T_amb"]], p.COLOR_AMB, None)
        ax[3].set_ylabel("Ambient [°C]")
        PF._finish_profile(fig, ax, ta)
        return PF._save(fig, fig_dir, "Fig_01_profile_operating_point", p)

    @staticmethod
    def plot_profile_voltages(df, p, fig_dir):
        """
        Grid line-to-line voltage; voltage of one can with its rated DC voltage V_R and the
        1.1 V_R allowance; modulation index with the linear limit of the modulation.
        """
        PF, C = Plotting_functions_class, Plotting_functions_class.COL
        ta = PF.profile_axis(len(df), p)
        fig, ax = PF._stack(3, p)
        PF._series(ax[0], ta, df[C["V_LL"]], p.COLOR_V, None)
        ax[0].set_ylabel("Grid voltage,\nline-to-line [V]")
        PF._series(ax[1], ta, df[C["V_can"]], p.COLOR_C, None)
        PF._limit(ax[1], p.V_R, f"V_R = {p.V_R:.0f} V", ta["x_end"])
        PF._limit(ax[1], p.V_MAX_TABLE[0][0] * p.V_R, f"{p.V_MAX_TABLE[0][0]:g} V_R, 30 % of the day",
                  ta["x_end"], color=p.COLOR_RATED)
        ax[1].set_ylabel("Voltage of\none can [V]")
        PF._series(ax[2], ta, df[C["M"]], p.COLOR_S, None)
        M_max = p.M_MAX[p.MODULATION]
        PF._limit(ax[2], M_max, f"linear limit {M_max:.3g} ({p.MODULATION})", ta["x_end"])
        ax[2].set_ylabel("Modulation\nindex [-]")
        PF._finish_profile(fig, ax, ta)
        return PF._save(fig, fig_dir, "Fig_02_profile_voltages", p)

    @staticmethod
    def plot_profile_currents(df, p, fig_dir):
        """
        Phase current of the inverter with the rated current; ripple current of the whole bank;
        current of one can with the largest permissible current at the sample's ambient.
        """
        PF, C = Plotting_functions_class, Plotting_functions_class.COL
        ta = PF.profile_axis(len(df), p)
        fig, ax = PF._stack(3, p)
        PF._series(ax[0], ta, df[C["I_N"]], p.COLOR_S, None)
        PF._limit(ax[0], p.I_RATED_RMS, f"rated {p.I_RATED_RMS:.0f} A", ta["x_end"], color=p.COLOR_RATED)
        ax[0].set_ylabel("Inverter phase\ncurrent [A]")
        PF._series(ax[1], ta, df[C["I_C"]], p.COLOR_BANK, None)
        ax[1].set_ylabel("Bank ripple\ncurrent [A]")
        PF._series(ax[2], ta, df[C["I_can"]], p.COLOR_C, "can")
        PF._series(ax[2], ta, df[C["I_max"]], "black", "I_max at T_amb", linestyle="--", linewidth=1.0)
        ax[2].set_ylabel("Current of\none can [A]")
        ax[2].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        for a in ax:
            a.set_ylim(bottom=0)
        PF._finish_profile(fig, ax, ta)
        return PF._save(fig, fig_dir, "Fig_03_profile_currents", p)

    @staticmethod
    def plot_profile_hot_spot(df, p, fig_dir):
        """
        Hot spot of one can and the ambient, with the largest hot spot, the hot spot of the rated
        life and the lowest hot spot of the datasheet lifetime curves (life below it is extrapolated).
        """
        PF, C = Plotting_functions_class, Plotting_functions_class.COL
        ta = PF.profile_axis(len(df), p)
        fig, ax = PF._stack(1, p, )
        ax = ax[0]
        PF._series(ax, ta, df[C["T_HS"]], p.COLOR_C, "hot spot")
        PF._series(ax, ta, df[C["T_amb"]], p.COLOR_AMB, "ambient", linestyle=":")
        PF._limit(ax, p.T_HS_MAX, f"limit {p.T_HS_MAX:.0f} °C", ta["x_end"])
        PF._limit(ax, p.T_HS_REF, f"rated life at {p.T_HS_REF:.0f} °C", ta["x_end"], color=p.COLOR_RATED, below=True)
        if p.LIFETIME_POINTS:
            T_lo = min(np.min(d["T"]) for d in p.LIFETIME_POINTS.values())
            PF._limit(ax, T_lo, f"lowest datasheet curve {T_lo:.0f} °C", ta["x_end"], color=p.COLOR_RATED, below=True)
        ax.set_ylabel("Temperature [°C]")
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        PF._finish_profile(fig, [ax], ta)
        return PF._save(fig, fig_dir, "Fig_04_profile_hot_spot", p)

    @staticmethod
    def plot_profile_losses(df, p, fig_dir):
        """Ripple loss of one can and of the whole bank."""
        PF, C = Plotting_functions_class, Plotting_functions_class.COL
        ta = PF.profile_axis(len(df), p)
        fig, ax = PF._stack(2, p)
        PF._series(ax[0], ta, df[C["P_can"]], p.COLOR_C, None)
        ax[0].set_ylabel("Loss of one\ncan [W]")
        PF._series(ax[1], ta, df[C["P_bank"]], p.COLOR_BANK, None)
        ax[1].set_ylabel(f"Loss of the bank,\n{p.N_CANS} cans [W]")
        for a in ax:
            a.set_ylim(bottom=0)
        PF._finish_profile(fig, ax, ta)
        return PF._save(fig, fig_dir, "Fig_05_profile_losses", p)

    @staticmethod
    def plot_profile_life_consumed(df, p, fig_dir):
        """Life consumed by one can over one pass of the profile, cumulative Miner damage sum(dt_i / L_i) in %."""
        PF, C = Plotting_functions_class, Plotting_functions_class.COL
        ta = PF.profile_axis(len(df), p)
        x, x_end = ta["x"], ta["x_end"]
        dx = x_end / x.size
        fig, ax = plt.subplots(figsize=(p.FIG_WIDTH, 4.8))
        consumed = 100 * np.cumsum(np.asarray(df[C["D"]], float))
        idx = np.unique(np.linspace(0, consumed.size - 1, min(consumed.size, p.PLOT_MAX_POINTS)).astype(int))
        xs, ys = np.append(0, x[idx] + dx), np.append(0, consumed[idx])      # monotone: thinning is enough
        ax.plot(xs, ys, color=p.COLOR_C)
        ax.annotate(f"{ys[-1]:.3g} %" if ys[-1] >= 1e-3 else f"{ys[-1]:.2e} %",
                    xy=(xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", va="center", color=p.COLOR_C)
        ax.set_xlabel(ta["label"])
        ax.set_ylabel("Life consumed by one can [%]")
        ax.set_xlim(0, x_end)
        ax.set_ylim(bottom=0)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4))
        return PF._save(fig, fig_dir, "Fig_06_profile_life_consumed", p)

    # =====================================================================
    # 3. Lifetime model
    # =====================================================================

    @staticmethod
    def plot_lifetime_model(fit_curves, p, fig_dir, text=None):
        """
        Datasheet lifetime curves: the points read from the datasheet (LIFETIME_POINTS, markers)
        and the fitted lifetime law (lines), one colour per hot spot, axes as in the datasheet
        (life on x, V / V_R on y).
        fit_curves: {T_HS [°C]: (V / V_R array, life [h] array)}, computed in mother_function.py.
        text: optional note (fitted constants, largest error), printed in the corner.
        """
        PF = Plotting_functions_class
        temps = sorted(fit_curves)
        cmap = plt.get_cmap("viridis")
        colors = {T: cmap(i / max(len(temps) - 1, 1)) for i, T in enumerate(temps)}
        fig, ax = plt.subplots(figsize=(p.FIG_WIDTH, 4.8))
        for T in temps:
            V, L = fit_curves[T]
            ax.plot(np.asarray(L) / 1e3, V, color=colors[T], label=f"{T:g} °C")
        for vr, d in p.LIFETIME_POINTS.items():
            for T, L in zip(d["T"], d["L"]):
                ax.plot(L / 1e3, vr, "o", color=colors.get(float(T), "black"), markersize=5,
                        markerfacecolor="none", markeredgewidth=1.2)
        ax.plot([], [], "o", color="grey", markerfacecolor="none", label="datasheet")
        ax.set_xlabel("Expected life [1000 h]")
        ax.set_ylabel("V / V_R [-]")
        ax.set_xlim(0, 200)
        V_all = [vr for vr in p.LIFETIME_POINTS] or [0.8, 1.2]
        ax.set_ylim(min(V_all) - 0.05, max(V_all) + 0.05)
        ax.legend(title="Hot spot", loc="upper left", bbox_to_anchor=(1.0, 1.0))
        if text:
            ax.annotate(text, xy=(1.0, 1.0), xycoords="axes fraction", xytext=(-4, -4), textcoords="offset points",
                        ha="right", va="top", fontsize=plt.rcParams["legend.fontsize"])
        return PF._save(fig, fig_dir, "Fig_07_lifetime_model", p)

    # =====================================================================
    # 4. Reliability
    # =====================================================================

    @staticmethod
    def plot_unreliability(groups, b_lives, p, fig_dir, samples=None):
        """
        Unreliability F(t) = 1 - exp(-n (t/eta)^beta) of one can and of the bank (n cans in
        series), over the years of repeated mission profile.
          left:  full curves, logarithmic time
          right: early failures, linear time, with the B_x points
        groups: {"Can": (eta, beta, 1), "Bank": (eta, beta, N_CANS)}; b_lives: {"Can": B_x, "Bank": B_x}.
        With samples (Monte Carlo lives of one can [years]), the empirical F, 1 - (1 - F_can)^n,
        is drawn dotted as a check of the Weibull fit.
        """
        PF = Plotting_functions_class
        x = p.B_PERCENT
        bx = f"B{x:g}"
        colors = {"Can": p.COLOR_C, "Bank": p.COLOR_BANK}
        fin = {k: g for k, g in groups.items() if np.isfinite(g[0]) and np.isfinite(g[1])}
        if not fin:
            raise ValueError("No finite Weibull parameters to plot.")
        def fmt(B):
            return f"{bx} {PF._num(B)} y" if np.isfinite(B) else f"{bx} n.a."
        labels = {k: f"{'One can' if g[2] == 1 else f'Bank, {g[2]} cans in series'}, {fmt(b_lives.get(k, np.nan))}"
                  for k, g in fin.items()}

        t99 = max(e * (-np.log(0.01) / n) ** (1 / b) for e, b, n in fin.values())
        t001 = min(e * (-np.log(1 - 1e-3) / n) ** (1 / b) for e, b, n in fin.values())
        t_log = np.logspace(np.log10(t001), np.log10(t99), 600)
        B_first = min(b_lives.get(k, np.inf) for k in fin)
        t_lin = np.linspace(0, 2.0 * B_first if np.isfinite(B_first) else t99, 600)

        fig, ax = plt.subplots(1, 2, figsize=(2 * p.FIG_WIDTH, 4.8))
        for k, (e, b, n) in fin.items():
            lw = 2.2 if n > 1 else 1.5
            ax[0].plot(t_log, 100 * (1 - np.exp(-n * (t_log / e) ** b)), color=colors.get(k, "black"),
                       linewidth=lw, label=labels[k])
            ax[1].plot(t_lin, 100 * (1 - np.exp(-n * (t_lin / e) ** b)), color=colors.get(k, "black"), linewidth=lw)
            B = b_lives.get(k, np.nan)
            if np.isfinite(B) and B <= t_lin[-1]:
                ax[1].plot(B, x, "o", color=colors.get(k, "black"), markersize=6, zorder=5)
        if samples is not None:
            lv = np.sort(np.asarray(samples, float)[np.isfinite(samples)])
            F_can = np.arange(1, lv.size + 1) / lv.size
            for k, (e, b, n) in fin.items():
                for a in ax:
                    a.plot(lv, 100 * (1 - (1 - F_can) ** n), color=colors.get(k, "black"), linestyle=":", linewidth=1.2)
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
        return PF._save(fig, fig_dir, "Fig_08_unreliability", p)

    @staticmethod
    def plot_b10_bar(b_lives, p, fig_dir):
        """
        B_x life, one bar each, the value printed on top: one can and the bank (Weibull), and the
        bank read directly from the Monte Carlo samples (check of the fit). A missing or infinite
        value is marked "n.a." at zero.
        b_lives: {"Can": B_x, "Bank": B_x, "Bank, samples": B_x} in years.
        """
        PF = Plotting_functions_class
        bx = f"B{p.B_PERCENT:g}"
        labels = {"Can": "One can", "Bank": f"Bank\n({p.N_CANS} in series)",
                  "Bank, samples": f"Bank, from\nMC samples"}
        colors = {"Can": p.COLOR_C, "Bank": p.COLOR_BANK, "Bank, samples": p.COLOR_RATED}
        keys = [k for k in labels if k in b_lives]
        vals = np.array([b_lives[k] for k in keys], float)
        ok = np.isfinite(vals)

        fig, ax = plt.subplots(figsize=(p.FIG_WIDTH, 4.8))
        xpos = np.arange(len(keys))
        bars = ax.bar(xpos, np.where(ok, vals, 0.0), width=0.6, color=[colors[k] for k in keys])
        top = np.nanmax(vals[ok]) if ok.any() else 1.0
        for b, v, good in zip(bars, vals, ok):
            ax.annotate(PF._num(v) if good else "n.a.", xy=(b.get_x() + b.get_width() / 2, v if good else 0.0),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom")
        ax.set_xticks(xpos)
        ax.set_xticklabels([labels[k] for k in keys])
        ax.set_ylabel(f"{bx} life [years]")
        ax.set_ylim(0, 1.15 * top)
        ax.grid(axis="x", visible=False)
        return PF._save(fig, fig_dir, "Fig_09_B10", p)

    @staticmethod
    def plot_mc_lives(samples, eta, beta, p, fig_dir):
        """
        Histogram of the Monte Carlo lives of one can (density) with the fitted Weibull density
        f(t) = beta/eta (t/eta)^(beta-1) exp(-(t/eta)^beta) and the B_x point.
        """
        PF = Plotting_functions_class
        lv = np.asarray(samples, float)
        lv = lv[np.isfinite(lv)]
        fig, ax = plt.subplots(figsize=(p.FIG_WIDTH, 4.8))
        ax.hist(lv, bins=50, density=True, color=p.COLOR_C, alpha=0.45, edgecolor="none", label="Monte Carlo")
        if np.isfinite(eta) and np.isfinite(beta):
            t = np.linspace(lv.min(), lv.max(), 400)
            f = beta / eta * (t / eta) ** (beta - 1) * np.exp(-(t / eta) ** beta)
            ax.plot(t, f, color="black", label=f"Weibull, beta = {beta:.3g}, eta = {PF._num(eta)} y")
            B = eta * (-np.log(1 - p.B_PERCENT / 100)) ** (1 / beta)
            ax.axvline(B, color="black", linestyle="--", linewidth=1.0)
            ax.annotate(f"B{p.B_PERCENT:g} {PF._num(B)} y", xy=(B, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(-2, -2), textcoords="offset points", ha="right", va="top",
                        fontsize=plt.rcParams["legend.fontsize"])
        ax.set_xlabel("Life of one can [years]")
        ax.set_ylabel("Probability density [1/year]")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
        return PF._save(fig, fig_dir, "Fig_10_MC_lives", p)

    @staticmethod
    def plot_miner_life(miner_life, p, fig_dir):
        """
        Life from Miner's rule with the nominal parameters (no Monte Carlo), the value on top: one can
        over the mission profile, which is also the life of the bank, as every can carries the same
        stress; and one can at the rated point (S_RATED, pf 1, T_AMB_DESIGN) for comparison. The dashed
        line is the design life LIFE_DESIGN_YEARS. Logarithmic axis when the values span more than a
        factor 20; a can without damage is marked "no damage".
        """
        PF = Plotting_functions_class
        labels = {"life": f"Mission profile\n(one can = bank of {p.N_CANS})",
                  "drift": "Mission profile,\nwith drift",
                  "rated": f"Rated point\n({p.S_RATED / 1e6:g} MVA, pf 1, {p.T_AMB_DESIGN:g} °C)"}
        colors = {"life": p.COLOR_C, "drift": p.COLOR_BANK, "rated": p.COLOR_RATED}
        if "drift" in miner_life:
            labels["life"] = "Mission profile,\nno drift"
        keys = [k for k in labels if k in miner_life]
        vals = np.array([miner_life[k] for k in keys], float)
        ok = np.isfinite(vals) & (vals > 0)
        ref = getattr(p, "LIFE_DESIGN_YEARS", np.nan)
        span = np.r_[vals[ok], ref] if np.isfinite(ref) else vals[ok]
        top, low = (span.max(), span.min()) if span.size else (1.0, 1.0)
        log = top / low > 20.0
        base = 10 ** np.floor(np.log10(low)) if log else 0.0

        fig, ax = plt.subplots(figsize=((1.0 + 0.3 * (len(keys) - 2)) * p.FIG_WIDTH, 4.8))
        xpos = np.arange(len(keys))
        bars = ax.bar(xpos, np.where(ok, vals, base), width=0.6, color=[colors[k] for k in keys])
        for b, v, good in zip(bars, vals, ok):
            ax.annotate(PF._num(v) if good else "no damage", xy=(b.get_x() + b.get_width() / 2, v if good else base),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom")
        if np.isfinite(ref):
            ax.axhline(ref, color="black", linestyle="--", linewidth=1.0, label=f"design life {ref:g} years")
            ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax.set_xticks(xpos)
        ax.set_xticklabels([labels[k] for k in keys])
        ax.set_ylabel("Life, Miner's rule [years]")
        ax.set_title(f"Lifetime model: {p.LIFETIME_MODEL}", loc="left")
        if log:
            ax.set_yscale("log")
            ax.set_ylim(base, 10 ** (np.log10(top) + 0.08 * np.log10(top / base) + 0.3))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.set_ylim(0, 1.2 * top)
        ax.grid(axis="x", visible=False)
        return PF._save(fig, fig_dir, "Fig_11_life_Miner", p)

    @staticmethod
    def plot_drift(path, p, fig_dir):
        """
        The nominal can over its life with drift, three panels on one time axis [years]:
          damage D (life consumed) with drift, and without drift (straight line to the life of the new can)
          change of every drifting parameter [%] (C is followed only, it changes no stress)
          largest hot spot over the profile, with the limit T_HS_MAX
        """
        PF = Plotting_functions_class
        t = path["time [years]"].to_numpy(float)
        D = path["D [-]"].to_numpy(float)
        L0 = float(path["Life in this state [years]"].iloc[0])
        t_end = max(t[-1], L0 if np.isfinite(L0) else t[-1])
        fig, ax = PF._stack(3, p)
        ax[0].plot(t, 100 * D, color=p.COLOR_BANK, label=f"with drift, life {PF._num(t[-1])} y")
        if np.isfinite(L0):
            ax[0].plot([0, L0], [0, 100], color=p.COLOR_C, linestyle="--", label=f"without drift, life {PF._num(L0)} y")
        ax[0].set_ylabel("Life consumed\nby one can [%]")
        ax[0].set_ylim(0, 105)
        ax[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        colors = {"ESR": p.COLOR_C, "R_TH": p.COLOR_V, "C": p.COLOR_P}
        for name, d in p.DRIFT_PARAMETERS.items():
            if d["on"]:
                ax[1].plot(t, path[f"{name} change [%]"], color=colors.get(name, "grey"),
                           label=f"{name}, {d['eol'] * 100:+g} % at end of life")
        ax[1].axhline(0, color="black", linewidth=0.6)
        ax[1].set_ylabel("Parameter\nchange [%]")
        ax[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax[2].plot(t, path["T_HS max [°C]"], color=p.COLOR_C, label="largest hot spot\nover the profile")
        PF._limit(ax[2], p.T_HS_MAX, f"limit {p.T_HS_MAX:.0f} °C", t_end)
        ax[2].set_ylabel("Hot spot [°C]")
        ax[2].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax[-1].set_xlabel("Operating time [years]")
        ax[-1].set_xlim(0, t_end)
        fig.align_ylabels(ax)
        return PF._save(fig, fig_dir, "Fig_12_drift", p)

    # =====================================================================
    # 5. All figures
    # =====================================================================

    @staticmethod
    def plot_all(df_profile, p, fig_dir, fit_curves=None, fit_text=None, groups=None, b_lives=None,
                 samples=None, miner_life=None, drift_path=None):
        """Every figure for which the inputs are given; returns the list of files written."""
        PF = Plotting_functions_class
        PF.apply_style(p)
        files = [PF.plot_profile_operating_point(df_profile, p, fig_dir),
                 PF.plot_profile_voltages(df_profile, p, fig_dir),
                 PF.plot_profile_currents(df_profile, p, fig_dir),
                 PF.plot_profile_hot_spot(df_profile, p, fig_dir),
                 PF.plot_profile_losses(df_profile, p, fig_dir),
                 PF.plot_profile_life_consumed(df_profile, p, fig_dir)]
        if fit_curves:
            files.append(PF.plot_lifetime_model(fit_curves, p, fig_dir, fit_text))
        if groups:
            files.append(PF.plot_unreliability(groups, b_lives or {}, p, fig_dir, samples))
            files.append(PF.plot_b10_bar(b_lives or {}, p, fig_dir))
            if samples is not None and "Can" in groups:
                files.append(PF.plot_mc_lives(samples, groups["Can"][0], groups["Can"][1], p, fig_dir))
        if miner_life:
            files.append(PF.plot_miner_life(miner_life, p, fig_dir))
        if drift_path is not None:
            files.append(PF.plot_drift(drift_path, p, fig_dir))
        return files
