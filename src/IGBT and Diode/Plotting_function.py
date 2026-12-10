"""
Plotting_function.py

Figures of the IGBT and diode lifetime and reliability module of PEARL. Plotting only: every
number is computed in Calculation_functions.py and handed over by mother_function.py.
Colours, sizes, font and file format come from Input_parameters.py (section 12). Style, time
axis and binning are the same as in the LCL filter and DC-link modules of PEARL.

Figures
    Fig_01_profile_operating_point   P, Q, power factor, ambient temperature
    Fig_02_profile_electrical        phase current of one module with I_C,DC; DC voltage with V_SC;
                                     modulation index with the linear limit
    Fig_03_profile_losses            loss of one IGBT and one diode; loss of the inverter
    Fig_04_profile_temperatures      T_vj of IGBT and diode (sample mean and with the 50 Hz ripple
                                     peak) with T_vj,op,max and TJ_DESIGN; heat sink and ambient
    Fig_05_profile_life_consumed     life consumed by the IGBT and the diode over one pass of the
                                     profile (Miner's rule, 50 Hz and slow cycles)
    Fig_06_one_period                current, losses and T_vj over one fundamental period
    Fig_07_output_characteristics    digitised V_CE(I_C) and V_F(I_F) points and the linear fits
    Fig_08_switching_energies        E_on, E_off, E_rec over T_vj: datasheet and estimate from the
                                     switching times
    Fig_09_thermal_impedance         Z_th(t) of the datasheet Foster models and the heat sink;
                                     |Z_th(j f)| with the grid frequency
    Fig_10_rainflow_matrices         cycle counts and damage over (T_jm, dT_j), IGBT and diode
    Fig_11_damage_by_swing           share of the damage by cycle swing, 50 Hz and slow cycles
    Fig_12_lifetime_model            cycles to failure N_f over dT_j of the selected lifetime model
    Fig_13_unreliability             unreliability of IGBT, diode, switch and inverter over the years
    Fig_14_B10                       B10 of IGBT, diode, switch, inverter, and inverter from the samples
    Fig_15_MC_lives                  histograms of the Monte Carlo lives with the Weibull fits
    Fig_16_lifetime_models           life per lifetime model (only when several models were run)
    Fig_17_life_Miner                life from Miner's rule of IGBT, diode and switch (= inverter), the switch
                                     at the rated point, and the design life; with drift, each next to its
                                     life without drift
    Fig_18_drift                     with drift only: life consumed, parameter changes and hottest T_vj over
                                     the life of the switch

Time axis of the profile figures: the unit follows the length of the profile (seconds,
minutes, hours, days, months, years). Each sample holds for SECONDS_PER_SAMPLE, so profiles
up to PLOT_MAX_POINTS samples are drawn as steps. Longer profiles are binned in a calendar
unit (minute ... year, at most PLOT_BINS bins): the line is the mean of each bin, the band of
the same colour its minimum to maximum.

Inputs (all built in mother_function.py)
    df_profile      one row per profile sample, columns named as in COL below
    device          device_constants() of Calculation_functions
    energies        {"datasheet": switching_energies(...) or None, "times": switching_energies(...) or None}
    period          {"t_ms", "i", "P_I", "P_D", "Tj_I", "Tj_D" (arrays over one period), "label"}
    zth             thermal_impedance_curves() of Calculation_functions
    rainflow        {"edges": (dT edges [K], T_jm edges [°C]),
                     "IGBT": {"counts_50Hz", "damage_50Hz", "counts_slow", "damage_slow"}, "Diode": {...}}
    lifetime_curves {"model": name, "curves": {label: (dT array [K], N_f array)}}
    groups          {"IGBT": (eta, beta, 1), "Diode": (...), "Switch": (...), "Inverter": (eta, beta, N_SWITCHES)},
                    eta in years
    b_lives         {"IGBT", "Diode", "Switch", "Inverter", "Inverter, samples": B_x in years}
    samples         {"IGBT", "Diode", "Switch": Monte Carlo lives [years]}
    model_results   {model name: {"IGBT": life [years], "Diode": life [years]}}
    miner_lives     {"model": name, "IGBT": life [years], "Diode": life [years]} of the main lifetime model,
                    optionally "rated": life of the switch at the rated point [years]
    no_drift        {"IGBT", "Diode": life without drift [years]}, only when miner_lives are lives with drift
    drift           drift_lifetime() of Calculation_functions (path, summary, lead), only with drift
"""

import logging
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # files only, no windows
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogFormatterMathtext, LogLocator, NullFormatter

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # silent font fallback


class Plotting_functions_class:

    # Column names shared with mother_function.py
    COL = {
        "P": "P [W]", "Q": "Q [var]", "S": "S [VA]", "pf": "pf [-]", "T_amb": "T_amb [°C]",
        "V_LL": "V_LL [V]", "VDC": "VDC [V]", "M": "M [-]", "I": "I per module [A]", "I_pk": "I peak [A]",
        "P_I": "P loss IGBT [W]", "P_D": "P loss diode [W]", "P_inv": "P loss inverter [W]",
        "Tj_I": "Tvj IGBT [°C]", "Tj_D": "Tvj diode [°C]", "Tj_I_max": "Tvj max IGBT [°C]",
        "Tj_D_max": "Tvj max diode [°C]", "T_hs": "T_hs [°C]",
        "D_I": "damage IGBT [-]", "D_D": "damage diode [-]",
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
    def _series(ax, ta, y, color, label, band=True, stat="mean", **kw):
        """
        One profile series on the time axis ta (profile_axis). Without binning: steps, each
        sample held for its duration. With binning: the bin statistic ("mean" or "max") as a line
        at the bin centre and, with band=True, the bin's minimum to maximum as a band of the same colour.
        """
        y = np.asarray(y, float)
        x, k = ta["x"], ta["k"]
        if k == 1:
            ax.step(np.append(x, ta["x_end"]), np.append(y, y[-1]), where="post", color=color, label=label, **kw)
            return
        mean, lo, hi = Plotting_functions_class._bins(y, k)
        w = k * (ta["x_end"] / x.size)
        xc = x[::k][:mean.size] + 0.5 * w
        if band:
            ax.fill_between(xc, lo, hi, color=color, alpha=0.2, linewidth=0)
        ax.plot(xc, hi if stat == "max" else mean, color=color, label=label, **kw)

    @staticmethod
    def _limit(ax, value, text, x_end, color="black", below=False):
        """Dashed horizontal limit line, named at its right end, above it (or below)."""
        ax.axhline(value, color=color, linestyle="--", linewidth=1.0)
        ax.annotate(text, xy=(x_end, value), xytext=(-2, -2 if below else 2), textcoords="offset points",
                    ha="right", va="top" if below else "bottom",
                    fontsize=plt.rcParams["legend.fontsize"], color=color)

    @staticmethod
    def _stack(n_panels, p, width=None, sharex=True):
        width = p.FIG_WIDTH if width is None else width
        fig, axes = plt.subplots(n_panels, 1, figsize=(width, 0.8 + p.FIG_PANEL_H * n_panels),
                                 sharex=sharex, squeeze=False)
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
    def _num_wide(v):
        """Number for labels over many decades: as _num below 1e5, a x 10^n above (3.19 x 10^11)."""
        if not np.isfinite(v):
            return "n.a."
        if abs(v) < 1e5:
            return Plotting_functions_class._num(v)
        e = int(np.floor(np.log10(abs(v))))
        return rf"$\mathregular{{{v / 10 ** e:.3g} \times 10^{{{e}}}}}$"

    @staticmethod
    def _power_scale(p):
        """Unit prefix of the power axis from the rated power."""
        return (1e6, "M") if p.S_RATED >= 1e6 else (1e3, "k") if p.S_RATED >= 1e3 else (1.0, "")

    @staticmethod
    def _t_colors(temps):
        """One viridis colour per datasheet temperature."""
        cmap = plt.get_cmap("viridis")
        temps = sorted(temps)
        return {float(T): cmap(0.85 * i / max(len(temps) - 1, 1)) for i, T in enumerate(temps)}

    @staticmethod
    def _dev_colors(p):
        return {"IGBT": p.COLOR_IGBT, "Diode": p.COLOR_DIODE, "Switch": p.COLOR_SWITCH,
                "Inverter": p.COLOR_SWITCH, "Heat sink": p.COLOR_HS}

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
    def plot_profile_electrical(df, p, fig_dir):
        """
        rms phase current of one module with the rated current and the continuous rating I_C,DC;
        DC-link voltage with the short-circuit test voltage V_SC; modulation index with the
        linear limit of the modulation.
        """
        PF, C = Plotting_functions_class, Plotting_functions_class.COL
        ta = PF.profile_axis(len(df), p)
        fig, ax = PF._stack(3, p)
        PF._series(ax[0], ta, df[C["I"]], p.COLOR_S, None)
        PF._limit(ax[0], p.I_RATED_RMS / p.N_PARALLEL, f"rated {p.I_RATED_RMS / p.N_PARALLEL:,.0f} A", ta["x_end"],
                  color=p.COLOR_RATED, below=True)
        PF._limit(ax[0], p.IC_DC, f"I_C,DC {p.IC_DC:,.0f} A", ta["x_end"])
        ax[0].set_ylim(bottom=0)
        ax[0].set_ylabel("Phase current of\none module [A]")
        PF._series(ax[1], ta, df[C["VDC"]], getattr(p, "COLOR_V", "#009E73"), None)
        PF._limit(ax[1], p.V_SC, f"V_SC {p.V_SC:.0f} V", ta["x_end"])
        ax[1].set_ylabel("DC-link\nvoltage [V]")
        PF._series(ax[2], ta, df[C["M"]], p.COLOR_S, None)
        M_max = p.M_MAX[p.MODULATION]
        PF._limit(ax[2], M_max, f"linear limit {M_max:.3g} ({p.MODULATION})", ta["x_end"])
        ax[2].set_ylabel("Modulation\nindex [-]")
        PF._finish_profile(fig, ax, ta)
        return PF._save(fig, fig_dir, "Fig_02_profile_electrical", p)

    @staticmethod
    def plot_profile_losses(df, p, fig_dir):
        """Loss of one IGBT and one diode (conduction and switching); loss of the whole inverter."""
        PF, C = Plotting_functions_class, Plotting_functions_class.COL
        ta = PF.profile_axis(len(df), p)
        fig, ax = PF._stack(2, p)
        PF._series(ax[0], ta, df[C["P_I"]], p.COLOR_IGBT, "IGBT")
        PF._series(ax[0], ta, df[C["P_D"]], p.COLOR_DIODE, "diode")
        ax[0].set_ylabel("Loss of one\ndevice [W]")
        ax[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        PF._series(ax[1], ta, np.asarray(df[C["P_inv"]], float) / 1e3, p.COLOR_SWITCH, None)
        ax[1].set_ylabel("Loss of the\ninverter [kW]")
        for a in ax:
            a.set_ylim(bottom=0)
        PF._finish_profile(fig, ax, ta)
        return PF._save(fig, fig_dir, "Fig_03_profile_losses", p)

    @staticmethod
    def plot_profile_temperatures(df, p, fig_dir):
        """
        Top: sample-mean junction temperature of the IGBT and the diode (solid) and the junction
        temperature at the peak of the 50 Hz ripple (dotted, bin maximum when binned), with
        T_vj,op,max and the design temperature TJ_DESIGN.
        Bottom: heat sink and ambient.
        """
        PF, C = Plotting_functions_class, Plotting_functions_class.COL
        ta = PF.profile_axis(len(df), p)
        fig, ax = PF._stack(2, p)
        for key, kmax, col, name in (("Tj_I", "Tj_I_max", p.COLOR_IGBT, "IGBT"),
                                     ("Tj_D", "Tj_D_max", p.COLOR_DIODE, "diode")):
            PF._series(ax[0], ta, df[C[key]], col, name)
            PF._series(ax[0], ta, df[C[kmax]], col, f"{name}, ripple peak", band=False, stat="max",
                       linestyle=":", linewidth=1.2)
        PF._limit(ax[0], p.TVJ_OP_MAX, f"T_vj,op,max {p.TVJ_OP_MAX:.0f} °C", ta["x_end"])
        if getattr(p, "HEAT_SINK_SIZING", "tj") == "tj":
            PF._limit(ax[0], p.TJ_DESIGN, f"design {p.TJ_DESIGN:.0f} °C", ta["x_end"], color=p.COLOR_RATED, below=True)
        ax[0].set_ylabel("Junction\ntemperature [°C]")
        ax[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        PF._series(ax[1], ta, df[C["T_hs"]], p.COLOR_HS, "heat sink")
        PF._series(ax[1], ta, df[C["T_amb"]], p.COLOR_AMB, "ambient", linestyle=":")
        if np.nanmax(df[C["T_hs"]]) > p.T_BP_MAX - 20.0:
            PF._limit(ax[1], p.T_BP_MAX, f"T_BP,max {p.T_BP_MAX:.0f} °C", ta["x_end"])
        ax[1].set_ylabel("Temperature [°C]")
        ax[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        PF._finish_profile(fig, ax, ta)
        return PF._save(fig, fig_dir, "Fig_04_profile_temperatures", p)

    @staticmethod
    def plot_profile_life_consumed(df, p, fig_dir):
        """
        Life consumed over one pass of the profile, cumulative Miner damage in %, IGBT (top) and
        diode (bottom), each on its own scale. The damage of a slow cycle is booked at its end.
        """
        PF, C = Plotting_functions_class, Plotting_functions_class.COL
        ta = PF.profile_axis(len(df), p)
        x, x_end = ta["x"], ta["x_end"]
        dx = x_end / x.size
        fig, ax = PF._stack(2, p)
        for a, key, col, name in ((ax[0], "D_I", p.COLOR_IGBT, "IGBT"), (ax[1], "D_D", p.COLOR_DIODE, "diode")):
            consumed = 100 * np.cumsum(np.asarray(df[C[key]], float))
            idx = np.unique(np.linspace(0, consumed.size - 1, min(consumed.size, p.PLOT_MAX_POINTS)).astype(int))
            xs, ys = np.append(0, x[idx] + dx), np.append(0, consumed[idx])   # monotone: thinning is enough
            a.plot(xs, ys, color=col)
            a.annotate(f"{ys[-1]:.3g} %" if ys[-1] >= 1e-3 else f"{ys[-1]:.2e} %",
                       xy=(xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", va="center", color=col)
            a.set_ylabel(f"Life consumed,\n{name} [%]")
            a.set_ylim(bottom=0)
            a.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4))
        ax[-1].set_xlabel(ta["label"])
        ax[-1].set_xlim(0, x_end)
        fig.align_ylabels(ax)
        return PF._save(fig, fig_dir, "Fig_05_profile_life_consumed", p)

    # =====================================================================
    # 3. One operating point and device data
    # =====================================================================

    @staticmethod
    def plot_one_period(period, p, fig_dir):
        """
        Phase current, losses (switching-period averages) and junction temperature (sample mean
        plus the 50 Hz ripple) over one fundamental period of one operating point.
        """
        PF = Plotting_functions_class
        t = np.asarray(period["t_ms"], float)
        T_end = 1e3 / p.F_GRID
        def closed(y):
            return np.append(t, T_end), np.append(y, np.asarray(y)[0])
        fig, ax = PF._stack(3, p)
        ax[0].plot(*closed(period["i"]), color=p.COLOR_S)
        ax[0].axhline(0, color="black", linewidth=0.6)
        ax[0].set_ylabel("Phase current\n[A]")
        ax[1].plot(*closed(period["P_I"]), color=p.COLOR_IGBT, label="IGBT")
        ax[1].plot(*closed(period["P_D"]), color=p.COLOR_DIODE, label="diode")
        ax[1].set_ylim(bottom=0)
        ax[1].set_ylabel("Loss [W]")
        ax[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        for key, col, name in (("Tj_I", p.COLOR_IGBT, "IGBT"), ("Tj_D", p.COLOR_DIODE, "diode")):
            y = np.asarray(period[key], float)
            ax[2].plot(*closed(y), color=col, label=f"{name}, dT_j {np.ptp(y):.1f} K")
        ax[2].set_ylabel("Junction\ntemperature [°C]")
        ax[2].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax[-1].set_xlabel("Time in one period [ms]")
        ax[-1].set_xlim(0, T_end)
        if period.get("label"):
            ax[0].set_title(period["label"], loc="left")
        fig.align_ylabels(ax)
        return PF._save(fig, fig_dir, "Fig_06_one_period", p)

    @staticmethod
    def plot_output_characteristics(device, p, fig_dir):
        """
        Output characteristic of the IGBT (I_C over V_CE) and forward characteristic of the diode
        (I_F over V_F), axes as in the datasheet: digitised points (markers) and the linear on-state
        fit V = V_0 + r i (lines), one colour per junction temperature.
        """
        PF = Plotting_functions_class
        colors = PF._t_colors(device["T"])
        fig, ax = plt.subplots(1, 2, figsize=(2 * p.FIG_WIDTH, 4.8))
        for a, pts, V0, r, err, title in (
                (ax[0], p.VCE_POINTS, device["V0_I"], device["r_I"], device["fit_error_I_V"], "IGBT"),
                (ax[1], p.VF_POINTS, device["V0_D"], device["r_D"], device["fit_error_D_V"], "Diode")):
            I_top = 1.1 * max(np.max(pts[float(T)]["I"]) for T in device["T"])
            i = np.linspace(0, I_top, 100)
            for k, T in enumerate(device["T"]):
                col = colors[float(T)]
                a.plot(V0[k] + r[k] * i, i, color=col,
                       label=f"{T:g} °C: {V0[k]:.3g} V + {1e3 * r[k]:.3g} mΩ i")
                a.plot(pts[float(T)]["V"], pts[float(T)]["I"], "o", color=col, markersize=5,
                       markerfacecolor="none", markeredgewidth=1.2)
            a.plot([], [], "o", color="grey", markerfacecolor="none", label=f"datasheet (fit error ≤ {1e3 * err:.0f} mV)")
            a.set_xlim(left=0)
            a.set_ylim(0, I_top)
            a.set_title(title, loc="left")
            a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)
        ax[0].set_xlabel("V_CE [V]")
        ax[0].set_ylabel("I_C [A]")
        ax[1].set_xlabel("V_F [V]")
        ax[1].set_ylabel("I_F [A]")
        return PF._save(fig, fig_dir, "Fig_07_output_characteristics", p)

    @staticmethod
    def plot_switching_energies(energies, p, fig_dir):
        """
        Switching energies per pulse at I_REF and V_REF over the junction temperature: datasheet
        values (solid, filled markers) and the estimate from the switching times (dashed, open
        markers), E = K 1/2 V I t for E_on and E_off, E_rec = K Q_rr V.
        """
        PF = Plotting_functions_class
        T = np.asarray(p.T_DATA, float)
        cols = {"E_on": p.COLOR_IGBT, "E_off": "#56B4E9", "E_rec": p.COLOR_DIODE}
        names = {"E_on": "E_on", "E_off": "E_off", "E_rec": "E_rec (diode)"}
        fig, ax = plt.subplots(figsize=(p.FIG_WIDTH, 4.8))
        for src, ls, fill in (("datasheet", "-", True), ("times", "--", False)):
            e = energies.get(src)
            if e is None:
                continue
            for k in ("E_on", "E_off", "E_rec"):
                ax.plot(T, 1e3 * np.asarray(e[k]), ls, marker="o", color=cols[k], markersize=6,
                        markerfacecolor=cols[k] if fill else "none", markeredgewidth=1.2,
                        label=names[k] if src == "datasheet" or energies.get("datasheet") is None else None)
        if energies.get("datasheet") is not None and energies.get("times") is not None:
            ax.plot([], [], "-", color="grey", label="datasheet")
            ax.plot([], [], "--", color="grey", label="from switching times")
        ax.set_xlabel("Junction temperature [°C]")
        ax.set_ylabel(f"Energy per pulse [mJ]\nat {p.I_REF:,.0f} A, {p.V_REF:.0f} V")
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        return PF._save(fig, fig_dir, "Fig_08_switching_energies", p)

    @staticmethod
    def plot_thermal_impedance(zth, p, fig_dir):
        """
        Left: step response Z_th(t) of the datasheet Foster models (junction to heat sink) and of
        the heat sink to ambient, logarithmic time as in the datasheet.
        Right: |Z_th(j f)| of the network from the device loss to its junction, and to the heat
        sink, with the grid frequency; the shaded band holds the frequencies the mission profile
        can carry (below 1 / (2 SECONDS_PER_SAMPLE)).
        """
        PF = Plotting_functions_class
        cols = PF._dev_colors(p)
        fig, ax = plt.subplots(1, 2, figsize=(2 * p.FIG_WIDTH, 4.8))
        for name, z in zth["Zt"].items():
            ax[0].loglog(zth["t"], 1e3 * np.asarray(z), color=cols.get(name, "black"), label=name)
        ax[0].set_xlabel("Time [s]")
        ax[0].set_ylabel("Z_th [K/kW]")
        ax[0].set_title("Step response", loc="left")
        ax[0].legend(loc="lower right")
        for name, z in zth["Zf"].items():
            ax[1].loglog(zth["f"], 1e3 * np.abs(z), color=cols.get(name, "black"), label=name)
        ax[1].axvline(p.F_GRID, color="black", linestyle="--", linewidth=1.0)
        ax[1].annotate(f"{p.F_GRID:g} Hz", xy=(p.F_GRID, 1.0), xycoords=("data", "axes fraction"),
                       xytext=(3, -3), textcoords="offset points", ha="left", va="top",
                       fontsize=plt.rcParams["legend.fontsize"])
        ax[1].axvspan(zth["f"][0], 0.5 / p.SECONDS_PER_SAMPLE, color=p.COLOR_RATED, alpha=0.15, linewidth=0)
        ax[1].annotate("mission profile", xy=(0.0, 0.0), xycoords="axes fraction", xytext=(4, 4),
                       textcoords="offset points", ha="left", va="bottom",
                       fontsize=plt.rcParams["legend.fontsize"])
        ax[1].set_xlim(zth["f"][0], zth["f"][-1])
        ax[1].set_xlabel("Frequency [Hz]")
        ax[1].set_ylabel("|Z_th| [K/kW]")
        ax[1].set_title("Frequency response", loc="left")
        ax[1].legend(loc="center left")
        for a in ax:
            a.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        return PF._save(fig, fig_dir, "Fig_09_thermal_impedance", p)

    # =====================================================================
    # 4. Cycles and lifetime model
    # =====================================================================

    @staticmethod
    def plot_rainflow_matrices(rainflow, p, fig_dir):
        """
        Cycle counts (left) and damage (right) over cycle mid temperature T_jm and swing dT_j for
        one pass of the profile, 50 Hz and slow cycles together, IGBT (top) and diode (bottom).
        Logarithmic colour scale over six decades.
        """
        PF = Plotting_functions_class
        ex, ey = rainflow["edges"]
        fig, ax = plt.subplots(2, 2, figsize=(2 * p.FIG_WIDTH, 2 * 4.2))
        for r, dev in enumerate(("IGBT", "Diode")):
            M = rainflow[dev]
            for c, (key, lab) in enumerate((("counts", "Cycles"), ("damage", "Damage"))):
                Z = np.asarray(M[f"{key}_50Hz"], float) + np.asarray(M[f"{key}_slow"], float)
                Z = np.where(Z > 0, Z, np.nan)
                a = ax[r, c]
                a.set_title(f"{dev}: {lab.lower()}", loc="left")
                if np.all(np.isnan(Z)):
                    a.text(0.5, 0.5, "none", transform=a.transAxes, ha="center")
                    continue
                zmax = np.nanmax(Z)
                im = a.pcolormesh(ey, ex, Z, norm=LogNorm(vmin=zmax * 1e-6, vmax=zmax), shading="flat",
                                  cmap="viridis")
                nz = np.argwhere(np.isfinite(Z))
                a.set_ylim(0, ex[min(nz[:, 0].max() + 3, ex.size - 1)])
                a.set_xlim(ey[max(nz[:, 1].min() - 2, 0)], ey[min(nz[:, 1].max() + 3, ey.size - 1)])
                fig.colorbar(im, ax=a, label=lab)
                a.grid(False)
        for a in ax[-1]:
            a.set_xlabel("Cycle mid temperature T_jm [°C]")
        for a in ax[:, 0]:
            a.set_ylabel("Cycle swing dT_j [K]")
        fig.tight_layout()
        return PF._save(fig, fig_dir, "Fig_10_rainflow_matrices", p)

    @staticmethod
    def plot_damage_by_swing(rainflow, p, fig_dir, step_K=2.0):
        """
        Share of each device's damage by cycle swing (bins of about step_K kelvin), 50 Hz cycles
        (solid) and slow mission-profile cycles (dashed).
        """
        PF = Plotting_functions_class
        e = np.asarray(rainflow["edges"][0], float)
        g = max(1, int(round(step_K / (e[1] - e[0]))))
        n = (e.size - 1) // g
        centres = 0.5 * (e[0:n * g:g] + e[g:n * g + 1:g])
        fig, ax = plt.subplots(figsize=(p.FIG_WIDTH, 4.8))
        top = 0.0
        for dev, col in (("IGBT", p.COLOR_IGBT), ("Diode", p.COLOR_DIODE)):
            M = rainflow[dev]
            fast = np.asarray(M["damage_50Hz"], float).sum(axis=1)[:n * g].reshape(n, g).sum(axis=1)
            slow = np.asarray(M["damage_slow"], float).sum(axis=1)[:n * g].reshape(n, g).sum(axis=1)
            tot = fast.sum() + slow.sum()
            if tot <= 0:
                continue
            ax.step(centres, 100 * fast / tot, where="mid", color=col,
                    label=f"{dev}, 50 Hz ({100 * fast.sum() / tot:.0f} %)")
            ax.step(centres, 100 * slow / tot, where="mid", color=col, linestyle="--",
                    label=f"{dev}, slow ({100 * slow.sum() / tot:.0f} %)")
            nz = np.flatnonzero((fast + slow) > 1e-4 * tot)
            if nz.size:
                top = max(top, e[min((nz[-1] + 2) * g, e.size - 1)])
        ax.set_xlim(0, top if top > 0 else None)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Cycle swing dT_j [K]")
        ax.set_ylabel(f"Share of the damage [%]\nper {g * (e[1] - e[0]):g} K")
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        return PF._save(fig, fig_dir, "Fig_11_damage_by_swing", p)

    @staticmethod
    def plot_lifetime_model(lifetime_curves, p, fig_dir):
        """
        Cycles to failure N_f over the swing dT_j of the selected lifetime model, one line per
        condition (mid temperature, heating time, device), logarithmic axes.
        """
        PF = Plotting_functions_class
        curves = lifetime_curves["curves"]
        cmap = plt.get_cmap("viridis")
        fig, ax = plt.subplots(figsize=(p.FIG_WIDTH, 4.8))
        for k, (lab, (dT, Nf)) in enumerate(curves.items()):
            ls = "--" if "diode" in lab.lower() else "-"
            Nf = np.where((np.asarray(Nf) > 1) & (np.asarray(Nf) < 1e12), Nf, np.nan)
            ax.loglog(dT, Nf, ls, color=cmap(0.85 * k / max(len(curves) - 1, 1)), label=lab)
        ax.set_xlabel("Cycle swing dT_j [K]")
        ax.set_ylabel("Cycles to failure N_f [-]")
        ax.set_title(f"Lifetime model: {lifetime_curves['model']}", loc="left")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        return PF._save(fig, fig_dir, "Fig_12_lifetime_model", p)

    # =====================================================================
    # 5. Reliability
    # =====================================================================

    @staticmethod
    def plot_unreliability(groups, b_lives, p, fig_dir, samples=None):
        """
        Unreliability F(t) = 1 - exp(-n (t/eta)^beta) of the IGBT, the diode, the switch (IGBT and
        diode in series) and the inverter (N_SWITCHES switches in series), over the years of
        repeated mission profile.
          left:  full curves, logarithmic time
          right: early failures, linear time, with the B_x points
        With samples (Monte Carlo lives), the empirical F is drawn dotted as a check of the fit;
        the inverter uses the switch samples, 1 - (1 - F_switch)^n.
        """
        PF = Plotting_functions_class
        x = p.B_PERCENT
        bx = f"B{x:g}"
        colors = PF._dev_colors(p)
        names = {"IGBT": "IGBT", "Diode": "Diode", "Switch": "Switch (IGBT + diode)"}
        fin = {k: g for k, g in groups.items() if np.isfinite(g[0]) and np.isfinite(g[1])}
        if not fin:
            raise ValueError("No finite Weibull parameters to plot.")
        def fmt(B):
            return f"{bx} {PF._num(B)} y" if np.isfinite(B) else f"{bx} n.a."
        labels = {k: f"{names.get(k, f'Inverter, {g[2]} switches in series')}, {fmt(b_lives.get(k, np.nan))}"
                  for k, g in fin.items()}
        styles = {"IGBT": dict(linewidth=1.5), "Diode": dict(linewidth=1.5),
                  "Switch": dict(linewidth=1.5, linestyle="-."), "Inverter": dict(linewidth=2.2)}

        t99 = max(e * (-np.log(0.01) / n) ** (1 / b) for e, b, n in fin.values())
        t001 = min(e * (-np.log(1 - 1e-3) / n) ** (1 / b) for e, b, n in fin.values())
        t_log = np.logspace(np.log10(t001), np.log10(t99), 600)
        B_first = min(b_lives.get(k, np.inf) for k in fin)
        t_lin = np.linspace(0, 2.0 * B_first if np.isfinite(B_first) else t99, 600)

        fig, ax = plt.subplots(1, 2, figsize=(2 * p.FIG_WIDTH, 4.8))
        for k, (e, b, n) in fin.items():
            st = styles.get(k, {})
            ax[0].plot(t_log, 100 * (1 - np.exp(-n * (t_log / e) ** b)), color=colors.get(k, "black"),
                       label=labels[k], **st)
            ax[1].plot(t_lin, 100 * (1 - np.exp(-n * (t_lin / e) ** b)), color=colors.get(k, "black"), **st)
            B = b_lives.get(k, np.nan)
            if np.isfinite(B) and B <= t_lin[-1]:
                ax[1].plot(B, x, "o", color=colors.get(k, "black"), markersize=6, zorder=5)
        if samples:
            drew = False
            for k, (e, b, n) in fin.items():
                s = samples.get("Switch" if k == "Inverter" else k)
                if s is None:
                    continue
                lv = np.sort(np.asarray(s, float))
                F = np.arange(1, lv.size + 1) / lv.size
                ok = np.isfinite(lv)
                for a in ax:
                    a.plot(lv[ok], 100 * (1 - (1 - F[ok]) ** n), color=colors.get(k, "black"), linestyle=":",
                           linewidth=1.2)
                drew = True
            if drew:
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
        return PF._save(fig, fig_dir, "Fig_13_unreliability", p)

    @staticmethod
    def plot_b10_bar(b_lives, p, fig_dir):
        """
        B_x life, one bar each, the value printed on top: IGBT, diode, switch, inverter (Weibull),
        and the inverter read directly from the Monte Carlo samples (check of the fit). A missing or
        infinite value is marked "n.a." at zero.
        """
        PF = Plotting_functions_class
        bx = f"B{p.B_PERCENT:g}"
        labels = {"IGBT": "IGBT", "Diode": "Diode", "Switch": "Switch\n(IGBT + diode)",
                  "Inverter": f"Inverter\n({p.N_SWITCHES} switches)", "Inverter, samples": "Inverter, from\nMC samples"}
        colors = {"IGBT": p.COLOR_IGBT, "Diode": p.COLOR_DIODE, "Switch": p.COLOR_SWITCH,
                  "Inverter": p.COLOR_SWITCH, "Inverter, samples": p.COLOR_RATED}
        keys = [k for k in labels if k in b_lives]
        vals = np.array([b_lives[k] for k in keys], float)
        ok = np.isfinite(vals)

        fig, ax = plt.subplots(figsize=(1.4 * p.FIG_WIDTH, 4.8))
        xpos = np.arange(len(keys))
        bars = ax.bar(xpos, np.where(ok, vals, 0.0), width=0.6, color=[colors[k] for k in keys])
        top = np.nanmax(vals[ok]) if ok.any() else 1.0
        low = np.nanmin(vals[ok]) if ok.any() else 1.0
        log = ok.any() and top / low > 20.0
        base = 10 ** np.floor(np.log10(low)) if log else 0.0
        for b, v, good in zip(bars, vals, ok):
            ax.annotate(PF._num(v) if good else "n.a.", xy=(b.get_x() + b.get_width() / 2, v if good else base),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom")
        ax.set_xticks(xpos)
        ax.set_xticklabels([labels[k] for k in keys])
        ax.set_ylabel(f"{bx} life [years]")
        if log:
            ax.set_yscale("log")
            ax.set_ylim(base, 3.0 * top)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        else:
            ax.set_ylim(0, 1.15 * top)
        ax.grid(axis="x", visible=False)
        return PF._save(fig, fig_dir, "Fig_14_B10", p)

    @staticmethod
    def plot_miner_life(miner_lives, p, fig_dir, no_drift=None):
        """
        Life from Miner's rule (no Monte Carlo), one bar each, the value on top: IGBT, diode, and the switch,
        which fails with the shorter-lived of the two. Every one of the N_SWITCHES switches carries the same
        stress, so the inverter life equals the switch life. With "rated" in miner_lives, the switch of the
        new device at the rated point (S_RATED, pf 1, T_AMB_DESIGN) is added; the dashed line is the design
        life LIFE_DESIGN_YEARS. With no_drift, miner_lives are the lives with drift and each is drawn next to
        its life without drift (light bar).
        Logarithmic axis when the values span more than a factor 20. A device without damage is marked
        "no damage" at the bottom of the axis.
        """
        PF = Plotting_functions_class
        life = {"IGBT": miner_lives["IGBT"], "Diode": miner_lives["Diode"]}
        life["Switch"] = min(life["IGBT"], life["Diode"])
        life0 = {}
        if no_drift:
            life0 = {"IGBT": no_drift["IGBT"], "Diode": no_drift["Diode"]}
            life0["Switch"] = min(life0["IGBT"], life0["Diode"])
        labels = {"IGBT": "IGBT", "Diode": "Diode",
                  "Switch": f"Switch = inverter\n({p.N_SWITCHES} switches)"}
        colors = {"IGBT": p.COLOR_IGBT, "Diode": p.COLOR_DIODE, "Switch": p.COLOR_SWITCH}
        if "rated" in miner_lives:
            life["Rated"] = miner_lives["rated"]
            labels["Rated"] = f"Switch at the\nrated point ({p.T_AMB_DESIGN:g} °C)" + (", new" if no_drift else "")
            colors["Rated"] = p.COLOR_RATED
        keys = list(labels)
        vals = np.array([life[k] for k in keys], float)
        vals0 = np.array([life0.get(k, np.nan) for k in keys], float)
        ok = np.isfinite(vals) & (vals > 0)
        ok0 = np.isfinite(vals0) & (vals0 > 0)
        span = np.r_[vals[ok], vals0[ok0]]
        top, low = (span.max(), span.min()) if span.size else (1.0, 1.0)
        log = span.size > 0 and top / low > 20.0
        base = 10 ** np.floor(np.log10(low)) if log else 0.0

        fig, ax = plt.subplots(figsize=((1.2 + 0.3 * (len(keys) - 3)) * p.FIG_WIDTH * (1.2 if no_drift else 1.0), 4.8))
        xpos = np.arange(len(keys))
        small = plt.rcParams["legend.fontsize"] - 2 if no_drift else None
        w = 0.38 if no_drift else 0.6
        for i, k in enumerate(keys):
            pairs = ((xpos[i] - w / 2, vals0[i], ok0[i], 0.35), (xpos[i] + w / 2, vals[i], ok[i], 1.0)) \
                if (no_drift and k in life0) else ((xpos[i], vals[i], ok[i], 1.0),)
            for x, v, good, alpha in pairs:
                ax.bar(x, v if good else base, width=w, color=colors[k], alpha=alpha)
                ax.annotate(PF._num_wide(v) if good else "no damage", xy=(x, v if good else base),
                            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=small)
        ref = getattr(p, "LIFE_DESIGN_YEARS", np.nan)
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
        ax.set_title(f"Lifetime model: {miner_lives.get('model', p.LIFETIME_MODEL)}", loc="left")
        if log:
            ax.set_yscale("log")
            ax.set_ylim(base, 10 ** (np.log10(top) + 0.08 * np.log10(top / base) + 0.3))
            if np.log10(top / base) > 3:
                ax.yaxis.set_major_formatter(LogFormatterMathtext())
            else:
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.set_ylim(0, 1.15 * top)
        ax.grid(axis="x", visible=False)
        return PF._save(fig, fig_dir, "Fig_17_life_Miner", p)

    @staticmethod
    def plot_drift(drift, p, fig_dir):
        """
        The switch over its life with parameter drift, three panels on one time axis [years]:
          life consumed by the IGBT and the diode with drift (solid) and without drift (dashed)
          change of every drifting parameter [%], along the drift state of the switch
          hottest junction of the IGBT and the diode over the profile (mean + 50 Hz ripple), with T_vj,op,max
        The device named in drift["lead"] sets the drift state; the other device follows its path in time.
        """
        PF = Plotting_functions_class
        path, sm = drift["path"], drift["summary"]
        t = path["time [years]"].to_numpy(float)
        L0 = {d: sm[d]["Life, no drift [years]"] for d in ("IGBT", "Diode")}
        t_end = max([t[-1]] + [v for v in L0.values() if np.isfinite(v) and v < 5 * t[-1]])
        cols = {"IGBT": p.COLOR_IGBT, "Diode": p.COLOR_DIODE}
        fig, ax = PF._stack(3, p)
        for d in ("IGBT", "Diode"):
            ax[0].plot(t, 100 * path[f"damage {d} [-]"], color=cols[d],
                       label=f"{d}, life {PF._num_wide(L0[d])} -> {PF._num_wide(sm[d]['Life, with drift [years]'])} y")
            if np.isfinite(L0[d]) and L0[d] > 0:
                tt = np.array([0.0, min(L0[d], t_end)])
                ax[0].plot(tt, 100 * tt / L0[d], color=cols[d], linestyle="--", linewidth=1.0)
        ax[0].plot([], [], color="grey", linestyle="--", linewidth=1.0, label="no drift")
        ax[0].set_ylabel("Life consumed [%]")
        ax[0].set_ylim(0, 105)
        ax[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        pcol = {"V_CE": p.COLOR_IGBT, "V_F": p.COLOR_DIODE, "R_TH": p.COLOR_HS}
        styles = {"V_CE": "-", "V_F": ":", "R_TH": "--"}
        for name, d in p.DRIFT_PARAMETERS.items():
            if d["on"]:
                ax[1].plot(t, path[f"{name} change [%]"], color=pcol.get(name, "grey"), linestyle=styles.get(name, "-"),
                           label=f"{name}, {d['eol'] * 100:+g} % at end of life")
        ax[1].axhline(0, color="black", linewidth=0.6)
        ax[1].set_ylabel("Parameter\nchange [%]")
        ax[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        for d in ("IGBT", "Diode"):
            ax[2].plot(t, path[f"T_vj max {d} [°C]"], color=cols[d], label=d)
        PF._limit(ax[2], p.TVJ_OP_MAX, f"T_vj,op,max {p.TVJ_OP_MAX:.0f} °C", t_end)
        ax[2].set_ylabel("Hottest junction\n[°C]")
        ax[2].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax[2].margins(y=0.15)
        ax[0].set_title(f"Drift state set by the {drift['lead']}", loc="left")
        ax[-1].set_xlabel("Operating time [years]")
        ax[-1].set_xlim(0, t_end)
        fig.align_ylabels(ax)
        return PF._save(fig, fig_dir, "Fig_18_drift", p)

    @staticmethod
    def plot_mc_lives(samples, groups, p, fig_dir):
        """
        Histograms of the Monte Carlo lives (density), one panel each for the IGBT, the diode and
        the switch, with the fitted Weibull density f(t) = beta/eta (t/eta)^(beta-1) exp(-(t/eta)^beta)
        and the B_x point. Each axis ends at the 99.5th percentile of its samples.
        """
        PF = Plotting_functions_class
        cols = PF._dev_colors(p)
        keys = [k for k in ("IGBT", "Diode", "Switch") if k in samples and np.isfinite(samples[k]).any()]
        if not keys:
            raise ValueError("No finite Monte Carlo lives to plot.")
        fig, ax = PF._stack(len(keys), p, sharex=False)
        for a, k in zip(ax, keys):
            lv = np.asarray(samples[k], float)
            lv = lv[np.isfinite(lv)]
            hi = np.percentile(lv, 99.5)
            a.hist(lv, bins=50, range=(0, hi), density=True, color=cols[k], alpha=0.45, edgecolor="none")
            a.set_xlim(0, hi)
            eta, beta = groups.get(k, (np.nan, np.nan, 1))[:2]
            if np.isfinite(eta) and np.isfinite(beta):
                t = np.linspace(hi / 400, hi, 400)
                f = beta / eta * (t / eta) ** (beta - 1) * np.exp(-(t / eta) ** beta)
                a.plot(t, f, color="black", linewidth=1.2)
                B = eta * (-np.log(1 - p.B_PERCENT / 100)) ** (1 / beta)
                a.axvline(B, color="black", linestyle="--", linewidth=1.0)
                a.annotate(f"B{p.B_PERCENT:g} {PF._num(B)} y\nbeta {beta:.3g}, eta {PF._num(eta)} y",
                           xy=(1.0, 1.0), xycoords="axes fraction", xytext=(-2, -2), textcoords="offset points",
                           ha="right", va="top", fontsize=plt.rcParams["legend.fontsize"])
            a.set_ylabel(f"{k}\ndensity [1/year]")
        ax[-1].set_xlabel("Life [years] (axes up to the 99.5th percentile)")
        fig.align_ylabels(ax)
        fig.tight_layout()
        return PF._save(fig, fig_dir, "Fig_15_MC_lives", p)

    @staticmethod
    def plot_lifetime_models(model_results, p, fig_dir):
        """Miner life of the IGBT and the diode per lifetime model (only when several were run), logarithmic axis."""
        PF = Plotting_functions_class
        names = list(model_results)
        y = np.arange(len(names))
        fig, ax = plt.subplots(1, 2, figsize=(2 * p.FIG_WIDTH, 0.7 * len(names) + 2.0), sharey=True)
        for a, dev, col in ((ax[0], "IGBT", p.COLOR_IGBT), (ax[1], "Diode", p.COLOR_DIODE)):
            life = np.array([model_results[n][dev] for n in names], float)
            ok = np.isfinite(life) & (life > 0)
            a.plot(life[ok], y[ok], "o", color=col, markersize=9)
            a.set_xscale("log")
            if ok.any():
                a.set_xlim(10 ** np.floor(np.log10(life[ok].min())), 10 ** np.ceil(np.log10(life[ok].max()) + 0.3))
            for yi, v, g in zip(y, life, ok):
                a.annotate(f"{PF._num(v)} y" if g else "n.a.", xy=(v if g else a.get_xlim()[0], yi), xytext=(8, 0),
                           textcoords="offset points", va="center", fontsize=plt.rcParams["legend.fontsize"])
            a.set_xlabel("Life [years]")
            a.set_title(dev, loc="left")
            a.grid(True, which="both", alpha=0.3)
            a.grid(axis="y", visible=False)
        ax[0].set_yticks(y)
        ax[0].set_yticklabels(names)
        ax[0].invert_yaxis()
        return PF._save(fig, fig_dir, "Fig_16_lifetime_models", p)

    # =====================================================================
    # 6. All figures
    # =====================================================================

    @staticmethod
    def plot_all(df_profile, p, fig_dir, device=None, energies=None, period=None, zth=None, rainflow=None,
                 lifetime_curves=None, groups=None, b_lives=None, samples=None, model_results=None,
                 miner_lives=None, no_drift=None, drift=None):
        """
        Every figure for which the inputs are given; returns the list of files written.
        A figure that fails is reported and skipped: a plot never stops a run.
        """
        PF = Plotting_functions_class
        PF.apply_style(p)
        jobs = [(PF.plot_profile_operating_point, (df_profile, p, fig_dir)),
                (PF.plot_profile_electrical, (df_profile, p, fig_dir)),
                (PF.plot_profile_losses, (df_profile, p, fig_dir)),
                (PF.plot_profile_temperatures, (df_profile, p, fig_dir)),
                (PF.plot_profile_life_consumed, (df_profile, p, fig_dir))]
        if period:
            jobs.append((PF.plot_one_period, (period, p, fig_dir)))
        if device:
            jobs.append((PF.plot_output_characteristics, (device, p, fig_dir)))
        if energies:
            jobs.append((PF.plot_switching_energies, (energies, p, fig_dir)))
        if zth:
            jobs.append((PF.plot_thermal_impedance, (zth, p, fig_dir)))
        if rainflow:
            jobs.append((PF.plot_rainflow_matrices, (rainflow, p, fig_dir)))
            jobs.append((PF.plot_damage_by_swing, (rainflow, p, fig_dir)))
        if lifetime_curves:
            jobs.append((PF.plot_lifetime_model, (lifetime_curves, p, fig_dir)))
        if groups:
            jobs.append((PF.plot_unreliability, (groups, b_lives or {}, p, fig_dir, samples)))
            jobs.append((PF.plot_b10_bar, (b_lives or {}, p, fig_dir)))
            if samples:
                jobs.append((PF.plot_mc_lives, (samples, groups, p, fig_dir)))
        if model_results and len(model_results) > 1:
            jobs.append((PF.plot_lifetime_models, (model_results, p, fig_dir)))
        if miner_lives:
            jobs.append((PF.plot_miner_life, (miner_lives, p, fig_dir, no_drift)))
        if drift:
            jobs.append((PF.plot_drift, (drift, p, fig_dir)))
        files = []
        for fn, args in jobs:
            try:
                files.append(fn(*args))
            except Exception as exc:
                plt.close("all")
                print(f"[Plotting_function] {fn.__name__} skipped: {exc}")
        return files