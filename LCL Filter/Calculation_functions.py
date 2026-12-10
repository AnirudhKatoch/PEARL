"""
Calculation_functions.py

All physics of the LCL filter lifetime and reliability module of PEARL. Every function is a
static method of Calculation_functions_class. The inputs come from Input_parameters_class
(passed as `p` where a function needs many of them), mother_function.py runs the chain over
the mission profile, and Plotting_function.py draws the figures.

Chain for one operating point (P and Q at the grid-side terminals of L2, ambient T_amb):

  1. Electrical model, periodic steady state of phase A (balanced, three-phase, three-wire)
       grid current       I_g = conj(S / 3 / V_g)
       reference voltage  V_s from the filter phasors at the fundamental                [Han19]
       switched voltage   three-phase sine PWM; the switching edges of every carrier
                          period give the spectrum of the pole voltages exactly; common
                          mode removed; fundamental corrected to the reference, as an
                          ideal current controller would                                [Hol03]
       filter response    linear circuit solved at every harmonic; ideal grid behind
                          L_GRID, R_GRID without background harmonics                   [Han19]
       waveforms          inverse transform of the harmonic phasors
       grid current       TRD and individual harmonics of I_L2                           [1547] 7.3
  2. Inductors L1, L2     design once; losses, hot spot and insulation life per point    [C96], [60076-11]
  3. Capacitor bank       losses, hot spot and life per can and point                    [IEC61071], [B3237X], [WB14]
  4. Mission profile      Miner's rule over the samples                                  [Min45]
  5. Reliability          Monte Carlo with static parameters over the whole profile,
                          Weibull fit, component groups and the whole filter             [Nov], [Mad]
  6. Drift (optional)     capacitor parameters follow the damage of the can; the filter is solved at
                          a few capacitor states, the cans and the inductors age along that path

Phasor convention: x(t) = sum_h Re{X_h exp(j h w1 t)}, X_h = peak phasor of order h.
Angle reference: grid phase-A voltage at the filter terminals.
Temperatures in °C, lifetimes in hours unless the name says years.
The source keys ([Han19], [C96], ...) are listed in Input_parameters.py.
"""

import copy
import os
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import brentq


class Calculation_functions_class:

    # =====================================================================
    # 1. Results folders, input checks and operating points
    # =====================================================================

    @staticmethod
    def create_results_folders(p):
        """
        Results/<time stamp>/Dataframes and Results/<time stamp>/Figures.
        A second run within the same second gets the suffix _2, _3, ...
        Returns (run_dir, dataframe_dir, figure_dir).
        """
        base = os.path.join(p.RESULTS_DIR, datetime.now().strftime(p.TIMESTAMP_FORMAT))
        run_dir, k = base, 2
        while os.path.exists(run_dir):
            run_dir, k = f"{base}_{k}", k + 1
        dataframe_dir = os.path.join(run_dir, p.DATAFRAME_SUBDIR)
        figure_dir = os.path.join(run_dir, p.FIGURE_SUBDIR)
        os.makedirs(dataframe_dir)
        os.makedirs(figure_dir)
        return run_dir, dataframe_dir, figure_dir

    @staticmethod
    def validate_mission_profile(p):
        """
        Checks of the mission profile. Raises on inputs the model cannot run; returns a list
        of warnings for inputs it runs but that lie outside a rating.
        """
        if p.Q.size != p.P.size:
            raise ValueError(f"P_in has {p.P.size} samples, Q_in has {p.Q.size}.")
        if p.PROFILE_SIZE == 0:
            raise ValueError("The mission profile is empty.")
        for name, x in (("P_in", p.P), ("Q_in", p.Q), ("T_amb_in", p.T_AMB), ("VG_LL_in", p.VG_LL), ("VDC_in", p.VDC)):
            if not np.all(np.isfinite(x)):
                raise ValueError(f"{name} contains NaN or inf at samples {np.flatnonzero(~np.isfinite(x))[:10]}.")
        if np.any(p.VG_LL <= 0) or np.any(p.VDC <= 0):
            raise ValueError("VG_LL and VDC must be positive in every sample.")
        if p.SECONDS_PER_SAMPLE <= 0:
            raise ValueError("seconds_per_sample must be positive.")

        S_lim = p.S_RATED * (1.0 + p.I_TOL)
        over = np.flatnonzero(p.S > S_lim)
        if over.size:
            raise ValueError(f"S above the rating {p.S_RATED:.4g} VA (+{p.I_TOL*100:.1f} %) at {over.size} "
                             f"samples, e.g. {over[:10]}; largest {p.S.max():.4g} VA.         [60076-6] 9.4.1")

        warnings = []
        hot = np.flatnonzero(p.T_AMB > p.T_AMB_MAX)
        if hot.size:
            warnings.append(f"T_amb above the capacitor's rated ambient {p.T_AMB_MAX:.0f} °C at {hot.size} samples "
                            f"(largest {p.T_AMB.max():.1f} °C).                                    [B3237X] p.3")
        return warnings

    @staticmethod
    def validate_numerics(p):
        """Checks of the numerical settings of the electrical model."""
        mf = p.FSW / p.F_GRID
        if abs(mf - round(mf)) > 1e-9:
            raise ValueError(f"f_sw / f_grid = {mf:.6g} is not an integer. The steady state is solved over one "
                             f"grid period, which needs synchronous PWM.")
        if p.SAMPLES_PER_PERIOD % int(round(mf)):
            raise ValueError(f"SAMPLES_PER_PERIOD = {p.SAMPLES_PER_PERIOD} is not a multiple of f_sw / f_grid = {mf:.0f}.")
        if p.SAMPLES_PER_SWITCHING_PERIOD < p.MIN_SAMPLES_PER_SWITCHING_PERIOD:
            raise ValueError(f"{p.SAMPLES_PER_SWITCHING_PERIOD:.0f} samples per switching period, "
                             f"below MIN_SAMPLES_PER_SWITCHING_PERIOD = {p.MIN_SAMPLES_PER_SWITCHING_PERIOD}.")
        if p.H_MAX_ELECTRICAL >= p.SAMPLES_PER_PERIOD // 2:
            raise ValueError("H_MAX_ELECTRICAL must stay below SAMPLES_PER_PERIOD / 2 (Nyquist of the waveforms).")
        if p.H_MAX_COMPONENTS > p.H_MAX_ELECTRICAL:
            raise ValueError("H_MAX_COMPONENTS must not exceed H_MAX_ELECTRICAL.")
        if p.MODULATION not in ("spwm", "svm"):
            raise ValueError("MODULATION must be 'spwm' or 'svm'.")
        if p.PWM_SAMPLING not in ("center", "natural"):
            raise ValueError("PWM_SAMPLING must be 'center' or 'natural'.")
        if p.N_PHASES != 3:
            raise ValueError("The electrical model is for a three-phase, three-wire inverter (N_PHASES = 3).")

    @staticmethod
    def unique_operating_points(p):
        """
        Samples with the same rounded P, Q, T_amb, VG_LL and VDC are solved once.

        Returns
        -------
        points : DataFrame, one row per unique point: P [W], Q [var], T_amb [°C], VG_LL [V], VDC [V],
                 off, count, el_index (row of pq for the electrical model, which depends on
                 P, Q, VG_LL and VDC only)
        inverse : array, profile sample -> row of points
        pq : array (n, 4), unique (P, Q, VG_LL, VDC) of the electrical model
        """
        P = np.round(p.P / p.P_ROUND) * p.P_ROUND
        Q = np.round(p.Q / p.Q_ROUND) * p.Q_ROUND
        T = np.round(p.T_AMB / p.T_AMB_ROUND) * p.T_AMB_ROUND
        VG = np.round(p.VG_LL / p.V_ROUND) * p.V_ROUND
        VDC = np.round(p.VDC / p.V_ROUND) * p.V_ROUND
        off = (p.S < p.S_OFF).astype(float)
        keys = np.column_stack([P, Q, VG, VDC, T, off])
        uniq, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        pq, el_index = np.unique(uniq[:, :4], axis=0, return_inverse=True)
        points = pd.DataFrame({"P [W]": uniq[:, 0], "Q [var]": uniq[:, 1], "VG_LL [V]": uniq[:, 2],
                               "VDC [V]": uniq[:, 3], "T_amb [°C]": uniq[:, 4],
                               "off": uniq[:, 5].astype(bool), "count": counts,
                               "el_index": np.asarray(el_index).ravel()})
        return points, np.asarray(inverse).ravel(), pq

    # =====================================================================
    # 2. LCL filter design and check                                      [Han19]
    # =====================================================================

    @staticmethod
    def LCL_filter_design(p, print_values=False):
        """
        Passive components of the LCL filter of a three-phase sine-PWM inverter.        [Han19]

          L1   from the ripple limit:   L1 = sqrt(3)/12 Vdc M / (k_rip I_base f_sw)
          C    candidates up to C_max = c_max S / (w1 V_LL^2)  (reactive power below c_max S)
          L2   from the attenuation at f_sw:  (L2 + L_grid) >= (1 + 1/delta) / (w_sw^2 C)
          valid when L1 + L2 <= l_max V_LL^2 / (w1 S) and fr_min f1 < fr < fr_max f_sw
          R3   PD-3 damping in series with C, geometric mean of its range

        Returns dict: L1, L2 [H], C [F] (per phase, star equivalent), R3 [Ohm], fr [Hz],
        attenuation [-], C_max [F], L_T_max [H].
        """
        D = p.DESIGN
        w1, wsw = 2 * np.pi * p.F_GRID, 2 * np.pi * p.FSW
        M = p.M_RATED
        if M > 1.0:
            raise ValueError(f"Vdc too low: modulation index {M:.3f} above the linear sine-PWM limit 1.")
        I_base = p.I_RATED_RMS if D["ripple_base"] == "rms" else p.I_RATED_PK
        L_grid = D["L_grid"]

        C_max = D["C_max_fraction"] * p.S_RATED / (w1 * p.VG_LL_RATED ** 2)
        L_T_max = D["L_total_max_fraction"] * p.VG_LL_RATED ** 2 / (w1 * p.S_RATED)
        L1 = (np.sqrt(3) / 12) * p.VDC_RATED * M / (D["current_ripple_limit"] * I_base * p.FSW)

        C_c = C_max * np.arange(1, D["num_C_values"] + 1) / D["num_C_values"]
        L2_c = np.maximum((1 + 1 / D["delta"]) / (wsw ** 2 * C_c) - L_grid, 0.0)
        L2t_c = L2_c + L_grid
        fr_c = np.sqrt((L1 + L2t_c) / (L1 * L2t_c * C_c)) / (2 * np.pi)
        fr_min, fr_max = D["fr_min_factor"] * p.F_GRID, D["fr_max_factor"] * p.FSW
        valid = ((L1 + L2_c) <= L_T_max) & (fr_c > fr_min) & (fr_c < fr_max)
        if not np.any(valid):
            raise ValueError(f"No LCL design meets all limits (L1 = {L1*1e6:.2f} uH, C up to {C_max*1e6:.1f} uF, "
                             f"L_T_max = {L_T_max*1e6:.1f} uH, {fr_min:.0f} Hz < fr < {fr_max:.0f} Hz).")
        idx = np.flatnonzero(valid)
        if D["C_selection"] == "min":
            best = idx[0]
        elif D["C_selection"] == "target":
            best = idx[np.argmin(np.abs(C_c[idx] - D["C_target_fraction"] * C_max))]
        else:
            raise ValueError("DESIGN['C_selection'] must be 'target' or 'min'.")

        C, L2, L2t, fr = C_c[best], L2_c[best], L2t_c[best], fr_c[best]
        wr = 2 * np.pi * fr
        R3_min = (1 / (6 * np.pi)) * (L2t * p.FSW / (L1 * fr)) / (C * wr)
        R3_max = 1 / (wsw * C)
        if R3_min >= R3_max:
            raise ValueError(f"No PD-3 damping range: R3_min {R3_min*1e3:.3f} >= R3_max {R3_max*1e3:.3f} mOhm.")
        R3 = np.sqrt(R3_min * R3_max)
        out = {"L1": L1, "L2": L2, "C": C, "R3": R3, "fr": fr,
               "attenuation": 1 / abs(1 - wsw ** 2 * L2t * C), "C_max": C_max, "L_T_max": L_T_max}
        if print_values:
            print("LCL design [Han19]: " + ", ".join(
                [f"L1 {L1*1e6:.2f} uH", f"L2 {L2*1e6:.2f} uH", f"C {C*1e6:.2f} uF", f"R3 {R3*1e3:.3f} mOhm",
                 f"fr {fr:.0f} Hz", f"attenuation {out['attenuation']:.3f}"]))
        return out

    @staticmethod
    def check_LCL_design(p, design):
        """
        Chosen components (L1, L2, C_NOM, R3) against the design. Raises if one deviates by
        more than DESIGN_TOL. Returns the comparison table.
        """
        rows = {"L1 [uH]": (p.L1 * 1e6, design["L1"] * 1e6),
                "L2 [uH]": (p.L2 * 1e6, design["L2"] * 1e6),
                "C [uF]": (p.C_NOM * 1e6, design["C"] * 1e6),
                "R3 [mOhm]": (p.R3 * 1e3, design["R3"] * 1e3)}
        tab = pd.DataFrame(rows, index=["chosen", "design"]).T
        tab["deviation [%]"] = 100 * (tab["chosen"] / tab["design"] - 1)
        bad = tab.index[np.abs(tab["deviation [%]"]) > 100 * p.DESIGN_TOL].tolist()
        if bad:
            raise ValueError(f"Chosen components deviate from the design by more than {p.DESIGN_TOL*100:g} %: "
                             f"{bad}\n{tab.round(3)}")
        return tab

    @staticmethod
    def resonance_frequency(p, C):
        """fr = sqrt((L1 + L2') / (L1 L2' C)) / (2 pi), L2' = L2 + L_GRID.                     [Han19]"""
        L2t = p.L2 + p.L_GRID
        return np.sqrt((p.L1 + L2t) / (p.L1 * L2t * C)) / (2 * np.pi)

    # =====================================================================
    # 3. Electrical model                                          [Han19], [Hol03]
    # =====================================================================

    @staticmethod
    def filter_impedances(h, p, C):
        """Impedances of the filter branches at order h: Z_L1, Z_L2, Z_grid, Z_C (C in series with R3)."""
        w = 2 * np.pi * p.F_GRID * np.asarray(h, float)
        Z_L1 = p.R1 + 1j * w * p.L1
        Z_L2 = p.R2 + 1j * w * p.L2
        Z_g = p.R_GRID + 1j * w * p.L_GRID
        Z_C = p.R3 + 1.0 / (1j * w * C)
        return Z_L1, Z_L2, Z_g, Z_C

    @staticmethod
    def reference_phasors(P, Q, p, C, VG_PH=None):
        """
        Fundamental phasors (peak) for the requested P and Q at the grid-side terminals of L2.
        Generator convention, S = 3 V I*:  I_g = conj((P + jQ) / 3 / V_g).  Q > 0 makes I_g lag
        V_g (capacitive operation, Q injected).
        Back through the filter (KVL, KCL):                                               [Han19]
            V_node = V_g + Z_L2 I_g,   I_C = V_node / Z_C,   I_L1 = I_g + I_C,   V_s = V_node + Z_L1 I_L1
        VG_PH: grid phase voltage (rms) of this operating point, None = rated.
        """
        VG_PH = p.VG_PH_RATED if VG_PH is None else VG_PH
        V_g = np.sqrt(2.0) * VG_PH + 0j
        I_g = np.sqrt(2.0) * np.conj((P + 1j * Q) / 3.0 / VG_PH)
        Z_L1, Z_L2, _, Z_C = Calculation_functions_class.filter_impedances(1, p, C)
        V_node = V_g + Z_L2 * I_g
        I_C = V_node / Z_C
        I_L1 = I_g + I_C
        V_s = V_node + Z_L1 * I_L1
        return {"V_g": V_g, "I_g": I_g, "V_node": V_node, "I_C": I_C, "I_L1": I_L1, "V_s": V_s}

    @staticmethod
    def modulation_limit(modulation):
        """Largest modulation index of the linear range: 1 (sine PWM), 2/sqrt(3) (min-max injection). [Hol03]"""
        return 1.0 if modulation == "spwm" else 2.0 / np.sqrt(3.0)

    @staticmethod
    def modulation_signals(t, M_vec, f, modulation):
        """
        Three modulating signals m_a, m_b, m_c at times t, referred to Vdc/2:
            m_k(t) = Re{M_vec exp(j (w1 t - 2 pi k / 3))},  plus the min-max zero sequence for "svm".  [Hol03]
        Returns an array (3, len(t)).
        """
        th = 2 * np.pi * f * np.asarray(t, float)
        m = np.array([np.real(M_vec * np.exp(1j * (th - 2 * np.pi * k / 3))) for k in range(3)])
        if modulation == "svm":
            m = m - 0.5 * (m.max(axis=0) + m.min(axis=0))
        return np.clip(m, -1.0, 1.0)

    @staticmethod
    def pwm_edges(M_vec, p):
        """
        Rising and falling edges of the three legs over one grid period. Triangular carrier,
        +1 at the start and -1 at the middle of every carrier period, so each pulse is centred
        in its period:
            rising  tau_R = (1 - m) / 4,   falling  tau_F = (3 + m) / 4   (fractions of T_sw)
        "center":  m sampled once per period at the carrier minimum (symmetric regular sampling).
        "natural": m taken at the edge itself, tau = (1 - m(t0 + tau T_sw)) / 4, solved by
                   fixed-point iteration (contraction factor about w1 M T_sw / 4 << 1).      [Hol03]
        Returns R, F: arrays (3, f_sw / f1) [s].
        """
        CF = Calculation_functions_class
        Tsw = 1.0 / p.FSW
        mf = int(round(p.FSW / p.F_GRID))
        t0 = np.arange(mf) * Tsw
        m_c = CF.modulation_signals(t0 + 0.5 * Tsw, M_vec, p.F_GRID, p.MODULATION)
        R = t0 + (1.0 - m_c) / 4.0 * Tsw
        F = t0 + (3.0 + m_c) / 4.0 * Tsw
        if p.PWM_SAMPLING == "natural":
            for _ in range(50):
                mR = np.array([CF.modulation_signals(R[k], M_vec, p.F_GRID, p.MODULATION)[k] for k in range(3)])
                mF = np.array([CF.modulation_signals(F[k], M_vec, p.F_GRID, p.MODULATION)[k] for k in range(3)])
                R_new = t0 + (1.0 - mR) / 4.0 * Tsw
                F_new = t0 + (3.0 + mF) / 4.0 * Tsw
                change = max(np.max(np.abs(R_new - R)), np.max(np.abs(F_new - F)))
                R, F = R_new, F_new
                if change < 1e-12 * Tsw:
                    break
            else:
                raise RuntimeError("Natural sampling: the edge iteration did not converge.")
        return R, F

    @staticmethod
    def phase_voltage_spectrum(R, F, h, p, VDC=None):
        """
        Peak phasors of the switched phase-A voltage at the orders h, exact for the given edges.
        Pole voltage v_k = (Vdc/2)(2 s_k - 1), s_k = 1 between R and F. For h >= 1
            V_k,h = (2/T) int v_k exp(-j h w1 t) dt = (4 Vdc/2 / T) sum_n (exp(-j h w1 R_n) - exp(-j h w1 F_n)) / (j h w1)
        Three-wire inverter: the common mode (V_a + V_b + V_c)/3 does not reach the filter.      [Hol03]
            V_s,h = V_a,h - (V_a,h + V_b,h + V_c,h) / 3
        VDC: DC-link voltage of this operating point, None = rated.
        """
        h = np.atleast_1d(np.asarray(h, float))
        w = 2 * np.pi * p.F_GRID
        T = 1.0 / p.F_GRID
        Vo = (p.VDC_RATED if VDC is None else VDC) / 2.0
        hw = np.multiply.outer(h, np.ones(1)) * w                         # (H, 1)
        X = np.empty((3, h.size), complex)
        for k in range(3):
            e = (np.exp(-1j * hw * R[k][None, :]) - np.exp(-1j * hw * F[k][None, :])).sum(axis=1)
            X[k] = 4.0 * Vo / T * e / (1j * h * w)
        return X[0] - X.mean(axis=0)

    @staticmethod
    def switched_voltage(V_s_target, p, VDC=None):
        """
        PWM edges whose switched voltage has exactly the fundamental V_s_target. The
        modulating phasor is corrected until the fundamental of the switched voltage matches
        (regular sampling alone shifts it slightly), as the current controller of the
        inverter would.                                                                   [Hol03]
        Returns dict: R, F, M_vec (corrected), M_ref (uncorrected), iterations,
        fundamental error before correction [-]. VDC: DC-link voltage, None = rated.
        """
        CF = Calculation_functions_class
        VDC = p.VDC_RATED if VDC is None else VDC
        Vo = VDC / 2.0
        M_ref = V_s_target / Vo
        M_lim = CF.modulation_limit(p.MODULATION)
        if abs(M_ref) > M_lim:
            raise ValueError(f"Modulation index {abs(M_ref):.3f} above the linear limit {M_lim:.3f} "
                             f"({p.MODULATION}): Vdc too low for this operating point.")
        M_vec, err0 = M_ref, None
        for it in range(1, p.FUND_ITER_MAX + 1):
            R, F = CF.pwm_edges(M_vec, p)
            V1 = CF.phase_voltage_spectrum(R, F, [1], p, VDC)[0]
            err = V1 / V_s_target - 1.0
            if err0 is None:
                err0 = abs(err)
            if abs(err) < p.FUND_ITER_TOL:
                break
            M_vec = M_vec / (1.0 + err)
            if abs(M_vec) > M_lim:
                raise ValueError(f"Corrected modulation index {abs(M_vec):.3f} above the linear limit {M_lim:.3f}.")
        else:
            raise RuntimeError(f"PWM fundamental not matched within {p.FUND_ITER_MAX} iterations "
                               f"(error {abs(err):.2e}).")
        return {"R": R, "F": F, "M_vec": M_vec, "M_ref": M_ref, "iterations": it, "fund_error_initial": err0}

    @staticmethod
    def render_switched_voltage(R, F, p, VDC=None):
        """
        Switched phase-A voltage on the time grid of one grid period (SAMPLES_PER_PERIOD steps).
        Each step holds the average over the step, so the volt-seconds of every pulse are kept
        whatever the edge positions. Used to check the PWM (check_Vs_quality) and for figures.
        Returns t [s], Vs [V]. VDC: DC-link voltage, None = rated.
        """
        N = int(p.SAMPLES_PER_PERIOD)
        dt = 1.0 / p.F_GRID / N
        bounds = np.arange(N + 1) * dt
        Vo = (p.VDC_RATED if VDC is None else VDC) / 2.0
        legs = []
        for k in range(3):
            dur = F[k] - R[k]
            before = np.concatenate(([0.0], np.cumsum(dur)[:-1]))
            knot_t = np.empty(2 * dur.size)
            knot_A = np.empty(2 * dur.size)
            knot_t[0::2], knot_t[1::2] = R[k], F[k]
            knot_A[0::2], knot_A[1::2] = before, before + dur
            on = np.interp(bounds, knot_t, knot_A, left=0.0, right=knot_A[-1])
            legs.append(Vo * (2.0 * np.diff(on) / dt - 1.0))
        va, vb, vc = legs
        return bounds[:-1], va - (va + vb + vc) / 3.0

    @staticmethod
    def check_Vs_quality(t, Vs, V_s_target, p, raise_on_fail=True):
        """
        Three checks of the rendered switched voltage over one grid period (FFT bin = order):
          1  fundamental: amplitude and phase against V_s_target
          2  volt-second tracking: average over one switching period against the reference,
             RMS error as a fraction of the reference peak
          3  baseband: largest harmonic between order 2 and (f_sw/f1 - carrier_guard), which
             is close to zero in linear-range PWM                                        [Hol03]
        Tolerances in p.VS_CHECK. Returns a dict; raises on failure if raise_on_fail.
        """
        c = p.VS_CHECK
        N = Vs.size
        dt = t[1] - t[0]
        X = 2.0 * np.fft.rfft(Vs) / N
        A_ref = abs(V_s_target)
        amp_err = abs(X[1]) / A_ref - 1.0
        ph_err = np.degrees(np.angle(X[1] / V_s_target * np.exp(-1j * np.pi * p.F_GRID * dt)))   # step average sits dt/2 late

        w = max(int(round(1.0 / p.FSW / dt)), 1)
        cs = np.concatenate(([0.0], np.cumsum(np.concatenate([Vs, Vs[:w]]))))
        ma = (cs[w:w + N] - cs[:N]) / w                                    # mean over [t_n, t_n + T_sw)
        ref = np.real(V_s_target * np.exp(1j * 2 * np.pi * p.F_GRID * (t + w * dt / 2)))
        avg_rms = np.sqrt(np.mean((ma - ref) ** 2)) / A_ref

        top = max(3, int(np.floor(p.MF)) - int(c["carrier_guard"]))
        base = np.abs(X[2:top]) / A_ref
        base_peak = base.max() if base.size else 0.0

        checks = {"fundamental amplitude": (abs(amp_err), c["amp_tol"]),
                  "fundamental phase [deg]": (abs(ph_err), c["phase_tol_deg"]),
                  "volt-second tracking": (avg_rms, c["avg_rms_tol"]),
                  f"baseband (orders 2 ... {top - 1})": (base_peak, c["baseband_tol"])}
        reasons = [f"{k}: {v:.4g} > {tol:.4g}" for k, (v, tol) in checks.items() if v > tol]
        out = {"passed": not reasons, "reasons": reasons, "amp_err": amp_err, "phase_err_deg": ph_err,
               "avg_rms_rel": avg_rms, "baseband_peak": base_peak,
               "baseband_thd": np.sqrt(np.sum(base ** 2))}
        if reasons and raise_on_fail:
            raise ValueError("Switched voltage check failed:\n  " + "\n  ".join(reasons))
        return out

    @staticmethod
    def solve_harmonics(h, Vs_h, ref, p, C):
        """
        Filter currents and voltages (peak phasors) at the orders h.
        h >= 2: driven by the switched voltage alone; the ideal grid is a short behind
                L_GRID, R_GRID (no background harmonics):
                    I_L1 = V_s / (Z_L1 + Z_C || (Z_L2 + Z_g)),   V_node = V_s - Z_L1 I_L1,
                    I_C = V_node / Z_C,   I_L2 = V_node / (Z_L2 + Z_g)                          [Han19]
        h = 1:  the reference phasors (grid voltage included, P and Q as requested).
        V_C is the voltage across the capacitor alone (R3 excluded); V_L1, V_L2 across the
        inductors including their series resistance.
        """
        CF = Calculation_functions_class
        Z_L1, Z_L2, Z_g, Z_C = CF.filter_impedances(h, p, C)
        Z_L2g = Z_L2 + Z_g
        Z_par = Z_C * Z_L2g / (Z_C + Z_L2g)
        Vs = np.array(Vs_h, complex)
        I_L1 = Vs / (Z_L1 + Z_par)
        V_node = Vs - Z_L1 * I_L1
        I_C = V_node / Z_C
        I_L2 = V_node / Z_L2g

        i1 = np.flatnonzero(h == 1)
        Vs[i1], I_L1[i1], V_node[i1] = ref["V_s"], ref["I_L1"], ref["V_node"]
        I_C[i1], I_L2[i1] = ref["I_C"], ref["I_g"]

        w = 2 * np.pi * p.F_GRID * np.asarray(h, float)
        return {"V_s": Vs, "I_L1": I_L1, "I_C": I_C, "I_L2": I_L2, "V_node": V_node,
                "V_C": I_C / (1j * w * C), "V_L1": Z_L1 * I_L1, "V_L2": Z_L2 * I_L2}

    @staticmethod
    def harmonic_waveform(X_h, h, N):
        """x(t_n) = sum_h Re{X_h exp(j h w1 t_n)} on N samples of one grid period."""
        Y = np.zeros(N // 2 + 1, complex)
        Y[np.asarray(h, int)] = np.asarray(X_h) * N / 2.0
        return np.fft.irfft(Y, N)

    @staticmethod
    def electrical_operating_point(P, Q, p, capacitor_rating=None, check_pwm=True, VG_LL=None, VDC=None):
        """
        Periodic steady state of one operating point. VG_LL [V] (grid, line-to-line rms) and
        VDC [V] of this point; None = rated.

        Returns dict:
          P, Q, C           operating point [W, var] and capacitance per phase [F]
          VG_LL, VDC        voltages of the point [V]
          h                 orders 1 ... H_MAX_ELECTRICAL
          phasors           {signal: peak phasors at h} for V_s, I_L1, I_C, I_L2, V_node, V_C, V_L1, V_L2
          t, wave           one grid period, SAMPLES_PER_PERIOD samples; {signal: waveform}
          M, M_ref          modulation index after and before the fundamental correction
          pwm_iterations, fund_error_initial, Vs_t (rendered switched voltage), Vs_check
        """
        CF = Calculation_functions_class
        rating = p.CAPACITOR_RATING if capacitor_rating is None else capacitor_rating
        C = p.C_NOM * rating
        VG_LL = p.VG_LL_RATED if VG_LL is None else float(VG_LL)
        VDC = p.VDC_RATED if VDC is None else float(VDC)
        ref = CF.reference_phasors(P, Q, p, C, VG_LL / np.sqrt(3.0))
        sw = CF.switched_voltage(ref["V_s"], p, VDC)

        h = np.arange(1, p.H_MAX_ELECTRICAL + 1)
        Vs_h = CF.phase_voltage_spectrum(sw["R"], sw["F"], h, p, VDC)
        ph = CF.solve_harmonics(h, Vs_h, ref, p, C)

        N = int(p.SAMPLES_PER_PERIOD)
        t = np.arange(N) / (p.F_GRID * N)
        wave = {k: CF.harmonic_waveform(v, h, N) for k, v in ph.items() if k != "V_s"}

        t_r, Vs_t = CF.render_switched_voltage(sw["R"], sw["F"], p, VDC)
        Vs_check = CF.check_Vs_quality(t_r, Vs_t, ref["V_s"], p, raise_on_fail=True) if check_pwm else None

        return {"P": P, "Q": Q, "VG_LL": VG_LL, "VDC": VDC, "C": C, "capacitor_rating": rating, "h": h, "phasors": ph,
                "t": t, "wave": wave, "M": abs(sw["M_vec"]), "M_ref": abs(sw["M_ref"]),
                "pwm_iterations": sw["iterations"], "fund_error_initial": sw["fund_error_initial"],
                "Vs_t": Vs_t, "Vs_check": Vs_check}

    @staticmethod
    def current_distortion(I_rms_h, h, p):
        """
        Grid current against IEEE 1547 at the filter terminals, in % of the rated current.  [1547] 7.3
          TRD = sqrt(I_rms^2 - I_1^2) / I_rated, every order up to H_MAX_ELECTRICAL         [1547] Eq. (2)
          individual orders 2 ... h_max - 1 against Table 26 (odd, and even h >= 8) and Table 27 (h = 2, 4, 6)
        """
        lim = p.IEEE1547
        ratio = np.asarray(I_rms_h, float) / p.I_RATED_RMS
        h = np.asarray(h, int)
        TRD = np.sqrt(np.sum(ratio[h >= 2] ** 2))
        hh = np.arange(2, lim["h_max"])
        limit = np.empty(hh.size)
        for i, n in enumerate(hh):
            if n % 2 == 0 and n in lim["even"]:
                limit[i] = lim["even"][n]
            else:
                limit[i] = next(v for lo, hi, v in lim["odd"] if lo <= n < hi)
        r = np.array([ratio[h == n][0] if np.any(h == n) else 0.0 for n in hh])
        worst = np.argmax(r / limit)
        return {"TRD [%]": 100 * TRD,
                "TRD / limit [-]": TRD / lim["TRD"],
                "worst harmonic order [-]": int(hh[worst]),
                "worst harmonic [%]": 100 * r[worst],
                "worst harmonic / limit [-]": r[worst] / limit[worst],
                "IEEE 1547 met": bool(TRD <= lim["TRD"] and np.all(r <= limit))}

    @staticmethod
    def electrical_summary(op, p):
        """
        Rms values per signal: total, fundamental, harmonics (orders 2 ... H_MAX_ELECTRICAL),
        peak of the waveform; modulation index; damping loss; grid current distortion.
        """
        CF = Calculation_functions_class
        h = op["h"]
        out = {"M [-]": op["M"], "M before correction [-]": op["M_ref"],
               "PWM fundamental error before correction [%]": 100 * op["fund_error_initial"]}
        for sig in ("I_L1", "I_C", "I_L2", "V_L1", "V_C", "V_L2", "V_s"):
            X_rms = np.abs(op["phasors"][sig]) / np.sqrt(2.0)
            unit = "A" if sig.startswith("I") else "V"
            out[f"{sig} RMS [{unit}]"] = np.sqrt(np.sum(X_rms ** 2))
            out[f"{sig} fundamental [{unit}]"] = X_rms[0]
            out[f"{sig} harmonics [{unit}]"] = np.sqrt(np.sum(X_rms[1:] ** 2))
            if sig in op["wave"]:
                out[f"{sig} peak [{unit}]"] = np.max(np.abs(op["wave"][sig]))
        out["V_C peak fundamental [V]"] = np.abs(op["phasors"]["V_C"][0])
        out["I_L2 fundamental / I_rated [-]"] = out["I_L2 fundamental [A]"] / p.I_RATED_RMS
        I_C_rms = np.abs(op["phasors"]["I_C"]) / np.sqrt(2.0)
        out["P_R3, 3 phases [W]"] = 3 * p.R3 * np.sum(I_C_rms ** 2)
        out["VG_LL [V]"], out["VDC [V]"] = op["VG_LL"], op["VDC"]
        V_g = np.sqrt(2.0) * op["VG_LL"] / np.sqrt(3.0)
        S_check = 1.5 * V_g * np.conj(op["phasors"]["I_L2"][0])           # 3 (V/sqrt2)(I/sqrt2)*
        out["P check [W]"], out["Q check [var]"] = S_check.real, S_check.imag
        out.update(CF.current_distortion(np.abs(op["phasors"]["I_L2"]) / np.sqrt(2.0), h, p))
        return out

    # =====================================================================
    # 4. Inductors: design                                          [Core], [Kaz], [Wire]
    # =====================================================================

    @staticmethod
    def core_geometry(scale, p):
        """
        Reference core scaled in all dimensions: A_e ~ scale^2, l_e ~ scale (datasheet values of
        the reference), V_e = A_e l_e, outer surface of the rectangular core.            [Core] Tables 1-2
        """
        g = {k: v * scale for k, v in p.CORE_REF.items()}
        Ae = p.AE_REF * scale ** 2
        le = p.LE_REF * scale
        A_surface = (2 * (g["A"] + g["B"]) * g["D"] + 2 * (g["F"] + g["G"]) * g["D"]
                     + 2 * (g["A"] * g["B"] - g["F"] * g["G"]))
        return g, Ae, le, Ae * le, A_surface

    @staticmethod
    def design_inductor(name, L, scale, p):
        """
        Turns, air gap and litz winding of one inductor, sized at the rated peak current.
            N   >= L I_pk / (B_max A_e)                                                   [Kaz] Ch. 2
            l_g  = mu0 N^2 A_e / L - l_e / mu_r                                           [Kaz] Ch. 2
            strands = ceil(I_rated / (J_max A_strand)),  k_u = N A_wire / (F G)           [Kaz] Ch. 10
            winding build t_w = N A_wire / (k_cu G), mean turn 2 (D + E) + pi t_w
            R_dc,20 = rho_20 N l_turn / A_wire                                            [Wire] p.5
        Raises if the design breaks B_max, the gap ratio, the window or the build.
        """
        g, Ae, le, Ve, A_surface = Calculation_functions_class.core_geometry(scale, p)
        N = int(np.ceil(L * p.I_RATED_PK / (p.B_MAX * Ae)))
        lg = p.MU_0 * N ** 2 * Ae / L - le / p.MU_R
        B_pk = p.MU_0 * N * p.I_RATED_PK / (lg + le / p.MU_R)
        n_str = int(np.ceil(p.I_RATED_RMS / p.J_MAX / p.A_STRAND))
        A_wire = n_str * p.A_STRAND
        ku = N * A_wire / (g["F"] * g["G"])
        t_w = N * A_wire / (p.K_CU * g["G"])
        l_turn = 2 * (g["D"] + g["E"]) + np.pi * t_w
        Rdc_20 = p.RHO_CU_20 * N * l_turn / A_wire

        problems = []
        if B_pk >= p.B_MAX:
            problems.append(f"B_peak {B_pk:.3f} T >= B_max {p.B_MAX:.3f} T")
        if lg <= 0:
            problems.append(f"air gap {lg*1e3:.2f} mm <= 0 (core too large)")
        elif lg / le > p.LG_LE_MAX:
            problems.append(f"l_g / l_e = {lg/le*100:.1f} % > {p.LG_LE_MAX*100:g} % (core too small)")
        if ku > p.KU_MAX:
            problems.append(f"window utilisation {ku:.3f} > {p.KU_MAX}")
        if t_w > g["F"]:
            problems.append(f"winding build {t_w*1e3:.1f} mm > window width {g['F']*1e3:.0f} mm")
        if problems:
            raise ValueError(f"{name} design check failed at CORE_SCALE = {scale}: " + "; ".join(problems))

        A_exposed = A_surface - p.WOUND_LEGS * 2 * (g["D"] + g["E"]) * g["G"]
        return {"name": name, "L": L, "scale": scale, "N": N, "lg": lg, "Ae": Ae, "le": le, "Ve": Ve,
                "A_surface": A_surface, "A_core_exposed": A_exposed, "B_pk_design": B_pk,
                "n_str": n_str, "A_wire": A_wire, "ku": ku, "t_w": t_w, "l_turn": l_turn,
                "Rdc_20": Rdc_20, "b_w": g["G"], "mass": Ve * p.RHO_CORE}

    @staticmethod
    def design_inductors(p):
        """Both inductors: {"L1": design, "L2": design}."""
        return {n: Calculation_functions_class.design_inductor(n, s["L"], s["CORE_SCALE"], p)
                for n, s in p.INDUCTORS.items()}

    @staticmethod
    def inductor_constants(p):
        """
        Constants used at every operating point:
          k_i of the iGSE:  k / ((2 pi)^(alpha-1) int_0^2pi |cos t|^alpha 2^(beta-alpha) dt)    [iGSE] Eq. (10)
          ageing law t = a exp(b / T): 180 000 h at the rated hot spot, halved HALVING_K above  [C96] 6.4
          design hot spot: the hot spot at which this law gives LIFE_DESIGN_YEARS,
              theta_design = b / (ln(LIFE_DESIGN_YEARS x 8760 h) - ln a)                   [20-YEAR DESIGN]
          design hot-spot rise over the design ambient: the inductor reaches theta_design at the
          rated point and T_AMB_DESIGN                                                       [C96] 6.1
        """
        th = np.linspace(0.0, 2.0 * np.pi, 200000, endpoint=False)
        integral = 2.0 * np.pi * np.mean(np.abs(np.cos(th)) ** p.A_STEIN) * 2.0 ** (p.B_STEIN - p.A_STEIN)
        ki = p.K_STEIN / ((2.0 * np.pi) ** (p.A_STEIN - 1.0) * integral)
        T1 = p.THETA_HS_RATED + 273.15
        b = np.log(2.0) / (1.0 / T1 - 1.0 / (T1 + p.HALVING_K))
        ln_a = np.log(p.LIFE_NORMAL_H) - b / T1
        theta_design = b / (np.log(p.LIFE_DESIGN_YEARS * p.HOURS_PER_YEAR) - ln_a) - 273.15
        return {"ki": ki, "ln_a": ln_a, "b": b, "Ea_equiv_eV": b * p.K_B,
                "theta_hs_design": theta_design, "dT_hs_rated": theta_design - p.T_AMB_DESIGN}

    # =====================================================================
    # 5. Inductors: winding loss                                          [Sul], [NS]
    # =====================================================================

    @staticmethod
    def rho_cu(theta, p):
        """Copper resistivity at theta [°C], R ~ (T_k + theta).                              [60076-11] Annex D"""
        return p.RHO_CU_20 * (p.T_K_CU + theta) / (p.T_K_CU + 20.0)

    @staticmethod
    def winding_loss(I_h, f, d, theta, p):
        """
        Winding loss per harmonic at conductor temperature theta:
            P_w = sum R_dc(T) I_h^2 (1 + F_P,h),   F_P,h = (pi n N)^2 d^6 / (192 delta_h^4 b^2)   [Sul] Eq. (2)
        The litz winding acts as N n turns of one strand in a 1-D field. Valid while the strand
        is thinner than the skin depth; above that F_P overestimates (conservative).       [Sul], [NS]
        I_h: rms per order [A], f: frequency per order [Hz]. Returns (P_dc, P_prox) [W].
        """
        Rdc = d["Rdc_20"] * (p.T_K_CU + theta) / (p.T_K_CU + 20.0)
        delta = np.sqrt(Calculation_functions_class.rho_cu(theta, p) / (np.pi * np.maximum(f, 1e-9) * p.MU_0))
        F_P = ((np.pi * d["n_str"] * d["N"]) ** 2 * p.D_STRAND ** 6
               / (192.0 * delta ** 4 * d["b_w"] ** 2) * p.K_FIELD)
        return np.sum(Rdc * I_h ** 2), np.sum(Rdc * I_h ** 2 * F_P)

    @staticmethod
    def strand_limit_frequency(theta, p):
        """Frequency at which the skin depth falls to the strand diameter (validity of F_P)."""
        return Calculation_functions_class.rho_cu(theta, p) / (np.pi * p.MU_0 * p.D_STRAND ** 2)

    # =====================================================================
    # 6. Inductors: core loss                                        [iGSE], [Core]
    # =====================================================================

    @staticmethod
    def _monotone_pass(t, b):
        """
        One rising section of a loop (minimum to maximum). Points that turn back form a minor
        loop, closed where the waveform crosses the level it left; the major loop continues
        from that crossing.                                                        [iGSE] Sec. II-B
        Returns the major-loop segments (db, dt) and the closed minor loops [(t, b), ...].
        """
        maj_db, maj_dt, minors = [], [], []
        ct, cb = t[0], b[0]
        i, n = 1, len(b)
        while i < n:
            if b[i] >= cb:
                maj_db.append(b[i] - cb)
                maj_dt.append(t[i] - ct)
                ct, cb = t[i], b[i]
                i += 1
            else:
                level = cb
                lt, lb = [ct], [cb]
                while i < n and b[i] < level:
                    lt.append(t[i])
                    lb.append(b[i])
                    i += 1
                if i == n:
                    lt.append(t[-1])
                    lb.append(level)
                    minors.append((np.array(lt), np.array(lb)))
                    break
                t1, b1, t2, b2 = lt[-1], lb[-1], t[i], b[i]
                tc = t1 + (level - b1) / (b2 - b1) * (t2 - t1)
                lt.append(tc)
                lb.append(level)
                minors.append((np.array(lt), np.array(lb)))
                ct, cb = tc, level
        return maj_db, maj_dt, minors

    @staticmethod
    def split_loops(t, b, period):
        """
        Major and minor loops of a periodic flux waveform, any depth of nesting.   [iGSE] Sec. II-B
        t, b: samples of one period (the last sample connects to the first after `period`).
        Returns [(peak-to-peak dB of the loop, |db| per segment, dt per segment), ...].
        """
        loops = []
        stack = [(np.asarray(t, float), np.asarray(b, float), float(period))]
        while stack:
            t, b, T = stack.pop()
            if len(b) < 2 or T <= 0.0:
                continue
            i0 = int(np.argmin(b))
            tt = np.concatenate([t[i0:], t[:i0] + T, [t[i0] + T]])
            bb = np.concatenate([b[i0:], b[:i0], [b[i0]]])
            im = int(np.argmax(bb))
            seg_db, seg_dt = [], []
            for part_t, part_b, sign in ((tt[:im + 1], bb[:im + 1], 1.0), (tt[im:], -bb[im:], -1.0)):
                mdb, mdt, minors = Calculation_functions_class._monotone_pass(part_t, part_b)
                seg_db.extend(mdb)
                seg_dt.extend(mdt)
                for lt, lb in minors:
                    stack.append((lt[:-1], sign * lb[:-1], lt[-1] - lt[0]))
            loops.append((bb[im] - bb[0], np.abs(np.array(seg_db)), np.array(seg_dt)))
        return loops

    @staticmethod
    def core_loss_igse(b, t, T, Ve, ki, p):
        """
        P = Ve / T sum_loops k_i dB^(beta - alpha) sum_segments |db|^alpha dt^(1 - alpha)
        (piecewise-linear iGSE, every loop with its own peak-to-peak dB).          [iGSE] Eq. (9), (11), (13)
        """
        energy = 0.0
        for dB, db, dt in Calculation_functions_class.split_loops(t, b, T):
            ok = (db > 0.0) & (dt > 0.0)
            if dB > 0.0 and np.any(ok):
                energy += ki * dB ** (p.B_STEIN - p.A_STEIN) * np.sum(db[ok] ** p.A_STEIN * dt[ok] ** (1.0 - p.A_STEIN))
        return energy / T * Ve

    @staticmethod
    def core_loss_per_harmonic(B_h, f, Ve, p):
        """Steinmetz at every harmonic, summed by the caller (comparison with the iGSE).   [Core] Table 5"""
        return p.K_STEIN * f ** p.A_STEIN * B_h ** p.B_STEIN * Ve

    @staticmethod
    def inductor_losses(op, name, d, kc, p, fundamental_only=False):
        """
        Current spectrum (orders up to H_MAX_COMPONENTS) and core loss of one inductor.
        B(t) = mu0 N i(t) / (l_g + l_e/mu_r) of the gapped core (linear); core loss by the iGSE
        on the waveform, or by Steinmetz on the fundamental for fundamental_only.
        """
        X = op["phasors"][p.INDUCTORS[name]["signal_I"]]
        keep = op["h"] <= p.H_MAX_COMPONENTS
        h = op["h"][keep]
        Ipk = np.abs(X[keep])
        if fundamental_only:
            Ipk = np.where(h == 1, Ipk, 0.0)
        f = h * p.F_GRID
        reluct = d["lg"] + d["le"] / p.MU_R
        B_h = p.MU_0 * d["N"] * Ipk / reluct
        P_c_h = Calculation_functions_class.core_loss_per_harmonic(B_h, f, d["Ve"], p)
        if fundamental_only:
            P_c = P_c_h.sum()
        else:
            b_t = p.MU_0 * d["N"] * op["wave"][p.INDUCTORS[name]["signal_I"]] / reluct
            P_c = Calculation_functions_class.core_loss_igse(b_t, op["t"], 1.0 / p.F_GRID, d["Ve"], kc["ki"], p)
        return {"h": h, "f": f, "Ipk": Ipk, "I_h": Ipk / np.sqrt(2.0), "B_h": B_h, "reluct": reluct,
                "P_c": P_c, "P_c_harm": P_c_h.sum(), "P_c_fund": P_c_h[h == 1][0]}

    # =====================================================================
    # 7. Inductors: hot spot, life, one operating point     [C96], [60076-11], [60076-6]
    # =====================================================================

    @staticmethod
    def inductor_rated_reference(op_rated, designs, kc, p):
        """
        Losses at the rated point (S_RATED, pf 1, nominal C), with the winding at the design hot
        spot. They fix the rated hot-spot rise: the inductor is designed to reach the design hot spot
        (inductor_constants, LIFE_DESIGN_YEARS) there at T_AMB_DESIGN.        [C96] 6.1; [60076-6] 9.4.2
        Also the heat transfer coefficient the core surface would need, as a plausibility value.
        """
        CF = Calculation_functions_class
        ref = {}
        for name, d in designs.items():
            lo = CF.inductor_losses(op_rated, name, d, kc, p)
            P_dc, P_px = CF.winding_loss(lo["I_h"], lo["f"], d, kc["theta_hs_design"], p)
            P_w = P_dc + P_px
            ref[name] = {"P_w": P_w, "P_dc": P_dc, "P_px": P_px, "P_c": lo["P_c"], "P_c_harm": lo["P_c_harm"],
                         "P_eq": P_w + p.W_CORE * lo["P_c"], "I_1": lo["I_h"][lo["h"] == 1][0],
                         "h_required": (P_w + lo["P_c"]) / (d["A_surface"] * kc["dT_hs_rated"])}
        return ref

    @staticmethod
    def inductor_life_hours(theta_hs, kc):
        """t_life = exp(ln a + b / T), T in K.                                               [C96] Eq. (17)"""
        return np.exp(kc["ln_a"] + kc["b"] / (np.asarray(theta_hs, float) + 273.15))

    @staticmethod
    def inductor_equivalent_hot_spot(life_h, kc):
        """Constant hot spot [°C] that gives the life life_h: T = b / (ln L - ln a)."""
        return kc["b"] / (np.log(life_h) - kc["ln_a"]) - 273.15

    @staticmethod
    def hot_spot_rise(P_w, P_c, ref, kc, p):
        """
        dT_hs = dT_hs,r ((P_w + w P_c) / P_eq,r)^m, m = 0.8 for natural air cooling. For m = K1 = 0.8
        this is also the combination of winding and core rises of IEC 60076-11.  [C96] Eq. (2); [60076-11] 14.3.2
        """
        return kc["dT_hs_rated"] * ((P_w + p.W_CORE * P_c) / ref["P_eq"]) ** p.M_EXP

    @staticmethod
    def inductor_thermal_point(I_h, f, P_c, d, ref, T_amb, kc, p):
        """Hot spot with the winding loss at the hot-spot temperature, iterated.          [60076-11] Annex D"""
        CF = Calculation_functions_class
        theta = p.THETA_HS_RATED
        for _ in range(p.HS_ITER_MAX):
            P_dc, P_px = CF.winding_loss(I_h, f, d, theta, p)
            new = T_amb + CF.hot_spot_rise(P_dc + P_px, P_c, ref, kc, p)
            if abs(new - theta) < p.HS_ITER_TOL:
                theta = new
                break
            theta = 0.5 * (theta + new)
        else:
            raise RuntimeError(f"{d['name']}: hot spot did not converge (thermal runaway?)")
        P_dc, P_px = CF.winding_loss(I_h, f, d, theta, p)
        return theta, P_dc, P_px

    @staticmethod
    def assess_inductor(op, name, d, ref, T_amb, kc, p, fundamental_only=False):
        """
        Losses, flux, hot spot, ratings and life of ONE inductor at one operating point.
        Rating checks: fundamental vs rated current [60076-6] 9.4.1, hot spot vs insulation
        class, B_peak vs B_sat, turn-to-turn voltage vs enamel breakdown [Wire] p.5,
        one-node core temperature vs the amorphous-core limit [Liu17].
        """
        CF = Calculation_functions_class
        lo = CF.inductor_losses(op, name, d, kc, p, fundamental_only)
        I_h = lo["I_h"]
        theta, P_dc, P_px = CF.inductor_thermal_point(I_h, lo["f"], lo["P_c"], d, ref, T_amb, kc, p)
        P_w = P_dc + P_px
        t_h = CF.inductor_life_hours(theta, kc)
        T_core = T_amb + lo["P_c"] / (p.H_CORE * d["A_core_exposed"])

        sig_I, sig_V = p.INDUCTORS[name]["signal_I"], p.INDUCTORS[name]["signal_V"]
        I_pk = np.sum(lo["Ipk"]) if fundamental_only else np.max(np.abs(op["wave"][sig_I]))
        B_pk = p.MU_0 * d["N"] * I_pk / lo["reluct"]
        V_turn = np.nan if fundamental_only else np.max(np.abs(op["wave"][sig_V])) / d["N"]
        I_1 = I_h[lo["h"] == 1][0]
        return {
            "I_RMS [A]": np.sqrt(np.sum(I_h ** 2)),
            "fundamental [A]": I_1,
            "ripple [A]": np.sqrt(np.sum(I_h[lo["h"] > 1] ** 2)),
            "I_1 / I_rated [-]": I_1 / p.I_RATED_RMS,
            "I_peak [A]": I_pk,
            "B_peak [T]": B_pk,
            "B_peak / B_sat [-]": B_pk / p.B_SAT,
            "V_turn peak [V]": V_turn,
            "V_turn / V_bd [-]": V_turn / p.V_BD,
            "P_winding dc [W]": P_dc,
            "P_winding proximity [W]": P_px,
            "P_winding [W]": P_w,
            "P_core [W]": lo["P_c"],
            "P_core per-harmonic Steinmetz [W]": lo["P_c_harm"],
            "core loss above fundamental [%]": 100.0 * (1.0 - lo["P_c_fund"] / lo["P_c"]) if lo["P_c"] > 0 else 0.0,
            "P_total [W]": P_w + lo["P_c"],
            "L_eq [pu]": np.sqrt((P_w + p.W_CORE * lo["P_c"]) / ref["P_eq"]),          # [C96] Eq. (2); [60076-6] 9.7.1
            "hot-spot rise [K]": theta - T_amb,
            "T_hs [°C]": theta,
            "T_hs margin to class [K]": p.INS_CLASS - theta,
            "T_core estimate [°C]": T_core,
            "T_core margin to limit [K]": p.T_CORE_MAX - T_core,
            "Ageing factor [-]": p.LIFE_NORMAL_H / t_h,                               # [C96] 6.3
            "Life [h]": t_h,
        }

    @staticmethod
    def inductor_off(T_amb, kc, p):
        """Inductor with the inverter off: no current, no loss, the winding at the ambient."""
        t_h = Calculation_functions_class.inductor_life_hours(T_amb, kc)
        keys = ["I_RMS [A]", "fundamental [A]", "ripple [A]", "I_1 / I_rated [-]", "I_peak [A]", "B_peak [T]",
                "B_peak / B_sat [-]", "V_turn peak [V]", "V_turn / V_bd [-]", "P_winding dc [W]",
                "P_winding proximity [W]", "P_winding [W]", "P_core [W]", "P_core per-harmonic Steinmetz [W]",
                "core loss above fundamental [%]", "P_total [W]", "L_eq [pu]", "hot-spot rise [K]"]
        out = {k: 0.0 for k in keys}
        out.update({"T_hs [°C]": T_amb, "T_hs margin to class [K]": p.INS_CLASS - T_amb,
                    "T_core estimate [°C]": T_amb, "T_core margin to limit [K]": p.T_CORE_MAX - T_amb,
                    "Ageing factor [-]": p.LIFE_NORMAL_H / t_h, "Life [h]": t_h})
        return out

    @staticmethod
    def inductor_design_table(designs, ref, kc, p):
        """Design and rated-point values of both inductors, one column per inductor."""
        CF = Calculation_functions_class
        rows = {}
        for n, d in designs.items():
            r = ref[n]
            rows[n] = {
                "L [uH]": d["L"] * 1e6, "core scale [-]": d["scale"], "turns N [-]": d["N"],
                "air gap l_g [mm]": d["lg"] * 1e3, "l_g / l_e [%]": d["lg"] / d["le"] * 100,
                "B_peak at rated [T]": d["B_pk_design"], "A_e [cm2]": d["Ae"] * 1e4, "l_e [mm]": d["le"] * 1e3,
                "core mass [kg]": d["mass"], "litz strands [-]": d["n_str"], "window utilisation [-]": d["ku"],
                "winding breadth [mm]": d["b_w"] * 1e3, "winding build [mm]": d["t_w"] * 1e3,
                "mean turn length [mm]": d["l_turn"] * 1e3, "R_dc at 20 °C [mOhm]": d["Rdc_20"] * 1e3,
                "rated P_winding [W]": r["P_w"], "rated P_winding proximity [W]": r["P_px"],
                "rated P_core iGSE [W]": r["P_c"], "rated P_core per-harmonic [W]": r["P_c_harm"],
                "rated fundamental [A]": r["I_1"], "needed h on core surface [W/m2K]": r["h_required"],
                "exposed core surface [m2]": d["A_core_exposed"],
                "rated T_core estimate [°C]": p.T_AMB_DESIGN + r["P_c"] / (p.H_CORE * d["A_core_exposed"]),
                "design hot spot at the rated point [°C]": kc["theta_hs_design"],
                "rated hot-spot rise [K]": kc["dT_hs_rated"],
                "life at the rated point [years]": CF.inductor_life_hours(kc["theta_hs_design"], kc) / p.HOURS_PER_YEAR,
                "strand limit frequency at rated hot spot [kHz]": CF.strand_limit_frequency(p.THETA_HS_RATED, p) / 1e3,
            }
        return pd.DataFrame(rows)

    # =====================================================================
    # 8. Capacitor bank                              [IEC61071], [B3237X], [WB14]
    # =====================================================================

    @staticmethod
    def tan_delta_0(p):
        """
        Dielectric part of tan d:  tan d = tan d0 + R_s w C, at the datasheet frequency.   [IEC61071] 3.38
        From the datasheet R_s: the calibration K_CAL changes the resistive part only.
        """
        td0 = p.TAN_D - p.RS_20_DATASHEET * 2.0 * np.pi * p.F_TAN_D * p.C_CAN_R
        if td0 <= 0.0:
            raise ValueError(f"tan_delta_0 = {td0:.3e} <= 0: R_s, C and tan delta are inconsistent.")
        return td0

    @staticmethod
    def rs_at(T_hs, p):
        """R_s at hot spot T_hs, linear through R_s(20 °C) and 1.25 R_s(20 °C) at 85 °C.       [B3237X] p.29"""
        alpha = (p.RS_FACTOR_HS - 1.0) / (p.T_HS_MAX - p.T_RS_REF)
        return p.RS_20 * (1.0 + alpha * (T_hs - p.T_RS_REF))

    @staticmethod
    def capacitor_thermal_resistance(p):
        """
        Hot spot to ambient: at I_max and the largest ambient the hot spot reaches its limit.
        I_max is rated at high frequency, where the loss is resistive only:
            R_th = (T_hs,max - T_amb,max) / (I_max^2 R_s(T_hs,max))                     [B3237X] p.25, p.29
        With the calibrated R_s = K_CAL R_s,ds and I_max = I_max,ds / K_CAL this is K_CAL R_th,ds.
        """
        return (p.T_HS_MAX - p.T_AMB_MAX) / (p.I_MAX ** 2 * Calculation_functions_class.rs_at(p.T_HS_MAX, p))

    @staticmethod
    def capacitor_curve_points(points):
        """Lifetime-curve points flattened to T [°C], V / V_RMS [-], L [h]."""
        T, V, L = [], [], []
        for vr, d in points.items():
            T += list(d["T"])
            V += [vr] * len(d["T"])
            L += list(d["L"])
        return np.array(T, float), np.array(V, float), np.array(L, float)

    @staticmethod
    def capacitor_life(T_hs, V_ratio, Ea, n, L0, p):
        """L = L0 (V / V_RMS)^(-n) exp(Ea / k_B (1/T - 1/T0)), T in K.                       [WB14] Eq. (1)"""
        with np.errstate(divide="ignore"):
            return L0 * np.asarray(V_ratio, float) ** (-n) * np.exp(
                Ea / p.K_B * (1.0 / (np.asarray(T_hs, float) + 273.15) - 1.0 / (p.T0_REF + 273.15)))

    @staticmethod
    def capacitor_constants(p):
        """
        Least-squares fits to the lifetime curves, once per run:
          Arrhenius x inverse power law, ln L = ln L0 + Ea/k_B (1/T - 1/T0) - n ln(V/V_RMS)  [WB14] Eq. (1)
          comparison law with a constant halving step, ln L = ln L0 + (T0 - T)/A - n ln(V/V_RMS)
                                                                             [WB14] Eq. (2), [Zhou19] Eq. (7)
        plus the thermal resistance and tan d0.
        """
        CF = Calculation_functions_class
        T, V, L = CF.capacitor_curve_points(p.LIFETIME_POINTS)
        TK, T0K = T + 273.15, p.T0_REF + 273.15
        X = np.column_stack([np.ones_like(T), (1.0 / TK - 1.0 / T0K) / p.K_B, -np.log(V)])
        (ln_L0, Ea, n), *_ = np.linalg.lstsq(X, np.log(L), rcond=None)
        L0 = np.exp(ln_L0)
        err = np.max(np.abs(CF.capacitor_life(T, V, Ea, n, L0, p) / L - 1.0))

        Xe = np.column_stack([np.ones_like(T), p.T0_REF - T, -np.log(V)])
        (ln_L0e, inv_A, n_e), *_ = np.linalg.lstsq(Xe, np.log(L), rcond=None)
        A, L0_e = 1.0 / inv_A, np.exp(ln_L0e)
        err_e = np.max(np.abs(L0_e * V ** (-n_e) * np.exp((p.T0_REF - T) / A) / L - 1.0))
        return {"Ea": Ea, "n": n, "L0": L0, "err": err, "A": A, "n_e": n_e, "L0_e": L0_e, "err_e": err_e,
                "n_in_range": bool(p.N_RANGE_WB[0] <= n <= p.N_RANGE_WB[1]),
                "Rth": CF.capacitor_thermal_resistance(p), "td0": CF.tan_delta_0(p)}

    @staticmethod
    def assess_capacitor(op, m, T_amb, p, fundamental_only=False):
        """
        Losses, hot spot, lifetime and utilisation of ONE can at one operating point
        (bank of N_PARALLEL cans per phase, current shared equally).
            P = sum V_h^2 w_h C tan d0 + sum I_h^2 R_s(T_hs)                                [IEC61071] 3.38
            T_hs = T_amb + R_th P, R_s iterated with T_hs                                    [B3237X] p.29
            L = L0 (V_rms/V_RMS)^(-n) exp(Ea/k_B (1/T_hs - 1/T0))                           [WB14] Eq. (1)
        Rating checks: V_peak <= V_N, I_rms <= I_max, T_hs <= T_hs,max.                   [B3237X] p.3, p.16, p.24
        """
        CF = Calculation_functions_class
        keep = op["h"] <= p.H_MAX_COMPONENTS
        h = op["h"][keep]
        f = h * p.F_GRID
        Ipk = np.abs(op["phasors"]["I_C"][keep])
        Vpk = np.abs(op["phasors"]["V_C"][keep])
        if fundamental_only:
            Ipk = np.where(h == 1, Ipk, 0.0)
            Vpk = np.where(h == 1, Vpk, 0.0)
        n_act = p.N_PARALLEL
        C_can = op["C"] / n_act
        I_h = Ipk / np.sqrt(2.0) / n_act
        V_h = Vpk / np.sqrt(2.0)
        I_can = np.sqrt(np.sum(I_h ** 2))
        V_rms = np.sqrt(np.sum(V_h ** 2))
        V_peak = Vpk[h == 1][0] if fundamental_only else np.max(np.abs(op["wave"]["V_C"]))

        P_D = np.sum(V_h ** 2 * 2.0 * np.pi * f * C_can * m["td0"])
        I2 = np.sum(I_h ** 2)
        T_hs = T_amb
        for it in range(1, p.CAP_ITER_MAX + 1):
            T_new = T_amb + m["Rth"] * (P_D + I2 * CF.rs_at(T_hs, p))
            if abs(T_new - T_hs) < p.CAP_ITER_TOL:
                T_hs = T_new
                break
            T_hs = T_new
        else:
            raise RuntimeError(f"Capacitor hot spot did not converge in {p.CAP_ITER_MAX} steps.")
        Rs = CF.rs_at(T_hs, p)
        P_R = I2 * Rs
        V_ratio = V_rms / p.V_RMS_R
        life = CF.capacitor_life(T_hs, V_ratio, m["Ea"], m["n"], m["L0"], p)
        life_e = m["L0_e"] * V_ratio ** (-m["n_e"]) * np.exp((p.T0_REF - T_hs) / m["A"])
        return {
            "C per can [uF]": C_can * 1e6,
            "I per can [A]": I_can,
            "fundamental [A]": I_h[h == 1][0],
            "ripple [A]": np.sqrt(np.sum(I_h[h > 1] ** 2)),
            "V_rms [V]": V_rms,
            "V_peak [V]": V_peak,
            "I / I_max [-]": I_can / p.I_MAX,
            "V_rms / V_RMS [-]": V_ratio,
            "V_peak / V_N [-]": V_peak / p.V_N,
            "utilisation [-]": max(I_can / p.I_MAX, V_peak / p.V_N, T_hs / p.T_HS_MAX),
            "Rs at hot spot [mOhm]": Rs * 1e3,
            "P_D dielectric [W]": P_D,
            "P_R resistive [W]": P_R,
            "P total [W]": P_D + P_R,
            "T_hs [°C]": T_hs,
            "T_hs margin to 85 °C [K]": p.T_HS_MAX - T_hs,
            "Life to 3 % [h]": life,
            "Life, exponential law [h]": life_e,
        }

    @staticmethod
    def capacitor_off(T_amb, p):
        """Can with the inverter off (filter disconnected): no voltage, no loss, no wear-out."""
        keys = ["I per can [A]", "fundamental [A]", "ripple [A]", "V_rms [V]", "V_peak [V]", "I / I_max [-]",
                "V_rms / V_RMS [-]", "V_peak / V_N [-]", "P_D dielectric [W]", "P_R resistive [W]", "P total [W]"]
        out = {k: 0.0 for k in keys}
        out.update({"C per can [uF]": p.C_NOM * p.CAPACITOR_RATING / p.N_PARALLEL * 1e6,
                    "utilisation [-]": T_amb / p.T_HS_MAX,
                    "Rs at hot spot [mOhm]": Calculation_functions_class.rs_at(T_amb, p) * 1e3,
                    "T_hs [°C]": T_amb, "T_hs margin to 85 °C [K]": p.T_HS_MAX - T_amb,
                    "Life to 3 % [h]": np.inf, "Life, exponential law [h]": np.inf})
        return out

    # =====================================================================
    # 9. Lifetime over the mission profile                                     [Min45]
    # =====================================================================

    @staticmethod
    def miners_rule_lifetime(L_hours, counts, p):
        """
        Miner's rule over the profile. Unique operating point i occurs counts_i times, each for
        SECONDS_PER_SAMPLE:
            D = sum_i counts_i dt / L_i     (damage of one pass of the profile)
            life = T_profile / D             (profile repeated until D = 1)                  [Min45]
        Infinite lives (inverter off for the capacitor) add no damage.
        Returns dict: damage per profile [-], profile [h], life [h], life [years].
        """
        L = np.asarray(L_hours, float)
        w = np.asarray(counts, float) * p.SECONDS_PER_SAMPLE / 3600.0
        D = np.sum(w / L)
        T_prof = np.sum(w)
        life = T_prof / D if D > 0 else np.inf
        return {"damage per profile [-]": D, "profile [h]": T_prof,
                "life [h]": life, "life [years]": life / p.HOURS_PER_YEAR}

    # =====================================================================
    # 10. Reliability: Monte Carlo and Weibull                          [Nov], [Mad]
    # =====================================================================
    #
    # Monte Carlo with static parameters [Nov] Sec. IV-A. Every Monte Carlo sample is one
    # unit whose parameters stay the same over the whole profile; its life follows from
    # Miner's rule over the profile. Varied, each normal with relative standard deviation
    # MC_SIGMA, independently:
    #   inductor:   hot-spot rise, normal life at the rated hot spot, Arrhenius slope b
    #   capacitor:  hot-spot rise, L0, Ea, n
    # The life laws are written anchored at their reference points (rated hot spot; T0 and
    # V_RMS), so the varied constants act around them. The same random numbers are used in
    # every run (seeds), so differences between runs come from the stress only.

    _MC_DRAWS = {}

    @staticmethod
    def mc_factors(seed, n_par, p):
        """Factors max(1 + sigma z, MC_FLOOR), z standard normal, array (MC_RUNS, n_par)."""
        key = (seed, n_par, p.MC_RUNS)
        draws = Calculation_functions_class._MC_DRAWS
        if key not in draws:
            draws[key] = np.random.default_rng(seed).standard_normal((p.MC_RUNS, n_par))
        return np.maximum(1.0 + p.MC_SIGMA * draws[key], p.MC_FLOOR)

    @staticmethod
    def _mc_profile_lives(life_fn, w, T_profile_h, p):
        """
        Miner's rule for MC_RUNS units at once: life = T_profile / sum_i w_i / L_i.        [Min45]
        life_fn(sl) returns the lives [h] of all units at the operating points sl, array
        (MC_RUNS, len(sl)); w [h] is the time spent at each point. Worked in chunks of
        MC_CHUNK numbers to bound the memory. Returns lives [years].
        """
        D = np.zeros(p.MC_RUNS)
        step = max(1, int(p.MC_CHUNK // p.MC_RUNS))
        for s in range(0, w.size, step):
            sl = slice(s, min(s + step, w.size))
            D += np.sum(w[sl][None, :] / life_fn(sl), axis=1)
        with np.errstate(divide="ignore"):
            return T_profile_h / D / p.HOURS_PER_YEAR

    @staticmethod
    def mc_lives_inductor(name, theta_hs, T_amb, counts, kc, p):
        """
        Lives [years] of one inductor over the profile, MC_RUNS units:
            t = L_n exp(b (1/T - 1/T_R)),  T = T_amb + rise f_1,  L_n = 180 000 h f_2,  b = b f_3   [C96], [Nov]
        theta_hs, T_amb, counts: one value per unique operating point.
        """
        offset = sorted(p.INDUCTORS).index(name)
        f = Calculation_functions_class.mc_factors(p.MC_SEED_IND + 1000 * offset, 3, p)
        T_amb = np.asarray(T_amb, float)
        rise = np.asarray(theta_hs, float) - T_amb
        T_R = p.THETA_HS_RATED + 273.15

        def life_fn(sl):
            T = T_amb[sl][None, :] + rise[sl][None, :] * f[:, 0:1] + 273.15
            return p.LIFE_NORMAL_H * f[:, 1:2] * np.exp(kc["b"] * f[:, 2:3] * (1.0 / T - 1.0 / T_R))

        w = np.asarray(counts, float) * p.SECONDS_PER_SAMPLE / 3600.0
        return Calculation_functions_class._mc_profile_lives(life_fn, w, np.sum(w), p)

    @staticmethod
    def mc_lives_capacitor(T_hs, T_amb, V_ratio, counts, m, p):
        """
        Lives [years] of one can over the profile, MC_RUNS units:
            L = L0 f_2 (V/V_RMS)^(-n f_4) exp(Ea f_3 / k_B (1/T - 1/T0)),  T = T_amb + rise f_1   [WB14], [Nov]
        The voltage is not varied: the grid and the operating point set it, the same for every
        can of a phase. Points with V = 0 (inverter off) add no damage.
        """
        f = Calculation_functions_class.mc_factors(p.MC_SEED_CAP, 4, p)
        V = np.asarray(V_ratio, float)
        on = V > 0
        w_all = np.asarray(counts, float) * p.SECONDS_PER_SAMPLE / 3600.0
        T_amb, T_hs, V, w = np.asarray(T_amb, float)[on], np.asarray(T_hs, float)[on], V[on], w_all[on]
        rise = T_hs - T_amb
        T0 = p.T0_REF + 273.15

        def life_fn(sl):
            T = T_amb[sl][None, :] + rise[sl][None, :] * f[:, 0:1] + 273.15
            return (m["L0"] * f[:, 1:2] * V[sl][None, :] ** (-m["n"] * f[:, 3:4])
                    * np.exp(m["Ea"] * f[:, 2:3] / p.K_B * (1.0 / T - 1.0 / T0)))

        # damage from the points in operation, profile length from all points
        return Calculation_functions_class._mc_profile_lives(life_fn, w, np.sum(w_all), p)

    @staticmethod
    def weibull_fit(t, x):
        """
        Two-parameter Weibull F(t) = 1 - exp(-(t/eta)^beta) through two percentiles of the
        samples, the 63.2 % point (eta) and the B_x point:                    [Mad] Eq. (14)-(18), [Nov] Eq. (7)
            beta = ln(-ln(1 - x/100)) / ln(B_x / eta)
        The Monte Carlo lives are close to lognormal; a fit over the whole sample would follow the
        long upper tail and misplace B_x. Returns (eta, beta) in the unit of t.
        """
        t = np.asarray(t, float)
        t = t[np.isfinite(t) & (t > 0)]
        if t.size < 2:
            return np.inf, np.nan
        eta = np.percentile(t, 100.0 * (1.0 - np.exp(-1.0)))
        bx = np.percentile(t, x)
        return eta, np.log(-np.log(1.0 - x / 100.0)) / np.log(bx / eta)

    @staticmethod
    def reliability(t, eta, beta, n=1):
        """R(t) = exp(-n (t/eta)^beta): one unit (n = 1) or n identical units in series.     [Nov] Eq. (8)-(9)"""
        return np.exp(-n * (np.asarray(t, float) / eta) ** beta)

    @staticmethod
    def b_life(eta, beta, x, n=1):
        """B_x life: time at which x % of the units (or of the n-unit series groups) have failed."""
        return eta * n ** (-1.0 / beta) * (-np.log(1.0 - x / 100.0)) ** (1.0 / beta)

    @staticmethod
    def group_reliability(lives_y, n_group, p):
        """
        Weibull parameters and B_x lives of one unit and of n_group identical units in series
        (any failure ends the group):  eta_group = eta n^(-1/beta).                  [Mad] Eq. (19)
        The B_x of the group read directly from the samples is kept as a check of the fit.
        """
        CF = Calculation_functions_class
        x = p.B_PERCENT
        eta, beta = CF.weibull_fit(lives_y, x)
        bx = f"B{x:g}"
        q = 100.0 * (1.0 - (1.0 - x / 100.0) ** (1.0 / n_group))       # one unit's % at the group's B_x
        lv = np.asarray(lives_y, float)
        return {"MC eta [years]": eta, "MC beta [-]": beta,
                f"MC {bx} [years]": CF.b_life(eta, beta, x),
                "MC life 5 % [years]": np.percentile(lv, 5.0),
                "MC life median [years]": np.percentile(lv, 50.0),
                "MC life 95 % [years]": np.percentile(lv, 95.0),
                f"MC eta group of {n_group} [years]": eta * n_group ** (-1.0 / beta),
                f"MC {bx} group of {n_group} [years]": CF.b_life(eta, beta, x, n=n_group),
                f"MC {bx} group of {n_group} from samples [years]": np.percentile(lv, q)}

    @staticmethod
    def capacitor_reference_reliability(life_years, p):
        """
        Comparison with tested Weibull shapes: the deterministic life taken as eta,
        beta = 5.13 [Zhou20] and the film range [Gal], bank of N_CANS in series.
        """
        CF = Calculation_functions_class
        bx = f"B{p.B_PERCENT:g}"
        out = {f"Ref {bx} bank, beta {p.BETA_REF_CAP:g} [years]":
               CF.b_life(life_years, p.BETA_REF_CAP, p.B_PERCENT, n=p.N_CANS)}
        for b in p.BETA_FILM:
            out[f"Ref {bx} bank, beta {b:g} [years]"] = CF.b_life(life_years, b, p.B_PERCENT, n=p.N_CANS)
        return out

    @staticmethod
    def filter_b_life(groups, x):
        """
        B_x life of the whole filter, every unit in series (any failure ends the filter):
            R_filter(t) = prod_k exp(-n_k (t/eta_k)^beta_k),  solved for R_filter = 1 - x/100.  [Nov] Eq. (9)
        groups: [(eta, beta, n), ...] in years.
        """
        target = -np.log(1.0 - x / 100.0)
        g = [(e, b, n) for e, b, n in groups if np.isfinite(e) and np.isfinite(b)]
        if not g:
            return np.inf
        fn = lambda t: sum(n * (t / e) ** b for e, b, n in g) - target
        hi = min(Calculation_functions_class.b_life(e, b, x, n) for e, b, n in g)
        return brentq(fn, hi * 1e-9, hi * (1 + 1e-12))

    @staticmethod
    def filter_b_life_from_samples(lives, x, seed=0):
        """
        Check of filter_b_life without the Weibull fit: every unit of the filter gets an
        independent resample of its component's Monte Carlo lives; the filter fails with its
        first unit; B_x is the x % point of the filter lives.
        lives: [(lives_y array, n_units), ...].
        """
        rng = np.random.default_rng(seed)
        first = None
        for lv, n in lives:
            lv = np.asarray(lv, float)
            for _ in range(int(n)):
                draw = rng.permutation(lv)
                first = draw if first is None else np.minimum(first, draw)
        return np.percentile(first, x)

    @staticmethod
    def reliability_curves(t_years, groups):
        """
        R(t) of every group and of the filter, for the figures.
        groups: {label: (eta, beta, n)}. Returns DataFrame indexed by t [years].
        """
        CF = Calculation_functions_class
        t = np.asarray(t_years, float)
        df = pd.DataFrame(index=pd.Index(t, name="t [years]"))
        R_f = np.ones_like(t)
        for label, (e, b, n) in groups.items():
            R = CF.reliability(t, e, b, n) if np.isfinite(e) else np.ones_like(t)
            df[label] = R
            R_f = R_f * R
        df["Filter"] = R_f
        return df

    # =====================================================================
    # 11. Parameter drift of the capacitors                                    [Min45]
    # =====================================================================
    # Every drifting capacitor parameter follows the damage D of the can (0 new, 1 end of life):
    #     p(D) = p0 (1 + eol D^m)                                      (Input_parameters section 8b)
    # C is part of the filter, so the filter is solved electrically and thermally at DRIFT_LEVELS capacitor
    # states (drift_state); hot spots and voltages are linear in D between them (interp_levels).
    # Within a damage step of the cans the state is held: the step lasts dD times the life of the can in
    # that state, and the life of the can is the sum over the steps (midpoint rule),
    #     L_C = sum_k dD L_C(D_k)
    # The inductors age along the same path in time: in step k they collect dt_k / L_n(D_k) of damage, and
    # their life is the time at which that sum reaches 1 (after the last step the end state is held).
    # Without drift every life is the life of Miner's rule.

    @staticmethod
    def drift_active(p):
        """True when the drift is switched on and at least one parameter drifts."""
        return bool(getattr(p, "DRIFT", False)) and any(d["on"] for d in p.DRIFT_PARAMETERS.values())

    @staticmethod
    def drift_factor(name, D, p):
        """Relative value p(D) / p0 = 1 + eol D^m of one parameter; 1 when it does not drift."""
        D = np.asarray(D, float)
        d = p.DRIFT_PARAMETERS.get(name)
        if not (Calculation_functions_class.drift_active(p) and d and d["on"]):
            return np.ones_like(D)
        return 1.0 + d["eol"] * D ** d["m"]

    @staticmethod
    def drift_grid(p):
        """Midpoints D_k and width dD of the DRIFT_STEPS damage steps."""
        n = max(1, int(p.DRIFT_STEPS))
        return (np.arange(n) + 0.5) / n, 1.0 / n

    @staticmethod
    def drift_levels(p):
        """Capacitor damage states that are solved, D = 0 ... 1."""
        return np.linspace(0.0, 1.0, max(2, int(p.DRIFT_LEVELS)))

    @staticmethod
    def drift_state(p, m, D):
        """
        Inputs and capacitor constants of the filter with its cans at damage D: a copy of p with
        CAPACITOR_RATING x C(D)/C0 and RS_20 x R_s(D)/R_s0, and of m with Rth x R_th(D)/R_th0.
        """
        CF = Calculation_functions_class
        q = copy.copy(p)
        q.CAPACITOR_RATING = p.CAPACITOR_RATING * float(CF.drift_factor("C", D, p))
        q.RS_20 = p.RS_20 * float(CF.drift_factor("R_S", D, p))
        mm = dict(m)
        mm["Rth"] = m["Rth"] * float(CF.drift_factor("R_TH", D, p))
        return q, mm

    @staticmethod
    def interp_levels(levels, A, D):
        """Values at damage D, linear between the solved levels. A: (n_levels, n_points)."""
        A = np.asarray(A, float)
        j = int(np.clip(np.searchsorted(levels, D, side="right") - 1, 0, len(levels) - 2))
        w = (D - levels[j]) / (levels[j + 1] - levels[j])
        return A[j] * (1.0 - w) + A[j + 1] * w

    @staticmethod
    def first_crossing(t, D_cum, L_step, L_end):
        """
        Time at which a damage sum reaches 1. t (K+1,) step ends [years]; D_cum (K+1, R) damage at them;
        L_step (K, R) life in each step [years]; L_end (R,) life in the end state, held after the last step.
        """
        hit = D_cum[1:] >= 1.0
        k = np.argmax(hit, axis=0)
        r = np.arange(D_cum.shape[1])
        with np.errstate(invalid="ignore"):
            t_hit = t[k] + (1.0 - D_cum[k, r]) * L_step[k, r]
            t_end = t[-1] + (1.0 - D_cum[-1]) * L_end
        return np.where(hit.any(axis=0), t_hit, t_end)

    @staticmethod
    def drift_lifetime(levels, T, V_C, cnt, T_amb, kc, m, p):
        """
        Lives of the filter components with capacitor drift.
        levels   solved capacitor damage states (drift_levels)
        T        {"L1", "C", "L2": hot spots, array (n_levels, n_points)} at the levels
        V_C      capacitor voltage / V_RMS_R, (n_levels, n_points); 0 where the inverter is off
        cnt      samples per operating point; T_amb per operating point
        Returns dict:
          summary  {component: life without and with drift, change, time the hot-spot limit is reached}
          path     DataFrame over the life of the cans: D, time, parameter changes, largest hot spots,
                   damage of L1 and L2
          lives    {component: Monte Carlo lives with drift [years]} (MONTE_CARLO only); the inductors follow
                   the time path of the nominal cans
        """
        CF = Calculation_functions_class
        D_mid, dD = CF.drift_grid(p)
        on = np.asarray(V_C[0], float) > 0
        cnt = np.asarray(cnt, float)
        T_amb = np.asarray(T_amb, float)
        lim = {"L1": p.INS_CLASS, "L2": p.INS_CLASS, "C": p.T_HS_MAX}

        def Tx(n, D):
            return CF.interp_levels(levels, T[n], D)

        def Vx(D):
            return CF.interp_levels(levels, V_C, D)

        def life_years(n, D):
            if n == "C":
                with np.errstate(divide="ignore", over="ignore"):
                    L = CF.capacitor_life(Tx(n, D), Vx(D), m["Ea"], m["n"], m["L0"], p)
                L = np.where(on, L, np.inf)
            else:
                L = CF.inductor_life_hours(Tx(n, D), kc)
            return CF.miners_rule_lifetime(L, cnt, p)["life [years]"]

        # Nominal can: time path of its damage
        dt = dD * np.array([life_years("C", D) for D in D_mid])
        t = np.r_[0.0, np.cumsum(dt)]
        D_path = np.r_[0.0, (np.arange(D_mid.size) + 1) * dD]
        path = pd.DataFrame({"D of the cans [-]": D_path, "time [years]": t})
        for name in p.DRIFT_PARAMETERS:
            path[f"{name} change [%]"] = 100 * (CF.drift_factor(name, D_path, p) - 1.0)
        for n in ("C", "L1", "L2"):
            path[f"{n} T_hs max [°C]"] = [float(np.max(Tx(n, D)[on])) if on.any() else np.nan for D in D_path]

        summary = {"C": {"Life, no drift [years]": life_years("C", 0.0), "Life, with drift [years]": float(t[-1])}}
        for n in ("L1", "L2"):
            Ln = np.array([life_years(n, D) for D in D_mid])
            with np.errstate(divide="ignore"):
                D_n = np.r_[0.0, np.cumsum(dt / Ln)]
            path[f"{n} damage [-]"] = D_n
            life = CF.first_crossing(t, D_n[:, None], Ln[:, None], np.array([life_years(n, 1.0)]))[0]
            summary[n] = {"Life, no drift [years]": life_years(n, 0.0), "Life, with drift [years]": float(life)}
        for n in ("L1", "C", "L2"):
            s = summary[n]
            s["Life change by drift [%]"] = (100 * (s["Life, with drift [years]"] / s["Life, no drift [years]"] - 1.0)
                                             if np.isfinite(s["Life, no drift [years]"]) else np.nan)
            Tmax = path[f"{n} T_hs max [°C]"].to_numpy(float)
            over = np.flatnonzero(Tmax > lim[n])
            if over.size == 0:
                t_lim = np.inf
            elif over[0] == 0:
                t_lim = 0.0
            else:
                k = over[0]
                t_lim = float(np.interp(lim[n], [Tmax[k - 1], Tmax[k]], [t[k - 1], t[k]]))
            s["Hot-spot limit reached after [years]"] = t_lim
        for name, d in p.DRIFT_PARAMETERS.items():
            summary["C"][f"{name} change at end of life [%]"] = float(path[f"{name} change [%]"].iloc[-1])

        lives = {}
        if p.MONTE_CARLO:
            lives["C"] = sum(dD * CF.mc_lives_capacitor(Tx("C", D), T_amb, Vx(D), cnt, m, p) for D in D_mid)
            for n in ("L1", "L2"):
                Lk = np.array([CF.mc_lives_inductor(n, Tx(n, D), T_amb, cnt, kc, p) for D in D_mid])
                D_cum = np.vstack([np.zeros(Lk.shape[1]), np.cumsum(dt[:, None] / Lk, axis=0)])
                L_end = CF.mc_lives_inductor(n, Tx(n, 1.0), T_amb, cnt, kc, p)
                lives[n] = CF.first_crossing(t, D_cum, Lk, L_end)
        return {"summary": summary, "path": path, "lives": lives}
