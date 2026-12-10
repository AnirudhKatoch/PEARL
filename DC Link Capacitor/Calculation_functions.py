"""
Calculation_functions.py

All physics of the DC-link capacitor lifetime and reliability module of PEARL. Every function
is a static method of Calculation_functions_class. The inputs come from Input_parameters_class
(passed as `p` where a function needs many of them), mother_function.py runs the chain over
the mission profile, and Plotting_function.py draws the figures.

Chain for one operating point (P, Q at the inverter AC terminals, grid voltage VG_LL,
DC-link voltage VDC, ambient T_amb):

  1. Inverter operating point
       phase current      I_N = S / (3 V_ph)
       displacement       phi = atan2(Q, P), cos(phi) = P / S
       modulation index   M = sqrt(2) V_ph / (V_DC / 2)                                    [KR06] Eq. (5)
  2. DC-link current
       mean               I_avg = 3/4 sqrt(2) I_N M cos(phi) = P / V_DC                    [KR06] Eq. (14)
       ripple (rms)       I_C = I_N sqrt(2M [sqrt(3)/(4 pi) + cos^2(phi)(sqrt(3)/pi - 9M/16)])   [KR06] Eq. (28)
       DC-source ripple   added in quadrature                                              [KR06] Eq. (25)
  3. One can             I_can = I_C / N_PARALLEL, V_can = V_DC / N_SERIES
       loss               P = I_can^2 ESR
       hot spot           T_HS = T_A + P R_th                                              [B25694M] p.16
       life               L = L_REF (V/V_REF)^-n exp(Ea/k_B (1/T_HS - 1/T_REF)),
                          Ea and n fitted to the datasheet curves                         [WB14] Eq. (1), [B25694M] p.13
  4. Mission profile      Miner's rule over the samples                                    [Min45]
  5. Reliability          Monte Carlo with static parameters over the whole profile,
                          Weibull fit, the bank as N_CANS cans in series                   [Nov], [Mad]
  6. Drift (optional)     parameters follow the damage D, p(D) = p0 (1 + eol D^m), and the life is
                          L = sum_k dD L(D_k) over the damage steps                        [Min45]

Temperatures in °C, lifetimes in hours unless the name says years.
The source keys ([KR06], [B25694M], ...) are listed in Input_parameters.py.
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator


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
        if p.PROFILE_SIZE == 0:
            raise ValueError("The mission profile is empty.")
        for name, x in (("P_in", p.P), ("Q_in", p.Q), ("T_amb_in", p.T_AMB),
                        ("VG_LL_in", p.VG_LL), ("VDC_in", p.VDC)):
            if not np.all(np.isfinite(x)):
                raise ValueError(f"{name} contains NaN or inf at samples {np.flatnonzero(~np.isfinite(x))[:10]}.")
        if p.SECONDS_PER_SAMPLE <= 0:
            raise ValueError("seconds_per_sample must be positive.")
        if np.any(p.VG_LL <= 0) or np.any(p.VDC <= 0):
            raise ValueError("VG_LL and VDC must be positive in every sample.")
        if p.MODULATION not in p.M_MAX:
            raise ValueError(f"MODULATION must be one of {list(p.M_MAX)}.")
        if p.N_PHASES != 3:
            raise ValueError("The ripple model [KR06] is for a three-phase, three-wire inverter (N_PHASES = 3).")

        warnings = []
        over = np.flatnonzero(p.S > p.S_RATED * (1.0 + 1e-9))
        if over.size:
            warnings.append(f"S above the rating {p.S_RATED:.4g} VA at {over.size} samples (largest {p.S.max():.4g} VA).")
        hot = np.flatnonzero(p.T_AMB > p.T_UPPER)
        if hot.size:
            warnings.append(f"T_amb above the upper category temperature {p.T_UPPER:.0f} °C at {hot.size} samples "
                            f"(largest {p.T_AMB.max():.1f} °C).                                 [B25694M] p.3")
        cold = np.flatnonzero(p.T_AMB < p.T_MIN)
        if cold.size:
            warnings.append(f"T_amb below the lower category temperature {p.T_MIN:.0f} °C at {cold.size} samples. "
                            f"[B25694M] p.3")
        return warnings

    @staticmethod
    def unique_operating_points(p):
        """
        Samples with the same rounded P, Q, T_amb, VG_LL and VDC are evaluated once.

        Returns
        -------
        points : DataFrame, one row per unique point: P [W], Q [var], T_amb [°C], VG_LL [V],
                 VDC [V], off, count
        inverse : array, profile sample -> row of points
        """
        P = np.round(p.P / p.P_ROUND) * p.P_ROUND
        Q = np.round(p.Q / p.Q_ROUND) * p.Q_ROUND
        T = np.round(p.T_AMB / p.T_AMB_ROUND) * p.T_AMB_ROUND
        VG = np.round(p.VG_LL / p.V_ROUND) * p.V_ROUND
        VDC = np.round(p.VDC / p.V_ROUND) * p.V_ROUND
        off = (p.S < p.S_OFF).astype(float)
        keys = np.column_stack([P, Q, T, VG, VDC, off])
        uniq, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        points = pd.DataFrame({"P [W]": uniq[:, 0], "Q [var]": uniq[:, 1], "T_amb [°C]": uniq[:, 2],
                               "VG_LL [V]": uniq[:, 3], "VDC [V]": uniq[:, 4],
                               "off": uniq[:, 5].astype(bool), "count": counts})
        return points, np.asarray(inverse).ravel()

    # =====================================================================
    # 2. Inverter operating point and DC-link current                      [KR06]
    # =====================================================================

    @staticmethod
    def inverter_operating_point(P, Q, VG_LL, VDC):
        """
        Phase current, displacement and modulation index of a three-phase inverter.
            S = sqrt(P^2 + Q^2),  I_N = S / (3 V_ph)
            phi = atan2(Q, P)          angle of the current against the voltage; > 0 capacitive
                                       (current leading, Q injected), < 0 inductive
            M = sqrt(2) V_ph / (V_DC / 2)                                                  [KR06] Eq. (5)
        The inverter voltage is taken equal to the grid voltage: the fundamental drop across the
        AC filter is neglected (below 10 % by design of the LCL filter module).          [ASSUMED]
        All inputs are arrays of the same length (or scalars); no input is modified.
        """
        P, Q = np.asarray(P, float), np.asarray(Q, float)
        V_ph = np.asarray(VG_LL, float) / np.sqrt(3.0)
        S = np.hypot(P, Q)
        I_N = S / (3.0 * V_ph)
        phi = np.arctan2(Q, P)
        with np.errstate(divide="ignore", invalid="ignore"):
            cos_phi = np.where(S > 0, P / S, 1.0)
        M = 2.0 * np.sqrt(2.0) * V_ph / np.asarray(VDC, float)
        return {"S [VA]": S, "V_ph [V]": V_ph, "I_N [A]": I_N, "phi [rad]": phi,
                "cos_phi [-]": cos_phi, "M [-]": M}

    @staticmethod
    def dc_link_mean_current(I_N, M, cos_phi):
        """
        Mean inverter input current, I_avg = 3/4 I_N,peak M cos(phi) = P / V_DC.           [KR06] Eq. (14)
        Used as a power-balance check of the operating point.
        """
        return 0.75 * np.sqrt(2.0) * np.asarray(I_N, float) * np.asarray(M, float) * np.asarray(cos_phi, float)

    @staticmethod
    def dc_link_ripple_current(I_N, M, cos_phi):
        """
        RMS ripple current of the DC-link capacitor caused by the inverter:
            I_C = I_N,rms sqrt( 2M [ sqrt(3)/(4 pi) + cos^2(phi) (sqrt(3)/pi - 9M/16) ] )    [KR06] Eq. (28)
        cos^2(phi): the same for both power directions. Valid in the linear range
        M <= 2/sqrt(3); sinusoidal phase currents and constant V_DC assumed.             [KR06] Sec. 2-5
        """
        M = np.asarray(M, float)
        c2 = np.asarray(cos_phi, float) ** 2
        radicand = 2.0 * M * (np.sqrt(3.0) / (4.0 * np.pi) + c2 * (np.sqrt(3.0) / np.pi - 9.0 * M / 16.0))
        return np.asarray(I_N, float) * np.sqrt(np.maximum(radicand, 0.0))

    @staticmethod
    def bank_stress(op, p):
        """
        Current and voltage of one can. The ripple current of the DC source is uncorrelated with
        the inverter-side ripple and added in quadrature.                                [KR06] Eq. (25)
            I_C,total = sqrt(I_C^2 + I_DC_SOURCE^2),  I_can = I_C,total / N_PARALLEL
            V_can = V_DC / N_SERIES
        """
        I_C = Calculation_functions_class.dc_link_ripple_current(op["I_N [A]"], op["M [-]"], op["cos_phi [-]"])
        I_tot = np.sqrt(I_C ** 2 + p.I_DC_SOURCE_RMS ** 2)
        return {"I_C inverter [A]": I_C, "I_C total [A]": I_tot,
                "I per can [A]": I_tot / p.N_PARALLEL, "V per can [V]": op["VDC [V]"] / p.N_SERIES}

    # =====================================================================
    # 3. Losses, hot spot and ratings of one can                       [B25694M]
    # =====================================================================

    @staticmethod
    def can_loss(I_can, p):
        """Ripple loss of one can, P = I_rms^2 ESR (leakage not modelled, see Input section 6b)."""
        return np.asarray(I_can, float) ** 2 * p.ESR

    @staticmethod
    def hot_spot(T_amb, P_loss, p, rise_factor=1.0):
        """T_HS = T_A + I_rms^2 ESR R_th.                                                   [B25694M] p.16"""
        return np.asarray(T_amb, float) + rise_factor * np.asarray(P_loss, float) * p.R_TH

    @staticmethod
    def max_current(T_amb, p):
        """
        Largest continuous rms current per can at ambient T_amb:
            120 A at <= 60 °C and 115 A at 70 °C, linear between                            [B25694M] p.4, p.11
            and never above the thermal limit sqrt((T_HS,max - T_A) / (ESR R_th)),
            which takes over above 70 °C and reaches 0 at T_A = 85 °C.                   [B25694M] p.16
        """
        T = np.asarray(T_amb, float)
        I_tab = np.interp(T, p.I_MAX_POINTS["T_amb"], p.I_MAX_POINTS["I_max"])
        I_th = np.sqrt(np.maximum(p.T_HS_MAX - T, 0.0) / (p.ESR * p.R_TH))
        return np.minimum(I_tab, I_th)

    @staticmethod
    def rating_checks(V_can, I_can, T_amb, T_hs, M, p):
        """
        Flags per point (True = rating exceeded); the run does not stop.
            V:   V_can > V_R; V_can > 1.1 V_R exceeds even the 30 %-daily allowance        [B25694M] p.3
            I:   I_can > I_max(T_amb)                                                       [B25694M] p.4, p.11
            T:   T_HS > T_HS,max                                                           [B25694M] p.3
            M:   M > M_MAX (overmodulation, outside [KR06])                               [KR06] Eq. (5)
        """
        CF = Calculation_functions_class
        V, I, Th, M = (np.asarray(x, float) for x in (V_can, I_can, T_hs, M))
        I_max = CF.max_current(T_amb, p)
        return {"I_max at T_amb [A]": I_max,
                "V / V_R [-]": V / p.V_R,
                "I / I_max [-]": np.where(I_max > 0, I / np.where(I_max > 0, I_max, 1.0), np.inf),
                "flag V > V_R": (V > p.V_R) & p.CHECK_V,
                "flag V > 1.1 V_R": (V > p.V_MAX_TABLE[0][0] * p.V_R) & p.CHECK_V,
                "flag I > I_max": (I > I_max) & p.CHECK_I,
                "flag T_HS > T_HS,max": (Th > p.T_HS_MAX) & p.CHECK_THS,
                "flag M > M_max": (M > p.M_MAX[p.MODULATION]) & p.CHECK_M}

    # =====================================================================
    # 4. Lifetime of one can                                   [WB14], [B25694M] p.13
    # =====================================================================

    @staticmethod
    def validate_lifetime_model(p):
        """The selected model must be admissible for the capacitor technology.        [Hos24] Sec. IV-B"""
        allowed = p.LIFETIME_MODELS_ALLOWED
        if p.CAPACITOR_TYPE not in allowed:
            raise ValueError(f"Unknown CAPACITOR_TYPE '{p.CAPACITOR_TYPE}', expected one of {list(allowed)}.")
        if p.LIFETIME_MODEL not in allowed[p.CAPACITOR_TYPE]:
            raise ValueError(f"LIFETIME_MODEL '{p.LIFETIME_MODEL}' is not admissible for a {p.CAPACITOR_TYPE} "
                             f"capacitor; allowed: {allowed[p.CAPACITOR_TYPE]}.")
        if p.LIFETIME_MODEL in ("arrhenius_fit", "graph") and not p.LIFETIME_POINTS:
            raise ValueError(f"LIFETIME_MODEL '{p.LIFETIME_MODEL}' needs LIFETIME_POINTS.")

    @staticmethod
    def curve_points(points):
        """Lifetime-curve points flattened to T_HS [°C], V / V_R [-], L [h]."""
        T, V, L = [], [], []
        for vr, d in points.items():
            T += list(d["T"])
            V += [vr] * len(d["T"])
            L += list(d["L"])
        return np.array(T, float), np.array(V, float), np.array(L, float)

    @staticmethod
    def arrhenius_life(T_hs, V_ratio, Ea, n, p, L_ref=None):
        """
        L = L_REF (V / V_REF)^(-n) exp( Ea / k_B (1/T - 1/T_REF) ),  T in K.        [WB14] Eq. (1), [Hos24] Eq. (6)
        V_ratio = V / V_REF. Anchored at the datasheet life L_REF (T_HS_REF, V_REF).       [B25694M] p.3
        """
        L_ref = p.L_REF if L_ref is None else L_ref
        with np.errstate(divide="ignore", over="ignore"):
            return L_ref * np.asarray(V_ratio, float) ** (-n) * np.exp(
                Ea / p.K_B * (1.0 / (np.asarray(T_hs, float) + 273.15) - 1.0 / (p.T_HS_REF + 273.15)))

    @staticmethod
    def lifetime_constants(p):
        """
        Constants of the lifetime model, once per run.
        Anchored least-squares fit to the datasheet curves (LIFETIME_POINTS):
            ln(L / L_REF) = Ea/k_B (1/T - 1/T_REF) - n ln(V / V_REF)                   [WB14] Eq. (1)
        Check fit with free L0: ratio L0 / L_REF close to 1 means the anchor matches the curves.
        "arrhenius_wb" uses EA_WB and N_V_WB instead.                                   [WB14] Sec. III-B
        Also the interpolator of the "graph" model: ln L linear in (ln V, 1/T).
        """
        CF = Calculation_functions_class
        out = {"model": p.LIFETIME_MODEL}
        if p.LIFETIME_POINTS:
            T, V, L = CF.curve_points(p.LIFETIME_POINTS)
            x_T = (1.0 / (T + 273.15) - 1.0 / (p.T_HS_REF + 273.15)) / p.K_B
            x_V = -np.log(V)
            (Ea, n), *_ = np.linalg.lstsq(np.column_stack([x_T, x_V]), np.log(L / p.L_REF), rcond=None)
            err = np.max(np.abs(CF.arrhenius_life(T, V, Ea, n, p) / L - 1.0))
            (lnL0, Ea_f, n_f), *_ = np.linalg.lstsq(np.column_stack([np.ones_like(T), x_T, x_V]),
                                                    np.log(L), rcond=None)
            out.update({"Ea fit [eV]": Ea, "n fit [-]": n, "fit max error [-]": err,
                        "n in WB14 range": bool(p.N_RANGE_WB[0] <= n <= p.N_RANGE_WB[1]),
                        "free fit L0 / L_REF [-]": np.exp(lnL0) / p.L_REF,
                        "free fit Ea [eV]": Ea_f, "free fit n [-]": n_f,
                        "curve T range [°C]": (T.min(), T.max()), "curve V range [-]": (V.min(), V.max()),
                        "graph": LinearNDInterpolator(np.column_stack([np.log(V), 1.0 / (T + 273.15)]), np.log(L))})
        if p.LIFETIME_MODEL == "arrhenius_wb":
            out.update({"Ea [eV]": p.EA_WB, "n [-]": p.N_V_WB})
        else:
            out.update({"Ea [eV]": out["Ea fit [eV]"], "n [-]": out["n fit [-]"]})
        return out

    @staticmethod
    def can_life(T_hs, V_ratio, m, p, L_ref=None, rise=None):
        """
        Life [h] of one can with the selected model. Points outside the curve range
        (T_HS below the lowest or above the highest curve, V / V_R outside the chart) are
        extrapolations; the "graph" model falls back to the Arrhenius fit there.
        Returns (life [h], extrapolated flag).
        """
        CF = Calculation_functions_class
        T_hs, V_ratio = np.asarray(T_hs, float), np.asarray(V_ratio, float)
        L = CF.arrhenius_life(T_hs, V_ratio, m["Ea [eV]"], m["n [-]"], p, L_ref)
        if "curve T range [°C]" in m:
            (T_lo, T_hi), (V_lo, V_hi) = m["curve T range [°C]"], m["curve V range [-]"]
            extrap = (T_hs < T_lo) | (T_hs > T_hi) | (V_ratio < V_lo) | (V_ratio > V_hi)
        else:
            extrap = np.ones_like(T_hs, dtype=bool)
        if p.LIFETIME_MODEL == "graph":
            with np.errstate(divide="ignore"):
                Lg = np.exp(m["graph"](np.log(V_ratio), 1.0 / (T_hs + 273.15)))
            inside = np.isfinite(Lg)
            L = np.where(inside, Lg, L)
            extrap = ~inside
        return L, extrap

    # =====================================================================
    # 5. One operating point                                    [KR06], [B25694M]
    # =====================================================================

    @staticmethod
    def assess_points(points, m, p):
        """
        Electrical stress, loss, hot spot, ratings and life of one can at every unique
        operating point (vectorised). Points with the inverter off: no ripple current,
        cans at ambient, life at V_DC and T_amb (voltage stress remains).
        Returns DataFrame, one row per point.
        """
        CF = Calculation_functions_class
        on = ~points["off"].to_numpy()
        P = np.where(on, points["P [W]"].to_numpy(), 0.0)
        Q = np.where(on, points["Q [var]"].to_numpy(), 0.0)
        T_amb = points["T_amb [°C]"].to_numpy()
        op = CF.inverter_operating_point(P, Q, points["VG_LL [V]"].to_numpy(), points["VDC [V]"].to_numpy())
        op["VDC [V]"] = points["VDC [V]"].to_numpy()
        st = CF.bank_stress(op, p)
        P_loss = CF.can_loss(st["I per can [A]"], p)
        T_hs = CF.hot_spot(T_amb, P_loss, p)
        V_ratio = st["V per can [V]"] / p.V_REF
        life, extrap = CF.can_life(T_hs, V_ratio, m, p)
        chk = CF.rating_checks(st["V per can [V]"], st["I per can [A]"], T_amb, T_hs, op["M [-]"], p)

        df = points.copy()
        df["S [VA]"] = op["S [VA]"]
        df["I_N [A]"] = op["I_N [A]"]
        df["phi [deg]"] = np.degrees(op["phi [rad]"])
        df["cos_phi [-]"] = op["cos_phi [-]"]
        df["M [-]"] = op["M [-]"]
        df["I_dc mean [A]"] = CF.dc_link_mean_current(op["I_N [A]"], op["M [-]"], op["cos_phi [-]"])
        df["P / V_DC [A]"] = P / op["VDC [V]"]
        for k, v in st.items():
            df[k] = v
        df["P loss per can [W]"] = P_loss
        df["P loss bank [W]"] = P_loss * p.N_CANS
        df["T_HS [°C]"] = T_hs
        df["T_HS margin [K]"] = p.T_HS_MAX - T_hs
        for k, v in chk.items():
            df[k] = v
        df["Life [h]"] = life
        df["Life extrapolated"] = extrap
        return df

    # =====================================================================
    # 6. Lifetime over the mission profile                                   [Min45]
    # =====================================================================

    @staticmethod
    def miners_rule_lifetime(L_hours, counts, p):
        """
        Miner's rule over the profile. Unique operating point i occurs counts_i times, each for
        SECONDS_PER_SAMPLE:
            D = sum_i counts_i dt / L_i     (damage of one pass of the profile)
            life = T_profile / D             (profile repeated until D = 1)        [Min45], [Ste21] Eq. (19)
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
    # 7. Reliability: Monte Carlo and Weibull                          [Nov], [Mad]
    # =====================================================================
    #
    # Monte Carlo with static parameters [Nov] Sec. IV-A. Every Monte Carlo sample is one can
    # whose parameters stay the same over the whole profile; its life follows from Miner's rule
    # over the profile. Varied, each normal with relative standard deviation MC_SIGMA,
    # independently (MC_VARIED): ESR and R_th (both scale the hot-spot rise) and L_REF.
    # The same random numbers are used in every run (seed), so differences between runs come
    # from the stress only.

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
    def mc_lives_can(T_hs, T_amb, V_ratio, counts, m, p):
        """
        Lives [years] of one can over the profile, MC_RUNS units:
            T = T_amb + rise f_ESR f_Rth,  L = L_REF f_L (V/V_REF)^-n exp(Ea/k_B (1/T - 1/T_REF))   [WB14], [Nov]
        A parameter not in MC_VARIED keeps factor 1. The voltage is not varied: the DC link sets it,
        the same for every can. With the "graph" model the Monte Carlo uses the Arrhenius fit.
        With drift (DRIFT) every unit ages on its own: its rise is also scaled by the drift factor of
        its damage, and its life is sum_k dD L(D_k) (section 8).
        """
        CF = Calculation_functions_class
        names = ("ESR", "R_TH", "L_REF")
        f = CF.mc_factors(p.MC_SEED, len(names), p)
        f = np.where(np.array([nm in p.MC_VARIED for nm in names])[None, :], f, 1.0)
        T_amb = np.asarray(T_amb, float)
        rise = np.asarray(T_hs, float) - T_amb
        V = np.asarray(V_ratio, float)
        w = np.asarray(counts, float) * p.SECONDS_PER_SAMPLE / 3600.0

        def lives_at(g):
            """Lives [years] of all units with the hot-spot rise scaled by the drift factor g."""
            def life_fn(sl):
                T = T_amb[sl][None, :] + rise[sl][None, :] * f[:, 0:1] * f[:, 1:2] * g
                return CF.arrhenius_life(T, V[sl][None, :], m["Ea [eV]"], m["n [-]"], p, L_ref=p.L_REF * f[:, 2:3])
            return CF._mc_profile_lives(life_fn, w, np.sum(w), p)

        if not CF.drift_active(p):
            return lives_at(1.0)
        D_mid, dD = CF.drift_grid(p)                                     # section 8: L = sum dD L(D_k)
        return sum(dD * lives_at(CF.rise_drift(D, p)) for D in D_mid)

    @staticmethod
    def weibull_fit(t, x):
        """
        Two-parameter Weibull F(t) = 1 - exp(-(t/eta)^beta) through two percentiles of the
        samples, the 63.2 % point (eta) and the B_x point:                    [Mad] Eq. (14)-(18), [Nov] Eq. (7)
            beta = ln(-ln(1 - x/100)) / ln(B_x / eta)
        Returns (eta, beta) in the unit of t.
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
    def bank_reliability(lives_y, p):
        """
        Weibull parameters and B_x lives of one can and of the bank of N_CANS cans in series
        (any can ends the bank):  eta_bank = eta N^(-1/beta).                          [Mad] Eq. (19)
        The B_x of the bank read directly from the samples is kept as a check of the fit.
        """
        CF = Calculation_functions_class
        x, n = p.B_PERCENT, p.N_CANS
        eta, beta = CF.weibull_fit(lives_y, x)
        bx = f"B{x:g}"
        q = 100.0 * (1.0 - (1.0 - x / 100.0) ** (1.0 / n))       # one can's % at the bank's B_x
        lv = np.asarray(lives_y, float)
        return {"MC eta can [years]": eta, "MC beta [-]": beta,
                f"MC {bx} can [years]": CF.b_life(eta, beta, x),
                "MC life 5 % [years]": np.percentile(lv, 5.0),
                "MC life median [years]": np.percentile(lv, 50.0),
                "MC life 95 % [years]": np.percentile(lv, 95.0),
                f"MC eta bank of {n} [years]": eta * n ** (-1.0 / beta),
                f"MC {bx} bank of {n} [years]": CF.b_life(eta, beta, x, n=n),
                f"MC {bx} bank of {n} from samples [years]": np.percentile(lv, q)}

    @staticmethod
    def reference_reliability(life_years, p):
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
    def reliability_curves(t_years, eta, beta, p):
        """R(t) of one can and of the bank, for the figures. Returns DataFrame indexed by t [years]."""
        CF = Calculation_functions_class
        t = np.asarray(t_years, float)
        df = pd.DataFrame(index=pd.Index(t, name="t [years]"))
        one = CF.reliability(t, eta, beta) if np.isfinite(eta) else np.ones_like(t)
        df["Can"] = one
        df[f"Bank of {p.N_CANS}"] = one ** p.N_CANS
        return df

    # =====================================================================
    # 8. Parameter drift with the damage                                       [Min45]
    # =====================================================================
    # Every drifting parameter follows the damage D of the can (0 new, 1 end of life):
    #     p(D) = p0 (1 + eol D^m)                                     (Input_parameters section 7b)
    # Within a damage step the parameters are held, so the time of the step is dD times the life the can
    # would have in that state, and the life is the sum over the steps (midpoint rule):
    #     L = int_0^1 dD / r(D) = sum_k dD L(D_k),   r(D) = 1 / L(D) the damage rate
    # Without drift L(D) is constant and L is the life of Miner's rule. Only ESR and R_TH change the
    # stress (the hot-spot rise I^2 ESR R_th); C is followed for the results.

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
    def rise_drift(D, p):
        """Factor on the hot-spot rise at damage D: ESR(D)/ESR0 x R_th(D)/R_th0."""
        CF = Calculation_functions_class
        return CF.drift_factor("ESR", D, p) * CF.drift_factor("R_TH", D, p)

    @staticmethod
    def drift_grid(p):
        """Midpoints D_k and width dD of the DRIFT_STEPS damage steps."""
        n = max(1, int(p.DRIFT_STEPS))
        return (np.arange(n) + 0.5) / n, 1.0 / n

    @staticmethod
    def drift_lifetime(res, m, p):
        """
        Life of the nominal can with drift over the mission profile, and its path over the life.
        res: assess_points of the new can (T_HS, T_amb, V per can, count of every operating point).
        Returns (summary dict, DataFrame of the path at the step ends, starting from the new can):
            D [-], time [years], change of every parameter [%], largest hot spot over the profile [°C],
            life in that state [years].
        The hot-spot limit T_HS_MAX is checked over the life: the time at which the hottest operating
        point reaches it (inf if never before the end of life).
        """
        CF = Calculation_functions_class
        on = res["count"].to_numpy(float) > 0
        T_amb = res["T_amb [°C]"].to_numpy(float)[on]
        rise = res["T_HS [°C]"].to_numpy(float)[on] - T_amb
        V = res["V per can [V]"].to_numpy(float)[on] / p.V_REF
        cnt = res["count"].to_numpy(float)[on]

        def life_years(D):
            T = T_amb + rise * CF.rise_drift(D, p)
            L, _ = CF.can_life(T, V, m, p)
            return CF.miners_rule_lifetime(L, cnt, p)["life [years]"]

        D_mid, dD = CF.drift_grid(p)
        L_mid = np.array([life_years(D) for D in D_mid])
        t_end = np.cumsum(dD * L_mid)
        D_path = np.r_[0.0, (np.arange(D_mid.size) + 1) * dD]
        t_path = np.r_[0.0, t_end]
        path = pd.DataFrame({"D [-]": D_path, "time [years]": t_path})
        for name in p.DRIFT_PARAMETERS:
            path[f"{name} change [%]"] = 100 * (CF.drift_factor(name, D_path, p) - 1.0)
        path["T_HS max [°C]"] = [float(np.max(T_amb + rise * CF.rise_drift(D, p))) for D in D_path]
        path["Life in this state [years]"] = [life_years(D) for D in D_path]

        # Hot-spot limit over the life, on a fine damage grid
        D_fine = np.linspace(0.0, 1.0, 2001)
        T_max = np.array([np.max(T_amb + rise * CF.rise_drift(D, p)) for D in D_fine])
        over = np.flatnonzero(T_max > p.T_HS_MAX)
        t_limit = float(np.interp(D_fine[over[0]], D_path, t_path)) if over.size else np.inf
        life0 = life_years(0.0)
        out = {"Life of one can, no drift [years]": life0,
               "Life of one can, with drift [years]": float(t_path[-1]),
               "Life change by drift [%]": 100 * (t_path[-1] / life0 - 1.0) if np.isfinite(life0) else np.nan,
               "T_HS max at end of life [°C]": float(path["T_HS max [°C]"].iloc[-1]),
               "Hot-spot limit reached after [years]": t_limit}
        for name, d in p.DRIFT_PARAMETERS.items():
            out[f"{name} change at end of life [%]"] = float(path[f"{name} change [%]"].iloc[-1])
        return out, path

    # =====================================================================
    # 9. Manufacturer lifetime models, for other capacitors                  [Hos24]
    # =====================================================================
    # Not used for the B25694M, whose lifetime curves are given (section 4). Kept for
    # capacitors whose datasheets give one of these laws instead. T in °C or K (differences
    # only), lives in the unit of L_r. Corrected against the source, see docstrings.

    @staticmethod
    def nichicon_life(L_r, T_r, T, dT_r, I, I_r, K):
        """
        Aluminium electrolytic, Nichicon:                                              [Hos24] Eq. (8)
            L = L_r 2^((T_r - T)/10) 2^(1 - dT_r (I/I_r)^2 / K)
        T: operating temperature, dT_r: rated rise by ripple, I: operating ripple current.
        """
        return L_r * 2.0 ** ((T_r - T) / 10.0) * 2.0 ** (1.0 - dT_r * (np.asarray(I, float) / I_r) ** 2 / K)

    @staticmethod
    def rubycon_life(L_r, T_r, T, dT_r, dT, V_r, V):
        """Aluminium electrolytic, Rubycon: L = L_r 2^((T_r-T)/10) 2^((dT_r-dT)/10) (V_r/V)^2.5.   [Hos24] Eq. (9)"""
        return L_r * 2.0 ** ((T_r - T) / 10.0) * 2.0 ** ((dT_r - dT) / 10.0) * (V_r / np.asarray(V, float)) ** 2.5

    @staticmethod
    def panasonic_life(L_r, T_r, T):
        """Aluminium electrolytic, Panasonic: L = L_r 2^((T_r - T)/10).                         [Hos24] Eq. (10)"""
        return L_r * 2.0 ** ((T_r - np.asarray(T, float)) / 10.0)

    @staticmethod
    def cornell_dubilier_film_life(L_r, T_r, T, V_r, V, F):
        """Film, Cornell Dubilier: L = L_r 2^((T_r - T)/10) (V_r F / V)^8.                    [Hos24] Eq. (11)"""
        return L_r * 2.0 ** ((T_r - np.asarray(T, float)) / 10.0) * (V_r * F / np.asarray(V, float)) ** 8

    @staticmethod
    def faratronic_life(L_r, T_f, V_r, V):
        """
        Film, Faratronic: L = L_r T_f (V_r / V)^9.                                       [Hos24] Eq. (12)
        T_f is the dimensionless temperature factor of the manufacturer's table (1 at the rated
        temperature), not a temperature.
        """
        return L_r * T_f * (V_r / np.asarray(V, float)) ** 9
