"""
Calculation_functions.py

All physics of the IGBT and diode lifetime and reliability module of PEARL. Every function is a
static method of Calculation_functions_class. The inputs come from Input_parameters_class
(passed as `p` where a function needs many of them), mother_function.py runs the chain over the
mission profile, and Plotting_function.py draws the figures. Temperatures are in °C; the lifetime
models convert to kelvin internally.

Chain for one mission profile:

  1. Operating points     samples with the same rounded P, Q, VG_LL, VDC are evaluated once
  2. Electrical point     I = S / (3 V_ph), phi = atan2(Q, P) (inverter voltage leading the current,
                          generator convention), M = 2 sqrt(2) V_ph / V_DC, duty cycle d(t)        [Hol03]
  3. Device data          V_CE(i) = V_CE0 + r_CE i and V_F(i) = V_F0 + r_F i fitted per temperature,
                          switching energies from the datasheet or estimated from switching times  [SAM15]
  4. Losses               switching-period averaged losses over ONE fundamental period, at every
                          datasheet temperature (25, 125, 175 °C); any T_vj by linear interpolation  [SAM15], [Bie04]
  5. Thermal network      datasheet Foster junction -> heat sink, one-node heat sink -> ambient;
                          exact modal solution for steps of constant losses, Z_th(j w) for the ripple
  6. Heat sink            R_th,ha sized at the rated point, unless given: switch life = LIFE_DESIGN_YEARS
                          ("life") or hottest junction = TJ_DESIGN ("tj")
  7. Coupling             losses(T_vj) and T_vj(losses) iterated over the whole profile
  8. Cycles               50 Hz cycles per operating point counted over one period; slow cycles by
                          rainflow on T_vj at the sample boundaries, merged with the 50 Hz cycles at
                          their ends                                                                [ASTM]
  9. Lifetime models      Semikron Danfoss 2024 (default), LESIT, Bayerer, manufacturer curves     [AN21]
 10. Mission profile      Miner's rule                                                              [Min45]
 11. Reliability          Monte Carlo with semi-dynamic parameters on the stored cycle cells, Weibull,
                          switch (IGBT + diode) and inverter (N_SWITCHES in series)                [Nov], [Mad]
 12. Drift (optional)     V_CE, V_F and R_th rise with the damage; the chain 3-10 is solved at
                          DRIFT_LEVELS device states with the heat sink of step 6 kept             [AN21]

Losses of one switch position (upper IGBT and upper diode of a leg; the lower ones are the same,
shifted by half a period). Phase current i(t) = sqrt(2) I sin(theta), duty cycle of the upper switch
d(theta) = 1/2 (1 + v*(theta + phi)), v* = M sin (+ zero sequence for "svm"):
    IGBT  (i > 0):  d (V_CE0 + r_CE i) i  +  f_sw E_ts(T) (i / I_REF)^K_I,T (V_DC / V_REF)^K_V,T
    diode (i < 0):  d (V_F0 + r_F |i|) |i|  +  f_sw E_rec(T) (|i| / I_REF)^K_I,D (V_DC / V_REF)^K_V,D
Period averages equal the textbook formulas (average_losses_spwm), used as a check.
The module lead resistance R_LEAD i^2 is a terminal loss: it is counted in the inverter losses but not
in the junction heating.                                                                  [ASSUMED]

The source keys ([SAM15], [FF1800], ...) are listed in Input_parameters.py.
"""

import copy
import os
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.special import gamma as gamma_fn

T_ABS = 273.15          # [K] 0 °C
R_GAS = 8.314462618     # [J/(mol K)]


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
        Checks of the mission profile. Raises on inputs the model cannot run; returns a list of
        warnings for inputs it runs but that lie outside a rating.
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
            raise ValueError("The module is written for a three-phase, two-level inverter (N_PHASES = 3).")
        if p.THERMAL_INIT not in ("steady", "ambient", "periodic"):
            raise ValueError("THERMAL_INIT must be 'steady', 'ambient' or 'periodic'.")

        warnings = []
        over = np.flatnonzero(p.S > p.S_RATED * (1.0 + 1e-9))
        if over.size:
            warnings.append(f"S above the rating {p.S_RATED:.4g} VA at {over.size} samples (largest {p.S.max():.4g} VA).")
        cold = np.flatnonzero(p.T_AMB < p.TVJ_OP_MIN)
        if cold.size:
            warnings.append(f"T_amb below the lowest junction temperature {p.TVJ_OP_MIN:.0f} °C at {cold.size} samples. [FF1800] p.2")
        return warnings

    @staticmethod
    def validate_device_data(p):
        """The conduction fits need at least two points per temperature; the switching energies
        need either the datasheet energies or the switching times."""
        for name, pts in (("VCE_POINTS", p.VCE_POINTS), ("VF_POINTS", p.VF_POINTS)):
            for T in p.T_DATA:
                d = pts.get(float(T))
                if d is None or np.size(d["I"]) < 2:
                    raise ValueError(f"{name} at {T:g} °C has fewer than two points: digitise the output "
                                     f"characteristic of the datasheet (marked [TO DIGITISE] in Input_parameters.py).")
        if p.SWITCHING_ENERGY_SOURCE == "datasheet":
            need = ("E_ON", "E_OFF", "E_REC")
        elif p.SWITCHING_ENERGY_SOURCE == "times":
            need = ("T_R", "T_F", "Q_RR")
        else:
            raise ValueError("SWITCHING_ENERGY_SOURCE must be 'datasheet' or 'times'.")
        for n in need:
            v = getattr(p, n, None)
            if v is None or np.size(v) != np.size(p.T_DATA):
                raise ValueError(f"{n} must give one value per temperature in T_DATA.")

    @staticmethod
    def unique_operating_points(p):
        """
        Samples with the same rounded P, Q, VG_LL and VDC are one electrical operating point
        (the ambient temperature only enters the thermal model).
        Returns
        -------
        points  : DataFrame, one row per point: P [W], Q [var], VG_LL [V], VDC [V], off, count
        inverse : array, profile sample -> row of points
        """
        P = np.round(p.P / p.P_ROUND) * p.P_ROUND
        Q = np.round(p.Q / p.Q_ROUND) * p.Q_ROUND
        VG = np.round(p.VG_LL / p.V_ROUND) * p.V_ROUND
        VDC = np.round(p.VDC / p.V_ROUND) * p.V_ROUND
        off = (p.S < p.S_OFF).astype(float)
        P, Q = np.where(off > 0, 0.0, P), np.where(off > 0, 0.0, Q)
        keys = np.column_stack([P, Q, VG, VDC, off])
        uniq, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        points = pd.DataFrame({"P [W]": uniq[:, 0], "Q [var]": uniq[:, 1], "VG_LL [V]": uniq[:, 2],
                               "VDC [V]": uniq[:, 3], "off": uniq[:, 4].astype(bool), "count": counts})
        return points, np.asarray(inverse).ravel()

    # =====================================================================
    # 2. Electrical operating point                                        [Hol03]
    # =====================================================================

    @staticmethod
    def inverter_operating_point(P, Q, VG_LL, VDC, p):
        """
        Phase current per module, angle and modulation index of a three-phase two-level inverter.
            I   = S / (3 V_ph) / N_PARALLEL          rms current of one module (one phase leg)
            phi = atan2(Q, P)                        angle by which the inverter voltage leads the
                                                     current (generator convention, Q > 0 injected);
                                                     P < 0 (rectifier) gives |phi| > 90°: the diodes
                                                     carry the larger share
            M   = 2 sqrt(2) V_ph / V_DC              peak phase voltage / (V_DC / 2)          [Hol03]
        The inverter voltage is taken equal to the grid voltage (filter drop neglected).   [ASSUMED]
        """
        P, Q = np.asarray(P, float), np.asarray(Q, float)
        V_ph = np.asarray(VG_LL, float) / np.sqrt(3.0)
        S = np.hypot(P, Q)
        I = S / (3.0 * V_ph) / p.N_PARALLEL
        return {"S [VA]": S, "V_ph [V]": V_ph, "I [A]": I, "I_pk [A]": np.sqrt(2.0) * I,
                "phi [rad]": np.arctan2(Q, P), "cos_phi [-]": np.where(S > 0, P / np.where(S > 0, S, 1.0), 1.0),
                "M [-]": 2.0 * np.sqrt(2.0) * V_ph / np.asarray(VDC, float), "VDC [V]": np.asarray(VDC, float)}

    @staticmethod
    def duty_cycle(theta_v, M, modulation):
        """
        Local duty cycle of the upper switch for the reference angle theta_v = theta + phi.
            "spwm": d = 1/2 (1 + M sin theta_v)
            "svm" : min/max zero-sequence injection (equivalent to centred space vector PWM) [Hol03]
        """
        va = M * np.sin(theta_v)
        if modulation == "svm":
            vb = M * np.sin(theta_v - 2.0 * np.pi / 3.0)
            vc = M * np.sin(theta_v + 2.0 * np.pi / 3.0)
            va = va - 0.5 * (np.maximum(np.maximum(va, vb), vc) + np.minimum(np.minimum(va, vb), vc))
        return np.clip(0.5 * (1.0 + va), 0.0, 1.0)

    # =====================================================================
    # 3. Device data                                                [SAM15], [FF1800]
    # =====================================================================

    @staticmethod
    def fit_on_state(points, T_data):
        """
        Linear on-state model V = V_0 + r i at every datasheet temperature, least squares through
        the digitised points of the output (forward) characteristic.                [SAM15] 3.3.2
        Returns dict V0 [V], r [Ohm] (one per T_data) and the largest error of the fit [V].
        """
        V0, r, err = [], [], 0.0
        for T in T_data:
            I = np.asarray(points[float(T)]["I"], float)
            V = np.asarray(points[float(T)]["V"], float)
            rr, v0 = np.polyfit(I, V, 1)
            V0.append(v0); r.append(rr)
            err = max(err, float(np.max(np.abs(v0 + rr * I - V))))
        return {"V0": np.array(V0), "r": np.array(r), "max_error_V": err}

    @staticmethod
    def switching_energies(p):
        """
        Switching energies per pulse at I_REF, V_REF and every T_DATA.
          "datasheet": E_ts = E_on + E_off, E_rec from the datasheet table
          "times"    : E_on  = K_ON  1/2 V_REF I_REF t_r     (linear current rise)
                       E_off = K_OFF 1/2 V_REF I_REF t_f     (linear current fall)
                       E_rec = K_REC Q_rr V_REF                                           [SAM15] 3.3.3
                       the delay times carry no loss; K_* correct for the tail current and the voltage
                       transitions (fitted to [FF1800], see Input_parameters section 7c)
        Returns dict E_ts [J], E_rec [J], source.
        """
        if p.SWITCHING_ENERGY_SOURCE == "datasheet":
            E_on, E_off, E_rec = (np.asarray(x, float) for x in (p.E_ON, p.E_OFF, p.E_REC))
        else:
            E_on = p.K_ON * 0.5 * p.V_REF * p.I_REF * np.asarray(p.T_R, float)
            E_off = p.K_OFF * 0.5 * p.V_REF * p.I_REF * np.asarray(p.T_F, float)
            E_rec = p.K_REC * np.asarray(p.Q_RR, float) * p.V_REF
        return {"E_on": E_on, "E_off": E_off, "E_ts": E_on + E_off, "E_rec": E_rec,
                "source": p.SWITCHING_ENERGY_SOURCE}

    @staticmethod
    def device_constants(p):
        """All temperature-dependent device data, once per run, on the grid T_DATA."""
        CF = Calculation_functions_class
        CF.validate_device_data(p)
        igbt = CF.fit_on_state(p.VCE_POINTS, p.T_DATA)
        diode = CF.fit_on_state(p.VF_POINTS, p.T_DATA)
        sw = CF.switching_energies(p)
        return {"T": np.asarray(p.T_DATA, float),
                "V0_I": igbt["V0"], "r_I": igbt["r"], "fit_error_I_V": igbt["max_error_V"],
                "V0_D": diode["V0"], "r_D": diode["r"], "fit_error_D_V": diode["max_error_V"],
                "E_on": sw["E_on"], "E_off": sw["E_off"], "E_ts": sw["E_ts"], "E_rec": sw["E_rec"],
                "energy_source": sw["source"]}

    @staticmethod
    def interp_rows(Y, T, T_data):
        """
        Linear interpolation in temperature, row by row: Y has shape (n, len(T_data), ...) and T
        shape (n,). Outside the datasheet range the nearest datasheet value is used (no extrapolation).
        """
        T_data = np.asarray(T_data, float)
        Tc = np.clip(np.asarray(T, float), T_data[0], T_data[-1])
        j = np.clip(np.searchsorted(T_data, Tc, side="right") - 1, 0, T_data.size - 2)
        w = (Tc - T_data[j]) / (T_data[j + 1] - T_data[j])
        rows = np.arange(Y.shape[0])
        w = w.reshape((-1,) + (1,) * (Y.ndim - 2))
        return Y[rows, j] * (1.0 - w) + Y[rows, j + 1] * w

    # =====================================================================
    # 4. Losses over one fundamental period                          [SAM15], [Bie04]
    # =====================================================================

    @staticmethod
    def loss_table(op, c, p):
        """
        Switching-period averaged losses of the upper IGBT and the upper diode over one fundamental
        period (SAMPLES_PER_PERIOD samples) at every datasheet temperature T_DATA.
        op: dict from inverter_operating_point (arrays of n points); c: device_constants.
        Returns dict of arrays with shape (n, len(T_DATA), Np): P_I, P_D [W], and the period means
        (n, len(T_DATA)) of the conduction and switching parts, and the lead loss (n,) [W].
        """
        Np = int(p.SAMPLES_PER_PERIOD)
        th = 2.0 * np.pi * np.arange(Np) / Np
        I = np.asarray(op["I [A]"], float)[:, None]
        phi = np.asarray(op["phi [rad]"], float)[:, None]
        M = np.asarray(op["M [-]"], float)[:, None]
        VDC = np.asarray(op["VDC [V]"], float)[:, None]
        i = np.sqrt(2.0) * I * np.sin(th)[None, :]
        ip, im = np.maximum(i, 0.0), np.maximum(-i, 0.0)
        d = Calculation_functions_class.duty_cycle(th[None, :] + phi, M, p.MODULATION)
        # temperature-independent shapes
        sI = (ip / p.I_REF) ** p.K_I_IGBT * (VDC / p.V_REF) ** p.K_V_IGBT * p.FSW      # x E_ts(T)
        sD = (im / p.I_REF) ** p.K_I_DIODE * (VDC / p.V_REF) ** p.K_V_DIODE * p.FSW   # x E_rec(T)
        cI1, cI2 = d * ip, d * ip ** 2                                               # x V0_I, r_I
        cD1, cD2 = d * im, d * im ** 2                                               # x V0_D, r_D
        nT = c["T"].size
        out = {k: np.empty((I.shape[0], nT, Np)) for k in ("P_I", "P_D")}
        means = {k: np.empty((I.shape[0], nT)) for k in ("P_cond_I", "P_sw_I", "P_cond_D", "P_rec_D")}
        for k in range(nT):
            cond_I = c["V0_I"][k] * cI1 + c["r_I"][k] * cI2
            sw_I = c["E_ts"][k] * sI
            cond_D = c["V0_D"][k] * cD1 + c["r_D"][k] * cD2
            rec_D = c["E_rec"][k] * sD
            out["P_I"][:, k] = cond_I + sw_I
            out["P_D"][:, k] = cond_D + rec_D
            means["P_cond_I"][:, k], means["P_sw_I"][:, k] = cond_I.mean(1), sw_I.mean(1)
            means["P_cond_D"][:, k], means["P_rec_D"][:, k] = cond_D.mean(1), rec_D.mean(1)
        out.update(means)
        out["P_I_mean"] = out["P_I"].mean(axis=2)
        out["P_D_mean"] = out["P_D"].mean(axis=2)
        out["P_lead"] = (p.R_LEAD * (d * ip ** 2 + d * im ** 2)).mean(axis=1)         # one switch position
        return out

    @staticmethod
    def average_losses_spwm(I, phi, M, VDC, k, c, p):
        """
        Closed-form period averages for sine PWM at datasheet temperature index k (check of loss_table).
            P_cond,T = V0 I^ (1/2pi + M cos(phi)/8) + r I^^2 (1/8 + M cos(phi)/(3 pi))
            P_cond,D = V0 I^ (1/2pi - M cos(phi)/8) + r I^^2 (1/8 - M cos(phi)/(3 pi))     [Bie04]
            P_sw     = f_sw E (V_DC/V_REF)^K_V (I^/I_REF)^K_I  1/(2 pi) int_0^pi sin^K_I  [SAM15] 3.3.3
                     = ... Gamma((K_I+1)/2) / (2 sqrt(pi) Gamma(K_I/2 + 1))   (= I^/(pi I_REF) for K_I = 1)
        """
        Ih = np.sqrt(2.0) * np.asarray(I, float)
        cp = np.cos(np.asarray(phi, float))
        g = lambda K: gamma_fn((K + 1.0) / 2.0) / (2.0 * np.sqrt(np.pi) * gamma_fn(K / 2.0 + 1.0))
        cond_I = c["V0_I"][k] * Ih * (1 / (2 * np.pi) + M * cp / 8) + c["r_I"][k] * Ih ** 2 * (1 / 8 + M * cp / (3 * np.pi))
        cond_D = c["V0_D"][k] * Ih * (1 / (2 * np.pi) - M * cp / 8) + c["r_D"][k] * Ih ** 2 * (1 / 8 - M * cp / (3 * np.pi))
        sw_I = p.FSW * c["E_ts"][k] * (VDC / p.V_REF) ** p.K_V_IGBT * (Ih / p.I_REF) ** p.K_I_IGBT * g(p.K_I_IGBT)
        rec_D = p.FSW * c["E_rec"][k] * (VDC / p.V_REF) ** p.K_V_DIODE * (Ih / p.I_REF) ** p.K_I_DIODE * g(p.K_I_DIODE)
        return {"P_cond_I": cond_I, "P_sw_I": sw_I, "P_cond_D": cond_D, "P_rec_D": rec_D}

    # =====================================================================
    # 5. Thermal network                                                  [FF1800]
    # =====================================================================
    # States z: [T_hs (absolute, °C), Foster rises of the IGBT, Foster rises of the diode]
    # Inputs u: [P_IGBT, P_diode, T_amb]; outputs y: [T_vj IGBT, T_vj diode, T_heat sink]
    # Every state is one first-order mode dz/dt = lam z + B u, so the network is diagonal.
    # The heat sink carries both switch positions of the module: 2 (P_IGBT + P_diode). The lower
    # devices have the same mean losses, shifted by half a period; the heat sink (tau of minutes)
    # does not see the 50 Hz content, so the upper waveforms are used for both.          [ASSUMED]

    @staticmethod
    def thermal_network(p, R_ha, rth_factor=1.0):
        """Diagonal state-space model of one module. rth_factor scales the Foster r_i (Monte Carlo)."""
        rI = np.asarray(p.FOSTER_IGBT["r"], float) * rth_factor
        tI = np.asarray(p.FOSTER_IGBT["tau"], float)
        rD = np.asarray(p.FOSTER_DIODE["r"], float) * rth_factor
        tD = np.asarray(p.FOSTER_DIODE["tau"], float)
        C_hs = p.TAU_HS / R_ha
        nI, nD = rI.size, rD.size
        lam = np.r_[-1.0 / p.TAU_HS, -1.0 / tI, -1.0 / tD]
        B = np.zeros((1 + nI + nD, 3))
        B[0] = [2.0 / C_hs, 2.0 / C_hs, 1.0 / p.TAU_HS]       # dT_hs/dt = (2(P_I+P_D) - (T_hs - T_a)/R_ha)/C_hs
        B[1:1 + nI, 0] = rI / tI                               # 1 / C_i of each Foster element
        B[1 + nI:, 1] = rD / tD
        W = np.zeros((3, lam.size))
        W[:, 0] = 1.0                                          # every output sits on the heat sink
        W[0, 1:1 + nI] = 1.0
        W[1, 1 + nI:] = 1.0
        W[2, 1:] = 0.0
        return {"lam": lam, "B": B, "W": W, "R_ha": R_ha, "C_hs": C_hs,
                "Rth_jh_I": rI.sum(), "Rth_jh_D": rD.sum(), "n_I": nI, "n_D": nD}

    @staticmethod
    def transfer(net, omega):
        """Transfer functions [P_IGBT, P_diode] -> [T_vj,I, T_vj,D, T_hs], shape (3, 2, len(omega)) [K/W]."""
        w = np.atleast_1d(np.asarray(omega, float))
        return np.einsum("om,mi,mw->oiw", net["W"], net["B"][:, :2], 1.0 / (1j * w[None, :] - net["lam"][:, None]))

    @staticmethod
    def thermal_impedance_curves(net, p, f=None, t=None):
        """
        Curves for Fig_09: step responses Z_th(t) = sum r_i (1 - exp(-t/tau_i)) of the datasheet
        Foster models (junction -> heat sink) and of the heat sink (-> ambient), and |Z_th(j f)| of the
        network from the IGBT / diode loss to its junction and from the IGBT loss to the heat sink.
        """
        f = np.logspace(-4, 3.5, 400) if f is None else np.asarray(f, float)
        t = np.logspace(-4, np.log10(5 * p.TAU_HS), 400) if t is None else np.asarray(t, float)
        foster = lambda d, s: (s * np.asarray(d["r"], float)[:, None]
                               * -np.expm1(-t[None, :] / np.asarray(d["tau"], float)[:, None])).sum(axis=0)
        s = net["Rth_jh_I"] / np.sum(p.FOSTER_IGBT["r"])          # Monte Carlo factor, 1 by default
        H = Calculation_functions_class.transfer(net, 2.0 * np.pi * f)
        return {"t": t, "f": f,
                "Zt": {"IGBT": foster(p.FOSTER_IGBT, s), "Diode": foster(p.FOSTER_DIODE, s),
                       "Heat sink": net["R_ha"] * -np.expm1(-t / p.TAU_HS)},
                "Zf": {"IGBT": H[0, 0], "Diode": H[1, 1], "Heat sink": H[2, 0]}}

    @staticmethod
    def steady_state(net, P_I, P_D, T_amb):
        """Steady-state outputs (3, n) and states (m, n) for constant losses and ambient."""
        u = np.vstack([np.atleast_1d(P_I), np.atleast_1d(P_D), np.atleast_1d(T_amb)]).astype(float)
        z = -(net["B"] @ u) / net["lam"][:, None]
        return net["W"] @ z, z

    @staticmethod
    def interval_mean(net, P_I, P_D, T_amb, dt, z0, block=1_000_000):
        """
        Exact mean of every output over every step [k dt, (k+1) dt] for inputs constant within a step:
            z_{k+1} = a z_k + (1 - a) z_ss,k,  a = exp(lam dt),  z_ss,k = -B u_k / lam
            mean_k  = z_ss,k + (z_k - z_ss,k) (a - 1) / (lam dt)
        No ODE solver and no stability limit; modes much faster than dt become quasi-static.
        Returns outputs (3, N) and the final state.
        """
        lam = net["lam"]
        N = len(P_I)
        a = np.exp(lam * dt)
        h = np.expm1(lam * dt) / (lam * dt)
        T_amb = np.broadcast_to(np.asarray(T_amb, float), (N,))
        Y = np.empty((3, N))
        z = np.array(z0, float, copy=True)
        for s in range(0, N, block):
            e = min(N, s + block)
            zss = -(net["B"] @ np.vstack([P_I[s:e], P_D[s:e], T_amb[s:e]])) / lam[:, None]
            Z = np.empty_like(zss)
            for m in range(lam.size):
                y, _ = lfilter([1.0 - a[m]], [1.0, -a[m]], zss[m], zi=[a[m] * z[m]])   # y_k = z_{k+1}
                zk = np.r_[z[m], y[:-1]]
                Z[m] = zss[m] + (zk - zss[m]) * h[m]
                z[m] = y[-1]
            Y[:, s:e] = net["W"] @ Z
        return Y, z

    @staticmethod
    def simulate(net, P_I, P_D, T_amb, dt, z0):
        """Exact response sampled at t_k = k dt (brute-force reference for short validation windows)."""
        lam = net["lam"]
        N = len(P_I)
        a = np.exp(lam * dt)
        T_amb = np.broadcast_to(np.asarray(T_amb, float), (N,))
        zss = -(net["B"] @ np.vstack([P_I, P_D, T_amb])) / lam[:, None]
        Z = np.empty_like(zss)
        z = np.array(z0, float, copy=True)
        for m in range(lam.size):
            y, _ = lfilter([1.0 - a[m]], [1.0, -a[m]], zss[m], zi=[a[m] * z[m]])
            Z[m, 0], Z[m, 1:] = z[m], y[:-1]
            z[m] = y[-1]
        return net["W"] @ Z, z

    @staticmethod
    def ripple(net, P_I, P_D, f0):
        """
        Periodic steady-state junction ripple (zero mean) for one period of losses per row:
            T~(t) = sum_{n>=1} Re{ 2 P(n) Z_th(j n w0) exp(j n w0 t) }
        Returns ripple of the IGBT and of the diode, each (n, Np) [K].
        """
        Np = P_I.shape[1]
        H = Calculation_functions_class.transfer(net, 2.0 * np.pi * f0 * np.arange(Np // 2 + 1))
        H[..., 0] = 0.0                                        # the mean is handled by the 1-s model
        FI, FD = np.fft.rfft(P_I, axis=1), np.fft.rfft(P_D, axis=1)
        R_I = np.fft.irfft(FI * H[0, 0] + FD * H[0, 1], n=Np, axis=1)
        R_D = np.fft.irfft(FI * H[1, 0] + FD * H[1, 1], n=Np, axis=1)
        return R_I, R_D

    # =====================================================================
    # 6. Heat sink sizing at the rated point
    # =====================================================================

    @staticmethod
    def coupled_steady_state(net, Pm_I, Pm_D, T_amb, c, p):
        """
        Steady state with electro-thermal coupling for n points: T_vj -> losses (interpolated in
        T_DATA) -> T_vj, iterated to TJ_ITER_TOL. Pm_I, Pm_D: mean losses (n, len(T_DATA)).
        Returns outputs (3, n), losses (P_I, P_D) and the number of iterations.
        """
        CF = Calculation_functions_class
        T_amb = np.broadcast_to(np.asarray(T_amb, float), (Pm_I.shape[0],))
        TI = TD = np.full(Pm_I.shape[0], 100.0)
        for it in range(1, p.TJ_ITER_MAX + 1):
            PI, PD = CF.interp_rows(Pm_I, TI, c["T"]), CF.interp_rows(Pm_D, TD, c["T"])
            Y, _ = CF.steady_state(net, PI, PD, T_amb)
            ch = max(np.max(np.abs(Y[0] - TI)), np.max(np.abs(Y[1] - TD)))
            TI, TD = Y[0], Y[1]
            if ch < p.TJ_ITER_TOL:
                break
        return Y, PI, PD, it

    @staticmethod
    def rated_point(p, c, R_ha):
        """Losses, temperatures and 50 Hz ripple at the rated point (S_RATED, pf 1, rated voltages, T_AMB_DESIGN)."""
        CF = Calculation_functions_class
        op = CF.inverter_operating_point([p.RATED_POINT["P"]], [p.RATED_POINT["Q"]], [p.VG_LL_RATED],
                                         [p.VDC_RATED], p)
        tab = CF.loss_table(op, c, p)
        net = CF.thermal_network(p, R_ha)
        Y, PI, PD, it = CF.coupled_steady_state(net, tab["P_I_mean"], tab["P_D_mean"], p.T_AMB_DESIGN, c, p)
        wI = CF.interp_rows(tab["P_I"], Y[0], c["T"])
        wD = CF.interp_rows(tab["P_D"], Y[1], c["T"])
        RI, RD = CF.ripple(net, wI, wD, p.F_GRID)
        return {"op": op, "table": tab, "net": net, "Tj_I": Y[0, 0], "Tj_D": Y[1, 0], "T_hs": Y[2, 0],
                "R_I": RI, "R_D": RD,
                "Tj_I_max": Y[0, 0] + RI.max(), "Tj_D_max": Y[1, 0] + RD.max(),
                "dTj_I_50Hz": np.ptp(RI), "dTj_D_50Hz": np.ptp(RD), "P_I": PI[0], "P_D": PD[0],
                "P_lead": tab["P_lead"][0], "iterations": it}

    @staticmethod
    def rated_point_life(p, rated):
        """
        Life [years] of the IGBT and the diode at the rated point in continuous operation: the 50 Hz
        cycles of one period (periodic_cycles on the ripple of rated_point) repeated F_GRID times a second,
            life = 1 / (F_GRID sum_k 1 / N_f,k)                                            [Min45]
        A constant operating point has no slow cycles. Returns {"IGBT", "Diode", "Switch"} [years].
        """
        CF = Calculation_functions_class
        out = {}
        for dev, k in (("IGBT", "I"), ("Diode", "D")):
            dT, off, ton, cnt = CF.periodic_cycles(rated[f"R_{k}"], 1.0 / p.F_GRID)
            d = float(np.sum(cnt * CF.damage_per_cycle(dT, rated[f"Tj_{k}"] + off, ton, dev, p)))
            out[dev] = np.inf if d <= 0 else 1.0 / (d * p.F_GRID) / 3600.0 / p.HOURS_PER_YEAR
        out["Switch"] = min(out["IGBT"], out["Diode"])
        return out

    @staticmethod
    def size_heat_sink(p, c):
        """
        R_th,ha per module at the rated point and T_AMB_DESIGN (bisection), HEAT_SINK_SIZING:
          "life": the switch (the shorter-lived of IGBT and diode) reaches LIFE_DESIGN_YEARS by
                  rated_point_life; the life falls monotonically with R_th,ha
          "tj":   the hottest junction (mean + 50 Hz ripple) reaches TJ_DESIGN; T_vj rises
                  monotonically with R_th,ha
        A given R_TH_HA is used unchanged. Raises if the target cannot be met even with R_th,ha -> 0.
        """
        CF = Calculation_functions_class
        if p.R_TH_HA is not None:
            return float(p.R_TH_HA), CF.rated_point(p, c, float(p.R_TH_HA))
        if p.HEAT_SINK_SIZING == "life":
            life = lambda R: CF.rated_point_life(p, CF.rated_point(p, c, R))["Switch"]
            lo, hi = 1e-6, 1e-3
            if life(lo) <= p.LIFE_DESIGN_YEARS:
                raise ValueError(f"The switch lives less than LIFE_DESIGN_YEARS = {p.LIFE_DESIGN_YEARS:g} years at "
                                 f"the rated point even with an ideal heat sink: lower FSW, add modules in parallel "
                                 f"or lower LIFE_DESIGN_YEARS.")
            while life(hi) > p.LIFE_DESIGN_YEARS:
                hi *= 2.0
            for _ in range(60):
                mid = np.sqrt(lo * hi)
                lo, hi = (mid, hi) if life(mid) > p.LIFE_DESIGN_YEARS else (lo, mid)
            return hi, CF.rated_point(p, c, hi)
        if p.HEAT_SINK_SIZING != "tj":
            raise ValueError("HEAT_SINK_SIZING must be 'life' or 'tj'.")
        hot = lambda R: (lambda r: max(r["Tj_I_max"], r["Tj_D_max"]))(CF.rated_point(p, c, R))
        lo, hi = 1e-6, 1.0
        if hot(lo) >= p.TJ_DESIGN:
            raise ValueError(f"The junction exceeds TJ_DESIGN = {p.TJ_DESIGN:g} °C at the rated point even with an "
                             f"ideal heat sink: lower FSW, add modules in parallel or raise TJ_DESIGN.")
        while hot(hi) < p.TJ_DESIGN:
            hi *= 2.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if hot(mid) < p.TJ_DESIGN else (lo, mid)
        return hi, CF.rated_point(p, c, hi)

    # =====================================================================
    # 7. Electro-thermal coupling over the mission profile
    # =====================================================================

    @staticmethod
    def profile_temperatures(p, net, tab, inverse, c):
        """
        Sample-mean junction and heat-sink temperatures over the profile with electro-thermal coupling.
        Losses of every sample follow from the loss table of its operating point at its T_vj; the
        thermal network is solved exactly at the sample step; repeated until T_vj changes less than
        TJ_ITER_TOL. Start: THERMAL_INIT ("steady" = steady state of the first sample, "ambient" =
        cold start, "periodic" = state at the end of the profile).
        Returns dict Tj_I, Tj_D, T_hs, P_I, P_D (sample means), Tb_I, Tb_D, Tb_hs (values at the N + 1
        sample boundaries, used for the slow cycles) and the number of iterations.
        """
        CF = Calculation_functions_class
        dt = p.SECONDS_PER_SAMPLE
        PmI, PmD = tab["P_I_mean"][inverse], tab["P_D_mean"][inverse]
        Y0, _, _, _ = CF.coupled_steady_state(net, PmI, PmD, p.T_AMB, c, p)        # first guess
        TI, TD = Y0[0], Y0[1]
        for it in range(1, p.TJ_ITER_MAX + 1):
            PI, PD = CF.interp_rows(PmI, TI, c["T"]), CF.interp_rows(PmD, TD, c["T"])
            if p.THERMAL_INIT == "ambient":
                z0 = np.zeros(net["lam"].size); z0[0] = p.T_AMB[0]
            else:
                _, z0 = CF.steady_state(net, PI[:1], PD[:1], p.T_AMB[:1]); z0 = z0[:, 0]
                if p.THERMAL_INIT == "periodic":
                    for _ in range(2):
                        _, z0 = CF.interval_mean(net, PI, PD, p.T_AMB, dt, z0)
            Y, _ = CF.interval_mean(net, PI, PD, p.T_AMB, dt, z0)
            ch = max(np.max(np.abs(Y[0] - TI)), np.max(np.abs(Y[1] - TD)))
            TI, TD = Y[0], Y[1]
            if ch < p.TJ_ITER_TOL:
                break
        # Values at the sample boundaries t_0 ... t_N: with constant losses within a sample every mode
        # moves monotonically, so the extremes of the slow cycles lie on these boundaries.
        Yb, zN = CF.simulate(net, PI, PD, p.T_AMB, dt, z0)
        Yb = np.c_[Yb, net["W"] @ zN]
        return {"Tj_I": Y[0], "Tj_D": Y[1], "T_hs": Y[2], "P_I": PI, "P_D": PD,
                "Tb_I": Yb[0], "Tb_D": Yb[1], "Tb_hs": Yb[2], "iterations": it}

    @staticmethod
    def point_ripple(p, net, tab, inverse, temps, c):
        """
        50 Hz junction ripple of every operating point at its representative T_vj (count-weighted mean
        of its samples), and the scale of every sample: ripple_sample = ripple_point x P_sample / P_point.
        Returns dict R_I, R_D (n_points, Np), the scale per sample (s_I, s_D) and the representative
        point losses.
        """
        CF = Calculation_functions_class
        n = tab["P_I"].shape[0]
        cnt = np.bincount(inverse, minlength=n).astype(float)
        cnt[cnt == 0] = 1.0
        TrI = np.bincount(inverse, weights=temps["Tj_I"], minlength=n) / cnt
        TrD = np.bincount(inverse, weights=temps["Tj_D"], minlength=n) / cnt
        wI, wD = CF.interp_rows(tab["P_I"], TrI, c["T"]), CF.interp_rows(tab["P_D"], TrD, c["T"])
        RI, RD = CF.ripple(net, wI, wD, p.F_GRID)
        PrI, PrD = wI.mean(axis=1), wD.mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            sI = np.where(PrI[inverse] > 0, temps["P_I"] / PrI[inverse], 0.0)
            sD = np.where(PrD[inverse] > 0, temps["P_D"] / PrD[inverse], 0.0)
        return {"R_I": RI, "R_D": RD, "s_I": sI, "s_D": sD, "T_rep_I": TrI, "T_rep_D": TrD}

    # =====================================================================
    # 8. Cycle counting                                                    [ASTM]
    # =====================================================================

    @staticmethod
    def periodic_cycles(R, period, eps=1e-9):
        """
        Rainflow cycles of ONE closed period of a periodic signal, vectorised over rows. For a closed
        history, rainflow = repeatedly remove the neighbouring pair of turning points with the smallest
        range (each removed pair is one full cycle); the last pair is the max/min cycle.     [ASTM]
        Returns dT, offset (cycle mid-temperature minus period mean), t_on, count per period, shape
        (rows, K). t_on: heating time (min -> max) of the max/min cycle, own branch for inner loops.
        """
        R = np.asarray(R, float)
        N, Np = R.shape
        dt = period / Np
        s = np.sign(np.roll(R, -1, axis=1) - R); s[s == 0] = 1.0
        is_rev = s != np.roll(s, 1, axis=1)
        n_rev = np.count_nonzero(is_rev, axis=1)
        active = (R.max(axis=1) - R.min(axis=1)) > eps
        K = max(1, int(n_rev[active].max()) // 2) if active.any() else 1
        dT = np.zeros((N, K)); off = np.zeros((N, K)); ton = np.full((N, K), dt); cnt = np.zeros((N, K))
        for n in np.unique(n_rev[active]):
            rows = np.flatnonzero(active & (n_rev == n))
            pos = np.nonzero(is_rev[rows])[1].reshape(rows.size, n)
            val = R[rows[:, None], pos]
            ar = np.arange(rows.size); m = n; k = 0
            while m > 2:
                rng = np.abs(np.roll(val, -1, axis=1) - val)
                j = rng.argmin(axis=1); j2 = (j + 1) % m
                a, b = val[ar, j], val[ar, j2]
                dT[rows, k] = np.abs(b - a); off[rows, k] = 0.5 * (a + b)
                ton[rows, k] = ((pos[ar, j2] - pos[ar, j]) % Np) * dt; cnt[rows, k] = 1.0
                keep = (j[:, None] + 2 + np.arange(m - 2)[None, :]) % m
                val = np.take_along_axis(val, keep, 1); pos = np.take_along_axis(pos, keep, 1)
                m -= 2; k += 1
            hi, lo = val.max(axis=1), val.min(axis=1)
            p_hi, p_lo = pos[ar, val.argmax(axis=1)], pos[ar, val.argmin(axis=1)]
            dT[rows, k] = hi - lo; off[rows, k] = 0.5 * (hi + lo)
            ton[rows, k] = np.maximum((p_hi - p_lo) % Np, 1) * dt; cnt[rows, k] = 1.0
        return dT, off, ton, cnt

    @staticmethod
    def rainflow_cycles(x, dt=1.0, gate=0.0):
        """
        Rainflow (ASTM E1049) on a long series; reversals smaller than `gate` [K] are dropped first.
        Returns dT, mean, t (= |i_end - i_start| dt, the heating or cooling branch), count, i_start, i_end.
        """
        import rainflow
        x = np.asarray(x, float)
        empty = (np.empty(0),) * 4 + (np.empty(0, dtype=np.int64),) * 2
        if x.size < 2:
            return empty
        keep = np.r_[True, np.diff(x) != 0]
        idx = np.flatnonzero(keep); xv = x[idx]
        if xv.size < 2:
            return empty
        d = np.diff(xv)
        turn = np.flatnonzero(np.sign(d[1:]) != np.sign(d[:-1])) + 1
        rev = np.r_[0, turn, xv.size - 1]
        ridx, rval = idx[rev], xv[rev]
        if gate > 0 and rval.size > 2:
            ki, kv = [0], [rval[0]]
            for i in range(1, rval.size):
                v = rval[i]
                if len(kv) >= 2 and (v - kv[-1]) * (kv[-1] - kv[-2]) > 0:
                    ki[-1], kv[-1] = i, v
                elif abs(v - kv[-1]) >= gate or i == rval.size - 1:
                    ki.append(i); kv.append(v)
            ridx, rval = ridx[ki], np.asarray(kv)
        if rval.size == 2:
            cyc = np.array([[abs(rval[1] - rval[0]), 0.5 * (rval[0] + rval[1]), 0.5, 0, 1]])
        else:
            cyc = np.array([c for c in rainflow.extract_cycles(rval)], dtype=float)
        if cyc.size == 0:
            return empty
        i1, i2 = ridx[cyc[:, 3].astype(int)], ridx[cyc[:, 4].astype(int)]
        return cyc[:, 0], cyc[:, 1], np.abs(i2 - i1) * dt, cyc[:, 2], i1, i2

    @staticmethod
    def cycle_cells(dT, Tjm, ton, count, Ta, steps=(0.25, 1.0, 0.25)):
        """
        Cycles aggregated into cells of (dT, T_jm, log10 t_on) for the Monte Carlo. Returns count and
        the count-weighted means of dT, T_jm [°C], t_on [s] and the ambient T_a [°C] of every cell.
        Negative counts (absorbed 50 Hz cycles) are allowed.
        """
        dT, Tjm, ton, count, Ta = (np.asarray(x, float).ravel() for x in (dT, Tjm, ton, count, Ta))
        m = count != 0
        dT, Tjm, ton, count, Ta = dT[m], Tjm[m], ton[m], count[m], Ta[m]
        if dT.size == 0:
            return {k: np.zeros(0) for k in ("count", "dT", "Tjm", "ton", "Ta")}
        sd, sT, st = steps
        i1 = np.floor(dT / sd).astype(np.int64)
        i2 = np.clip(np.floor((Tjm + 100.0) / sT).astype(np.int64), 0, 2047)
        i3 = np.clip(np.floor((np.log10(np.maximum(ton, 1e-6)) + 6.0) / st).astype(np.int64), 0, 511)
        _, inv = np.unique((i1 * 2048 + i2) * 512 + i3, return_inverse=True)
        a = np.abs(count)
        wa = np.bincount(inv, weights=a)
        return {"count": np.bincount(inv, weights=count),
                "dT": np.bincount(inv, weights=a * dT) / wa,
                "Tjm": np.bincount(inv, weights=a * Tjm) / wa,
                "ton": 10 ** (np.bincount(inv, weights=a * np.log10(np.maximum(ton, 1e-6))) / wa),
                "Ta": np.bincount(inv, weights=a * Ta) / wa}

    @staticmethod
    def merge_cells(cell_list):
        CF = Calculation_functions_class
        parts = [c for c in cell_list if c["count"].size]
        if not parts:
            return {k: np.zeros(0) for k in ("count", "dT", "Tjm", "ton", "Ta")}
        cat = {k: np.concatenate([c[k] for c in parts]) for k in ("count", "dT", "Tjm", "ton", "Ta")}
        return CF.cycle_cells(cat["dT"], cat["Tjm"], cat["ton"], cat["count"], cat["Ta"])

    @staticmethod
    def accumulate_matrix(H, x, y, w, x_edges, y_edges):
        """Add weights w to a regular 2-D histogram H (rainflow matrix dT x T_jm)."""
        ix = np.floor((x - x_edges[0]) / (x_edges[1] - x_edges[0])).astype(np.int64)
        iy = np.floor((y - y_edges[0]) / (y_edges[1] - y_edges[0])).astype(np.int64)
        nx, ny = x_edges.size - 1, y_edges.size - 1
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (w != 0)
        H += np.bincount(ix[ok] * ny + iy[ok], weights=w[ok], minlength=nx * ny).reshape(nx, ny)

    @staticmethod
    def fast_cycle_damage(inverse, Tj, scale, cycles, T_amb, device, p, edges, block=1 << 20):
        """
        Damage of the 50 Hz cycles, sample by sample. A sample of SECONDS_PER_SAMPLE holds
        F_GRID x SECONDS_PER_SAMPLE identical periods of its operating point; the ripple of the point
        is scaled by the loss ratio of the sample.
        cycles = (dT, offset, t_on, count) per point from periodic_cycles.
        Returns damage per sample, total damage, rainflow matrices (counts, damage) and cycle cells.
        """
        CF = Calculation_functions_class
        dTb, offb, tonb, cntb = cycles
        N = Tj.size
        H_cnt = np.zeros((edges[0].size - 1, edges[1].size - 1)); H_dmg = np.zeros_like(H_cnt)
        D = np.empty(N); cells = []
        per_sample = p.F_GRID * p.SECONDS_PER_SAMPLE
        for s in range(0, N, block):
            e = min(N, s + block)
            ib, Tm, sc, Ta = inverse[s:e], Tj[s:e], scale[s:e], T_amb[s:e]
            Db = np.zeros(e - s)
            for k in range(dTb.shape[1]):
                cnt = per_sample * cntb[ib, k]
                if not np.any(cnt):
                    continue
                dT = dTb[ib, k] * sc
                Tjm = Tm + offb[ib, k] * sc
                ton = tonb[ib, k]
                dmg = cnt * CF.damage_per_cycle(dT, Tjm, ton, device, p)
                Db += dmg
                CF.accumulate_matrix(H_cnt, dT, Tjm, cnt, *edges)
                CF.accumulate_matrix(H_dmg, dT, Tjm, dmg, *edges)
                cells.append(CF.cycle_cells(dT, Tjm, ton, cnt, Ta))
            D[s:e] = Db
        return {"per_sample": D, "total": float(D.sum()), "matrix_counts": H_cnt, "matrix_damage": H_dmg,
                "cells": CF.merge_cells(cells)}

    @staticmethod
    def slow_cycle_damage(series, up, dn, Ta, main_ton, device, p, edges):
        """
        Mission-profile cycles from the T_vj at the sample boundaries `series` (rainflow). In the real signal a slow
        cycle runs from a ripple trough at its cold end to a ripple peak at its hot end and absorbs one
        50 Hz main cycle there (superposition rule of rainflow):
            damage = damage(merged cycle) - damage(absorbed 50 Hz cycle), never below zero.
        up, dn: ripple maximum / minimum at every series point (boundary k carries the ripple of the sample
        that ends there, boundary 0 that of the first sample); main_ton: t_on of the main 50 Hz cycle.
        """
        CF = Calculation_functions_class
        dT0, _, t, cnt, i1, i2 = CF.rainflow_cycles(series, p.SECONDS_PER_SAMPLE, p.SLOW_GATE)
        H_cnt = np.zeros((edges[0].size - 1, edges[1].size - 1)); H_dmg = np.zeros_like(H_cnt)
        z = np.zeros(0)
        if dT0.size == 0:
            e = CF.cycle_cells(z, z, z, z, z)
            return {"total": 0.0, "n_cycles": 0, "matrix_counts": H_cnt, "matrix_damage": H_dmg,
                    "cells_merged": e, "cells_absorbed": e, "end_index": np.zeros(0, int), "damage": z}
        hot = np.where(series[i1] >= series[i2], i1, i2); cold = np.where(series[i1] >= series[i2], i2, i1)
        hi, lo = series[hot] + up[hot], series[cold] + dn[cold]
        dT, Tjm = hi - lo, 0.5 * (hi + lo)
        merged = CF.damage_per_cycle(dT, Tjm, t, device, p)
        main = lambda k: CF.damage_per_cycle(up[k] - dn[k], series[k] + 0.5 * (up[k] + dn[k]), main_ton[k], device, p)
        absorbed = 0.5 * (main(hot) + main(cold))
        dmg = np.maximum(merged - absorbed, 0.0) * cnt
        CF.accumulate_matrix(H_cnt, dT, Tjm, cnt, *edges)
        CF.accumulate_matrix(H_dmg, dT, Tjm, dmg, *edges)
        Ta_c = 0.5 * (Ta[hot] + Ta[cold])
        a_dT = np.r_[up[hot] - dn[hot], up[cold] - dn[cold]]
        a_T = np.r_[series[hot] + 0.5 * (up[hot] + dn[hot]), series[cold] + 0.5 * (up[cold] + dn[cold])]
        return {"total": float(dmg.sum()), "n_cycles": int(dT.size), "matrix_counts": H_cnt, "matrix_damage": H_dmg,
                "cells_merged": CF.cycle_cells(dT, Tjm, t, cnt, Ta_c),
                "cells_absorbed": CF.cycle_cells(a_dT, a_T, np.r_[main_ton[hot], main_ton[cold]],
                                                 -0.5 * np.r_[cnt, cnt], np.r_[Ta[hot], Ta[cold]]),
                "end_index": np.maximum(i1, i2), "damage": dmg}

    # =====================================================================
    # 9. Lifetime models                                  [AN21], [Held97], [Bay08]
    # =====================================================================

    @staticmethod
    def validate_lifetime_model(p):
        if p.LIFETIME_MODEL not in p.LIFETIME_MODELS_ALLOWED:
            raise ValueError(f"LIFETIME_MODEL must be one of {p.LIFETIME_MODELS_ALLOWED}.")
        if p.LIFETIME_MODEL == "curves" and not p.LIFETIME_CURVES:
            raise ValueError("LIFETIME_MODEL 'curves' needs LIFETIME_CURVES (digitised power-cycling curves).")

    @staticmethod
    def cycles_to_failure(dT, Tjm, ton, device, p, A_factor=1.0):
        """
        Cycles to failure N_f of cycles with swing dT [K], mid temperature Tjm [°C] and heating time ton [s].
          "semikron2024"  N_f = A0 A1^b dT^(alpha - b) exp(Ea/(k_B T_jm)) (C + t_on^gamma)/(C + 2^gamma) k_th,
                          b = exp(-(dT - T0)/lambda), t_on >= T_ON_MIN                         [AN21]
          "lesit"         N_f = A dT^alpha exp(Q/(R T_jm))                                       [Held97]
          "bayerer2008"   N_f = K dT^b1 exp(b2/T_j,min) t_on^b3 I^b4 V^b5 D^b6, t_on in its test range [Bay08]
          "curves"        log-log interpolation in dT of the manufacturer curves, linear in 1/T_vj,max
                          between curves, Semikron time factor relative to T_ON_CURVES
        A_factor scales the coefficient (Monte Carlo). dT <= 0 gives N_f = inf.
        """
        dT = np.asarray(dT, float); TjmK = np.asarray(Tjm, float) + T_ABS
        ton = np.broadcast_to(np.asarray(ton, float), dT.shape)
        m = p.LIFETIME_MODEL
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            if m == "semikron2024":
                c = p.PC_SEMIKRON
                b = np.exp(-(dT - c["T0_K"]) / c["lambda_K"])
                t = np.maximum(ton, p.T_ON_MIN)
                ln = (np.log(c["A0"]) + b * np.log(c["A1"]) + (c["alpha"] - b) * np.log(dT)
                      + c["Ea_J"] / (p.K_BOLTZ_J * TjmK)
                      + np.log((c["C"] + t ** c["gamma"]) / (c["C"] + 2.0 ** c["gamma"]))
                      + np.log(p.K_THICKNESS[device]))
            elif m == "lesit":
                c = p.PC_LESIT
                ln = np.log(c["A"]) + c["alpha"] * np.log(dT) + c["Q_J_per_mol"] / (R_GAS * TjmK)
            elif m == "bayerer2008":
                c = p.PC_BAYERER
                t = np.clip(ton, c["t_on_min"], c["t_on_max"])
                ln = (np.log(c["K"]) + c["b1"] * np.log(dT) + c["b2"] / (TjmK - 0.5 * dT)
                      + c["b3"] * np.log(t) + c["b4"] * np.log(c["I_per_wire_A"])
                      + c["b5"] * np.log(c["V_blocking_V"] / 100.0) + c["b6"] * np.log(c["D_wire_um"]))
            elif m == "curves":
                ln = Calculation_functions_class._curves_log_Nf(dT, TjmK + 0.5 * dT, ton, p)
            else:
                raise ValueError(f"Unknown LIFETIME_MODEL '{m}'.")
            Nf = np.exp(np.clip(ln, -700, 700)) * A_factor
        return np.where(dT > 0, Nf, np.inf)

    @staticmethod
    def _curves_log_Nf(dT, TmaxK, ton, p):
        """ln N_f from manufacturer curves {T_vj,max [°C]: {"dT": [K], "Nf": [cycles]}}."""
        curves = p.LIFETIME_CURVES
        Ts = sorted(curves)
        lx = np.log(dT)
        L = []
        for T in Ts:
            x = np.log(np.asarray(curves[T]["dT"], float)); y = np.log(np.asarray(curves[T]["Nf"], float))
            o = np.argsort(x); x, y = x[o], y[o]
            s0, s1 = (y[1] - y[0]) / (x[1] - x[0]), (y[-1] - y[-2]) / (x[-1] - x[-2])
            v = np.interp(lx, x, y)
            v = np.where(lx < x[0], y[0] + s0 * (lx - x[0]), v)
            L.append(np.where(lx > x[-1], y[-1] + s1 * (lx - x[-1]), v))
        if len(Ts) == 1:
            ln = L[0]
        else:
            u = 1.0 / TmaxK; uc = 1.0 / (np.asarray(Ts, float) + T_ABS)
            o = np.argsort(uc); uc = uc[o]; L = np.stack(L)[o]
            j = np.clip(np.searchsorted(uc, u) - 1, 0, uc.size - 2)
            L0 = np.take_along_axis(L, j[None], 0)[0]; L1 = np.take_along_axis(L, (j + 1)[None], 0)[0]
            ln = L0 + (L1 - L0) * (u - uc[j]) / (uc[j + 1] - uc[j])
        c = p.PC_SEMIKRON
        t = np.maximum(ton, p.T_ON_MIN)
        return ln + np.log((c["C"] + t ** c["gamma"]) / (c["C"] + p.T_ON_CURVES ** c["gamma"]))

    @staticmethod
    def damage_per_cycle(dT, Tjm, ton, device, p, A_factor=1.0):
        """1 / N_f of every cycle (0 for dT <= 0 or invalid N_f)."""
        Nf = Calculation_functions_class.cycles_to_failure(dT, Tjm, ton, device, p, A_factor)
        with np.errstate(divide="ignore"):
            return np.where(np.isfinite(Nf) & (Nf > 0), 1.0 / Nf, 0.0)

    # =====================================================================
    # 10. Lifetime over the mission profile                                  [Min45]
    # =====================================================================

    @staticmethod
    def miners_rule_lifetime(damage, profile_hours, p):
        """Damage of one pass of the profile; life = T_profile / D (profile repeated until D = 1)."""
        life = profile_hours / damage if damage > 0 else np.inf
        return {"damage per profile [-]": damage, "profile [h]": profile_hours,
                "life [h]": life, "life [years]": life / p.HOURS_PER_YEAR}

    # =====================================================================
    # 11. Rating checks and reliability                                  [Nov], [Mad]
    # =====================================================================

    @staticmethod
    def rating_checks(op, Tj_I_max, Tj_D_max, T_hs, p):
        """Flags per sample (True = rating exceeded); the run does not stop."""
        return {"flag V_DC > V_SC": (op["VDC [V]"] > p.V_SC) & p.CHECK_V,
                "flag I_pk > I_CRM": (op["I_pk [A]"] > p.IC_RM) & p.CHECK_I,
                "flag I > I_C,DC": (op["I [A]"] > p.IC_DC) & p.CHECK_I,
                "flag Tvj IGBT > Tvj,op,max": (Tj_I_max > p.TVJ_OP_MAX) & p.CHECK_TJ,
                "flag Tvj diode > Tvj,op,max": (Tj_D_max > p.TVJ_OP_MAX) & p.CHECK_TJ,
                "flag T_hs > T_BP,max": (T_hs > p.T_BP_MAX) & p.CHECK_TBP,
                "flag M > M_max": (op["M [-]"] > p.M_MAX[p.MODULATION]) & p.CHECK_M}

    @staticmethod
    def mc_factors(seed, n_par, p):
        """Factors max(1 + sigma z, MC_FLOOR), z standard normal, array (MC_RUNS, n_par)."""
        z = np.random.default_rng(seed).standard_normal((p.MC_RUNS, n_par))
        return np.maximum(1.0 + p.MC_SIGMA * z, p.MC_FLOOR)

    @staticmethod
    def mc_lives(cells, profile_hours, device, p, seed, calibration=1.0):
        """
        Lives [years] of MC_RUNS devices over the profile (MC with semi-dynamic parameters): every
        device draws one set of factors, fixed over the whole profile, applied to all stored cycles:
            temperature rise above ambient x f_P f_R  (losses, thermal resistance)
            T_jm' = T_a + f_P f_R (T_jm - T_a),  dT' = f_P f_R dT,  N_f' = f_A N_f
        A parameter not in MC_VARIED keeps factor 1. calibration = exact damage / cell damage.  [Nov]
        """
        CF = Calculation_functions_class
        names = ("P_LOSS", "R_TH", "A")
        f = CF.mc_factors(seed, len(names), p)
        f = np.where(np.array([n in p.MC_VARIED for n in names])[None, :], f, 1.0)
        cnt, dT, Tjm, ton, Ta = (cells[k] for k in ("count", "dT", "Tjm", "ton", "Ta"))
        if cnt.size == 0:
            return np.full(p.MC_RUNS, np.inf)
        D = np.zeros(p.MC_RUNS)
        step = max(1, int(p.MC_CHUNK // max(cnt.size, 1)))
        for s in range(0, p.MC_RUNS, step):
            e = min(p.MC_RUNS, s + step)
            rise = (f[s:e, 0] * f[s:e, 1])[:, None]
            d = cnt[None, :] * CF.damage_per_cycle(dT[None, :] * rise, Ta[None, :] + rise * (Tjm - Ta)[None, :],
                                                   ton[None, :], device, p, A_factor=f[s:e, 2:3])
            D[s:e] = np.maximum(d.sum(axis=1), 0.0) * calibration
        with np.errstate(divide="ignore"):
            return np.where(D > 0, profile_hours / D / p.HOURS_PER_YEAR, np.inf)

    @staticmethod
    def weibull_fit(t, x):
        """
        Two-parameter Weibull F(t) = 1 - exp(-(t/eta)^beta) through two percentiles of the samples,
        the 63.2 % point (eta) and the B_x point: beta = ln(-ln(1 - x/100)) / ln(B_x / eta). [Mad], [Nov]
        """
        t = np.asarray(t, float)
        t = t[np.isfinite(t) & (t > 0)]
        if t.size < 2:
            return np.inf, np.nan
        eta = np.percentile(t, 100.0 * (1.0 - np.exp(-1.0)))
        bx = np.percentile(t, x)
        return eta, np.log(-np.log(1.0 - x / 100.0)) / np.log(bx / eta)

    @staticmethod
    def b_life(eta, beta, x, n=1):
        """B_x life of one unit (n = 1) or of n identical units in series: eta n^(-1/beta) (-ln(1-x))^(1/beta)."""
        return eta * n ** (-1.0 / beta) * (-np.log(1.0 - x / 100.0)) ** (1.0 / beta)

    @staticmethod
    def reliability(t, eta, beta, n=1):
        """R(t) = exp(-n (t/eta)^beta)."""
        return np.exp(-n * (np.asarray(t, float) / eta) ** beta)

    @staticmethod
    def system_reliability(lives_I, lives_D, p):
        """
        Weibull parameters and B_x lives of the IGBT, the diode, the switch (IGBT and diode in series:
        the shorter of the two lives of every Monte Carlo pair) and the inverter (N_SWITCHES switches
        in series, eta N^(-1/beta)); the inverter B_x read directly from the switch samples is kept as
        a check of the fit.                                                             [Mad] Eq. (19)
        """
        CF = Calculation_functions_class
        x, n = p.B_PERCENT, p.N_SWITCHES
        bx = f"B{x:g}"
        sw = np.minimum(lives_I, lives_D)
        out = {}
        for name, lv in (("IGBT", lives_I), ("Diode", lives_D), ("Switch", sw)):
            eta, beta = CF.weibull_fit(lv, x)
            out[f"MC eta {name} [years]"], out[f"MC beta {name} [-]"] = eta, beta
            out[f"MC {bx} {name} [years]"] = CF.b_life(eta, beta, x)
        eta, beta = out["MC eta Switch [years]"], out["MC beta Switch [-]"]
        q = 100.0 * (1.0 - (1.0 - x / 100.0) ** (1.0 / n))
        out[f"MC eta inverter of {n} [years]"] = eta * n ** (-1.0 / beta)
        out[f"MC {bx} inverter of {n} [years]"] = CF.b_life(eta, beta, x, n=n)
        out[f"MC {bx} inverter of {n} from samples [years]"] = np.percentile(sw[np.isfinite(sw)], q) if np.isfinite(sw).any() else np.inf
        return out, sw

    # =====================================================================
    # 12. Parameter drift                                                   [AN21], [Min45]
    # =====================================================================
    # Every drifting device parameter follows the damage D (0 new, 1 end of life):
    #     p(D) = p0 (1 + eol D^m)                                   (Input_parameters section 11b)
    # The losses, temperatures, cycles and damage (steps 3-10) are solved at DRIFT_LEVELS states with the
    # heat sink sized for the new device (drift_state); ln(life) and T_vj are linear in D between them.
    # The device that limits the switch without drift leads: within a damage step it holds its state, the
    # step lasts dD times its life in that state, and its life is the sum over the steps (midpoint rule),
    #     L = sum_k dD L(D_k)
    # The other device collects dt_k / L_other(D_k) along the same path in time; its life is the time at
    # which that sum reaches 1 (after the last step the end state is held). Without drift every life is
    # the life of Miner's rule.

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
        """Device damage states that are solved, D = 0 ... 1."""
        return np.linspace(0.0, 1.0, max(2, int(p.DRIFT_LEVELS)))

    @staticmethod
    def drift_state(p, D, R_ha):
        """
        Inputs of the module with its devices at damage D: a copy of p with VCE_POINTS x V_CE(D)/V_CE0,
        VF_POINTS x V_F(D)/V_F0 and the Foster r_i of both devices x R_th(D)/R_th0. The heat sink keeps
        R_ha, the value sized for the new device.
        """
        CF = Calculation_functions_class
        q = copy.copy(p)
        fV, fF, fR = (float(CF.drift_factor(n, D, p)) for n in ("V_CE", "V_F", "R_TH"))
        q.VCE_POINTS = {T: {"I": d["I"], "V": np.asarray(d["V"], float) * fV} for T, d in p.VCE_POINTS.items()}
        q.VF_POINTS = {T: {"I": d["I"], "V": np.asarray(d["V"], float) * fF} for T, d in p.VF_POINTS.items()}
        q.FOSTER_IGBT = {"r": np.asarray(p.FOSTER_IGBT["r"], float) * fR, "tau": p.FOSTER_IGBT["tau"]}
        q.FOSTER_DIODE = {"r": np.asarray(p.FOSTER_DIODE["r"], float) * fR, "tau": p.FOSTER_DIODE["tau"]}
        q.RTH_JH_IGBT, q.RTH_JH_DIODE = p.RTH_JH_IGBT * fR, p.RTH_JH_DIODE * fR
        q.R_TH_HA = float(R_ha)
        return q

    @staticmethod
    def interp_levels(levels, A, D):
        """Values at damage D, linear between the solved levels. A: (n_levels, ...)."""
        A = np.asarray(A, float)
        j = int(np.clip(np.searchsorted(levels, D, side="right") - 1, 0, len(levels) - 2))
        w = (D - levels[j]) / (levels[j + 1] - levels[j])
        return A[j] * (1.0 - w) + A[j + 1] * w

    @staticmethod
    def interp_life(levels, L, D):
        """Lives at damage D, ln(L) linear between the solved levels; inf (no damage) where a level is inf."""
        L = np.asarray(L, float)
        j = int(np.clip(np.searchsorted(levels, D, side="right") - 1, 0, len(levels) - 2))
        w = (D - levels[j]) / (levels[j + 1] - levels[j])
        a, b = L[j], L[j + 1]
        fin = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            out = np.exp(np.log(np.where(fin, a, 1.0)) * (1.0 - w) + np.log(np.where(fin, b, 1.0)) * w)
        return np.where(fin, out, np.inf)

    @staticmethod
    def first_crossing(t, D_cum, L_step, L_end):
        """
        Time at which a damage sum reaches 1. t (K+1, R) step ends [years]; D_cum (K+1, R) damage at them;
        L_step (K, R) life in each step [years]; L_end (R,) life in the end state, held after the last step.
        """
        hit = D_cum[1:] >= 1.0
        k = np.argmax(hit, axis=0)
        r = np.arange(D_cum.shape[1])
        with np.errstate(invalid="ignore"):
            t_hit = t[k, r] + (1.0 - D_cum[k, r]) * L_step[k, r]
            t_end = t[-1] + (1.0 - D_cum[-1]) * L_end
        return np.where(hit.any(axis=0), t_hit, t_end)

    @staticmethod
    def drift_lifetime(levels, life, Tmax, p, mc=None):
        """
        Lives of the IGBT, the diode and the switch with parameter drift.
        levels   solved damage states (drift_levels)
        life     {"IGBT", "Diode": Miner life [years] at every level, (n_levels,)}
        Tmax     {"IGBT", "Diode": hottest T_vj incl. the 50 Hz ripple over the profile [°C], (n_levels,)}
        mc       {"IGBT", "Diode": Monte Carlo lives [years], (n_levels, MC_RUNS), same devices at every level}
        Returns dict:
          summary  {"IGBT", "Diode", "Switch": life without and with drift, change, hottest T_vj at the end of
                   life, time at which T_vj,op,max is reached}
          path     DataFrame over the life of the leading device: D, time, parameter changes, hottest T_vj,
                   damage of IGBT and diode
          lives    {"IGBT", "Diode": Monte Carlo lives with drift [years]} (only with mc)
          lead     the device that sets the drift state
        """
        CF = Calculation_functions_class
        D_mid, dD = CF.drift_grid(p)
        D_path = np.r_[0.0, (np.arange(D_mid.size) + 1) * dD]
        devs = ("IGBT", "Diode")
        lead = min(devs, key=lambda d: life[d][0])
        other = devs[1 - devs.index(lead)]

        def path_lives(L, R):
            """Lives of the leading and the other device for R columns of level lives L {dev: (n_levels, R)}."""
            Lk = {d: np.array([CF.interp_life(levels, L[d], D) for D in D_mid]).reshape(D_mid.size, R) for d in devs}
            t = np.vstack([np.zeros(R), np.cumsum(dD * Lk[lead], axis=0)])
            with np.errstate(divide="ignore"):
                D_o = np.vstack([np.zeros(R), np.cumsum(dD * Lk[lead] / Lk[other], axis=0)])
            L_end = np.asarray(L[other][-1], float).reshape(R)
            return {lead: t[-1], other: CF.first_crossing(t, D_o, Lk[other], L_end)}, t[:, 0], D_o[:, 0]

        lv, t, D_o = path_lives({d: np.asarray(life[d], float)[:, None] for d in devs}, 1)
        path = pd.DataFrame({"D of the switch [-]": D_path, "time [years]": t})
        for name in p.DRIFT_PARAMETERS:
            path[f"{name} change [%]"] = 100 * (CF.drift_factor(name, D_path, p) - 1.0)
        for d in devs:
            path[f"T_vj max {d} [°C]"] = [float(CF.interp_levels(levels, Tmax[d], D)) for D in D_path]
        path[f"damage {lead} [-]"] = D_path
        path[f"damage {other} [-]"] = D_o
        summary = {}
        for d in devs:
            s = {"Life, no drift [years]": float(life[d][0]), "Life, with drift [years]": float(lv[d][0])}
            s["Life change by drift [%]"] = (100 * (s["Life, with drift [years]"] / s["Life, no drift [years]"] - 1.0)
                                             if np.isfinite(s["Life, no drift [years]"]) else np.nan)
            Tm = path[f"T_vj max {d} [°C]"].to_numpy(float)
            s["T_vj max at the end of life [°C]"] = float(Tm[-1])
            over = np.flatnonzero(Tm > p.TVJ_OP_MAX)
            if over.size == 0:
                s["T_vj,op,max reached after [years]"] = np.inf
            elif over[0] == 0:
                s["T_vj,op,max reached after [years]"] = 0.0
            else:
                k = over[0]
                s["T_vj,op,max reached after [years]"] = float(np.interp(p.TVJ_OP_MAX, [Tm[k - 1], Tm[k]], [t[k - 1], t[k]]))
            summary[d] = s
        summary["Switch"] = {k: (min(summary["IGBT"][k], summary["Diode"][k]) if "reached" in k or "Life," in k else np.nan)
                             for k in summary["IGBT"]}
        summary["Switch"]["Life change by drift [%]"] = 100 * (summary["Switch"]["Life, with drift [years]"]
                                                               / summary["Switch"]["Life, no drift [years]"] - 1.0)
        summary["Switch"]["T_vj max at the end of life [°C]"] = max(summary["IGBT"]["T_vj max at the end of life [°C]"],
                                                                     summary["Diode"]["T_vj max at the end of life [°C]"])
        for name in p.DRIFT_PARAMETERS:
            summary["Switch"][f"{name} change at the end of life [%]"] = float(path[f"{name} change [%]"].iloc[-1])
        lives = {}
        if mc is not None:
            R = np.asarray(mc["IGBT"]).shape[1]
            lives, _, _ = path_lives({d: np.asarray(mc[d], float) for d in devs}, R)
        return {"summary": summary, "path": path, "lives": lives, "lead": lead}

