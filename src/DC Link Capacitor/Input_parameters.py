"""
Input_parameters.py

Every input of the DC-link capacitor lifetime and reliability module of PEARL, in one place.
The module evaluates a mission profile: the user gives the active power P, the reactive
power Q and the ambient temperature for every sample (optionally also the grid and DC-link
voltages), and each sample is treated as one operating point. Only quantities that follow
directly from other inputs (rated current, modulation index, sample counts) are derived here.
The models are in Calculation_functions.py, the figures in Plotting_function.py, and
mother_function.py runs the chain and writes the results to

    Results/<time stamp>/Dataframes
    Results/<time stamp>/Figures

System: 1 MVA, 400 V three-phase two-level inverter with an 800 V DC link, the same inverter
as in the LCL filter module of PEARL.
Electrical model: the RMS ripple current of the DC-link capacitor bank caused by the inverter
follows from the analytical expression of Kolar and Round [KR06] Eq. (28), with the phase
current, the modulation index and the displacement angle of every sample. Only the
inverter-side contribution is modelled; ripple from the DC source (PV string, DC/DC stage,
battery) is not included.
Thermal model: hot spot T_HS = T_A + I_rms^2 ESR R_th per can, as defined in the datasheet
[B25694M] p.16 (no calibration factor).
Lifetime: hot-spot and voltage dependent life of every sample, combined with Miner's rule.
Drift (optional, section 7b): the parameters of a can change with its damage D (0 new, 1 end of life),
p(D) = p0 (1 + DRIFT_EOL D^m); the life then follows from the damage steps, L = sum dD L(D).

Sign convention (as in the LCL filter module of PEARL):
    Q > 0 capacitive (Q injected), Q < 0 inductive (Q absorbed).
Temperatures are in °C, lifetimes in hours unless the name says years.
Values marked [ASSUMED] are choices of this module, not taken from a source.
Values marked [20-YEAR DESIGN] are changed from the datasheet on purpose (see section 6): the
calibration factor K_CAL multiplies both the ESR and the thermal resistance of the datasheet, so
that the can reaches a life of exactly LIFE_DESIGN_YEARS = 20 years at 1 MVA, unity power factor and
T_AMB_DESIGN = 40 °C ambient in continuous operation, with the current per can within its rating.
K_CAL = 1 gives the datasheet can. The same design point (40 °C, 20 years) is used in every module of PEARL.

Sources
    [KR06]     J. W. Kolar and S. D. Round, "Analytical calculation of the RMS current stress on the
               DC-link capacitor of voltage-PWM converter systems," IEE Proc. Electr. Power Appl.,
               vol. 153, no. 4, pp. 535-543, 2006
    [Kol99]    J. W. Kolar, T. M. Wolbank and M. Schrödl, "Analytical calculation of the RMS current
               stress on the DC link capacitor of voltage DC link PWM converter systems," Proc. 9th
               Int. Conf. Electrical Machines and Drives (IEE Conf. Publ. 468), pp. 81-89, 1999
    [Hol03]    D. G. Holmes and T. A. Lipo, Pulse Width Modulation for Power Converters,
               Wiley-IEEE Press, 2003
    [B25694M]  TDK Electronics, Film Capacitors - Power Electronic Capacitors, PEC MKP DC,
               MKP DC High Density (Resin top), B25694M, Version 1, January 2026
    [IEC61071] IEC 61071:2017, Capacitors for power electronics
    [WB14]     H. Wang and F. Blaabjerg, "Reliability of capacitors for DC-link applications in power
               electronic converters - an overview," IEEE Trans. Ind. Appl., vol. 50, no. 5,
               pp. 3569-3578, 2014
    [Hos24]    F. Hosseinabadi et al., "A comprehensive overview of reliability assessment strategies
               and testing of power electronics converters," IEEE Open J. Power Electron., vol. 5,
               pp. 473-512, 2024
    [Ste21]    M. Stecca, T. B. Soeiro, L. Ramirez Elizondo, P. Bauer and P. Palensky, "Lifetime
               estimation of grid-connected battery storage and power electronics inverter providing
               primary frequency regulation," IEEE Open J. Ind. Electron. Soc., vol. 2, pp. 240-251, 2021
    [Min45]    M. A. Miner, "Cumulative damage in fatigue," J. Appl. Mech., vol. 12, pp. A159-A164, 1945
    [Nov]      M. Novak, A. Sangwongwanich and F. Blaabjerg, "Monte Carlo-based reliability estimation
               methods for power devices in power electronics systems," IEEE Open J. Power Electron.,
               vol. 2, pp. 523-534, 2021
    [Mad]      V. Madonna et al., "System-level reliability assessment of short duty electric drives
               for aerospace," IEEE Trans. Transp. Electrific., vol. 7, no. 3, pp. 1888-1900, 2021
    [Zhou20]   D. Zhou, H. Wang and F. Blaabjerg, IEEE Open J. Power Electron., vol. 1, pp. 139-148, 2020
    [Gal]      R. Gallay, "Metallized film capacitor lifetime evaluation and failure mode analysis,"
               CERN-2015-003, doi:10.5170/CERN-2015-003.45
"""

import os
import numpy as np

class Input_parameters_class:

    def __init__(self, P_in, Q_in, T_amb_in, seconds_per_sample=1.0, VG_LL_in=None, VDC_in=None):
        """
        P_in               [W]   active power per sample, array
        Q_in               [var] reactive power per sample, array (> 0 capacitive, < 0 inductive)
        T_amb_in           [°C]  ambient temperature per sample, array or one value for all samples
        seconds_per_sample [s]   duration that one sample represents (1 = per-second profile,
                                 60 = per-minute, 3600 = hourly)
        VG_LL_in           [V]   grid line-to-line voltage (rms) per sample, array or one value;
                                 None = VG_LL_RATED for all samples
        VDC_in             [V]   DC-link voltage per sample, array or one value;
                                 None = VDC_RATED for all samples
        """

        # =====================================================================
        # 1. Results folder
        # =====================================================================
        # Every run writes to RESULTS_DIR/<time stamp>/DATAFRAME_SUBDIR and FIGURE_SUBDIR.
        self.BASE_DIR         = os.path.dirname(os.path.abspath(__file__))   # folder of this file
        self.RESULTS_DIR      = os.path.join(self.BASE_DIR, "Results")
        self.TIMESTAMP_FORMAT = "%d.%m.%Y_%H.%M.%S"                          # e.g. 08.12.2026_11.49.00
        self.DATAFRAME_SUBDIR = "Dataframes"
        self.FIGURE_SUBDIR    = "Figures"
        self.SAVE_DATAFRAMES  = True
        self.SAVE_FIGURES     = True

        # =====================================================================
        # 2. Inverter and grid
        # =====================================================================
        self.S_RATED     = 1e6          # [VA]  rated apparent power of the inverter
        self.VG_LL_RATED = 400.0        # [V]   rated grid line-to-line voltage (rms)
        self.VDC_RATED   = 800.0        # [V]   rated DC-link voltage                                      [ASSUMED]
        self.F_GRID      = 50.0         # [Hz]  grid frequency
        self.FSW         = 5e3          # [Hz]  switching frequency, as in the LCL filter module
        self.N_PHASES    = 3            # [-]   three-phase, three-wire, two-level inverter
        self.MODULATION  = "spwm"       # [-]   "spwm" (sine PWM) or "svm" (space vector / third-harmonic
                                        #       injection); sets only the linear limit M_MAX below      [Hol03]
        # Largest modulation index of linear modulation, M = peak phase voltage / (V_DC / 2)        [KR06] Eq. (5)
        self.M_MAX = {"spwm": 1.0,                        # [-] sine PWM                                [Hol03]
                      "svm":  2.0 / np.sqrt(3.0)}         # [-] 1.155, space vector modulation          [KR06] Eq. (5)

        # Derived
        self.VG_PH_RATED = self.VG_LL_RATED / np.sqrt(3.0)                          # [V] 230.9 V phase (rms)
        self.I_RATED_RMS = self.S_RATED / (np.sqrt(3.0) * self.VG_LL_RATED)         # [A] 1443.4 A rated phase current (rms)
        self.M_RATED     = 2.0 * np.sqrt(2.0) * self.VG_PH_RATED / self.VDC_RATED  # [-] 0.816                [KR06] Eq. (5)

        # =====================================================================
        # 3. Mission profile
        # =====================================================================
        # P and Q at the AC terminals of the inverter, one value per sample.
        self.P = np.atleast_1d(np.asarray(P_in, dtype=float))          # [W]
        self.Q = np.atleast_1d(np.asarray(Q_in, dtype=float))          # [var] > 0 capacitive, < 0 inductive
        self.PROFILE_SIZE = self.P.size                                # [-] number of samples
        n = (self.PROFILE_SIZE,)
        for name, arr in (("Q_in", self.Q), ("T_amb_in", T_amb_in), ("VG_LL_in", VG_LL_in), ("VDC_in", VDC_in)):
            size = np.size(arr) if arr is not None else 1
            if size not in (1, self.PROFILE_SIZE):
                raise ValueError(f"{name} has {size} samples, P_in has {self.PROFILE_SIZE}; "
                                 f"give one value or one per sample")
        self.T_AMB = np.broadcast_to(np.asarray(T_amb_in, dtype=float), n).copy()   # [°C] air around the cans,
                                                                                     #      as defined in [B25694M] p.16
        self.VG_LL = np.broadcast_to(np.asarray(self.VG_LL_RATED if VG_LL_in is None else VG_LL_in,
                                                dtype=float), n).copy()             # [V] grid voltage per sample
        self.VDC   = np.broadcast_to(np.asarray(self.VDC_RATED if VDC_in is None else VDC_in,
                                                dtype=float), n).copy()             # [V] DC-link voltage per sample
        self.SECONDS_PER_SAMPLE = float(seconds_per_sample)            # [s] duration of one sample
        self.S_OFF = 0.0                     # [VA] samples with S below S_OFF are taken as inverter off: no ripple
                                             #      current, cans at ambient, DC link still at VDC. 0 = always on [ASSUMED]

        # Derived
        self.S  = np.hypot(self.P, self.Q)                             # [VA] apparent power per sample
        with np.errstate(divide="ignore", invalid="ignore"):
            self.PF = np.where(self.S > 0, np.abs(self.P) / self.S, 1.0)   # [-] power factor magnitude
        self.PROFILE_HOURS = self.PROFILE_SIZE * self.SECONDS_PER_SAMPLE / 3600.0   # [h] length of the profile

        # Rated (design) point: rated apparent power at unity power factor, rated voltages and
        # T_AMB_DESIGN (section 5). At unity power factor the ripple current of [KR06] Eq. (28)
        # is largest for M_RATED = 0.816, so the bank is sized here.
        self.RATED_POINT = {"P": self.S_RATED, "Q": 0.0}

        # =====================================================================
        # 4. DC-link ripple current model
        # =====================================================================
        # I_C,rms = I_N,rms sqrt( 2M [ sqrt(3)/(4 pi) + cos^2(phi) (sqrt(3)/pi - 9M/16) ] )   [KR06] Eq. (28)
        # Assumes sinusoidal phase currents and a constant DC-link voltage; the neglected
        # current ripple gives errors below 8 % for a relative ripple up to about 0.75.          [KR06] Sec. 5
        # The rms value is to a first approximation independent of the modulation scheme.        [KR06] Sec. 3.2
        self.I_DC_SOURCE_RMS = 0.0       # [A] ripple current from the DC source side, added in quadrature
                                         #     (uncorrelated with the inverter side)                [KR06] Eq. (25), [ASSUMED] 0

        # =====================================================================
        # 5. Design ambient
        # =====================================================================
        # The ambient of every sample is T_AMB (section 3).
        self.T_AMB_DESIGN = 40.0     # [°C] ambient of the rated point, the largest cooling-air temperature,
                                     #      as in the LCL filter and IGBT modules                     [20-YEAR DESIGN]
        self.LIFE_DESIGN_YEARS = 20.0   # [years] life of one can at the rated point and T_AMB_DESIGN,
                                        #         continuous operation (sets K_CAL, section 6)      [20-YEAR DESIGN]

        # =====================================================================
        # 6. Capacitor bank
        # =====================================================================
        # Metallized polypropylene DC-link capacitor, self-healing, aluminium can with resin top   [B25694M] p.2
        #
        # [20-YEAR DESIGN] Why the datasheet values are changed:
        #   With the datasheet values, a can at the rated point (1 MVA, pf 1, 800 V, 40 °C) carries
        #   110.5 A, reaches a hot spot of only 52.3 °C and lasts about 334 years: the bank size is set
        #   by the current rating (884 A / 120 A per can -> 8 cans), not by the lifetime. Fewer cans would
        #   exceed the current rating. To obtain a can that lasts exactly 20 years at that point without
        #   exceeding its current rating, its temperature rise is raised instead. The rise is
        #   I^2 ESR R_th [B25694M] p.16, so ESR and R_th are both multiplied by the same calibration
        #   factor K_CAL (ESR x R_th x K_CAL^2). K_CAL = 1.78150 gives a hot spot of 79.0 °C (limit 85 °C)
        #   and a life of 20.0 years by the datasheet lifetime curves. This describes a smaller can
        #   (higher ESR, less surface for cooling) that is fully used by the 20-year target.
        #   The current ratings follow from the datasheet's own thermal rule with the calibrated ESR and
        #   R_th (section 6c), so the virtual datasheet stays consistent. The lifetime data (L_REF,
        #   LIFETIME_POINTS) are the datasheet values. K_CAL = 1.0 returns to the real capacitor.
        self.K_CAL = 1.78150               # [-] calibration factor on ESR and R_TH   # 1.78150                     [20-YEAR DESIGN]
                                           #     datasheet: 1.0 (was 2.09644 for a 25 °C design ambient)
        self.CAN_NAME       = "Virtual can for a 20-year life, derived from TDK B25694M0238K903"   # datasheet: "TDK B25694M0238K903"
        self.CAPACITOR_TYPE = "film"       # [-] "film" or "electrolytic", selects the admissible lifetime models
        self.N_SERIES       = 1            # [-] cans in series (V_DC shared equally)
        self.N_PARALLEL     = 8            # [-] cans in parallel (ripple current shared equally).
                                           #     884 A at the rated point / 120 A per can -> 8             [KR06] Eq. (28), [B25694M] p.4

        # 6a. Ratings                                                                     [B25694M] p.3-4
        self.C_R      = 2305e-6            # [F]   rated capacitance at 20 °C, 100 Hz                         [B25694M] p.4, p.15
        self.C_TOL    = 0.10               # [-]   capacitance tolerance (K = +/-10 %)                        [B25694M] p.3
        self.V_R      = 900.0              # [V]   rated DC voltage = largest continuous operating peak       [B25694M] p.4, p.15
        # Largest permissible voltage: (factor of V_R, largest daily duration)                 [B25694M] p.3
        self.V_MAX_TABLE = [(1.10, "30 % of on-load daily duration"),
                            (1.15, "30 min daily"),
                            (1.20, "5 min daily"),
                            (1.30, "1 min daily")]
        self.V_TT     = 1.5 * self.V_R     # [V]   voltage test between terminals, 10 s                       [B25694M] p.3
        # Largest continuous rms current per can at the given ambient, datasheet table          [B25694M] p.4
        #   60 °C ambient: T_HS <= 85 °C with Delta T <= 25 K; 70 °C ambient: Delta T <= 15 K;
        #   natural convection 10 W/(m2 K). Typical values at 1 kHz. Held at 120 A below 60 °C.   [B25694M] p.4 notes 2/3, p.11
        #   The rating used in the checks, I_MAX_POINTS, is derived in section 6c.
        self.I_MAX_DATASHEET = {"T_amb": np.array([60.0, 70.0]),        # [°C]
                                "I_max": np.array([120.0, 115.0])}      # [A]
        self.I_PEAK   = 15.8e3             # [A]   largest repetitive peak current                            [B25694M] p.4
        self.I_SURGE  = 47.5e3             # [A]   largest surge current                                      [B25694M] p.4

        # 6b. Losses
        # Only ripple losses I^2 ESR are counted. The datasheet gives no insulation resistance,
        # so leakage losses are not modelled (below 0.1 W for comparable film cans).            [ASSUMED]
        self.ESR_DATASHEET = 0.67e-3       # [Ohm] ESR, typical at 1 kHz                                      [B25694M] p.4 note 4
        self.ESR      = self.K_CAL * self.ESR_DATASHEET   # [Ohm] 1.194 mOhm with K_CAL = 1.78150       [20-YEAR DESIGN]
        self.F_ESR    = 1e3                # [Hz]  frequency of ESR                                           [B25694M] p.4
        # The ripple lies around FSW and its sidebands. ESR = R_s + tan(d0)/(w C) [B25694M] p.16;
        # tan(d0) is not given, but with about 2e-4 for polypropylene and C = 2305 uF the dielectric
        # term is about 2 % of ESR at 1 kHz and smaller at FSW, so ESR is used at FSW unchanged and
        # independent of temperature.                                                            [ASSUMED]
        self.LSELF    = 75e-9              # [H]   self inductance                                            [B25694M] p.4

        # 6c. Thermal
        # T_HS = T_A + I_rms^2 ESR R_th                                                          [B25694M] p.16
        self.R_TH_DATASHEET = 1.5          # [K/W] ambient to hot spot, natural convection 10 W/(m2 K)        [B25694M] p.4 note 6
        self.R_TH     = self.K_CAL * self.R_TH_DATASHEET  # [K/W] 2.672 K/W with K_CAL = 1.78150        [20-YEAR DESIGN]
        self.T_HS_MAX = 85.0               # [°C]  largest hot-spot temperature                               [B25694M] p.3
        self.T_MIN    = -40.0              # [°C]  lower category temperature                                 [B25694M] p.3
        self.T_UPPER  = 85.0               # [°C]  upper category temperature, climatic category 40/85/56     [B25694M] p.3

        # Current rating used in the checks: the datasheet table, limited by the thermal rule
        # T_HS_MAX = T_A + I_max^2 ESR R_th, i.e. I_max = sqrt((T_HS_MAX - T_A) / (ESR R_th))   [B25694M] p.4, p.16
        #   K_CAL = 1.0:     120 A, 120 A, 120 A, 115 A at 25, 40, 60, 70 °C (the datasheet values)
        #   K_CAL = 1.78150: 120.0 A, 118.8 A, 88.5 A, 68.6 A. The 110.5 A of the rated point is within the
        #   rating at 40 °C; above about 46 °C ambient this virtual can is overloaded: it is designed for 40 °C.
        T_pts = np.array([25.0, 40.0, 60.0, 70.0])                                                 # [°C]
        I_ds  = np.interp(T_pts, self.I_MAX_DATASHEET["T_amb"], self.I_MAX_DATASHEET["I_max"])     # [A] 120 A held below 60 °C
        I_th  = np.sqrt((self.T_HS_MAX - T_pts) / (self.ESR * self.R_TH))                          # [A]
        self.I_MAX_POINTS = {"T_amb": T_pts, "I_max": np.round(np.minimum(I_ds, I_th), 1)}

        # 6d. Mechanical (documentation only)                                                    [B25694M] p.4
        self.CAN_D    = 116e-3             # [m]   diameter
        self.CAN_HC   = 255e-3             # [m]   case height
        self.CAN_MASS = 2.9                # [kg]  weight

        # =====================================================================
        # 7. Lifetime of one can
        # =====================================================================
        # End of life: capacitance drop above 3 %                                                [B25694M] p.13
        self.L_REF      = 1.0e5            # [h]   life at T_HS = 75 °C and V_R, continuous operation         [B25694M] p.3
        self.T_HS_REF   = 75.0             # [°C]  hot spot of L_REF                                          [B25694M] p.3
        self.V_REF      = self.V_R         # [V]   voltage of L_REF                                           [B25694M] p.3
        self.FIT_REF    = 50.0             # [FIT] failure rate at V_R and 70 °C, comparison only             [B25694M] p.3, p.14
        self.K_B        = 8.617333e-5      # [eV/K] Boltzmann constant

        # Lifetime: Arrhenius x inverse power law                                     [WB14] Eq. (1), [Hos24] Eq. (6)
        #     L = L_REF (V / V_REF)^-n exp( Ea/K_B (1/T_HS - 1/T_HS_REF) ),  T in K
        # Model: "arrhenius_fit" Ea and n fitted to LIFETIME_POINTS, anchored at L_REF        (default)
        #        "arrhenius_wb"  Ea and n fixed to EA_WB and N_V_WB below
        #        "graph"         interpolation of LIFETIME_POINTS in V / V_R and T_HS
        self.LIFETIME_MODEL = "arrhenius_fit"

        # Curve points {V_OP / V_R: {"T": hot spot [°C], "L": life [h]}}, read by eye at the voltage
        # gridlines (+/-5 %); only points inside the chart (life <= 200 000 h)        [B25694M] p.13
        self.LIFETIME_POINTS = {
            1.20: {"T": np.array([85, 80, 75, 70, 65, 60]),
                   "L": np.array([0.086, 0.142, 0.233, 0.379, 0.64, 1.05]) * 1e5},
            1.15: {"T": np.array([85, 80, 75, 70, 65, 60]),
                   "L": np.array([0.121, 0.199, 0.327, 0.533, 0.90, 1.47]) * 1e5},
            1.10: {"T": np.array([85, 80, 75, 70, 65]),
                   "L": np.array([0.173, 0.285, 0.467, 0.76, 1.28]) * 1e5},
            1.05: {"T": np.array([85, 80, 75, 70, 65]),
                   "L": np.array([0.25, 0.413, 0.677, 1.10, 1.86]) * 1e5},
            1.00: {"T": np.array([85, 80, 75, 70]),
                   "L": np.array([0.37, 0.61, 1.00, 1.63]) * 1e5},
            0.95: {"T": np.array([85, 80, 75]),
                   "L": np.array([0.558, 0.92, 1.51]) * 1e5},
            0.90: {"T": np.array([85, 80]),
                   "L": np.array([0.86, 1.42]) * 1e5},
            0.85: {"T": np.array([85]),
                   "L": np.array([1.36]) * 1e5},
        }

        # Literature constants: "arrhenius_wb" model, and range check of the fitted values
        self.N_V_WB     = 7.0              # [-]  voltage exponent, lower end for MPP capacitors             [WB14] Sec. III-B
        self.N_RANGE_WB = (7.0, 9.4)       # [-]  voltage exponent of MPP capacitors                         [WB14] Sec. III-B
        self.EA_WB      = 0.94             # [eV] activation energy; life halves per 10 K near 398 K          [WB14] Eq. (2)

        # Admissible lifetime models per capacitor technology                                    [Hos24] Eqs. (6)-(12)
        self.LIFETIME_MODELS_ALLOWED = {"film":         ("arrhenius_fit", "arrhenius_wb", "graph"),
                                        "electrolytic": ("arrhenius_fit", "arrhenius_wb", "graph")}

        # 7b. Parameter drift
        # The parameters of a can change as it ages. Every drifting parameter follows the damage D of the
        # can (D = 0 new, D = 1 end of life by the lifetime model, section 7):
        #     p(D) = p0 (1 + eol D^m)
        # eol is the relative change at the end of life and m the shape (1 linear, > 1 most of the drift
        # near the end of life). Damage and drift are coupled: a higher ESR raises the hot spot, which
        # shortens the life and makes D grow faster. The life with drift is the sum over damage steps of
        # the life with the parameters held at each step,                                      [Min45]
        #     L = sum_k dD L(D_k),   D_k the midpoints of DRIFT_STEPS steps of dD = 1 / DRIFT_STEPS
        # Without drift this is the life of Miner's rule. The rated point (section 3) is always the new can,
        # so K_CAL still gives 20 years there. Drift applies to the lifetime, the Monte Carlo and the
        # hot-spot check over the life; the profile figures and tables show the new can.
        #   ESR   ripple loss I^2 ESR, so the hot-spot rise follows it                         [B25694M] p.16
        #   R_TH  hot-spot rise likewise; off: the thermal path of the can is not expected to age  [ASSUMED]
        #   C     the end-of-life criterion of the lifetime curves, a capacitance drop of 3 %  [B25694M] p.13.
        #         The ripple current follows from the inverter [KR06], not from C, so C changes no stress
        #         here; it is followed over the life for the results.
        self.DRIFT = True                 # [-] master switch: True = parameters drift with the damage
        self.DRIFT_PARAMETERS = {
            "ESR":  {"on": True,  "eol": +0.20, "m": 1.0},   # [-] +20 % at end of life             [ASSUMED]
            "R_TH": {"on": False, "eol": +0.20, "m": 1.0},   # [-]                                  [ASSUMED]
            "C":    {"on": True,  "eol": -0.03, "m": 1.0},   # [-] -3 % at end of life              [B25694M] p.13
        }
        self.DRIFT_STEPS = 20              # [-] damage steps from new to end of life (midpoint rule)

        # =====================================================================
        # 8. Rating checks (flagged per sample, the run does not stop)
        # =====================================================================
        self.CHECK_V   = True              # V_DC / N_SERIES <= V_R (and V_MAX_TABLE for short excursions)   [B25694M] p.3
        self.CHECK_I   = True              # I_rms per can <= I_max at T_AMB (I_MAX_POINTS)                  [B25694M] p.4, p.11
        self.CHECK_THS = True              # T_HS <= T_HS_MAX                                                [B25694M] p.3
        self.CHECK_M   = True              # modulation index <= M_MAX[MODULATION]                           [KR06] Eq. (5)

        # =====================================================================
        # 9. Lifetime over the profile and reliability
        # =====================================================================
        # Lifetime: the life of every sample is combined with Miner's rule, D = sum(dt_i / L_i),
        # and the profile is repeated until D = 1.                                        [Min45], [Ste21] Eq. (19)
        # Reliability: Monte Carlo with semi-dynamic parameters (MC-SDP, [Nov] Sec. IV-B) over the whole
        # profile, Weibull fit through two percentiles, then the bank as N_CANS cans in series. [Nov], [Mad]
        self.MONTE_CARLO  = True
        self.MC_RUNS      = 10000          # [-] Monte Carlo samples per can                              [Nov] Sec. VI
        self.MC_SIGMA     = 0.05           # [-] relative standard deviation of every varied parameter    [Nov]
        self.MC_VARIED    = ("ESR", "R_TH", "L_REF")   # [-] parameters varied in every run               [ASSUMED]
        self.MC_SEED      = 2              # [-] seed (same random numbers for every sample)
        self.MC_FLOOR     = 0.01           # [-] lower bound of the factors (1 + sigma z), no negative samples
        self.MC_CHUNK     = 2_000_000      # [-] largest array (MC runs x operating points) held at once, memory only
        self.HOURS_PER_YEAR = 8760.0       # [h]
        self.B_PERCENT    = 10.0           # [%] B_x lifetime reported (B10)
        self.N_CANS       = self.N_SERIES * self.N_PARALLEL   # [-] 8 cans, any can ends the bank        [Mad] Eq. (19)
        self.BETA_REF_CAP = 5.13           # [-] Weibull shape of film capacitors, comparison             [Zhou20]
        self.BETA_FILM    = (1.2, 1.8)     # [-] Weibull slopes of film capacitors, comparison             [Gal]

        # Numerics: samples with the same rounded operating point are evaluated once
        self.P_ROUND     = 100.0           # [W]   rounding step of P
        self.Q_ROUND     = 100.0           # [var] rounding step of Q
        self.T_AMB_ROUND = 0.1             # [K]   rounding step of T_AMB
        self.V_ROUND     = 0.1             # [V]   rounding step of VG_LL and VDC

        # =====================================================================
        # 10. Figures
        # =====================================================================
        self.FIG_FORMAT    = "png"         # "pdf" or "png"
        self.FIG_DPI       = 300
        self.FONT_FAMILY   = ["Calibri", "Carlito", "Arial", "DejaVu Sans"]
        self.FONT_SIZE     = 15
        self.FIG_WIDTH     = 6.4           # [in] one-column figure
        self.FIG_PANEL_H   = 2.4           # [in] height of one panel in stacked figures
        self.PLOT_MAX_POINTS = 4000        # [-] longer profiles are binned: mean per bin as a line, min-max as a band
        self.PLOT_BINS       = 400         # [-] largest number of bins; the bin is the shortest calendar unit
                                           #     (minute, 10 min, hour, 6 h, day, week, month, year) that keeps below it
        self.COLOR_IND     = "#0000FF"     # inductive operation
        self.COLOR_CAP     = "#FF0000"     # capacitive operation
        self.COLOR_RATED   = "#808080"     # rated point / reference lines and limits
        # Okabe-Ito, colour-vision safe; COLOR_C as for the capacitor in the LCL filter module
        self.COLOR_C       = "#D55E00"     # one can
        self.COLOR_BANK    = "#000000"     # whole capacitor bank
        self.COLOR_AMB     = "#808080"     # ambient temperature
        self.COLOR_P       = "#0072B2"     # active power
        self.COLOR_Q       = "#CC79A7"     # reactive power
        self.COLOR_S       = "#000000"     # apparent power
        self.COLOR_V       = "#009E73"     # voltages