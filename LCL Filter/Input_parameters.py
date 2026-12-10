"""
Input_parameters.py

Every input of the LCL filter lifetime and reliability module of PEARL, in one place.
The module evaluates a mission profile: the user gives the active power P, the
reactive power Q and the ambient temperature for every sample (optionally also the grid
and DC-link voltages), and each sample is treated as one operating point. Only quantities that follow directly from other inputs
(rated current, modulation index, sample counts) are derived here. The models are in
Calculation_functions.py, the figures in Plotting_function.py, and mother_function.py
runs the chain and writes the results to

    Results/<time stamp>/Dataframes
    Results/<time stamp>/Figures

System: 1 MVA, 400 V three-phase inverter with an LCL filter (the drift2trafo design).
Electrical model: the PLECS simulation of drift2trafo is replaced by equations. For every
sample, the inverter reference voltage follows from phasor analysis of the filter for the
requested P and Q, the switched voltage from three-phase sine PWM, and the filter currents
and voltages from the linear circuit at every harmonic (periodic steady state of that
sample). The transformer is not modelled: P and Q are defined at the grid-side terminals
of L2, behind an ideal grid with an optional series impedance (L_GRID, R_GRID).
The lifetimes of the samples are combined with Miner's rule.
Drift (optional, section 8b): the capacitor parameters change with the damage D of the can (0 new,
1 end of life), p(D) = p0 (1 + DRIFT_EOL D^m). The capacitance is part of the filter, so its drift
also changes the currents of L1 and L2 and how fast they age.

Sign convention (as in the DC-link capacitor module of PEARL):
    Q > 0 capacitive (Q injected), Q < 0 inductive (Q absorbed).
Temperatures are in °C, lifetimes in hours unless the name says years.
Values marked [20-YEAR DESIGN] set the design point used in every module of PEARL: at 1 MVA, unity
power factor, rated voltages and T_AMB_DESIGN = 40 °C in continuous operation, every component
(one L1, one L2, one can) lives LIFE_DESIGN_YEARS = 20 years (sections 7e and 8).

Sources
    [Han19]    Y. Han et al., "Modeling and stability analysis of LCL-type grid-connected inverters:
               a comprehensive overview," IEEE Access, vol. 7, pp. 114975-115001, 2019
    [Hol03]    D. G. Holmes and T. A. Lipo, Pulse Width Modulation for Power Converters,
               Wiley-IEEE Press, 2003
    [B3237X]   TDK Electronics, FilterCap MKD-AC single phase, B3237X series, 2019-12-02
    [B3236]    TDK Electronics, FilterCap MKP AC single phase, B3236* series, v10, 2026-09-18
    [IEC61071] IEC 61071:2017, Capacitors for power electronics
    [WB14]     H. Wang and F. Blaabjerg, IEEE Trans. Ind. Appl., vol. 50, no. 5, pp. 3569-3578, 2014
    [Zhou19]   D. Zhou et al., IEEE Trans. Power Electron., vol. 34, no. 5, pp. 4665-4677, 2019
    [Zhou20]   D. Zhou, H. Wang and F. Blaabjerg, IEEE Open J. Power Electron., vol. 1, pp. 139-148, 2020
    [Gal]      R. Gallay, "Metallized film capacitor lifetime evaluation and failure mode analysis,"
               CERN-2015-003, doi:10.5170/CERN-2015-003.45
    [C96]      IEEE Std C57.96-2013, Guide for Loading Dry-Type Distribution and Power Transformers
    [60076-1]  IEC 60076-1:2011, Power transformers - Part 1: General
    [60076-6]  IEC 60076-6:2007, Power transformers - Part 6: Reactors
    [60076-11] IEC 60076-11:2018, Power transformers - Part 11: Dry-type transformers
    [60085]    IEC 60085:2007, Electrical insulation - Thermal evaluation and designation
    [Sul]      C. R. Sullivan, IEEE Trans. Power Electron., vol. 14, no. 2, pp. 283-291, 1999
    [NS]       X. Nan and C. R. Sullivan, IEEE PESC, 2003
    [iGSE]     K. Venkatachalam, C. R. Sullivan, T. Abdallah and H. Tacca, IEEE COMPEL, 2002
    [Core]     U.S. DOE NETL, METGLAS 2605-SA1 core datasheet, Rev. 0.1, 2018 (core 4216L1R-B)
    [Mat]      Metglas Inc., Amorphous Alloys for Transformer Cores, 2011
    [Wire]     Elektrisola, Enamelled Copper Wire - Manufacturing Programme and Technical Data, 2009
    [Kaz]      M. K. Kazimierczuk, High-Frequency Magnetic Components, 2nd ed., Wiley-IEEE Press, 2014
    [Inc]      F. P. Incropera et al., Fundamentals of Heat and Mass Transfer, 7th ed., Wiley, 2011
    [Liu17]    Y. Liu et al., IEEE Trans. Ind. Electron., vol. 64, no. 10, pp. 8321-8333, 2017
    [Nov]      M. Novak, A. Sangwongwanich and F. Blaabjerg, IEEE Open J. Power Electron.,
               vol. 2, pp. 523-534, 2021
    [Mad]      V. Madonna et al., IEEE Trans. Transp. Electrific., vol. 7, no. 3, pp. 1888-1900, 2021
    [Min45]    M. A. Miner, "Cumulative damage in fatigue," J. Appl. Mech., vol. 12, pp. A159-A164, 1945
    [1547]     IEEE Std 1547-2018, Standard for Interconnection and Interoperability of Distributed
               Energy Resources with Associated Electric Power Systems Interfaces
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
                                 3600 = hourly, 86400 = daily)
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
        self.TIMESTAMP_FORMAT = "%d.%m.%Y_%H.%M.%S"                          # e.g. 07.12.2026_15.24.00
        self.DATAFRAME_SUBDIR = "Dataframes"
        self.FIGURE_SUBDIR    = "Figures"
        self.SAVE_DATAFRAMES  = True
        self.SAVE_FIGURES     = True

        # =====================================================================
        # 2. Inverter and grid
        # =====================================================================

        self.S_RATED         = 1e6          # [VA]  rated apparent power of the inverter
        self.VG_LL_RATED     = 400.0        # [V]   rated grid line-to-line voltage (rms) at the filter terminals
        self.F_GRID          = 50.0         # [Hz]  grid frequency
        self.VDC_RATED       = 800.0        # [V]   rated DC-link voltage, ideal and constant within a sample [ASSUMED]
                                            #       The filter and the inductors are designed at the rated voltages;
                                            #       the profile voltages VG_LL, VDC are in section 4.
        self.FSW             = 5e3          # [Hz]  switching frequency
        self.N_PHASES        = 3            # [-]   three-phase, three-wire inverter
        self.MODULATION      = "spwm"       # [-]   three-phase sine PWM, no zero-sequence injection  [Hol03]
        self.PWM_SAMPLING    = "center"     # [-]   symmetric regular sampling, one sample per carrier period [Hol03]
        self.L_GRID          = 0.0          # [H]   series inductance of the grid behind L2 (0 = ideal grid) [ASSUMED]
        self.R_GRID          = 0.0          # [Ohm] series resistance of the grid behind L2               [ASSUMED]

        # Derived
        self.VG_PH_RATED = self.VG_LL_RATED / np.sqrt(3.0)                         # [V] rated phase voltage (rms), 230.9 V
        self.I_RATED_RMS = self.S_RATED / (np.sqrt(3.0) * self.VG_LL_RATED)        # [A] rated current (rms), 1443.4 A  [60076-6] 9.4.1
        self.I_RATED_PK  = np.sqrt(2.0) * self.I_RATED_RMS                         # [A] rated peak current, 2041.3 A
        self.M_RATED     = 2.0 * np.sqrt(2.0) * self.VG_PH_RATED / self.VDC_RATED  # [-] 0.816, peak phase voltage / (Vdc/2) [Hol03]
        self.MF          = self.FSW / self.F_GRID                                  # [-] frequency modulation ratio, 100

        # =====================================================================
        # 3. LCL filter
        # =====================================================================

        # 3a. Design inputs of LCL_filter_design_function                          [Han19]
        self.DESIGN = {
            "current_ripple_limit": 0.30,    # [-] inverter-side ripple, fraction of the rated current (0.2 ... 0.3) [Han19]
            "ripple_base":          "rms",   # [-] ripple referred to the rated rms current
            "delta":                0.20,    # [-] attenuation |i_g / i_1| at f_sw                         [Han19]
            "num_C_values":         500,     # [-] capacitor candidates between C_max/500 and C_max
            "C_selection":          "target",# [-] valid C closest to C_target_fraction x C_max
            "C_target_fraction":    0.5,     # [-]
            "C_max_fraction":       0.05,    # [-] capacitor reactive power below 5 % of S_rated            [Han19]
            "L_total_max_fraction": 0.10,    # [-] fundamental drop across L1 + L2 below 10 %               [Han19]
            "fr_min_factor":        10.0,    # [-] resonance above 10 f_grid                                [Han19]
            "fr_max_factor":        0.5,     # [-] resonance below 0.5 f_sw                                 [Han19]
            "L_grid":               0.0,     # [H] grid inductance counted as part of L2 in the design
        }
        self.CHECK_DESIGN = True             # compare the chosen values below with the design function
        self.DESIGN_TOL   = 0.05             # [-] allowed deviation of the chosen values from the design

        # 3b. Chosen components (design result: L1 43.55 uH, L2 7.38 uH, C 823.63 uF, R3 8.301 mOhm)
        self.L1 = 43.55e-6                   # [H]   inverter-side inductor                                [Han19]
        self.L2 = 7.38e-6                    # [H]   grid-side inductor                                    [Han19]
        self.R1 = 0.5e-3                     # [Ohm] series resistance of L1 in the electrical model       [ASSUMED]
        self.R2 = 0.5e-3                     # [Ohm] series resistance of L2 in the electrical model       [ASSUMED]
        self.R3 = 8.301e-3                   # [Ohm] damping resistor in series with C, PD-3               [Han19]
        self.C_NOM = 800e-6                  # [F]   per phase: 2 x 400 uF cans in parallel. The design value
                                             #       823.63 uF lies 2.95 % above, inside the can tolerance  [B3237X] p.15
        self.CAPACITOR_RATING = 1.0          # [-]   capacitance factor, 1 = nominal, 0.8 = 20 % drift

        # 3c. Grid current distortion limits at the filter terminals, in % of the rated current
        #     (checked on I_L2; no background harmonics in the ideal grid)              [1547] 7.3
        self.IEEE1547 = {
            "TRD":   0.05,                                   # [-] total rated-current distortion   [1547] Table 26, Eq. (2)
            "odd":   [(0, 11, 0.040), (11, 17, 0.020), (17, 23, 0.015),
                      (23, 35, 0.006), (35, 50, 0.003)],     # [-] (h from, h below, limit)         [1547] Table 26
            "even":  {2: 0.010, 4: 0.020, 6: 0.030},         # [-] h = 2, 4, 6; h >= 8 as odd ranges [1547] Table 27
            "h_max": 50,                                     # [-] individual limits for h < 50     [1547] Table 26
        }

        # =====================================================================
        # 4. Mission profile
        # =====================================================================
        # P and Q at the grid-side terminals of L2, one value per sample.
        self.P = np.atleast_1d(np.asarray(P_in, dtype=float))          # [W]
        self.Q = np.atleast_1d(np.asarray(Q_in, dtype=float))          # [var] > 0 capacitive, < 0 inductive
        self.PROFILE_SIZE = self.P.size                                # [-] number of samples
        n = (self.PROFILE_SIZE,)
        for name, arr in (("Q_in", self.Q), ("T_amb_in", T_amb_in), ("VG_LL_in", VG_LL_in), ("VDC_in", VDC_in)):
            size = np.size(arr) if arr is not None else 1
            if size not in (1, self.PROFILE_SIZE):
                raise ValueError(f"{name} has {size} samples, P_in has {self.PROFILE_SIZE}; "
                                 f"give one value or one per sample")
        self.T_AMB = np.broadcast_to(np.asarray(T_amb_in, dtype=float), n).copy()   # [°C] cooling air around inductors
                                                                                     #      and capacitors per sample
        self.VG_LL = np.broadcast_to(np.asarray(self.VG_LL_RATED if VG_LL_in is None else VG_LL_in,
                                                dtype=float), n).copy()             # [V] grid voltage (rms, line) per sample
        self.VDC   = np.broadcast_to(np.asarray(self.VDC_RATED if VDC_in is None else VDC_in,
                                                dtype=float), n).copy()             # [V] DC-link voltage per sample
        self.VG_PH = self.VG_LL / np.sqrt(3.0)                                       # [V] grid phase voltage (rms) per sample
        self.SECONDS_PER_SAMPLE = float(seconds_per_sample)            # [s] duration of one sample
        self.S_OFF = 0.0                     # [VA] samples with S below S_OFF are taken as inverter off (disconnected):
                                             #      no losses, components at ambient. 0 = every sample in operation [ASSUMED]

        # Derived
        self.S  = np.hypot(self.P, self.Q)                             # [VA] apparent power per sample
        with np.errstate(divide="ignore", invalid="ignore"):
            self.PF = np.where(self.S > 0, np.abs(self.P) / self.S, 1.0)   # [-] power factor magnitude
        self.PROFILE_HOURS = self.PROFILE_SIZE * self.SECONDS_PER_SAMPLE / 3600.0   # [h] length of the profile

        # Rated point: rated apparent power at unity power factor, rated voltages and T_AMB_DESIGN (section 6).
        # The inductors are designed so that their hot spot reaches the rated hot spot here
        # (section 7e).                                                               [C96] 6.1
        self.RATED_POINT = {"P": self.S_RATED, "Q": 0.0}

        # =====================================================================
        # 5. Numerical settings of the electrical model
        # =====================================================================
        # Every sample is solved as the periodic steady state of its operating point.
        self.SAMPLES_PER_PERIOD = 40000      # [-]  samples per grid period; 0.5 us step, as in drift2trafo
        self.MIN_SAMPLES_PER_SWITCHING_PERIOD = 20   # [-] resolution check of the PWM rendering
        # The PWM fundamental is corrected to the reference voltage, as a current controller would
        self.FUND_ITER_TOL = 1e-6            # [-]  relative error of the PWM fundamental after correction
        self.FUND_ITER_MAX = 20              # [-]
        # Samples with the same rounded operating point are solved once (cache)
        self.P_ROUND     = 100.0             # [W]   rounding step of P for the cache
        self.Q_ROUND     = 100.0             # [var] rounding step of Q for the cache
        self.T_AMB_ROUND = 0.1               # [K]   rounding step of T_AMB for the cache
        self.V_ROUND     = 0.1               # [V]   rounding step of VG_LL and VDC for the cache
        self.H_MAX_COMPONENTS   = 300        # [-]  highest order in the component losses (15 kHz)
        self.H_MAX_ELECTRICAL   = 2000       # [-]  highest order in the electrical quantities (100 kHz)

        # Check of the switched voltage against its reference (check_Vs_quality)
        self.VS_CHECK = {
            "amp_tol":       0.03,   # [-]   fundamental amplitude error
            "phase_tol_deg": 1.0,    # [deg] fundamental phase error
            "avg_rms_tol":   0.02,   # [-]   volt-second tracking error, fraction of the peak
            "baseband_tol":  0.01,   # [-]   largest harmonic below the carrier, fraction of the fundamental
            "carrier_guard": 20,     # [-]   orders kept clear below the carrier
        }

        # Derived
        self.DT = 1.0 / (self.F_GRID * self.SAMPLES_PER_PERIOD)          # [s] time step, 0.5 us
        self.SAMPLES_PER_SWITCHING_PERIOD = 1.0 / (self.FSW * self.DT)    # [-] 400

        # =====================================================================
        # 6. Design ambient
        # =====================================================================
        # The ambient of every sample is T_AMB (section 4).
        self.T_AMB_DESIGN = 40.0     # [°C] cooling air at which the rated point reaches the design hot spot;
                                     #      the maximum permitted by [60076-1] 4.2               [20-YEAR DESIGN]
        self.LIFE_DESIGN_YEARS = 20.0   # [years] life of one L1, one L2 and one can at the rated point and
                                        #         T_AMB_DESIGN, continuous operation           [20-YEAR DESIGN]

        # =====================================================================
        # 7. Inductors L1 and L2
        # =====================================================================
        # 7a. The two inductors: inductance and core scale (all core dimensions x scale)
        self.INDUCTORS = {
            "L1": {"L": self.L1, "CORE_SCALE": 2.5, "signal_I": "I_L1", "signal_V": "V_L1"},
            "L2": {"L": self.L2, "CORE_SCALE": 1.5, "signal_I": "I_L2", "signal_V": "V_L2"},
        }
        self.I_TOL = 0.005           # [-] fundamental flagged above (1 + I_TOL) I_RATED_RMS        [60076-6] 9.4.1

        # 7b. Core material: Metglas 2605SA1
        self.MU_0     = 4.0 * np.pi * 1e-7                  # [H/m]   permeability of free space
        self.RHO_CORE = 7180.0                              # [kg/m3] density                                [Mat]
        self.K_STEIN  = 0.00336922369454695 * self.RHO_CORE # [W/m3]  Steinmetz k (W/kg x density), f in Hz, B in T [Core] Table 5
        self.A_STEIN  = 1.30103359460677                    # [-]     Steinmetz alpha (frequency)            [Core] Table 5
        self.B_STEIN  = 2.13595976775746                    # [-]     Steinmetz beta (flux density)          [Core] Table 5
        self.B_SAT    = 1.56                                # [T]     saturation flux density                [Mat]
        self.B_MAX    = 0.7 * self.B_SAT                    # [T]     design limit, 70 % of saturation       [ASSUMED]
        self.MU_R     = 3000.0                              # [-]     relative permeability, constant        [Core] Fig. 12a

        # 7c. Reference core 4216L1R-B, cut into two C-cores, two gaps, winding on one leg  [Core]
        self.CORE_REF = {"A": 180e-3,   # [m] overall width                              [Core] Table 1
                         "B": 240e-3,   # [m] overall height                             [Core] Table 1
                         "D": 30e-3,    # [m] depth (cast width)                         [Core] Table 1
                         "E": 50e-3,    # [m] build (thickness)                          [Core] Table 1
                         "F": 80e-3,    # [m] window width                               [Core] Table 1
                         "G": 140e-3}   # [m] window height = winding breadth           [Core] Table 1
        self.AE_REF = 1230e-6           # [m2] effective area = k_f D E, k_f = 0.82      [Core] Table 2
        self.LE_REF = 583e-3            # [m]  mean magnetic path length                 [Core] Table 2
        self.LG_LE_MAX = 0.10           # [-]  largest gap ratio l_g / l_e                [Kaz] Ch. 2

        # 7d. Winding: litz bundle of 0.500 mm Amidester 200 strands, grade 1
        self.J_MAX     = 4e6                                # [A/m2]  4 A/mm2, naturally cooled practice    [ASSUMED]
        self.D_STRAND  = 0.500e-3                           # [m]     bare strand diameter                   [Wire] p.4
        self.A_STRAND  = np.pi * self.D_STRAND ** 2 / 4.0   # [m2]    0.19635 mm2                            [Wire] p.4
        self.R_STRAND_20 = 0.08706                          # [Ohm/m] strand resistance at 20 °C, nominal    [Wire] p.5
        self.RHO_CU_20 = self.R_STRAND_20 * self.A_STRAND   # [Ohm m] 1.709e-8
        self.T_K_CU    = 235.0                              # [°C]    temperature constant of copper         [60076-11] Annex D
        self.KU_MAX    = 0.5                                # [-]     largest window utilisation             [Kaz] Ch. 10
        self.K_CU      = 0.4                                # [-]     copper fraction of the winding section [ASSUMED]
        self.K_FIELD   = 1.0                                # [-]     field factor of the 1-D winding field  [Sul]
        self.V_BD      = 2400.0                             # [V]     minimum breakdown voltage, grade 1     [Wire] p.5
        self.T_INDEX_ENAMEL = 210.0                         # [°C]    temperature index of the enamel        [Wire] p.3

        # 7e. Hot spot (loading guide of dry-type transformers, applied by analogy)
        self.INS_CLASS      = 180.0                         # [°C] thermal class of the insulation system  [60085], [ASSUMED]
        self.THETA_HS_RATED = self.INS_CLASS - 10.0         # [°C] rated hot spot, 170 °C, with the normal life
                                                            #      LIFE_NORMAL_H (section 7g)              [C96] 6.1
        # [20-YEAR DESIGN] The inductors are designed for the hot spot at which the ageing law of
        # section 7g gives LIFE_DESIGN_YEARS, not for THETA_HS_RATED: 175 200 h (20 years) instead of
        # 180 000 h (20.55 years) is reached at 170.39 °C, 0.39 K above the rated hot spot and 9.6 K
        # below the class. The design hot spot is derived in Calculation_functions.inductor_constants.
        self.M_EXP          = 0.8                           # [-]  hot-spot rise ~ loss^0.8, natural air   [C96] Eq. (2), [60076-11] 14.3.2
        self.W_CORE         = 1.0                           # [-]  weight of the core loss in the winding hot spot [ASSUMED]
        self.HS_ITER_TOL    = 1e-4                          # [K]  convergence of the hot-spot / resistance iteration
        self.HS_ITER_MAX    = 200                           # [-]

        # 7f. Core temperature check (flag only)
        self.T_CORE_MAX = 150.0      # [°C]     continuous limit of amorphous cores                 [Liu17]
        self.H_CORE     = 10.0       # [W/m2K]  natural convection, radiation neglected             [Inc] Table 1.1
        self.WOUND_LEGS = 1          # [-]      legs covered by the winding

        # 7g. Ageing of the winding insulation
        self.LIFE_NORMAL_H = 180000.0    # [h] normal life at the rated hot spot                    [C96] 6.2 c)
        self.HALVING_K     = 10.0        # [K] life halves per 10 K (resin-encapsulated)            [C96] 6.2 a)

        # =====================================================================
        # 8. Capacitor bank
        # =====================================================================
        # Metallized polypropylene, self-healing AC capacitor; end of life |dC/C| = 3 %   [IEC61071], [B3237X] p.3
        #
        # [20-YEAR DESIGN] Why the datasheet values are changed:
        #   With the datasheet values, a can at the rated point (1 MVA, pf 1, 40 °C) carries 56.8 A at
        #   0.93 V_RMS_R, reaches a hot spot of only 62.1 °C and lasts about 111 years. The voltage is set
        #   by the grid and the filter, so the temperature is the only lever left. As in the DC-link module,
        #   R_s and R_th are both multiplied by the calibration factor K_CAL (hot-spot rise x about K_CAL^2;
        #   the dielectric loss tan d0 stays at its datasheet value). K_CAL = 1.50815 gives a hot spot of
        #   85.0 °C, the largest hot spot of the datasheet, and a life of 20.0 years by the datasheet
        #   lifetime curves: at 0.93 V_RMS_R the can reaches 20 years only at its temperature limit.
        #   The current rating follows from the datasheet's own thermal rule with the calibrated R_s and
        #   R_th: I_max = I_MAX_DATASHEET / K_CAL = 39.8 A, so the 56.8 A of the rated point exceed the
        #   rating of this virtual can (flagged by the rating checks). This is the price of a 20-year film
        #   capacitor at a voltage the design cannot change. K_CAL = 1.0 returns to the real capacitor.
        self.K_CAL        = 1.50815      # [-]   calibration factor on R_s and R_th     # 1.50815            [20-YEAR DESIGN]
                                         #       datasheet: 1.0
        self.CAN_NAME     = "Virtual can for a 20-year life, derived from TDK B32373A2407J050"   # datasheet: "TDK B32373A2407J050"
        self.N_PARALLEL   = 2            # [-]   cans in parallel per phase
        self.C_CAN_R      = 400e-6       # [F]   rated capacitance                                 [B3237X] p.16
        self.C_CAN_TOL    = 0.05         # [-]   capacitance tolerance (J = +/-5 %)                [B3237X] p.15
        self.V_RMS_R      = 250.0        # [V]   rated rms voltage, continuous sinusoidal          [B3237X] p.3
        self.V_N          = 350.0        # [V]   rated AC voltage = largest recurrent peak         [B3237X] p.24, [IEC61071] 3.17
        self.I_MAX_DATASHEET = 60.0      # [A]   largest continuous rms current                    [B3237X] p.16, [IEC61071] 3.23
        self.I_MAX        = self.I_MAX_DATASHEET / self.K_CAL   # [A] 39.8 A, rating of the virtual can [20-YEAR DESIGN]
        self.T_HS_MAX     = 85.0         # [°C]  largest hot spot                                  [B3237X] p.3
        self.T_AMB_MAX    = 70.0         # [°C]  largest operating ambient                         [B3237X] p.3
        self.K_B          = 8.617333e-5  # [eV/K] Boltzmann constant
        self.RS_20_DATASHEET = 1.5e-3    # [Ohm] series resistance at 20 °C. Not in [B3237X]; value of the
                                         #       same rating B32362A2407J050 (400 uF, 250 V)       [B3236] p.10
        self.RS_20        = self.K_CAL * self.RS_20_DATASHEET   # [Ohm] 2.26 mOhm, virtual can  [20-YEAR DESIGN]
        # R_th follows from I_MAX and R_s (Calculation_functions.capacitor_thermal_resistance):
        #   2.22 K/W for the datasheet can, K_CAL x 2.22 = 3.35 K/W for the virtual can
        self.RS_FACTOR_HS = 1.25         # [-]   R_s at the largest hot spot = 1.25 R_s(20 °C)     [B3237X] p.29
        self.T_RS_REF     = 20.0         # [°C]  temperature of RS_20
        self.TAN_D        = 1.0e-3       # [-]   tan delta at 100 Hz, upper limit                  [B3237X] p.3
        self.F_TAN_D      = 100.0        # [Hz]  frequency of TAN_D                                [B3237X] p.3
        self.CAP_ITER_TOL = 1e-6         # [K]   convergence of the hot-spot / R_s iteration
        self.CAP_ITER_MAX = 100          # [-]

        # Lifetime: Arrhenius x inverse power law fitted to the lifetime curves     [WB14] Eq. (1)
        self.T0_REF     = 85.0           # [°C] reference hot spot of the curves                    [B3237X] p.31
        self.T_LIFE_REF = 1.0e5          # [h]  life at V_RMS_R and 85 °C, |dC/C| <= 3 %            [B3237X] p.3
        self.N_RANGE_WB = (7.0, 9.4)     # [-]  voltage exponent of MPP capacitors, for the fit check [WB14] Sec. III-B
        # Curve points {V / V_RMS_R: {"T": hot spot [°C], "L": life [h]}}, read by eye (+/-5 %) [B3237X] Fig. 18
        self.LIFETIME_POINTS = {
            1.3: {"T": np.array([85, 75, 70, 65, 60, 55, 50]),
                  "L": np.array([0.155, 0.33, 0.49, 0.73, 1.05, 1.56, 2.22]) * 1e5},
            1.2: {"T": np.array([85, 75, 70, 65, 60]),
                  "L": np.array([0.28, 0.59, 0.86, 1.29, 1.87]) * 1e5},
            1.1: {"T": np.array([85, 75, 70, 65]),
                  "L": np.array([0.52, 1.05, 1.61, 2.32]) * 1e5},
            1.0: {"T": np.array([85, 75]),
                  "L": np.array([1.0, 2.15]) * 1e5},
            0.9: {"T": np.array([85]),
                  "L": np.array([2.1]) * 1e5},
        }

        # 8b. Parameter drift of the capacitors
        # The parameters of a can change as it ages, following its damage D (D = 0 new, D = 1 end of life
        # by the lifetime model above):
        #     p(D) = p0 (1 + eol D^m)
        # eol is the relative change at the end of life and m the shape (1 linear, > 1 most of the drift
        # near the end of life). The life of a can with drift is the sum over damage steps of its life
        # with the parameters held at each step, L = sum_k dD L(D_k), D_k the midpoints of DRIFT_STEPS
        # steps of dD = 1 / DRIFT_STEPS; without drift this is the life of Miner's rule.         [Min45]
        #   C     capacitance, the end-of-life criterion of the lifetime curves, 3 % drop     [IEC61071], [B3237X] p.3.
        #         C is part of the filter: its drift changes the currents and voltages of the whole filter,
        #         so L1 and L2 age along the path of the capacitors (they keep no drift of their own).
        #   R_S   series resistance, the resistive loss I^2 R_s                               [ASSUMED]
        #   R_TH  hot spot to ambient; off: the thermal path of the can is not expected to age  [ASSUMED]
        # The inductors have no drift parameter: their end of life is the insulation ageing of section 7g.
        # The filter is solved electrically and thermally at DRIFT_LEVELS capacitor states between D = 0
        # and D = 1, linear in between. The rated point (section 4) stays the new filter, so K_CAL still
        # gives 20 years there; the profile figures and rating checks show the new filter.
        self.DRIFT = True                 # [-] master switch: True = the capacitor parameters drift
        self.DRIFT_PARAMETERS = {
            "C":    {"on": True,  "eol": -0.03, "m": 1.0},   # [-] -3 % at end of life      [IEC61071], [B3237X] p.3
            "R_S":  {"on": True,  "eol": +0.20, "m": 1.0},   # [-] +20 % at end of life     [ASSUMED]
            "R_TH": {"on": False, "eol": +0.00, "m": 1.0},   # [-]                          [ASSUMED]
        }
        self.DRIFT_STEPS  = 20             # [-] damage steps from new to end of life (midpoint rule)
        self.DRIFT_LEVELS = 3              # [-] capacitor states solved (D = 0, 0.5, 1 for 3), linear in between

        # =====================================================================
        # 9. Lifetime over the profile and reliability
        # =====================================================================
        # Lifetime: the life of every sample is combined with Miner's rule, D = sum(dt_i / L_i),
        # and the profile is repeated until D = 1.                                        [Min45]
        # Reliability: Monte Carlo with static parameters and a Weibull fit through two
        # percentiles, then series groups (3 L1, 3 L2, 6 cans) and the whole filter.     [Nov], [Mad]
        self.MONTE_CARLO  = True
        self.MC_RUNS      = 10000        # [-] Monte Carlo samples per component                   [Nov] Sec. VI
        self.MC_SIGMA     = 0.05         # [-] relative standard deviation of every varied parameter [Nov]
        self.MC_SEED_IND  = 1            # [-] seed of the inductors (same random numbers in every sample)
        self.MC_SEED_CAP  = 2            # [-] seed of the capacitors
        self.MC_FLOOR     = 0.01         # [-] lower bound of the factors (1 + sigma z), no negative samples
        self.MC_CHUNK     = 2_000_000    # [-] largest array (MC runs x operating points) held at once, memory only
        self.HOURS_PER_YEAR = 8760.0     # [h]
        self.B_PERCENT    = 10.0         # [%] B_x lifetime reported (B10)
        self.N_PER_GROUP  = 3            # [-] inductors of one kind in series, one per phase       [Mad] Eq. (19)
        self.N_CANS       = self.N_PARALLEL * self.N_PHASES   # [-] 6 cans in series (any can ends the bank)
        self.BETA_TESTED  = 3.0          # [-] Weibull shape measured on magnet-wire coils, comparison [Mad] Table II
        self.BETA_REF_CAP = 5.13         # [-] Weibull shape used for the filter capacitors, comparison [Zhou20]
        self.BETA_FILM    = (1.2, 1.8)   # [-] Weibull slopes of film capacitors, comparison        [Gal]

        # =====================================================================
        # 10. Figures
        # =====================================================================
        self.FIG_FORMAT    = "png"       # "pdf" or "png"
        self.FIG_DPI       = 300
        self.FONT_FAMILY   = ["Calibri", "Carlito", "Arial", "DejaVu Sans"]
        self.FONT_SIZE     = 15
        self.FIG_WIDTH     = 6.4         # [in] one-column figure; scaled to 3.5 in in the paper, 15 pt -> 8 pt
        self.FIG_PANEL_H   = 2.4         # [in] height of one panel in stacked figures
        self.PLOT_MAX_POINTS = 4000      # [-] longer profiles are binned: mean per bin as a line, min-max as a band
        self.PLOT_BINS       = 400       # [-] largest number of bins; the bin is the shortest calendar unit
                                         #     (minute, 10 min, hour, 6 h, day, week, month, year) that keeps below it
        self.COLOR_IND     = "#0000FF"   # inductive operation
        self.COLOR_CAP     = "#FF0000"   # capacitive operation
        self.COLOR_RATED   = "#808080"   # rated point / reference lines
        # One colour per component, the same in every figure (Okabe-Ito, colour-vision safe)
        self.COLOR_L1      = "#0072B2"   # inverter-side inductor L1
        self.COLOR_C       = "#D55E00"   # capacitor bank C
        self.COLOR_L2      = "#009E73"   # grid-side inductor L2
        self.COLOR_FILTER  = "#000000"   # whole LCL filter
        self.COLOR_AMB     = "#808080"   # ambient temperature
        self.COLOR_P       = "#0072B2"   # active power
        self.COLOR_Q       = "#CC79A7"   # reactive power
        self.COLOR_S       = "#000000"   # apparent power
