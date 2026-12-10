"""
Input_parameters.py

Every input of the IGBT and diode lifetime and reliability module of PEARL, in one place.
The module evaluates a mission profile: the user gives the active power P, the reactive
power Q and the ambient temperature for every sample (optionally also the grid and DC-link
voltages), and each sample is treated as one operating point. Only quantities that follow
directly from other inputs (rated current, modulation index, sample counts) are derived here.
The models are in Calculation_functions.py, the figures in Plotting_function.py, and
mother_function.py runs the chain and writes the results to

    Results/<time stamp>/Dataframes
    Results/<time stamp>/Figures

System: 1 MVA, 400 V three-phase two-level inverter with an 800 V DC link, the same inverter
as in the LCL filter and DC-link capacitor modules of PEARL. One half-bridge IGBT module
(FF1800R12IE5P, 1200 V, 1800 A) per phase: 6 IGBTs and 6 anti-parallel diodes.

Electrical model: sinusoidal phase current, carrier-based PWM with constant DC-link voltage.
Losses are switching-period averaged: no switching transients are simulated.
Thermal model: datasheet Foster network junction -> heat sink (thermal interface material
included [FF1800] p.2-3), one heat sink per module, heat sink -> ambient.
Lifetime: power-cycling model of the junction temperature cycles (50 Hz cycles of the
operating point and slow cycles of the mission profile), combined with Miner's rule.

Loss model (implemented in Calculation_functions.py). For the upper IGBT and upper diode of
one leg, phase current i(t) = sqrt(2) I sin(wt), duty cycle d(t) of the upper switch:
    Conduction    V_CE(i, T) = V_CE0(T) + r_CE(T) i         (fit to VCE_POINTS)          [SAM15] 3.3.2
                  p_cond,T = d (V_CE0 + r_CE i) i            for i > 0
                  p_cond,D = d (V_F0  + r_F  |i|) |i|        for i < 0                    [Bie04]
                  + module lead resistance R_LEAD i^2 while the device conducts            [FF1800] p.4
    Switching     p_sw,T  = f_sw E_ts(T) (i / I_REF)^K_I,T (V_DC / V_REF)^K_V,T     for i > 0
                  p_rec,D = f_sw E_rec(T) (|i| / I_REF)^K_I,D (V_DC / V_REF)^K_V,D  for i < 0  [SAM15] 3.3.3
    Period averages of these expressions are the textbook formulas, e.g.
                  P_cond,T = V_CE0 I^ (1/2pi + M cos(phi)/8) + r_CE I^^2 (1/8 + M cos(phi)/(3 pi))
                  P_sw,T   = f_sw E_ts (I^ / (pi I_REF)) (V_DC / V_REF)^K_V   (K_I = 1)  [Bie04], [SAM15]
    Switching energies, SWITCHING_ENERGY_SOURCE:
        "datasheet"  E_on, E_off, E_rec from the datasheet table (section 7c), the default
        "times"      no energies in the datasheet: estimated from the switching times
                     E_on  = K_ON  1/2 V_REF I_REF t_r          (linear current rise)
                     E_off = K_OFF 1/2 V_REF I_REF t_f          (linear current fall)
                     E_rec = K_REC Q_rr V_REF                   (recovery charge)       [SAM15] 3.3.3
                     The delay times t_d(on), t_d(off) carry no loss and are not used.
    Temperature   every datasheet value given at 25, 125 and 175 °C is interpolated linearly in T_vj;
                  T_vj and the losses are iterated (electro-thermal coupling).

Sign convention (as in the LCL filter and DC-link modules of PEARL):
    Q > 0 capacitive (Q injected), Q < 0 inductive (Q absorbed).
Temperatures are in °C, lifetimes in hours unless the name says years, power-cycling lives in cycles.
Values marked [ASSUMED] are choices of this module, not taken from a source.
Values marked [TO DIGITISE] still have to be read from a datasheet figure.
Values marked [20-YEAR DESIGN] set the design point used in every module of PEARL: at 1 MVA, unity
power factor, rated voltages and T_AMB_DESIGN = 40 °C in continuous operation, the switch lives
LIFE_DESIGN_YEARS = 20 years. Here the heat sink is sized for it (section 8b).

Sources
    [FF1800]   Infineon Technologies, FF1800R12IE5P, PrimePACK 3+ B-series module with Trench/Fieldstop
               IGBT5, Emitter Controlled 5 diode and pre-applied thermal interface material,
               Datasheet V3.1, 2020-06-17
    [Hol03]    D. G. Holmes and T. A. Lipo, Pulse Width Modulation for Power Converters,
               Wiley-IEEE Press, 2003
    [SAM15]    A. Wintrich, U. Nicolai, W. Tursky and T. Reimann, Application Manual Power
               Semiconductors, 2nd ed., SEMIKRON International GmbH, 2015
    [Bie04]    M. H. Bierhoff and F. W. Fuchs, "Semiconductor losses in voltage source and current
               source IGBT converters based on analytical derivation," Proc. IEEE PESC, pp. 2836-2842, 2004
    [AN21]     A. Wintrich, "Power cycle model for IGBT product lines," Application Note AN 21-001,
               rev. 02, Semikron Danfoss International GmbH, 2024
    [Held97]   M. Held, P. Jacob, G. Nicoletti, P. Scacco and M.-H. Poech, "Fast power cycling test for
               IGBT modules in traction application," Proc. PEDS, pp. 425-430, 1997
    [Bay08]    R. Bayerer, T. Herrmann, T. Licht, J. Lutz and M. Feller, "Model for power cycling lifetime
               of IGBT modules - various factors influencing lifetime," Proc. CIPS, 2008
    [ASTM]     ASTM E1049-85 (2017), Standard Practices for Cycle Counting in Fatigue Analysis
    [Min45]    M. A. Miner, "Cumulative damage in fatigue," J. Appl. Mech., vol. 12, pp. A159-A164, 1945
    [Nov]      M. Novak, A. Sangwongwanich and F. Blaabjerg, "Monte Carlo-based reliability estimation
               methods for power devices in power electronics systems," IEEE Open J. Power Electron.,
               vol. 2, pp. 523-534, 2021
    [Mad]      V. Madonna, P. Giangrande, J. Harikumaran, G. Buticchi and M. Galea, "System-level
               reliability assessment of short duty electric drives for aerospace," IEEE Trans. Transp.
               Electrific., vol. 7, no. 3, pp. 1888-1900, 2021
"""

import os
import numpy as np

class Input_parameters_class:

    def __init__(self, P_in, Q_in, T_amb_in, seconds_per_sample=1.0, VG_LL_in=None, VDC_in=None):
        """
        P_in               [W]   active power per sample, array
        Q_in               [var] reactive power per sample, array (> 0 capacitive, < 0 inductive)
        T_amb_in           [°C]  ambient (cooling air) temperature per sample, array or one value for all samples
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
        self.TIMESTAMP_FORMAT = "%d.%m.%Y_%H.%M.%S"                          # e.g. 08.12.2026_17.01.00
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
        self.MODULATION  = "spwm"       # [-]   "spwm" (sine PWM) or "svm" (space vector / min-max
                                        #       zero-sequence injection): sets the duty cycle d(t) and M_MAX [Hol03]
        # Largest modulation index of linear modulation, M = peak phase voltage / (V_DC / 2)        [Hol03]
        self.M_MAX = {"spwm": 1.0,
                      "svm":  2.0 / np.sqrt(3.0)}       # [-] 1.155
        # The inverter output voltage is taken equal to the grid voltage: the fundamental drop
        # across the AC filter is neglected (below 10 % by design of the LCL filter module). [ASSUMED]

        # Derived
        self.VG_PH_RATED = self.VG_LL_RATED / np.sqrt(3.0)                          # [V] 230.9 V phase (rms)
        self.I_RATED_RMS = self.S_RATED / (np.sqrt(3.0) * self.VG_LL_RATED)         # [A] 1443.4 A phase current (rms)
        self.I_RATED_PK  = np.sqrt(2.0) * self.I_RATED_RMS                          # [A] 2041.3 A
        self.M_RATED     = 2.0 * np.sqrt(2.0) * self.VG_PH_RATED / self.VDC_RATED  # [-] 0.816               [Hol03]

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
        self.T_AMB = np.broadcast_to(np.asarray(T_amb_in, dtype=float), n).copy()   # [°C] cooling air at the heat sink
        self.VG_LL = np.broadcast_to(np.asarray(self.VG_LL_RATED if VG_LL_in is None else VG_LL_in,
                                                dtype=float), n).copy()             # [V] grid voltage per sample
        self.VDC   = np.broadcast_to(np.asarray(self.VDC_RATED if VDC_in is None else VDC_in,
                                                dtype=float), n).copy()             # [V] DC-link voltage per sample
        self.SECONDS_PER_SAMPLE = float(seconds_per_sample)            # [s] duration of one sample
        self.S_OFF = 0.0                     # [VA] samples with S below S_OFF are taken as inverter off: no losses,
                                             #      devices at ambient. 0 = every sample in operation   [ASSUMED]

        # Derived
        self.S  = np.hypot(self.P, self.Q)                             # [VA] apparent power per sample
        with np.errstate(divide="ignore", invalid="ignore"):
            self.PF = np.where(self.S > 0, np.abs(self.P) / self.S, 1.0)   # [-] power factor magnitude
        self.PROFILE_HOURS = self.PROFILE_SIZE * self.SECONDS_PER_SAMPLE / 3600.0   # [h] length of the profile

        # Rated (design) point: rated apparent power at unity power factor, rated voltages and
        # T_AMB_DESIGN (section 5). The heat sink is sized here (section 8b).
        self.RATED_POINT = {"P": self.S_RATED, "Q": 0.0}

        # =====================================================================
        # 4. Numerical settings
        # =====================================================================
        # One fundamental period per operating point, switching-period averaged losses.
        self.SAMPLES_PER_PERIOD = 40         # [-]  samples of one fundamental period (0.5 ms at 50 Hz); the
                                             #      50 Hz junction ripple follows from Zth(j n w), n < 20   [ASSUMED]
        # Samples with the same rounded operating point are evaluated once
        self.P_ROUND     = 100.0             # [W]   rounding step of P
        self.Q_ROUND     = 100.0             # [var] rounding step of Q
        self.T_AMB_ROUND = 0.1               # [K]   rounding step of T_AMB
        self.V_ROUND     = 0.1               # [V]   rounding step of VG_LL and VDC
        # Electro-thermal coupling: the losses depend on T_vj (section 7), T_vj on the losses
        self.TJ_ITER_TOL = 0.01              # [K]   convergence of the loss / junction-temperature iteration
        self.TJ_ITER_MAX = 20                # [-]
        # Thermal state at the start of the profile: "steady" (steady state of the first sample),
        # "ambient" (cold start) or "periodic" (the profile repeats)                    [ASSUMED]
        self.THERMAL_INIT = "periodic"

        # =====================================================================
        # 5. Design ambient
        # =====================================================================
        # The ambient of every sample is T_AMB (section 3).
        self.T_AMB_DESIGN = 40.0     # [°C] cooling air of the rated point, as in the LCL filter and
                                     #      DC-link modules                                           [20-YEAR DESIGN]
        self.LIFE_DESIGN_YEARS = 20.0   # [years] life of the switch (IGBT + diode) at the rated point and
                                        #         T_AMB_DESIGN, continuous operation (section 8b)    [20-YEAR DESIGN]

        # =====================================================================
        # 6. IGBT module
        # =====================================================================
        # Half-bridge (dual) module, Trench/Fieldstop IGBT5, Emitter Controlled 5 diode, Cu baseplate,
        # Al2O3 substrate, pre-applied thermal interface material (TIM)                [FF1800] p.1, p.4
        self.MODULE_NAME        = "Infineon FF1800R12IE5P"
        self.MODULES_PER_PHASE  = 1          # [-] one half-bridge module per phase leg
        self.N_PARALLEL         = 1          # [-] modules in parallel per phase (current shared equally)
        # Derived
        self.N_SWITCHES = 2 * self.N_PHASES * self.N_PARALLEL   # [-] 6 IGBT + diode pairs in the inverter

        # 6a. IGBT ratings                                                                  [FF1800] p.2
        self.VCES       = 1200.0             # [V]  collector-emitter voltage, T_vj = 25 °C
        self.IC_DC      = 1800.0             # [A]  continuous DC collector current, T_H = 50 °C, T_vj max = 175 °C
        self.IC_RM      = 3600.0             # [A]  repetitive peak collector current, t_P = 1 ms
        self.VGES       = 20.0               # [V]  gate-emitter peak voltage, +/-
        self.ISC        = 6800.0             # [A]  short-circuit current, V_GE <= 15 V, V_CC = 900 V, t_P <= 10 us
        self.V_SC       = 900.0              # [V]  DC voltage of the short-circuit rating; used as the largest DC-link voltage
        self.TVJ_OP_MAX = 175.0              # [°C] largest junction temperature under switching conditions
        self.TVJ_OP_MIN = -40.0              # [°C]

        # 6b. Diode ratings                                                                 [FF1800] p.3
        self.VRRM       = 1200.0             # [V]  repetitive peak reverse voltage, T_vj = 25 °C
        self.IF_DC      = 1800.0             # [A]  continuous DC forward current
        self.IF_RM      = 3600.0             # [A]  repetitive peak forward current, t_P = 1 ms
        self.I2T        = {"T": np.array([125.0, 175.0]),           # [°C]
                           "I2t": np.array([760e3, 720e3])}         # [A2s] V_R = 0 V, t_P = 10 ms

        # 6c. Module                                                                        [FF1800] p.4
        self.V_ISOL     = 4.0e3              # [V]  isolation test voltage, rms, 50 Hz, 1 min
        self.L_SCE      = 10e-9              # [H]  module stray inductance
        # Module lead resistance terminal-chip per switch at T_H = 25 °C: R_CC'+EE' = 0.10 mOhm,
        # R_AA'+CC' = 0.09 mOhm. The larger value is used for both devices of a switch,
        # independent of temperature.                                                     [FF1800] p.4, [ASSUMED]
        self.R_LEAD     = 0.10e-3            # [Ohm]
        self.T_BP_MAX   = 150.0              # [°C] largest baseplate operation temperature
        self.T_STG      = (-40.0, 150.0)     # [°C] storage temperature
        self.MODULE_MASS = 1.4               # [kg] weight (documentation only)

        # =====================================================================
        # 7. Losses
        # =====================================================================
        # Datasheet values at T_vj = 25, 125 and 175 °C, interpolated linearly in T_vj.
        self.T_DATA = np.array([25.0, 125.0, 175.0])           # [°C]

        # 7a. Conduction, IGBT: V_CE(i) = V_CE0 + r_CE i at every T_DATA, least-squares fit to the points below.
        # Points read from the vector curves of the figure "output characteristic IGBT, inverter (typical)",
        # I_C = f(V_CE), V_GE = 15 V (datasheet V 3.1, 2020-06-17), at I_C = 300 ... 2700 A, the range of
        # operation (peak current at the rated point 2041 A).                              [FF1800] p.5
        # Check against the table, V_CE,sat at 1800 A (typ.) 1.70 / 2.00 / 2.15 V: curve 1.694 / 2.005 / 2.159 V.
        #   max. values of the table: 2.15 / 2.45 / 2.60 V                                     [FF1800] p.2
        I_PTS = np.array([300.0, 600.0, 900.0, 1200.0, 1500.0, 1800.0, 2100.0, 2400.0, 2700.0])   # [A]
        self.VCE_POINTS = {
            25.0:  {"I": I_PTS, "V": np.array([1.001, 1.177, 1.322, 1.452, 1.576, 1.694, 1.810, 1.924, 2.037])},
            125.0: {"I": I_PTS, "V": np.array([0.967, 1.229, 1.446, 1.642, 1.827, 2.005, 2.179, 2.352, 2.526])},
            175.0: {"I": I_PTS, "V": np.array([0.948, 1.248, 1.499, 1.728, 1.946, 2.159, 2.370, 2.582, 2.796])}}

        # 7b. Conduction, diode: V_F(i) = V_F0 + r_F i, fitted the same way.
        # Points read from the vector curves of the figure "forward characteristic of diode, inverter
        # (typical)", I_F = f(V_F), at I_F = 300 ... 2700 A.                                 [FF1800] p.7
        # Check against the table, V_F at 1800 A (typ.) 1.90 / 1.75 / 1.70 V: curve 1.890 / 1.773 / 1.694 V.
        #   max. values of the table: 2.35 / 2.20 / 2.15 V                                     [FF1800] p.3
        self.VF_POINTS = {
            25.0:  {"I": I_PTS, "V": np.array([1.133, 1.338, 1.499, 1.641, 1.770, 1.890, 2.003, 2.111, 2.214])},
            125.0: {"I": I_PTS, "V": np.array([0.937, 1.164, 1.343, 1.499, 1.641, 1.773, 1.898, 2.017, 2.131])},
            175.0: {"I": I_PTS, "V": np.array([0.835, 1.066, 1.250, 1.411, 1.558, 1.694, 1.823, 1.946, 2.064])}}

        # 7c. Switching, reference test conditions                                          [FF1800] p.2-3
        #   IGBT:  I_C = 1800 A, V_CE = 600 V, V_GE = -15/+15 V, R_Gon = R_Goff = 0.82 Ohm, L_s = 30 nH,
        #          di/dt = 8150 A/us, du/dt = 2350 V/us (at 175 °C)
        #   Diode: I_F = 1800 A, V_R = 600 V, -di_F/dt = 8700 A/us (at 175 °C), V_GE = -15 V
        self.I_REF   = 1800.0                # [A]
        self.V_REF   = 600.0                 # [V]
        self.RG_ON   = 0.82                  # [Ohm] gate resistance of the data. The driver of this module
        self.RG_OFF  = 0.82                  # [Ohm] is assumed to use the same values; other values need the
                                             #       figures E = f(R_G)                         [FF1800] p.6-7, [ASSUMED]
        self.SWITCHING_ENERGY_SOURCE = "datasheet"   # "datasheet" or "times" (see the header)

        # Switching energies per pulse (typ.)                                                [FF1800] p.2-3
        self.E_ON  = np.array([130e-3, 195e-3, 235e-3])        # [J] IGBT turn-on, at T_DATA
        self.E_OFF = np.array([210e-3, 260e-3, 290e-3])        # [J] IGBT turn-off
        self.E_REC = np.array([79.0e-3, 145e-3, 190e-3])       # [J] diode reverse recovery

        # Switching times (typ.), used only with SWITCHING_ENERGY_SOURCE = "times"           [FF1800] p.2
        self.TD_ON  = np.array([0.24e-6, 0.29e-6, 0.31e-6])    # [s] turn-on delay  (no loss, documentation)
        self.T_R    = np.array([0.19e-6, 0.20e-6, 0.20e-6])    # [s] rise time
        self.TD_OFF = np.array([0.57e-6, 0.63e-6, 0.66e-6])    # [s] turn-off delay (no loss, documentation)
        self.T_F    = np.array([0.10e-6, 0.12e-6, 0.14e-6])    # [s] fall time
        self.Q_RR   = np.array([175e-6, 330e-6, 435e-6])       # [C] diode recovered charge       [FF1800] p.3
        self.I_RRM  = np.array([810.0, 1150.0, 1300.0])        # [A] diode peak reverse recovery current (documentation)
        # Correction factors of the time-based estimate. The linear-transition formula ignores the
        # tail current and the voltage transition; fitted to this datasheet (E / estimate at 25, 125,
        # 175 °C): K_ON 1.27 / 1.81 / 2.18, K_OFF 3.89 / 4.01 / 3.84, K_REC 0.752 / 0.732 / 0.728.
        # The means are used for devices without energy data.                  [FF1800] p.2-3, [ASSUMED] transferable
        self.K_ON  = 1.75                    # [-]
        self.K_OFF = 3.91                    # [-]
        self.K_REC = 0.737                   # [-]

        # Scaling of the switching energies with current and voltage                        [SAM15] 3.3.3
        #   E(i, V) = E_ref (i / I_REF)^K_I (V / V_REF)^K_V
        self.K_I_IGBT  = 1.0                 # [-]  IGBT, current exponent                    [SAM15] 3.3.3
        self.K_V_IGBT  = 1.35                # [-]  IGBT, voltage exponent 1.3 ... 1.4        [SAM15] 3.3.3
        self.K_I_DIODE = 0.6                 # [-]  diode, current exponent                   [SAM15] 3.3.3
        self.K_V_DIODE = 0.6                 # [-]  diode, voltage exponent                   [SAM15] 3.3.3

        # =====================================================================
        # 8. Thermal network
        # =====================================================================
        # Junction -> heat sink: datasheet Foster network Z_thJH = sum r_i (1 - exp(-t/tau_i)), valid with
        # the pre-applied TIM. The Foster elements are fit coefficients, not physical layers: they are
        # used as defined (junction rise above the heat sink), never as a Cauer ladder.
        # The datasheet gives no thermal coupling between the chips inside the module; IGBT and diode
        # couple only through the heat sink.                                      [FF1800] p.6, p.7, [ASSUMED]
        #
        #   P_IGBT  -> [Tj IGBT ] -- Foster 27.1 K/kW --+
        #                                              +-- [T_heatsink] -- R_TH_HA, C_HS -- [T_amb]
        #   P_Diode -> [Tj Diode] -- Foster 38.7 K/kW --+   (all 4 devices of one module)
        #
        # 8a. Junction to heat sink, per switch                                    [FF1800] p.2, p.3, p.6, p.7
        self.RTH_JH_IGBT  = 27.1e-3                                    # [K/W] per IGBT
        self.RTH_JH_DIODE = 38.7e-3                                    # [K/W] per diode
        self.FOSTER_IGBT  = {"r":   np.array([1.03, 10.4, 11.1, 4.57]) * 1e-3,     # [K/W]
                             "tau": np.array([0.0015, 0.033, 0.162, 0.963])}       # [s]
        self.FOSTER_DIODE = {"r":   np.array([1.17, 13.8, 18.0, 5.73]) * 1e-3,     # [K/W]
                             "tau": np.array([0.000935, 0.0281, 0.146, 1.1])}      # [s]

        # 8b. Heat sink to ambient, per module (2 IGBTs + 2 diodes). Forced air or liquid cooling.
        # R_TH_HA = None: sized at the rated point (section 3) and T_AMB_DESIGN by HEAT_SINK_SIZING;
        # a number fixes the heat sink.                                                      [ASSUMED]
        #   "life": the switch lives LIFE_DESIGN_YEARS = 20 years (50 Hz cycles, Semikron model)
        #           -> R_th,ha 9.53 K/kW, T_vj IGBT 169.9 °C at the ripple peak (5 K below TVJ_OP_MAX)
        #   "tj":   the hottest junction reaches TJ_DESIGN = 150 °C
        #           -> R_th,ha 6.95 K/kW, switch life 50.9 years
        # The heat sink is sized once, with the new device. Parameter drift (section 11b) changes the device,
        # never the heat sink: every drift state keeps this R_th,ha. To hold the heat sink fixed also when
        # other inputs change (FSW, lifetime model, ...), give its value, e.g. R_TH_HA = 9.5304e-3.
        self.HEAT_SINK_SIZING = "life"       # [-]   "life" or "tj"                                 [20-YEAR DESIGN]
        self.R_TH_HA   = None                # [K/W] heat sink to ambient, per module
        self.TJ_DESIGN = 150.0               # [°C]  design junction temperature for "tj", 25 K below TVJ_OP_MAX [ASSUMED]
        self.TAU_HS    = 120.0               # [s]   heat sink time constant, C_HS = TAU_HS / R_TH_HA  [ASSUMED]

        # =====================================================================
        # 9. Power-cycling lifetime
        # =====================================================================
        # Cycles of T_vj: the 50 Hz cycles of every operating point are counted analytically over one
        # period, the slow cycles of the mission profile by rainflow on T_vj at the sample boundaries. [ASTM]
        # Model, LIFETIME_MODEL:
        #   "semikron2024"  N_f = A0 A1^b dT^(alpha - b) exp(Ea/(k_B T_jm)) (C + t_on^gamma)/(C + 2^gamma) k_thickness,
        #                   b = exp(-(dT - T0)/lambda)                                     [AN21], default
        #   "lesit"         N_f = A dT^alpha exp(Q/(R T_jm))                                [Held97]
        #   "bayerer2008"   N_f = K dT^b1 exp(b2/T_j,min) t_on^b3 I^b4 V^b5 D^b6            [Bay08]
        #   "curves"        manufacturer power-cycling curves (digitised), see LIFETIME_CURVES
        # The module uses Infineon .XT interconnection (copper bond wires, sintering/diffusion soldering)
        # [FF1800] p.1; the Semikron baseplate parameters describe soldered modules with Al bond wires,
        # so lives are indicative. Manufacturer curves for IGBT5 .XT should replace them when available. [ASSUMED]
        self.LIFETIME_MODEL = "semikron2024"
        # Further models evaluated on the same cycles for comparison (Miner and Monte Carlo, Fig_16),
        # e.g. ("lesit", "bayerer2008"); the results of LIFETIME_MODEL stay the main results
        self.LIFETIME_COMPARE = ()

        # Semikron Danfoss power-cycle model, parameter set "baseplate"                     [AN21]
        self.PC_SEMIKRON = {"A0": 2.9e9, "A1": 60.0, "T0_K": 40.0, "lambda_K": 17.0, "alpha": -4.3,
                            "Ea_J": 4.50e-20, "C": 1.0, "gamma": -0.75}
        self.K_THICKNESS = {"IGBT": 1.0,     # [-] IGBT <= 1200 V                                  [AN21]
                            "Diode": 0.65}   # [-] freewheeling (CAL) diode                        [AN21]
        self.T_ON_MIN    = 0.04              # [s] no further increase of N_f below 40 ms             [AN21]
        self.K_BOLTZ_J   = 1.380649e-23      # [J/K]

        # LESIT                                                                             [Held97]
        self.PC_LESIT = {"A": 640.0, "alpha": -5.0, "Q_J_per_mol": 7.8e4}
        # Bayerer: I = current per bond wire, V = blocking voltage / 100 V, D = bond-wire diameter.
        # I and D are not given in [FF1800]: placeholders                                   [Bay08], [ASSUMED]
        self.PC_BAYERER = {"K": 9.30e14, "b1": -4.416, "b2": 1285.0, "b3": -0.463, "b4": -0.716,
                           "b5": -0.761, "b6": -0.5, "I_per_wire_A": 10.0, "V_blocking_V": 1200.0,
                           "D_wire_um": 300.0, "t_on_min": 1.0, "t_on_max": 15.0}
        # Manufacturer power-cycling curves {T_vj,max [°C]: {"dT": [K], "Nf": [cycles]}} at t_on = T_ON_CURVES
        self.LIFETIME_CURVES = None          # [TO DIGITISE] from the manufacturer's power-cycling note
        self.T_ON_CURVES     = 2.0           # [s]

        self.SLOW_GATE = 0.05                # [K] mission-profile reversals smaller than this are ignored [ASSUMED]
        # Bins of the rainflow matrices (data and figures only, the damage is summed cycle by cycle)
        self.MATRIX_DT  = (0.0, 200.0, 0.5)  # [K]  dT_j: first edge, last edge, step
        self.MATRIX_TJM = (-50.0, 250.0, 2.0)  # [°C] T_jm: first edge, last edge, step

        # Admissible lifetime models
        self.LIFETIME_MODELS_ALLOWED = ("semikron2024", "lesit", "bayerer2008", "curves")

        # =====================================================================
        # 10. Rating checks (flagged per sample, the run does not stop)
        # =====================================================================
        self.CHECK_V   = True    # V_DC <= V_SC (largest DC voltage with a short-circuit rating)    [FF1800] p.2
        self.CHECK_I   = True    # I_peak <= IC_RM and I_rms per switch <= IC_DC                    [FF1800] p.2-3
        self.CHECK_TJ  = True    # T_vj,max (mean + 50 Hz ripple) <= TVJ_OP_MAX                    [FF1800] p.2-3
        self.CHECK_TBP = True    # heat sink temperature <= T_BP_MAX (baseplate estimate)           [FF1800] p.4
        self.CHECK_M   = True    # modulation index <= M_MAX[MODULATION]                            [Hol03]

        # =====================================================================
        # 11. Lifetime over the profile and reliability
        # =====================================================================
        # Lifetime: damage of every cycle combined with Miner's rule, D = sum(n_i / N_f,i), and the
        # profile is repeated until D = 1.                                                  [Min45]
        # Reliability: Monte Carlo with semi-dynamic parameters (MC-SDP, [Nov] Sec. IV-B): every sample
        # is one device whose parameters stay fixed over the whole profile; Weibull fit through two
        # percentiles, then the switch (IGBT + diode) and the inverter (N_SWITCHES in series). [Nov], [Mad]
        self.MONTE_CARLO  = True
        self.MC_RUNS      = 10000            # [-] Monte Carlo samples per device                   [Nov] Sec. VI
        self.MC_SIGMA     = 0.05             # [-] relative standard deviation of every varied parameter [Nov]
        self.MC_VARIED    = ("P_LOSS", "R_TH", "A")   # [-] losses, thermal resistance, lifetime coefficient [ASSUMED]
        self.MC_SEED      = 3                # [-] seed (same random numbers for every sample)
        self.MC_FLOOR     = 0.01             # [-] lower bound of the factors (1 + sigma z), no negative samples
        self.MC_CHUNK     = 2_000_000        # [-] largest array (MC runs x cycle cells) held at once, memory only
        self.HOURS_PER_YEAR = 8760.0         # [h]
        self.B_PERCENT    = 10.0             # [%] B_x lifetime reported (B10)

        # 11b. Parameter drift                                                                  [AN21]
        # The device ages while it is used: bond-wire lift-off and metallisation ageing raise the on-state
        # voltage, solder and TIM fatigue raise the thermal resistance. Every drifting parameter follows the
        # damage D of the device (0 new, 1 end of life by Miner's rule):
        #     p(D) = p0 (1 + eol D^m)
        # eol is the change at the end of life, m the shape (1 = linear in D). The power-cycling curves count
        # a device as failed when V_CE (V_F) or R_th has risen by 20 %, so eol = +0.20 lets the drift reach
        # the failure criterion of the lifetime model at D = 1.                       [AN21], m = 1 [ASSUMED]
        #   V_CE   IGBT on-state voltage, every point of VCE_POINTS (V_CE0 and r_CE alike)
        #   V_F    diode forward voltage, every point of VF_POINTS (V_F0 and r_F alike)
        #   R_TH   junction to heat sink, every Foster r_i of the IGBT and the diode (tau_i unchanged)
        # The criterion is V_CE OR R_th: with all three on, both reach +20 % together (the pessimistic case).
        # Under 50 Hz cycles (t_on 10 ms) the bond wires usually fail first; R_TH off is then the other case.
        # The heat sink is not part of the device and keeps R_th,ha of section 8b.
        # The device that limits the switch (shorter life without drift) sets the drift state D of the
        # switch; IGBT and diode are both taken at this D, and the other device collects its damage along the
        # same path in time. They couple only through the heat sink.                       [ASSUMED]
        self.DRIFT = True                   # [-] True: lives with drift (switch each parameter below)
        self.DRIFT_PARAMETERS = {
            "V_CE": {"on": True, "eol": +0.20, "m": 1.0},   # [AN21]
            "V_F":  {"on": True, "eol": +0.20, "m": 1.0},   # [AN21]
            "R_TH": {"on": True, "eol": +0.20, "m": 1.0},   # [AN21]
        }
        self.DRIFT_STEPS  = 20               # [-] damage steps of the life with drift (midpoint rule)
        self.DRIFT_LEVELS = 5                # [-] device states solved, D = 0 ... 1; ln(life) and T_vj
                                             #     linear in D between them

        # =====================================================================
        # 12. Figures
        # =====================================================================
        self.FIG_FORMAT    = "png"           # "pdf" or "png"
        self.FIG_DPI       = 300
        self.FONT_FAMILY   = ["Calibri", "Carlito", "Arial", "DejaVu Sans"]
        self.FONT_SIZE     = 15
        self.FIG_WIDTH     = 6.4             # [in] one-column figure
        self.FIG_PANEL_H   = 2.4             # [in] height of one panel in stacked figures
        self.PLOT_MAX_POINTS = 4000          # [-] longer profiles are binned: mean per bin as a line, min-max as a band
        self.PLOT_BINS       = 400           # [-] largest number of bins; the bin is the shortest calendar unit
                                             #     (minute, 10 min, hour, 6 h, day, week, month, year) that keeps below it
        self.COLOR_IND     = "#0000FF"       # inductive operation
        self.COLOR_CAP     = "#FF0000"       # capacitive operation
        self.COLOR_RATED   = "#808080"       # rated point / reference lines and limits
        # Okabe-Ito, colour-vision safe
        self.COLOR_IGBT    = "#0072B2"       # IGBT
        self.COLOR_DIODE   = "#D55E00"       # diode
        self.COLOR_HS      = "#009E73"       # heat sink
        self.COLOR_SWITCH  = "#000000"       # switch (IGBT + diode) and inverter
        self.COLOR_AMB     = "#808080"       # ambient temperature
        self.COLOR_P       = "#0072B2"       # active power
        self.COLOR_Q       = "#CC79A7"       # reactive power
        self.COLOR_S       = "#000000"       # apparent power