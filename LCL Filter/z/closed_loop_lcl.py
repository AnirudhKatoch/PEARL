"""
Closed-loop grid-current control for the PEARL LCL filter model (sketch).

Same plant as the paper (eq. 1, exact ZOH discretisation), but the inverter
reference V_s,ref is produced by a digital PR current controller instead of
the open-loop phasor back trace.

  measure i_L2, v_g at carrier valley  ->  PR controller + grid-voltage feedforward
  -> duty applied one sample later (computation delay)  ->  regular-sampled PWM
  -> 3 inverter legs -> phase voltages (common mode removed) -> LCL plant

Loop delay ~2 Ts: 1 Ts computation + 0.5 Ts PWM hold (standard single-update
assumption) + ~0.5 Ts from averaging i_L2 over the carrier period, which stops
the 9.9 kHz sideband aliasing to 100 Hz.
"""
import numpy as np
from scipy.linalg import expm
from scipy.signal import cont2discrete
from numba import njit

# ---------------- parameters (paper, Section III) ----------------
P, Vll, f0, fsw, Vdc = 1e6, 690.0, 50.0, 10e3, 2000.0
L1, L2, C0 = 115e-6, 6.54e-6, 167e-6
R1 = R2 = 1e-3                  # inductor series resistance [ohm]  (set to your values)
R3 = 0.064                      # damping resistor [ohm] ~ 1/(3*w_r*C)  (set to your value)
Vph = Vll / np.sqrt(3)
Ipk = np.sqrt(2) * P / (3 * Vph)
w0 = 2 * np.pi * f0
Ts = 1 / fsw                    # control sample = carrier period (single update)
N_SUB = 200                     # plant steps per carrier period -> dt = 0.5 us
dt = Ts / N_SUB


def plant(C):
    """State x=[iL1, vC, iL2], input u=[vs, vg]; eq. (1) of the paper."""
    A = np.array([[-(R1 + R3) / L1, -1 / L1, R3 / L1],
                  [1 / C, 0, -1 / C],
                  [R3 / L2, 1 / L2, -(R2 + R3) / L2]])
    B = np.array([[1 / L1, 0], [0, 0], [0, -1 / L2]])
    M = expm(np.block([[A, B], [np.zeros((2, 5))]]) * dt)   # exact ZOH
    return M[:3, :3].copy(), M[:3, 3:].copy()


def pr_resonant(Kr, wc=np.pi):
    """Resonant part Kr*2wc s/(s^2+2wc s+w0^2) -> discrete (b, a)."""
    return _tustin_prewarp([2 * Kr * wc, 0], [1, 2 * wc, w0 ** 2])


def _tustin_prewarp(num, den):
    k = w0 / np.tan(w0 * Ts / 2)            # prewarp so resonance sits exactly at 50 Hz
    b0, b1, b2 = 0, num[0], num[1]          # num = b1 s + b2 (b0 = 0)
    a0, a1, a2 = den
    # substitute s = k (1-z^-1)/(1+z^-1)
    B = np.array([b0 * k**2 + b1 * k + b2, -2 * b0 * k**2 + 2 * b2, b0 * k**2 - b1 * k + b2])
    A = np.array([a0 * k**2 + a1 * k + a2, -2 * a0 * k**2 + 2 * a2, a0 * k**2 - a1 * k + a2])
    return B / A[0], A / A[0]


@njit(cache=True)
def simulate(Ad, Bd, n_cycles, closed, Kp, b, a, ff, Vs_ol_pk, Vs_ol_ph):
    spc = int(round(fsw / f0))                    # carrier periods per fundamental
    n_steps = n_cycles * spc * N_SUB
    x = np.zeros((3, 3))                          # [phase, state]
    e_hist = np.zeros((3, 2)); y_hist = np.zeros((3, 2))
    duty_next = np.full(3, 0.5); duty = np.full(3, 0.5)
    out = np.zeros((n_steps, 3))                  # iL1, vC, iL2 of phase a
    acc = np.zeros(3)                             # i_L2 averaged over last carrier period
    meas = np.zeros(3)
    ph = np.array([0.0, -2 * np.pi / 3, 2 * np.pi / 3])
    for n in range(n_steps):
        t = n * dt
        k_in = n % N_SUB
        if k_in == 0:                             # carrier valley: sample + update
            meas[:] = acc / N_SUB                 # period-averaged measurement (anti-aliasing,
            acc[:] = 0.0                          # as with oversampled / sigma-delta ADCs)
            duty[:] = duty_next                   # value computed last period (1 Ts delay)
            for p in range(3):
                vg = np.sqrt(2) * Vph * np.sin(w0 * t + ph[p])
                if closed:
                    iref = Ipk * np.sin(w0 * t + ph[p])
                    e = iref - meas[p]
                    yr = b[0] * e + b[1] * e_hist[p, 0] + b[2] * e_hist[p, 1] \
                         - a[1] * y_hist[p, 0] - a[2] * y_hist[p, 1]
                    e_hist[p, 1] = e_hist[p, 0]; e_hist[p, 0] = e
                    y_hist[p, 1] = y_hist[p, 0]; y_hist[p, 0] = yr
                    vref = Kp * e + yr + ff * vg
                else:                             # paper's open loop: phasor back trace
                    vref = Vs_ol_pk * np.sin(w0 * (t + 1.5 * Ts) + ph[p] + Vs_ol_ph)
                d = 0.5 + vref / Vdc
                duty_next[p] = min(max(d, 0.0), 1.0)
        # symmetric triangular carrier 0..1..0 over one Ts; carrier at start/end of this step
        h = N_SUB // 2
        if k_in < h:
            c0, c1 = k_in / h, (k_in + 1) / h
        else:
            c0, c1 = 2 - k_in / h, 2 - (k_in + 1) / h
        lo, hi = min(c0, c1), max(c0, c1)
        leg = np.empty(3)
        for p in range(3):
            # fraction of the step with duty > carrier -> exact switching edge (step-averaged)
            frac = min(max((duty[p] - lo) / (hi - lo), 0.0), 1.0)
            leg[p] = Vdc * frac
        vcm = leg.mean()
        for p in range(3):
            vs = leg[p] - vcm
            vg = np.sqrt(2) * Vph * np.sin(w0 * t + ph[p])
            x[p] = Ad @ x[p] + Bd[:, 0] * vs + Bd[:, 1] * vg
            acc[p] += x[p, 2]
        out[n] = x[0]
    return out


def openloop_phasor(C):
    """Phasor back trace of Section II-A1 (grid -> inverter)."""
    Vg = np.sqrt(2) * Vph
    Ig = Ipk + 0j
    Vnode = Vg + (R2 + 1j * w0 * L2) * Ig
    Ic = Vnode / (R3 + 1 / (1j * w0 * C))
    Vs = Vnode + (R1 + 1j * w0 * L1) * (Ig + Ic)
    return abs(Vs), np.angle(Vs)


def spectrum(sig, n_last_cycle):
    seg = sig[-n_last_cycle:]
    X = np.fft.rfft(seg) / len(seg) * 2
    return np.abs(X) / np.sqrt(2)                 # RMS per harmonic order


def F_HL(Ih, k=2, hmax=500):
    h = np.arange(1, hmax + 1); I = Ih[1:hmax + 1] / Ih[1]
    return np.sum(I**2 * h**k) / np.sum(I**2)


if __name__ == "__main__":
    # Kp ~ w_bw*(L1+L2): ~500 Hz bandwidth; ~2 Ts total delay (1 Ts compute, 0.5 Ts PWM, 0.5 Ts averaging)
    Kp = 2 * np.pi * 500 * (L1 + L2)
    b, a = pr_resonant(Kr=60.0)
    n_cyc = 30
    per = int(fsw / f0) * N_SUB
    print(f"{'case':<22}{'THD_50 %':>9}{'I_h>9kHz A':>12}{'F_HL(50)':>10}{'F_HL(180)':>10}{'F_HL(500)':>10}")
    for C in (C0, 0.8 * C0):
        Ad, Bd = plant(C)
        pk, phv = openloop_phasor(C)
        for closed in (False, True):
            out = simulate(Ad, Bd, n_cyc, closed, Kp, b, a, 1.0, pk, phv)
            I = spectrum(out[:, 2], per)
            thd = np.sqrt(np.sum(I[2:51]**2)) / I[1] * 100
            hf = np.sqrt(np.sum(I[181:501]**2))
            # convergence check: compare last two cycles
            drift = np.max(np.abs(out[-per:, 2] - out[-2*per:-per, 2]))
            name = f"C={C/C0:.0%} {'closed' if closed else 'open'}"
            print(f"{name:<22}{thd:9.3f}{hf:12.3f}{F_HL(I,2,50):10.2f}{F_HL(I,2,180):10.2f}{F_HL(I,2,500):10.2f}"
                  f"   (I1={I[1]:.1f} A, cycle-to-cycle {drift:.2e} A)")
