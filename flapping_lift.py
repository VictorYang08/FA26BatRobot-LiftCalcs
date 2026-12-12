"""Quasi-steady blade-element estimate for a flapping wing in forward flight.

Assumptions (edit below):
- phi(t) = (PHI_PP/2) * sin(2*pi*f*t); PHI_PP is the peak-to-peak stroke amplitude
- Wing pitch theta is constant (nose-up, measured from horizontal)
- Rectangular planform, chord = S_WING / R (area taken as PER WING)
- Rigid wing, no spanwise flow, no unsteady terms (LEV, added mass, wake capture)
"""
import numpy as np

# ---- inputs ----
RHO = 1.2          # kg/m^3
F = 8.0            # Hz
PHI_PP = 1.5       # rad, peak-to-peak
R = 0.30           # m, wing length
S_WING = 0.062525  # m^2 (assumed per wing)
U_INF = 6.7        # m/s
N_WINGS = 2

CHORD = S_WING / R
AR = (2 * R) ** 2 / (2 * S_WING)   # aspect ratio of the wing pair
A_SLOPE = 2 * np.pi / (1 + 2 / AR)  # finite-wing lift slope, per rad
ALPHA_STALL = np.radians(15)
CD0 = 0.05
E = 0.8


def cl_cd(alpha):
    """Flat-plate-style C_L, C_D with a simple stall model."""
    a = np.asarray(alpha, dtype=float)
    pre = np.abs(a) <= ALPHA_STALL
    cl_pre = A_SLOPE * a
    cd_pre = CD0 + cl_pre**2 / (np.pi * E * AR)
    cl_post = 0.99 * np.sin(2 * a)
    cd_post = CD0 + 2.0 * np.sin(a) ** 2
    return np.where(pre, cl_pre, cl_post), np.where(pre, cd_pre, cd_post)


def forces(theta_deg, n_t=400, n_r=60):
    theta = np.radians(theta_deg)
    t = np.linspace(0, 1 / F, n_t, endpoint=False)
    r = (np.arange(n_r) + 0.5) * R / n_r
    dr = R / n_r
    phi_m = PHI_PP / 2
    phi = phi_m * np.sin(2 * np.pi * F * t)
    phid = 2 * np.pi * F * phi_m * np.cos(2 * np.pi * F * t)

    T, Rr = np.meshgrid(t, r, indexing="ij")
    PHI = phi[:, None] * np.ones_like(Rr)
    w_down = -Rr * phid[:, None]                 # flapping speed (perp. to span), >0 on downstroke
    U = np.sqrt(U_INF**2 + w_down**2)
    gamma = np.arctan2(w_down, U_INF)            # >0 on downstroke
    alpha = theta + gamma                        # flow comes from below on downstroke
    cl, cd = cl_cd(alpha)
    q = 0.5 * RHO * U**2 * CHORD * dr
    L, D = q * cl, q * cd
    # section force lies in a plane tilted by phi with the span, so project onto vertical with cos(phi)
    Fz = (L * np.cos(gamma) + D * np.sin(gamma)) * np.cos(PHI)   # vertical
    Fx = L * np.sin(gamma) - D * np.cos(gamma)   # forward (thrust > 0)
    Fz_t = Fz.sum(axis=1) * N_WINGS
    Fx_t = Fx.sum(axis=1) * N_WINGS
    down = phid < 0
    return {
        "mean_lift_N": Fz_t.mean(),
        "mean_thrust_N": Fx_t.mean(),
        "down_lift_N": Fz_t[down].mean(),
        "up_lift_N": Fz_t[~down].mean(),
        "max_U_tip": U[:, -1].max(),
    }


if __name__ == "__main__":
    print(f"chord = {CHORD:.3f} m, AR(pair) = {AR:.2f}, lift slope = {A_SLOPE:.2f}/rad")
    print(f"{'theta':>6} {'mean L [N]':>11} {'mean Fx [N]':>12} {'downstroke':>11} {'upstroke':>9}")
    for th in (0, 5, 10, 15, 20, 30, 40):
        o = forces(th)
        print(f"{th:>5}° {o['mean_lift_N']:>11.3f} {o['mean_thrust_N']:>12.3f} "
              f"{o['down_lift_N']:>11.3f} {o['up_lift_N']:>9.3f}")
