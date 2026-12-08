#!/usr/bin/env python3
"""
compute_eigenfreqs.py — Flat-disk Bessel eigenfrequency calculator for
gravity-capillary Faraday parametric drive.

Per pre-reg §1.3: drive frequencies are tuned to the first eigenmodes
of the (R, h) water disk. Faraday parametric resonance occurs at 2 omega.

Dispersion: omega^2 = (g k + sigma k^3 / rho) tanh(k h),
k = alpha_{m,n} / R where alpha_{m,n} is the n-th positive root of
J_m'(x) (free-surface boundary) or J_m(x) (clamped boundary).
"""
import argparse
import numpy as np
from scipy.special import jnp_zeros, jn_zeros


def compute_eigenfreqs(R, h, rho=998.0, sigma=0.0728, g=9.81,
                       m_max=7, n_max=5, boundary="free"):
    rows = []
    for m in range(m_max + 1):
        if boundary == "free":
            zeros = jnp_zeros(m, n_max)
        else:
            zeros = jn_zeros(m, n_max)
        for n_idx, alpha in enumerate(zeros, start=1):
            k = alpha / R
            omega_sq = (g * k + sigma * k**3 / rho) * np.tanh(k * h)
            omega = np.sqrt(omega_sq)
            f_hz = omega / (2 * np.pi)
            f_faraday = 2 * f_hz
            rows.append((m, n_idx, k, omega, f_hz, f_faraday))
    rows.sort(key=lambda r: r[4])
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--R", type=float, required=True)
    p.add_argument("--h", type=float, required=True)
    p.add_argument("--rho", type=float, default=998.0)
    p.add_argument("--sigma", type=float, default=0.0728)
    p.add_argument("--g", type=float, default=9.81)
    p.add_argument("--m-max", type=int, default=7)
    p.add_argument("--n-max", type=int, default=5)
    p.add_argument("--boundary", choices=["free", "clamped"], default="free")
    args = p.parse_args()

    rows = compute_eigenfreqs(args.R, args.h, args.rho, args.sigma, args.g,
                              args.m_max, args.n_max, args.boundary)

    print(f"# R={args.R} m, h={args.h} m, rho={args.rho} kg/m3, sigma={args.sigma} N/m")
    print(f"# boundary={args.boundary}")
    print(f"# {'m':>3} {'n':>3} {'k (1/m)':>10} {'omega (rad/s)':>14} {'f (Hz)':>10} {'f_Faraday (Hz)':>16}")
    for m, n, k, omega, f, fF in rows[:25]:
        print(f"  {m:>3} {n:>3} {k:>10.2f} {omega:>14.3f} {f:>10.3f} {fF:>16.3f}")


if __name__ == "__main__":
    main()
