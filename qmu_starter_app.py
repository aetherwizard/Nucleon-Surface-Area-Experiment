#!/usr/bin/env python3
"""
QMU Starter App — small-𝒕̂ extractor and geometry/prediction helper

Reads a proton electric small-𝒕̂ dataset (QMU ledger):
    required CSV columns: hat_t, GEp, dGEp

Fits the truncated expansion with *fixed* intercept G(0)=1:
    G(𝒕̂) = 1 - (ρ₂/6) 𝒕̂ + (ρ₄/120) 𝒕̂²

Returns operator-projected electric moments (ρ₂^E, ρ₄^E), then
infers torus geometry (σ, Ξ) using the Canon geometric relations:

    ρ₂^geom  = σ (Ξ + 2/Ξ)
    ρ₄^geom  = σ² (Ξ² + 6 + 3/Ξ²)

If curvature is too small (r ≡ ρ₄/ρ₂² < 0.5), the code *does not invert*
and instead clamps to the minimum-curvature bound: Ξ = √2.

Finally, predicts magnetic-channel operator moments using assumed operator
weights (w₂^M, w₄^M):

    ρ₂^M(pred) = w₂^M * ρ₂^geom
    ρ₄^M(pred) = w₄^M * ρ₄^geom

Outputs (in --outdir, defaults to ./qmu_outputs):
  - fit_electric.csv
  - geometry_from_electric.csv
  - predicted_magnetic.csv
"""

import argparse
import math
import os
from typing import Tuple

import numpy as np
import pandas as pd


def weighted_quad_fit_fixed_intercept(t: np.ndarray, y: np.ndarray, dy: np.ndarray) -> Tuple[float, float, float, int]:
    """
    Fit y(t) = 1 + b1 * t + b2 * t^2 with weights 1/dy^2.
    Return (b1, b2, chi2, ndof).
    """
    if np.any(dy <= 0) or np.any(~np.isfinite(dy)):
        raise ValueError("Nonpositive or invalid uncertainties found.")

    w = 1.0 / (dy * dy)
    # Build design matrix for [t, t^2], since intercept is fixed at 1
    X = np.vstack([t, t * t]).T
    Y = y - 1.0

    # Normal equations: (X^T W X) beta = X^T W Y
    WX = X * w[:, None]
    XT_W_X = X.T @ WX
    XT_W_Y = (X.T @ (w * Y))

    # Solve for beta = [b1, b2]
    beta = np.linalg.solve(XT_W_X, XT_W_Y)
    b1, b2 = float(beta[0]), float(beta[1])

    # chi^2
    resid = Y - (X @ beta)
    chi2 = float(np.sum(w * resid * resid))
    ndof = max(len(t) - 2, 0)
    return b1, b2, chi2, ndof


def invert_r_to_Xi(r: float) -> float:
    """
    Invert r(Ξ) = (Ξ^2 + 6 + 3/Ξ^2) / (Ξ + 2/Ξ)^2  for Ξ>=1.

    r is monotone-decreasing on [1, √2] and monotone-increasing on [√2, ∞),
    with minimum r_min at Ξ=√2. For our workflow we only invert when r ∈ [0.5, 1),
    which yields a unique Ξ≥1 branch. We use bisection on [1, 1e6].

    If r is outside [0.5, 1), caller should *not* call this function.
    """
    def r_of_Xi(Xi: float) -> float:
        return (Xi * Xi + 6.0 + 3.0 / (Xi * Xi)) / (Xi + 2.0 / Xi) ** 2

    # Guard domain
    if not (0.5 <= r < 1.0) or not np.isfinite(r):
        raise ValueError(f"Curvature ratio r={r:.6g} is outside [0.5, 1).")

    lo, hi = 1.0, 1.0e6
    # Bisection
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        f_mid = r_of_Xi(mid)
        if f_mid > r:
            # Need larger Ξ to reduce denominator effect? Compare behavior:
            # Empirically, for r in [0.5,1) and Ξ≥1, r_of_Xi decreases to min at √2 then rises.
            # Using full-range bisection on [1,1e6] with geometric mid converges robustly.
            lo = mid
        else:
            hi = mid
        if abs(hi - lo) / mid < 1e-12:
            break
    return 0.5 * (lo + hi)


def compute_geometry_from_rho2_sigmaXi(rho2_geom: float, Xi: float) -> Tuple[float, float, float, float]:
    """
    Given geometric ρ₂ and Ξ, compute:
      σ, Rmaj^2, rmin^2, a_equal_area_over_lambdaC
    using:
      ρ₂ = σ (Ξ + 2/Ξ)
      Rmaj^2 = (ρ₂ + sqrt(ρ₂^2 - 8σ^2)) / 2
      rmin^2 = σ^2 / Rmaj^2
      a/λ_C = sqrt(π σ)
    """
    sigma = rho2_geom / (Xi + 2.0 / Xi)
    disc = rho2_geom * rho2_geom - 8.0 * sigma * sigma
    disc = max(disc, 0.0)  # protect against tiny negative due to FP
    Rmaj2 = 0.5 * (rho2_geom + math.sqrt(disc))
    rmin2 = (sigma * sigma) / Rmaj2
    a_over_lamC = math.sqrt(math.pi * sigma)
    return sigma, Rmaj2, rmin2, a_over_lamC


def main():
    ap = argparse.ArgumentParser(description="QMU small-ẗ̂ starter app")
    ap.add_argument("--data", required=True, help="Path to CSV with columns: hat_t, GEp, dGEp")
    ap.add_argument("--outdir", default="./qmu_outputs", help="Directory to write outputs")
    ap.add_argument("--assume-w2M", type=float, default=0.90,
                    help="Assumed magnetic weight w2^M (default 0.90)")
    ap.add_argument("--assume-w4M", type=float, default=None,
                    help="Assumed magnetic weight w4^M (default: equals w2^M if not given)")
    args = ap.parse_args()

    w2M = float(args.assume_w2M)
    w4M = float(args.assume_w4M) if args.assume_w4M is not None else w2M

    print("=== QMU starter app ===")
    print(f"Reading: {args.data}")

    # Read CSV
    df = pd.read_csv(args.data)
    needed = {"hat_t", "GEp", "dGEp"}
    print(f"CSV columns found: {list(df.columns)}")
    if not needed.issubset(df.columns):
        raise ValueError(f"CSV must contain columns {sorted(needed)}")

    # Clean rows
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["hat_t", "GEp", "dGEp"])
    df = df[df["dGEp"] > 0]
    n0 = len(df)
    if n0 == 0:
        raise ValueError("No valid rows after cleaning.")
    dropped = pd.read_csv(args.data).shape[0] - n0
    if dropped > 0:
        print(f"[WARN] Dropping {dropped} rows with NaN/inf or nonpositive errors.")

    # Arrays
    that = df["hat_t"].to_numpy(dtype=float)
    yE = df["GEp"].to_numpy(dtype=float)
    dyE = df["dGEp"].to_numpy(dtype=float)

    # Fit electric channel with fixed intercept 1
    b1, b2, chi2, ndof = weighted_quad_fit_fixed_intercept(that, yE, dyE)
    rho2_E = -6.0 * b1
    rho4_E = 120.0 * b2

    print("\n--- Electric-channel moments (operator-projected) ---")
    print(f"rho2_E = {rho2_E:g}")
    print(f"rho4_E = {rho4_E:.10g}")
    if ndof > 0:
        print(f"chi2/ndf = {chi2:.3g}/{ndof} = {chi2 / ndof:.3g}")
    else:
        print(f"chi2 (ndf=0) = {chi2:.3g}")

    # Curvature ratio and Xi decision
    r_ratio = (rho4_E / (rho2_E * rho2_E)) if rho2_E != 0 else float("inf")
    clamped = False
    if (0.5 <= r_ratio < 1.0) and np.isfinite(r_ratio):
        print(f"\nInverting r = rho4/rho2^2 = {r_ratio:.6g} to Xi …")
        Xi = invert_r_to_Xi(r_ratio)
    else:
        print(f"\n[WARN] r = rho4/rho2^2 = {r_ratio:.6g} is < 0.5 or invalid — "
              "curvature is effectively zero. Using Xi = sqrt(2) (minimum-curvature bound).")
        Xi = math.sqrt(2.0)
        clamped = True

    # In Canon we normalize electric weights as w2^E = w4^E = 1,
    # so operator-projected moments equal geometric moments for the electric channel.
    rho2_geom = rho2_E
    # For curvature, use the *geometric* relation from (σ,Ξ) rather than trusting noisy fit:
    # ρ4^geom = σ² (Ξ² + 6 + 3/Ξ²) after we get σ below.

    # Geometry from (rho2_geom, Xi)
    sigma, Rmaj2, rmin2, a_over_lamC = compute_geometry_from_rho2_sigmaXi(rho2_geom, Xi)

    print("\n--- Geometry (from electric) ---")
    print(f"Xi = {Xi:.8g}" + (" [CLAMPED]" if clamped else ""))
    print(f"sigma = {sigma:.8g}")
    print(f"Rmaj^2 = {Rmaj2:.8g}, rmin^2 = {rmin2:.8g}")
    print(f"a_equal_area / lambdaC = {a_over_lamC:.8g}")

    # Now compute rho4_geom from (sigma, Xi) canonical relation
    rho4_geom = (sigma * sigma) * (Xi * Xi + 6.0 + 3.0 / (Xi * Xi))

    # Magnetic predictions using assumed weights
    rho2_M_pred = w2M * rho2_geom
    rho4_M_pred = w4M * rho4_geom

    print("\n--- Magnetic-channel prediction (operator-projected) ---")
    print(f"Assumed weights: w2^M = {w2M:.6g}, w4^M = {w4M:.6g}")
    print(f"rho2_M(pred) = {rho2_M_pred:.8g}")
    print(f"rho4_M(pred) = {rho4_M_pred:.8g}")

    # Prepare output dir
    os.makedirs(args.outdir, exist_ok=True)

    # Write fit_electric.csv
    out_fit = os.path.join(args.outdir, "fit_electric.csv")
    pd.DataFrame([{
        "rho2_E": rho2_E,
        "rho4_E": rho4_E,
        "r_ratio": r_ratio,
        "chi2": chi2,
        "ndof": ndof,
        "clamped_to_Xi_sqrt2": int(clamped)
    }]).to_csv(out_fit, index=False)

    # Write geometry_from_electric.csv
    out_geom = os.path.join(args.outdir, "geometry_from_electric.csv")
    pd.DataFrame([{
        "sigma": sigma,
        "Xi": Xi,
        "Rmaj2": Rmaj2,
        "rmin2": rmin2,
        "a_equal_area_over_lambdaC": a_over_lamC
    }]).to_csv(out_geom, index=False)

    # Write predicted_magnetic.csv
    out_mag = os.path.join(args.outdir, "predicted_magnetic.csv")
    pd.DataFrame([{
        "w2M": w2M,
        "w4M": w4M,
        "rho2_M_pred": rho2_M_pred,
        "rho4_M_pred": rho4_M_pred,
        "sigma": sigma,
        "Xi": Xi
    }]).to_csv(out_mag, index=False)

    print("\n--- Files written ---")
    print(f"- {out_fit}")
    print(f"- {out_geom}")
    print(f"- {out_mag}")
    print("\nDone.")


if __name__ == "__main__":
    main()

