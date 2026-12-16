# -*- coding: utf-8 -*-
"""Self-contained synthetic sea-clutter CFAR demo (zero external dataset files required).

Demonstrates on a compound-Gaussian sea-clutter stream (M=16 pulses, K=8 ref cells, L=4 proxies):
  1. Warmup & Stationary H0 regime (0..1500 CPIs)
  2. Heavy-tailed sea-state jump (1500..3000 CPIs: power jump + heavier texture)
  3. Persistent CUT target injection (3000..4500 CPIs): shows closed-loop CUT-ACI
     self-suppression vs. NP-Conformal-POT immunity & fast e-detector jump recovery.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.detectors import get_classical_detectors, compute_congruent_scores, apply_tail_link
from src.conformal_pot import (
    StaticThresholdCalibrator,
    SlidingEmpiricalQuantileCalibrator,
    RobbinsMonroQuantileCalibrator,
    ConformalPIDCalibrator,
    CUTFeedbackACICalibrator,
    NPConformalPOTCalibrator,
)


def _sim_compound_gaussian(rng, n_cpis: int, n_proxies: int, K: int, M: int, nu: float, sigma_scale: float, target_snr_db=None):
    t_idx = np.arange(M)
    cov = (0.80 ** np.abs(t_idx[:, None] - t_idx[None, :])).astype(np.complex128)
    chol = np.linalg.cholesky(cov)

    def _draw_clutter(shape_prefix):
        g = ((rng.normal(size=shape_prefix + (M,)) + 1j * rng.normal(size=shape_prefix + (M,))) / np.sqrt(2.0)) @ chol.T
        tex = np.sqrt(rng.gamma(shape=nu, scale=1.0 / nu, size=shape_prefix + (1,)))
        return (sigma_scale * tex * g).astype(np.complex64)

    z_cut = _draw_clutter((n_cpis,))
    zk_cut = _draw_clutter((n_cpis, K))
    z_proxy = _draw_clutter((n_cpis, n_proxies))
    zk_proxy = _draw_clutter((n_cpis, n_proxies, K))

    if target_snr_db is not None:
        dop = np.exp(1j * np.linspace(0, 2.5 * np.pi, M)).astype(np.complex64)
        amp = np.sqrt(10.0 ** (target_snr_db / 10.0)) * sigma_scale
        z_cut = z_cut + (amp * dop[None, :]).astype(np.complex64)
    return z_cut, zk_cut, z_proxy, zk_proxy


def main():
    rng = np.random.default_rng(2026)
    M, K, L = 16, 8, 4
    pfa = 1e-3

    # Warmup (4000 proxy obs = 1000 CPIs) + 3 evaluation regimes (1500 CPIs each)
    zc_w, zkc_w, zp_w, zkp_w = _sim_compound_gaussian(rng, 1000, L, K, M, nu=3.0, sigma_scale=1.0)
    zc_1, zkc_1, zp_1, zkp_1 = _sim_compound_gaussian(rng, 1500, L, K, M, nu=3.0, sigma_scale=1.0)
    zc_2, zkc_2, zp_2, zkp_2 = _sim_compound_gaussian(rng, 1500, L, K, M, nu=1.0, sigma_scale=3.2)
    zc_3, zkc_3, zp_3, zkp_3 = _sim_compound_gaussian(rng, 1500, L, K, M, nu=1.0, sigma_scale=3.2, target_snr_db=10.0)

    z_cut = np.concatenate([zc_w, zc_1, zc_2, zc_3], axis=0)
    zk_cut = np.concatenate([zkc_w, zkc_1, zkc_2, zkc_3], axis=0)
    z_proxy = np.concatenate([zp_w, zp_1, zp_2, zp_3], axis=0)
    zk_proxy = np.concatenate([zkp_w, zkp_1, zkp_2, zkp_3], axis=0)

    det_fn = get_classical_detectors(include_vi=True)["AMF"]
    d_cut, d_proxy = compute_congruent_scores(z_cut, zk_cut, z_proxy, zk_proxy, det_fn, device="cpu")
    s_cut = apply_tail_link(d_cut, "AMF")
    s_proxy = apply_tail_link(d_proxy, "AMF")

    init_pool = s_proxy[:1000].reshape(-1)
    s_cut_ev, s_proxy_ev = s_cut[1000:], s_proxy[1000:]

    calibrators = {
        "Static": StaticThresholdCalibrator(),
        "SlidingEmp": SlidingEmpiricalQuantileCalibrator(window_obs=4000),
        "RobbinsMonro": RobbinsMonroQuantileCalibrator(eta=0.05),
        "ConformalPID": ConformalPIDCalibrator(eta_p=0.05, k_i=0.1, c_sat=0.03, gamma_d=0.05),
        "CUT-ACI": CUTFeedbackACICalibrator(window_obs=4000, beta=0.05, eta=0.02),
        "NP-Conformal-POT": NPConformalPOTCalibrator(window_obs=4000, refit_every=2, use_eprocess=True, jensen_c=0.80, seed=42),
    }

    print(f"=== NP-Conformal-POT Synthetic Sea-Clutter Demo (AMF, target Pfa={pfa:.0e}, L={L}) ===")
    print(f"{'Calibrator':<20s} | {'Reg1 Stat H0':>12s} | {'Reg2 Jump H0':>12s} | {'Reg3 Target Pd':>14s} | {'e-Resets':>8s}")
    print("-" * 78)
    for name, cal in calibrators.items():
        cal.reset(init_pool, [pfa])
        thrs = np.empty(len(s_cut_ev), dtype=np.float64)
        for t in range(len(s_cut_ev)):
            thrs[t] = cal.step(float(s_cut_ev[t]), s_proxy_ev[t], [pfa])[pfa]
        alarms = s_cut_ev > thrs
        d1 = float(np.mean(alarms[:1500]) / pfa)
        d2 = float(np.mean(alarms[1500:3000]) / pfa)
        pd3 = float(np.mean(alarms[3000:]) * 100.0)
        resets = str(cal.eproc.n_resets) if hasattr(cal, "eproc") and cal.eproc is not None else "-"
        print(f"{name:<20s} | {d1:10.2f}x | {d2:10.2f}x | {pd3:12.1f}% | {resets:>8s}")


if __name__ == "__main__":
    main()
