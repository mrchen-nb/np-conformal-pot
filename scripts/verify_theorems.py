# -*- coding: utf-8 -*-
"""Analytical and Monte Carlo verification of Theorem 1, Proposition 2, Theorem 3,
C* scale invariance across all 6 classical + WVD-ADN detectors, and single-sort CPU runtime.
"""
import os
import sys
import time
import numpy as np
import torch
from scipy.stats import ks_2samp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.detectors import (
    get_classical_detectors,
    WVDADNNet,
    compute_congruent_scores,
    apply_tail_link,
    invert_tail_link,
)
from src.conformal_pot import (
    weighted_quantile,
    weighted_quantiles_multi,
    fit_weighted_gpd_pwm,
    NPConformalPOTCalibrator,
    CUTFeedbackACICalibrator,
)


def verify_theorem1():
    print("[1/4] Theorem 1: 1D Marginal Congruence (KS) & CUT-ACI Collapse vs. Proxy Immunity")
    rng = np.random.default_rng(101)
    N, K, M, L = 1200, 8, 16, 4
    t_idx = np.arange(M)
    cov = (0.80 ** np.abs(t_idx[:, None] - t_idx[None, :])).astype(np.complex128)
    chol = np.linalg.cholesky(cov)

    def _clutter(pfx):
        g = ((rng.normal(size=pfx + (M,)) + 1j * rng.normal(size=pfx + (M,))) / np.sqrt(2.0)) @ chol.T
        tex = np.sqrt(rng.gamma(shape=2.0, scale=0.5, size=pfx + (1,)))
        return (tex * g).astype(np.complex64)

    zc, zkc = _clutter((N,)), _clutter((N, K))
    zp, zkp = _clutter((N, L)), _clutter((N, L, K))
    dets = get_classical_detectors(include_vi=True)
    for name, fn in dets.items():
        sc, sp = compute_congruent_scores(zc, zkc, zp, zkp, fn, device="cpu")
        ks = ks_2samp(sc, sp[:, 0])
        assert ks.pvalue > 0.01, f"Theorem 1(a) KS failed for {name}: p={ks.pvalue}"
        print(f"    Theorem 1(a) {name:11s}: KS p={ks.pvalue:.4f}")

    # Theorem 1(b): pi_1 = 1 persistent target under CUT-ACI vs NP-Conformal-POT
    pfa = 1e-3
    init_scores = rng.exponential(scale=1.0, size=1000)
    cut_scores = 8.0 + rng.exponential(scale=1.0, size=2500)
    proxy_scores = rng.exponential(scale=1.0, size=(2500, L))
    cut_aci = CUTFeedbackACICalibrator(window_obs=1000, beta=0.05, eta=0.05)
    ours = NPConformalPOTCalibrator(window_obs=4000, refit_every=2, seed=42)
    cut_aci.reset(init_scores, [pfa])
    ours.reset(init_scores, [pfa])
    cut_hits, our_hits = [], []
    for t in range(2500):
        t_cut = cut_aci.step(float(cut_scores[t]), proxy_scores[t], [pfa])[pfa]
        t_our = ours.step(float(cut_scores[t]), proxy_scores[t], [pfa])[pfa]
        if t >= 1000:
            cut_hits.append(cut_scores[t] > t_cut)
            our_hits.append(cut_scores[t] > t_our)
    pd_cut = float(np.mean(cut_hits) * 100.0)
    pd_our = float(np.mean(our_hits) * 100.0)
    assert pd_cut < 5.0 and pd_our > 95.0, f"Unexpected CUT-ACI/Ours separation: {pd_cut:.2f}% vs {pd_our:.2f}%"
    print(f"    Theorem 1(b) pi_1=1 target tail Pd: CUT-ACI={pd_cut:.2f}% (collapsed) vs Ours={pd_our:.2f}% (immune)")

    # Theorem 1(b) intermittent occupancy check pi_1 in {0.10, 0.25}
    for pi1 in (0.10, 0.25):
        rng_occ = np.random.default_rng(100 + int(pi1 * 100))
        is_h1 = rng_occ.random(2500) < pi1
        cut_occ = CUTFeedbackACICalibrator(window_obs=1000, beta=0.05, eta=0.05)
        our_occ = NPConformalPOTCalibrator(window_obs=4000, refit_every=2, seed=42)
        cut_occ.reset(init_scores, [pfa])
        our_occ.reset(init_scores, [pfa])
        c_h, o_h = [], []
        for t in range(2500):
            s_cur = float(cut_scores[t] if is_h1[t] else proxy_scores[t, 0])
            tc = cut_occ.step(s_cur, proxy_scores[t], [pfa])[pfa]
            to = our_occ.step(s_cur, proxy_scores[t], [pfa])[pfa]
            if t >= 1000 and is_h1[t]:
                c_h.append(s_cur > tc)
                o_h.append(s_cur > to)
        pc_occ = float(np.mean(c_h) * 100.0)
        po_occ = float(np.mean(o_h) * 100.0)
        bnd_pct = (pfa / pi1) * 100.0
        assert pc_occ < 5.0 * bnd_pct and po_occ > 95.0
        print(f"    Theorem 1(b) pi_1={pi1:.2f} (bound {bnd_pct:.2f}%): CUT-ACI={pc_occ:.2f}% vs Ours={po_occ:.2f}%")


def verify_proposition2():
    print("[2/4] Proposition 2: Link ROC Preservation & Monte Carlo PWM Variance Check")
    x = np.geomspace(1e-2, 1e4, 200)
    y = apply_tail_link(x, "AMF", mode="auto")
    assert np.all(np.diff(y) > 0)
    x_rt = invert_tail_link(y, "AMF", mode="auto")
    assert np.max(np.abs(x_rt - x) / (np.abs(x) + 1e-8)) < 1e-6

    rng = np.random.default_rng(202)
    for n in (50, 200):
        xis_raw, xis_shrunk = [], []
        for _ in range(1000):
            exc = rng.exponential(scale=1.0, size=n)
            w = np.ones(n)
            _, xi_r, _ = fit_weighted_gpd_pwm(exc, w, prior_n0=0.0)
            _, xi_s, _ = fit_weighted_gpd_pwm(exc, w, prior_n0=10.0)
            xis_raw.append(xi_r)
            xis_shrunk.append(xi_s)
        nvar_raw = n * float(np.var(xis_raw))
        nvar_shr = n * float(np.var(xis_shrunk))
        assert nvar_shr < nvar_raw and 0.7 < nvar_raw < 2.2
        print(f"    Prop 2 MC (n={n:3d}): unshrunk n*Var(xi)={nvar_raw:.3f} (~4/3=1.333), shrunk(n0=10)={nvar_shr:.3f}")

    # Verify analytical second-order c_J*(R) targets for v0 in [0.35, 0.68]
    for R, exp_lo, exp_hi in ((50.0, 0.88, 1.72), (500.0, 2.65, 5.17)):
        c_lo = (0.35 / 2.0) * (0.5 * (np.log(R) ** 2) - (2.0 / 3.0) * np.log(R))
        c_hi = (0.68 / 2.0) * (0.5 * (np.log(R) ** 2) - (2.0 / 3.0) * np.log(R))
        assert exp_lo <= c_lo and c_hi <= exp_hi
        print(f"    Prop 2 analytical c_J*({int(R):3d}) for v0 in [0.35,0.68]: [{c_lo:.2f}, {c_hi:.2f}]")


def verify_theorem3():
    print("[3/4] Theorem 3: 10,000-CPI i.i.d. Exp(1) Null Reset Bound (10,000 / (B*A) = 1.04)")
    rng = np.random.default_rng(303)
    init_scores = rng.exponential(scale=1.0, size=4000)
    cal = NPConformalPOTCalibrator(window_obs=4000, use_eprocess=True, e_arl_min=1200.0, e_block_len=8, refit_every=2, seed=42)
    cal.reset(init_scores, [1e-3, 1e-4])
    s_stream = rng.exponential(scale=1.0, size=(10000, 4))
    for t in range(10000):
        cal.step(float(s_stream[t, 0]), s_stream[t], [1e-3, 1e-4])
    theo_bound = 10000.0 / (8.0 * 1200.0)
    assert cal.eproc.n_resets <= 3, f"Too many null false resets: {cal.eproc.n_resets}"
    print(f"    Observed resets over 10,000 i.i.d. Exp(1) CPIs = {cal.eproc.n_resets} (Theorem 3 upper bound = {theo_bound:.2f})")


def verify_cstar_single_sort_and_speed():
    print("[4/4] C* Scale Invariance (+/-40 dB), Single-Sort Parity & Single-Core Sector Runtime")
    rng = np.random.default_rng(404)
    t0 = torch.from_numpy((rng.normal(size=(32, 16)) + 1j * rng.normal(size=(32, 16))).astype(np.complex64))
    tk = torch.from_numpy((rng.normal(size=(32, 8, 16)) + 1j * rng.normal(size=(32, 8, 16))).astype(np.complex64))
    torch.manual_seed(0)
    wvd = WVDADNNet(M=16).eval()
    models = dict(get_classical_detectors(include_vi=True))
    models["WVD-ADN(rand)"] = wvd
    ckpt_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "weights", "ood_cnn_weights_rtx3060.pt"))
    if os.path.isfile(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "WVD-ADN" in ckpt:
            wvd_trained = WVDADNNet(M=16).eval()
            wvd_trained.load_state_dict(ckpt["WVD-ADN"])
            models["WVD-ADN(trained)"] = wvd_trained
    with torch.no_grad():
        for name, fn in models.items():
            base = fn(t0, tk).numpy()
            abs_errs, rel_errs = [], []
            for db in (-40.0, 40.0):
                alpha = (10.0 ** (db / 20.0)) * np.exp(1j * rng.uniform(-np.pi, np.pi, size=32)).astype(np.complex64)
                sc = fn(t0 * torch.from_numpy(alpha[:, None]), tk * torch.from_numpy(alpha[:, None, None])).numpy()
                abs_errs.append(float(np.max(np.abs(sc - base))))
                rel_errs.append(float(np.max(np.abs(sc - base) / (np.abs(base) + 1e-8))))
            if name in ("WVD-ADN(rand)", "WVD-ADN(trained)"):
                assert max(abs_errs) < 1e-5, f"C* abs failure on {name}: {abs_errs}"
            tol = 1e-5 if name == "WVD-ADN(trained)" else 5e-4
            assert max(rel_errs) < tol, f"C* failure on {name}: {rel_errs}"
            print(f"    C* +/-40 dB {name:16s}: max abs = {max(abs_errs):.2e}, max rel = {max(rel_errs):.2e}")

    # Single-sort bit-exactness
    vals = rng.exponential(scale=1.0, size=4000)
    ws = 0.9995 ** np.arange(3999, -1, -1)
    qs = [0.70, 0.95, 0.93]
    q_single = weighted_quantiles_multi(vals, ws, qs)
    q_separ = [weighted_quantile(vals, ws, q) for q in qs]
    diff = max(abs(a - b) for a, b in zip(q_single, q_separ))
    assert diff == 0.0, f"Single-sort mismatch: {diff}"

    # 10k-CPI single-core CPU latency
    cal = NPConformalPOTCalibrator(window_obs=4000, refit_every=2, seed=42)
    cal.reset(rng.exponential(size=4000), [1e-3, 1e-4])
    s_stream = rng.exponential(size=(10000, 4))
    t_start = time.perf_counter()
    for t in range(10000):
        cal.step(float(s_stream[t, 0]), s_stream[t], [1e-3, 1e-4])
    ms_per_cpi = (time.perf_counter() - t_start) * 1000.0 / 10000.0
    print(f"    Single-sort max diff = {diff:.1e} | Clean 10k-CPI/sector latency (r=2) = {ms_per_cpi:.3f} ms/CPI")


if __name__ == "__main__":
    verify_theorem1()
    verify_proposition2()
    verify_theorem3()
    verify_cstar_single_sort_and_speed()
    print("\nALL ANALYTICAL & IMPLEMENTATION VERIFICATIONS PASSED.")
