# -*- coding: utf-8 -*-
"""Offline pytest suite verifying all NP-Conformal-POT components and frozen OOD checkpoints."""
import os
import sys
import numpy as np
import torch
from scipy.stats import ks_2samp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.conformal_pot import (
    weighted_quantile,
    weighted_quantiles_multi,
    fit_weighted_gpd_pwm,
    TwoSidedEProcess,
    NPConformalPOTCalibrator,
    CUTFeedbackACICalibrator,
    ConformalPIDCalibrator,
)
from src.detectors import (
    get_classical_detectors,
    StaticIQCNN,
    ConcatCNN,
    NormConcatCNN,
    WVDADNNet,
    compute_congruent_scores,
    apply_tail_link,
    invert_tail_link,
)


def test_cstar_invariance_classical_and_wvd():
    rng = np.random.default_rng(101)
    B, K, M = 32, 8, 16
    z0 = (rng.normal(size=(B, M)) + 1j * rng.normal(size=(B, M))).astype(np.complex64)
    zk = (rng.normal(size=(B, K, M)) + 1j * rng.normal(size=(B, K, M))).astype(np.complex64)
    t0, tk = torch.from_numpy(z0), torch.from_numpy(zk)

    models = dict(get_classical_detectors(include_vi=True))
    torch.manual_seed(0)
    wvd = WVDADNNet(M=M).eval()
    models["WVD-ADN(rand)"] = wvd
    ckpt_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "weights", "ood_cnn_weights_rtx3060.pt"))
    if os.path.isfile(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "WVD-ADN" in ckpt:
            wvd_trained = WVDADNNet(M=M).eval()
            wvd_trained.load_state_dict(ckpt["WVD-ADN"])
            models["WVD-ADN(trained)"] = wvd_trained
    with torch.no_grad():
        for name, fn in models.items():
            base = fn(t0, tk).numpy()
            for db in (-40.0, 40.0):
                alpha = (10.0 ** (db / 20.0)) * np.exp(1j * rng.uniform(-np.pi, np.pi, size=B)).astype(np.complex64)
                sc = fn(t0 * torch.from_numpy(alpha[:, None]), tk * torch.from_numpy(alpha[:, None, None])).numpy()
                abs_err = float(np.max(np.abs(sc - base)))
                rel_err = float(np.max(np.abs(sc - base) / (np.abs(base) + 1e-8)))
                if name in ("WVD-ADN(rand)", "WVD-ADN(trained)"):
                    assert abs_err < 1e-5, f"{name} C* abs error {abs_err} at {db} dB"
                tol = 1e-5 if name == "WVD-ADN(trained)" else 5e-4
                assert rel_err < tol, f"{name} C* error {rel_err} at {db} dB"


def test_marginal_congruence_compound_gaussian():
    rng = np.random.default_rng(202)
    N, K, M, L = 1200, 8, 16, 4
    t_idx = np.arange(M)
    cov = (0.85 ** np.abs(t_idx[:, None] - t_idx[None, :])).astype(np.complex128)
    chol = np.linalg.cholesky(cov)

    def _draw(pfx):
        g = ((rng.normal(size=pfx + (M,)) + 1j * rng.normal(size=pfx + (M,))) / np.sqrt(2.0)) @ chol.T
        tex = np.sqrt(rng.gamma(shape=1.5, scale=1.0 / 1.5, size=pfx + (1,)))
        return (tex * g).astype(np.complex64)

    zc, zkc = _draw((N,)), _draw((N, K))
    zp, zkp = _draw((N, L)), _draw((N, L, K))
    for name, fn in get_classical_detectors(include_vi=True).items():
        sc, sp = compute_congruent_scores(zc, zkc, zp, zkp, fn, device="cpu")
        ks = ks_2samp(sc, sp[:, 0])
        assert ks.pvalue > 0.01, f"KS failed for {name}: p={ks.pvalue}"


def test_cut_collapse_vs_proxy_immunity():
    rng = np.random.default_rng(303)
    pfa = 1e-3
    init_scores = rng.exponential(scale=1.0, size=1000)
    cut_scores = 9.0 + rng.exponential(scale=1.0, size=2000)
    proxy_scores = rng.exponential(scale=1.0, size=(2000, 4))

    cut_aci = CUTFeedbackACICalibrator(window_obs=1000, beta=0.05, eta=0.05)
    ours = NPConformalPOTCalibrator(window_obs=2000, refit_every=2, seed=42)
    cut_aci.reset(init_scores, [pfa])
    ours.reset(init_scores, [pfa])
    hits_cut, hits_our = [], []
    for t in range(2000):
        tc = cut_aci.step(float(cut_scores[t]), proxy_scores[t], [pfa])[pfa]
        to = ours.step(float(cut_scores[t]), proxy_scores[t], [pfa])[pfa]
        if t >= 800:
            hits_cut.append(cut_scores[t] > tc)
            hits_our.append(cut_scores[t] > to)
    assert np.mean(hits_cut) < 0.05
    assert np.mean(hits_our) > 0.95


def test_weighted_pwm_gpd_and_links():
    rng = np.random.default_rng(404)
    for xi_true in (-0.10, 0.0, 0.25):
        sigma_true = 1.5
        u = rng.uniform(1e-6, 1.0 - 1e-6, size=3500)
        y = -sigma_true * np.log(u) if abs(xi_true) < 1e-6 else (sigma_true / xi_true) * (u ** (-xi_true) - 1.0)
        w = 0.999 ** np.arange(len(y) - 1, -1, -1)
        sig_hat, xi_hat, _ = fit_weighted_gpd_pwm(y, w, prior_n0=10.0)
        assert abs(xi_hat - xi_true) < 0.10
        assert abs(sig_hat - sigma_true) / sigma_true < 0.22

    for det_name in ("AMF", "ANMF", "VI-CFAR", "WVD-ADN"):
        x = np.linspace(0.05, 0.95, 50) if det_name == "ANMF" else np.geomspace(1e-2, 1e3, 50)
        y = apply_tail_link(x, det_name, mode="auto")
        assert np.all(np.diff(y) > 0)
        x_rt = invert_tail_link(y, det_name, mode="auto")
        assert np.max(np.abs(x_rt - x) / (np.abs(x) + 1e-8)) < 1e-6


def test_dual_anchor_eprocess():
    rng = np.random.default_rng(505)
    ep = TwoSidedEProcess(beta=0.05, beta_neg=0.30, arl_min=1200.0, lam_pos=2.2, lam_neg=0.75, block_len=8, warmup_steps=50)
    u = rng.uniform(size=3000)
    resets = sum(1 for v in u if ep.update(float(v < 0.05), float(v < 0.30)))
    assert resets <= 2

    ep_jump = TwoSidedEProcess(beta=0.05, beta_neg=0.30, arl_min=1200.0, lam_pos=2.2, lam_neg=0.75, block_len=8, warmup_steps=0)
    triggered_at = None
    for t in range(400):
        v = rng.uniform()
        if ep_jump.update(float(v < 0.35), float(v < 0.65)):
            triggered_at = t
            break
    assert triggered_at is not None and triggered_at < 200


def test_strict_causality_single_sort_and_quarantine():
    rng = np.random.default_rng(606)
    init_scores = rng.exponential(scale=1.0, size=1000)
    s_cut = rng.exponential(scale=1.0, size=150)
    s_px_a = rng.exponential(scale=1.0, size=(150, 4))
    s_px_b = s_px_a.copy()
    s_px_b[80:, :] = 1e6

    pfas = [1e-2, 1e-3, 1e-4, 1e-5]
    for cal_cls in (NPConformalPOTCalibrator, ConformalPIDCalibrator):
        kw = {"window_obs": 500, "refit_every": 2, "seed": 11} if cal_cls is NPConformalPOTCalibrator else {"seed": 11}
        ca, cb = cal_cls(**kw), cal_cls(**kw)
        ca.reset(init_scores, pfas)
        cb.reset(init_scores, pfas)
        for t in range(81):
            ta = ca.step(float(s_cut[t]), s_px_a[t], pfas)
            tb = cb.step(float(s_cut[t]), s_px_b[t], pfas)
            vals = [ta[p] for p in pfas]
            assert all(vals[i] <= vals[i + 1] + 1e-12 for i in range(len(vals) - 1))
            assert max(abs(ta[p] - tb[p]) for p in pfas) == 0.0

    ws = 0.9995 ** np.arange(999, -1, -1)
    assert max(abs(a - b) for a, b in zip(weighted_quantiles_multi(init_scores, ws, [0.70, 0.95]), [weighted_quantile(init_scores, ws, 0.70), weighted_quantile(init_scores, ws, 0.95)])) == 0.0

    # Quarantine gate should reject persistent +20 dB proxy interferer
    gated = NPConformalPOTCalibrator(window_obs=500, persistence_gate=True, persist_k=2, persist_len=6, persist_ratio=2.2, seed=7)
    gated.reset(init_scores, [1e-3])
    dirty_px = rng.exponential(scale=1.0, size=(200, 4))
    dirty_px[:, 0] = 50.0  # persistent interferer in proxy slot 0
    for t in range(200):
        thr = gated.step(1.0, dirty_px[t], [1e-3])[1e-3]
    assert thr < 20.0


def test_frozen_ood_checkpoints():
    ckpt_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "weights", "ood_cnn_weights_rtx3060.pt"))
    assert os.path.isfile(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    specs = [
        ("StaticIQCNN", StaticIQCNN(M=16), 182593),
        ("ConcatCNN", ConcatCNN(M=16), 183361),
        ("NormConcatCNN", NormConcatCNN(M=16), 183361),
        ("WVD-ADN", WVDADNNet(M=16), 171937),
    ]
    rng = np.random.default_rng(707)
    t0 = torch.from_numpy((rng.normal(size=(8, 16)) + 1j * rng.normal(size=(8, 16))).astype(np.complex64))
    tk = torch.from_numpy((rng.normal(size=(8, 8, 16)) + 1j * rng.normal(size=(8, 8, 16))).astype(np.complex64))
    with torch.no_grad():
        for name, model, expected_params in specs:
            model.load_state_dict(ckpt[name])
            model.eval()
            n_params = sum(p.numel() for p in model.parameters())
            assert n_params == expected_params, f"{name} params={n_params} != {expected_params}"
            out = model(t0, tk)
            assert out.shape == (8,) and torch.isfinite(out).all()
