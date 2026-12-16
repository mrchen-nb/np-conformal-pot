# -*- coding: utf-8 -*-
"""Radar detection test statistics, Matched-DOF LOO null-proxy scorer, and neural baselines.

All classical statistics are C*-invariant (strictly invariant to complex gain and phase
multipliers alpha in C* = C \\ {0}) when computed in normalized complex128/float64.
Designed for zero-hardcoded paths and execution on either local RTX 3060 or remote A6000.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. Complex Helpers & Exact C*-Invariant Classical Radar Statistics
# ==============================================================================

def _to_c64(z: torch.Tensor) -> torch.Tensor:
    if torch.is_complex(z):
        return z.to(torch.complex64)
    return torch.complex(z[..., 0].float(), z[..., 1].float())


def _to_ri(z: torch.Tensor) -> torch.Tensor:
    if torch.is_complex(z):
        return torch.stack([z.real, z.imag], dim=-1).float()
    return z.float()


def _dft_steering_bank(M: int, device, dtype=torch.complex128) -> torch.Tensor:
    k = torch.arange(M, device=device, dtype=torch.float64)[:, None]
    m = torch.arange(M, device=device, dtype=torch.float64)[None, :]
    ang = 2.0 * math.pi * k * m / float(M)
    return torch.complex(torch.cos(ang), torch.sin(ang)).to(dtype) / math.sqrt(float(M))


def _c_solve(R: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Deterministic complex batched linear solve.

    PyTorch 2.4.1 Windows CPU batched complex128 linalg suffers a multithreaded race;
    delegate CPU solves to NumPy batched LAPACK while keeping GPU solves on CUDA.
    """
    if R.is_cuda:
        return torch.linalg.solve(R, rhs)
    sol = np.linalg.solve(R.detach().contiguous().numpy(), rhs.detach().contiguous().numpy())
    return torch.from_numpy(sol)


@torch.no_grad()
def ca_cfar_score(z_cut: torch.Tensor, z_ref: torch.Tensor) -> torch.Tensor:
    """Scale-normalized Cell-Averaging CFAR in float64 for exact C* invariance over +/-40 dB."""
    z0 = _to_c64(z_cut).to(torch.complex128)
    zk = _to_c64(z_ref).to(torch.complex128)
    p0 = (z0.real ** 2 + z0.imag ** 2).sum(dim=-1)
    pk = (zk.real ** 2 + zk.imag ** 2).sum(dim=-1).mean(dim=-1) + 1e-36
    return (p0 / pk).float()


@torch.no_grad()
def os_cfar_score(z_cut: torch.Tensor, z_ref: torch.Tensor, rank_frac: float = 0.75) -> torch.Tensor:
    """Ordered-Statistic CFAR in float64 for exact C* invariance."""
    z0 = _to_c64(z_cut).to(torch.complex128)
    zk = _to_c64(z_ref).to(torch.complex128)
    p0 = (z0.real ** 2 + z0.imag ** 2).sum(dim=-1)
    pk = (zk.real ** 2 + zk.imag ** 2).sum(dim=-1)
    ref_q = torch.quantile(pk, rank_frac, dim=-1) + 1e-36
    return (p0 / ref_q).float()


@torch.no_grad()
def vi_cfar_score(
    z_cut: torch.Tensor,
    z_ref: torch.Tensor,
    k_vi: float = 4.76,
    k_mr: float = 1.806,
) -> torch.Tensor:
    """Variability-Index CFAR (Smith & Varshney, IEEE TAES 2000) in float64 for exact C* invariance.

    Splits reference cells into leading (A) and lagging (B) halves, tests each half's
    Variability Index VI = 1 + s^2 / xbar^2 <= k_vi and the Mean Ratio MR = xbar_A / xbar_B,
    and dynamically selects CA, GO, SO, or the single clean half.
    """
    z0 = _to_c64(z_cut).to(torch.complex128)
    zk = _to_c64(z_ref).to(torch.complex128)
    p0 = (z0.real ** 2 + z0.imag ** 2).sum(dim=-1)
    pk = (zk.real ** 2 + zk.imag ** 2).sum(dim=-1)
    k_tot = pk.shape[-1]
    half = max(1, k_tot // 2)
    pk_a = pk[:, :half]
    pk_b = pk[:, half:]

    mean_a = pk_a.mean(dim=-1) + 1e-36
    mean_b = pk_b.mean(dim=-1) + 1e-36
    var_a = pk_a.var(dim=-1, unbiased=(pk_a.shape[-1] > 1)) if pk_a.shape[-1] > 1 else torch.zeros_like(mean_a)
    var_b = pk_b.var(dim=-1, unbiased=(pk_b.shape[-1] > 1)) if pk_b.shape[-1] > 1 else torch.zeros_like(mean_b)

    vi_a = 1.0 + var_a / (mean_a ** 2)
    vi_b = 1.0 + var_b / (mean_b ** 2)
    non_var_a = vi_a <= k_vi
    non_var_b = vi_b <= k_vi
    mr = mean_a / mean_b
    same_mean = (mr >= (1.0 / k_mr)) & (mr <= k_mr)

    bg_ca = pk.mean(dim=-1) + 1e-36
    bg_go = torch.maximum(mean_a, mean_b)
    bg_so = torch.minimum(mean_a, mean_b)

    both_homog = non_var_a & non_var_b
    bg = torch.where(
        both_homog & same_mean,
        bg_ca,
        torch.where(
            both_homog & (~same_mean),
            bg_go,
            torch.where(
                non_var_a & (~non_var_b),
                mean_a,
                torch.where((~non_var_a) & non_var_b, mean_b, bg_so),
            ),
        ),
    )
    return (p0 / (bg + 1e-36)).float()


@torch.no_grad()
def _cov_amf_anmf(z_cut: torch.Tensor, z_ref: torch.Tensor, diag_load: float = 1e-2, mode: str = "anmf") -> torch.Tensor:
    z0 = _to_c64(z_cut).to(torch.complex128)
    zk = _to_c64(z_ref).to(torch.complex128)
    B, K, M = zk.shape
    sig = torch.sqrt(((zk.real ** 2 + zk.imag ** 2).mean(dim=(-1, -2))) + 1e-36)
    z0 = z0 / sig[:, None]
    zk = zk / sig[:, None, None]

    R = torch.einsum("bkm,bkn->bmn", zk, torch.conj(zk)) / float(K)
    eye = torch.eye(M, device=R.device, dtype=R.dtype).unsqueeze(0)
    R = R + diag_load * eye

    S = _dft_steering_bank(M, device=R.device, dtype=R.dtype).T  # (M_pulse, M_dop)
    rhs = torch.cat([z0.unsqueeze(-1), S.unsqueeze(0).expand(B, -1, -1)], dim=-1)
    sol = _c_solve(R, rhs)
    Rinv_z0 = sol[..., 0]
    Rinv_S = sol[..., 1:]

    s_Rinv_z0 = torch.einsum("md,bm->bd", torch.conj(S), Rinv_z0)
    num = s_Rinv_z0.real ** 2 + s_Rinv_z0.imag ** 2
    den_s = torch.einsum("md,bmd->bd", torch.conj(S), Rinv_S).real.clamp_min(1e-12)
    if mode == "amf":
        stat = (num / den_s).max(dim=-1).values
    else:
        den_z = torch.sum(torch.conj(z0) * Rinv_z0, dim=-1).real.clamp_min(1e-12).unsqueeze(-1)
        stat = (num / (den_s * den_z)).max(dim=-1).values
    return stat.float()


def amf_score(z_cut: torch.Tensor, z_ref: torch.Tensor, diag_load: float = 1e-2) -> torch.Tensor:
    return _cov_amf_anmf(z_cut, z_ref, diag_load=diag_load, mode="amf")


def anmf_score(z_cut: torch.Tensor, z_ref: torch.Tensor, diag_load: float = 1e-2) -> torch.Tensor:
    return _cov_amf_anmf(z_cut, z_ref, diag_load=diag_load, mode="anmf")


@torch.no_grad()
def tyler_anmf_score(z_cut: torch.Tensor, z_ref: torch.Tensor, n_iter: int = 5, diag_load: float = 0.05) -> torch.Tensor:
    """Regularized Tyler's M-estimator covariance + multi-Doppler ANMF."""
    z0 = _to_c64(z_cut).to(torch.complex128)
    zk = _to_c64(z_ref).to(torch.complex128)
    B, K, M = zk.shape
    zk_n = torch.sqrt(((zk.real ** 2 + zk.imag ** 2).sum(dim=-1)) + 1e-36)
    zk = zk / zk_n[:, :, None]
    z0_n = torch.sqrt(((z0.real ** 2 + z0.imag ** 2).sum(dim=-1)) + 1e-36)
    z0 = z0 / z0_n[:, None]

    eye = torch.eye(M, device=zk.device, dtype=zk.dtype).unsqueeze(0)
    R = eye.expand(B, -1, -1).clone()

    for _ in range(n_iter):
        Rinv_zk = _c_solve(R, zk.transpose(1, 2))  # (B, M, K)
        d = torch.sum(torch.conj(zk.transpose(1, 2)) * Rinv_zk, dim=1).real.clamp_min(1e-12)
        w_zk = zk / torch.sqrt(d).unsqueeze(-1)
        R_raw = (float(M) / float(K)) * torch.einsum("bkm,bkn->bmn", w_zk, torch.conj(w_zk))
        R = (1.0 - diag_load) * R_raw + diag_load * eye
        tr = torch.diagonal(R, dim1=-2, dim2=-1).real.sum(dim=-1).clamp_min(1e-12)
        R = R * (float(M) / tr)[:, None, None]

    S = _dft_steering_bank(M, device=R.device, dtype=R.dtype).T
    rhs = torch.cat([z0.unsqueeze(-1), S.unsqueeze(0).expand(B, -1, -1)], dim=-1)
    sol = _c_solve(R, rhs)
    Rinv_z0 = sol[..., 0]
    Rinv_S = sol[..., 1:]
    s_Rinv_z0 = torch.einsum("md,bm->bd", torch.conj(S), Rinv_z0)
    num = s_Rinv_z0.real ** 2 + s_Rinv_z0.imag ** 2
    den_s = torch.einsum("md,bmd->bd", torch.conj(S), Rinv_S).real.clamp_min(1e-12)
    den_z = torch.sum(torch.conj(z0) * Rinv_z0, dim=-1).real.clamp_min(1e-12).unsqueeze(-1)
    return (num / (den_s * den_z)).max(dim=-1).values.float()


# ==============================================================================
# 2. Optional Neural Radar Detectors (Including R4 Reference-Normalized Strong Baseline)
# ==============================================================================

class _Res1DBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch),
            nn.GELU(),
            nn.Conv1d(ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch),
        )

    def forward(self, x):
        return F.gelu(x + self.net(x))


class StaticIQCNN(nn.Module):
    """CUT-only supervised 1D complex-IQ ResNet (no reference normalization -> drifts severely)."""

    def __init__(self, M: int = 16, ch: int = 64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(2, ch, 3, padding=1), nn.GroupNorm(8, ch), nn.GELU())
        self.b1 = _Res1DBlock(ch)
        self.b2 = nn.Sequential(nn.Conv1d(ch, ch * 2, 3, padding=1), nn.GroupNorm(8, ch * 2), nn.GELU())
        self.b3 = _Res1DBlock(ch * 2)
        self.head = nn.Sequential(nn.Linear(ch * 4, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, z_cut: torch.Tensor, z_ref: torch.Tensor = None) -> torch.Tensor:
        x = _to_ri(z_cut).permute(0, 2, 1)
        h = self.b3(self.b2(self.b1(self.stem(x))))
        pool = torch.cat([h.mean(dim=-1), h.max(dim=-1).values], dim=-1)
        return self.head(pool).squeeze(-1)


class ConcatCNN(nn.Module):
    """1D ResNet fed raw [CUT I/Q, ref mean, ref std] without reference energy normalization."""

    def __init__(self, M: int = 16, ch: int = 64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(6, ch, 3, padding=1), nn.GroupNorm(8, ch), nn.GELU())
        self.b1 = _Res1DBlock(ch)
        self.b2 = nn.Sequential(nn.Conv1d(ch, ch * 2, 3, padding=1), nn.GroupNorm(8, ch * 2), nn.GELU())
        self.b3 = _Res1DBlock(ch * 2)
        self.head = nn.Sequential(nn.Linear(ch * 4, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, z_cut: torch.Tensor, z_ref: torch.Tensor) -> torch.Tensor:
        x0 = _to_ri(z_cut)
        xk = _to_ri(z_ref)
        x = torch.cat([x0, xk.mean(dim=1), xk.std(dim=1)], dim=-1).permute(0, 2, 1)
        h = self.b3(self.b2(self.b1(self.stem(x))))
        pool = torch.cat([h.mean(dim=-1), h.max(dim=-1).values], dim=-1)
        return self.head(pool).squeeze(-1)


class NormConcatCNN(nn.Module):
    """Strong deep baseline (addresses HANDOFF R4): reference-RMS normalized [CUT, ref mean, ref std]."""

    def __init__(self, M: int = 16, ch: int = 64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(6, ch, 3, padding=1), nn.GroupNorm(8, ch), nn.GELU())
        self.b1 = _Res1DBlock(ch)
        self.b2 = nn.Sequential(nn.Conv1d(ch, ch * 2, 3, padding=1), nn.GroupNorm(8, ch * 2), nn.GELU())
        self.b3 = _Res1DBlock(ch * 2)
        self.head = nn.Sequential(nn.Linear(ch * 4, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, z_cut: torch.Tensor, z_ref: torch.Tensor) -> torch.Tensor:
        z0 = _to_c64(z_cut)
        zk = _to_c64(z_ref)
        sig = torch.sqrt((zk.real ** 2 + zk.imag ** 2).mean(dim=(-1, -2)) + 1e-24)
        x0 = _to_ri(z0 / sig[:, None])
        xk = _to_ri(zk / sig[:, None, None])
        x = torch.cat([x0, xk.mean(dim=1), xk.std(dim=1)], dim=-1).permute(0, 2, 1)
        h = self.b3(self.b2(self.b1(self.stem(x))))
        pool = torch.cat([h.mean(dim=-1), h.max(dim=-1).values], dim=-1)
        return self.head(pool).squeeze(-1)


class _SimAM2d(nn.Module):
    """Parameter-free Simple Attention Module (Yang et al., ICML 2021; used in Qu et al. ADN 2023)."""

    def __init__(self, lam: float = 1e-4):
        super().__init__()
        self.lam = float(lam)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n_minus_1 = max(1, h * w - 1)
        d = (x - x.mean(dim=(-2, -1), keepdim=True)).pow(2)
        v = d.sum(dim=(-2, -1), keepdim=True) / float(n_minus_1)
        inv_e = d / (4.0 * (v + self.lam)) + 0.5
        return x * torch.sigmoid(inv_e)


class _ACBlock2d(nn.Module):
    """Asymmetric Convolution Block (3x3 + 1x3 + 3x1, Ding et al. ICCV 2019 / Qu et al. 2023) + SimAM."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.c33 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
        )
        self.c13 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, (1, 3), stride=stride, padding=(0, 1), bias=False),
            nn.GroupNorm(8, out_ch),
        )
        self.c31 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, (3, 1), stride=stride, padding=(1, 0), bias=False),
            nn.GroupNorm(8, out_ch),
        )
        self.attn = _SimAM2d()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attn(F.gelu(self.c33(x) + self.c13(x) + self.c31(x)))


def _batch_wvd(z_cut: torch.Tensor) -> torch.Tensor:
    """Discrete Wigner-Ville Distribution (B, 1, M, M) with per-CPI standardization."""
    z0 = _to_c64(z_cut)
    B, M = z0.shape
    half = M // 2
    z_pad = F.pad(z0, (half + 1, half + 1))
    taus = torch.arange(-half, half, device=z0.device, dtype=torch.long)
    ts = torch.arange(M, device=z0.device, dtype=torch.long) + (half + 1)
    # R[b, t, tau_idx] = z[t + tau] * conj(z[t - tau])
    idx_pos = ts[:, None] + taus[None, :]
    idx_neg = ts[:, None] - taus[None, :]
    acf = z_pad[:, idx_pos] * torch.conj(z_pad[:, idx_neg])
    wvd = torch.fft.fft(torch.fft.ifftshift(acf, dim=-1), dim=-1).real
    mu = wvd.mean(dim=(-2, -1), keepdim=True)
    sd = wvd.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    return ((wvd - mu) / sd).unsqueeze(1).float()


class WVDADNNet(nn.Module):
    """Published radar architecture: WVD + ACNet + SimAM Attention CNN (Qu et al., IEEE Sensors J. 2023)."""

    def __init__(self, M: int = 16):
        super().__init__()
        self.stem = _ACBlock2d(1, 32, stride=1)
        self.stage2 = _ACBlock2d(32, 64, stride=2)
        self.stage3 = _ACBlock2d(64, 128, stride=2)
        self.head = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, z_cut: torch.Tensor, z_ref: torch.Tensor = None) -> torch.Tensor:
        w = _batch_wvd(z_cut)
        h = self.stage3(self.stage2(self.stem(w)))
        p_avg = F.adaptive_avg_pool2d(h, 1).flatten(1)
        p_max = F.adaptive_max_pool2d(h, 1).flatten(1)
        return self.head(torch.cat([p_avg, p_max], dim=1)).squeeze(-1)


def get_classical_detectors(include_vi: bool = False):
    dets = {
        "CA-CFAR": ca_cfar_score,
        "OS-CFAR": os_cfar_score,
        "AMF": amf_score,
        "ANMF": anmf_score,
        "Tyler-ANMF": tyler_anmf_score,
    }
    if include_vi:
        dets["VI-CFAR"] = vi_cfar_score
    return dets


def _pauc_bce_loss(logits: torch.Tensor, y: torch.Tensor, margin: float = 1.5, tau: float = 1.5) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, y)
    pos = logits[y > 0.5]
    neg = logits[y < 0.5]
    if pos.numel() > 0 and neg.numel() > 0:
        k_hard = min(16, neg.numel())
        hard_neg = torch.topk(neg, k=k_hard, dim=0).values
        diff = hard_neg.unsqueeze(0) - pos.unsqueeze(1) + margin
        rank = F.softplus(tau * diff).mean() / tau
        return bce + 0.5 * rank
    return bce


def train_neural_detectors(z_cut_tr, z_ref_tr, y_tr, M=16, epochs=15, batch_size=256, lr=1e-3, seed=42, device="cuda", include_wvd_adn: bool = False):
    """Train StaticIQCNN, ConcatCNN, NormConcatCNN (and optional WVD-ADN) on source IQ episodes with matched loss/optimizer."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(z_cut_tr)
    models = {
        "StaticIQCNN": StaticIQCNN(M=M).to(device),
        "ConcatCNN": ConcatCNN(M=M).to(device),
        "NormConcatCNN": NormConcatCNN(M=M).to(device),
    }
    if include_wvd_adn:
        models["WVD-ADN"] = WVDADNNet(M=M).to(device)
    for name, model in models.items():
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        model.train()
        for _ in range(epochs):
            perm = rng.permutation(n)
            for s in range(0, n, batch_size):
                idx = perm[s:s + batch_size]
                if len(idx) < 8:
                    continue
                b0 = torch.from_numpy(z_cut_tr[idx]).to(device)
                bk = torch.from_numpy(z_ref_tr[idx]).to(device)
                by = torch.from_numpy(y_tr[idx]).to(device)
                opt.zero_grad()
                logits = model(b0, bk)
                loss = _pauc_bce_loss(logits, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
        model.eval()
    return models


# ==============================================================================
# 3. Monotone Tail-Regularizing Link Functions & Matched-DOF LOO Scorer
# ==============================================================================

BOUNDED_01_DETECTORS = {"ANMF", "Tyler-ANMF"}
POSITIVE_UNBOUNDED_DETECTORS = {"CA-CFAR", "OS-CFAR", "AMF", "VI-CFAR"}


def apply_tail_link(scores: np.ndarray, detector_name: str, mode: str = "auto") -> np.ndarray:
    """Strictly monotone domain-matched tail-regularizing transform preserving ROC curves identically.

    Modes:
      - 'identity' : raw detector scores unchanged
      - 'auto'     : v2 domain-matched (log1p for unbounded CA/OS/AMF; native Weibull [0,1] for ANMF/Tyler)
      - 'neglog1m' : v1 ablation link (-log(1-s) for [0,1] detectors, log1p for unbounded)
    """
    arr = np.asarray(scores, dtype=np.float64)
    if mode == "identity":
        return arr
    if mode == "auto":
        if detector_name in POSITIVE_UNBOUNDED_DETECTORS:
            return np.log1p(np.maximum(arr, 0.0))
        # Bounded [0, 1] detectors (ANMF, Tyler-ANMF) naturally lie in Weibull domain (xi < 0)
        return arr
    if mode == "neglog1m":
        if detector_name in BOUNDED_01_DETECTORS:
            return -np.log(np.clip(1.0 - arr, 1e-7, 1.0))
        if detector_name in POSITIVE_UNBOUNDED_DETECTORS:
            return np.log1p(np.maximum(arr, 0.0))
        return arr
    raise ValueError(f"Unsupported tail link mode: {mode}")


def invert_tail_link(values: np.ndarray, detector_name: str, mode: str = "auto") -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if mode == "identity":
        return arr
    if mode == "auto":
        if detector_name in POSITIVE_UNBOUNDED_DETECTORS:
            return np.expm1(np.clip(arr, 0.0, 50.0))
        return arr
    if mode == "neglog1m":
        if detector_name in BOUNDED_01_DETECTORS:
            return 1.0 - np.exp(-np.maximum(arr, 0.0))
        if detector_name in POSITIVE_UNBOUNDED_DETECTORS:
            return np.expm1(np.clip(arr, 0.0, 50.0))
        return arr
    raise ValueError(f"Unsupported tail link mode: {mode}")


@torch.no_grad()
def predict_batched(fn, z0_np: np.ndarray, zk_np: np.ndarray, batch_size: int = 2048, device: str = "cuda") -> np.ndarray:
    outs = []
    n = len(z0_np)
    for i in range(0, n, batch_size):
        b0 = torch.from_numpy(z0_np[i:i + batch_size]).to(device)
        bk = torch.from_numpy(zk_np[i:i + batch_size]).to(device)
        s = fn(b0, bk)
        outs.append(s.detach().float().cpu())
    res = torch.cat(outs, dim=0).numpy()
    if not np.isfinite(res).all():
        raise FloatingPointError("Non-finite detector scores produced!")
    return res


@torch.no_grad()
def compute_congruent_scores(
    z_cut: np.ndarray,
    zk_cut: np.ndarray,
    z_proxy: np.ndarray,
    zk_proxy: np.ndarray,
    detector_fn,
    batch_size: int = 2048,
    device: str = "cuda",
):
    """Compute CUT scores and P congruent guard-matched null-proxy scores with identical DOF K.

    Parameters
    ----------
    z_cut    : complex64 (N, M)
    zk_cut   : complex64 (N, K, M)
    z_proxy  : complex64 (N, P, M)
    zk_proxy : complex64 (N, P, K, M)

    Returns
    -------
    s_cut   : float64 (N,)
    s_proxy : float64 (N, P)
    """
    N, P, K, M = zk_proxy.shape
    assert z_cut.shape == (N, M) and zk_cut.shape == (N, K, M) and z_proxy.shape == (N, P, M)
    s_cut = predict_batched(detector_fn, z_cut, zk_cut, batch_size=batch_size, device=device).astype(np.float64)
    s_px_flat = predict_batched(
        detector_fn,
        z_proxy.reshape(N * P, M),
        zk_proxy.reshape(N * P, K, M),
        batch_size=batch_size,
        device=device,
    ).astype(np.float64)
    return s_cut, s_px_flat.reshape(N, P)


@torch.no_grad()
def compute_matched_dof_scores(
    z_cut: np.ndarray,
    z_ref: np.ndarray,
    detector_fn,
    seed: int = 42,
    batch_size: int = 2048,
    device: str = "cuda",
):
    """Compute CUT scores and R Leave-One-Out (LOO) null-proxy scores with EXACT Matched DOF = R - 1.

    Parameters
    ----------
    z_cut : complex ndarray (N, M)
    z_ref : complex ndarray (N, R, M)

    Returns
    -------
    s_cut : float64 ndarray (N,)     -- scored using a random (R-1)-subset of z_ref
    s_loo : float64 ndarray (N, R)   -- s_loo[t, j] scores z_ref[t, j] using z_ref[t, != j]
    """
    assert z_cut.ndim == 2 and z_ref.ndim == 3
    N, R, M = z_ref.shape
    assert z_cut.shape == (N, M) and R >= 3

    rng = np.random.default_rng(seed)
    drop_idx = rng.integers(0, R, size=N)  # independent uniform drop index per CPI for CUT

    # Build CUT reference tensor with 1 random cell dropped -> shape (N, R-1, M)
    row_idx = np.arange(N)[:, None]
    col_pool = np.empty((N, R - 1), dtype=np.int64)
    for r in range(R):
        mask = drop_idx == r
        if mask.any():
            others = np.array([k for k in range(R) if k != r], dtype=np.int64)
            col_pool[mask] = others[None, :]
    zk_cut = z_ref[row_idx, col_pool]  # (N, R-1, M)
    s_cut = predict_batched(detector_fn, z_cut, zk_cut, batch_size=batch_size, device=device).astype(np.float64)

    # Precompute LOO index matrix (R, R-1)
    loo_idx = np.array([[k for k in range(R) if k != j] for j in range(R)], dtype=np.int64)

    # Vectorize across CPIs in chunks so inner batch size stays <= batch_size
    cpi_chunk = max(1, batch_size // R)
    s_loo = np.empty((N, R), dtype=np.float64)
    for start in range(0, N, cpi_chunk):
        end = min(N, start + cpi_chunk)
        B = end - start
        zk_blk = z_ref[start:end]  # (B, R, M)
        flat_cut = zk_blk.reshape(B * R, M)
        # (B, R, R-1, M) -> (B*R, R-1, M)
        flat_ref = zk_blk[:, loo_idx, :].reshape(B * R, R - 1, M)
        b0 = torch.from_numpy(flat_cut).to(device)
        bk = torch.from_numpy(flat_ref).to(device)
        sc = detector_fn(b0, bk).detach().float().cpu().numpy().reshape(B, R)
        if not np.isfinite(sc).all():
            raise FloatingPointError("Non-finite LOO scores produced!")
        s_loo[start:end] = sc

    return s_cut, s_loo
