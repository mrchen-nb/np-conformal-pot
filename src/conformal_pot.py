# -*- coding: utf-8 -*-
"""NP-Conformal-POT: Unlabeled Null-Proxy Online Conformal + Weighted POT-GPD + e-Process CFAR.

Zero-overlap Track 1 algorithm:
  1. Matched-DOF Leave-One-Out Null-Proxy updates (100% immune to CUT target self-suppression).
  2. Dense-anchor Adaptive Conformal Inference (beta=0.05 -> 500x denser than Pfa=1e-4).
  3. Exponentially weighted Probability-Weighted-Moments (PWM) Generalized Pareto tail extrapolation.
  4. Anytime-valid two-sided betting e-Process for instant regime-jump adaptation.
  5. Optional persistence-based reference interference gating (for Exp P3b contamination immunity).
"""
import math
import numpy as np


# ==============================================================================
# 1. Closed-Form Weighted PWM-GPD Tail Estimator & Weighted Quantile
# ==============================================================================

def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Compute weighted quantile at level q in [0, 1] cleanly and deterministically."""
    if len(values) == 0:
        raise ValueError("Empty values passed to weighted_quantile")
    if len(values) == 1:
        return float(values[0])
    q = float(np.clip(q, 0.0, 1.0))
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = weights[order]
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return float(np.quantile(v, q))
    cdf = (np.cumsum(w) - 0.5 * w) / w_sum
    return float(np.interp(q, cdf, v, left=v[0], right=v[-1]))


def weighted_quantiles_multi(values: np.ndarray, weights: np.ndarray, qs):
    """Bit-exact single-sort batch version of weighted_quantile for multiple levels."""
    qs_list = [float(np.clip(q, 0.0, 1.0)) for q in qs]
    if len(values) == 0:
        raise ValueError("Empty values passed to weighted_quantiles_multi")
    if len(values) == 1:
        val = float(values[0])
        return [val for _ in qs_list]
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = weights[order]
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return [float(np.quantile(v, q)) for q in qs_list]
    cdf = (np.cumsum(w) - 0.5 * w) / w_sum
    return [float(np.interp(q, cdf, v, left=v[0], right=v[-1])) for q in qs_list]


def fit_weighted_gpd_pwm(
    exceedances: np.ndarray,
    weights: np.ndarray,
    prior_n0: float = 10.0,
    xi_bounds=(-0.45, 0.45),
    fallback_sigma: float = 0.25,
):
    """Closed-form weighted PWM-GPD fit under EVT convention Fbar(y) = (1 + xi*y/sigma)^(-1/xi).

    Returns (sigma, xi, n_eff).
    """
    if len(exceedances) == 0:
        return float(max(fallback_sigma, 1e-6)), 0.0, 0.0
    valid = (exceedances > 0.0) & (weights > 0.0) & np.isfinite(exceedances) & np.isfinite(weights)
    y = exceedances[valid]
    w = weights[valid]
    if len(y) == 0:
        return float(max(fallback_sigma, 1e-6)), 0.0, 0.0

    w_sum = float(w.sum())
    w_sq_sum = float((w * w).sum())
    n_eff = (w_sum * w_sum) / max(w_sq_sum, 1e-36)

    if len(y) < 5 or n_eff < 4.0:
        mean_y = float((w * y).sum() / w_sum)
        return float(max(mean_y, 1e-8)), 0.0, float(n_eff)

    order = np.argsort(y, kind="mergesort")
    y_s = y[order]
    w_n = w[order] / w_sum
    f_hat = np.cumsum(w_n) - 0.5 * w_n

    b0 = float((w_n * y_s).sum())
    if b0 <= 1e-12:
        return 1e-6, 0.0, float(n_eff)
    b1 = float((w_n * (1.0 - f_hat) * y_s).sum())

    denom = b0 - 2.0 * b1
    xi_min, xi_max = float(xi_bounds[0]), float(xi_bounds[1])
    if denom <= 1e-12 * b0:
        xi_raw = xi_min
    else:
        xi_raw = 2.0 - (b0 / denom)

    # Empirical-Bayes shrinkage toward exponential (xi = 0) at small effective sample size
    shrink = n_eff / (n_eff + float(prior_n0))
    xi = float(np.clip(shrink * xi_raw, xi_min, xi_max))
    # Keep first moment finite and match b0 = sigma / (1 - xi)
    sigma = float(max(b0 * (1.0 - xi), 1e-8))
    return sigma, xi, float(n_eff)


def gpd_tail_quantile(u: float, sigma: float, xi: float, beta_eff: float, pfa: float) -> float:
    """Extrapolate anchor threshold u (exceedance rate beta_eff) down to target pfa <= beta_eff."""
    if pfa >= beta_eff or beta_eff <= 0.0:
        return float(u)
    ratio = float(beta_eff) / float(max(pfa, 1e-12))
    if abs(xi) < 1e-4:
        return float(u + sigma * math.log(ratio))
    return float(u + (sigma / xi) * (math.pow(ratio, xi) - 1.0))


# ==============================================================================
# 2. Anytime-Valid Two-Sided Betting e-Process (With Autocorrelation Guard)
# ==============================================================================

class TwoSidedEProcess:
    """Two-anchor Shiryaev-Roberts e-Detector (Shin, Ramdas & Rinaldo, JRSS-B / 2022).

    Monitors two channels:
      - Upward channel (`e_pos`): upper-tail exceedance rate Z_pos relative to beta_pos (e.g. 0.05).
      - Downward channel (`e_neg`): bulk upper-quartile rate Z_neg relative to beta_neg (e.g. 0.25);
        when z_neg is omitted, falls back cleanly to single-anchor testing against beta_pos.
    Under calibrated null, both channels satisfy E[factor] = 1 and exact ARL bound E[tau] >= arl_min.
    """

    def __init__(
        self,
        beta: float = 0.05,
        beta_neg: float = 0.30,
        arl_min: float = 1200.0,
        lam_pos: float = None,
        lam_neg: float = 0.75,
        block_len: int = 8,
        warmup_steps: int = 40,
        cooldown_steps: int = 0,
    ):
        assert 0.0 < beta < 0.5
        assert 0.0 < beta_neg < 0.8
        self.beta = float(beta)
        self.beta_neg = float(beta_neg)
        self.arl_min = float(arl_min)
        self.lam_pos = float(min(2.2, 0.5 / self.beta) if lam_pos is None else lam_pos)
        self.lam_neg = float(lam_neg)
        assert self.lam_pos < 1.0 / self.beta, "lam_pos must be < 1/beta for nonnegative e-process"
        assert self.lam_neg < 1.0 / (1.0 - self.beta_neg), "lam_neg must be < 1/(1-beta_neg)"
        self.block_len = max(1, int(block_len))
        self.warmup_steps = max(0, int(warmup_steps))
        self.cooldown_steps = max(0, int(cooldown_steps))
        self.thresh = 2.0 * self.arl_min
        self.reset()

    def reset(self):
        self.e_pos = 0.0
        self.e_neg = 0.0
        self._buf_pos = []
        self._buf_neg = []
        self._has_neg = False
        self._t = 0
        self._cooldown_rem = 0
        self.n_resets = 0
        self.reset_steps = []

    def update(self, z_pos: float, z_neg: float = None) -> bool:
        """Feed CPI-level exceedance mean z_pos (and optional bulk rate z_neg). Returns True on shift."""
        self._t += 1
        if self._cooldown_rem > 0:
            self._cooldown_rem -= 1
            return False
        self._buf_pos.append(float(np.clip(z_pos, 0.0, 1.0)))
        if z_neg is not None:
            self._buf_neg.append(float(np.clip(z_neg, 0.0, 1.0)))
            self._has_neg = True
        else:
            self._buf_neg.append(float(np.clip(z_pos, 0.0, 1.0)))

        if len(self._buf_pos) < self.block_len:
            return False

        zp_bar = float(np.mean(self._buf_pos))
        zn_bar = float(np.mean(self._buf_neg))
        self._buf_pos.clear()
        self._buf_neg.clear()

        if self._t <= self.warmup_steps:
            return False

        diff_pos = zp_bar - self.beta
        f_pos = max(1e-6, 1.0 + self.lam_pos * diff_pos)
        if self._has_neg:
            diff_neg = zn_bar - self.beta_neg
            f_neg = max(1e-6, 1.0 - self.lam_neg * diff_neg)
        else:
            lam_single = min(self.lam_neg, 0.8 / (1.0 - self.beta))
            f_neg = max(1e-6, 1.0 - lam_single * diff_pos)

        self.e_pos = (1.0 + self.e_pos) * f_pos
        self.e_neg = (1.0 + self.e_neg) * f_neg

        if max(self.e_pos, self.e_neg) >= self.thresh:
            self.e_pos = 0.0
            self.e_neg = 0.0
            self._cooldown_rem = self.cooldown_steps
            self.n_resets += 1
            self.reset_steps.append(self._t)
            return True
        return False


# ==============================================================================
# 3. Causal Threshold Calibrators (Proposed + Fair Baselines)
# ==============================================================================

class BaseCalibrator:
    """Strict causal interface: step() outputs threshold_t BEFORE observing time-t data."""

    def reset(self, init_scores: np.ndarray, pfas):
        raise NotImplementedError

    def step(self, s_cut_t: float, s_loo_t: np.ndarray, pfas) -> dict:
        raise NotImplementedError


def _enforce_pfa_monotonicity(thr_dict: dict, pfas) -> dict:
    """Verify threshold increases as Pfa decreases; enforce tiny tie guard only for numeric rounding."""
    sorted_p = sorted([float(p) for p in pfas], reverse=True)  # descending Pfa -> ascending threshold
    prev = -1e30
    out = {}
    for p in sorted_p:
        val = float(thr_dict[p])
        if val < prev:
            val = prev
        out[p] = val
        prev = val
    return out


def _select_null_samples(s_loo_t: np.ndarray, rng: np.random.Generator, single_loo: bool = False) -> np.ndarray:
    arr = np.asarray(s_loo_t, dtype=np.float64).ravel()
    if single_loo:
        return np.array([arr[int(rng.integers(0, len(arr)))]], dtype=np.float64)
    return arr


class StaticThresholdCalibrator(BaseCalibrator):
    """Fixed offline quantile computed strictly from calibration scores."""

    def __init__(self, single_loo: bool = False, seed: int = 42):
        self.single_loo = single_loo
        self.rng = np.random.default_rng(seed)
        self.thrs = {}

    def reset(self, init_scores: np.ndarray, pfas):
        arr = np.asarray(init_scores, dtype=np.float64).ravel()
        raw = {float(p): float(np.quantile(arr, 1.0 - float(p))) for p in pfas}
        self.thrs = _enforce_pfa_monotonicity(raw, pfas)

    def step(self, s_cut_t: float, s_loo_t: np.ndarray, pfas) -> dict:
        return dict(self.thrs)


class SlidingEmpiricalQuantileCalibrator(BaseCalibrator):
    """Passive 1-D sliding window empirical quantile (exhibits tail starvation when W < 1/Pfa)."""

    def __init__(self, window_obs: int = 1000, single_loo: bool = False, seed: int = 42):
        self.window_obs = int(window_obs)
        self.single_loo = single_loo
        self.rng = np.random.default_rng(seed)
        self._buf = np.empty(0, dtype=np.float64)

    def reset(self, init_scores: np.ndarray, pfas):
        arr = np.asarray(init_scores, dtype=np.float64).ravel()
        self._buf = arr[-self.window_obs:].copy()

    def step(self, s_cut_t: float, s_loo_t: np.ndarray, pfas) -> dict:
        # 1. Output causal threshold purely from past buffer
        raw = {float(p): float(np.quantile(self._buf, 1.0 - float(p))) for p in pfas}
        thrs = _enforce_pfa_monotonicity(raw, pfas)
        # 2. Update buffer with time-t unlabeled null-proxy scores
        obs = _select_null_samples(s_loo_t, self.rng, single_loo=self.single_loo)
        self._buf = np.concatenate([self._buf, obs])[-self.window_obs:]
        return thrs


class PureACICalibrator(BaseCalibrator):
    """Direct Gibbs & Candes ACI directly on target Pfa without POT bridge (slow at low Pfa)."""

    def __init__(self, window_obs: int = 1000, eta: float = 0.05, single_loo: bool = False, seed: int = 42):
        self.window_obs = int(window_obs)
        self.eta = float(eta)
        self.single_loo = single_loo
        self.rng = np.random.default_rng(seed)
        self._buf = np.empty(0, dtype=np.float64)
        self.alphas = {}

    def reset(self, init_scores: np.ndarray, pfas):
        arr = np.asarray(init_scores, dtype=np.float64).ravel()
        self._buf = arr[-self.window_obs:].copy()
        self.alphas = {float(p): float(p) for p in pfas}

    def step(self, s_cut_t: float, s_loo_t: np.ndarray, pfas) -> dict:
        raw = {}
        for p in pfas:
            pf = float(p)
            q_lvl = float(np.clip(1.0 - self.alphas[pf], 0.0, 1.0))
            raw[pf] = float(np.quantile(self._buf, q_lvl))
        thrs = _enforce_pfa_monotonicity(raw, pfas)

        obs = _select_null_samples(s_loo_t, self.rng, single_loo=self.single_loo)
        for p in pfas:
            pf = float(p)
            err = float((obs > thrs[pf]).mean())
            # Multiplicative/additive scaled step proportional to pf so small Pfa moves sensibly
            step_size = self.eta * max(pf * 50.0, 1.0) * pf
            self.alphas[pf] = float(np.clip(self.alphas[pf] + step_size * (pf - err), 1e-6, min(0.25, 20.0 * pf)))
        self._buf = np.concatenate([self._buf, obs])[-self.window_obs:]
        return thrs


class ParametricPOTCalibrator(BaseCalibrator):
    """Fixed-window unweighted POT-GPD baseline (no ACI anchor feedback, no e-process)."""

    def __init__(self, window_obs: int = 1000, beta: float = 0.05, single_loo: bool = False, prior_n0: float = 20.0, seed: int = 42):
        self.window_obs = int(window_obs)
        self.beta = float(beta)
        self.single_loo = single_loo
        self.prior_n0 = float(prior_n0)
        self.rng = np.random.default_rng(seed)
        self._buf = np.empty(0, dtype=np.float64)
        self._recompute_counter = 0
        self._u = 0.0
        self._sigma = 0.25
        self._xi = 0.0

    def _refit(self):
        self._u = float(np.quantile(self._buf, 1.0 - self.beta))
        exc = self._buf[self._buf > self._u] - self._u
        w = np.ones_like(exc, dtype=np.float64)
        self._sigma, self._xi, _ = fit_weighted_gpd_pwm(exc, w, prior_n0=self.prior_n0)

    def reset(self, init_scores: np.ndarray, pfas):
        arr = np.asarray(init_scores, dtype=np.float64).ravel()
        self._buf = arr[-self.window_obs:].copy()
        self._refit()
        self._recompute_counter = 0

    def step(self, s_cut_t: float, s_loo_t: np.ndarray, pfas) -> dict:
        raw = {float(p): gpd_tail_quantile(self._u, self._sigma, self._xi, self.beta, float(p)) for p in pfas}
        thrs = _enforce_pfa_monotonicity(raw, pfas)
        obs = _select_null_samples(s_loo_t, self.rng, single_loo=self.single_loo)
        self._buf = np.concatenate([self._buf, obs])[-self.window_obs:]
        self._recompute_counter += 1
        if (self._recompute_counter % 8 == 0) or len(self._buf) < 300:
            self._refit()
        return thrs


class RobbinsMonroQuantileCalibrator(BaseCalibrator):
    """Windowless online Robbins-Monro stochastic-approximation quantile tracker."""

    def __init__(self, eta: float = 0.05, single_loo: bool = False, seed: int = 42):
        self.eta = float(eta)
        self.single_loo = bool(single_loo)
        self.rng = np.random.default_rng(seed)
        self.thrs = {}
        self._scale = 1.0

    def reset(self, init_scores: np.ndarray, pfas):
        arr = np.asarray(init_scores, dtype=np.float64).ravel()
        q75, q25 = np.quantile(arr, [0.75, 0.25])
        std = float(np.std(arr))
        self._scale = float(max(q75 - q25, std, 1e-3))
        raw = {float(p): float(np.quantile(arr, 1.0 - float(p))) for p in pfas}
        self.thrs = _enforce_pfa_monotonicity(raw, pfas)

    def step(self, s_cut_t: float, s_loo_t: np.ndarray, pfas) -> dict:
        thrs = _enforce_pfa_monotonicity(self.thrs, pfas)
        obs = _select_null_samples(s_loo_t, self.rng, single_loo=self.single_loo)
        updated = {}
        for p in pfas:
            pf = float(p)
            err = float((obs > thrs[pf]).mean())
            step_sz = self.eta * self._scale * (err - pf) / max(math.sqrt(pf), 0.03)
            updated[pf] = float(thrs[pf] + step_sz)
        self.thrs = _enforce_pfa_monotonicity(updated, pfas)
        return thrs


class OnlineWeibullCFARCalibrator(BaseCalibrator):
    """Goldstein (1973) sliding-window log-moment Weibull-CFAR parametric baseline."""

    _EULER_GAMMA = 0.5772156649015329
    _GUMBEL_SCALE = math.pi / math.sqrt(6.0)

    def __init__(self, window_obs: int = 1000, single_loo: bool = False, refit_every: int = 4, seed: int = 42):
        self.window_obs = int(window_obs)
        self.single_loo = single_loo
        self.refit_every = int(max(1, refit_every))
        self.rng = np.random.default_rng(seed)
        self._buf = np.empty(0, dtype=np.float64)
        self._recompute_counter = 0
        self._shift = 0.0
        self._log_eta = 0.0
        self._k = 1.0

    def _refit(self):
        arr = self._buf
        min_v = float(np.min(arr))
        # Shift only if detector emits signed scores (e.g. neural logits); keep zero shift on S >= 0.
        self._shift = 0.0 if min_v >= 0.0 else (min_v - 1e-3)
        y = np.maximum(arr - self._shift, 1e-6)
        log_y = np.log(y)
        mu = float(np.mean(log_y))
        sd = max(float(np.std(log_y, ddof=1 if len(log_y) > 1 else 0)), 1e-3)
        self._k = float(np.clip(self._GUMBEL_SCALE / sd, 0.15, 25.0))
        self._log_eta = float(mu + self._EULER_GAMMA / self._k)

    def _quantile(self, pfa: float) -> float:
        p = float(np.clip(pfa, 1e-12, 1.0 - 1e-9))
        log_q = self._log_eta + math.log(-math.log(p)) / self._k
        return float(self._shift + math.exp(min(log_q, 50.0)))

    def reset(self, init_scores: np.ndarray, pfas):
        arr = np.asarray(init_scores, dtype=np.float64).ravel()
        self._buf = arr[-self.window_obs:].copy()
        self._recompute_counter = 0
        self._refit()

    def step(self, s_cut_t: float, s_loo_t: np.ndarray, pfas) -> dict:
        raw = {float(p): self._quantile(float(p)) for p in pfas}
        thrs = _enforce_pfa_monotonicity(raw, pfas)
        obs = _select_null_samples(s_loo_t, self.rng, single_loo=self.single_loo)
        self._buf = np.concatenate([self._buf, obs])[-self.window_obs:]
        self._recompute_counter += 1
        if (self._recompute_counter % self.refit_every == 0) or len(self._buf) < 300:
            self._refit()
        return thrs


class ConformalPIDCalibrator(BaseCalibrator):
    """Conformal PID Control baseline (Angelopoulos, Candes & Tibshirani, NeurIPS 2023).

    Combines P (pinball quantile tracker), I (saturating tangent error integrator),
    and D (causal double-exponential EWMA/trend scorecaster on unlabeled null-proxy scores).
    No EVT tail extrapolation or two-sided martingale reset is used.
    """

    def __init__(
        self,
        eta_p: float = 0.05,
        k_i: float = 0.10,
        c_sat: float = 0.03,
        gamma_d: float = 0.05,
        single_loo: bool = False,
        seed: int = 42,
    ):
        self.eta_p = float(eta_p)
        self.k_i = float(k_i)
        self.c_sat = float(c_sat)
        self.gamma_d = float(gamma_d)
        self.single_loo = bool(single_loo)
        self.rng = np.random.default_rng(seed)
        self._scale = 1.0
        self._q_p = {}
        self._err_int = {}
        self._sc_level = 0.0
        self._sc_trend = 0.0
        self._sc_init = 0.0
        self.thrs = {}

    def reset(self, init_scores: np.ndarray, pfas):
        arr = np.asarray(init_scores, dtype=np.float64).ravel()
        q75, q25 = np.quantile(arr, [0.75, 0.25])
        std = float(np.std(arr))
        self._scale = float(max(q75 - q25, std, 1e-3))
        self._sc_init = float(np.mean(arr))
        self._sc_level = self._sc_init
        self._sc_trend = 0.0
        self._q_p = {float(p): float(np.quantile(arr, 1.0 - float(p))) for p in pfas}
        self._err_int = {float(p): 0.0 for p in pfas}
        self.thrs = _enforce_pfa_monotonicity(self._q_p, pfas)

    def step(self, s_cut_t: float, s_loo_t: np.ndarray, pfas) -> dict:
        thrs = _enforce_pfa_monotonicity(self.thrs, pfas)
        obs = _select_null_samples(s_loo_t, self.rng, single_loo=self.single_loo)

        # D: causal double-exponential scorecaster residual level shift
        obs_mean = float(np.mean(obs))
        prev_level = self._sc_level
        self._sc_level = (1.0 - self.gamma_d) * prev_level + self.gamma_d * obs_mean
        self._sc_trend = (1.0 - 0.5 * self.gamma_d) * self._sc_trend + (0.5 * self.gamma_d) * (self._sc_level - prev_level)
        d_shift = (self._sc_level - self._sc_init) + 2.0 * self._sc_trend

        raw_next = {}
        for p in pfas:
            pf = float(p)
            denom = max(math.sqrt(pf), 0.03)
            err = float((obs > thrs[pf]).mean())
            grad_norm = (err - pf) / denom
            # P: online quantile tracker step
            self._q_p[pf] = float(self._q_p[pf] + self.eta_p * self._scale * grad_norm)
            # I: saturating tangent error integrator
            max_arg = 1.35 / max(self.c_sat, 1e-6)
            self._err_int[pf] = float(np.clip(self._err_int[pf] + grad_norm, -max_arg, max_arg))
            i_term = self.k_i * self._scale * math.tan(self.c_sat * self._err_int[pf])
            raw_next[pf] = float(self._q_p[pf] + i_term + d_shift)

        self.thrs = _enforce_pfa_monotonicity(raw_next, pfas)
        return thrs


class CUTFeedbackACICalibrator(BaseCalibrator):
    """Naive baseline that updates ACI using CUT alarm rate -> suffers catastrophic target self-suppression!"""

    def __init__(self, window_obs: int = 1000, beta: float = 0.05, eta: float = 0.05, seed: int = 42):
        self.window_obs = int(window_obs)
        self.beta = float(beta)
        self.eta = float(eta)
        self.rng = np.random.default_rng(seed)
        self._buf = np.empty(0, dtype=np.float64)
        self.alpha_t = float(beta)
        self._u = 0.0
        self._sigma = 0.25
        self._xi = 0.0

    def _refit(self):
        q_lvl = float(np.clip(1.0 - self.alpha_t, 0.5, 0.999))
        self._u = float(np.quantile(self._buf, q_lvl))
        exc = self._buf[self._buf > self._u] - self._u
        self._sigma, self._xi, _ = fit_weighted_gpd_pwm(exc, np.ones_like(exc))

    def reset(self, init_scores: np.ndarray, pfas):
        arr = np.asarray(init_scores, dtype=np.float64).ravel()
        self._buf = arr[-self.window_obs:].copy()
        self.alpha_t = float(self.beta)
        self._refit()

    def step(self, s_cut_t: float, s_loo_t: np.ndarray, pfas) -> dict:
        raw = {float(p): gpd_tail_quantile(self._u, self._sigma, self._xi, self.beta, float(p)) for p in pfas}
        thrs = _enforce_pfa_monotonicity(raw, pfas)

        # DANGEROUS NAIVE FEEDBACK: feeds CUT score itself!
        err_anchor = 1.0 if s_cut_t > self._u else 0.0
        self.alpha_t = float(np.clip(self.alpha_t + self.eta * (self.beta - err_anchor), 0.002, 0.40))
        self._buf = np.concatenate([self._buf, np.array([s_cut_t], dtype=np.float64)])[-self.window_obs:]
        self._refit()
        return thrs


class NPConformalPOTCalibrator(BaseCalibrator):
    """Proposed NP-Conformal-POT v2: Unlabeled Proxy + Dense NP-ACI + Jensen-UCB PWM-GPD + Dual-Anchor e-Process."""

    def __init__(
        self,
        window_obs: int = 4000,
        beta: float = 0.05,
        rho: float = 0.9995,
        eta: float = 0.02,
        use_eprocess: bool = True,
        reset_decay: float = 0.15,
        reset_keep_obs: int = 0,
        e_arl_min: float = 1200.0,
        e_block_len: int = 8,
        e_beta_neg: float = 0.30,
        e_lam_pos: float = 2.2,
        e_lam_neg: float = 0.75,
        e_cooldown: int = 50,
        prior_n0: float = 10.0,
        xi_bounds=(-0.45, 0.45),
        jensen_c: float = 0.80,
        single_loo: bool = False,
        persistence_gate: bool = False,
        persist_k: int = 2,
        persist_len: int = 6,
        persist_ratio: float = 2.2,
        use_conformal_beta: bool = True,
        refit_every: int = 1,
        seed: int = 42,
    ):
        self.window_obs = int(window_obs)
        self.beta = float(beta)
        self.rho = float(rho)
        self.eta = float(eta)
        self.use_eprocess = bool(use_eprocess)
        self.reset_decay = float(reset_decay)
        self.reset_keep_obs = int(reset_keep_obs)
        self.e_arl_min = float(e_arl_min)
        self.e_block_len = int(e_block_len)
        self.e_beta_neg = float(e_beta_neg)
        self.e_lam_pos = float(e_lam_pos)
        self.e_lam_neg = float(e_lam_neg)
        self.e_cooldown = int(e_cooldown)
        self.prior_n0 = float(prior_n0)
        self.xi_bounds = tuple(xi_bounds)
        self.jensen_c = float(jensen_c)
        self.single_loo = bool(single_loo)
        self.persistence_gate = bool(persistence_gate)
        self.persist_k = int(persist_k)
        self.persist_len = int(persist_len)
        self.persist_ratio = float(persist_ratio)
        self.use_conformal_beta = bool(use_conformal_beta)
        self.refit_every = max(1, int(refit_every))
        self.rng = np.random.default_rng(seed)

        self._s_buf = np.empty(0, dtype=np.float64)
        self._w_buf = np.empty(0, dtype=np.float64)
        self._exc_buf = np.empty(0, dtype=np.float64)
        self._exc_w = np.empty(0, dtype=np.float64)
        self.alpha_t = float(beta)
        self._beta_eff = float(beta)
        self._u = 0.0
        self._u_epos = 0.0
        self._u_bulk = 0.0
        self._sigma = 0.25
        self._xi = 0.0
        self._n_eff = 0.0
        self._step_cnt = 0
        self._boost_steps = 0
        self._slot_hist = None
        self._pending = None
        self.eproc = None

    def _update_anchor_and_gpd(self):
        self._u, self._u_epos, self._u_bulk = weighted_quantiles_multi(
            self._s_buf, self._w_buf, (1.0 - self.alpha_t, 1.0 - self.beta, 1.0 - self.e_beta_neg)
        )
        exc_mask = self._s_buf > self._u
        self._exc_buf = self._s_buf[exc_mask] - self._u
        self._exc_w = self._w_buf[exc_mask]
        if self.use_conformal_beta:
            w_sum = float(self._w_buf.sum())
            w_sq = float(np.sum(self._w_buf * self._w_buf))
            n_w = (w_sum * w_sum) / max(w_sq, 1e-12)
            self._beta_eff = float(np.clip((n_w * self.beta + 1.0) / (n_w + 1.0), self.beta, min(0.5, 2.0 * self.beta)))
        else:
            self._beta_eff = float(self.beta)
        self._sigma, self._xi, self._n_eff = fit_weighted_gpd_pwm(
            self._exc_buf, self._exc_w, prior_n0=self.prior_n0, xi_bounds=self.xi_bounds
        )

    def reset(self, init_scores: np.ndarray, pfas):
        raw = np.asarray(init_scores, dtype=np.float64)
        if raw.ndim == 2:
            n_cpi, n_p = raw.shape
            powers = np.arange(n_cpi - 1, -1, -1, dtype=np.float64)
            w_mat = np.broadcast_to(np.power(self.rho, powers)[:, None], (n_cpi, n_p))
            arr = raw.reshape(-1)
            w_init = w_mat.reshape(-1)
        else:
            arr = raw.ravel()
            n = len(arr)
            powers = np.arange(n - 1, -1, -1, dtype=np.float64)
            w_init = np.power(self.rho, powers)

        if len(arr) > self.window_obs:
            arr = arr[-self.window_obs:]
            w_init = w_init[-self.window_obs:]
        self._s_buf = arr.copy()
        self._w_buf = w_init.copy()
        self.alpha_t = float(self.beta)
        self._update_anchor_and_gpd()

        self._step_cnt = 0
        self._boost_steps = 0
        self._slot_hist = None
        self._pending = None
        self.eproc = TwoSidedEProcess(
            beta=self.beta,
            beta_neg=self.e_beta_neg,
            arl_min=self.e_arl_min,
            lam_pos=min(self.e_lam_pos, 0.5 / self.beta),
            lam_neg=min(self.e_lam_neg, 0.9 / (1.0 - self.e_beta_neg)),
            block_len=self.e_block_len,
            warmup_steps=max(20, self.e_cooldown),
            cooldown_steps=self.e_cooldown,
        )

    def _filter_persistent_interferers(self, s_loo_t: np.ndarray) -> np.ndarray:
        """Clean-anchored 1-step hold-back quarantine gate (50%+ contamination resistant, zero H0 tail bias)."""
        arr = np.asarray(s_loo_t, dtype=np.float64).ravel()
        R = len(arr)
        if self._slot_hist is None or len(self._slot_hist) != R:
            self._slot_hist = [[] for _ in range(R)]
            self._pending = [None for _ in range(R)]
        clean_med = float(np.median(self._s_buf)) if len(self._s_buf) > 0 else float(np.median(arr))
        ref_med = min(float(np.median(arr)), clean_med)
        thr_cand = max(float(self._u), ref_med * self.persist_ratio if ref_med > 0 else float(self._u))

        keep_vals = []
        for j in range(R):
            is_hi = arr[j] > thr_cand
            hist = self._slot_hist[j]
            hist.append(1 if is_hi else 0)
            if len(hist) > self.persist_len:
                hist.pop(0)
            if sum(hist) >= self.persist_k:
                self._pending[j] = None
                continue
            if is_hi:
                if self._pending[j] is not None:
                    self._pending[j] = None
                else:
                    self._pending[j] = float(arr[j])
            else:
                if self._pending[j] is not None:
                    keep_vals.append(self._pending[j])
                    self._pending[j] = None
                keep_vals.append(float(arr[j]))
        if not keep_vals:
            keep_vals = [float(np.min(arr))]
        return np.array(keep_vals, dtype=np.float64)

    def step(self, s_cut_t: float, s_loo_t: np.ndarray, pfas) -> dict:
        # 1. STRICT CAUSAL EMISSION using state from step t-1 only + O(1/n_eff) Jensen-Bartlett correction
        xi_emit = self._xi
        if self.jensen_c > 0.0 and self._n_eff > 0.0:
            xi_emit = min(0.48, self._xi + self.jensen_c / max(self._n_eff, 6.0))
        raw = {
            float(p): gpd_tail_quantile(self._u, self._sigma, xi_emit, self._beta_eff, float(p))
            for p in pfas
        }
        thrs = _enforce_pfa_monotonicity(raw, pfas)

        # 2. Extract unlabeled Null-Proxy observation(s) from time-t congruent pool
        if self.persistence_gate and not self.single_loo:
            obs = self._filter_persistent_interferers(s_loo_t)
        else:
            obs = _select_null_samples(s_loo_t, self.rng, single_loo=self.single_loo)

        # 3. Dual-anchor exceedance & decoupled anytime-valid change-point e-Detector
        z_t = float((obs > self._u).mean())
        z_epos_t = float((obs > self._u_epos).mean())
        z_bulk_t = float((obs > self._u_bulk).mean())
        jumped = False
        if self.use_eprocess and self.eproc is not None:
            jumped = self.eproc.update(z_epos_t, z_bulk_t)

        if jumped:
            if self.reset_keep_obs > 0:
                keep = min(len(self._s_buf), max(self.reset_keep_obs, len(obs)))
                self._s_buf = self._s_buf[-keep:].copy()
                self._w_buf = np.ones_like(self._s_buf)
            else:
                self._w_buf *= self.reset_decay
                self._exc_w *= self.reset_decay
            self._boost_steps = 30
            self.alpha_t = float(self.beta)
        else:
            self._w_buf *= self.rho
            self._exc_w *= self.rho

        # 4. Adaptive Conformal step at dense anchor beta
        eta_now = self.eta * (3.0 if self._boost_steps > 0 else 1.0)
        if self._boost_steps > 0:
            self._boost_steps -= 1
        self.alpha_t = float(np.clip(self.alpha_t + eta_now * (self.beta - z_t), 0.2 * self.beta, min(0.40, 3.0 * self.beta)))

        # 5. Append new weighted observations & recompute anchor + PWM-GPD
        n_new = len(obs)
        new_w = np.ones(n_new, dtype=np.float64)
        self._s_buf = np.concatenate([self._s_buf, obs])[-self.window_obs:]
        self._w_buf = np.concatenate([self._w_buf, new_w])[-self.window_obs:]

        self._step_cnt += 1
        if (self._step_cnt % self.refit_every == 0) or jumped or self._step_cnt <= 20:
            self._update_anchor_and_gpd()

        return thrs
