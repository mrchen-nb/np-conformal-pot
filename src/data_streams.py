# -*- coding: utf-8 -*-
"""Chronological congruent guard-matched radar CPI stream builders for Track 1 (NP-Conformal-POT).

Every radar returns a unified 5-tuple (z_cut, zk_cut, z_proxy, zk_proxy, y):
  - z_cut    : (N, M)       CUT complex IQ pulses
  - zk_cut   : (N, K, M)    CUT reference cells using symmetric guard-matched stencil N(c_0)
  - z_proxy  : (N, P, M)    P spatial clutter proxy CUTs strictly outside CUT stencil
  - zk_proxy : (N, P, K, M) each proxy's reference cells using the EXACT SAME stencil N(c'_j)
  - y        : (N,)         0 = H0 clutter, 1 = H1 target

Congruent guard-matched stencils guarantee 1D marginal congruence (H0; not strict joint exchangeability) even under
strong range oversampling / sea-clutter spatial correlation (lag-1 |rho| ~ 0.75-0.80).
"""
import os
import sys
import math
import json
import numpy as np
from scipy.io import netcdf_file


IPIX_META = [
    ("#17",  "19931107_135603_starea.cdf",     8, [7, 8, 9, 10]),
    ("#18",  "19931107_141630_starea.cdf",     8, [7, 8, 9, 10]),
    ("#19",  "19931107_145028_starea.cdf",     7, [6, 7, 8]),
    ("#25",  "19931108_213827_starea.cdf",     6, [5, 6, 7]),
    ("#26",  "19931108_220902_starea.cdf",     6, [5, 6, 7]),
    ("#30",  "19931109_191449_starea.cdf",     6, [5, 6, 7]),
    ("#31",  "19931109_202217_starea.cdf",     6, [5, 6, 7, 8]),
    ("#40",  "19931110_001635_starea.cdf",     6, [4, 5, 6, 7]),
    ("#54",  "19931111_163625_starea.cdf",     7, [6, 7, 8, 9]),
    ("#280", "19931118_023604_stareC0000.cdf", 7, [6, 7, 8, 9]),
    ("#283", "19931118_035737_stareC0000.cdf", 9, [7, 8, 9, 10, 11]),
    ("#310", "19931118_162155_stareC0000.cdf", 6, [5, 6, 7, 8]),
    ("#311", "19931118_162658_stareC0000.cdf", 6, [5, 6, 7, 8]),
    ("#320", "19931118_174259_stareC0000.cdf", 6, [5, 6, 7, 8]),
]
IPIX_BY_ID = {fid: (fname, pri, sec) for fid, fname, pri, sec in IPIX_META}
IPIX_TRAIN_IDS = ["#17", "#18", "#19", "#25", "#26", "#30", "#31"]
IPIX_VAL_IDS = ["#40", "#54"]
IPIX_TEST_IDS = ["#280", "#283", "#310", "#311", "#320"]
IPIX_ALL_IDS = [x[0] for x in IPIX_META]

NETRAD_NPZ_FILES = {
    "1113_N3_monoHH":   "netrad_1113_N3_monoHH.npz",
    "1239_N3_monoVH":   "netrad_1239_N3_monoVH.npz",
    "1446_N3_monoVV":   "netrad_1446_N3_monoVV.npz",
    "1118_N1_bistatic": "netrad_1118_N1_bistaticH.npz",
}

SDRDSP_NPZ_FILES = {
    "ss5_HH": "sdrdsp_ss5_HH.npz",
    "ss5_VV": "sdrdsp_ss5_VV.npz",
    "ss4_HH": "sdrdsp_ss4_HH.npz",
    "ss4_VV": "sdrdsp_ss4_VV.npz",
}


def resolve_roots(next_root=None, radar_root=None):
    """Resolve dataset and split roots cleanly via environment variables or ./data."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if next_root is None:
        next_root = os.environ.get("NP_CONFORMAL_DATA_ROOT")
    if next_root is None:
        for cand in [
            repo_root,
            os.path.join(repo_root, "data"),
            os.path.abspath(os.path.join(repo_root, "..")),
        ]:
            if os.path.isdir(os.path.join(cand, "data", "ipix")) or os.path.isdir(os.path.join(cand, "ipix")):
                next_root = cand
                break
        if next_root is None:
            next_root = repo_root
    if radar_root is None:
        radar_root = os.environ.get("RADAR_ROOT") or next_root
    return next_root, radar_root


def load_ipix_iq(cdf_path: str, pol: str = "vv", mode: str = "auto"):
    """Official McMaster NetCDF-3 decoding matching ipix_loader.py."""
    pol = pol.lower()
    with netcdf_file(cdf_path, "r", mmap=False) as f:
        raw = np.asarray(f.variables["adc_data"].data).view(np.uint8).astype(np.float64)
        like_i = int(np.asarray(f.variables["adc_like_I"].data).item())
        like_q = int(np.asarray(f.variables["adc_like_Q"].data).item())
        cross_i = int(np.asarray(f.variables["adc_cross_I"].data).item())
        cross_q = int(np.asarray(f.variables["adc_cross_Q"].data).item())
        prf = float(np.asarray(f.variables["PRF"].data).item())

    if pol == "hh":
        xiq = raw[:, 0, :, :]; i_ch, q_ch = like_i, like_q
    elif pol == "hv":
        xiq = raw[:, 0, :, :]; i_ch, q_ch = cross_i, cross_q
    elif pol == "vv":
        xiq = raw[:, 1, :, :]; i_ch, q_ch = like_i, like_q
    elif pol == "vh":
        xiq = raw[:, 1, :, :]; i_ch, q_ch = cross_i, cross_q
    else:
        raise ValueError(f"Unsupported IPIX pol: {pol}")

    I = xiq[:, :, i_ch].copy()
    Q = xiq[:, :, q_ch].copy()
    if mode == "auto":
        I = (I - I.mean()) / (I.std() + 1e-12)
        Q = (Q - Q.mean()) / (Q.std() + 1e-12)
        sin_inbal = float(np.mean(I * Q))
        I = (I - Q * sin_inbal) / np.sqrt(max(1.0 - sin_inbal ** 2, 1e-8))
    return (I + 1j * Q).astype(np.complex64), {"prf": prf}


def build_ipix_chronological_segment(
    next_root: str,
    fid: str,
    pol: str = "vv",
    M: int = 16,
    K: int = 8,
    n_proxies: int = 4,
    max_cpis: int = 4000,
    stride_cpi: int = 1,
    target_mode: str = "h0",
    seed: int = 42,
):
    """Build congruent clutter-pool stream from IPIX: CUT & P proxies each use K clutter bins.

    Returns (z_cut, zk_cut, z_proxy, zk_proxy, y).
    K=8 works across all 14 IPIX files (minimum clutter bins = 9 in #283).
    """
    fname, pri, sec = IPIX_BY_ID[fid]
    n_bins = 14
    sec_set = set(sec)
    clut_bins = np.array([b for b in range(n_bins) if b not in sec_set], dtype=np.int64)
    assert len(clut_bins) >= K + (1 if target_mode == "h0" else 0), f"{fid} clutter bins < {K}"

    cdf_path = os.path.join(next_root, "data", "ipix", fname)
    z, _ = load_ipix_iq(cdf_path, pol=pol, mode="auto")
    total_cpis = z.shape[0] // M
    idx_cpis = np.arange(0, total_cpis, stride_cpi)[:max_cpis]
    N = len(idx_cpis)
    z_cpis = np.stack([z[c * M:(c + 1) * M, :] for c in idx_cpis], axis=0)  # (N, M, 14)

    rng = np.random.default_rng(seed)
    z_cut = np.empty((N, M), dtype=np.complex64)
    zk_cut = np.empty((N, K, M), dtype=np.complex64)
    z_proxy = np.empty((N, n_proxies, M), dtype=np.complex64)
    zk_proxy = np.empty((N, n_proxies, K, M), dtype=np.complex64)

    for i in range(N):
        if target_mode == "h1_persistent":
            cut_b = pri
            ref_pool = clut_bins
            proxy_cands = clut_bins
        elif target_mode == "h0":
            cut_b = int(clut_bins[rng.integers(0, len(clut_bins))])
            ref_pool = clut_bins[clut_bins != cut_b]
            proxy_cands = ref_pool
        else:
            raise ValueError(f"Unsupported target_mode: {target_mode}")

        refs_c = rng.choice(ref_pool, size=K, replace=False) if len(ref_pool) > K else ref_pool[:K]
        z_cut[i] = z_cpis[i, :, cut_b]
        zk_cut[i] = z_cpis[i][:, refs_c].T

        p_bins = rng.choice(proxy_cands, size=n_proxies, replace=(len(proxy_cands) < n_proxies))
        for j, pb in enumerate(p_bins):
            # In h1_persistent, secondary target bins are excluded from clut_bins so target never enters proxy;
            # in h0, clut_bins \ {pb} has len >= 8.
            pp = clut_bins[clut_bins != pb]
            rp = rng.choice(pp, size=K, replace=False) if len(pp) > K else pp[:K]
            z_proxy[i, j] = z_cpis[i, :, pb]
            zk_proxy[i, j] = z_cpis[i][:, rp].T

    y = np.ones(N, dtype=np.float32) if target_mode == "h1_persistent" else np.zeros(N, dtype=np.float32)
    return z_cut, zk_cut, z_proxy, zk_proxy, y


def _symmetric_stencil(K: int = 8, guard: int = 2) -> np.ndarray:
    assert K % 2 == 0, "Symmetric stencil requires even K"
    half = K // 2
    return np.array([-(guard + i) for i in range(half)] + [guard + i for i in range(half)], dtype=np.int64)


def build_2d_clutter_chronological_segment(
    iq_2d: np.ndarray,
    wifi_mask: np.ndarray = None,
    M: int = 16,
    K: int = 8,
    guard: int = 2,
    n_proxies: int = 4,
    max_cpis: int = 4000,
    stride_cpi: int = 1,
    scr_db: float = 3.0,
    inject_h1_frac: float = 0.0,
    seed: int = 42,
):
    """Congruent Guard-Matched stream builder for 2-D complex clutter matrices (NetRAD / MSLOTD).

    CUT c_0 uses symmetric stencil N(c_0); each proxy c'_j is chosen outside [c_0 - margin, c_0 + margin]
    so an injected target at c_0 NEVER enters any proxy stencil, and uses the exact same stencil N(c'_j).
    """
    n_p, n_r = iq_2d.shape
    offs = _symmetric_stencil(K=K, guard=guard)
    margin = int(np.max(np.abs(offs)))
    valid_c = np.arange(margin, n_r - margin, dtype=np.int64)
    assert len(valid_c) >= n_proxies + 4, f"Range width {n_r} too narrow for margin={margin}"

    max_cpi_raw = n_p // M
    valid_cpis = []
    for c in range(0, max_cpi_raw, stride_cpi):
        p0 = c * M
        if wifi_mask is not None and wifi_mask[p0:p0 + M].any():
            continue
        valid_cpis.append(c)
        if len(valid_cpis) >= max_cpis:
            break
    valid_cpis = np.array(valid_cpis, dtype=np.int64)
    N = len(valid_cpis)
    assert N > 0, "No clean CPIs available!"

    rng = np.random.default_rng(seed)
    z_cut = np.empty((N, M), dtype=np.complex64)
    zk_cut = np.empty((N, K, M), dtype=np.complex64)
    z_proxy = np.empty((N, n_proxies, M), dtype=np.complex64)
    zk_proxy = np.empty((N, n_proxies, K, M), dtype=np.complex64)

    for i, cpi in enumerate(valid_cpis):
        p0 = int(cpi * M)
        c0 = int(rng.choice(valid_c))
        z_cut[i] = iq_2d[p0:p0 + M, c0]
        zk_cut[i] = iq_2d[p0:p0 + M, c0 + offs].T

        far = valid_c[np.abs(valid_c - c0) > margin]
        if len(far) < n_proxies:
            far = valid_c[np.abs(valid_c - c0) >= guard]
        c_ps = rng.choice(far, size=n_proxies, replace=False)
        for j, cp in enumerate(c_ps):
            z_proxy[i, j] = iq_2d[p0:p0 + M, cp]
            zk_proxy[i, j] = iq_2d[p0:p0 + M, cp + offs].T

    y = np.zeros(N, dtype=np.float32)
    if inject_h1_frac > 0.0:
        n_h1 = int(round(N * inject_h1_frac))
        if n_h1 > 0:
            h1_idx = rng.choice(N, size=n_h1, replace=False)
            mean_pwr = float(np.mean(iq_2d.real.astype(np.float64) ** 2 + iq_2d.imag.astype(np.float64) ** 2))
            tgt_amp = math.sqrt((10.0 ** (scr_db / 10.0)) * max(mean_pwr, 1e-24))
            m_idx = np.arange(M, dtype=np.float32)[None, :]
            fd = rng.uniform(-0.5, 0.5, size=(n_h1, 1)).astype(np.float32)
            g = (rng.normal(0.0, 1.0, size=(n_h1, 1)) + 1j * rng.normal(0.0, 1.0, size=(n_h1, 1))) / math.sqrt(2.0)
            steer = np.exp(1j * 2.0 * math.pi * fd * m_idx)
            z_cut[h1_idx] = (z_cut[h1_idx] + tgt_amp * g * steer).astype(np.complex64)
            y[h1_idx] = 1.0

    return z_cut, zk_cut, z_proxy, zk_proxy, y


def load_netrad_segment(
    next_root: str,
    trial_key: str,
    M: int = 16,
    K: int = 8,
    guard: int = 2,
    n_proxies: int = 4,
    max_cpis: int = 4000,
    stride_cpi: int = 1,
    scr_db: float = 3.0,
    inject_h1_frac: float = 0.0,
    seed: int = 42,
):
    fname = NETRAD_NPZ_FILES[trial_key]
    path = os.path.join(next_root, "data", "netrad", "clutter_npz", fname)
    d = np.load(path, allow_pickle=False)
    iq = d["iq"]
    wmask = d["wifi_mask"] if "wifi_mask" in d.files else None
    return build_2d_clutter_chronological_segment(
        iq, wifi_mask=wmask, M=M, K=K, guard=guard, n_proxies=n_proxies,
        max_cpis=max_cpis, stride_cpi=stride_cpi,
        scr_db=scr_db, inject_h1_frac=inject_h1_frac, seed=seed,
    )


def load_mslotd_segment(
    next_root: str,
    M: int = 16,
    K: int = 8,
    guard: int = 2,
    n_proxies: int = 4,
    max_cpis: int = 1024,
    stride_cpi: int = 1,
    scr_db: float = 3.0,
    inject_h1_frac: float = 0.0,
    seed: int = 42,
):
    path_4f = os.path.join(next_root, "data", "mslotd", "clutter_npz", "mslotd_f0to3_ch0_clutter.npz")
    path_1f = os.path.join(next_root, "data", "mslotd", "clutter_npz", "mslotd_f0_ch0_clutter.npz")
    path = path_4f if os.path.isfile(path_4f) else path_1f
    d = np.load(path, allow_pickle=False)
    iq = d["iq"]
    return build_2d_clutter_chronological_segment(
        iq, wifi_mask=None, M=M, K=K, guard=guard, n_proxies=n_proxies,
        max_cpis=max_cpis, stride_cpi=stride_cpi,
        scr_db=scr_db, inject_h1_frac=inject_h1_frac, seed=seed,
    )


def load_sdrdsp_segment(
    next_root: str,
    trial_key: str,
    M: int = 16,
    K: int = 8,
    guard: int = 2,
    n_proxies: int = 4,
    max_cpis: int = 4000,
    stride_cpi: int = 1,
    target_mode: str = "h0",
    scr_db: float = 6.0,
    inject_h1_frac: float = 0.0,
    seed: int = 42,
):
    """Load SDRDSP 2022 Sea State 4-5 clutter (target_mode='h0') or real floating buoy ('h1_persistent')."""
    fname = SDRDSP_NPZ_FILES[trial_key]
    path = os.path.join(next_root, "data", "sdrdsp", "clutter_npz", fname)
    d = np.load(path, allow_pickle=False)
    iq_c = d["iq"]
    if target_mode == "h0":
        return build_2d_clutter_chronological_segment(
            iq_c, wifi_mask=None, M=M, K=K, guard=guard, n_proxies=n_proxies,
            max_cpis=max_cpis, stride_cpi=stride_cpi,
            scr_db=scr_db, inject_h1_frac=inject_h1_frac, seed=seed,
        )
    if target_mode != "h1_persistent":
        raise ValueError(f"Unsupported SDRDSP target_mode: {target_mode}")

    iq_t = d["iq_target"]
    tc = int(d["target_col"])
    offs = _symmetric_stencil(K=K, guard=guard)
    margin = int(np.max(np.abs(offs)))
    assert 0 <= tc - margin and tc + margin < iq_t.shape[1], f"Buoy patch too narrow for margin={margin}"
    valid_c = np.arange(margin, iq_c.shape[1] - margin, dtype=np.int64)
    assert len(valid_c) >= n_proxies

    n_avail = iq_t.shape[0] // (M * stride_cpi)
    N = min(int(max_cpis), n_avail)
    assert N > 0, "No buoy CPIs available!"

    rng = np.random.default_rng(seed)
    z_cut = np.empty((N, M), dtype=np.complex64)
    zk_cut = np.empty((N, K, M), dtype=np.complex64)
    z_proxy = np.empty((N, n_proxies, M), dtype=np.complex64)
    zk_proxy = np.empty((N, n_proxies, K, M), dtype=np.complex64)

    for i in range(N):
        p0 = i * stride_cpi * M
        z_cut[i] = iq_t[p0:p0 + M, tc]
        zk_cut[i] = iq_t[p0:p0 + M, tc + offs].T
        c_ps = rng.choice(valid_c, size=n_proxies, replace=False)
        for j, cp in enumerate(c_ps):
            z_proxy[i, j] = iq_c[p0:p0 + M, cp]
            zk_proxy[i, j] = iq_c[p0:p0 + M, cp + offs].T

    return z_cut, zk_cut, z_proxy, zk_proxy, np.ones(N, dtype=np.float32)


def load_mtdsp_chronological_segments(
    next_root: str,
    radar_root: str,
    pair_labels,
    frames_per_pair: int = 25,
    M: int = 16,
    K: int = 8,
    guard: int = 2,
    n_proxies: int = 4,
    h0_per_frame: int = 30,
    include_h1: bool = True,
    seed: int = 42,
):
    """Congruent Guard-Matched chronological MTDSP IQ stream (requires RADAR_ROOT with splits/)."""
    code_dir = os.path.join(radar_root, "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    os.environ.setdefault("RADAR_CACHE_MMAP", "1")
    import protocol as P  # noqa: E402

    fp_info = json.load(open(os.path.join(radar_root, "splits", "data_fingerprint.json"), encoding="utf-8"))
    pair_groups = {}
    for gname, gmeta in fp_info["groups"].items():
        pair_groups.setdefault(gmeta["pair"], {})[gmeta["pol"]] = gname

    offs = _symmetric_stencil(K=K, guard=guard)
    margin = int(np.max(np.abs(offs)))
    rng = np.random.default_rng(seed)
    mtdsp_dir = os.path.join(next_root, "data", "mtdsp")
    segments = []

    with P.truth_center_ctx("box"):
        for pair in pair_labels:
            gv = pair_groups[pair]["VV"]
            dv = os.path.join(mtdsp_dir, gv)
            if not os.path.isdir(dv):
                continue
            av, datav, segsv = P.load_group(dv)
            blocks = P.truth_blocks(dv, segsv, av)
            by_f = {}
            for b in blocks:
                by_f.setdefault(b["frame"], []).append(b)
            n_fr = len(segsv)
            fids = np.linspace(1, n_fr, min(frames_per_pair, n_fr), dtype=int)

            z0_l, zk_l, zp_l, zkp_l, y_l = [], [], [], [], []
            for fid in fids:
                sv, ev = segsv[fid - 1]
                L = min(ev - sv, len(datav) - sv)
                if L < M + 4:
                    continue
                zv = datav[sv:sv + L]
                W = zv.shape[1]
                bl_local = []
                for b in by_f.get(fid, ()):
                    ps = b["pulses"] - sv
                    ps = ps[(ps >= 0) & (ps < L)]
                    if ps.size >= 3:
                        bl_local.append(dict(b, pulses=ps))
                gm2, _ = P.guard_mask2(None, bl_local, (L, W))
                ampv = np.abs(zv).astype(np.float32)
                bgv = P.cf_mean(ampv, train=16, guard=4)["SO"]
                scrv = ampv / (bgv + 1e-6)
                bad_mask = gm2 | (scrv > 5.0)
                bad_mask[:, :25] = True
                bad_mask[:, -25:] = True

                def _clean_stencils(p0, col_exclude=None):
                    # Vectorized check of all valid center columns in [25 + margin, W - 25 - margin)
                    bm_row = bad_mask[p0:p0 + M].any(axis=0)  # (W,)
                    cols = np.arange(25 + margin, W - 25 - margin, dtype=np.int64)
                    ok = ~bm_row[cols]
                    for o in offs:
                        ok &= ~bm_row[cols + o]
                    if col_exclude is not None:
                        ok &= (np.abs(cols - col_exclude) > margin)
                    return cols[ok]

                added = 0
                tries = 0
                while added < h0_per_frame and tries < h0_per_frame * 6:
                    tries += 1
                    p0 = int(rng.integers(0, L - M + 1))
                    good = _clean_stencils(p0)
                    if len(good) < n_proxies + 1:
                        continue
                    pick = rng.choice(good, size=n_proxies + 1, replace=False)
                    c0 = pick[0]
                    cps = pick[1:]
                    z0_l.append(zv[p0:p0 + M, c0])
                    zk_l.append(zv[p0:p0 + M, c0 + offs].T)
                    zp_l.append(zv[p0:p0 + M, cps].T)  # (P, M)
                    zkp_l.append(np.stack([zv[p0:p0 + M, cp + offs].T for cp in cps], axis=0))
                    y_l.append(0.0)
                    added += 1

                if include_h1:
                    pwr = zv.real ** 2 + zv.imag ** 2
                    for b in bl_local:
                        ps = b["pulses"]
                        c0_b, c1_b = int(b["c0"]), int(b["c1"])
                        sub_p = pwr[ps, c0_b:c1_b]
                        if sub_p.size == 0:
                            continue
                        ir, ic = np.unravel_index(np.argmax(sub_p), sub_p.shape)
                        p_pk = int(ps[ir]); c_pk = c0_b + int(ic)
                        if c_pk < 25 + margin or c_pk >= W - 25 - margin:
                            continue
                        p0 = int(np.clip(p_pk - M // 2, 0, L - M))
                        bm_row = bad_mask[p0:p0 + M].any(axis=0)
                        if bm_row[c_pk + offs].any():
                            continue
                        good_p = _clean_stencils(p0, col_exclude=c_pk)
                        if len(good_p) < n_proxies:
                            continue
                        cps = rng.choice(good_p, size=n_proxies, replace=False)
                        z0_l.append(zv[p0:p0 + M, c_pk])
                        zk_l.append(zv[p0:p0 + M, c_pk + offs].T)
                        zp_l.append(zv[p0:p0 + M, cps].T)
                        zkp_l.append(np.stack([zv[p0:p0 + M, cp + offs].T for cp in cps], axis=0))
                        y_l.append(1.0)

            del datav, av
            if z0_l:
                segments.append({
                    "name": f"MTDSP:{pair}:VV",
                    "z_cut": np.stack(z0_l, axis=0).astype(np.complex64),
                    "zk_cut": np.stack(zk_l, axis=0).astype(np.complex64),
                    "z_proxy": np.stack(zp_l, axis=0).astype(np.complex64),
                    "zk_proxy": np.stack(zkp_l, axis=0).astype(np.complex64),
                    "y": np.array(y_l, dtype=np.float32),
                })
    return segments


def inject_reference_contamination_congruent(
    zk_cut: np.ndarray,
    z_proxy: np.ndarray,
    n_contam: int = 1,
    scr_db: float = 10.0,
    seed: int = 42,
):
    """Inject persistent +10 dB interfering ships into `n_contam` slots of zk_cut AND z_proxy."""
    if n_contam <= 0:
        return zk_cut.copy(), z_proxy.copy()
    rng = np.random.default_rng(seed)
    zk = zk_cut.copy()
    zp = z_proxy.copy()
    N, K, M = zk.shape
    P = zp.shape[1]
    assert n_contam < K - 1 and n_contam < P - 1
    mean_pwr = float(np.mean(zk.real.astype(np.float64) ** 2 + zk.imag.astype(np.float64) ** 2))
    amp = math.sqrt((10.0 ** (scr_db / 10.0)) * max(mean_pwr, 1e-24))
    m_idx = np.arange(M, dtype=np.float32)[None, :]
    for slot in range(n_contam):
        # Reference slot contamination
        fd1 = rng.uniform(-0.4, 0.4, size=(N, 1)).astype(np.float32)
        g1 = (rng.normal(0.0, 1.0, size=(N, 1)) + 1j * rng.normal(0.0, 1.0, size=(N, 1))) / math.sqrt(2.0)
        zk[:, slot, :] = (zk[:, slot, :] + amp * g1 * np.exp(1j * 2.0 * math.pi * fd1 * m_idx)).astype(np.complex64)
        # Neighbor proxy bin contamination (persistent target inside calibration neighborhood!)
        fd2 = rng.uniform(-0.4, 0.4, size=(N, 1)).astype(np.float32)
        g2 = (rng.normal(0.0, 1.0, size=(N, 1)) + 1j * rng.normal(0.0, 1.0, size=(N, 1))) / math.sqrt(2.0)
        zp[:, slot, :] = (zp[:, slot, :] + amp * g2 * np.exp(1j * 2.0 * math.pi * fd2 * m_idx)).astype(np.complex64)
    return zk, zp


def build_unified_congruent_stream(seg_specs):
    """Concatenate heterogeneous segment dicts into a single ordered non-stationary stream."""
    zc_l, zkc_l, zp_l, zkp_l, y_l, boundaries = [], [], [], [], [], []
    cursor = 0
    for seg in seg_specs:
        n = len(seg["y"])
        zc_l.append(seg["z_cut"])
        zkc_l.append(seg["zk_cut"])
        zp_l.append(seg["z_proxy"])
        zkp_l.append(seg["zk_proxy"])
        y_l.append(seg["y"])
        boundaries.append({"name": seg["name"], "start": cursor, "end": cursor + n, "n": n})
        cursor += n
    return (
        np.concatenate(zc_l, axis=0),
        np.concatenate(zkc_l, axis=0),
        np.concatenate(zp_l, axis=0),
        np.concatenate(zkp_l, axis=0),
        np.concatenate(y_l, axis=0),
        boundaries,
    )
