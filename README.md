# NP-Conformal-POT: Unlabeled Null-Proxy Conformal Extreme-Value Calibration for Sea-Clutter Radar Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-green.svg)](requirements.txt)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](requirements.txt)
[![IEEE SPL](https://img.shields.io/badge/IEEE-SPL-navy.svg)](#citation)

Official open-science implementation and reproducible verification suite accompanying the *IEEE Signal Processing Letters* (IEEE SPL) manuscript:

> **NP-Conformal-POT: Unlabeled Null-Proxy Conformal Extreme-Value Calibration for Sea-Clutter Radar Detection**  
> **Zehao Chen** (Sole and Corresponding Author, ORCID: [`0009-0008-7008-5173`](https://orcid.org/0009-0008-7008-5173), `chenzehao316@gmail.com`)  
> School of Information and Control Engineering, Liaoning Petrochemical University, Fushun 113001, China

---

## Architecture Overview

![NP-Conformal-POT Architecture](assets/fig1_spl_framework.png)

**NP-Conformal-POT** resolves three coupled failure modes in online sea-clutter CFAR calibration through a single strictly causal, detector-agnostic wrapper:

1. **Guard-Matched Spatial Null Proxies (`src/detectors.py`, Theorem 1)**: Evaluates the same detector over identical reference stencil geometry ($K=8, G=2, M_{\mathrm{st}}=5$) strictly outside the cell-under-test (CUT) exclusion band ($|c'_j - c_0| > M_{\mathrm{st}}$), achieving exact 1D $H_0$ marginal congruence while eliminating unlabeled closed-loop target self-suppression.
2. **Dense-Anchor Conformal POT (`src/conformal_pot.py`, Proposition 2)**: Tracks a dense $5\%$ quantile anchor ($\beta=0.05$) via Adaptive Conformal Inference (ACI) and extrapolates to extreme false-alarm rates ($P_{\mathrm{fa}} \in [10^{-5}, 10^{-3}]$) through monotone domain-matched links ($\psi_{\log}$ / $\psi_{\mathrm{id}}$) and second-order Jensen-bias-corrected weighted PWM-GPD estimation ($c_J = 0.80, n_0 = 10$).
3. **Decoupled Fixed-Anchor *e*-Detector (`src/conformal_pot.py`, Theorem 3)**: Monitors two fixed empirical quantiles ($\beta=0.05, \beta_-=0.30$) with a $B=8$-block two-sided Shiryaev--Roberts recursion ($A=1200$, $10{,}000/(BA) = 1.04$ i.i.d. null reset bound), recovering cross-radar AMF regime jumps in **35 CPIs** with **$0.273\text{ ms/CPI}$** single-core sector latency ($r=2$).

![Non-Stationary Tracking and Target Immunity](assets/fig2_spl_tracking_and_targets.png)

---

## Verified Benchmark Highlights

Evaluated across **412,432 deduplicated unique $H_0$ CPIs** (per-suite totals: P1 `381.3k` + E8 `376.4k` + E1 `343.7k` + P2 `103.6k`) spanning **IPIX (1993)**, **NetRAD (2011)**, **SDRDSP (2022)**, and **MTDSP (2025)** across **6 classical $C^\ast$-invariant detectors** and **4 zero-leakage OOD neural models** using single-source synchronized frozen checkpoints ([`weights/ood_cnn_weights_rtx3060.pt`](weights/ood_cnn_weights_rtx3060.pt)):

### 1. Stationary Tail Starvation (P1), Long-Horizon Drift (E8), and Simultaneous Detection (E1)

| Detector | P1 ($W{=}200, L{=}1_{\mathrm{rand}}, 10^{-5}$) EmpQ / **Ours** / RM$^\dagger$ / PID$^\dagger$ | E8 ($10^{-4}$, 95% CI) Static / **Ours** / RM$^\dagger$ / PID$^\dagger$ | E1 Sim. ($10^{-3}$) **Ours** vs. ($\mathrm{Static}_{\mathrm{iso}}$ / RM$^\dagger$ / PID$^\dagger$) |
| :--- | :---: | :---: | :---: |
| CA-CFAR | `588.5x` / **`48.00x`** / `24.92x` / `32.78x` | `28.1x` / **`1.97x [1.5, 2.4]`** / `1.01x` / `1.09x` | **`10.5%`** (vs. `4.1%` / `8.7%` / `9.3%`) |
| OS-CFAR | `603.2x` / **`42.49x`** / `26.49x` / `29.90x` | `7.9x` / **`1.54x [1.2, 1.9]`** / `0.82x` / `0.96x` | **`7.6%`** (vs. `0.8%` / `6.9%` / `6.7%`) |
| AMF | `566.8x` / **`40.13x`** / `14.69x` / `22.56x` | `1722.8x` / **`2.02x [1.5, 2.5]`** / `0.96x` / `0.82x` | **`25.3%`** (`+17.2 pp` vs. `8.1%`, vs. `20.8%` / `23.1%`) |
| ANMF | `529.0x` / **`27.54x`** / `4.72x` / `13.11x` | `16.5x` / **`0.93x [0.7, 1.2]`** / `0.43x` / `0.74x` | **`15.2%`** (vs. `14.2%` / `16.2%` / `15.2%`) |
| Tyler-ANMF | `524.5x` / **`31.21x`** / `6.03x` / `12.06x` | `17.4x` / **`1.22x [0.9, 1.6]`** / `0.48x` / `0.74x` | **`15.5%`** (vs. `14.6%` / `14.4%` / `15.1%`) |
| VI-CFAR | `574.9x` / **`52.19x`** / `28.59x` / `30.95x` | `21.3x` / **`1.91x [1.5, 2.4]`** / `0.93x` / `1.17x` | **`9.7%`** (vs. `2.7%` / `9.2%` / `9.5%`) |

*($^\dagger\mathrm{RM}^\dagger / \mathrm{PID}^\dagger$ are windowless controllers ignoring $W$, augmented with our proxies and $\psi_{\log}$, and freezing warmup scale $\hat{s}_0=\max(\mathrm{IQR},\mathrm{std},10^{-3})$ at initialization. Under the true `W=200` budget [`first_200`, 10k CPIs], **Ours** leads `RM+log` / `PID+log` 6/6 at `10^-5` [`50-70x` vs. `100-410x`] and 6/6 at `10^-4` [`7-10x` vs. `11-42x`]; at `10^-4/1000c` [50k CPIs] **Ours** leads 5/6 [`ANMF 4.40x` vs. `RM 4.20x`]. Removing $\psi_{\log}$ (`raw`) inflates AMF drift to `151.9x` on P1 `10^-5` and `75.7-85.4x` on Stream B `10^-4` [Stream B `10^-3` median lag `3377-3500c`, max `4000c`], and removing proxies collapses both to `0.0-5.7%` $P_d$ on IPIX `#311`.)*

### 2. Non-Stationary Cross-Radar Calibration ($P_{\mathrm{fa}} = 10^{-3}$ & `10^-4`, Single-Source OOD Checkpoints)

| Detector | Stream B Static | Stream B RM$^\dagger$ | Stream B PID$^\dagger$ | Stream B **Ours** | Stream C / C_OOD\* $10^{-3}$ **Ours ($\Delta P_d$)** | Stream C / C_OOD\* $10^{-4}$ RM$^\dagger$ / PID$^\dagger$ / **Ours** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| AMF | `571.13x` | `1.08x (128c)` | `0.99x (301c)` | **`1.14x (35c)`** | **`1.02x (+5.2pp)`** | `1.07x` / `1.07x` / **`1.61x`** |
| VI-CFAR | `30.62x` | `0.95x (120c)` | `0.90x (137c)` | **`0.75x (57c)`** | **`0.70x (+3.5pp)`** | `0.00x` / `0.00x` / **`0.54x`** |
| `StaticIQCNN*` (OOD) | `0.04x` | `0.54x (2090c)` | `1.03x (2090c)` | **`0.97x (463c)`** | **`1.55x (+6.7pp)`** | `269.69x` / `233.23x` / **`3.75x`** |
| `ConcatCNN*` (OOD) | `1.98x` | `0.80x (237c)` | `0.97x (204c)` | **`1.27x (186c)`** | **`1.34x (+13.8pp)`** | `33.78x` / `30.03x` / **`4.83x`** |
| `NormConcatCNN*` (OOD) | `2.97x` | `0.95x (1400c)` | `0.93x (1400c)` | **`1.89x (333c)`** | **`1.39x (+12.2pp)`** | `5.36x` / `5.90x` / **`1.61x`** |
| `WVD-ADN*` (Qu *et al.*, 2023) | `0.88x` | `1.16x (846c)` | `1.27x (552c)` | **`1.74x (302c)`** | **`1.23x (+7.6pp)`** | `0.54x` / `0.00x` / **`1.61x`** |

*(Note: **Bold** marks the proposed method rather than claiming row-minimum on every metric; `WVD-ADN` $C^\ast$ invariance holds to max abs `<1e-6` [trained checkpoint max rel `3.8e-7`; seeded random-init rel `<5e-4` near zero logits]; full 18-table breakdowns including `CA-CFAR`, `OS-CFAR`, `ANMF`, `Tyler-ANMF`, synchronized `Stream A/B/C_OOD` results, 9 persistent IPIX targets, intermittent occupancy $\pi_1\in[0.05,1]$, multi-interferer & disentangled second-target stress tests, gain sweeps, spatial clutter-edge boundaries, and windowless `RM`/`Conformal PID` ablations [`raw` vs. `+log`, CUT feedback, `W=200` fair-horizon audit, and E1/OOD `10^-4` suppression and drift diagnostics] appear in Supplementary Material Tables S-I to S-XVIII.)*

---

## Repository Structure

```text
np-conformal-pot/
├── assets/
│   ├── fig1_spl_framework.png             # Congruent null-proxy & decoupled e-detector diagram
│   └── fig2_spl_tracking_and_targets.png  # Stream B AMF recovery & Exp P3a target immunity
├── manifests/
│   └── datasets_manifest.json             # 4-dataset inventory, OOD splits, and default config
├── weights/
│   └── ood_cnn_weights_rtx3060.pt         # Synchronized frozen OOD CNN weights (4 architectures)
├── src/
│   ├── __init__.py                        # Public package exports
│   ├── conformal_pot.py                   # NP-Conformal-POT calibrator, PWM-GPD & baselines
│   ├── detectors.py                       # 6 classical C*-invariant statistics + 4 neural models
│   └── data_streams.py                    # Guard-matched radar CPI stream builders
├── scripts/
│   ├── verify_theorems.py                 # Theorem 1, Prop. 2, Theorem 3, C* & runtime checks
│   └── run_demo_calibration.py            # Offline synthetic jump + CUT-target self-suppression demo
├── tests/
│   └── test_core_modules.py               # Automated offline pytest verification suite
├── requirements.txt
└── LICENSE
```

---

## Quickstart & Offline Verification

All theoretical invariant checks, frozen-weight OOD forward passes, and synthetic radar demos run completely offline without external datasets:

```bash
git clone https://github.com/mrchen-nb/np-conformal-pot.git
cd np-conformal-pot
pip install -r requirements.txt

# 1. Run automated unit, causality, invariance, and frozen-checkpoint tests
pytest -v

# 2. Verify Theorem 1, Proposition 2, Theorem 3, C* invariance, and single-sort CPU runtime
python scripts/verify_theorems.py

# 3. Run synthetic heavy-tailed jump + persistent CUT target immunity demo
python scripts/run_demo_calibration.py
```

### Public Radar Datasets & Scope

This standalone open-source release contains all core calibration/detection modules, offline theorem verification (`scripts/verify_theorems.py`), frozen OOD neural checkpoints, and synthetic radar demos (`scripts/run_demo_calibration.py`). Full multi-dataset benchmark/ablation drivers (such as internal `run_spl_step_ctrl_ablation.py` runners) require external radar recordings and experiment-suite harnesses not bundled here.

Raw radar recordings are **not redistributed** here. See [`manifests/datasets_manifest.json`](manifests/datasets_manifest.json) for dataset metadata and OOD split definitions, and obtain the four public datasets from their official releases (place under `./data/` or set `NP_CONFORMAL_DATA_ROOT`):

- **IPIX (1993)**: S. Haykin *et al.*, *Proc. IEEE*, vol. 90, no. 5, pp. 860–881, May 2002.
- **NetRAD (2011)**: M. Ritchie *et al.*, *IEEE Trans. Geosci. Remote Sens.*, vol. 54, no. 9, pp. 5533–5543, Sep. 2016.
- **SDRDSP (2022)**: N. Liu *et al.*, *J. Radars*, vol. 8, no. 5, pp. 656–667, Oct. 2019.
- **MTDSP (2025)**: N. Liu *et al.*, *J. Radars*, vol. 14, no. 3, pp. 754–780, Jun. 2025.

---

## Citation

```bibtex
@article{chen2026npconformalpot,
  author  = {Chen, Zehao},
  title   = {{NP-Conformal-POT}: Unlabeled Null-Proxy Conformal Extreme-Value Calibration for Sea-Clutter Radar Detection},
  journal = {IEEE Signal Processing Letters},
  year    = {2026},
  url     = {https://github.com/mrchen-nb/np-conformal-pot}
}
```
