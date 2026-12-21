# Project CHRONOS

**Predictive avionics concept & Phase 1 simulation benchmarks for cutting perceptual lag in agile air-to-air tracking.**

Project CHRONOS explores linking low-latency, obscurant-tolerant sensing (WDM Quantum Ghost Imaging), stochastic future-state rollouts (Boltzmann-weighted MPPI / Ising sampling), and Volumetric Eulerian Magnification (VEM) to telegraph target maneuvers before full airframe rotation.

This repo contains an **interactive 3D concept demo** and **two reproducible Python benchmarks** testing where stochastic and control-surface-cued prediction actually beat a baseline Extended Kalman Filter (EKF)—and where they don't.

---

## Why This Repo Exists

Most speculative aerospace decks stop at concept art. This repo pairs the concept with **falsifiable math**:

- Separates **System Lead vs. Airframe** (`-97.4 ms` at a `100 ms` horizon) from **Net Human + System Latency** (`+102.6 ms`, still `193.4 ms` faster than a `+296.0 ms` classical baseline).
- Benchmarks **Singer EKF**, **Blind Boltzmann MPPI (jerk)**, and **Surface-Cued Boltzmann MPPI (VEM prior)** on 850 mph maneuvering profiles at `50 ms`, `100 ms`, and `200 ms` horizons.
- Explicitly documents failure modes (sensor lag dominance and surface-angle drift above `0.4°`).

---

## Repository Contents

| File | Description |
| :--- | :--- |
| `chronos_demo.html` | Self-contained Three.js interactive HUD (`v3.0`): live dual EKF vs. Surface-Cued overlays, Auto-Gate blend (`α`), `0.1°–4.0°` VEM angle-noise slider, dynamic `2σ` uncertainty cone, range Time-of-Flight slider (`0.5–20 mi`), and embedded benchmark tab. Open directly in any modern browser. |
| `chronos_mppi_vs_ekf.py` | Iteration 1 benchmark comparing a 9-state Singer EKF against Blind Boltzmann MPPI (`K = 192` rollouts) across four 850 mph maneuvers. |
| `chronos_surface_cued_benchmark.py` | Iteration 2 benchmark adding leading control-surface deflection cues (`tau = 120 ms` airframe lag, `±1.5°` nominal / `±8.0°` degraded noise). |
| `chronos_benchmark_results.png` | Iteration 1 RMS position error chart (`200 ms` horizon). |
| `chronos_surface_cued_results.png` | Iteration 2 3-way RMS position error chart (`200 ms` horizon). |

---

## Key Verified Findings (850 mph, 200 ms Horizon)

![Iteration 2 Benchmark Chart](chronos_surface_cued_results.png)

### Nominal / Low-Lag Sensor (`±1.5°` Surface Noise, `0 ms` Lag)

| Maneuver | Singer EKF | Blind MPPI (Jerk) | Surface-Cued MPPI (VEM) | 2σ Coverage (EKF / Cued) |
| :--- | :---: | :---: | :---: | :---: |
| Linear Intercept | **0.82 ft** | 0.84 ft | 3.57 ft | 100.0% / 84.7% |
| High-G Break | **1.00 ft** | 1.05 ft | 3.28 ft | 98.1% / 84.1% |
| Hypersonic Jink | **5.12 ft** | 6.96 ft | 5.80 ft | 14.6% / **57.2%** |
| Cobra Pitch | **3.31 ft** | 5.59 ft | 5.01 ft | 74.3% / 73.5% |

### Degraded EO/Radar (`30 ms` Lag in Obscurant, `±8.0°` Surface Noise)

All three predictors collapse to **34.1–41.5 ft RMS error** and **0.0% 2σ coverage** across every maneuver.

### Takeaways
1. **Sensor lag dominates the error budget:** At 850 mph (~1,247 ft/s), `30 ms` of input lag produces ~35–41 ft of irreducible error regardless of whether you run an EKF or MPPI.
2. **Control-surface cueing helps on agile reversals & uncertainty calibration:** On `Hypersonic Jink` (`200 ms`), adding the leading surface cue cuts Blind MPPI error from **6.96 ft → 5.80 ft (-16.7%)** and raises empirical `2σ` coverage from **14.6% (EKF) → 57.2% (Cued MPPI)** (and **37.1% → 94.8%** at `100 ms`). On `Cobra Pitch` (`200 ms`), it drops Blind MPPI from **5.59 ft → 5.01 ft (-10.4%)**.
3. **Derived VEM precision requirement (`< 0.4°`):** Feeding unsmoothed `±1.5°` surface-angle noise into an 850 mph velocity vector injects ~3.2 ft of drift over `200 ms`, which is why EKF wins on calm flight. To beat EKF across *all* regimes, the pipeline needs either **sub-`0.4°` filtered angle estimation** or **maneuver-gated blending** (`Auto-Gate`, demonstrated in `chronos_demo.html`).

*Single-threaded NumPy runtime (Iteration 1):* Singer EKF `~163–173 µs/eval` vs. vectorized Boltzmann MPPI `~701–740 µs/eval` (~4.3× slower in software).

---

## Quick Start

```bash
pip install numpy matplotlib
python3 chronos_mppi_vs_ekf.py
python3 chronos_surface_cued_benchmark.py
```

For the interactive 3D HUD, open `chronos_demo.html` in any browser—no build step or server required.

---

## Current Status & TRL Assessment

| Subsystem | Est. TRL | Primary Bottleneck |
| :--- | :---: | :--- |
| WDM-QGI (air-to-air) | 2–3 | Daylight solar noise, photon flux, atmospheric turbulence |
| TSU / Ising hardware | 2–3 | Non-flight-qualified SWaP-C |
| Single-view 3DGS | 3–4 | Occlusion / single-platform parallax |
| Facial-EVM HMI | 5–6 | Cockpit vibration & lighting changes |

*Note:* This is an independent simulation and architecture study—not flight hardware.

---

## Next Milestones (Open to Collaborators)

- [ ] **Real-pixel test:** Extract leading control-surface angles from high-frame-rate EO video (RC jet, quadcopter, or flight-sim replay) and benchmark `200 ms` prediction error vs. a plain tracker.
- [ ] **Sub-`0.4°` angle filtering:** Test temporal bandpass / optical-flow filtering to push angular noise below the steady-flight crossover threshold.
- [ ] **6-DOF fidelity:** Replace the simplified attitude-lag generator with a full aerodynamic coefficient model and wind/turbulence disturbances.

If you work in EO/IR tracking, stochastic/Ising compute, or counter-UAS perception and want to test one slice of this, open an issue or reach out.
