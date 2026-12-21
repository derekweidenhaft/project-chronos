# Project CHRONOS

**Predictive avionics architecture, human-sparing doctrine, distributed Quarterback/Swarm platform concept, and Phase 1 simulation benchmarks.**

Project CHRONOS explores linking low-latency, obscurant-tolerant sensing (WDM Quantum Ghost Imaging), stochastic future-state rollouts (Boltzmann-weighted MPPI / Ising sampling), and Volumetric Eulerian Magnification (VEM) to telegraph enemy maneuvers before full airframe rotation—shifting air combat from **pilot attrition** to **hardware disabling**.

This repository contains an **interactive 3D concept demo** and **two reproducible Python benchmarks** testing where stochastic and control-surface-cued prediction actually beat a baseline Extended Kalman Filter (EKF)—and where they don't.

---

## 1. Core Technical Architecture (3-Layer Stack)

- **Layer 1 — Input (WDM Quantum Ghost Imaging):** Integrates Wavelength-Division Multiplexing (WDM) with entangled photon pairs, targeting 10 ns exposure times (up to 100 Mfps) to bypass obscurants and deliver noise-resistant ground-truth telemetry.
- **Layer 2 — Processing (Thermodynamic Stochastic Modeling):** Uses Thermodynamic Sampling Units (TSUs; prototype target: Extropic XTR-0 + FPGA, modeled in software with `thrml`) to run **Ising-based MPPI** trajectory rollouts over a Boltzmann distribution, outputting a `t + 100 ms` probability landscape.
- **Layer 3 — Visualization (SplineGS & VEM):** Replaces dense voxel grids with **Spline-based Dynamic 3D Gaussian Splatting (SplineGS)** and applies **Volumetric Eulerian Magnification (VEM)** to amplify early control-surface micro-movements (ailerons, elevons, rudders). Inside the cockpit, passive EVM tracks pilot pulse/stress to dynamically throttle HUD clutter.

> **Latency accounting note:** The original concept dossier cites a `t − 42 ms` aspirational target. In this repo's verified model (`chronos_demo.html`), a `100 ms` horizon yields **`−97.4 ms` System Lead vs. Airframe** and **`+102.6 ms` Net Human + System Latency** (including the `200 ms` biological OODA loop)—still **`193.4 ms` faster** than a `+296.0 ms` classical baseline.

---

## 2. Human-Sparing Doctrine: "Surgical Disarmament"

Because pinpoint predictive locks replace large blast-fragmentation warheads meant to compensate for latency, CHRONOS is designed to shift engagements from **attrition of pilots** to **attrition of hardware**:

- **Hard-Coded Cockpit Exclusion Zone:** The enemy cockpit and ejection seat are modeled as an infinite-cost penalty sphere inside the Ising-MPPI optimizer.
- **Graduated Minimum Necessary Force (ROE):**
  - *Tier 1:* Soft-kill / electronic denial (High-Power Microwaves, dazzler lasers) to blind sensors or reboot flight computers.
  - *Tier 2:* Non-lethal kinetic disabling targeting structural nodes (exhaust nozzle, tail fin, wingtip).
  - *Tier 3:* Center-of-mass intercept—locked out unless imminent threats cannot be stopped by Tier 1/2, and requires explicit human authorization.
- **Pre-Ejection & Friendly Protection:** Automatic abort of secondary interceptors upon detecting canopy jettison or loss of control; passive EVM monitors friendly pilots for G-LOC/hypoxia.

---

## 3. Platform Architecture: "Quarterback Jet" & Drone Swarm

To solve single-view occlusion (where a solo fighter cannot see hidden rear control surfaces) while keeping the manned aviator central, CHRONOS uses a **hub-and-spoke multi-static array**:

- **The Quarterback (6th-Gen Twin-Engine Stealth Fighter):** Houses heavy power/cooling, main WDM-QGI emitter, core TSU compute stack, and the human pilot wearing the SplineGS visor.
- **Loyal Wingman Swarm (Distributed Bucket Detectors):** Lightweight, high-G drones act as offset receiver nodes linked via jam-resistant free-space optical (laser) datalinks—eliminating single-angle blind spots and adding real 3DGS depth.
- **Dual-CHRONOS Reciprocal Deterrent:** If both sides field predictive stacks, surprise collapses into a physics/energy stalemate where competitive advantage shifts to lower-noise quantum sensors, denser TSUs, power/cooling, and stochastic spoofing/entropy decoys.
- **Non-Combat Applications:** Hypersonic test-flight flutter prediction, clear-air turbulence/wind-shear visualization, air racing overlays, and zero-visibility search & rescue.

---

## 4. Repository Contents

| File | Description |
| :--- | :--- |
| `chronos_demo.html` | Self-contained Three.js interactive HUD (`v3.0`): live dual EKF vs. Surface-Cued overlays, Auto-Gate blend (α), `0.1°–4.0°` VEM angle-noise slider, dynamic `2σ` uncertainty cone, range Time-of-Flight slider (`0.5–20 mi`), and embedded benchmark tab. Open directly in any modern browser. |
| `chronos_infographic.html` | Interactive visual overview of the CHRONOS architecture, doctrine, and benchmark findings. Open directly in any modern browser. |
| `chronos_mppi_vs_ekf.py` | Iteration 1 benchmark comparing a 9-state Singer EKF against Blind Boltzmann MPPI (*K* = 192 rollouts) across four 850 mph maneuvers. |
| `chronos_surface_cued_benchmark.py` | Iteration 2 benchmark adding leading control-surface deflection cues (τ = 120 ms airframe lag; `±1.5°` nominal / `±8.0°` degraded noise). |
| `chronos_benchmark_results.png` | Iteration 1 RMS position error chart (`200 ms` horizon). |
| `chronos_surface_cued_results.png` |  Iteration 2 three-way RMS position error chart (`200 ms` horizon). |
| `chronos_real_pixel_test.py` | Rasterized-frame stress test: extracts control-surface angle from pixels only (sub-pixel edge centroiding + temporal filtering) across 36/18/8/4 px regimes with blur, flicker, JPEG and noise. Includes a `--video` mode for real RC-jet / flight-sim clips. |
| `chronos_real_pixel_results.png` | Angle-extraction error vs. the sub-0.4° spec across pixel regimes. |
| `Project_CHRONOS_README_Polished.pdf` | Formatted PDF version of this README with embedded chart. |

---

## 5. Key Verified Findings (850 mph, 200 ms Horizon)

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
2. **Control-surface cueing helps on agile reversals & uncertainty calibration:** On *Hypersonic Jink* (`200 ms`), adding the leading surface cue cuts Blind MPPI error from `6.96 ft → 5.80 ft` (**-16.7%**) and raises empirical `2σ` coverage from `14.6%` (EKF) → `57.2%` (Cued MPPI)—and from `37.1% → 94.8%` at `100 ms`. On *Cobra Pitch* (`200 ms`), it drops Blind MPPI from `5.59 ft → 5.01 ft` (**-10.4%**).
3. **Derived VEM precision requirement (`< 0.4°`):** Feeding unsmoothed `±1.5°` surface-angle noise into an 850 mph velocity vector injects ~3.2 ft of drift over `200 ms`, which is why EKF wins on calm flight. To beat EKF across all regimes, the pipeline needs either **sub-`0.4°` filtered angle estimation** or **maneuver-gated blending** (`Auto-Gate`, demonstrated in `chronos_demo.html`).


**Rasterized-frame extraction check:** Extracting elevon angle from rendered 240 fps frames (pixels only, 8 Hz filtered) meets the sub-0.4° spec only in the close-up clean regime (36 px surface: 0.08° RMS). Error grows to 2.19° at 18 px with blur+noise, 6.54° at 8 px far/compressed, and 7.70° at 4 px — so the cueing spec is effectively a resolution requirement (~36 px surface, or better extraction) until phase-based magnification or smarter filtering closes the gap. See `chronos_real_pixel_test.py`; camera footage validation is the next step.

*Single-threaded NumPy runtime (Iteration 1):* Singer EKF `~163–173 µs/eval` vs. vectorized Boltzmann MPPI `~701–740 µs/eval` (~4.3× slower in software).

---

## 6. Quick Start

```bash
pip install numpy matplotlib
python3 chronos_mppi_vs_ekf.py
python3 chronos_surface_cued_benchmark.py
```

For the interactive 3D HUD, open `chronos_demo.html` in any browser—no build step or server required.

---

## 7. Current Status, TRL & Zero-Hardware Roadmap

| Subsystem | Est. TRL | Primary Bottleneck |
| :--- | :---: | :--- |
| WDM-QGI (air-to-air) | 2–3 | Daylight solar noise, photon flux, atmospheric turbulence |
| TSU / Ising hardware | 2–3 | Non-flight-qualified SWaP-C |
| Single-view 3DGS | 3–4 | Occlusion / single-platform parallax (mitigated by Swarm) |
| Facial-EVM HMI | 5–6 | Cockpit vibration & lighting changes |

*Note:* This is an independent simulation and architecture study—not flight hardware. Prototyped with AI-assisted coding tools to test hypotheses rapidly and surface real failure modes early.

### Next Milestones (Open to Collaborators)
- [ ] **Real-pixel test:** Extract leading control-surface angles from high-frame-rate EO video (RC jet, quadcopter, or flight-sim replay) and benchmark `200 ms` prediction error vs. a plain tracker.
- [ ] **Cockpit Exclusion Zone sim:** Add the infinite-cost penalty sphere and non-lethal structural-node targeting into the Python MPPI optimizer.
- [ ] **Sub-`0.4°` angle filtering:** Test temporal bandpass / optical-flow filtering to push angular noise below the steady-flight crossover threshold.
- [ ] **Multi-node geometry:** Extend the simulator with 2–3 offset wingman viewpoints to quantify occlusion reduction.
