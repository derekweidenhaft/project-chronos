# Project CHRONOS

**Predictive avionics architecture, human-sparing doctrine, distributed Quarterback/Swarm platform concept, and Phase 1 simulation benchmarks.**

Project CHRONOS explores linking low-latency, obscurant-tolerant sensing (WDM Quantum Ghost Imaging), stochastic future-state rollouts (Boltzmann-weighted MPPI / Ising sampling), and Volumetric Eulerian Magnification (VEM) to telegraph enemy maneuvers before full airframe rotation—shifting air combat from **pilot attrition** to **hardware disabling**.

This repository contains an **interactive 3D concept demo** and **two reproducible Python benchmarks** testing where stochastic and control-surface-cued prediction actually beat a baseline Extended Kalman Filter (EKF)—and where they don't.

---

## Start here — Ground Tier update (Dec 26, 2026)

The newest work in this repo is the **Ground Tier**: a ground-station / beacon-drone version of CHRONOS that can be built and tested with existing cameras and compute, ahead of the airborne concept below.

**Read first:** [`CHRONOS_GROUND_TIER_RESEARCH_BRIEF.md`](CHRONOS_GROUND_TIER_RESEARCH_BRIEF.md) — it consolidates the verified latency accounting, benchmark math, and real-pixel findings, and frames the feasible ground-based pivot.

What the numbers so far actually show:

- **Sensor lag dominates.** At 850 mph, 30 ms of input lag produces ~35–41 ft of irreducible error at a 200 ms horizon, whether the predictor is an EKF or MPPI. Cutting lag matters more than the choice of predictor.
- **Surface cueing helps where it should.** On the Hypersonic Jink maneuver, adding a leading control-surface cue cut Blind MPPI error from 6.96 ft to 5.80 ft and raised 2σ coverage from 14.6% (EKF) to 57.2%.
- **The precision bar is derived, not assumed.** Beating the EKF in calm flight too requires either sub-0.4° filtered angle estimation or maneuver-gated blending. On real F-16 footage, 36 px extraction came in at 0.455° — borderline against that bar, not yet under it.

The airborne architecture, doctrine, and platform sections below are the longer-horizon concept this ground work is meant to de-risk. This is an independent simulation and architecture study, not flight hardware.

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
| `chronos_mppi_vs_ekf.py` | Iteration 1 benchmark comparing a 9-state Singer EKF against Blind Boltzmann MPPI (*K* = 192 rollouts) across four 850 mph maneuvers. |
| `chronos_surface_cued_benchmark.py` | Iteration 2 benchmark adding leading control-surface deflection cues (τ = 120 ms airframe lag; `±1.5°` nominal / `±8.0°` degraded noise). |
| `chronos_benchmark_results.png` | Iteration 1 RMS position error chart (`200 ms` horizon). |
| `chronos_surface_cued_results.png` | Iteration 2 three-way RMS position error chart (`200 ms` horizon). |
| `Project_CHRONOS_README_Polished.pdf` | Formatted PDF version of this README with embedded chart. |
| `chronos_f16_tracker_demo.mp4` | 6-second overlay video of the F-16 axis tracker: native 1080p vs. 36 px filtered angle, live delta error, and PASS / AUTO-GATE state against the 0.4° threshold. |
| `chronos_ghost_demo.mp4` | GHOST v2 overlay on real F-16 footage: heading-locked, pan-compensated t+200 ms predicted silhouette ("ghost") ahead of the live jet, with surface-cue marker, nose-axis/turn-rate readout, and camera-pan rejection state. |
| `CHRONOS_GROUND_TIER_RESEARCH_BRIEF.md` | Ground Tier research baseline: consolidates verified latency accounting, benchmark math, and real-pixel findings, and frames the feasible ground-station/beacon-drone pivot ahead of the airborne concept. |
| `chronos_predictive_ghost_overlay.py` / `chronos_predictive_ghost_v2.py` | GHOST predictive overlay renderers (v1/v2): heading-locked t+200 ms predicted silhouette, surface-cue marker, and camera-pan compensation on real footage. |
| `render_fighter_overlay_video.py` / `render_f22_cockpit_overlay.py` | Overlay video renderers for the F-16 tracker demo and F-22 cockpit view. |
| `chronos_cloud_obscuration_overlay.py` | Cloud/obscuration overlay renderer for degraded-visibility tracking tests. |
| `MUSE_HANDOFF_REAL_PIXEL_TEST.md` | Real-pixel test handoff notes: verified numbers, caveats, and follow-up material. |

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
- [x] **Real-pixel test:** Tested sub-pixel angle extraction across synthetic `240 fps` wing frames, a real DJI Mavic 3 Enterprise (`1080p @ 30 fps`), and a real F-16 clear-sky maneuver (`1080p @ 29.97 fps`). See Section 8 below.
- [ ] **Cockpit Exclusion Zone sim:** Add the infinite-cost penalty sphere and non-lethal structural-node targeting into the Python MPPI optimizer.
- [ ] **Sub-`0.4°` angle filtering:** Test temporal bandpass / optical-flow filtering to push angular noise below the steady-flight crossover threshold.
- [ ] **Multi-node geometry:** Extend the simulator with 2–3 offset wingman viewpoints to quantify occlusion reduction.

---

## 8. Real-Pixel Validation Results (Synthetic + Real Footage)

To test the `< 0.4°` visual angle-precision requirement from Iteration 2 against actual pixels, we ran three experiments (`chronos_real_pixel_test.py`, `run_real_drone_test.py`, `run_real_fighter_test.py`):

| Test Clip / Regime | Target Size | HF Jitter (>4 Hz) | Filtered RMS Error | P95 Error | `≤ 0.4°`? |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Synthetic Wing — Clean (`240 fps`, Q98) | 36 px | — | 0.078° | 0.172° | PASS |
| Synthetic Wing — Blur+Noise (`240 fps`, Q75) | 18 px | — | 2.188° | 4.278° | FAIL |
| Synthetic Wing — Far (`240 fps`, Q35) | 8 px | — | 6.537° | 12.305° | FAIL |
| Synthetic Wing — Tiny (`240 fps`, Q25) | 4 px | — | 7.697° | 15.289° | FAIL |
| Real Drone (Mavic 3 E) — Native `1080p` | ~420 px arm | 0.307° | ref | ref | PASS |
| Real Drone (Mavic 3 E) — Downsampled | 36 px arm | 0.743° | 1.753° | 3.147° | FAIL |
| Real Drone (Mavic 3 E) — Downsampled | 18 px arm | 1.062° | 1.956° | 3.577° | FAIL |
| Real Fighter (F-16) — Native `1080p` | ~350 px jet | **0.079°** | ref | ref | **PASS** |
| Real Fighter (F-16) — Downsampled | 36 px jet | **0.308°** | **0.455°** | 0.789° | Borderline |
| Real Fighter (F-16) — Downsampled | 18 px jet | 0.965° | 0.948° | 1.690° | FAIL |
| Real Fighter (F-16) — Downsampled | 8 px jet | 3.151° | 4.477° | 7.754° | FAIL |

**Takeaway:** Clean sky contrast and a moving tracker box cut `36 px` real-pixel error nearly **4×** (`1.753°` with propeller blur → `0.455°` on the F-16 silhouette). Past close range (`8–18 px`), real pixels still exceed `0.4°`, reinforcing the **Auto-Gate fallback** to EKF. *(Note: the F-16 test tracked the full airframe pitch axis, not an individual smaller elevon.)*
