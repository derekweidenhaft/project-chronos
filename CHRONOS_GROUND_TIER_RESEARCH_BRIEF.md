# Project CHRONOS — Ground Tier Research Baseline & Prompt

This document consolidates **all verified math, simulations, real-pixel tests, and prior airborne design notes** from Project CHRONOS so researchers or Deep Research tools can **build directly on top of existing results** instead of starting from scratch.

---

## 1. Evolution of the Concept (Airborne North Star → Feasible Ground Tier)

- **Original Airborne Concept:** Combine WDM-QGI quantum ghost imaging (`100 Mfps` concept), Thermodynamic Sampling Units (TSUs / Ising MPPI), SplineGS / Volumetric Eulerian Magnification, and passive facial-EVM pilot HMI throttling to cut into the `200.0 ms` biological OODA loop. Later expanded with **Human-Sparing Doctrine / Surgical Disarmament** (hard-coded **Cockpit Exclusion Zone**), **Quarterback Jet + Loyal Wingman** multi-static swarm, and non-combat applications.
- **Why Pivot First to Ground Tier:** Moving the heavy brain to a **fixed tower or vehicle rack** eliminates stealth-bay SWaP-C/cooling limits, simplifies ego-motion compensation (fixed turret encoders vs. `9 G` rolling fighter), supports larger optics + `240–1,000+ fps` global-shutter cameras, and lets **low-flying, agile, attritable beacon drones** push upward to hold clean sky contrast and `≥ 36 px` target resolution.
- **What Stays Alive:** Low-latency predictive lead (`100–200 ms`), leading maneuver-cue extraction, probability-fan uncertainty output, confidence-gated fallback (**Auto-Gate**), **Exclusion Zone** human-sparing doctrine, and reserved **Phase 3 plug-in interfaces** for future microwave quantum illumination and ruggedized analog/thermodynamic sampling chips.

---

## 2. Verified Latency Accounting (`5.0 mi` Range, `100.0 ms` Lead Horizon)

Round-trip light time-of-flight (ToF): **`53.7 µs` (`~0.05 ms`)** at `5.0 mi` (`~107 µs` at `10.0 mi`).

| Architecture | Sensor + Filter + Render | Lead Horizon | System vs. Airframe | Net Human + System *(+`200.0 ms` OODA)* | Saved vs. Classical |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Classical Baseline** | `96.0 ms` *(30 + 50 + 16)* | `0.0 ms` | `+96.0 ms` | **`+296.0 ms`** | — |
| **Ground Tier + Beacon** *(240 fps + GPU/FPGA, est.)* | `~10–25 ms` *(incl. short downlink)* | `~100.0 ms` *(when `≤ 0.4°`)* | `−75 to −90 ms` | **`~+110 to +125 ms`** | **`~171–186 ms`** |
| **Full Vision (WDM-QGI + TSU)** | `2.60 ms` *(0.05 + 0.05 + 2.50)* | `100.0 ms` | `−97.4 ms` | **`+102.6 ms`** | **`193.4 ms`** |

*Key insight:* Most of the real-world speed benefit (**`~171–186 ms` of `193.4 ms`**) comes from upgrading a `30 Hz` pipeline to `240+ fps` GPU/FPGA compute + reading leading surface cues. Exotic quantum/TSU hardware only targets the final **`~7–22 ms`** of compute/readout time.

---

## 3. Verified Simulation Math & Benchmarks

### Iteration 1 (`chronos_mppi_vs_ekf.py`)
- **Setup:** 9-state Singer EKF vs. Blind Boltzmann MPPI (`K = 192` rollouts, `200 Hz` simulation, `850 mph` target speed).
- **Single-threaded NumPy runtime:** Singer EKF **`~163–173 µs/eval`** vs. Blind MPPI **`~701–740 µs/eval`** (`~4.3×` slower).
- **Nominal `200 ms` RMS Error (ft) / `2σ` Coverage:**
  - Linear Intercept: EKF `0.81 ft` (`100.0%`) | Blind MPPI `0.82 ft` (`99.6%`)
  - High-G Break: EKF `1.00 ft` (`98.8%`) | Blind MPPI `1.06 ft` (`96.5%`)
  - Hypersonic Jink: EKF `5.19 ft` (`12.3%`) | Blind MPPI `7.00 ft` (`5.0%`)
  - Cobra Pitch: EKF `3.30 ft` (`74.2%`) | Blind MPPI `5.58 ft` (`73.5%`)
- **Degraded EO/Radar (Obscurant):** Both predictors collapse to **`34.7–40.1 ft` RMS** and **`0.0%` `2σ` coverage**.

### Iteration 2 (`chronos_surface_cued_benchmark.py`)
- **Setup:** Added `SurfaceCuedMPPI` ingesting noisy leading control-surface commands (`τ = 120 ms` airframe lag, exact `5 ms` sub-stepping grid `n_sub = 40`, `850 mph` target).
- **Nominal (`±1.5°` surface noise, `0 ms` lag) at `200 ms`:**

| Maneuver | EKF RMS / `2σ` Cov. | Blind MPPI RMS / `2σ` Cov. | Surface-Cued MPPI RMS / `2σ` Cov. | Cued vs. Blind |
| :--- | :---: | :---: | :---: | :---: |
| Linear Intercept | `0.82 ft` / `100.0%` | `0.84 ft` / `100.0%` | `3.57 ft` / `84.7%` | — |
| High-G Break | `1.00 ft` / `98.1%` | `1.05 ft` / `96.5%` | `3.28 ft` / `84.1%` | — |
| **Hypersonic Jink** | `5.12 ft` / **`14.6%`** | `6.96 ft` / `5.3%` | **`5.80 ft` / `57.2%`** | **`-16.7%` RMS** *(3.9× cov.)* |
| **Cobra Pitch** | `3.31 ft` / `74.3%` | `5.59 ft` / `74.3%` | **`5.01 ft` / `73.5%`** | **`-10.4%` RMS** |

- **Hypersonic Jink at `100 ms`:** EKF `2σ` coverage `37.1%` → Surface-Cued MPPI **`94.8%`**.
- **Degraded EO/Radar (`30 ms` lag, `±8.0°` surface noise):** All three collapse to **`34.2–41.5 ft` RMS** and **`0.0%` `2σ` coverage** at `200 ms`.
- **Single-threaded NumPy runtime:** EKF `~180–191 µs` | Blind MPPI `~426–458 µs` | Cued MPPI `~1,534–1,639 µs`.
- **Derived Precision Requirement:** Unsmoothed `±1.5°` angle noise at `850 mph` introduces `~3.2 ft` drift over `200 ms`. Beating EKF across all maneuvers requires **`< 0.4°`** filtered angular precision — or an **Auto-Gate** that blends back to EKF whenever noise exceeds `0.4°`.

---

## 4. Verified Real-Pixel & Video Findings

| Test Clip / Regime | Target Size | HF Jitter (>4 Hz) | Filtered RMS Error | P95 Error | `≤ 0.4°`? |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Synthetic Wing (`240 fps`, Q98) | 36 px | — | **0.078°** | 0.172° | **PASS** |
| Synthetic Wing (`240 fps`, Q75) | 18 px | — | 2.188° | 4.278° | FAIL |
| Synthetic Wing (`240 fps`, Q35) | 8 px | — | 6.537° | 12.305° | FAIL |
| Synthetic Wing (`240 fps`, Q25) | 4 px | — | 7.697° | 15.289° | FAIL |
| Real Mavic 3 E Drone — Native `1080p` (`30 fps`) | ~420 px arm | 0.307° | ref | ref | PASS |
| Real Mavic 3 E Drone — Downsampled *(prop blur + slat wall)* | 36 px arm | 0.743° | 1.753° | 3.147° | FAIL |
| Real Mavic 3 E Drone — Downsampled | 18 px arm | 1.062° | 1.956° | 3.577° | FAIL |
| Real Mavic 3 E Drone — Downsampled | 8 px arm | 1.637° | 6.211° | 12.260° | FAIL |
| Real F-16 Clear Sky — Native `1080p` (`29.97 fps`) | ~350 px jet | **0.079°** | ref | ref | **PASS** |
| Real F-16 Clear Sky — Downsampled *(whole airframe axis)* | 36 px jet | **0.308°** | **0.455°** | 0.789° | Borderline |
| Real F-16 Clear Sky — Downsampled | 18 px jet | 0.965° | 0.948° | 1.690° | FAIL |
| Real F-16 Clear Sky — Downsampled | 8 px jet | 3.151° | 4.477° | 7.754° | FAIL |

### Additional Real-Video Failure Modes Discovered
1. **Ego-Motion / Camera Pan Reversal (`chronos_predictive_ghost_v2.py`):** On the real F-16 clip, raw camera pan opposed the jet's true nose direction on **`67 / 181` frames (`37.0%`)**, causing screen-space velocity to project ghosts backward. Fixed by adding a front-end **Ego-Motion Compensation** / nose-heading lock (`Sensor -> Ego-Motion Comp -> Angle Extractor -> Auto-Gate -> MPPI/EKF -> HUD`).
2. **Flare / EO Glare Saturation (`render_f22_cockpit_overlay.py`):** On real 4K USAF F-22 Raptor cockpit POV footage (DVIDS Miami Beach pedal turn), flare release & sky reflection pushed peak saturated pixels to **`23.9%`**, triggering `HIGH GLARE -> AUTO-GATE` (peak mean flow `3.96 px/f`, P95 `7.80 px/f`).
3. **Cloud Obscuration (`chronos_cloud_obscuration_overlay.py`):** Prototype script detects visual contrast collapse in clouds and shifts to dead-reckoning **Cloud Coasting** with an expanding uncertainty cone.

---

## 5. Known Subsystem TRL & Illustrative Ground-Tier Costs

| Subsystem | Est. TRL | Primary Bottleneck |
| :--- | :---: | :--- |
| Ground Radar + EKF/IMM | 8–9 | Agile maneuver lag (solved via leading cue) |
| Edge EO/SWIR + Auto-Gate + Exclusion Zone | 5–6 | Clutter/rotor-blur masking, `< 0.4°` at range |
| Low-Flying Beacon Drone Mesh | 5–7 | Wind shake, RF jamming, edge bandwidth |
| WDM-QGI / Optical Quantum Imaging | 2–3 | Daylight solar noise, cloud scattering, photon flux |
| TSU / Ising Analog Hardware | 2–3 | Non-flight-qualified SWaP-C & cooling |

- **Illustrative U.S. defense development tiers:** PoC Demo (`\$1M–\$5M`, 12–18 mo) → Ruggedized Field Prototype (`\$15M–\$40M`, 2–3 yr) → Full Production / DoD ATO (`\$100M–\$250M+`, 3–5 yr).

---

## 6. Copy-Paste Deep Research Prompt (Builds Directly on This Baseline)

> **Research Prompt — Extending Project CHRONOS Ground Tier (Do Not Re-Derive Baseline)**
>
> You are acting as a defense systems engineer and computer-vision researcher. **Do not rebuild the baseline math or re-justify the concept from scratch.** Use the attached baseline facts from **Project CHRONOS — Ground Tier** (`chronos_surface_cued_benchmark.py`, real-pixel Mavic 3 E / F-16 / F-22 results, `< 0.4°` crossover threshold, `37.0%` pan-opposition ego-motion finding, `23.9%` flare glare peak, `14.6% → 57.2%` `2σ` jink coverage, and `~171–186 ms` estimated GPU/FPGA latency savings vs. a `296.0 ms` `30 Hz` baseline).
>
> **Architecture:** Modular open-architecture (MOSA-style) ground C-UAS / airbase defense software rack (UHF/S-band + X-band radar + GPU/FPGA) paired with a low-flying, agile, attritable squadron of upward-looking beacon drones carrying `240+ fps` global-shutter EO/SWIR/thermal sensors, onboard IMU/gyro ego-motion compensation, and edge-compressed delta packets.
>
> **Focus your research strictly on solving these 6 open engineering gaps (cite real papers, open-source libraries, COTS sensors, or public DoD programs only — never invent specs):**
> 1. **Closing the `0.455° → < 0.4°` real-pixel gap (and rejecting rotor/propeller blur):** Which real-time edge segmentation, learned keypoint, or optical-flow methods outperform brightness centroiding on `18–36 px` targets in clutter and rotor blur (target latency `< 4 ms/frame` on Jetson Orin / FPGA)?
> 2. **Multi-static beacon drone fusion & anti-jam datalinks:** Which existing COTS radios, directional mesh protocols, or event/delta packet schemas reliably link `4–12` low-altitude drones to a ground rack with `< 5 ms` latency under RF interference?
> 3. **Event-based / neuromorphic cameras vs. `240+ fps` global-shutter EO + SWIR:** Real-world C-UAS detection range, glare handling (vs. our `23.9%` flare saturation failure), cost per drone, and power draw.
> 4. **Multi-band radar micro-Doppler handoff:** How cleanly can X-band/mmWave micro-Doppler cue the beacon drone's EO/SWIR tracker and feed the **Auto-Gate** when clouds or fog block visible optics?
> 5. **Existing DoD / allied buyers & MOSA integration:** Which active C-UAS programs, C2 interfaces (e.g., FAAD C2, Lattice, IBCS, SAPIENT), or SBIR/OT pathways best fit selling this strictly as a **modular software + attritable beacon-drone plug-in**?
> 6. **Cheapest decisive field validation test + Phase 3 upgrade path:** Design the lowest-cost live test (exact COTS parts, open-source repo stack, target metrics) proving miss-distance or coverage improvement over radar+EKF alone — plus a concise status check on realistic TRL for **microwave quantum illumination** and **analog thermodynamic/Ising chips** as future drop-in upgrades.

---

## 7. Files Included in `chronos-ground-tier-research-pack.zip`

- `CHRONOS_GROUND_TIER_RESEARCH_BRIEF.md` — This consolidated baseline + prompt
- `README.md` — Master project README (with Section 8 real-pixel results)
- `Project_CHRONOS_README_Polished.pdf` — 2-page formatted PDF overview (prior to Section 8)
- `MUSE_HANDOFF_REAL_PIXEL_TEST.md` — Short handoff summary + Wave 2 snippet
- `chronos_demo.html` — Interactive v3.0 3D HUD demo
- `chronos_mppi_vs_ekf.py` + `.png` / `.json` — Iteration 1 benchmark
- `chronos_surface_cued_benchmark.py` + `.png` / `.json` — Iteration 2 benchmark
- `chronos_real_pixel_test.py` + `.png` / `.json` — Synthetic `240 fps` pixel test
- `run_real_drone_test.py` + `drone_real_pixel_results.png` / `.json` — Real Mavic 3 E drone test
- `run_real_fighter_test.py` + `fighter_real_pixel_results.png` / `.json` — Real F-16 clear-sky test
- `render_fighter_overlay_video.py` — F-16 axis tracker video renderer
- `render_f22_cockpit_overlay.py` — F-22 cockpit optical-flow & flare glare renderer
- `chronos_predictive_ghost_overlay.py` — Predictive ghost overlay v1
- `chronos_predictive_ghost_v2.py` — Heading-locked / ego-motion-compensated ghost overlay v2
- `chronos_cloud_obscuration_overlay.py` — Cloud-entry Auto-Gate coasting script
