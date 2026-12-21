#!/usr/bin/env python3
"""
Project CHRONOS — Phase 1 Iteration 2 Benchmark
Tests the core CHRONOS hypothesis:
Does observing leading control-surface deflections (via WDM-QGI + VEM) and
feeding them into a stochastic Boltzmann MPPI prior shave real 200 ms error
off agile maneuvers (Hypersonic Jink, Cobra Pitch, High-G Break) compared to:
  1. Singer EKF Baseline (position/velocity only)
  2. Blind Boltzmann MPPI (position/velocity + jerk, no surface cue)
  3. Surface-Cued Boltzmann MPPI (CHRONOS-VEM prior + adaptive 2σ cone)

Units: Imperial (feet, ft/s, mph, Gs, degrees) and ms / µs.
Dependencies: numpy, matplotlib.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DT = 0.005                  # 200 Hz
DURATION_S = 12.0
STEPS = int(DURATION_S / DT)
HORIZONS_MS = [50, 100, 200]
HORIZON_STEPS = [int((h / 1000.0) / DT) for h in HORIZONS_MS]

RNG_SEED = 42
MPPI_SAMPLES = 192
G_FT_S2 = 32.174
TAU_AIRFRAME = 0.12         # 120 ms first-order actuator/airframe response lag


@dataclass
class SensorProfile:
    name: str
    pos_sigma_ft: float
    vel_sigma_fps: float
    surf_sigma_rad: float   # Control-surface angle observation noise (rad)
    lag_steps: int


SENSORS = [
    SensorProfile("Nominal / WDM-QGI + VEM", pos_sigma_ft=1.5, vel_sigma_fps=3.0, surf_sigma_rad=np.deg2rad(1.5), lag_steps=0),
    SensorProfile("Degraded EO/Radar (Obscurant)", pos_sigma_ft=18.0, vel_sigma_fps=28.0, surf_sigma_rad=np.deg2rad(8.0), lag_steps=6),
]


def generate_maneuver(name: str, steps: int = STEPS, dt: float = DT) -> Dict[str, np.ndarray]:
    pos = np.zeros((steps, 3))
    vel = np.zeros((steps, 3))
    acc = np.zeros((steps, 3))
    euler = np.zeros((steps, 3))     # roll, pitch, yaw
    omega = np.zeros((steps, 3))
    cmd = np.zeros((steps, 3))       # [roll_cmd, pitch_cmd, yaw_rate_cmd] — leads airframe by tau!
    a_axial_arr = np.zeros(steps)

    v0 = 1246.7  # 850 mph in ft/s
    pos[0] = np.array([0.0, 25000.0, 0.0])
    vel[0] = np.array([v0, 0.0, 0.0])

    for k in range(steps):
        t = k * dt
        if name == "Linear Intercept":
            roll = 0.05 * np.sin(0.6 * t)
            pitch_cmd = 0.03 * np.cos(0.5 * t)
            yaw_rate = 0.02 * np.sin(0.4 * t)
            a_axial = 2.0 * np.sin(0.3 * t)
        elif name == "High-G Break":
            direction = 1.0 if t < 6.0 else -1.0
            ramp = min(1.0, (t % 6.0) / 0.8)
            roll = direction * 1.32 * ramp
            yaw_rate = direction * 0.18 * ramp
            pitch_cmd = 0.10 * np.sin(0.9 * t)
            a_axial = -18.0 * ramp
        elif name == "Hypersonic Jink":
            roll = 0.95 * np.sin(2.4 * t)
            pitch_cmd = 0.22 * np.cos(3.1 * t)
            yaw_rate = 0.16 * np.sin(2.4 * t + 0.35)
            a_axial = -8.0 * np.abs(np.sin(2.4 * t))
        elif name == "Cobra Pitch":
            if 3.0 <= t < 5.5:
                phase = (t - 3.0) / 2.5
                pitch_cmd = 0.95 * np.sin(np.pi * phase)
                a_axial = -165.0 * np.sin(np.pi * phase)
            elif 5.5 <= t < 8.5:
                phase = (t - 5.5) / 3.0
                pitch_cmd = -0.18 * np.sin(np.pi * phase)
                a_axial = 110.0 * np.sin(np.pi * phase)
            else:
                pitch_cmd = 0.02 * np.sin(0.7 * t)
                a_axial = 0.0
            roll = 0.18 * np.sin(0.9 * t)
            yaw_rate = 0.04 * np.sin(0.8 * t)
        else:
            raise ValueError(f"Unknown maneuver: {name}")

        cmd[k] = np.array([roll, pitch_cmd, yaw_rate])
        a_axial_arr[k] = a_axial

        if k == 0:
            euler[0] = np.array([roll, pitch_cmd, 0.0])
            continue

        prev_r, prev_p, _ = euler[k - 1]
        d_roll = (roll - prev_r) / TAU_AIRFRAME
        d_pitch = (pitch_cmd - prev_p) / TAU_AIRFRAME
        d_yaw = yaw_rate

        omega[k] = np.array([d_roll, d_pitch, d_yaw])
        euler[k] = euler[k - 1] + omega[k] * dt

        _, p_ang, y_ang = euler[k]
        fwd = np.array([
            np.cos(p_ang) * np.cos(y_ang),
            np.sin(p_ang),
            np.cos(p_ang) * np.sin(y_ang),
        ])
        new_speed = max(350.0, np.linalg.norm(vel[k - 1]) + a_axial * dt)
        vel[k] = fwd * new_speed
        acc[k] = (vel[k] - vel[k - 1]) / dt
        pos[k] = pos[k - 1] + vel[k - 1] * dt + 0.5 * acc[k] * dt * dt

    return {
        "pos": pos, "vel": vel, "acc": acc,
        "euler": euler, "omega": omega, "cmd": cmd, "a_axial": a_axial_arr,
    }


class SingerEKF:
    def __init__(self, dt: float, pos_sigma: float, vel_sigma: float, alpha: float = 0.35):
        self.dt = dt
        self.alpha = alpha
        self.x = np.zeros(9)
        self.P = np.eye(9) * 100.0
        self.H = np.zeros((6, 9))
        self.H[:6, :6] = np.eye(6)
        self.R = np.diag([pos_sigma**2] * 3 + [vel_sigma**2] * 3)
        self.Q = self._build_Q(dt, sigma_a=120.0)
        self.F = self._build_F(dt)
        self.initialized = False
        self.last_innov_norm = 1.0

    def _build_F(self, dt: float) -> np.ndarray:
        a = self.alpha
        e = np.exp(-a * dt)
        f_va = (1.0 - e) / a
        f_pa = (a * dt - 1.0 + e) / (a * a)
        I3, Z3 = np.eye(3), np.zeros((3, 3))
        return np.block([[I3, dt * I3, f_pa * I3], [Z3, I3, f_va * I3], [Z3, Z3, e * I3]])

    def _build_Q(self, dt: float, sigma_a: float) -> np.ndarray:
        q = 2.0 * self.alpha * (sigma_a ** 2)
        I3 = np.eye(3)
        return np.block([
            [q * (dt**5) / 20.0 * I3, q * (dt**4) / 8.0 * I3, q * (dt**3) / 6.0 * I3],
            [q * (dt**4) / 8.0 * I3,  q * (dt**3) / 3.0 * I3, q * (dt**2) / 2.0 * I3],
            [q * (dt**3) / 6.0 * I3,  q * (dt**2) / 2.0 * I3, q * dt * I3],
        ])

    def step(self, z_pos: np.ndarray, z_vel: np.ndarray) -> None:
        z = np.concatenate([z_pos, z_vel])
        if not self.initialized:
            self.x[:3] = z_pos
            self.x[3:6] = z_vel
            self.initialized = True
            return
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        # Normalized innovation squared (NIS) proxy for adaptive uncertainty cone
        self.last_innov_norm = float(np.sqrt(max(y.T @ np.linalg.inv(S) @ y, 1e-6) / 6.0))
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(9) - K @ self.H) @ self.P

    def predict_pos(self, horizon_s: float) -> Tuple[np.ndarray, float]:
        Fk = self._build_F(horizon_s)
        xk = Fk @ self.x
        Pk = Fk @ self.P @ Fk.T
        return xk[:3], float(np.sqrt(np.trace(Pk[:3, :3])))


class BlindBoltzmannMPPI:
    def __init__(self, dt: float, n_samples: int = MPPI_SAMPLES, seed: int = RNG_SEED):
        self.dt = dt
        self.K = n_samples
        self.rng = np.random.default_rng(seed)
        self.prev_acc = np.zeros(3)
        self.jerk_est = np.zeros(3)
        self.init_std = np.ones(9)
        self.initialized = False

    def update(self, ekf: SingerEKF) -> None:
        acc_est = ekf.x[6:9]
        if not self.initialized:
            self.prev_acc = acc_est.copy()
            self.initialized = True
        else:
            raw_jerk = (acc_est - self.prev_acc) / self.dt
            self.jerk_est = 0.85 * self.jerk_est + 0.15 * np.clip(raw_jerk, -450.0, 450.0)
            self.prev_acc = acc_est.copy()
        self.init_std = np.sqrt(np.maximum(np.diag(ekf.P), 1e-6))

    def predict_horizons(self, ekf: SingerEKF, horizons_s: List[float]) -> Dict[float, Tuple[np.ndarray, float]]:
        pos, vel, acc = ekf.x[:3], ekf.x[3:6], ekf.x[6:9]
        max_h = max(horizons_s)
        n_sub = 8
        sub_dt = max_h / n_sub
        K = self.K

        p = pos[None, :] + self.rng.normal(0.0, self.init_std[:3], size=(K, 3))
        v = vel[None, :] + self.rng.normal(0.0, self.init_std[3:6], size=(K, 3))
        a = acc[None, :] + self.rng.normal(0.0, self.init_std[6:9], size=(K, 3))

        j_sigma = 110.0 + 0.25 * np.linalg.norm(self.jerk_est)
        j_noise = self.rng.normal(0.0, j_sigma, size=(K, n_sub, 3))
        j_mean = self.jerk_est[None, :]
        energy = np.zeros(K)
        snaps: Dict[int, np.ndarray] = {}

        for s in range(1, n_sub + 1):
            decay = np.exp(-0.35 * s * sub_dt)
            a = np.clip(a * decay + (0.25 * decay * j_mean + j_noise[:, s - 1, :]) * sub_dt, -10.5 * G_FT_S2, 10.5 * G_FT_S2)
            v = v + a * sub_dt
            p = p + v * sub_dt - 0.5 * a * sub_dt * sub_dt
            energy += 0.04 * np.sum((j_noise[:, s - 1, :] / j_sigma) ** 2, axis=1)
            snaps[s] = p.copy()

        w = np.exp(-(energy - np.min(energy)))
        w /= np.sum(w)

        out: Dict[float, Tuple[np.ndarray, float]] = {}
        for h in horizons_s:
            idx = max(1, min(n_sub, int(round(h / sub_dt))))
            pts = snaps[idx]
            mean_p = np.sum(pts * w[:, None], axis=0)
            sig_r = float(np.sqrt(max(np.sum(w * np.sum((pts - mean_p[None, :]) ** 2, axis=1)), 1e-6)))
            out[h] = (mean_p, sig_r)
        return out


class SurfaceCuedMPPI:
    """
    CHRONOS-VEM Surface-Cued Boltzmann MPPI Predictor.
    Directly ingests noisy observations of the target's leading control-surface
    deflections (roll/pitch/yaw command proxies observable via VEM) and propagates
    a coordinated attitude-response rollout (using tau_airframe) forward in time,
    plus adaptive uncertainty scaling tied to control-surface noise and rate.
    """
    def __init__(self, dt: float, surf_sigma_rad: float, n_samples: int = MPPI_SAMPLES, seed: int = RNG_SEED + 7):
        self.dt = dt
        self.K = n_samples
        self.surf_sigma = surf_sigma_rad
        self.rng = np.random.default_rng(seed)
        self.prev_vel_hat = np.array([1.0, 0.0, 0.0])
        self.a_axial_est = 0.0
        self.prev_speed = 1246.7
        self.initialized = False

    def update(self, vel_est: np.ndarray) -> None:
        spd = float(np.linalg.norm(vel_est))
        if not self.initialized:
            self.prev_speed = spd
            self.initialized = True
            return
        raw_a_ax = (spd - self.prev_speed) / self.dt
        self.a_axial_est = 0.88 * self.a_axial_est + 0.12 * np.clip(raw_a_ax, -220.0, 160.0)
        self.prev_speed = spd

    def predict_horizons(
        self,
        ekf: SingerEKF,
        obs_cmd: np.ndarray,
        horizons_s: List[float],
    ) -> Dict[float, Tuple[np.ndarray, float]]:
        pos = ekf.x[:3]
        vel = ekf.x[3:6]
        acc = ekf.x[6:9]
        std = np.sqrt(np.maximum(np.diag(ekf.P), 1e-6))
        K = self.K

        # Infer current flight-path pitch & yaw from filtered velocity vector
        spd0 = max(350.0, float(np.linalg.norm(vel)))
        v_hat = vel / spd0
        pitch0 = float(np.arcsin(np.clip(v_hat[1], -0.99, 0.99)))
        yaw0 = float(np.arctan2(v_hat[2], v_hat[0]))

        # Observed leading control-surface cues: [roll_cmd, pitch_cmd, yaw_rate_cmd]
        pitch_cmd_obs = float(obs_cmd[1])
        yaw_rate_obs = float(obs_cmd[2])

        # Adaptive angular uncertainty (grows with surface noise & EKF innovation spikes)
        innov_boost = max(1.0, min(3.0, ekf.last_innov_norm))
        pitch_sig = max(self.surf_sigma, 0.025) * innov_boost
        yaw_rate_sig = max(self.surf_sigma * 0.45, 0.03) * innov_boost
        a_ax_est = float(np.dot(acc, v_hat))
        a_ax_sig = (14.0 + 0.12 * abs(a_ax_est)) * innov_boost

        # Initial stochastic ensemble anchored to EKF covariance
        p = pos[None, :] + self.rng.normal(0.0, std[:3], size=(K, 3))
        spd = np.maximum(350.0, spd0 + self.rng.normal(0.0, float(np.mean(std[3:6])), size=K))
        pitch = np.full(K, pitch0) + self.rng.normal(0.0, 0.008 * innov_boost, size=K)
        yaw = np.full(K, yaw0) + self.rng.normal(0.0, 0.008 * innov_boost, size=K)

        # Sample candidate leading control commands around the VEM-observed deflections
        p_cmd_s = pitch_cmd_obs + self.rng.normal(0.0, pitch_sig, size=K)
        yr_s = yaw_rate_obs + self.rng.normal(0.0, yaw_rate_sig, size=K)
        a_ax_s = a_ax_est + self.rng.normal(0.0, a_ax_sig, size=K)

        blend_cmd = 0.96 if self.surf_sigma < np.deg2rad(4.0) else 0.60

        max_h = max(horizons_s)
        n_sub = int(round(max_h / self.dt))
        sub_dt = self.dt
        energy = np.zeros(K)
        snaps: Dict[int, np.ndarray] = {}

        for s in range(1, n_sub + 1):
            # Attitude response driven directly by the observed leading control surfaces
            d_pitch = (p_cmd_s - pitch) / TAU_AIRFRAME
            pitch = np.clip(pitch + d_pitch * sub_dt, -1.4, 1.4)
            yaw = yaw + yr_s * sub_dt

            fwd = np.stack([
                np.cos(pitch) * np.cos(yaw),
                np.sin(pitch),
                np.cos(pitch) * np.sin(yaw),
            ], axis=1)
            spd = np.maximum(350.0, spd + a_ax_s * sub_dt)
            v_cmd = fwd * spd[:, None]

            t_cur = s * sub_dt
            p_kin = pos[None, :] + vel[None, :] * t_cur + 0.5 * acc[None, :] * (t_cur ** 2)
            p = p + v_cmd * sub_dt
            p_step = p
            p_out = blend_cmd * p_step + (1.0 - blend_cmd) * p_kin

            # Boltzmann energy: prefers trajectories aligned with VEM surface observation
            energy += 0.12 * ((p_cmd_s - pitch_cmd_obs) / max(pitch_sig, 1e-3)) ** 2
            energy += 0.08 * ((yr_s - yaw_rate_obs) / max(yaw_rate_sig, 1e-3)) ** 2
            snaps[s] = p_out.copy()

        w = np.exp(-(energy - np.min(energy)))
        w /= np.sum(w)

        out: Dict[float, Tuple[np.ndarray, float]] = {}
        for h in horizons_s:
            idx = max(1, min(n_sub, int(round(h / sub_dt))))
            pts = snaps[idx]
            mean_p = np.sum(pts * w[:, None], axis=0)
            sig_r = float(np.sqrt(max(np.sum(w * np.sum((pts - mean_p[None, :]) ** 2, axis=1)), 1e-6)))
            out[h] = (mean_p, sig_r)
        return out


def run_benchmark() -> List[Dict]:
    maneuvers = ["Linear Intercept", "High-G Break", "Hypersonic Jink", "Cobra Pitch"]
    rng = np.random.default_rng(RNG_SEED)
    rows: List[Dict] = []

    for sensor in SENSORS:
        for m_name in maneuvers:
            truth = generate_maneuver(m_name)
            pos_gt, vel_gt, cmd_gt = truth["pos"], truth["vel"], truth["cmd"]

            z_pos = np.zeros_like(pos_gt)
            z_vel = np.zeros_like(vel_gt)
            z_cmd = np.zeros_like(cmd_gt)
            for k in range(STEPS):
                src_k = max(0, k - sensor.lag_steps)
                z_pos[k] = pos_gt[src_k] + rng.normal(0.0, sensor.pos_sigma_ft, 3)
                z_vel[k] = vel_gt[src_k] + rng.normal(0.0, sensor.vel_sigma_fps, 3)
                z_cmd[k] = cmd_gt[src_k] + rng.normal(0.0, sensor.surf_sigma_rad, 3)

            ekf = SingerEKF(DT, sensor.pos_sigma_ft, sensor.vel_sigma_fps)
            blind = BlindBoltzmannMPPI(DT)
            cued = SurfaceCuedMPPI(DT, sensor.surf_sigma_rad)

            errs = {k: {h: [] for h in HORIZONS_MS} for k in ["ekf", "blind", "cued"]}
            sigs = {k: {h: [] for h in HORIZONS_MS} for k in ["ekf", "blind", "cued"]}
            times = {"ekf": 0.0, "blind": 0.0, "cued": 0.0}
            eval_steps = 0
            burn_in = 100
            max_h_step = max(HORIZON_STEPS)
            horizons_s = [h / 1000.0 for h in HORIZONS_MS]

            for k in range(STEPS - max_h_step):
                t0 = time.perf_counter()
                ekf.step(z_pos[k], z_vel[k])
                if k >= burn_in and k % 2 == 0:
                    for h_ms, h_s, h_st in zip(HORIZONS_MS, horizons_s, HORIZON_STEPS):
                        p, s = ekf.predict_pos(h_s)
                        errs["ekf"][h_ms].append(float(np.linalg.norm(p - pos_gt[k + h_st])))
                        sigs["ekf"][h_ms].append(s)
                times["ekf"] += time.perf_counter() - t0

                t1 = time.perf_counter()
                blind.update(ekf)
                if k >= burn_in and k % 2 == 0:
                    preds_b = blind.predict_horizons(ekf, horizons_s)
                    for h_ms, h_s, h_st in zip(HORIZONS_MS, horizons_s, HORIZON_STEPS):
                        p, s = preds_b[h_s]
                        errs["blind"][h_ms].append(float(np.linalg.norm(p - pos_gt[k + h_st])))
                        sigs["blind"][h_ms].append(s)
                times["blind"] += time.perf_counter() - t1

                t2 = time.perf_counter()
                cued.update(ekf.x[3:6])
                if k >= burn_in and k % 2 == 0:
                    preds_c = cued.predict_horizons(ekf, z_cmd[k], horizons_s)
                    for h_ms, h_s, h_st in zip(HORIZONS_MS, horizons_s, HORIZON_STEPS):
                        p, s = preds_c[h_s]
                        errs["cued"][h_ms].append(float(np.linalg.norm(p - pos_gt[k + h_st])))
                        sigs["cued"][h_ms].append(s)
                    eval_steps += 1
                times["cued"] += time.perf_counter() - t2

            for h_ms in HORIZONS_MS:
                row = {"sensor": sensor.name, "maneuver": m_name, "horizon_ms": h_ms}
                for key in ["ekf", "blind", "cued"]:
                    e = np.array(errs[key][h_ms])
                    s = np.array(sigs[key][h_ms])
                    row[f"{key}_rms_ft"] = float(np.sqrt(np.mean(e ** 2)))
                    row[f"{key}_cov2_pct"] = float(np.mean(e <= 2.0 * s) * 100.0)
                    row[f"{key}_us"] = (times[key] / max(1, eval_steps)) * 1e6
                row["cued_vs_ekf_pct"] = ((row["cued_rms_ft"] - row["ekf_rms_ft"]) / row["ekf_rms_ft"]) * 100.0
                row["cued_vs_ekf_ft"] = row["cued_rms_ft"] - row["ekf_rms_ft"]
                rows.append(row)
    return rows


def plot_results(rows: List[Dict], out_png: str) -> None:
    maneuvers = ["Linear Intercept", "High-G Break", "Hypersonic Jink", "Cobra Pitch"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)
    fig.patch.set_facecolor("#0b1220")

    for ax, sensor in zip(axes, SENSORS):
        ax.set_facecolor("#0f172a")
        sub = [r for r in rows if r["sensor"] == sensor.name and r["horizon_ms"] == 200]
        x = np.arange(len(maneuvers))
        w = 0.26

        ekf_v = [next(r["ekf_rms_ft"] for r in sub if r["maneuver"] == m) for m in maneuvers]
        bld_v = [next(r["blind_rms_ft"] for r in sub if r["maneuver"] == m) for m in maneuvers]
        cue_v = [next(r["cued_rms_ft"] for r in sub if r["maneuver"] == m) for m in maneuvers]

        b1 = ax.bar(x - w, ekf_v, w, label="Singer EKF Baseline", color="#ef4444", alpha=0.88)
        b2 = ax.bar(x, bld_v, w, label="Blind MPPI (Jerk)", color="#a855f7", alpha=0.85)
        b3 = ax.bar(x + w, cue_v, w, label="Surface-Cued MPPI (VEM)", color="#06b6d4", alpha=0.92)

        ymax = max(max(ekf_v), max(bld_v), max(cue_v))
        for bar in list(b1) + list(b2) + list(b3):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + ymax * 0.02, f"{h:.1f}",
                    ha="center", va="bottom", color="#e2e8f0", fontsize=7.0, fontweight="bold")

        ax.set_ylim(0, ymax * 1.28)
        ax.set_title(f"{sensor.name}\n(200 ms Horizon — RMS Error in ft)", color="#f1f5f9", fontsize=10, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(maneuvers, color="#cbd5e1", fontsize=8, rotation=12)
        ax.set_ylabel("RMS Position Error (ft)", color="#cbd5e1", fontsize=9)
        ax.tick_params(axis="y", colors="#94a3b8", labelsize=8)
        ax.grid(axis="y", color="#334155", linestyle="--", linewidth=0.6, alpha=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#475569")
        ax.spines["bottom"].set_color("#475569")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.8, loc="upper right", ncol=1)

    fig.suptitle("Project CHRONOS Iteration 2: Does Control-Surface Cueing (VEM Prior) Beat EKF at 200 ms?",
                 color="#38bdf8", fontsize=11.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    rows = run_benchmark()
    plot_results(rows, "artifacts/file_generation/ttl=63d/output/chronos_surface_cued_results.png")
    with open("artifacts/file_generation/ttl=63d/output/chronos_surface_cued_results.json", "w") as f:
        json.dump(rows, f, indent=2)

    print(f"{'Sensor':<29} | {'Maneuver':<16} | {'H':>3} | {'EKF':>6} | {'Blind':>6} | {'Cued':>6} | {'Cued-EKF':>9} | {'EKF 2σ':>6} | {'Cued 2σ':>7}")
    print("-" * 116)
    for r in rows:
        print(
            f"{r['sensor']:<29} | {r['maneuver']:<16} | {r['horizon_ms']:>3d} | "
            f"{r['ekf_rms_ft']:>5.2f}f | {r['blind_rms_ft']:>5.2f}f | {r['cued_rms_ft']:>5.2f}f | "
            f"{r['cued_vs_ekf_pct']:>+7.1f}% | {r['ekf_cov2_pct']:>5.1f}% | {r['cued_cov2_pct']:>6.1f}%"
        )


if __name__ == "__main__":
    main()
