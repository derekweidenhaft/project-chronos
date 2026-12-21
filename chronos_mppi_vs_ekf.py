#!/usr/bin/env python3
"""
Project CHRONOS — Standalone Python Benchmark
Compares a baseline Extended Kalman Filter (EKF / Singer-accel model) against
a Boltzmann-weighted Stochastic MPPI trajectory predictor on noisy 6-DOF-style
fighter maneuvers at 50 ms, 100 ms, and 200 ms horizons.

Units: Imperial (feet, ft/s, mph, Gs) and milliseconds / microseconds.
Dependencies: numpy, matplotlib (no external simulators required).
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


# ---------------------------------------------------------------------------
# Simulation Parameters
# ---------------------------------------------------------------------------
DT = 0.005                  # 200 Hz physics & filter step (5 ms)
DURATION_S = 12.0           # 12 seconds per maneuver scenario
STEPS = int(DURATION_S / DT)
HORIZONS_MS = [50, 100, 200]
HORIZON_STEPS = [int((h / 1000.0) / DT) for h in HORIZONS_MS]

RNG_SEED = 42
MPPI_SAMPLES = 192          # Parallel stochastic rollouts per step
MPPI_TEMP = 1.0             # Boltzmann temperature (energy scaling)
G_FT_S2 = 32.174            # Standard gravity (ft/s^2)


@dataclass
class SensorProfile:
    name: str
    pos_sigma_ft: float
    vel_sigma_fps: float
    lag_steps: int


SENSORS = [
    SensorProfile("Nominal / WDM-QGI Proxy", pos_sigma_ft=1.5, vel_sigma_fps=3.0, lag_steps=0),
    SensorProfile("Degraded EO/Radar (Obscurant)", pos_sigma_ft=18.0, vel_sigma_fps=28.0, lag_steps=6),
]


# ---------------------------------------------------------------------------
# 6-DOF-Inspired Fighter Maneuver Generator (Imperial: ft, ft/s, rad)
# ---------------------------------------------------------------------------
def generate_maneuver(name: str, steps: int = STEPS, dt: float = DT) -> Dict[str, np.ndarray]:
    """
    Generates physically plausible target kinematics (position, velocity,
    acceleration, Euler angles, and angular rates) for four combat maneuvers.
    Nominal cruise speed ~850 mph (~1,247 ft/s, ~Mach 1.12 at 25,000 ft).
    """
    pos = np.zeros((steps, 3))
    vel = np.zeros((steps, 3))
    acc = np.zeros((steps, 3))
    euler = np.zeros((steps, 3))   # roll, pitch, yaw (rad)
    omega = np.zeros((steps, 3))   # p, q, r (rad/s)

    v0 = 1246.7  # 850 mph in ft/s
    pos[0] = np.array([0.0, 25000.0, 0.0])
    vel[0] = np.array([v0, 0.0, 0.0])

    for k in range(steps):
        t = k * dt
        speed = np.linalg.norm(vel[k]) if k > 0 else v0
        if speed < 200.0:
            speed = 200.0

        # Commanded turn-rate & axial accel profiles
        if name == "Linear Intercept":
            roll = 0.05 * np.sin(0.6 * t)
            pitch_cmd = 0.03 * np.cos(0.5 * t)
            yaw_rate = 0.02 * np.sin(0.4 * t)
            a_axial = 2.0 * np.sin(0.3 * t)
        elif name == "High-G Break":
            # Sustained ~7G banked turn reversing at t = 6s
            direction = 1.0 if t < 6.0 else -1.0
            ramp = min(1.0, (t % 6.0) / 0.8)
            roll = direction * 1.32 * ramp
            yaw_rate = direction * 0.18 * ramp
            pitch_cmd = 0.10 * np.sin(0.9 * t)
            a_axial = -18.0 * ramp
        elif name == "Hypersonic Jink":
            # Rapid oscillating roll/pitch reversals
            roll = 0.95 * np.sin(2.4 * t)
            pitch_cmd = 0.22 * np.cos(3.1 * t)
            yaw_rate = 0.16 * np.sin(2.4 * t + 0.35)
            a_axial = -8.0 * np.abs(np.sin(2.4 * t))
        elif name == "Cobra Pitch":
            # Sharp pitch-up surge with axial deceleration and recovery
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

        if k == 0:
            euler[0] = np.array([roll, pitch_cmd, 0.0])
            continue

        # Smooth attitude integration (first-order actuator/airframe lag)
        prev_r, prev_p, prev_y = euler[k - 1]
        tau = 0.12  # airframe response lag (s)
        d_roll = (roll - prev_r) / tau
        d_pitch = (pitch_cmd - prev_p) / tau
        d_yaw = yaw_rate

        omega[k] = np.array([d_roll, d_pitch, d_yaw])
        euler[k] = euler[k - 1] + omega[k] * dt

        # Construct heading unit vector from pitch/yaw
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

    return {"pos": pos, "vel": vel, "acc": acc, "euler": euler, "omega": omega}


# ---------------------------------------------------------------------------
# Baseline Predictor 1: Singer Constant-Acceleration Kalman / EKF Model
# State x = [x, y, z, vx, vy, vz, ax, ay, az] (9D)
# ---------------------------------------------------------------------------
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

    def _build_F(self, dt: float) -> np.ndarray:
        a = self.alpha
        e = np.exp(-a * dt)
        f_va = (1.0 - e) / a
        f_pa = (a * dt - 1.0 + e) / (a * a)
        I3 = np.eye(3)
        Z3 = np.zeros((3, 3))
        return np.block([
            [I3, dt * I3, f_pa * I3],
            [Z3, I3,      f_va * I3],
            [Z3, Z3,      e * I3],
        ])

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
            self.x[6:9] = 0.0
            self.initialized = True
            return
        # Predict
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        # Update
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(9) - K @ self.H) @ self.P

    def predict_pos(self, horizon_s: float) -> Tuple[np.ndarray, float]:
        Fk = self._build_F(horizon_s)
        xk = Fk @ self.x
        Pk = Fk @ self.P @ Fk.T
        # Approximate 1-sigma radial uncertainty (ft) from trace(P_pos) / 3
        sigma_r = float(np.sqrt(np.trace(Pk[:3, :3])))
        return xk[:3], sigma_r


# ---------------------------------------------------------------------------
# Predictor 2: Boltzmann-Weighted Stochastic MPPI (Coordinated-Turn Rollouts)
# ---------------------------------------------------------------------------
class BoltzmannMPPIPredictor:
    """
    Uses filtered kinematics (pos, vel, acc) plus an estimated instantaneous
    jerk / turn-rate vector (normal + tangential acceleration derivatives).
    Rolls out K stochastic candidate control trajectories across the prediction
    horizon, scores each trajectory using an Ising/Boltzmann energy function
    that blends control smoothness and consistency with recent motion, and
    returns the softmax-weighted expected future position and 1-sigma radius.
    """
    def __init__(self, dt: float, n_samples: int = MPPI_SAMPLES, temp: float = MPPI_TEMP, seed: int = RNG_SEED):
        self.dt = dt
        self.n_samples = n_samples
        self.temp = temp
        self.rng = np.random.default_rng(seed)
        self.prev_acc = np.zeros(3)
        self.jerk_est = np.zeros(3)
        self.init_pos_sig = np.ones(3)
        self.init_vel_sig = np.ones(3)
        self.init_acc_sig = np.ones(3) * 10.0
        self.initialized = False

    def update_jerk(self, acc_est: np.ndarray) -> None:
        if not self.initialized:
            self.prev_acc = acc_est.copy()
            self.initialized = True
            return
        raw_jerk = (acc_est - self.prev_acc) / self.dt
        # Low-pass filter jerk estimate to reject measurement noise amplification
        self.jerk_est = 0.85 * self.jerk_est + 0.15 * np.clip(raw_jerk, -450.0, 450.0)
        self.prev_acc = acc_est.copy()

    def predict_horizons(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        acc: np.ndarray,
        horizons_s: List[float],
    ) -> Dict[float, Tuple[np.ndarray, float]]:
        max_h = max(horizons_s)
        n_sub = 8
        sub_dt = max_h / n_sub
        K = self.n_samples

        # Split acceleration into tangential and normal (turn) components
        speed = np.linalg.norm(vel)
        v_hat = vel / speed if speed > 1e-3 else np.array([1.0, 0.0, 0.0])
        a_tan = np.dot(acc, v_hat)
        a_norm = acc - a_tan * v_hat

        # Propagate state covariance uncertainty so the Boltzmann cone is calibrated
        p_init = pos[None, :] + self.rng.normal(0.0, self.init_pos_sig, size=(K, 3))
        v_init = vel[None, :] + self.rng.normal(0.0, self.init_vel_sig, size=(K, 3))
        a_init = acc[None, :] + self.rng.normal(0.0, self.init_acc_sig, size=(K, 3))

        # Sample stochastic jerk perturbations around damped estimated jerk (ft/s^3)
        j_sigma = 110.0 + 0.25 * np.linalg.norm(self.jerk_est)
        j_noise = self.rng.normal(0.0, j_sigma, size=(K, n_sub, 3))
        j_mean = self.jerk_est[None, :]

        # Vectorized rollout of K candidate trajectories
        p, v, a = p_init, v_init, a_init

        # Energy: softly favors bounded aerodynamic G-loads & smooth turn continuation
        energy = np.zeros(K)
        snapshots: Dict[int, np.ndarray] = {}

        for s in range(1, n_sub + 1):
            decay = np.exp(-0.35 * s * sub_dt)
            j_step = 0.25 * decay * j_mean + j_noise[:, s - 1, :]
            a = np.clip(a * decay + j_step * sub_dt, -10.5 * G_FT_S2, 10.5 * G_FT_S2)
            v = v + a * sub_dt
            p = p + v * sub_dt - 0.5 * a * sub_dt * sub_dt

            v_norm = np.linalg.norm(v, axis=1, keepdims=True)
            v_u = np.where(v_norm > 1.0, v / v_norm, v_hat)
            a_t_s = np.sum(a * v_u, axis=1, keepdims=True)
            a_n_s = a - a_t_s * v_u

            # Gentle Boltzmann prior (avoids collapsing effective sample size to 1)
            energy += 0.04 * np.sum((j_noise[:, s - 1, :] / j_sigma) ** 2, axis=1)
            energy += 0.04 * np.sum(((a_n_s - a_norm) / (G_FT_S2 * 2.0)) ** 2, axis=1)
            snapshots[s] = p.copy()

        # Boltzmann softmax weights
        e_norm = energy - np.min(energy)
        weights = np.exp(-e_norm / max(self.temp, 1e-3))
        weights /= np.sum(weights)

        results: Dict[float, Tuple[np.ndarray, float]] = {}
        for h in horizons_s:
            idx = max(1, min(n_sub, int(round(h / sub_dt))))
            pts = snapshots[idx]
            mean_p = np.sum(pts * weights[:, None], axis=0)
            diffs = pts - mean_p[None, :]
            # Weighted 3D radial 1-sigma spread (ft)
            var_r = np.sum(weights * np.sum(diffs ** 2, axis=1))
            sigma_r = float(np.sqrt(max(var_r, 1e-6)))
            results[h] = (mean_p, sigma_r)
        return results


# ---------------------------------------------------------------------------
# Benchmark Runner
# ---------------------------------------------------------------------------
def run_benchmark() -> List[Dict]:
    maneuvers = ["Linear Intercept", "High-G Break", "Hypersonic Jink", "Cobra Pitch"]
    rng = np.random.default_rng(RNG_SEED)
    rows: List[Dict] = []

    for sensor in SENSORS:
        for m_name in maneuvers:
            truth = generate_maneuver(m_name)
            pos_gt, vel_gt = truth["pos"], truth["vel"]

            # Generate noisy + lagged sensor measurements
            z_pos = np.zeros_like(pos_gt)
            z_vel = np.zeros_like(vel_gt)
            for k in range(STEPS):
                src_k = max(0, k - sensor.lag_steps)
                z_pos[k] = pos_gt[src_k] + rng.normal(0.0, sensor.pos_sigma_ft, 3)
                z_vel[k] = vel_gt[src_k] + rng.normal(0.0, sensor.vel_sigma_fps, 3)

            ekf = SingerEKF(DT, sensor.pos_sigma_ft, sensor.vel_sigma_fps)
            mppi = BoltzmannMPPIPredictor(DT, n_samples=MPPI_SAMPLES, temp=MPPI_TEMP, seed=RNG_SEED)

            ekf_errs = {h: [] for h in HORIZONS_MS}
            ekf_sigs = {h: [] for h in HORIZONS_MS}
            mppi_errs = {h: [] for h in HORIZONS_MS}
            mppi_sigs = {h: [] for h in HORIZONS_MS}

            t_ekf_total = 0.0
            t_mppi_total = 0.0
            burn_in = 100  # 0.5 s filter settle
            max_h_step = max(HORIZON_STEPS)
            eval_steps = 0

            horizons_s = [h / 1000.0 for h in HORIZONS_MS]

            for k in range(STEPS - max_h_step):
                t0 = time.perf_counter()
                ekf.step(z_pos[k], z_vel[k])
                if k >= burn_in and k % 2 == 0:  # evaluate at 100 Hz
                    for h_ms, h_s, h_st in zip(HORIZONS_MS, horizons_s, HORIZON_STEPS):
                        p_hat, sig = ekf.predict_pos(h_s)
                        ekf_errs[h_ms].append(float(np.linalg.norm(p_hat - pos_gt[k + h_st])))
                        ekf_sigs[h_ms].append(sig)
                t_ekf_total += time.perf_counter() - t0

                t1 = time.perf_counter()
                mppi.update_jerk(ekf.x[6:9])
                diag_std = np.sqrt(np.maximum(np.diag(ekf.P), 1e-6))
                mppi.init_pos_sig = diag_std[:3]
                mppi.init_vel_sig = diag_std[3:6]
                mppi.init_acc_sig = diag_std[6:9]
                if k >= burn_in and k % 2 == 0:
                    preds = mppi.predict_horizons(ekf.x[:3], ekf.x[3:6], ekf.x[6:9], horizons_s)
                    for h_ms, h_s, h_st in zip(HORIZONS_MS, horizons_s, HORIZON_STEPS):
                        p_hat, sig = preds[h_s]
                        mppi_errs[h_ms].append(float(np.linalg.norm(p_hat - pos_gt[k + h_st])))
                        mppi_sigs[h_ms].append(sig)
                    eval_steps += 1
                t_mppi_total += time.perf_counter() - t1

            for h_ms in HORIZONS_MS:
                ee = np.array(ekf_errs[h_ms])
                es = np.array(ekf_sigs[h_ms])
                me = np.array(mppi_errs[h_ms])
                ms = np.array(mppi_sigs[h_ms])

                ekf_rms = float(np.sqrt(np.mean(ee ** 2)))
                mppi_rms = float(np.sqrt(np.mean(me ** 2)))
                delta_pct = ((mppi_rms - ekf_rms) / ekf_rms) * 100.0

                rows.append({
                    "sensor": sensor.name,
                    "maneuver": m_name,
                    "horizon_ms": h_ms,
                    "ekf_rms_ft": ekf_rms,
                    "ekf_p95_ft": float(np.percentile(ee, 95)),
                    "ekf_1sig_ft": float(np.mean(es)),
                    "ekf_cov_2sig_pct": float(np.mean(ee <= 2.0 * es) * 100.0),
                    "mppi_rms_ft": mppi_rms,
                    "mppi_p95_ft": float(np.percentile(me, 95)),
                    "mppi_1sig_ft": float(np.mean(ms)),
                    "mppi_cov_2sig_pct": float(np.mean(me <= 2.0 * ms) * 100.0),
                    "delta_pct": delta_pct,
                    "ekf_us_per_eval": (t_ekf_total / max(1, eval_steps)) * 1e6,
                    "mppi_us_per_eval": (t_mppi_total / max(1, eval_steps)) * 1e6,
                })
    return rows


def plot_results(rows: List[Dict], out_png: str) -> None:
    maneuvers = ["Linear Intercept", "High-G Break", "Hypersonic Jink", "Cobra Pitch"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    fig.patch.set_facecolor("#0b1220")

    for ax, sensor in zip(axes, SENSORS):
        ax.set_facecolor("#0f172a")
        sub = [r for r in rows if r["sensor"] == sensor.name and r["horizon_ms"] == 200]
        x = np.arange(len(maneuvers))
        w = 0.36
        ekf_vals = [next(r["ekf_rms_ft"] for r in sub if r["maneuver"] == m) for m in maneuvers]
        mppi_vals = [next(r["mppi_rms_ft"] for r in sub if r["maneuver"] == m) for m in maneuvers]

        b1 = ax.bar(x - w / 2, ekf_vals, w, label="Singer EKF Baseline", color="#ef4444", alpha=0.88)
        b2 = ax.bar(x + w / 2, mppi_vals, w, label=f"Boltzmann MPPI (K={MPPI_SAMPLES})", color="#06b6d4", alpha=0.88)

        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + max(ekf_vals) * 0.02, f"{h:.1f}",
                    ha="center", va="bottom", color="#e2e8f0", fontsize=7.5, fontweight="bold")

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
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    fig.suptitle("Project CHRONOS Phase 1 Benchmark: Singer EKF vs. Stochastic Boltzmann MPPI (850 mph 6-DOF-Style Maneuvers)",
                 color="#38bdf8", fontsize=11.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    rows = run_benchmark()
    plot_results(rows, "artifacts/file_generation/ttl=63d/output/chronos_benchmark_results.png")
    with open("artifacts/file_generation/ttl=63d/output/chronos_benchmark_results.json", "w") as f:
        json.dump(rows, f, indent=2)

    print(f"{'Sensor':<30} | {'Maneuver':<16} | {'H(ms)':>5} | {'EKF RMS':>8} | {'MPPI RMS':>8} | {'Delta':>7} | {'EKF 2σ':>6} | {'MPPI 2σ':>7} | {'EKF µs':>7} | {'MPPI µs':>7}")
    print("-" * 124)
    for r in rows:
        print(
            f"{r['sensor']:<30} | {r['maneuver']:<16} | {r['horizon_ms']:>5d} | "
            f"{r['ekf_rms_ft']:>7.2f}f | {r['mppi_rms_ft']:>7.2f}f | {r['delta_pct']:>+6.1f}% | "
            f"{r['ekf_cov_2sig_pct']:>5.1f}% | {r['mppi_cov_2sig_pct']:>6.1f}% | "
            f"{r['ekf_us_per_eval']:>6.0f} | {r['mppi_us_per_eval']:>6.0f}"
        )


if __name__ == "__main__":
    main()
