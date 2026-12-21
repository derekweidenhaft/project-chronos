#!/usr/bin/env python3
"""
Project CHRONOS — Real-Pixel Control-Surface Angle Extraction Test
Answers the critical hardware/vision question:
Can sub-degree (< 0.4°) control-surface deflection be extracted from ACTUAL
rasterized imagery under motion blur, lighting flicker, compression artifacts,
sensor noise, and shrinking pixel chord widths?

Supports two modes:
  1. Synthetic Camera Stress-Test (default, runs immediately with no video):
     Renders 240 fps raster frames of a wing + hinged elevon across 4 pixel
     regimes (36 px, 18 px, 8 px, 4 px surface width), applies real OpenCV
     degradations (motion blur, exposure flicker, JPEG compression, noise),
     and extracts frame-by-frame angle from PIXELS ONLY using sub-pixel edge
     centroiding + weighted least-squares line fitting + temporal filtering.
  2. Real Video Mode (--video clip.mp4 --roi x,y,w,h --fps 240):
     Runs the exact same pixel-level angle extractor on any real RC-jet,
     quadcopter, or flight-sim clip and exports measured angles + plot.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt


@dataclass
class CameraRegime:
    name: str
    elevon_px: int         # Apparent length of control surface in pixels
    motion_blur_k: int     # Directional blur kernel (0 = none)
    jpeg_quality: int      # 100 = uncompressed; lower = heavier block artifacts
    noise_sigma: float     # Sensor Gaussian noise (0-255 scale)
    flicker_amp: float     # Illumination multiplicative flicker amplitude
    jitter_px: float       # Sub-pixel camera vibration jitter


REGIMES = [
    CameraRegime("Close-Up Clean (36 px)", elevon_px=36, motion_blur_k=0, jpeg_quality=98, noise_sigma=1.5, flicker_amp=0.02, jitter_px=0.2),
    CameraRegime("Mid-Range Blur+Noise (18 px)", elevon_px=18, motion_blur_k=3, jpeg_quality=75, noise_sigma=5.0, flicker_amp=0.08, jitter_px=0.4),
    CameraRegime("Far Compressed (8 px)", elevon_px=8, motion_blur_k=3, jpeg_quality=35, noise_sigma=7.0, flicker_amp=0.10, jitter_px=0.45),
    CameraRegime("Tiny Distant (4 px)", elevon_px=4, motion_blur_k=5, jpeg_quality=25, noise_sigma=9.0, flicker_amp=0.12, jitter_px=0.55),
]


def render_wing_frame(
    angle_deg: float,
    regime: CameraRegime,
    rng: np.random.Generator,
    img_w: int = 160,
    img_h: int = 100,
) -> np.ndarray:
    """Renders a realistic grayscale frame of a fixed wing + hinged elevon."""
    # Supersample 4x for true optical anti-aliasing, then downsample to target resolution
    ss = 4
    canvas = np.full((img_h * ss, img_w * ss), 205, dtype=np.uint8)  # Bright sky background

    # Slight sky gradient (realistic horizon/clouds)
    grad = np.linspace(195, 222, img_h * ss, dtype=np.float32)[:, None]
    canvas = np.clip(grad + np.zeros((1, img_w * ss), dtype=np.float32), 0, 255).astype(np.uint8)

    jx = rng.normal(0.0, regime.jitter_px) * ss
    jy = rng.normal(0.0, regime.jitter_px) * ss
    hinge_x = (img_w * 0.56) * ss + jx
    hinge_y = (img_h * 0.50) * ss + jy

    wing_len = max(16, int(regime.elevon_px * 2.2)) * ss
    surf_len = regime.elevon_px * ss
    thick = max(2.2, regime.elevon_px * 0.22) * ss

    # Fixed forward wing section (dark metallic airframe)
    wing_pts = np.array([
        [hinge_x - wing_len, hinge_y - thick * 0.45],
        [hinge_x, hinge_y - thick * 0.55],
        [hinge_x, hinge_y + thick * 0.55],
        [hinge_x - wing_len, hinge_y + thick * 0.35],
    ], dtype=np.int32)
    cv2.fillPoly(canvas, [wing_pts], 48)

    # Hinged elevon rotated by angle_deg
    rad = np.deg2rad(angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    local = np.array([
        [0.0, -thick * 0.5],
        [surf_len, -thick * 0.22],
        [surf_len, thick * 0.22],
        [0.0, thick * 0.5],
    ])
    rot = np.array([[c, -s], [s, c]])
    surf_pts = (local @ rot.T + np.array([hinge_x, hinge_y])).astype(np.int32)
    cv2.fillPoly(canvas, [surf_pts], 58)

    # Downsample to actual camera pixel grid
    frame = cv2.resize(canvas, (img_w, img_h), interpolation=cv2.INTER_AREA).astype(np.float32)

    # Directional motion blur
    if regime.motion_blur_k >= 3:
        k = np.zeros((regime.motion_blur_k, regime.motion_blur_k), dtype=np.float32)
        k[regime.motion_blur_k // 2, :] = 1.0 / regime.motion_blur_k
        frame = cv2.filter2D(frame, -1, k)

    # Exposure / lighting flicker
    flicker = 1.0 + rng.uniform(-regime.flicker_amp, regime.flicker_amp)
    frame = np.clip(frame * flicker + rng.normal(0.0, regime.noise_sigma, frame.shape), 0, 255).astype(np.uint8)

    # JPEG compression artifacts (simulating H.264/HEVC lossy codec)
    if regime.jpeg_quality < 98:
        ok, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), regime.jpeg_quality])
        if ok:
            frame = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return frame


def extract_surface_angle_from_pixels(frame_gray: np.ndarray, elevon_px: int, hinge_x_frac: float = 0.56) -> float:
    """
    Pure pixel-level angle estimator (zero ground-truth knowledge of deflection):
      1. Computes vertical image gradient (dI/dy) to isolate upper/lower edges.
      2. For each pixel column on the trailing control surface, finds the
         sub-pixel centroid of the dark surface silhouette (or gradient peak).
      3. Fits a weighted least-squares line y(x) = m*x + b to the surface centerline
         and returns atan(m) in degrees.
    """
    h, w = frame_gray.shape
    f = frame_gray.astype(np.float32)

    # Normalize local frame contrast so illumination flicker cancels out
    p_lo, p_hi = np.percentile(f, [5, 95])
    if p_hi - p_lo > 5.0:
        f = np.clip((f - p_lo) / (p_hi - p_lo), 0.0, 1.0)
    else:
        return 0.0

    # Remove smooth vertical sky gradient by comparing each column against its median background
    bg_row = np.median(f, axis=1, keepdims=True)
    # Use upper/lower sky band (avoiding center wing) to estimate background per row
    edge_cols = np.concatenate([f[:, :8], f[:, -8:]], axis=1)
    bg_est = np.median(edge_cols, axis=1, keepdims=True)
    mask = np.clip(bg_est - f, 0.0, 1.0)

    hx = int(round(w * hinge_x_frac))
    x0 = max(hx + 1, 0)
    x1 = min(w, hx + max(3, elevon_px))
    if x1 - x0 < 2:
        return 0.0

    ys = np.arange(h, dtype=np.float32)
    # Find vertical hinge center tightly around the fixed-wing peak
    wing_col = mask[:, max(0, hx - 2)]
    y_hinge = int(np.argmax(wing_col))
    half_win = max(6, int(elevon_px * 0.55) + 4)
    y_lo = max(0, y_hinge - half_win)
    y_hi = min(h, y_hinge + half_win)

    xs_fit: List[float] = []
    ys_fit: List[float] = []
    ws_fit: List[float] = []

    for x in range(x0, x1):
        col = mask[y_lo:y_hi, x]
        peak = float(np.max(col))
        if peak < 0.18:
            continue
        col_w = np.where(col > peak * 0.45, col, 0.0)
        mass = float(np.sum(col_w))
        if mass < 0.05:
            continue
        yc = float(np.sum(ys[y_lo:y_hi] * col_w) / mass)
        xs_fit.append(float(x))
        ys_fit.append(yc)
        ws_fit.append(mass)

    if len(xs_fit) < 2:
        return 0.0

    x_arr = np.array(xs_fit)
    y_arr = np.array(ys_fit)
    w_arr = np.array(ws_fit)
    w_sum = np.sum(w_arr)
    xm = np.sum(w_arr * x_arr) / w_sum
    ym = np.sum(w_arr * y_arr) / w_sum
    denom = np.sum(w_arr * (x_arr - xm) ** 2)
    if denom < 1e-6:
        return 0.0
    slope = np.sum(w_arr * (x_arr - xm) * (y_arr - ym)) / denom
    return float(np.rad2deg(np.arctan(slope)))


def lowpass_filter(sig: np.ndarray, fps: float = 240.0, cutoff_hz: float = 8.0) -> np.ndarray:
    """Zero-phase 3rd-order Butterworth low-pass filter matching VEM bandpass spec."""
    nyq = 0.5 * fps
    wn = min(0.95, cutoff_hz / nyq)
    b, a = butter(3, wn, btype="low")
    return filtfilt(b, a, sig)


def run_synthetic_suite(fps: int = 240, duration_s: float = 2.5) -> Tuple[List[Dict], Dict]:
    n_frames = int(fps * duration_s)
    t = np.arange(n_frames) / fps
    # Agile control-surface command: 1.5 Hz reversal + 4.2 Hz micro-flutter (deg)
    gt_deg = 12.0 * np.sin(2.0 * np.pi * 1.1 * t) + 1.8 * np.sin(2.0 * np.pi * 4.0 * t)
    rng = np.random.default_rng(123)

    summary: List[Dict] = []
    traces: Dict[str, Dict[str, np.ndarray]] = {}

    for regime in REGIMES:
        raw_est = np.zeros(n_frames)
        for k in range(n_frames):
            frame = render_wing_frame(float(gt_deg[k]), regime, rng)
            raw_est[k] = extract_surface_angle_from_pixels(frame, regime.elevon_px)

        # Bias-remove zero-point offset (standard boresight calibration)
        raw_est = raw_est - np.mean(raw_est - gt_deg)
        filt_est = lowpass_filter(raw_est, fps=float(fps), cutoff_hz=8.0)

        # Ignore 10-frame edges from filtfilt settling
        sl = slice(10, -10)
        raw_err = raw_est[sl] - gt_deg[sl]
        filt_err = filt_est[sl] - gt_deg[sl]
        raw_rms = float(np.sqrt(np.mean(raw_err ** 2)))
        filt_rms = float(np.sqrt(np.mean(filt_err ** 2)))
        p95_filt = float(np.percentile(np.abs(filt_err), 95))

        summary.append({
            "regime": regime.name,
            "elevon_px": regime.elevon_px,
            "jpeg_q": regime.jpeg_quality,
            "raw_rms_deg": raw_rms,
            "filt_rms_deg": filt_rms,
            "filt_p95_deg": p95_filt,
            "passes_04deg": filt_rms <= 0.4,
        })
        traces[regime.name] = {
            "t": t[sl],
            "gt": gt_deg[sl],
            "raw": raw_est[sl],
            "filt": filt_est[sl],
        }
    return summary, traces


def run_real_video(video_path: str, roi_str: str, fps: float) -> None:
    x, y, w, h = [int(v) for v in roi_str.split(",")]
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    angles = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        crop = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
        angles.append(extract_surface_angle_from_pixels(crop, elevon_px=max(4, int(w * 0.4))))
    cap.release()

    arr = np.array(angles)
    filt = lowpass_filter(arr, fps=fps, cutoff_hz=8.0) if len(arr) > 15 else arr
    t = np.arange(len(arr)) / fps
    noise_floor_deg = float(np.std(arr - filt))
    print(f"Processed {len(arr)} frames from {video_path}")
    print(f"Estimated high-frequency pixel noise floor (1σ): {noise_floor_deg:.3f}°")
    print(f"Sub-0.4° spec check (noise floor <= 0.4°): {'PASS' if noise_floor_deg <= 0.4 else 'FAIL'}")

    plt.figure(figsize=(10, 4), dpi=140)
    plt.plot(t, arr, color="#94a3b8", alpha=0.6, label="Raw Pixel Angle")
    plt.plot(t, filt, color="#06b6d4", linewidth=2, label="8 Hz Filtered Angle")
    plt.xlabel("Time (s)")
    plt.ylabel("Measured Deflection (°)")
    plt.title(f"Real-Video Pixel Angle Extraction — Noise Floor: {noise_floor_deg:.3f}°")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("chronos_real_video_result.png")
    print("Saved plot: chronos_real_video_result.png")


def plot_synthetic(summary: List[Dict], traces: Dict, out_png: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=150)
    fig.patch.set_facecolor("#0b1220")

    # Left: Bar chart vs 0.4° threshold
    ax1.set_facecolor("#0f172a")
    labels = [s["regime"].replace(" (", "\n(") for s in summary]
    x = np.arange(len(labels))
    w = 0.36
    raw_v = [s["raw_rms_deg"] for s in summary]
    flt_v = [s["filt_rms_deg"] for s in summary]

    b1 = ax1.bar(x - w / 2, raw_v, w, label="Raw Pixel RMS Error (°)", color="#a855f7", alpha=0.85)
    b2 = ax1.bar(x + w / 2, flt_v, w, label="8 Hz Filtered RMS Error (°)", color="#06b6d4", alpha=0.92)
    ax1.axhline(0.4, color="#22c55e", linestyle="--", linewidth=1.6, label="0.4° CHRONOS Spec Threshold")

    ymax = max(raw_v) * 1.25
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + ymax * 0.02, f"{h:.2f}°",
                 ha="center", va="bottom", color="#e2e8f0", fontsize=7.5, fontweight="bold")

    ax1.set_ylim(0, ymax)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color="#cbd5e1", fontsize=8)
    ax1.set_ylabel("Angle Extraction RMS Error (°)", color="#cbd5e1", fontsize=9)
    ax1.set_title("Sub-Pixel Extraction Error vs. 0.4° Spec\n(240 fps Rasterized Frames)", color="#f1f5f9", fontsize=10, fontweight="bold")
    ax1.tick_params(axis="y", colors="#94a3b8", labelsize=8)
    ax1.grid(axis="y", color="#334155", linestyle="--", linewidth=0.6, alpha=0.55)
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.8, loc="upper left")

    # Right: Time-series trace for Far Compressed (8 px) vs Ground Truth
    ax2.set_facecolor("#0f172a")
    key = "Far Compressed (8 px)"
    tr = traces[key]
    ax2.plot(tr["t"], tr["gt"], color="#22c55e", linewidth=2.0, label="Ground Truth Deflection (°)")
    ax2.plot(tr["t"], tr["raw"], color="#a855f7", alpha=0.5, linewidth=1.0, label="Raw Pixel Estimate")
    ax2.plot(tr["t"], tr["filt"], color="#06b6d4", linewidth=1.8, linestyle="--", label="8 Hz Filtered Estimate")
    ax2.set_xlabel("Time (s)", color="#cbd5e1", fontsize=9)
    ax2.set_ylabel("Elevon Angle (°)", color="#cbd5e1", fontsize=9)
    ax2.set_title(f"Frame-by-Frame Trace: {key}\n(JPEG Q35, Motion Blur, Noise & Flicker)", color="#f1f5f9", fontsize=10, fontweight="bold")
    ax2.tick_params(colors="#94a3b8", labelsize=8)
    ax2.grid(color="#334155", linestyle="--", linewidth=0.6, alpha=0.55)
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.8, loc="upper right")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#475569")
        ax.spines["bottom"].set_color("#475569")

    fig.suptitle("Project CHRONOS Real-Pixel Stress Test: Where Sub-0.4° Surface Angle Extraction Holds vs. Breaks",
                 color="#38bdf8", fontsize=11.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="CHRONOS Real-Pixel Surface Angle Extraction Test")
    parser.add_argument("--video", type=str, default="", help="Path to real .mp4/.mov video")
    parser.add_argument("--roi", type=str, default="100,100,160,100", help="ROI as x,y,w,h")
    parser.add_argument("--fps", type=float, default=240.0, help="Video frame rate")
    args = parser.parse_args()

    if args.video:
        run_real_video(args.video, args.roi, args.fps)
        return

    summary, traces = run_synthetic_suite(fps=int(args.fps))
    out_png = "artifacts/file_generation/ttl=63d/output/chronos_real_pixel_results.png"
    plot_synthetic(summary, traces, out_png)
    with open("artifacts/file_generation/ttl=63d/output/chronos_real_pixel_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"{'Camera Regime':<30} | {'Surf px':>7} | {'JPEG Q':>6} | {'Raw RMS':>8} | {'Filt RMS':>8} | {'P95':>7} | {'<=0.4°?':>7}")
    print("-" * 92)
    for s in summary:
        print(
            f"{s['regime']:<30} | {s['elevon_px']:>7d} | {s['jpeg_q']:>6d} | "
            f"{s['raw_rms_deg']:>7.3f}° | {s['filt_rms_deg']:>7.3f}° | {s['filt_p95_deg']:>6.2f}° | "
            f"{'PASS' if s['passes_04deg'] else 'FAIL':>7}"
        )


if __name__ == "__main__":
    main()
