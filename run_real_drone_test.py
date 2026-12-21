#!/usr/bin/env python3
"""
Real-Video Pixel Angle Extraction Test on Pexels Drone Clip (DJI Mavic 3 Enterprise)
File: drone_sample_38986407.mp4 (1920x1080, 30 fps, 240 frames)

Tracks the bright light-gray front-right arm ("MAVIC 3 ENTERPRISE") against the
dark vertical-slat background using sub-pixel vertical centroiding + weighted
least-squares line fitting, then tests the same REAL camera frames downsampled
to 36 px, 18 px, 8 px, and 4 px arm lengths to measure real-pixel angle error
against the 0.4° Project CHRONOS threshold.
"""

from __future__ import annotations

import json
import os
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt

VIDEO_PATH = "artifacts/file_generation/ttl=63d/output/drone_sample_38986407.mp4"
OUT_PNG = "artifacts/file_generation/ttl=63d/output/drone_real_pixel_results.png"
OUT_JSON = "artifacts/file_generation/ttl=63d/output/drone_real_pixel_results.json"

# Right front arm ROI on 1920x1080 frame (y:460-720, x:1060-1560)
# Covers the straight section of the "MAVIC 3 ENTERPRISE" arm well away from prop & body
X0, Y0, X1, Y1 = 1090, 480, 1510, 680  # 420x200 px ROI
START_FRAME = 60
END_FRAME = 239


def extract_arm_angle_bright_on_dark(roi_gray: np.ndarray) -> float:
    """
    Sub-pixel angle estimator for a bright arm silhouetted over a dark background:
      1. Contrast-normalizes the ROI (robust to slow exposure drift).
      2. Subtracts the per-column dark slat background estimated from top/bottom margins.
      3. Computes intensity-weighted vertical centroid per column on the bright arm band.
      4. Fits a weighted least-squares line y(x) = m*x + b and returns atan(m) in deg.
    """
    h, w = roi_gray.shape
    f = roi_gray.astype(np.float32)

    p_lo, p_hi = np.percentile(f, [5, 95])
    if p_hi - p_lo < 8.0:
        return 0.0
    fn = np.clip((f - p_lo) / (p_hi - p_lo), 0.0, 1.0)

    # Top and bottom 12% margins represent pure dark vertical-slat background
    margin = max(2, int(round(h * 0.14)))
    bg_samples = np.concatenate([fn[:margin, :], fn[-margin:, :]], axis=0)
    bg_col = np.median(bg_samples, axis=0, keepdims=True)
    mask = np.clip(fn - bg_col, 0.0, 1.0)

    # Slight horizontal exclusion avoids edge artifacts
    pad = max(1, int(round(w * 0.05)))
    ys = np.arange(h, dtype=np.float32)

    xs_fit = []
    ys_fit = []
    ws_fit = []
    for x in range(pad, w - pad):
        col = mask[:, x]
        peak = float(np.max(col))
        if peak < 0.25:
            continue
        col_w = np.where(col > peak * 0.55, col, 0.0)
        mass = float(np.sum(col_w))
        if mass < 0.05:
            continue
        yc = float(np.sum(ys * col_w) / mass)
        xs_fit.append(float(x))
        ys_fit.append(yc)
        ws_fit.append(mass)

    if len(xs_fit) < 2:
        return 0.0

    xa = np.array(xs_fit)
    ya = np.array(ys_fit)
    wa = np.array(ws_fit)
    ws = np.sum(wa)
    xm = np.sum(wa * xa) / ws
    ym = np.sum(wa * ya) / ws
    denom = np.sum(wa * (xa - xm) ** 2)
    if denom < 1e-6:
        return 0.0
    slope = np.sum(wa * (xa - xm) * (ya - ym)) / denom
    return float(np.rad2deg(np.arctan(slope)))


def lowpass(sig: np.ndarray, fps: float, cutoff_hz: float = 4.0) -> np.ndarray:
    wn = min(0.92, cutoff_hz / (0.5 * fps))
    b, a = butter(3, wn, btype="low")
    return filtfilt(b, a, sig)


def highpass_jitter(sig: np.ndarray, fps: float, cutoff_hz: float = 4.0) -> float:
    smooth = lowpass(sig, fps, cutoff_hz)
    return float(np.sqrt(np.mean((sig[8:-8] - smooth[8:-8]) ** 2)))


def main() -> None:
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    rois = []
    mid_vis = None
    cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
    for idx in range(START_FRAME, min(END_FRAME + 1, n_total)):
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rois.append(gray[Y0:Y1, X0:X1].copy())
        if idx == 120:
            mid_vis = frame.copy()
    cap.release()

    n_frames = len(rois)
    t = np.arange(n_frames) / fps

    # Native 1080p ROI (~420 px wide arm segment)
    tiers = [
        ("Native 1080p (~420 px)", X1 - X0),
        ("Close-Up (36 px)", 36),
        ("Mid-Range (18 px)", 18),
        ("Far (8 px)", 8),
        ("Tiny Distant (4 px)", 4),
    ]

    raw_curves = {}
    for label, target_w in tiers:
        vals = np.zeros(n_frames)
        for k, roi in enumerate(rois):
            if target_w < roi.shape[1]:
                scale = target_w / roi.shape[1]
                target_h = max(3, int(round(roi.shape[0] * scale)))
                small = cv2.resize(roi, (target_w, target_h), interpolation=cv2.INTER_AREA)
                vals[k] = extract_arm_angle_bright_on_dark(small)
            else:
                vals[k] = extract_arm_angle_bright_on_dark(roi)
        raw_curves[label] = vals

    ref_label = tiers[0][0]
    ref_raw = raw_curves[ref_label]
    ref_mean = float(np.mean(ref_raw))
    ref_std = float(np.std(ref_raw))
    ref_hp_rms = highpass_jitter(ref_raw, fps, cutoff_hz=4.0)
    ref_filt = lowpass(ref_raw, fps, cutoff_hz=4.0)

    sl = slice(8, -8)
    summary = []
    filt_curves = {}
    for label, target_w in tiers:
        raw = raw_curves[label]
        # Remove constant scale/crop zero-point bias relative to native reference
        raw_cal = raw - np.mean(raw - ref_raw)
        filt = lowpass(raw_cal, fps, cutoff_hz=4.0)
        filt_curves[label] = (raw_cal, filt)

        if label == ref_label:
            summary.append({
                "tier": label,
                "arm_px": target_w,
                "mean_angle_deg": ref_mean,
                "total_std_deg": ref_std,
                "hf_jitter_rms_deg": ref_hp_rms,
                "raw_rms_vs_ref_deg": 0.0,
                "filt_rms_vs_ref_deg": 0.0,
                "filt_p95_vs_ref_deg": 0.0,
                "passes_04deg": ref_hp_rms <= 0.4,
            })
        else:
            raw_err = raw_cal[sl] - ref_raw[sl]
            filt_err = filt[sl] - ref_filt[sl]
            raw_rms = float(np.sqrt(np.mean(raw_err ** 2)))
            filt_rms = float(np.sqrt(np.mean(filt_err ** 2)))
            p95 = float(np.percentile(np.abs(filt_err), 95))
            hp_j = highpass_jitter(raw_cal, fps, cutoff_hz=4.0)
            summary.append({
                "tier": label,
                "arm_px": target_w,
                "mean_angle_deg": float(np.mean(raw)),
                "total_std_deg": float(np.std(raw)),
                "hf_jitter_rms_deg": hp_j,
                "raw_rms_vs_ref_deg": raw_rms,
                "filt_rms_vs_ref_deg": filt_rms,
                "filt_p95_vs_ref_deg": p95,
                "passes_04deg": filt_rms <= 0.4,
            })

    with open(OUT_JSON, "w") as f:
        json.dump({
            "video": os.path.basename(VIDEO_PATH),
            "resolution": "1920x1080",
            "fps": fps,
            "frames_analyzed": n_frames,
            "roi_xyxy": [X0, Y0, X1, Y1],
            "reference_arm_angle_deg": ref_mean,
            "threshold_deg": 0.4,
            "results": summary,
        }, f, indent=2)

    # Console table
    print(f"Analyzed {n_frames} frames ({START_FRAME}..{START_FRAME+n_frames-1}) @ {fps:.1f} fps | ROI={X1-X0}x{Y1-Y0} px")
    print(f"Native arm angle: mean={ref_mean:.3f} deg | total SD={ref_std:.3f} deg | HF jitter (>4 Hz)={ref_hp_rms:.3f} deg")
    print("-" * 88)
    print(f"{'Tier':<24} {'Arm px':>6} {'HF Jitter':>10} {'Raw RMS':>9} {'Filt RMS':>9} {'P95':>8} {'<=0.4°?':>8}")
    for r in summary:
        tag = "PASS" if r["passes_04deg"] else "FAIL"
        print(f"{r['tier']:<24} {r['arm_px']:>6d} {r['hf_jitter_rms_deg']:>9.3f}° {r['raw_rms_vs_ref_deg']:>8.3f}° {r['filt_rms_vs_ref_deg']:>8.3f}° {r['filt_p95_vs_ref_deg']:>7.3f}° {tag:>8}")

    # Plot 3-panel summary figure
    fig = plt.figure(figsize=(14, 5.2), facecolor="#0b0f19")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.35, 1.05], wspace=0.28)

    # Panel 1: ROI on real frame 120
    ax0 = fig.add_subplot(gs[0])
    crop_vis = mid_vis[340:780, 960:1660].copy()
    cv2.rectangle(crop_vis, (X0 - 960, Y0 - 340), (X1 - 960, Y1 - 340), (56, 224, 150), 3)
    ax0.imshow(cv2.cvtColor(crop_vis, cv2.COLOR_BGR2RGB))
    ax0.set_title("Real Frame #120 + Tracked Arm ROI", color="#f8fafc", fontsize=11, pad=8)
    ax0.axis("off")

    # Panel 2: Time series angle trace
    ax1 = fig.add_subplot(gs[1], facecolor="#111827")
    t_sl = t[sl]
    ax1.plot(t_sl, ref_raw[sl] - ref_mean, color="#e2e8f0", lw=1.6, label="Native 1080p (~420 px)")
    ax1.plot(t_sl, filt_curves["Close-Up (36 px)"][1][sl] - ref_mean, color="#34d399", lw=1.4, label="36 px (4 Hz filt)")
    ax1.plot(t_sl, filt_curves["Mid-Range (18 px)"][1][sl] - ref_mean, color="#fbbf24", lw=1.3, alpha=0.9, label="18 px (4 Hz filt)")
    ax1.plot(t_sl, filt_curves["Far (8 px)"][1][sl] - ref_mean, color="#f87171", lw=1.2, alpha=0.85, label="8 px (4 Hz filt)")
    ax1.set_title("Measured Arm Angle Variation (Zero-Centered)", color="#f8fafc", fontsize=11, pad=8)
    ax1.set_xlabel("Time (s)", color="#cbd5e1", fontsize=10)
    ax1.set_ylabel("Angle Delta (deg)", color="#cbd5e1", fontsize=10)
    ax1.tick_params(colors="#cbd5e1")
    ax1.grid(color="#334155", alpha=0.45, linestyle="--")
    ax1.legend(loc="best", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    # Panel 3: Filtered RMS Error vs 0.4° Threshold
    ax2 = fig.add_subplot(gs[2], facecolor="#111827")
    plot_rows = summary[1:]  # downsampled tiers vs native ref
    names = [r["tier"].replace(" (", "\n(") for r in plot_rows]
    vals = [r["filt_rms_vs_ref_deg"] for r in plot_rows]
    colors = ["#34d399" if v <= 0.4 else "#f87171" for v in vals]
    bars = ax2.bar(names, vals, color=colors, width=0.58, edgecolor="#e2e8f0", linewidth=0.5)
    ax2.axhline(0.4, color="#38bdf8", lw=1.6, linestyle="--", label="0.4° Threshold")
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.3f}°", ha="center", va="bottom", color="#f8fafc", fontsize=9, fontweight="bold")
    ax2.set_title("Real-Pixel Filtered RMS vs. Native Ref", color="#f8fafc", fontsize=11, pad=8)
    ax2.set_ylabel("RMS Error (deg)", color="#cbd5e1", fontsize=10)
    ax2.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax2.set_ylim(0, max(vals) * 1.28 + 0.1)
    ax2.grid(axis="y", color="#334155", alpha=0.45, linestyle="--")
    ax2.legend(loc="upper left", fontsize=8.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    fig.suptitle(
        "Project CHRONOS — Real-Pixel Drone Footage Test (DJI Mavic 3 Enterprise, 1080p @ 30 fps)",
        color="#f8fafc", fontsize=13, fontweight="bold", y=0.99
    )
    plt.subplots_adjust(top=0.86, bottom=0.14, left=0.04, right=0.98)
    fig.savefig(OUT_PNG, dpi=180, facecolor="#0b0f19")
    print(f"Saved chart -> {OUT_PNG}")
    print(f"Saved JSON  -> {OUT_JSON}")


if __name__ == "__main__":
    main()
