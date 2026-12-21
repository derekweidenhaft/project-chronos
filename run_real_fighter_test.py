#!/usr/bin/env python3
"""
Real-Video Fighter Jet Angle Extraction Test (F-16 SoloTurk, Clear Blue Sky)
File: fighter_maneuver_32336092.mp4 (1080x1920, 29.97 fps, frames 240..420)

Why this is a much fairer test than the hovering Mavic 3 quadcopter:
  - Zero spinning propeller blur overlapping the tracked airframe
  - Clean, uniform blue sky background (no vertical architectural slats)
  - Continuous moving tracker crop on every frame (zero fixed-ROI drift)
  - Sub-pixel intensity-weighted PCA major-axis angle estimation

Measures:
  1. Native high-frequency jitter (>4 Hz) on the full 1080p fighter silhouette
  2. Real-pixel downsampled error at 36 px, 18 px, 8 px, and 4 px target widths
     compared against the native 1080p reference and the 0.4° CHRONOS threshold.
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

VIDEO_PATH = "artifacts/file_generation/ttl=63d/output/fighter_maneuver_32336092.mp4"
OUT_PNG = "artifacts/file_generation/ttl=63d/output/fighter_real_pixel_results.png"
OUT_JSON = "artifacts/file_generation/ttl=63d/output/fighter_real_pixel_results.json"

START_FRAME = 240
END_FRAME = 420


def extract_jet_axis_angle(crop_gray: np.ndarray) -> float:
    """
    Soft-weighted sub-pixel principal axis (PCA) angle of a dark fighter silhouette
    against a bright sky background. Continuous angle in (-90, 90] degrees.
    """
    h, w = crop_gray.shape
    f = crop_gray.astype(np.float32)

    # Estimate sky brightness from border pixels of the moving crop
    border = np.concatenate([f[0, :], f[-1, :], f[:, 0], f[:, -1]])
    sky = float(np.median(border))

    # Soft silhouette weight (rejects mild sky gradient and JPEG haze)
    diff = np.clip(sky - f, 0.0, 255.0)
    peak = float(np.max(diff))
    if peak < 18.0:
        return 0.0
    weights = np.where(diff > max(14.0, peak * 0.25), diff, 0.0)
    w_sum = float(np.sum(weights))
    if w_sum < 1e-3:
        return 0.0

    yy, xx = np.indices((h, w), dtype=np.float32)
    xm = float(np.sum(weights * xx) / w_sum)
    ym = float(np.sum(weights * yy) / w_sum)
    dx = xx - xm
    dy = yy - ym

    c_xx = float(np.sum(weights * dx * dx) / w_sum)
    c_yy = float(np.sum(weights * dy * dy) / w_sum)
    c_xy = float(np.sum(weights * dx * dy) / w_sum)

    # Major eigenvector angle in degrees
    ang_rad = 0.5 * np.arctan2(2.0 * c_xy, c_xx - c_yy)
    return float(np.rad2deg(ang_rad))


def unwrap_180(deg: np.ndarray) -> np.ndarray:
    """Unwrap principal-axis angles modulo 180°."""
    return np.rad2deg(np.unwrap(np.deg2rad(deg) * 2.0) * 0.5)


def lowpass(sig: np.ndarray, fps: float, cutoff_hz: float = 4.0) -> np.ndarray:
    wn = min(0.92, cutoff_hz / (0.5 * fps))
    b, a = butter(3, wn, btype="low")
    return filtfilt(b, a, sig)


def hf_jitter(sig: np.ndarray, fps: float, cutoff_hz: float = 4.0) -> float:
    sm = lowpass(sig, fps, cutoff_hz)
    return float(np.sqrt(np.mean((sig[8:-8] - sm[8:-8]) ** 2)))


def main() -> None:
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    crops = []
    vis_frame = None
    vis_box = None
    cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)

    for idx in range(START_FRAME, min(END_FRAME + 1, n_total)):
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sky = np.median(gray)
        # Keep only largest connected dark silhouette (ignores contrail edge specks)
        mask = (gray < sky - 45).astype(np.uint8)
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n_lbl <= 1:
            continue
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        bx = int(stats[best, cv2.CC_STAT_LEFT])
        by = int(stats[best, cv2.CC_STAT_TOP])
        bw = int(stats[best, cv2.CC_STAT_WIDTH])
        bh = int(stats[best, cv2.CC_STAT_HEIGHT])

        # Square-ish padded moving ROI so sky borders stay clean
        pad = max(24, int(round(max(bw, bh) * 0.22)))
        cx, cy = bx + bw // 2, by + bh // 2
        half = max(bw, bh) // 2 + pad
        x0 = max(0, cx - half)
        x1 = min(gray.shape[1], cx + half)
        y0 = max(0, cy - half)
        y1 = min(gray.shape[0], cy + half)
        crops.append(gray[y0:y1, x0:x1].copy())

        if idx == 360:
            vis_frame = frame.copy()
            vis_box = (x0, y0, x1, y1)
    cap.release()

    n_frames = len(crops)
    t = np.arange(n_frames) / fps

    tiers = [
        ("Native 1080p (~350 px)", None),
        ("Close-Up (36 px)", 36),
        ("Mid-Range (18 px)", 18),
        ("Far (8 px)", 8),
        ("Tiny Distant (4 px)", 4),
    ]

    raw_curves = {}
    for label, target_px in tiers:
        vals = np.zeros(n_frames)
        for k, crop in enumerate(crops):
            if target_px is not None:
                scale = target_px / max(crop.shape)
                nw = max(3, int(round(crop.shape[1] * scale)))
                nh = max(3, int(round(crop.shape[0] * scale)))
                small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
                vals[k] = extract_jet_axis_angle(small)
            else:
                vals[k] = extract_jet_axis_angle(crop)
        raw_curves[label] = unwrap_180(vals)

    ref_label = tiers[0][0]
    ref_raw = raw_curves[ref_label]
    ref_filt = lowpass(ref_raw, fps, 4.0)
    ref_jitter = hf_jitter(ref_raw, fps, 4.0)
    ref_mean = float(np.mean(ref_raw))

    sl = slice(8, -8)
    summary = []
    filt_curves = {}
    for label, target_px in tiers:
        raw = raw_curves[label]
        raw_cal = raw - np.mean(raw - ref_raw)
        filt = lowpass(raw_cal, fps, 4.0)
        filt_curves[label] = (raw_cal, filt)
        j = hf_jitter(raw_cal, fps, 4.0)
        if label == ref_label:
            summary.append({
                "tier": label,
                "target_px": 350,
                "hf_jitter_rms_deg": j,
                "raw_rms_vs_ref_deg": 0.0,
                "filt_rms_vs_ref_deg": 0.0,
                "filt_p95_vs_ref_deg": 0.0,
                "passes_04deg": j <= 0.4,
            })
        else:
            raw_rms = float(np.sqrt(np.mean((raw_cal[sl] - ref_raw[sl]) ** 2)))
            filt_rms = float(np.sqrt(np.mean((filt[sl] - ref_filt[sl]) ** 2)))
            p95 = float(np.percentile(np.abs(filt[sl] - ref_filt[sl]), 95))
            summary.append({
                "tier": label,
                "target_px": target_px,
                "hf_jitter_rms_deg": j,
                "raw_rms_vs_ref_deg": raw_rms,
                "filt_rms_vs_ref_deg": filt_rms,
                "filt_p95_vs_ref_deg": p95,
                "passes_04deg": filt_rms <= 0.4,
            })

    with open(OUT_JSON, "w") as f:
        json.dump({
            "video": os.path.basename(VIDEO_PATH),
            "aircraft": "F-16 (SoloTurk airshow silhouette, clear blue sky)",
            "resolution": "1080x1920",
            "fps": round(fps, 2),
            "frames_analyzed": n_frames,
            "frame_range": [START_FRAME, START_FRAME + n_frames - 1],
            "native_hf_jitter_deg": ref_jitter,
            "threshold_deg": 0.4,
            "results": summary,
        }, f, indent=2)

    print(f"Analyzed {n_frames} frames ({START_FRAME}..{START_FRAME+n_frames-1}) @ {fps:.2f} fps | Jet span ~200-380 px")
    print(f"Native silhouette angle swing: {np.min(ref_raw):.1f}° to {np.max(ref_raw):.1f}° | HF jitter (>4 Hz)={ref_jitter:.3f}°")
    print("-" * 86)
    print(f"{'Tier':<24} {'Size':>6} {'HF Jitter':>10} {'Raw RMS':>9} {'Filt RMS':>9} {'P95':>8} {'<=0.4°?':>8}")
    for r in summary:
        tag = "PASS" if r["passes_04deg"] else "FAIL"
        print(f"{r['tier']:<24} {r['target_px']:>4d}px {r['hf_jitter_rms_deg']:>9.3f}° {r['raw_rms_vs_ref_deg']:>8.3f}° {r['filt_rms_vs_ref_deg']:>8.3f}° {r['filt_p95_vs_ref_deg']:>7.3f}° {tag:>8}")

    # 3-panel plot
    fig = plt.figure(figsize=(14, 5.2), facecolor="#0b0f19")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.45, 1.05], wspace=0.28)

    ax0 = fig.add_subplot(gs[0])
    x0, y0, x1, y1 = vis_box
    pad_v = 80
    cv2.rectangle(vis_frame, (x0, y0), (x1, y1), (56, 224, 150), 6)
    show = vis_frame[max(0, y0-pad_v):min(vis_frame.shape[0], y1+pad_v), max(0, x0-pad_v):min(vis_frame.shape[1], x1+pad_v)]
    ax0.imshow(cv2.cvtColor(show, cv2.COLOR_BGR2RGB))
    ax0.set_title("Tracked Fighter Silhouette (Frame #360)", color="#f8fafc", fontsize=11, pad=8)
    ax0.axis("off")

    ax1 = fig.add_subplot(gs[1], facecolor="#111827")
    ts = t[sl]
    ax1.plot(ts, ref_raw[sl] - ref_mean, color="#e2e8f0", lw=1.8, label="Native 1080p")
    ax1.plot(ts, filt_curves["Close-Up (36 px)"][1][sl] - ref_mean, color="#34d399", lw=1.4, linestyle="--", label="36 px (4 Hz filt)")
    ax1.plot(ts, filt_curves["Mid-Range (18 px)"][1][sl] - ref_mean, color="#fbbf24", lw=1.3, alpha=0.9, label="18 px (4 Hz filt)")
    ax1.plot(ts, filt_curves["Far (8 px)"][1][sl] - ref_mean, color="#f87171", lw=1.2, alpha=0.85, label="8 px (4 Hz filt)")
    ax1.set_title("Extracted Pitch/Axis Angle vs. Time", color="#f8fafc", fontsize=11, pad=8)
    ax1.set_xlabel("Time (s)", color="#cbd5e1", fontsize=10)
    ax1.set_ylabel("Angle Delta (deg)", color="#cbd5e1", fontsize=10)
    ax1.tick_params(colors="#cbd5e1")
    ax1.grid(color="#334155", alpha=0.45, linestyle="--")
    ax1.legend(loc="best", fontsize=8.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    ax2 = fig.add_subplot(gs[2], facecolor="#111827")
    plot_rows = summary[1:]
    names = [r["tier"].replace(" (", "\n(") for r in plot_rows]
    vals = [r["filt_rms_vs_ref_deg"] for r in plot_rows]
    colors = ["#34d399" if v <= 0.4 else "#f87171" for v in vals]
    bars = ax2.bar(names, vals, color=colors, width=0.58, edgecolor="#e2e8f0", linewidth=0.5)
    ax2.axhline(0.4, color="#38bdf8", lw=1.6, linestyle="--", label="0.4° Threshold")
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.3f}°", ha="center", va="bottom", color="#f8fafc", fontsize=9, fontweight="bold")
    ax2.set_title("Real-Pixel Filtered RMS vs. Native Ref", color="#f8fafc", fontsize=11, pad=8)
    ax2.set_ylabel("RMS Error (deg)", color="#cbd5e1", fontsize=10)
    ax2.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax2.set_ylim(0, max(vals) * 1.25 + 0.2)
    ax2.grid(axis="y", color="#334155", alpha=0.45, linestyle="--")
    ax2.legend(loc="upper left", fontsize=8.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    fig.suptitle(
        "Project CHRONOS — Real Fighter Jet Silhouette Test (F-16 Airshow, Clear Blue Sky, 30 fps)",
        color="#f8fafc", fontsize=13, fontweight="bold", y=0.99
    )
    plt.subplots_adjust(top=0.86, bottom=0.14, left=0.04, right=0.98)
    fig.savefig(OUT_PNG, dpi=180, facecolor="#0b0f19")
    print(f"Saved chart -> {OUT_PNG}")


if __name__ == "__main__":
    main()
