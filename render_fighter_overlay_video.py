#!/usr/bin/env python3
"""
Renders an H.264 browser/mobile-playable overlay video of the F-16 clear-sky
maneuver (frames 240..420, 6.0 s @ 29.97 fps) with:
  - Green moving tracker bounding box
  - White native 1080p principal-axis vector
  - Emerald dashed 36 px extracted axis vector
  - Bottom dark HUD bar with live angle readouts + scrolling angle-delta graph
"""

from __future__ import annotations

import os
import subprocess
import cv2
import numpy as np
from scipy.signal import butter, filtfilt

VIDEO_IN = "artifacts/file_generation/ttl=63d/output/fighter_maneuver_32336092.mp4"
TEMP_MP4 = "artifacts/file_generation/ttl=63d/intermediate/fighter_overlay_raw.mp4"
VIDEO_OUT = "artifacts/file_generation/ttl=63d/output/fighter_tracked_overlay.mp4"
PREVIEW_JPG = "artifacts/file_generation/ttl=63d/intermediate/fighter_overlay_preview.jpg"

START_FRAME = 240
END_FRAME = 420
OUT_W, OUT_H = 720, 1280


def extract_jet_axis_angle(crop_gray: np.ndarray) -> tuple[float, float, float]:
    h, w = crop_gray.shape
    f = crop_gray.astype(np.float32)
    border = np.concatenate([f[0, :], f[-1, :], f[:, 0], f[:, -1]])
    sky = float(np.median(border))
    diff = np.clip(sky - f, 0.0, 255.0)
    peak = float(np.max(diff))
    if peak < 18.0:
        return 0.0, w / 2.0, h / 2.0
    weights = np.where(diff > max(14.0, peak * 0.25), diff, 0.0)
    w_sum = float(np.sum(weights))
    if w_sum < 1e-3:
        return 0.0, w / 2.0, h / 2.0
    yy, xx = np.indices((h, w), dtype=np.float32)
    xm = float(np.sum(weights * xx) / w_sum)
    ym = float(np.sum(weights * yy) / w_sum)
    dx = xx - xm
    dy = yy - ym
    c_xx = float(np.sum(weights * dx * dx) / w_sum)
    c_yy = float(np.sum(weights * dy * dy) / w_sum)
    c_xy = float(np.sum(weights * dx * dy) / w_sum)
    ang_deg = float(np.rad2deg(0.5 * np.arctan2(2.0 * c_xy, c_xx - c_yy)))
    return ang_deg, xm, ym


def unwrap_180(deg: np.ndarray) -> np.ndarray:
    return np.rad2deg(np.unwrap(np.deg2rad(deg) * 2.0) * 0.5)


def lowpass(sig: np.ndarray, fps: float, cutoff_hz: float = 4.0) -> np.ndarray:
    wn = min(0.92, cutoff_hz / (0.5 * fps))
    b, a = butter(3, wn, btype="low")
    return filtfilt(b, a, sig)


def draw_dashed_line(img, pt1, pt2, color, thickness=2, dash=12):
    x1, y1 = pt1
    x2, y2 = pt2
    dist = float(np.hypot(x2 - x1, y2 - y1))
    if dist < 1:
        return
    steps = int(dist // dash)
    for i in range(0, steps, 2):
        t0 = i / max(1, steps)
        t1 = min(1.0, (i + 1) / max(1, steps))
        p0 = (int(round(x1 + (x2 - x1) * t0)), int(round(y1 + (y2 - y1) * t0)))
        p1 = (int(round(x1 + (x2 - x1) * t1)), int(round(y1 + (y2 - y1) * t1)))
        cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)


def main() -> None:
    cap = cv2.VideoCapture(VIDEO_IN)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sx, sy = OUT_W / src_w, OUT_H / src_h

    frames_rgb = []
    boxes = []
    native_ang = []
    ang_36 = []
    centers = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
    for idx in range(START_FRAME, END_FRAME + 1):
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sky = np.median(gray)
        mask = (gray < sky - 45).astype(np.uint8)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n_lbl <= 1:
            continue
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        bx = int(stats[best, cv2.CC_STAT_LEFT])
        by = int(stats[best, cv2.CC_STAT_TOP])
        bw = int(stats[best, cv2.CC_STAT_WIDTH])
        bh = int(stats[best, cv2.CC_STAT_HEIGHT])

        pad = max(24, int(round(max(bw, bh) * 0.22)))
        cx, cy = bx + bw // 2, by + bh // 2
        half = max(bw, bh) // 2 + pad
        x0 = max(0, cx - half)
        x1 = min(src_w, cx + half)
        y0 = max(0, cy - half)
        y1 = min(src_h, cy + half)

        crop = gray[y0:y1, x0:x1]
        a_nat, xm, ym = extract_jet_axis_angle(crop)

        scale = 36.0 / max(crop.shape)
        nw = max(3, int(round(crop.shape[1] * scale)))
        nh = max(3, int(round(crop.shape[0] * scale)))
        small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        a_36, _, _ = extract_jet_axis_angle(small)

        frames_rgb.append(frame)
        boxes.append((x0, y0, x1, y1))
        centers.append((x0 + xm, y0 + ym))
        native_ang.append(a_nat)
        ang_36.append(a_36)
    cap.release()

    native_arr = unwrap_180(np.array(native_ang))
    a36_arr = unwrap_180(np.array(ang_36))
    a36_cal = a36_arr - np.mean(a36_arr - native_arr)
    a36_filt = lowpass(a36_cal, fps, 4.0)
    ref_mean = float(np.mean(native_arr))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(TEMP_MP4, fourcc, fps, (OUT_W, OUT_H))

    n = len(frames_rgb)
    # Graph bounds in bottom HUD
    hud_top = OUT_H - 220
    gx0, gx1 = 36, OUT_W - 36
    gy_mid = hud_top + 148
    gy_scale = 14.0  # pixels per degree

    for k in range(n):
        canvas = cv2.resize(frames_rgb[k], (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
        x0, y0, x1, y1 = boxes[k]
        cx_s = int(round(centers[k][0] * sx))
        cy_s = int(round(centers[k][1] * sy))

        rx0, ry0 = int(round(x0 * sx)), int(round(y0 * sy))
        rx1, ry1 = int(round(x1 * sx)), int(round(y1 * sy))
        # Moving green tracker box + corner ticks
        cv2.rectangle(canvas, (rx0, ry0), (rx1, ry1), (130, 235, 80), 2, cv2.LINE_AA)

        # Draw Native 1080p principal axis (white solid line)
        half_len = max(75, int(round((rx1 - rx0) * 0.56)))
        rn = np.deg2rad(native_arr[k])
        nx1, ny1 = int(round(cx_s - np.cos(rn) * half_len)), int(round(cy_s - np.sin(rn) * half_len))
        nx2, ny2 = int(round(cx_s + np.cos(rn) * half_len)), int(round(cy_s + np.sin(rn) * half_len))
        cv2.line(canvas, (nx1, ny1), (nx2, ny2), (245, 248, 252), 2, cv2.LINE_AA)

        # Draw 36 px filtered axis (bright emerald dashed line)
        r36 = np.deg2rad(a36_filt[k])
        ex1, ey1 = int(round(cx_s - np.cos(r36) * (half_len + 12))), int(round(cy_s - np.sin(r36) * (half_len + 12)))
        ex2, ey2 = int(round(cx_s + np.cos(r36) * (half_len + 12))), int(round(cy_s + np.sin(r36) * (half_len + 12)))
        draw_dashed_line(canvas, (ex1, ey1), (ex2, ey2), (140, 230, 60), thickness=2, dash=10)
        cv2.circle(canvas, (cx_s, cy_s), 4, (140, 230, 60), -1, cv2.LINE_AA)

        # Top pill badge
        top_ov = canvas.copy()
        cv2.rectangle(top_ov, (20, 20), (OUT_W - 20, 74), (11, 15, 25), -1)
        cv2.addWeighted(top_ov, 0.72, canvas, 0.28, 0, canvas)
        t_sec = k / fps
        cv2.putText(canvas, "PROJECT CHRONOS  |  REAL-PIXEL F-16 AXIS TRACKER", (34, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 248, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Frame {START_FRAME+k}   t = {t_sec:4.2f}s   29.97 fps", (34, 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (165, 195, 225), 1, cv2.LINE_AA)

        # Bottom translucent HUD panel
        ov = canvas.copy()
        cv2.rectangle(ov, (16, hud_top), (OUT_W - 16, OUT_H - 16), (11, 15, 25), -1)
        cv2.addWeighted(ov, 0.80, canvas, 0.20, 0, canvas)
        cv2.rectangle(canvas, (16, hud_top), (OUT_W - 16, OUT_H - 16), (60, 82, 112), 1)

        err = abs(a36_filt[k] - native_arr[k])
        ok_color = (140, 230, 60) if err <= 0.4 else (80, 190, 255)
        status = "PASS <= 0.4 deg" if err <= 0.4 else "AUTO-GATE (>0.4)"

        cv2.putText(canvas, f"NATIVE 1080p: {native_arr[k]:5.2f} deg", (36, hud_top + 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 248, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"36px FILT:    {a36_filt[k]:5.2f} deg", (36, hud_top + 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.54, (140, 230, 60), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"DELTA ERR: {err:4.2f} deg", (400, hud_top + 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.54, ok_color, 1, cv2.LINE_AA)
        cv2.putText(canvas, status, (400, hud_top + 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, ok_color, 1, cv2.LINE_AA)

        # Mini live graph grid
        cv2.line(canvas, (gx0, gy_mid), (gx1, gy_mid), (75, 95, 120), 1)
        cv2.putText(canvas, "Angle delta vs mean (deg)", (gx0, hud_top + 92),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 185, 210), 1, cv2.LINE_AA)
        cv2.putText(canvas, "White=1080p   Green=36px", (gx1 - 190, hud_top + 92),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (165, 185, 210), 1, cv2.LINE_AA)

        pts_n = []
        pts_36 = []
        for j in range(k + 1):
            px = int(round(gx0 + (gx1 - gx0) * (j / max(1, n - 1))))
            py_n = int(np.clip(gy_mid - (native_arr[j] - ref_mean) * gy_scale, hud_top + 100, OUT_H - 28))
            py_36 = int(np.clip(gy_mid - (a36_filt[j] - ref_mean) * gy_scale, hud_top + 100, OUT_H - 28))
            pts_n.append((px, py_n))
            pts_36.append((px, py_36))
        if len(pts_n) >= 2:
            cv2.polylines(canvas, [np.array(pts_n)], False, (240, 245, 250), 2, cv2.LINE_AA)
            cv2.polylines(canvas, [np.array(pts_36)], False, (140, 230, 60), 2, cv2.LINE_AA)
        cv2.circle(canvas, pts_n[-1], 4, (240, 245, 250), -1)
        cv2.circle(canvas, pts_36[-1], 4, (140, 230, 60), -1)

        writer.write(canvas)
        if k == 120:
            cv2.imwrite(PREVIEW_JPG, canvas)

    writer.release()

    # Re-encode to H.264 yuv420p + faststart so it plays natively everywhere
    subprocess.run([
        "ffmpeg", "-y", "-i", TEMP_MP4,
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        VIDEO_OUT
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Rendered {n} frames -> {VIDEO_OUT} ({os.path.getsize(VIDEO_OUT):,} bytes)")


if __name__ == "__main__":
    main()
