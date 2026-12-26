#!/usr/bin/env python3
"""
Project CHRONOS — Cloud-Obscuration & Auto-Gate Coasting Overlay
Designed for high-contrast fighter/sim replay clips (e.g. Ace Combat 8 3428.mp4)
where a jet transitions from clear blue sky into thick white clouds.

What it does frame-by-frame:
  1. Tracks the jet silhouette + PCA nose heading against clear sky or haze.
  2. Monitors target contrast SNR & area continuity to detect visual lock loss
     inside clouds / fog / heavy smoke.
  3. While visual lock is GOOD:
       - Projects the heading-locked translucent ghost silhouette + 15-branch
         Boltzmann probability fan forward from the live jet.
  4. When visual lock DROPS in clouds (Auto-Gate triggers):
       - Switches to COASTING / DEAD-RECKONING mode using the last reliable
         velocity, nose heading, and turn rate.
       - Expands the amber uncertainty cone to reflect growing position drift
         until visual contrast returns (or a non-EO sensor cue re-acquires).
  5. Exports a browser/mobile-playable H.264 MP4 via ffmpeg.

Usage:
  python3 chronos_cloud_obscuration_overlay.py --input 3428.mp4 --output ac8_chronos_overlay.mp4
"""

from __future__ import annotations

import argparse
import os
import subprocess
import cv2
import numpy as np


def detect_jet_silhouette(gray: np.ndarray, min_area: int = 80, min_contrast: float = 24.0):
    """Detects the strongest dark airframe silhouette against sky or bright clouds."""
    bg = float(np.median(gray))
    diff = bg - gray.astype(np.float32)
    peak_c = float(np.percentile(diff, 99.8))
    if peak_c < min_contrast:
        return None, peak_c

    thresh = max(min_contrast * 0.65, peak_c * 0.42)
    mask = (diff > thresh).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_lbl <= 1:
        return None, peak_c

    # Reject bottom UI/text strips (bottom 15% of frame) and giant screen edges
    h, w = gray.shape
    best_id = -1
    best_score = 0.0
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < min_area or area > (w * h * 0.35):
            continue
        if by + bh > int(h * 0.85) and bh < int(h * 0.14):
            continue
        # Score by area * local contrast
        score = float(area)
        if score > best_score:
            best_score = score
            best_id = i

    if best_id < 0:
        return None, peak_c

    jet_mask = (lbls == best_id).astype(np.uint8)
    yy, xx = np.where(jet_mask > 0)
    cx = float(np.mean(xx))
    cy = float(np.mean(yy))
    dx, dy = xx - cx, yy - cy
    c_xx = float(np.mean(dx * dx))
    c_yy = float(np.mean(dy * dy))
    c_xy = float(np.mean(dx * dy))
    ang_deg = float(np.rad2deg(0.5 * np.arctan2(2.0 * c_xy, c_xx - c_yy)))

    bx = int(stats[best_id, cv2.CC_STAT_LEFT])
    by = int(stats[best_id, cv2.CC_STAT_TOP])
    bw = int(stats[best_id, cv2.CC_STAT_WIDTH])
    bh = int(stats[best_id, cv2.CC_STAT_HEIGHT])
    local_contrast = float(np.mean(diff[jet_mask > 0]))
    return {
        "cx": cx,
        "cy": cy,
        "angle_deg": ang_deg,
        "bbox": (bx, by, bw, bh),
        "mask": jet_mask,
        "area": int(best_score),
        "contrast": local_contrast,
    }, peak_c


def blend_ghost(canvas: np.ndarray, mask_crop: np.ndarray,
                src_cx: float, src_cy: float, crop_x0: int, crop_y0: int,
                dst_cx: float, dst_cy: float, d_angle_deg: float,
                color_bgr: tuple[int, int, int], alpha: float) -> None:
    local_cx = src_cx - crop_x0
    local_cy = src_cy - crop_y0
    M = cv2.getRotationMatrix2D((local_cx, local_cy), -d_angle_deg, 1.0)
    M[0, 2] += dst_cx - local_cx
    M[1, 2] += dst_cy - local_cy
    warped = cv2.warpAffine(mask_crop, M, (canvas.shape[1], canvas.shape[0]),
                            flags=cv2.INTER_LINEAR, borderValue=0)
    active = warped > 0
    if not np.any(active):
        return
    overlay = canvas[active].astype(np.float32)
    col = np.array(color_bgr, dtype=np.float32)
    canvas[active] = np.clip(overlay * (1.0 - alpha) + col * alpha, 0, 255).astype(np.uint8)
    cnts, _ = cv2.findContours((warped > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, cnts, -1, color_bgr, 1, cv2.LINE_AA)


def process_video(input_path: str, output_path: str, start_s: float = 0.0,
                  end_s: float | None = None, out_w: int = 720, out_h: int = 1280) -> None:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = max(0, int(round(start_s * fps)))
    end_f = n_total - 1 if end_s is None else min(n_total - 1, int(round(end_s * fps)))

    temp_mp4 = output_path + ".tmp.mp4"
    writer = cv2.VideoWriter(temp_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))

    # Persistent tracker state
    state_cx, state_cy = out_w * 0.5, out_h * 0.45
    state_vx, state_vy = 0.0, -2.5
    state_ang = -90.0
    state_omega = 0.0
    last_mask_crop = None
    last_mask_meta = None
    coast_frames = 0
    contrast_hist = []
    mode_hist = []  # 1 = LIVE TRACK, 0 = CLOUD COASTING

    fan_spreads = np.linspace(-1.0, 1.0, 15)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    hud_top = out_h - 178
    gx0, gx1 = 34, out_w - 34
    gy_bot, gy_top = out_h - 20, hud_top + 96

    for idx in range(start_f, end_f + 1):
        ok, frame = cap.read()
        if not ok:
            break
        canvas = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        det, peak_c = detect_jet_silhouette(gray)
        contrast_hist.append(peak_c)

        if det is not None:
            # Visual lock acquired
            cx, cy = det["cx"], det["cy"]
            if coast_frames == 0:
                state_vx = 0.72 * state_vx + 0.28 * (cx - state_cx)
                state_vy = 0.72 * state_vy + 0.28 * (cy - state_cy)
                da = det["angle_deg"] - state_ang
                while da > 90:
                    da -= 180
                while da < -90:
                    da += 180
                state_ang = state_ang + 0.45 * da
                state_omega = 0.80 * state_omega + 0.20 * da
            else:
                state_ang = det["angle_deg"]
            state_cx, state_cy = cx, cy
            coast_frames = 0
            mode_hist.append(1)

            bx, by, bw, bh = det["bbox"]
            pad = 10
            x0, y0 = max(0, bx - pad), max(0, by - pad)
            x1, y1 = min(out_w, bx + bw + pad), min(out_h, by + bh + pad)
            last_mask_crop = (det["mask"][y0:y1, x0:x1] * 255).astype(np.uint8)
            last_mask_meta = (cx, cy, x0, y0, max(bw, bh))
            cv2.rectangle(canvas, (bx - 4, by - 4), (bx + bw + 4, by + bh + 4), (60, 185, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, "EO LOCK", (bx, max(20, by - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 200, 255), 1, cv2.LINE_AA)
        else:
            # Visual obscuration (cloud / haze) -> Auto-Gate dead-reckoning coast!
            state_cx = float(np.clip(state_cx + state_vx, 40, out_w - 40))
            state_cy = float(np.clip(state_cy + state_vy, 40, hud_top - 40))
            state_ang += state_omega * 0.4
            coast_frames += 1
            mode_hist.append(0)

        # Forward nose unit vector (pointing upward by default)
        rad = np.deg2rad(state_ang)
        ux, uy = float(np.cos(rad)), float(np.sin(rad))
        if uy > 0:
            ux, uy = -ux, -uy
        nx, ny = -uy, ux

        span = float(last_mask_meta[4]) if last_mask_meta else 70.0
        lead_dist = max(72.0, min(140.0, span * 0.9))
        # Uncertainty fan widens linearly while coasting through clouds!
        cone_mult = 1.0 + min(2.2, coast_frames * 0.10)
        ghost_x = state_cx + ux * lead_dist
        ghost_y = state_cy + uy * lead_dist

        # Probability fan
        ts_u = np.linspace(0.0, 1.0, 12)
        for s_val in fan_spreads:
            prob_w = float(np.exp(-2.6 * (s_val ** 2)))
            lat = s_val * (lead_dist * 0.42 * cone_mult)
            c_pts = [(int(round(state_cx + ux * (lead_dist * u) + nx * (lat * (u ** 1.55)))),
                      int(round(state_cy + uy * (lead_dist * u) + ny * (lat * (u ** 1.55)))))
                     for u in ts_u]
            col = (40, 190, 255) if coast_frames > 0 else (int(55 + 190 * prob_w), int(165 + 75 * prob_w), int(245 - 195 * prob_w))
            cv2.polylines(canvas, [np.array(c_pts)], False, col, 1, cv2.LINE_AA)

        # Warped ghost silhouette
        if last_mask_crop is not None and last_mask_meta is not None:
            scx, scy, sx0, sy0, _ = last_mask_meta
            g_col = (40, 190, 255) if coast_frames > 0 else (120, 245, 110)
            g_alpha = 0.34 if coast_frames > 0 else 0.42
            blend_ghost(canvas, last_mask_crop, scx, scy, sx0, sy0, ghost_x, ghost_y, 0.0, g_col, g_alpha)

        cv2.line(canvas, (int(round(state_cx)), int(round(state_cy))),
                 (int(round(ghost_x)), int(round(ghost_y))),
                 (160, 255, 180) if coast_frames == 0 else (60, 195, 255), 2, cv2.LINE_AA)

        # HUD
        ov = canvas.copy()
        cv2.rectangle(ov, (16, hud_top), (out_w - 16, out_h - 12), (11, 15, 25), -1)
        cv2.addWeighted(ov, 0.80, canvas, 0.20, 0, canvas)
        status = f"CLOUD COAST ({coast_frames}f)" if coast_frames > 0 else "EO TRACK NOMINAL"
        s_col = (40, 190, 255) if coast_frames > 0 else (130, 245, 115)
        cv2.putText(canvas, f"MODE: {status}", (34, hud_top + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.54, s_col, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"CONTRAST SNR: {peak_c:5.1f} px-lum", (34, hud_top + 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 245, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"CONE MULT: {cone_mult:4.2f}x", (415, hud_top + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, s_col, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"t = {(idx - start_f)/fps:4.2f}s", (415, hud_top + 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 205, 230), 1, cv2.LINE_AA)

        # Contrast trace graph
        cv2.putText(canvas, "Target Contrast vs. Time (amber = cloud coasting)", (gx0, hud_top + 86),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (165, 190, 215), 1, cv2.LINE_AA)
        cv2.line(canvas, (gx0, gy_bot), (gx1, gy_bot), (75, 95, 120), 1)
        pts_c = []
        total_f = max(1, end_f - start_f)
        for j, c_val in enumerate(contrast_hist):
            px = int(round(gx0 + (gx1 - gx0) * (j / total_f)))
            py = int(np.clip(gy_bot - (c_val / 180.0) * (gy_bot - gy_top), gy_top, gy_bot))
            pts_c.append((px, py))
            if mode_hist[j] == 0:
                cv2.circle(canvas, (px, py), 2, (40, 190, 255), -1)
        if len(pts_c) >= 2:
            cv2.polylines(canvas, [np.array(pts_c)], False, (130, 245, 115), 2, cv2.LINE_AA)

        writer.write(canvas)

    cap.release()
    writer.release()

    subprocess.run([
        "ffmpeg", "-y", "-i", temp_mp4,
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        output_path
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.path.exists(temp_mp4):
        os.remove(temp_mp4)
    print(f"Done -> {output_path} ({os.path.getsize(output_path):,} bytes)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to input video (e.g. 3428.mp4)")
    ap.add_argument("--output", default="ac8_chronos_overlay.mp4", help="Output H.264 MP4 path")
    ap.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    ap.add_argument("--end", type=float, default=None, help="End time in seconds")
    args = ap.parse_args()
    process_video(args.input, args.output, args.start, args.end)
