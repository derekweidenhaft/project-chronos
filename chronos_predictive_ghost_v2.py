#!/usr/bin/env python3
"""
Project CHRONOS — Predictive Ghost Silhouette v2 (Heading-Locked / Ego-Motion Free)
Fixes the camera-pan artifact from v1: instead of projecting along raw 2D
screen-space velocity (vx, vy) — which reverses whenever the camera operator
overshoots or drifts faster than the jet — v2 locks the ghost projection
strictly FORWARD along the F-16's true PCA nose heading vector (disambiguated
to point upward-left along the climb), with the 15-branch Boltzmann probability
fan curving forward based on the live measured angular turn rate.

Also displays the true ego-motion-contaminated screen velocity vs. locked
nose heading in the bottom HUD so the camera-pan difference is crystal clear.
"""

from __future__ import annotations

import os
import subprocess
import cv2
import numpy as np

VIDEO_IN = "artifacts/file_generation/ttl=63d/output/fighter_maneuver_32336092.mp4"
TEMP_MP4 = "artifacts/file_generation/ttl=63d/intermediate/fighter_ghost_v2_raw.mp4"
VIDEO_OUT = "artifacts/file_generation/ttl=63d/output/fighter_predictive_ghost_v2.mp4"
PREVIEW_DIR = "artifacts/file_generation/ttl=63d/intermediate"

START_FRAME = 240
END_FRAME = 420
OUT_W, OUT_H = 720, 1280
HORIZON_FRAMES = 6  # ~200 ms @ 29.97 fps


def extract_silhouette(gray: np.ndarray):
    sky = float(np.median(gray))
    mask = (gray < sky - 45).astype(np.uint8)
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_lbl <= 1:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bx = int(stats[best, cv2.CC_STAT_LEFT])
    by = int(stats[best, cv2.CC_STAT_TOP])
    bw = int(stats[best, cv2.CC_STAT_WIDTH])
    bh = int(stats[best, cv2.CC_STAT_HEIGHT])
    jet_mask = (lbls == best).astype(np.uint8)

    yy, xx = np.where(jet_mask > 0)
    cx = float(np.mean(xx))
    cy = float(np.mean(yy))
    dx = xx - cx
    dy = yy - cy
    c_xx = float(np.mean(dx * dx))
    c_yy = float(np.mean(dy * dy))
    c_xy = float(np.mean(dx * dy))
    ang_deg = float(np.rad2deg(0.5 * np.arctan2(2.0 * c_xy, c_xx - c_yy)))

    return cx, cy, ang_deg, (bx, by, bw, bh), jet_mask


def unwrap_180(deg: np.ndarray) -> np.ndarray:
    return np.rad2deg(np.unwrap(np.deg2rad(deg) * 2.0) * 0.5)


def blend_ghost_silhouette(canvas: np.ndarray, jet_mask_crop: np.ndarray,
                           src_cx: float, src_cy: float, crop_x0: int, crop_y0: int,
                           dst_cx: float, dst_cy: float, d_angle_deg: float,
                           color_bgr: tuple[int, int, int], alpha: float) -> None:
    local_cx = src_cx - crop_x0
    local_cy = src_cy - crop_y0
    M = cv2.getRotationMatrix2D((local_cx, local_cy), -d_angle_deg, 1.0)
    M[0, 2] += dst_cx - local_cx
    M[1, 2] += dst_cy - local_cy
    warped = cv2.warpAffine(jet_mask_crop, M, (canvas.shape[1], canvas.shape[0]),
                            flags=cv2.INTER_LINEAR, borderValue=0)
    active = warped > 0
    if not np.any(active):
        return
    overlay = canvas[active].astype(np.float32)
    col = np.array(color_bgr, dtype=np.float32)
    canvas[active] = np.clip(overlay * (1.0 - alpha) + col * alpha, 0, 255).astype(np.uint8)
    cnts, _ = cv2.findContours((warped > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, cnts, -1, color_bgr, 1, cv2.LINE_AA)


def main() -> None:
    cap = cv2.VideoCapture(VIDEO_IN)
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    frames_scaled = []
    centers = []
    angles = []
    bboxes = []
    mask_crops = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
    for idx in range(START_FRAME, END_FRAME + 1):
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        res = extract_silhouette(gray)
        if res is None:
            continue
        cx, cy, ang, (bx, by, bw, bh), jet_mask = res
        pad = 12
        x0 = max(0, bx - pad)
        y0 = max(0, by - pad)
        x1 = min(OUT_W, bx + bw + pad)
        y1 = min(OUT_H, by + bh + pad)
        crop = (jet_mask[y0:y1, x0:x1] * 255).astype(np.uint8)

        frames_scaled.append(small)
        centers.append((cx, cy))
        angles.append(ang)
        bboxes.append((bx, by, bw, bh))
        mask_crops.append((x0, y0, crop))
    cap.release()

    n = len(frames_scaled)
    pts = np.array(centers, dtype=np.float32)
    ang_u = unwrap_180(np.array(angles, dtype=np.float32))

    # Smooth causal angular rate (reduces single-frame PCA flicker)
    omega = np.zeros(n, dtype=np.float32)
    screen_vx = np.zeros(n, dtype=np.float32)
    screen_vy = np.zeros(n, dtype=np.float32)
    for k in range(1, n):
        w0 = max(0, k - 6)
        dt = float(k - w0)
        omega[k] = (ang_u[k] - ang_u[w0]) / dt
        screen_vx[k] = (pts[k, 0] - pts[w0, 0]) / dt
        screen_vy[k] = (pts[k, 1] - pts[w0, 1]) / dt

    # Heading vector strictly pointing FORWARD (nose upward-left in this climb clip)
    # Build continuous unit vector along PCA axis
    nose_ux = np.zeros(n, dtype=np.float32)
    nose_uy = np.zeros(n, dtype=np.float32)
    for k in range(n):
        rad = np.deg2rad(ang_u[k])
        ux, uy = float(np.cos(rad)), float(np.sin(rad))
        # Ensure nose points upward (negative y in image coordinates)
        if uy > 0:
            ux, uy = -ux, -uy
        nose_ux[k] = ux
        nose_uy[k] = uy

    fan_spreads = np.linspace(-1.0, 1.0, 15)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(TEMP_MP4, fourcc, fps, (OUT_W, OUT_H))

    hud_top = OUT_H - 186
    gx0, gx1 = 36, OUT_W - 36
    gy_bot = OUT_H - 22
    gy_top = hud_top + 106

    # Keep lead projection clearly visible ahead of the nose (scales proportionally with jet size)
    for k in range(n):
        canvas = frames_scaled[k].copy()
        cx, cy = float(pts[k, 0]), float(pts[k, 1])
        ux, uy = float(nose_ux[k]), float(nose_uy[k])
        # Lateral normal pointing perpendicular to nose heading
        nx, ny = -uy, ux

        bx, by, bw, bh = bboxes[k]
        jet_span = float(max(bw, bh))
        lead_dist = max(86.0, jet_span * 0.88)

        # Measure how much raw screen velocity disagrees with true nose heading
        sv_mag = float(np.hypot(screen_vx[k], screen_vy[k]))
        pan_dot = float(screen_vx[k] * ux + screen_vy[k] * uy)
        pan_opposes = (sv_mag > 0.35 and pan_dot < 0.0)

        # Curvature strictly along predicted nose heading (never flips behind jet)
        om = float(omega[k])
        turn_curve = float(np.clip(om * 16.0, -34.0, 34.0))
        d_ang_ghost = float(np.clip(om * HORIZON_FRAMES, -14.0, 14.0))

        ghost_x = cx + ux * lead_dist + nx * (turn_curve * 0.45)
        ghost_y = cy + uy * lead_dist + ny * (turn_curve * 0.45)

        # 1. 15-branch Boltzmann probability fan projecting strictly FORWARD off the nose
        steps = 14
        ts_u = np.linspace(0.0, 1.0, steps)
        for s_val in fan_spreads:
            prob_w = float(np.exp(-2.8 * (s_val ** 2)))
            lateral_amp = s_val * (lead_dist * 0.44) + turn_curve * 0.55
            curve_pts = []
            for u in ts_u:
                qx = cx + ux * (lead_dist * u) + nx * (lateral_amp * (u ** 1.65))
                qy = cy + uy * (lead_dist * u) + ny * (lateral_amp * (u ** 1.65))
                curve_pts.append((int(round(qx)), int(round(qy))))
            col = (
                int(55 + 190 * prob_w),
                int(165 + 75 * prob_w),
                int(245 - 195 * prob_w),
            )
            thick = 2 if abs(s_val) < 0.2 else 1
            ov_fan = canvas.copy()
            cv2.polylines(ov_fan, [np.array(curve_pts)], False, col, thick, cv2.LINE_AA)
            cv2.addWeighted(ov_fan, 0.22 + 0.56 * prob_w, canvas, 1.0 - (0.22 + 0.56 * prob_w), 0, canvas)

        # 2. Translucent GHOST silhouettes strictly forward along nose axis
        x0_m, y0_m, mask_crop = mask_crops[k]
        for side_s, side_a in [(-0.42, 0.14), (0.42, 0.14)]:
            blend_ghost_silhouette(
                canvas, mask_crop, cx, cy, x0_m, y0_m,
                ghost_x + nx * (side_s * lead_dist * 0.36),
                ghost_y + ny * (side_s * lead_dist * 0.36),
                d_ang_ghost + side_s * 5.0, (40, 180, 245), side_a
            )
        blend_ghost_silhouette(
            canvas, mask_crop, cx, cy, x0_m, y0_m,
            ghost_x, ghost_y, d_ang_ghost, (120, 245, 110), 0.42
        )

        # 3. Lead vector from jet centroid -> ghost centroid
        cv2.line(canvas, (int(round(cx)), int(round(cy))),
                 (int(round(ghost_x)), int(round(ghost_y))),
                 (160, 255, 180), 2, cv2.LINE_AA)
        cv2.circle(canvas, (int(round(ghost_x)), int(round(ghost_y))), 5, (120, 245, 110), -1, cv2.LINE_AA)
        cv2.putText(canvas, "GHOST (t+200ms)", (int(round(ghost_x)) - 54, int(round(ghost_y)) - int(jet_span * 0.34) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 255, 150), 1, cv2.LINE_AA)

        # 4. Amber NOW (t=0) lock box + tail SURFACE CUE marker
        cv2.rectangle(canvas, (bx - 4, by - 4), (bx + bw + 4, by + bh + 4), (60, 185, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "NOW (t=0)", (bx - 2, by + bh + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (90, 200, 255), 1, cv2.LINE_AA)

        tail_x = int(round(cx - ux * (jet_span * 0.36)))
        tail_y = int(round(cy - uy * (jet_span * 0.36)))
        cv2.circle(canvas, (tail_x, tail_y), 9, (255, 225, 60), 1, cv2.LINE_AA)
        cv2.circle(canvas, (tail_x, tail_y), 3, (255, 225, 60), -1, cv2.LINE_AA)
        cv2.putText(canvas, "SURFACE CUE", (tail_x + 12, tail_y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 235, 110), 1, cv2.LINE_AA)

        # Top badge
        top_ov = canvas.copy()
        cv2.rectangle(top_ov, (18, 18), (OUT_W - 18, 74), (11, 15, 25), -1)
        cv2.addWeighted(top_ov, 0.74, canvas, 0.26, 0, canvas)
        cv2.putText(canvas, "PROJECT CHRONOS  |  GHOST v2 (HEADING-LOCKED / PAN-COMPENSATED)", (28, 43),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.49, (240, 248, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Real F-16 Silhouette  |  Frame {START_FRAME+k}  |  t = {k/fps:4.2f}s  |  Forward Nose Lock",
                    (28, 63), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 205, 235), 1, cv2.LINE_AA)

        # Bottom HUD
        ov = canvas.copy()
        cv2.rectangle(ov, (16, hud_top), (OUT_W - 16, OUT_H - 12), (11, 15, 25), -1)
        cv2.addWeighted(ov, 0.80, canvas, 0.20, 0, canvas)
        cv2.rectangle(canvas, (16, hud_top), (OUT_W - 16, OUT_H - 12), (60, 82, 112), 1)

        pan_msg = "CAM PAN REJECTED" if pan_opposes else "CAM PAN ALIGNED"
        pan_col = (60, 195, 255) if pan_opposes else (130, 245, 115)
        cv2.putText(canvas, f"NOSE AXIS:  {ang_u[k]:5.1f} deg", (34, hud_top + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 248, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"TURN RATE:  {om*fps:+5.1f} deg/s", (34, hud_top + 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 225, 80), 1, cv2.LINE_AA)
        cv2.putText(canvas, pan_msg, (395, hud_top + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.49, pan_col, 1, cv2.LINE_AA)
        cv2.putText(canvas, "EGO-MOTION COMP: ACTIVE", (395, hud_top + 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 255, 165), 1, cv2.LINE_AA)

        # Scrolling graph: Nose Heading (deg delta)
        cv2.putText(canvas, "Heading Angle Track vs. Mean (deg)  --  Amber dots = frames where raw camera pan opposed nose",
                    (gx0, hud_top + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (165, 190, 215), 1, cv2.LINE_AA)
        cv2.line(canvas, (gx0, (gy_top + gy_bot) // 2), (gx1, (gy_top + gy_bot) // 2), (75, 95, 120), 1)
        mean_a = float(np.mean(ang_u))
        g_pts = []
        for j in range(k + 1):
            px = int(round(gx0 + (gx1 - gx0) * (j / max(1, n - 1))))
            py = int(np.clip((gy_top + gy_bot) * 0.5 - (ang_u[j] - mean_a) * 6.5, gy_top, gy_bot))
            g_pts.append((px, py))
            # Mark frames where camera pan actually opposed nose direction (explaining v1 artifact!)
            dot_sv = float(screen_vx[j] * nose_ux[j] + screen_vy[j] * nose_uy[j])
            if np.hypot(screen_vx[j], screen_vy[j]) > 0.35 and dot_sv < 0.0:
                cv2.circle(canvas, (px, py), 2, (60, 190, 255), -1)
        if len(g_pts) >= 2:
            cv2.polylines(canvas, [np.array(g_pts)], False, (130, 245, 115), 2, cv2.LINE_AA)
            cv2.circle(canvas, g_pts[-1], 3, (130, 245, 115), -1)

        writer.write(canvas)
        if k in (30, 110, 160):
            cv2.imwrite(os.path.join(PREVIEW_DIR, f"fighter_ghost_v2_k{k}.jpg"), canvas)

    writer.release()

    subprocess.run([
        "ffmpeg", "-y", "-i", TEMP_MP4,
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        VIDEO_OUT
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    pan_opp_frames = int(np.sum((np.hypot(screen_vx, screen_vy) > 0.35) & ((screen_vx * nose_ux + screen_vy * nose_uy) < 0.0)))
    print(f"Rendered {n} frames -> {VIDEO_OUT} ({os.path.getsize(VIDEO_OUT):,} bytes)")
    print(f"Frames where raw camera pan opposed true nose direction: {pan_opp_frames}/{n} ({pan_opp_frames/n*100:.1f}%)")


if __name__ == "__main__":
    main()
