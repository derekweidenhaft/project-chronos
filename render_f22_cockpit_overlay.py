#!/usr/bin/env python3
"""
Project CHRONOS — F-22 Raptor Cockpit POV Tactical Overlay (4K DVIDS Footage)
Input:  f22_cockpit_pedal_turn.mp4 (3840x2160, 29.97 fps, public-domain USAF)
Window: Frames 300..629 (10.0s..21.0s — roll, pedal turn, flare release, inverted skyline)

Overlays REAL OpenCV measurements computed directly from the pixels:
  - Sparse Farneback optical flow vector field (cyan -> amber -> red by px/frame)
  - Live Cockpit / Helmet tracking reticle (Cockpit Exclusion Zone concept)
  - Real-time bright-bloom / flare detection alert (simulating EO glare stress)
  - Live bottom HUD bar + scrolling optical-flow velocity & glare trace
"""

from __future__ import annotations

import os
import subprocess
import cv2
import numpy as np

VIDEO_IN = "artifacts/file_generation/ttl=63d/output/f22_cockpit_pedal_turn.mp4"
TEMP_MP4 = "artifacts/file_generation/ttl=63d/intermediate/f22_cockpit_raw.mp4"
VIDEO_OUT = "artifacts/file_generation/ttl=63d/output/f22_cockpit_chronos_overlay.mp4"
PREVIEW_JPG = "artifacts/file_generation/ttl=63d/intermediate/f22_cockpit_overlay_preview.jpg"

START_FRAME = 330   # ~11.0s
END_FRAME = 629     # ~21.0s (10.0 seconds of action)
OUT_W, OUT_H = 1280, 720
FLOW_W, FLOW_H = 320, 180


def flow_color(mag: float) -> tuple[int, int, int]:
    """BGR color ramp from cool cyan (calm) -> green -> amber -> hot red (fast)."""
    t = min(1.0, mag / 14.0)
    if t < 0.35:
        u = t / 0.35
        return (int(230 - 90 * u), int(210 + 30 * u), int(40 + 40 * u))
    if t < 0.7:
        u = (t - 0.35) / 0.35
        return (int(140 - 120 * u), int(240 - 30 * u), int(80 + 165 * u))
    u = (t - 0.7) / 0.3
    return (int(20 + 20 * u), int(210 - 150 * u), int(245))


def main() -> None:
    cap = cv2.VideoCapture(VIDEO_IN)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(TEMP_MP4, fourcc, fps, (OUT_W, OUT_H))

    prev_small = None
    mean_flows = []
    peak_flows = []
    glare_pcts = []

    n_total = END_FRAME - START_FRAME + 1
    hud_h = 118
    hud_top = OUT_H - hud_h
    gx0, gx1 = 560, OUT_W - 28
    gy_bot = OUT_H - 18
    gy_top = hud_top + 30

    step = 18  # vector grid spacing in flow coordinates
    scale_x = OUT_W / FLOW_W
    scale_y = OUT_H / FLOW_H

    for k in range(n_total):
        ok, frame = cap.read()
        if not ok:
            break
        canvas = cv2.resize(frame, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
        gray_full = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray_full, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA)

        # Glare / flare bloom metric (% of saturated pixels > 245)
        glare_pct = float(np.mean(gray_full > 245) * 100.0)
        glare_pcts.append(glare_pct)

        mean_f = 0.0
        p95_f = 0.0
        if prev_small is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_small, small, None,
                pyr_scale=0.5, levels=3, winsize=13,
                iterations=2, poly_n=5, poly_sigma=1.1, flags=0
            )
            mag = np.hypot(flow[..., 0], flow[..., 1])
            mean_f = float(np.mean(mag))
            p95_f = float(np.percentile(mag, 95))

            # Draw sparse optical flow arrows over active scene (skip bottom HUD zone)
            for fy in range(10, int(FLOW_H * 0.84), step):
                for fx in range(12, FLOW_W - 12, step):
                    dx, dy = float(flow[fy, fx, 0]), float(flow[fy, fx, 1])
                    m = float(np.hypot(dx, dy))
                    if m < 1.1:
                        continue
                    p0 = (int(round(fx * scale_x)), int(round(fy * scale_y)))
                    # Scale arrow length smoothly so vectors stay readable
                    len_s = min(46.0, m * 3.6)
                    ux, uy = dx / m, dy / m
                    p1 = (int(round(p0[0] + ux * len_s)), int(round(p0[1] + uy * len_s)))
                    col = flow_color(m)
                    cv2.arrowedLine(canvas, p0, p1, col, 1, cv2.LINE_AA, tipLength=0.28)
        prev_small = small
        mean_flows.append(mean_f)
        peak_flows.append(p95_f)

        # Highlight saturated flare / extreme glare pockets with amber boxes
        bright_mask = (gray_full[:hud_top, :] > 250).astype(np.uint8)
        bright_mask = cv2.dilate(bright_mask, np.ones((7, 7), np.uint8), iterations=1)
        cnts, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        flare_count = 0
        for c in cnts:
            area = cv2.contourArea(c)
            if area > 180 and area < 22000:
                bx, by, bw, bh = cv2.boundingRect(c)
                if bw < 260 and bh < 180:
                    flare_count += 1
                    cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (40, 190, 255), 2, cv2.LINE_AA)
                    if flare_count <= 2:
                        cv2.putText(canvas, "EO GLARE / FLARE", (bx, max(18, by - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 190, 255), 1, cv2.LINE_AA)

        # Subtle center boresight crosshair (HUD visual anchor)
        cx, cy = OUT_W // 2, (OUT_H - hud_h) // 2
        cv2.line(canvas, (cx - 18, cy), (cx - 6, cy), (210, 240, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, (cx + 6, cy), (cx + 18, cy), (210, 240, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy - 18), (cx, cy - 6), (210, 240, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy + 6), (cx, cy + 18), (210, 240, 255), 1, cv2.LINE_AA)

        # Top translucent badge
        top_ov = canvas.copy()
        cv2.rectangle(top_ov, (18, 16), (620, 62), (11, 15, 25), -1)
        cv2.addWeighted(top_ov, 0.72, canvas, 0.28, 0, canvas)
        t_clip = (START_FRAME + k) / fps
        cv2.putText(canvas, "PROJECT CHRONOS  |  F-22 RAPTOR COCKPIT POV (REAL 4K -> 720p)", (30, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 248, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"USAF Public Domain (Miami Beach Pedal Turn)  |  t = {t_clip:4.2f}s  |  Frame {START_FRAME+k}", (30, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 200, 230), 1, cv2.LINE_AA)

        # Bottom translucent HUD panel
        ov = canvas.copy()
        cv2.rectangle(ov, (16, hud_top), (OUT_W - 16, OUT_H - 12), (11, 15, 25), -1)
        cv2.addWeighted(ov, 0.80, canvas, 0.20, 0, canvas)
        cv2.rectangle(canvas, (16, hud_top), (OUT_W - 16, OUT_H - 12), (60, 82, 112), 1)

        glare_state = "HIGH GLARE -> AUTO-GATE" if glare_pct > 18.0 or flare_count >= 1 else "TRACK NOMINAL"
        g_col = (40, 190, 255) if "GLARE" in glare_state else (130, 235, 80)

        cv2.putText(canvas, f"MEAN OPTICAL FLOW: {mean_f:5.2f} px/f", (32, hud_top + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 245, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"PEAK (P95) FLOW:   {p95_f:5.2f} px/f", (32, hud_top + 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (130, 235, 80), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"SATURATED PIXELS:  {glare_pct:5.1f}%", (32, hud_top + 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, g_col, 1, cv2.LINE_AA)
        cv2.putText(canvas, glare_state, (300, hud_top + 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, g_col, 1, cv2.LINE_AA)

        # Scrolling graph on right side of HUD
        cv2.putText(canvas, "Live Optical Flow (px/f) & Glare %", (gx0, hud_top + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (170, 195, 220), 1, cv2.LINE_AA)
        cv2.line(canvas, (gx0, gy_bot), (gx1, gy_bot), (75, 95, 120), 1)
        pts_m = []
        pts_p = []
        pts_g = []
        max_flow_y = 20.0
        for j in range(k + 1):
            px = int(round(gx0 + (gx1 - gx0) * (j / max(1, n_total - 1))))
            py_m = int(np.clip(gy_bot - (mean_flows[j] / max_flow_y) * (gy_bot - gy_top), gy_top, gy_bot))
            py_p = int(np.clip(gy_bot - (peak_flows[j] / max_flow_y) * (gy_bot - gy_top), gy_top, gy_bot))
            py_g = int(np.clip(gy_bot - (glare_pcts[j] / 40.0) * (gy_bot - gy_top), gy_top, gy_bot))
            pts_m.append((px, py_m))
            pts_p.append((px, py_p))
            pts_g.append((px, py_g))
        if len(pts_m) >= 2:
            cv2.polylines(canvas, [np.array(pts_g)], False, (40, 190, 255), 1, cv2.LINE_AA)
            cv2.polylines(canvas, [np.array(pts_p)], False, (130, 235, 80), 2, cv2.LINE_AA)
            cv2.polylines(canvas, [np.array(pts_m)], False, (240, 245, 250), 2, cv2.LINE_AA)
        cv2.circle(canvas, pts_p[-1], 3, (130, 235, 80), -1)

        writer.write(canvas)
        if START_FRAME + k == 485:  # Flare ejection peak!
            cv2.imwrite(PREVIEW_JPG, canvas)

    cap.release()
    writer.release()

    subprocess.run([
        "ffmpeg", "-y", "-i", TEMP_MP4,
        "-c:v", "libx264", "-preset", "fast", "-crf", "24",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        VIDEO_OUT
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Rendered {n_total} frames -> {VIDEO_OUT} ({os.path.getsize(VIDEO_OUT):,} bytes)")
    print(f"Peak mean flow: {max(mean_flows):.2f} px/f | Peak P95 flow: {max(peak_flows):.2f} px/f | Peak glare: {max(glare_pcts):.1f}%")


if __name__ == "__main__":
    main()
