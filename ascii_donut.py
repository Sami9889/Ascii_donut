# -*- coding: utf-8 -*-
"""
ASCII Donut Animation - High-Quality Rotating 3D Torus
Made by Sami
"""

import math
import time
import sys
import shutil
import numpy as np

HIDE_CURSOR  = "\033[?25l"
SHOW_CURSOR  = "\033[?25h"
CURSOR_HOME  = "\033[H"
CLEAR_SCREEN = "\033[2J"
RESET        = "\033[0m"

# 16-level character shading from darkest to brightest
CHAR_SHADES = np.array(list(' `.,:-=+*oxX%#@$'), dtype='U1')

# Pure grayscale ANSI 256 palette — 16 levels, near-black to pure white
COLOR_MAP = [
    "\033[38;5;232m",  #  0  near-black
    "\033[38;5;233m",  #  1
    "\033[38;5;234m",  #  2
    "\033[38;5;235m",  #  3
    "\033[38;5;237m",  #  4
    "\033[38;5;239m",  #  5
    "\033[38;5;241m",  #  6
    "\033[38;5;243m",  #  7
    "\033[38;5;245m",  #  8
    "\033[38;5;247m",  #  9
    "\033[38;5;249m",  # 10
    "\033[38;5;251m",  # 11
    "\033[38;5;253m",  # 12
    "\033[38;5;254m",  # 13
    "\033[38;5;255m",  # 14  near-white
    "\033[38;5;231m",  # 15  pure white (specular peak)
]

ROTATION_SPEED_A = 0.07
ROTATION_SPEED_B = 0.03
FRAME_TIME       = 1.0 / 60   # cap at 60 fps — plenty smooth

# Pre-compute sample angles once (reused every frame)
_J_RAW = np.arange(0, 628, 2, dtype=np.float32) / 100.0   # φ  ~314 values
_I_RAW = np.arange(0, 628, 1, dtype=np.float32) / 100.0   # θ  ~628 values
_J, _I = np.meshgrid(_J_RAW, _I_RAW)
_J = _J.ravel(); _I = _I.ravel()

# Pre-compute static trig (doesn't change with rotation)
_COS_J = np.cos(_J);  _SIN_J = np.sin(_J)
_COS_I = np.cos(_I);  _SIN_I = np.sin(_I)
_H     = _COS_J + 2   # (R + cos φ), major radius = 2


def get_terminal_size():
    s = shutil.get_terminal_size(fallback=(80, 24))
    return s.columns, s.lines


def render_frame(A, B, DW, DH):
    """Fully vectorised torus renderer using numpy."""
    n  = len(CHAR_SHADES)
    cA = math.cos(A); sA = math.sin(A)
    cB = math.cos(B); sB = math.sin(B)

    # Perspective inverse-depth
    D    = 1.0 / (_COS_I * _H * sA + _SIN_J * cA + 5.0)
    temp = _COS_I * _H * cA - _SIN_J * sA

    # Scale to fill terminal — X stretched to compensate for tall character cells
    xs = DW * 0.44
    ys = DH * 0.58

    sx = (DW / 2.0 + xs * D * (_SIN_I * _H * cB - temp * sB)).astype(np.int32)
    sy = (DH / 2.0 + ys * D * (_SIN_I * _H * sB + temp * cB)).astype(np.int32)

    # --- Lighting ---
    # Key light (Lambert diffuse, upper-left-front direction)
    L = (_SIN_J * sA - _COS_I * _COS_J * cA) * cB \
      - _COS_I * _COS_J * sA \
      - _SIN_J * cA \
      - _SIN_I * _COS_J * sB

    key  = np.maximum(0.0, L)             # front face only
    spec = key ** 9                        # very tight specular lobe → crisp highlight
    # Shadow side gets a faint fill so structure stays readable
    fill = np.maximum(0.0, -L) * 0.15

    brightness = 0.04 + 0.76 * key + 0.68 * spec + fill
    brightness = np.clip(brightness, 0.0, 1.0)

    # --- Z-buffer (vectorised) ---
    valid = (sx >= 0) & (sx < DW) & (sy >= 0) & (sy < DH)
    fidx  = (sx[valid] + DW * sy[valid]).astype(np.int32)
    fD    = D[valid]
    fB    = brightness[valid]

    # Among all samples that map to the same pixel, keep the one with highest D
    # (highest D = smallest actual depth = closest to viewer, 1/D perspective)
    order        = np.argsort(-fD)           # descending depth
    fidx_s       = fidx[order]
    fB_s         = fB[order]

    unique_idx, first = np.unique(fidx_s, return_index=True)
    final_B           = fB_s[first]

    ci_vals = np.clip((final_B * (n - 1)).astype(np.int32), 0, n - 1)

    # Fill character and color-index buffers
    ch_buf = np.full(DW * DH,  0,  dtype=np.int32)   # 0 = space
    ci_buf = np.zeros(DW * DH,     dtype=np.int32)
    ch_buf[unique_idx] = ci_vals                       # reuse ci as char index
    ci_buf[unique_idx] = ci_vals

    # --- Build output string (emit ANSI code only on color change) ---
    out = [CURSOR_HOME]
    for row in range(DH):
        parts   = []
        cur_ci  = -1
        base    = row * DW
        for col in range(DW):
            ci = ci_buf[base + col]
            ch = CHAR_SHADES[ch_buf[base + col]]
            if ci != cur_ci:
                parts.append(COLOR_MAP[ci])
                cur_ci = ci
            parts.append(ch)
        parts.append(RESET)
        out.append(''.join(parts))

    return '\n'.join(out)


def main():
    angle_A = 0.0
    angle_B = 0.0

    sys.stdout.write(HIDE_CURSOR + CLEAR_SCREEN)
    sys.stdout.flush()

    last_fps_check = time.time()
    frame_count    = 0
    current_fps    = 0

    try:
        while True:
            t0 = time.time()

            term_cols, term_rows = get_terminal_size()
            # Reserve bottom rows for status box
            DW = term_cols
            DH = max(5, term_rows - 5)

            frame = render_frame(angle_A, angle_B, DW, DH)

            frame_count += 1
            now = time.time()
            if now - last_fps_check >= 1.0:
                current_fps    = frame_count
                frame_count    = 0
                last_fps_check = now

            deg_a = math.degrees(angle_A) % 360
            deg_b = math.degrees(angle_B) % 360
            stats = (f"Made by Sami \u2764  |"
                     f"  A:{deg_a:5.1f}\u00b0  B:{deg_b:5.1f}\u00b0"
                     f"  |  FPS:{current_fps:3d}"
                     f"  |  {DW}x{DH}")
            hr  = '\u2500' * len(stats)
            box = (
                f"\n{RESET}\u250c{hr}\u2510\n"
                f"\u2502{stats}\u2502\n"
                f"\u2514{hr}\u2518\n"
            )

            sys.stdout.write(frame + box)
            sys.stdout.flush()

            angle_A += ROTATION_SPEED_A
            angle_B += ROTATION_SPEED_B
            if angle_A > 2 * math.pi: angle_A -= 2 * math.pi
            if angle_B > 2 * math.pi: angle_B -= 2 * math.pi

            dt = time.time() - t0
            if dt < FRAME_TIME:
                time.sleep(FRAME_TIME - dt)

    except KeyboardInterrupt:
        sys.stdout.write(CLEAR_SCREEN + CURSOR_HOME + RESET)
        print("Animation stopped. Thanks for watching! \U0001f369")

    finally:
        sys.stdout.write(SHOW_CURSOR + RESET)
        sys.stdout.flush()
        sys.exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nError: {e}")
        sys.stdout.write(SHOW_CURSOR + RESET)
        sys.exit(1)
