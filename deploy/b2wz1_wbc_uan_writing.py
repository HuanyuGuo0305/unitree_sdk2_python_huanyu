#!/usr/bin/env python3
"""
B2W + Z1 RL-WBC HANDWRITING on the real robot: world-frame trajectory replay,
MoCap base feedback, measured-state Z1 FK ink and a live MuJoCo digital twin.

    python3 deploy/b2wz1_wbc_uan_writing.py <net> deploy/configs/b2wz1_wbc_uan_writing.yaml

What it is
----------
The pretrained whole-body controller of deploy/b2wz1_wbc_uan.py (same ONNX,
400-D observation, 22-D action, 50 Hz inference, 500 Hz zero-order hold, Z1
firmware position PD, same startup gates and protection) receives, instead
of the random keypoint sampler, the two command terms it was trained on:

    base_command = [vx, vy, wz]  progress-synchronised locomotion scheduler
    ee_cmd_plb   = 9-D keypoints [kp0, kp1, kp2] in the PLB frame, built from a
                   WORLD-frame cursive writing target at every 50 Hz tick

The cursive generator, writing plane, EE orientation, virtual tool tip,
pen state machine, keypoint construction, WORLD->PLB arithmetic and
locomotion synchronisation are those of the MuJoCo demo (Reference A,
unitree_mujoco/simulate_python/deploy_mujoco/b2wz1_wbc_uan_writing.py). The
glyph table, curve code, generator and keypoint helpers are a VERBATIM copy
(that module imports torch and lives in another repository); --validate
checks the copy bit-for-bit against Reference A when it is importable. Only
the task-space profile is replayed: no simulated joint trajectory, no
recorded policy action.

The three references and what is taken from each
-------------------------------------------------
  A  sim writing demo ............ trajectory, plane, keypoints, scheduler, ink/viz style
  B  deploy/b2wz1_wbc_uan.py ..... WBCUANSim2Real / B2WLowLevel, imported UNCHANGED and
                                   subclassed: obs, ONNX, decode, 500 Hz loop, startup
                                   gates, A kill + safe hold, SELECT damping protection
  C  deploy/b2wz1_hl_retrieval_abs_uan_mocap.py
                                 .. NatNetClient, the RootOffset (mocap rigid body ->
                                   base_link) convention and its "must be calibrated"
                                   refusal, utils/mj_visualizer.MujocoDebugVisualizer
                                   (FK-only twin: mj_forward, never mj_step)

Frames
------
    M    calibrated MoCap world (Z-up after the NatNet up-axis conversion)
    R    Motive rigid body "B2"
    B    base_link             T_MB = T_MR @ T_RB  (utils.mocap_frames.RootOffset)
    W    writing world = INITIAL PROJECTED BASE FRAME, built ONCE at arming:
             origin = [x_B0, y_B0, ground_z] in M, +X = initial base heading,
             +Z = up.   T_WB(t) = inv(T_MW) @ T_MB(t)
    PLB  projected level base: origin [x_B, y_B, ee_ground_z] in W, yaw-only
         base orientation (the WBC's own convention, same arithmetic)

    kp_PLB_i = R_yaw^T (kp_W_i - p_PLB)            (Reference A world_points_to_plb)
    tip_W    = T_WB(mocap) @ T_B_Z1 @ T_Z1_EE(q_measured) @ tool_tip_offset

The policy itself keeps observing the onboard IMU (projected gravity, body
angular velocity) exactly as Reference B; MoCap is used only for the W->PLB
command, the actual-ink reconstruction and the twin.

Actual ink
----------
Magenta ink is reconstructed from MEASURED states only: MoCap base pose
interpolated to the timestamp of the measured Z1 joint state, Z1 SDK forward
kinematics of the measured joints (YAML mount, verified against the MuJoCo
gripperStator) and the virtual tool-tip offset. It is a measured-state FK
reconstruction; the pen tip itself is not observed by MoCap. Ink is only
appended while the commanded pen is down and the sample is valid, and it is
never connected across a pen lift, a stroke change or an invalid/stale/
discontinuous sample.

Task state machine (writing layer above Reference B's startup gates)
--------------------------------------------------------------------
    INIT     Reference B gates: A -> arm default, A -> legs default,
             A -> start RL (only accepted with live, consistent MoCap)
    READY    WBC holds the measured initial EE pose in PLB; sticks drive the base
    ARMED    START #1: stationary + MoCap + preflight checks pass -> W is fixed,
             plane anchored, desired path shown. B (or any motion) disarms.
    WRITING  START #2: approach -> write (pen up/down)
    DONE     base stops, arm retracts to the READY hold pose, ink is kept
    HOLD     abort: MoCap fault, workspace/safety limit, or stick override.
             EE command frozen in PLB, base command zero (sticks allowed).
    PROTECT  Reference B damping protection (SELECT, Z1 PASSIVE, or
             safety.fault_action: protect)
  A (after release) = kill + 0.5 s stiff safe hold, as Reference B.

Visualizer
----------
A separate process (multiprocessing "spawn") runs a MujocoDebugVisualizer
subclass: robot twin from MoCap + measured joints (mj_forward only), desired
path in cyan, measured ink in magenta. The control loop only does
queue.put_nowait() on a bounded queue at the visualizer rate; ink points are
batched and resent until accepted, so a slow renderer drops frames, not ink.

Modes
-----
    --validate                      offline tests, no DDS, no hardware
    --replay LOG.npz [--snapshot PNG] [--video MP4] [--headless]
    <net> <yaml> --task mirror      real startup, WBC stands, writing disabled
    <net> <yaml> [--text Loco]      supervised real-robot handwriting
    <net> <yaml> --dry-run          Reference B dry run + writing preflight

UAN is simulation-only and is NOT deployed here (Reference B refuses the key).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue as queue_mod
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

_DEPLOY_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_DEPLOY_DIR, ".."))
for _p in (_PROJECT_ROOT, _DEPLOY_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Reference B, imported unchanged. Importing it does not touch hardware (its
# SDK imports are lazy); it pulls in onnxruntime and utils.remote_controller.
import b2wz1_wbc_uan as wbc_ref  # noqa: E402

from utils.math import (  # noqa: E402
    euler_xyz_from_quat_wxyz,
    quat_apply_inverse_wxyz,
    quat_apply_wxyz,
    quat_conjugate_wxyz,
    quat_from_rotmat_wxyz,
    quat_from_yaw_wxyz,
    quat_mul_wxyz,
    quat_normalize_wxyz,
    quat_rotate_inverse_numpy,
    quat_slerp_wxyz,
    quat_unique_wxyz,
)
from utils.mocap_frames import (  # noqa: E402
    RootOffset,
    load_root_offset,
    q_conj,
    q_from_axis_angle,
    q_mul,
    q_normalize,
    q_to_mat,
)
from utils.remote_controller import KeyMap  # noqa: E402


def resolve_path(p):
    if p is None:
        return None
    p = os.path.expanduser(str(p))
    return p if os.path.isabs(p) else os.path.abspath(os.path.join(_PROJECT_ROOT, p))


# Line ranges of Reference A copied verbatim below (checked by --validate).
REFERENCE_A_VERBATIM = "b2wz1_wbc_uan_writing.py lines 101-421, 429-741, 2194-2205"

# =============================================================================
# BEGIN VERBATIM COPY of Reference A (b2wz1_wbc_uan_writing.py lines 101-421)
# =============================================================================

# =============================================================================
# 1. Cursive vector-stroke alphabet
# =============================================================================
#
# Units: letter_height H. Baseline y=0, x-height y=0.5, ascender/cap y=1.0,
# descender y=-0.45. Each glyph:
#   w     : advance width (before letter_spacing)
#   main  : control points of the stroke that joins the previous and next
#           letters of the word (entry -> letter body -> exit tail)
#   main_after_high : optional variant used when the previous letter of the
#           word exits high (y > 0.3, e.g. o, v, w)
#   pre   : isolated strokes drawn before the main stroke (e.g. R stem)
#   post  : isolated strokes drawn after the main stroke (i/j dots, t/x cross)
#   isolated : True for glyphs that never join (hyphen)
# Control points are interpolated with a centripetal Catmull-Rom spline, so
# reversals (n, m, i) become rounded cusps that a tracking controller can
# follow, and consecutive letters join through the exit tail of the previous
# glyph into the first control point of the next.

_DOT = lambda x: [[(x - 0.02, 0.70), (x + 0.03, 0.75)]]  # noqa: E731

GLYPHS = {
    # ---------------- lowercase ----------------
    "a": dict(w=0.52, main=[(0.40, 0.42), (0.24, 0.50), (0.07, 0.38), (0.04, 0.14), (0.16, 0.00),
                            (0.33, 0.12), (0.41, 0.50), (0.38, 0.10), (0.46, 0.00), (0.56, 0.12)]),
    "b": dict(w=0.48, main=[(0.08, 0.25), (0.27, 0.75), (0.25, 0.98), (0.13, 0.95), (0.10, 0.60),
                            (0.09, 0.08), (0.20, 0.00), (0.36, 0.13), (0.35, 0.40), (0.22, 0.46),
                            (0.32, 0.44), (0.48, 0.45)]),
    # c: entry on the LEFT of the bowl + small top curl, so a connector rising
    # from a baseline exit does not cut through the bowl (that crossing, once
    # rounded by the WBC, reads as 'e'). After a high exit (o, v, w, b, r) the
    # connector arrives along the top, so the top-entry form is used instead.
    "c": dict(w=0.46, main=[(0.10, 0.30), (0.13, 0.46), (0.27, 0.52), (0.36, 0.49), (0.33, 0.43),
                            (0.24, 0.48), (0.11, 0.40), (0.06, 0.18), (0.17, 0.01), (0.33, 0.03), (0.46, 0.14)],
              main_after_high=[(0.30, 0.44), (0.38, 0.50), (0.33, 0.52), (0.22, 0.47), (0.08, 0.34),
                               (0.06, 0.12), (0.18, 0.00), (0.34, 0.04), (0.46, 0.14)]),
    "d": dict(w=0.58, main=[(0.38, 0.42), (0.22, 0.50), (0.06, 0.36), (0.04, 0.12), (0.17, 0.00),
                            (0.33, 0.13), (0.43, 1.00), (0.40, 0.10), (0.48, 0.00), (0.58, 0.12)]),
    "e": dict(w=0.46, main=[(0.04, 0.16), (0.28, 0.28), (0.34, 0.42), (0.22, 0.50), (0.08, 0.36),
                            (0.08, 0.10), (0.20, 0.00), (0.34, 0.03), (0.46, 0.14)]),
    "f": dict(w=0.46, main=[(0.06, 0.25), (0.25, 0.80), (0.25, 1.00), (0.14, 0.95), (0.12, 0.50),
                            (0.10, -0.38), (0.04, -0.42), (0.06, -0.25), (0.16, 0.00), (0.30, 0.08),
                            (0.46, 0.14)]),
    "g": dict(w=0.52, main=[(0.38, 0.42), (0.22, 0.50), (0.06, 0.36), (0.05, 0.13), (0.18, 0.02),
                            (0.34, 0.14), (0.41, 0.50), (0.38, -0.32), (0.26, -0.45), (0.12, -0.38),
                            (0.24, -0.16), (0.52, 0.10)]),
    "h": dict(w=0.55, main=[(0.06, 0.25), (0.25, 0.75), (0.24, 0.98), (0.12, 0.95), (0.10, 0.60),
                            (0.08, 0.00), (0.15, 0.35), (0.27, 0.50), (0.37, 0.36), (0.37, 0.08),
                            (0.45, 0.00), (0.55, 0.12)]),
    "i": dict(w=0.34, main=[(0.14, 0.50), (0.11, 0.06), (0.22, 0.00), (0.34, 0.14)],
              post=_DOT(0.15)),
    "j": dict(w=0.36, main=[(0.16, 0.50), (0.14, -0.34), (0.06, -0.45), (0.01, -0.36), (0.12, -0.15),
                            (0.36, 0.12)],
              post=_DOT(0.17)),
    "k": dict(w=0.52, main=[(0.06, 0.25), (0.25, 0.75), (0.24, 0.98), (0.12, 0.95), (0.10, 0.60),
                            (0.08, 0.00), (0.12, 0.30), (0.30, 0.50), (0.35, 0.36), (0.15, 0.26),
                            (0.30, 0.18), (0.39, 0.02), (0.52, 0.12)]),
    "l": dict(w=0.40, main=[(0.06, 0.25), (0.26, 0.72), (0.28, 0.96), (0.18, 1.00), (0.12, 0.84),
                            (0.12, 0.40), (0.15, 0.05), (0.27, 0.00), (0.40, 0.14)]),
    "m": dict(w=0.80, main=[(0.06, 0.45), (0.05, 0.00), (0.12, 0.35), (0.21, 0.50), (0.29, 0.36),
                            (0.29, 0.00), (0.36, 0.35), (0.46, 0.50), (0.54, 0.36), (0.55, 0.08),
                            (0.63, 0.00), (0.74, 0.12)]),
    "n": dict(w=0.60, main=[(0.06, 0.45), (0.05, 0.00), (0.12, 0.35), (0.23, 0.50), (0.32, 0.36),
                            (0.32, 0.08), (0.40, 0.00), (0.52, 0.12)]),
    "o": dict(w=0.52, main=[(0.36, 0.45), (0.21, 0.50), (0.06, 0.35), (0.07, 0.10), (0.21, 0.00),
                            (0.36, 0.12), (0.37, 0.38), (0.29, 0.50), (0.38, 0.46), (0.52, 0.45)]),
    "p": dict(w=0.56, main=[(0.10, 0.52), (0.08, 0.10), (0.07, -0.45), (0.09, 0.05), (0.16, 0.38),
                            (0.31, 0.50), (0.43, 0.32), (0.33, 0.05), (0.13, 0.10), (0.36, 0.02),
                            (0.56, 0.14)]),
    "q": dict(w=0.56, main=[(0.38, 0.42), (0.22, 0.50), (0.06, 0.36), (0.05, 0.13), (0.18, 0.02),
                            (0.34, 0.14), (0.40, 0.50), (0.38, -0.40), (0.31, -0.30), (0.42, -0.05),
                            (0.56, 0.12)]),
    "r": dict(w=0.46, main=[(0.05, 0.45), (0.13, 0.52), (0.21, 0.43), (0.30, 0.46), (0.26, 0.20),
                            (0.27, 0.02), (0.36, 0.00), (0.46, 0.12)]),
    "s": dict(w=0.46, main=[(0.16, 0.52), (0.31, 0.24), (0.29, 0.05), (0.13, 0.01), (0.05, 0.08),
                            (0.25, 0.03), (0.46, 0.14)]),
    "t": dict(w=0.38, main=[(0.16, 0.82), (0.12, 0.06), (0.24, 0.00), (0.38, 0.14)],
              post=[[(0.02, 0.52), (0.32, 0.54)]]),
    "u": dict(w=0.54, main=[(0.06, 0.48), (0.05, 0.10), (0.15, 0.00), (0.29, 0.14), (0.33, 0.50),
                            (0.33, 0.08), (0.42, 0.00), (0.54, 0.12)]),
    "v": dict(w=0.48, main=[(0.05, 0.46), (0.12, 0.25), (0.21, 0.00), (0.32, 0.28), (0.36, 0.50),
                            (0.30, 0.45), (0.48, 0.45)]),
    "w": dict(w=0.64, main=[(0.05, 0.46), (0.08, 0.10), (0.17, 0.00), (0.27, 0.15), (0.29, 0.40),
                            (0.31, 0.10), (0.40, 0.00), (0.50, 0.20), (0.52, 0.50), (0.46, 0.45),
                            (0.64, 0.45)]),
    "x": dict(w=0.46, main=[(0.05, 0.45), (0.15, 0.50), (0.25, 0.25), (0.35, 0.02), (0.46, 0.12)],
              post=[[(0.36, 0.46), (0.12, 0.04)]]),
    "y": dict(w=0.52, main=[(0.05, 0.46), (0.07, 0.10), (0.17, 0.00), (0.30, 0.15), (0.34, 0.50),
                            (0.32, -0.34), (0.22, -0.45), (0.12, -0.38), (0.25, -0.15), (0.52, 0.10)]),
    "z": dict(w=0.50, main=[(0.05, 0.45), (0.20, 0.50), (0.36, 0.47), (0.08, 0.02), (0.25, 0.03),
                            (0.40, 0.00), (0.50, 0.12)]),
    # ---------------- uppercase (subset) ----------------
    "C": dict(w=0.62, main=[(0.48, 0.80), (0.56, 0.92), (0.42, 1.00), (0.17, 0.90), (0.04, 0.50), (0.13, 0.08),
                            (0.36, 0.00), (0.62, 0.14)]),
    "L": dict(w=0.66, main=[(0.22, 0.70), (0.46, 0.97), (0.34, 1.00), (0.26, 0.80), (0.20, 0.36),
                            (0.12, 0.05), (0.02, 0.04), (0.07, 0.12), (0.26, 0.03), (0.52, 0.00),
                            (0.66, 0.12)]),
    "M": dict(w=0.80, main=[(0.04, 0.00), (0.11, 0.80), (0.19, 1.00), (0.26, 0.70), (0.29, 0.00),
                            (0.37, 0.80), (0.45, 1.00), (0.52, 0.70), (0.55, 0.06), (0.65, 0.00),
                            (0.78, 0.12)]),
    "R": dict(w=0.66, pre=[[(0.14, 0.96), (0.12, 0.50), (0.10, 0.00)]],
              main=[(0.12, 0.90), (0.32, 1.00), (0.47, 0.86), (0.42, 0.62), (0.22, 0.52),
                    (0.14, 0.55), (0.30, 0.44), (0.42, 0.10), (0.53, 0.00), (0.66, 0.12)]),
    "S": dict(w=0.60, main=[(0.02, 0.10), (0.26, 0.56), (0.46, 0.94), (0.36, 1.00), (0.23, 0.88),
                            (0.26, 0.64), (0.45, 0.44), (0.45, 0.14), (0.30, 0.00), (0.12, 0.04),
                            (0.09, 0.12), (0.27, 0.07), (0.60, 0.12)]),
    # ---------------- punctuation ----------------
    "-": dict(w=0.38, isolated=True, main=[(0.04, 0.26), (0.32, 0.27)]),
}
SUPPORTED_CHARACTERS = "".join(sorted(GLYPHS.keys())) + " "


def validate_text(text: str):
    bad = sorted({c for c in text if c != " " and c not in GLYPHS})
    if bad:
        raise ValueError(
            f"Unsupported character(s) {bad} in writing text {text!r}. "
            f"Supported: lowercase a-z, uppercase {sorted(c for c in GLYPHS if c.isupper())}, "
            f"'-' and space. Add a glyph to GLYPHS to extend."
        )
    if not text.strip():
        raise ValueError("Writing text is empty.")


# =============================================================================
# 2. Curve utilities
# =============================================================================

def _dedupe(points, tol=1e-7):
    out = [points[0]]
    for p in points[1:]:
        if np.linalg.norm(p - out[-1]) > tol:
            out.append(p)
    return np.asarray(out)


def catmull_rom_chain(points, alpha=0.5, samples_per_seg=48):
    """Centripetal Catmull-Rom through all control points (2-D or 3-D).

    Returns dense samples and, for each sample, the index of the segment
    (control interval) it belongs to.
    """
    P = _dedupe(np.asarray(points, dtype=np.float64))
    n = len(P)
    if n == 1:
        return P.copy(), np.zeros(1, dtype=int)
    if n == 2:
        s = np.linspace(0.0, 1.0, samples_per_seg + 1)[:, None]
        return P[0] + s * (P[1] - P[0]), np.zeros(samples_per_seg + 1, dtype=int)
    ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out, seg_ids = [], []
    for i in range(n - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-9) ** alpha
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-9) ** alpha
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-9) ** alpha
        last = i == n - 2
        ts = np.linspace(t1, t2, samples_per_seg + (1 if last else 0), endpoint=last)[:, None]
        a1 = (t1 - ts) / (t1 - t0) * p0 + (ts - t0) / (t1 - t0) * p1
        a2 = (t2 - ts) / (t2 - t1) * p1 + (ts - t1) / (t2 - t1) * p2
        a3 = (t3 - ts) / (t3 - t2) * p2 + (ts - t2) / (t3 - t2) * p3
        b1 = (t2 - ts) / (t2 - t0) * a1 + (ts - t0) / (t2 - t0) * a2
        b2 = (t3 - ts) / (t3 - t1) * a2 + (ts - t1) / (t3 - t1) * a3
        c = (t2 - ts) / (t2 - t1) * b1 + (ts - t1) / (t2 - t1) * b2
        out.append(c)
        seg_ids.append(np.full(len(c), i, dtype=int))
    return np.vstack(out), np.concatenate(seg_ids)


def resample_by_arclength(pts, ds, labels=None):
    pts = np.asarray(pts, dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(s[-1])
    n = max(2, int(np.ceil(L / ds)) + 1)
    s_new = np.linspace(0.0, L, n)
    out = np.column_stack([np.interp(s_new, s, pts[:, k]) for k in range(pts.shape[1])])
    lab = None
    if labels is not None:
        idx = np.clip(np.searchsorted(s, s_new, side="right") - 1, 0, len(labels) - 1)
        lab = np.asarray(labels)[idx]
    return out, s_new, lab


def gaussian_smooth_polyline(pts, sigma_m, ds):
    """Smooth a uniformly resampled polyline; endpoints are pinned."""
    if sigma_m <= 0.0 or len(pts) < 5:
        return pts
    sig = sigma_m / ds
    half = int(np.ceil(3 * sig))
    if half < 1:
        return pts
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sig) ** 2)
    k /= k.sum()
    pad = np.vstack([np.repeat(pts[:1], half, 0), pts, np.repeat(pts[-1:], half, 0)])
    sm = np.column_stack([np.convolve(pad[:, j], k, mode="valid") for j in range(pts.shape[1])])
    sm[0], sm[-1] = pts[0], pts[-1]
    return sm


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def lift_bump(s):
    """Zero value/velocity/acceleration at both ends, peak 1 at s=0.5."""
    s = np.clip(s, 0.0, 1.0)
    return 64.0 * (s * (1.0 - s)) ** 3


def curvature_speed_profile(pts, ds, v_max, a_lat, a_tan):
    """Arc-length speed profile: curvature limit + accel limits, zero at ends."""
    n = len(pts)
    if n < 3:
        return np.zeros(n)
    d1 = np.gradient(pts, ds, axis=0)
    d2 = np.gradient(d1, ds, axis=0)
    cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    kappa = np.abs(cross) / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-9)
    v = np.minimum(v_max, np.sqrt(a_lat / np.maximum(kappa, 1e-6)))
    v[0] = 0.0
    for i in range(1, n):
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * a_tan * ds))
    v[-1] = 0.0
    for i in range(n - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * a_tan * ds))
    return v


# =============================================================================
# 3. Frames and EE keypoint construction
# =============================================================================

def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rotmat_from_rpy(roll, pitch, yaw):
    """R = Rz(yaw) Ry(pitch) Rx(roll), consistent with euler_xyz_from_quat_wxyz."""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


class WritingPlane:
    """World-fixed vertical writing plane.

    u = writing direction (horizontal, yaw `yaw`), v = world up.
    n_view = u x v points toward the reader; the writer (robot) is on the
    opposite side, n_writer = -n_view.  Pen lift moves along n_writer.
    """

    def __init__(self, origin_w, yaw):
        self.origin = np.asarray(origin_w, dtype=np.float64).reshape(3)
        self.yaw = float(yaw)
        self.u = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        self.v = np.array([0.0, 0.0, 1.0])
        self.n_view = np.cross(self.u, self.v)
        self.n_writer = -self.n_view

    def to_world(self, uv, lift=None):
        uv = np.atleast_2d(uv)
        p = self.origin + uv[:, :1] * self.u + uv[:, 1:2] * self.v
        if lift is not None:
            p = p + np.asarray(lift).reshape(-1, 1) * self.n_writer
        return p

    def to_plane(self, p_w):
        d = np.atleast_2d(p_w) - self.origin
        return np.column_stack([d @ self.u, d @ self.v, d @ self.n_writer])


def ee_keypoints_world(p_ee_w, R_ee_w, kp_dx, kp_dz):
    """Original three-keypoint convention, expressed in WORLD."""
    p = np.asarray(p_ee_w, dtype=np.float64)
    R = np.asarray(R_ee_w, dtype=np.float64)
    return np.stack([p, p + R @ np.array([kp_dx, 0.0, 0.0]), p + R @ np.array([0.0, 0.0, kp_dz])])


def world_points_to_plb(points_w, plb_pos_w, plb_quat_w):
    """Same arithmetic as compute_ee_current_kp_plb (quat_apply_inverse_wxyz)."""
    return np.stack([
        quat_apply_inverse_wxyz(plb_quat_w, np.asarray(p, dtype=np.float32) - plb_pos_w)
        for p in np.atleast_2d(points_w)
    ]).astype(np.float32)


def plb_points_to_world(points_plb, plb_pos_w, plb_quat_w):
    return np.stack([
        plb_pos_w + quat_apply_wxyz(plb_quat_w, np.asarray(p, dtype=np.float32))
        for p in np.atleast_2d(points_plb)
    ]).astype(np.float64)


def ee_cmd_plb_from_world_pose(p_ee_w, R_ee_w, plb_pos_w, plb_quat_w, kp_dx, kp_dz):
    kps_w = ee_keypoints_world(p_ee_w, R_ee_w, kp_dx, kp_dz)
    return world_points_to_plb(kps_w, plb_pos_w, plb_quat_w).reshape(9)


def ee_pose_from_kp_plb(kp_plb, kp_dx, kp_dz):
    """Recover (p, R) in PLB from a rigid 9-D keypoint command."""
    k = np.asarray(kp_plb, dtype=np.float64).reshape(3, 3)
    x = (k[1] - k[0]) / kp_dx
    z = (k[2] - k[0]) / kp_dz
    x /= np.linalg.norm(x)
    z = z - (z @ x) * x
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return k[0].copy(), np.column_stack([x, y, z])



def quat_to_rotmat_wxyz(q):
    # Reference A computes this with mujoco.mju_quat2Mat; the control process
    # must not need MuJoCo, so the float64 helper of utils.mocap_frames is used.
    return q_to_mat(np.asarray(q, dtype=np.float64))


# ---- VERBATIM COPY of Reference A lines 429-741 ----

# =============================================================================
# 4. Cursive writing trajectory generator
# =============================================================================

class WritingTrajectory:
    """Time-sampled (control_dt) writing timeline in plane coordinates."""

    def __init__(self, dt, uvl, pen_down, stroke_id, char_id, kind, strokes_uv, stroke_chars,
                 text, letter_height, ds, x_height=None):
        self.dt = dt
        self.ds = ds
        self.uvl = uvl                    # (N,3): u, v, lift  [m]
        self.pen_down = pen_down          # (N,) bool
        self.stroke_id = stroke_id        # (N,) int  (-1 during pen-up)
        self.char_id = char_id            # (N,) int  index into text (-1 if none)
        self.kind = kind                  # (N,) int  0 settle, 1 draw, 2 transition
        self.strokes_uv = strokes_uv      # list of (M,2) desired pen-down strokes
        self.stroke_chars = stroke_chars  # list of str labels
        self.text = text
        self.letter_height = letter_height
        self.x_height = 0.5 * letter_height if x_height is None else x_height
        self.N = len(uvl)
        self.duration = (self.N - 1) * dt

    def sample(self, tau):
        """Linear interpolation in time; discrete fields from the floor sample."""
        x = np.clip(tau / self.dt, 0.0, self.N - 1)
        i0 = int(np.floor(x))
        i1 = min(i0 + 1, self.N - 1)
        a = x - i0
        uvl = (1 - a) * self.uvl[i0] + a * self.uvl[i1]
        return uvl, bool(self.pen_down[i0]), int(self.stroke_id[i0]), int(self.char_id[i0]), int(self.kind[i0])


KIND_SETTLE, KIND_DRAW, KIND_TRANSITION = 0, 1, 2


class CursiveWritingTrajectoryGenerator:
    """Text -> connected cursive strokes -> arc-length / curvature timed path.

    1. Layout: each word is one connected main chain (glyph main strokes joined
       through their exit tails); isolated glyphs (hyphen), pre-strokes (R stem)
       and post-strokes (i dot, t cross) break the chain and become separate
       pen-down strokes.  With dot_policy='per_letter' a dot/cross is drawn
       right after its letter and the chain resumes exactly at the previous
       exit point, so the workspace never has to travel back over a word.
    2. Geometry: italic shear, centripetal Catmull-Rom spline, uniform
       arc-length resampling, Gaussian smoothing (stroke_smoothing).
    3. Timing: curvature-limited speed (writing_speed, max_lateral_accel) with
       tangential accel limits; zero speed at every stroke start/end.
    4. Pen-up: min-jerk transfer between strokes with a smooth lift bump along
       the plane normal toward the writer, followed by a settle dwell.
    """

    def __init__(self, wcfg, control_dt):
        self.dt = float(control_dt)
        self.H = float(wcfg["letter_height"])
        # Independent horizontal scale: glyph x unit = H * width_scale. < 1
        # gives a vertically exaggerated cursive (tall, narrow letters).
        self.Hx = self.H * float(wcfg.get("width_scale", 1.0))
        # Vertical proportions (fractions of H). The glyph table uses x-height
        # 0.5 and descender 0.45; control points are remapped piecewise
        # linearly BEFORE the spline, so curves stay smooth.
        self.xh = float(wcfg.get("x_height_ratio", 0.5))
        self.desc = float(wcfg.get("descender_ratio", 0.45))
        self.letter_spacing = float(wcfg.get("letter_spacing", 0.01))
        self.word_spacing = float(wcfg.get("word_spacing", 0.10))
        self.slant = np.deg2rad(float(wcfg.get("slant_deg", 10.0)))
        self.v_max = float(wcfg["writing_speed"])
        self.a_lat = float(wcfg.get("max_lateral_accel", 0.6))
        self.a_tan = float(wcfg.get("max_tangential_accel", 0.5))
        self.smooth = float(wcfg.get("stroke_smoothing", 0.003))
        self.alpha = float(wcfg.get("spline_alpha", 0.5))
        self.ds = float(wcfg.get("resample_ds", 0.001))
        self.dot_policy = str(wcfg.get("dot_policy", "per_letter"))
        # "auto": context-dependent glyph forms (main_after_high); "legacy":
        # always the original form (reproduces the V1 demo exactly)
        self.glyph_variants = str(wcfg.get("glyph_variants", "auto"))
        self.lift = float(wcfg.get("pen_lift_distance", 0.03))
        self.T_trans_min = float(wcfg.get("stroke_transition_duration", 0.8))
        self.v_trans = float(wcfg.get("transition_max_speed", 0.25))
        self.T_settle = float(wcfg.get("stroke_settle_duration", 0.3))
        self.T_initial_settle = float(wcfg.get("initial_settle_duration", 0.5))
        if self.dot_policy not in ("per_letter", "per_word"):
            raise ValueError(f"dot_policy must be per_letter|per_word, got {self.dot_policy}")

    # ---- layout --------------------------------------------------------------
    def layout(self, text):
        """Return list of (control_points_H (K,2), char_index_per_point (K,), label)."""
        validate_text(text)
        strokes = []
        chain, chain_chars = [], []
        pending_post = []
        cursor = 0.0
        H, Hx = self.H, self.Hx

        def flush_chain():
            nonlocal chain, chain_chars
            if len(chain) >= 2:
                label = "".join(dict.fromkeys(text[c] for c in chain_chars if c >= 0))
                strokes.append((np.array(chain), np.array(chain_chars), label))
            chain, chain_chars = [], []

        def flush_posts():
            nonlocal pending_post
            for pts, ci in pending_post:
                strokes.append((pts, np.full(len(pts), ci), text[ci] + "'"))
            pending_post = []

        for ci, ch in enumerate(text):
            if ch == " ":
                flush_chain()
                flush_posts()
                cursor += self.word_spacing / Hx
                continue
            g = GLYPHS[ch]
            off = np.array([cursor, 0.0])
            if g.get("isolated", False):
                flush_chain()
                flush_posts()
                pts = np.array(g["main"]) + off
                strokes.append((pts, np.full(len(pts), ci), ch))
                cursor += g["w"] + self.letter_spacing / Hx
                continue
            for pre in g.get("pre", []):
                flush_chain()
                pts = np.array(pre) + off
                strokes.append((pts, np.full(len(pts), ci), ch + "|"))
            after_high = "main_after_high" in g and (
                self.glyph_variants == "legacy" or (bool(chain) and chain[-1][1] > 0.3))
            main = np.array(g["main_after_high"] if after_high else g["main"]) + off
            if not chain:
                x0, y0 = main[0]
                if y0 > 0.15:  # lead-in upstroke for a word-initial letter
                    chain.append(np.array([x0 - 0.10, max(0.0, y0 - 0.35)]))
                    chain_chars.append(ci)
            for p in main:
                chain.append(p)
                chain_chars.append(ci)
            posts = [(np.array(p) + off, ci) for p in g.get("post", [])]
            if posts:
                if self.dot_policy == "per_letter":
                    exit_pt = chain[-1].copy()
                    flush_chain()
                    pending_post.extend(posts)
                    flush_posts()
                    chain, chain_chars = [exit_pt], [ci]  # resume at the exit point
                else:
                    pending_post.extend(posts)
            cursor += g["w"] + self.letter_spacing / Hx
        flush_chain()
        flush_posts()
        # Scale to metres (independent x / y scale, vertical proportions) and
        # apply italic shear about the baseline.
        out = []
        for pts, chars, label in strokes:
            uv = np.column_stack([pts[:, 0] * Hx, self.vertical_map(pts[:, 1]) * H])
            uv[:, 0] = uv[:, 0] + uv[:, 1] * np.tan(self.slant)
            out.append((uv, chars, label))
        return out

    def vertical_map(self, y):
        """Glyph-table y (x-height 0.5, cap 1.0, descender -0.45) -> fraction of H."""
        y = np.asarray(y, dtype=np.float64)
        lo = y * (self.desc / 0.45)
        mid = y * (self.xh / 0.5)
        hi = self.xh + (y - 0.5) * ((1.0 - self.xh) / 0.5)
        return np.where(y < 0.0, lo, np.where(y <= 0.5, mid, hi))

    # ---- geometry ------------------------------------------------------------
    def stroke_geometry(self, uv_ctrl, chars):
        dense, seg = catmull_rom_chain(uv_ctrl, alpha=self.alpha)
        # map dense samples to the char of the control point that ends their interval
        uv_d = _dedupe(np.asarray(uv_ctrl))
        # _dedupe may drop points; build char per deduped point
        keep, last = [0], np.asarray(uv_ctrl)[0]
        for k, p in enumerate(np.asarray(uv_ctrl)[1:], start=1):
            if np.linalg.norm(p - last) > 1e-7:
                keep.append(k)
                last = p
        chars_d = np.asarray(chars)[keep]
        lab_dense = chars_d[np.clip(seg + 1, 0, len(chars_d) - 1)] if len(uv_d) > 1 else chars_d[:1]
        pts, s, lab = resample_by_arclength(dense, self.ds, lab_dense)
        pts = gaussian_smooth_polyline(pts, self.smooth, self.ds)
        pts, s, lab2 = resample_by_arclength(pts, self.ds, lab)
        return pts, s, lab2

    def time_stroke(self, pts):
        v = curvature_speed_profile(pts, self.ds, self.v_max, self.a_lat, self.a_tan)
        seg_t = 2.0 * self.ds / np.maximum(v[:-1] + v[1:], 1e-9)
        t = np.concatenate([[0.0], np.cumsum(seg_t)])
        return t, v

    # ---- assembly ------------------------------------------------------------
    def build(self, text):
        strokes = self.layout(text)
        dt = self.dt
        uvl, pen, sid, cid, kind = [], [], [], [], []
        strokes_uv, labels = [], []

        def hold(p, n_steps, c):
            for _ in range(n_steps):
                uvl.append([p[0], p[1], 0.0]); pen.append(False); sid.append(-1); cid.append(c)
                kind.append(KIND_SETTLE)

        prev_end = None
        for k, (uv_ctrl, chars, label) in enumerate(strokes):
            pts, s, lab = self.stroke_geometry(uv_ctrl, chars)
            t, _ = self.time_stroke(pts)
            if prev_end is None:
                hold(pts[0], max(1, int(round(self.T_initial_settle / dt))), int(lab[0]))
            else:
                d = float(np.linalg.norm(pts[0] - prev_end))
                T = max(self.T_trans_min, 1.875 * d / max(self.v_trans, 1e-6))
                n = max(2, int(np.ceil(T / dt)))
                for j in range(1, n + 1):
                    a = j / n
                    p = prev_end + (pts[0] - prev_end) * min_jerk(a)
                    uvl.append([p[0], p[1], self.lift * lift_bump(a)]); pen.append(False)
                    sid.append(-1); cid.append(int(lab[0])); kind.append(KIND_TRANSITION)
                hold(pts[0], int(round(self.T_settle / dt)), int(lab[0]))
            # pen-down stroke at uniform dt
            tq = np.arange(0.0, t[-1], dt)
            tq = np.append(tq, t[-1])
            sq = np.interp(tq, t, s)
            uq = np.interp(sq, s, pts[:, 0])
            vq = np.interp(sq, s, pts[:, 1])
            lq = lab[np.clip(np.searchsorted(s, sq), 0, len(lab) - 1)]
            for j in range(len(tq)):
                uvl.append([uq[j], vq[j], 0.0]); pen.append(True); sid.append(k); cid.append(int(lq[j]))
                kind.append(KIND_DRAW)
            strokes_uv.append(pts)
            labels.append(label)
            prev_end = pts[-1]
        # trailing pen-up lift so the final command is off the plane
        n = max(2, int(np.ceil(self.T_trans_min / dt)))
        for j in range(1, n + 1):
            a = j / n
            uvl.append([prev_end[0], prev_end[1], self.lift * min_jerk(a)]); pen.append(False)
            sid.append(-1); cid.append(cid[-1]); kind.append(KIND_TRANSITION)
        return WritingTrajectory(
            dt, np.asarray(uvl), np.asarray(pen), np.asarray(sid), np.asarray(cid),
            np.asarray(kind), strokes_uv, labels, text, self.H, self.ds, x_height=self.xh * self.H,
        )


def trajectory_report(traj: WritingTrajectory):
    uv = traj.uvl[:, :2]
    step = np.linalg.norm(np.diff(traj.uvl, axis=0), axis=1)
    vel = step / traj.dt
    acc = np.linalg.norm(np.diff(np.diff(traj.uvl, axis=0), axis=0), axis=1) / traj.dt ** 2
    path_len = sum(float(np.sum(np.linalg.norm(np.diff(s, axis=0), axis=1))) for s in traj.strokes_uv)
    t_draw = float(np.sum(traj.pen_down)) * traj.dt
    return dict(
        text=traj.text,
        n_strokes=len(traj.strokes_uv),
        duration_s=traj.duration,
        pen_down_time_s=t_draw,
        pen_down_path_m=path_len,
        u_extent_m=[float(uv[:, 0].min()), float(uv[:, 0].max())],
        v_extent_m=[float(uv[:, 1].min()), float(uv[:, 1].max())],
        max_speed_mps=float(vel.max()),
        max_accel_mps2=float(acc.max()),
        mean_progress_speed_mps=float((uv[-1, 0] - uv[0, 0]) / max(traj.duration, 1e-9)),
        all_finite=bool(np.all(np.isfinite(traj.uvl))),
    )


# =============================================================================
# 5. Trained-command workspace reference
# =============================================================================

class TrainedCommandWorkspace:
    """Workspace guard derived from the WBC's own training command table.

    The table is the (N,9) PLB keypoint set the policy was trained on
    (keypoints_plb_evaluation_filtered.npy, IsaacLab PresampledKeypointsDirect
    CommandPLB).  A command is flagged when it leaves the per-dimension
    percentile box or is farther than max_nn_distance (9-D) from every
    training sample.
    """

    def __init__(self, path, pct=(0.5, 99.5), max_nn="auto", nn_percentile=99.0):
        self.table = np.load(path).astype(np.float64)
        if self.table.ndim != 2 or self.table.shape[1] != 9:
            raise ValueError(f"Expected (N,9) keypoint table, got {self.table.shape}")
        self.lo = np.percentile(self.table, pct[0], axis=0)
        self.hi = np.percentile(self.table, pct[1], axis=0)
        self._sq = np.sum(self.table ** 2, axis=1)
        if max_nn is None or max_nn == "auto":
            # calibrate on the table itself: `nn_percentile` of leave-one-out
            # nearest-neighbour distances (fixed-seed 2000-sample subset).
            rng = np.random.default_rng(0)
            idx = rng.choice(len(self.table), min(2000, len(self.table)), replace=False)
            d2 = (self._sq[idx, None] + self._sq[None, :] - 2.0 * self.table[idx] @ self.table.T)
            d2[np.arange(len(idx)), idx] = np.inf
            self.max_nn = float(np.percentile(np.sqrt(np.maximum(d2.min(1), 0.0)), float(nn_percentile)))
        else:
            self.max_nn = float(max_nn)

    def nn_distance(self, cmds):
        c = np.atleast_2d(cmds).astype(np.float64)
        out = np.empty(len(c))
        for i0 in range(0, len(c), 2048):
            cc = c[i0:i0 + 2048]
            d2 = np.sum(cc ** 2, 1)[:, None] + self._sq[None, :] - 2.0 * cc @ self.table.T
            out[i0:i0 + 2048] = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
        return out

    def box_violation(self, cmds):
        c = np.atleast_2d(cmds)
        return np.maximum(self.lo - c, 0.0) + np.maximum(c - self.hi, 0.0)


# ---- VERBATIM COPY of Reference A lines 2194-2205 ----

def set_dotted(root, key, value, where=""):
    """Assign root[a][b]... = value for key 'a.b...'; unknown keys raise."""
    node = root
    parts = key.split(".")
    for k in parts[:-1]:
        if not isinstance(node, dict) or k not in node:
            raise KeyError(f"{where}unknown key '{key}'")
        node = node[k]
    if parts[-1] not in node:
        raise KeyError(f"{where}unknown key '{key}'")
    node[parts[-1]] = copy.deepcopy(value)



# =============================================================================
# END OF VERBATIM COPY (Reference A). Everything below is the real-robot layer.
# =============================================================================


# =============================================================================
# R1. Writing world frame W and the PLB frame
# =============================================================================

def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def yaw_of_quat(q_wxyz) -> float:
    """Base yaw with the WBC's own extraction (utils.math, float32, unique)."""
    _, _, yaw = euler_xyz_from_quat_wxyz(quat_unique_wxyz(np.asarray(q_wxyz, dtype=np.float32)))
    return float(yaw)


def tilt_deg_from_quat(q_wxyz) -> float:
    """Angle between the body z axis and world up [deg]."""
    R = q_to_mat(np.asarray(q_wxyz, dtype=np.float64))
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))


def tilt_deg_from_gravity(projected_gravity_b) -> float:
    g = np.asarray(projected_gravity_b, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(g))
    if n < 1e-9:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(-g[2] / n, -1.0, 1.0))))


class WritingWorldFrame:
    """W = initial projected base frame, fixed for one trial.

        p_MW = [x_B0, y_B0, ground_z]      (base_link projected on the calibrated floor)
        R_MW = Rz(yaw_B0)                  (initial horizontal heading; +Z = mocap up)

    Built once from one MoCap base pose; never re-centred. Base height in W is
    the physical height above the floor.
    """

    def __init__(self, p_MB0, q_MB0, ground_z: float, t_init: float = float("nan")):
        p0 = np.asarray(p_MB0, dtype=np.float64).reshape(3)
        self.yaw0 = yaw_of_quat(q_MB0)
        self.ground_z = float(ground_z)
        self.p_MW = np.array([p0[0], p0[1], self.ground_z], dtype=np.float64)
        self.q_MW = q_from_axis_angle([0.0, 0.0, 1.0], self.yaw0)
        self.R_MW = q_to_mat(self.q_MW)
        self.t_init = float(t_init)

    def base_pose_W(self, p_MB, q_MB):
        p_W = self.R_MW.T @ (np.asarray(p_MB, dtype=np.float64).reshape(3) - self.p_MW)
        q_W = q_normalize(q_mul(q_conj(self.q_MW), np.asarray(q_MB, dtype=np.float64)))
        return p_W, q_W

    def point_W(self, p_M):
        return (np.atleast_2d(p_M) - self.p_MW) @ self.R_MW

    def point_M(self, p_W):
        return np.atleast_2d(p_W) @ self.R_MW.T + self.p_MW

    def as_dict(self):
        return dict(p_MW=self.p_MW.tolist(), q_MW=self.q_MW.tolist(), yaw0=self.yaw0,
                    ground_z=self.ground_z, t_init=self.t_init)

    @classmethod
    def from_dict(cls, d):
        f = cls.__new__(cls)
        f.p_MW = np.asarray(d["p_MW"], dtype=np.float64)
        f.q_MW = q_normalize(np.asarray(d["q_MW"], dtype=np.float64))
        f.R_MW = q_to_mat(f.q_MW)
        f.yaw0 = float(d["yaw0"])
        f.ground_z = float(d["ground_z"])
        f.t_init = float(d.get("t_init", float("nan")))
        return f

    @classmethod
    def identity(cls, ground_z: float = 0.0):
        return cls([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], ground_z)


def plb_pose_in_W(p_WB, q_WB, plb_z: float):
    """Projected level base in W: same arithmetic as Reference A
    get_projected_level_base_pose_world and z1_helper.compute_ee_current_kp_plb."""
    base_pos_w = np.asarray(p_WB, dtype=np.float32).reshape(3).copy()
    base_quat_w = quat_unique_wxyz(np.asarray(q_WB, dtype=np.float32))
    _, _, yaw = euler_xyz_from_quat_wxyz(base_quat_w)
    plb_quat_w = quat_unique_wxyz(quat_normalize_wxyz(quat_from_yaw_wxyz(yaw)))
    plb_pos_w = base_pos_w.copy()
    plb_pos_w[2] = float(plb_z)
    return plb_pos_w, plb_quat_w


def measured_ee_kp_plb(p_ee_w, R_ee_w, plb_pos_w, plb_quat_w, kp_dx, kp_dz):
    """Measured 9-D keypoints: Reference A compute_ee_current_kp_plb arithmetic."""
    ee_pos_w = np.asarray(p_ee_w, dtype=np.float32)
    ee_quat_w = quat_from_rotmat_wxyz(np.asarray(R_ee_w, dtype=np.float32))
    ee_pos_plb = quat_apply_inverse_wxyz(plb_quat_w, ee_pos_w - plb_pos_w)
    ee_quat_plb = quat_unique_wxyz(quat_normalize_wxyz(quat_mul_wxyz(quat_conjugate_wxyz(plb_quat_w), ee_quat_w)))
    off_x = np.array([kp_dx, 0.0, 0.0], dtype=np.float32)
    off_z = np.array([0.0, 0.0, kp_dz], dtype=np.float32)
    return np.concatenate([ee_pos_plb, ee_pos_plb + quat_apply_wxyz(ee_quat_plb, off_x),
                           ee_pos_plb + quat_apply_wxyz(ee_quat_plb, off_z)]).astype(np.float32)


# =============================================================================
# R2. MoCap base tracker (Reference C conventions, timestamped)
# =============================================================================

SYNC_STATUS = ["OK", "HOLD", "PENDING", "GAP", "TOO_OLD", "NO_DATA", "INVALID", "STALE",
               "UNTRACKED", "NOT_IN_STREAM", "JUMP", "NO_FRAME"]
SYNC_CODE = {s: i for i, s in enumerate(SYNC_STATUS)}


def _q_slerp64(q0, q1, a):
    q0 = q_normalize(q0)
    q1 = q_normalize(q1)
    d = float(np.dot(q0, q1))
    if d < 0.0:
        q1, d = -q1, -d
    if d > 0.9995:
        return q_normalize(q0 + a * (q1 - q0))
    th = math.acos(min(1.0, d))
    s = math.sin(th)
    return (math.sin((1.0 - a) * th) / s) * q0 + (math.sin(a * th) / s) * q1


class BodySample:
    __slots__ = ("t", "p", "q", "raw_p", "raw_q", "frame", "tracked", "err", "jump")

    def __init__(self, t, p, q, raw_p, raw_q, frame, tracked, err, jump=False):
        self.t, self.p, self.q = float(t), p, q
        self.raw_p, self.raw_q = raw_p, raw_q
        self.frame, self.tracked, self.err, self.jump = int(frame), bool(tracked), float(err), bool(jump)


class MocapBaseTracker:
    """base_link pose from one Motive rigid body, with a short timestamped buffer.

    Reuses Reference C's pieces unchanged: utils.natnet_client.NatNetClient
    (Z-up conversion, background receive thread, nonblocking latest-sample
    reads) and utils.mocap_frames.RootOffset (T_MB = T_MR @ T_RB). The B2
    asset is the only body this task needs, so the retrieval-specific
    MocapPerceptionSystem (which refuses to start without its object and target
    assets) is not used.

    Timestamps are the client's host-monotonic receive times (minus
    timestamp_offset_s), the same clock as the Z1/B2W reads. Nothing is
    extrapolated: pose_at() interpolates between two tracked samples that
    bracket the query time, holds the newest sample for at most max_hold_s, and
    otherwise reports why it cannot answer.
    """

    def __init__(self, source, rb_id: int, root_offset: RootOffset, mcfg: dict):
        self.source = source
        self.rb_id = int(rb_id)
        self.root_offset = root_offset
        self.max_age_s = float(mcfg.get("control_max_age_s", 0.05))
        self.max_interp_gap_s = float(mcfg.get("max_interp_gap_s", 0.06))
        self.max_hold_s = float(mcfg.get("max_hold_s", 0.012))
        self.timestamp_offset_s = float(mcfg.get("timestamp_offset_s", 0.0))
        self.jump_speed = float(mcfg.get("jump_speed_mps", 1.5))
        self.jump_tol = float(mcfg.get("jump_tol_m", 0.02))
        self.jump_rate = float(mcfg.get("jump_rate_rps", 4.0))
        self.jump_tol_rad = float(np.radians(mcfg.get("jump_tol_deg", 3.0)))
        self.jump_hold_s = float(mcfg.get("jump_hold_s", 1.0))
        self.buf = deque(maxlen=int(mcfg.get("buffer_len", 128)))
        self.last_frame = None
        self.last_jump_t = -1e18
        self.n_samples = 0
        self.n_jumps = 0
        self.n_untracked = 0

    def poll(self) -> Optional[BodySample]:
        rb = self.source.latest_rigid_body(self.rb_id)
        if rb is None or (self.last_frame is not None and int(rb.frame_number) == self.last_frame):
            return None
        self.last_frame = int(rb.frame_number)
        raw_p = np.asarray(rb.pos, dtype=np.float64).copy()
        raw_q = np.asarray(rb.quat_wxyz, dtype=np.float64).copy()
        p, q = self.root_offset.apply(raw_p, raw_q)
        s = BodySample(float(rb.recv_time) - self.timestamp_offset_s, p, q, raw_p, raw_q,
                       rb.frame_number, rb.tracking_valid and np.all(np.isfinite(p)) and np.all(np.isfinite(q)),
                       rb.mean_marker_error)
        if not s.tracked:
            self.n_untracked += 1
        prev = next((b for b in reversed(self.buf) if b.tracked), None)
        if s.tracked and prev is not None and s.t > prev.t:
            dt = s.t - prev.t
            dp = float(np.linalg.norm(s.p - prev.p))
            dq = 2.0 * math.acos(min(1.0, abs(float(np.dot(q_normalize(s.q), q_normalize(prev.q))))))
            if dp > self.jump_speed * dt + self.jump_tol or dq > self.jump_rate * dt + self.jump_tol_rad:
                s.jump = True
                self.n_jumps += 1
                self.last_jump_t = s.t
        self.buf.append(s)
        self.n_samples += 1
        return s

    def latest(self, now: float):
        """(sample or None, status, age_s) of the newest sample, for control."""
        if not self.buf:
            return None, "NO_DATA", float("inf")
        s = self.buf[-1]
        age = now - s.t
        if not s.tracked:
            return None, "UNTRACKED", age
        if s.jump or (s.t - self.last_jump_t) < self.jump_hold_s:
            return None, "JUMP", age
        if age > self.max_age_s:
            return None, "STALE", age
        return s, "OK", age

    def pose_at(self, t: float):
        """Base pose at time t -> (p, q, status, skew_s). Bounded interpolation only."""
        buf = self.buf
        if not buf:
            return None, None, "NO_DATA", float("nan")
        newest = buf[-1]
        if t > newest.t:
            if newest.tracked and not newest.jump and (t - newest.t) <= self.max_hold_s:
                return newest.p, newest.q, "HOLD", t - newest.t
            return None, None, "PENDING", t - newest.t
        if t < buf[0].t:
            return None, None, "TOO_OLD", buf[0].t - t
        for i in range(len(buf) - 1, 0, -1):
            s1, s0 = buf[i], buf[i - 1]
            if s0.t <= t <= s1.t:
                if not (s0.tracked and s1.tracked):
                    return None, None, "UNTRACKED", float("nan")
                if s1.jump:
                    return None, None, "JUMP", float("nan")
                gap = s1.t - s0.t
                if gap > self.max_interp_gap_s:
                    return None, None, "GAP", gap
                a = 0.0 if gap <= 0.0 else (t - s0.t) / gap
                p = (1.0 - a) * s0.p + a * s1.p
                q = q_normalize(_q_slerp64(s0.q, s1.q, a))
                return p, q, "OK", min(t - s0.t, s1.t - t)
        return None, None, "TOO_OLD", float("nan")

    def motion(self, window_s: float, now: float):
        """(horizontal speed m/s, |yaw rate| rad/s) over the last window, or (inf, inf)."""
        good = [b for b in self.buf if b.tracked and not b.jump and now - b.t <= window_s + 0.05]
        if len(good) < 2 or good[-1].t - good[0].t < 0.5 * window_s:
            return float("inf"), float("inf")
        a, b = good[0], good[-1]
        dt = b.t - a.t
        v = float(np.linalg.norm((b.p - a.p)[:2]) / dt)
        w = abs(wrap_angle(yaw_of_quat(b.q) - yaw_of_quat(a.q))) / dt
        return v, w


def resolve_rigid_body_id(client, name, rb_id):
    """Name first, id as fallback -- MocapPerceptionSystem._resolve semantics."""
    names = client.rigid_body_names()
    if name:
        for i, n in names.items():
            if n == name:
                return int(i)
        if rb_id is None:
            raise RuntimeError(f"Motive rigid body {name!r} not found in model definitions {names} "
                               "and no fallback id configured.")
        print(f"[MOCAP][WARN] body name {name!r} not resolvable; falling back to id {rb_id}")
    if rb_id is None:
        raise RuntimeError("mocap.body_name / body_id not configured.")
    return int(rb_id)


def build_root_offset(mcfg: dict) -> Tuple[RootOffset, str]:
    """Reference C's rule: the root must BE base_link (Motive-aligned or calibrated)."""
    path = mcfg.get("root_offset_path")
    inline = mcfg.get("root_offset")
    aligned = bool(mcfg.get("root_frame_is_base_link", False))
    if path:
        full = resolve_path(path)
        if not os.path.isfile(full):
            raise FileNotFoundError(f"mocap.root_offset_path does not exist: {full}. Run "
                                    "deploy/b2w_mocap_root_calibration.py first.")
        return load_root_offset(full), f"CALIBRATED ({full})"
    if inline:
        off = load_root_offset(inline)
        if off.is_identity():
            raise ValueError("mocap.root_offset is identity; use root_frame_is_base_link: true if "
                             "that is really the calibration.")
        return off, "CALIBRATED (inline)"
    if aligned:
        return RootOffset.identity(), "MOTIVE-ALIGNED (asset frame is base_link)"
    raise ValueError(
        "MISSING CALIBRATION: the mocap rigid-body -> base_link transform T_RB is not configured. "
        "Set mocap.root_frame_is_base_link: true (asset aligned with base_link in Motive, the "
        "setting validated by b2wz1_hl_retrieval_abs_uan_mocap) or mocap.root_offset_path "
        "(deploy/b2w_mocap_root_calibration.py). Identity is never assumed silently.")


# =============================================================================
# R3. Arm forward kinematics (gripperStator pose in base_link)
# =============================================================================

class Z1SdkArmFK:
    """Z1 SDK FK -- exactly Z1ArmAdapter.compute_policy_ee_pose_in_base, explicit q."""
    name = "z1_sdk"

    def __init__(self, z1_adapter):
        self.z1 = z1_adapter

    def ee_pose_in_base(self, q):
        z1 = self.z1
        T = np.asarray(z1.arm_model.forwardKinematics(np.asarray(q, dtype=np.float64).reshape(6), z1.ee_index),
                       dtype=np.float64).reshape(4, 4)
        R_sdk, p_sdk = T[:3, :3], T[:3, 3]
        R_arm = R_sdk @ np.asarray(z1.sdk_ee_to_policy_rot, dtype=np.float64)
        p_arm = p_sdk + R_sdk @ np.asarray(z1.sdk_ee_to_policy_pos, dtype=np.float64)
        Rb = np.asarray(z1.arm_base_rot_in_base, dtype=np.float64)
        return np.asarray(z1.arm_base_pos_in_base, dtype=np.float64) + Rb @ p_arm, Rb @ R_arm


class MujocoArmFK:
    """MuJoCo FK of the twin model (mj_kinematics only), gripperStator in base_link."""
    name = "mujoco"

    def __init__(self, xml_path: str, ee_body: str = "gripperStator"):
        import mujoco  # noqa: PLC0415
        self._mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.d = mujoco.MjData(self.m)
        jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
        self.root_adr = int(self.m.jnt_qposadr[jid])
        self.arm_adr = [int(self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")])
                        for i in range(1, 7)]
        self.base_bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.ee_bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, ee_body)
        if min(self.base_bid, self.ee_bid) < 0:
            raise ValueError(f"base_link / {ee_body} not found in {xml_path}")

    def ee_pose_in_base(self, q):
        d = self.d
        d.qpos[:] = 0.0
        d.qpos[self.root_adr:self.root_adr + 7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        for a, v in zip(self.arm_adr, np.asarray(q, dtype=np.float64).reshape(6)):
            d.qpos[a] = v
        self._mj.mj_kinematics(self.m, d)
        Rb = d.xmat[self.base_bid].reshape(3, 3)
        pb = d.xpos[self.base_bid]
        return Rb.T @ (d.xpos[self.ee_bid] - pb), Rb.T @ d.xmat[self.ee_bid].reshape(3, 3)


def first_existing(paths) -> Optional[str]:
    for p in paths:
        if p and os.path.isfile(resolve_path(p)):
            return resolve_path(p)
    return None


def tip_from_base(p_XB, R_XB, p_ee_b, R_ee_b, tip_offset):
    """T_X_tip = T_XB @ T_B_EE @ T_EE_tip  ->  (tip, ee position, ee rotation) in X."""
    p_ee = np.asarray(p_XB, dtype=np.float64) + R_XB @ p_ee_b
    R_ee = R_XB @ R_ee_b
    return p_ee + R_ee @ np.asarray(tip_offset, dtype=np.float64), p_ee, R_ee


# =============================================================================
# R4. Writing task (Reference A LocoWritingTask on MoCap-measured base pose)
# =============================================================================

PHASE_READY, PHASE_ARMED, PHASE_APPROACH, PHASE_WRITE, PHASE_COMPLETE, PHASE_DONE, PHASE_HOLD = range(7)
PHASE_NAMES = ["ready", "armed", "approach", "write", "complete", "done", "hold"]


class RobotView:
    """Measured robot pose the task may use, all in W (control side)."""

    def __init__(self, plb_z: float, tip_offset):
        self.plb_z = float(plb_z)
        self.tip_offset = np.asarray(tip_offset, dtype=np.float64)
        self.p_WB = None
        self.q_WB = None
        self.ee_p_W = None
        self.ee_R_W = None

    def set(self, p_WB, q_WB, p_ee_b, R_ee_b):
        self.p_WB = np.asarray(p_WB, dtype=np.float64)
        self.q_WB = np.asarray(q_WB, dtype=np.float64)
        R_WB = q_to_mat(self.q_WB)
        self.ee_p_W = self.p_WB + R_WB @ p_ee_b
        self.ee_R_W = R_WB @ R_ee_b

    @property
    def valid(self):
        return self.p_WB is not None

    def plb(self):
        return plb_pose_in_W(self.p_WB, self.q_WB, self.plb_z)

    def tip_W(self):
        return self.ee_p_W + self.ee_R_W @ self.tip_offset

    def yaw(self):
        return yaw_of_quat(self.q_WB)


class RealWritingTask:
    """Reference A's LocoWritingTask with the MuJoCo state replaced by RobotView.

    The APPROACH / WRITE / COMPLETE arithmetic (min-jerk approach with slerp,
    writing-rate guard, command preview, bounded bias integrator, progress
    synchronised vx, heading and lateral correction, stop ramp and retract) is
    kept line for line so --validate can check parity against a Reference A
    closed-loop log. What changes on hardware:
      * no STABILIZE timer: READY -> ARMED -> APPROACH are operator-gated;
      * the plane is anchored in W (the initial projected base frame) when the
        operator arms, not at a sim-time instant;
      * HOLD freezes the EE command and zeroes the base command on any fault;
      * a lower reach guard (EE target too far behind) aborts instead of
        commanding the arm into the body.
    """

    def __init__(self, cfg: dict, traj: WritingTrajectory, dt: float, kp_dx: float, kp_dz: float, plb_z: float):
        self.traj = traj
        self.dt = float(dt)
        self.kp_dx, self.kp_dz, self.plb_z = float(kp_dx), float(kp_dz), float(plb_z)
        w = cfg["writing"]
        self.w = w
        plane_cfg = w["plane"]
        self.plane_yaw = np.deg2rad(float(plane_cfg.get("yaw_deg", 0.0)))
        self.plane_origin_cfg = plane_cfg["origin_world"]
        self.vertical_offset = float(w.get("vertical_offset_m", 0.0))
        ee_cfg = w["ee"]
        self.R_des = rot_z(self.plane_yaw) @ rotmat_from_rpy(*np.deg2rad(ee_cfg["orientation_rpy_deg"]))
        self.tip_offset = np.asarray(ee_cfg.get("tool_tip_offset", [0.0, 0.0, 0.0]), dtype=np.float64)
        ph = w["phases"]
        self.T_approach = float(ph.get("approach_duration_s", 2.5))
        self.T_stop = float(ph.get("completion_stop_ramp_s", 1.5))
        self.T_retract = float(ph.get("completion_retract_s", 2.0))
        lc = w["locomotion"]
        self.enable_loco = bool(lc.get("enable_locomotion", True))
        self.sync_mode = str(lc.get("sync_mode", "progress"))
        self.v_fwd = float(lc.get("forward_velocity", 0.05))
        self.v_max = float(lc.get("max_forward_velocity", 0.3))
        self.v_min = float(lc.get("min_forward_velocity", 0.0))
        self.a_cmd = float(lc.get("max_command_accel", 0.3))
        hd = lc.get("base_heading_target_deg", None)
        self.heading_target = self.plane_yaw if hd is None else np.deg2rad(float(hd))
        self.k_heading = float(lc.get("heading_stiffness", 0.5))
        self.wz_max = float(lc.get("max_yaw_rate", 0.3))
        self.k_prog = float(lc.get("progress_gain", 1.0))
        self.prog_window = float(lc.get("progress_window_s", 3.0))
        self.r_nom_ee = float(lc.get("nominal_ee_forward_offset", 0.55))
        self.k_lat = float(lc.get("lateral_correction_gain", 0.0))
        self.vy_max = float(lc.get("max_lateral_velocity", 0.1))
        self.rate_tau = float(lc.get("rate_filter_s", 0.3))
        wsc = w["workspace"]
        self.r_soft = float(wsc.get("ee_forward_soft_max", 0.72))
        self.r_hard = float(wsc.get("ee_forward_hard_max", 0.82))
        self.r_min_soft = float(wsc.get("ee_forward_soft_min", 0.40))
        self.r_min_hard = float(wsc.get("ee_forward_hard_min", 0.30))
        self.lookahead = float(wsc.get("lookahead_s", 0.5))
        cc = w.get("command_correction", {})
        self.cc_enabled = bool(cc.get("enabled", False))
        self.cc_ki = float(cc.get("integral_gain", 0.5))
        self.cc_max = float(cc.get("max_offset", 0.10))
        self.cc_approach_start = float(cc.get("approach_start_fraction", 0.8))
        self.preview = float(cc.get("command_preview_s", 0.0))
        self.reset()

    def reset(self):
        self.phase = PHASE_READY
        self.phase_t0 = 0.0
        self.plane = None
        self.view = None
        self.tau = 0.0
        self.rate = 1.0
        self.v_cmd = 0.0
        self.bias = np.zeros(3)
        self.base_cmd = np.zeros(3, dtype=np.float32)
        self.ee_cmd_plb = None
        self.hold_cmd_plb = None
        self.ee_cmd_w = None
        self.pen_down = False
        self.stroke_id = -1
        self.char_id = -1
        self.tip_des_w = None
        self.ee_des_w = None
        self.lateral_ref = None
        self.write_start = None
        self.write_end = None
        self.fault = None
        self.warnings = []
        self.events = []

    def set_hold_command(self, hold_cmd_plb):
        self.hold_cmd_plb = np.asarray(hold_cmd_plb, dtype=np.float32).reshape(9).copy()
        self.ee_cmd_plb = self.hold_cmd_plb.copy()

    # ---- helpers (Reference A, on RobotView) ------------------------------------------
    def tip_to_ee(self, p_tip_w, R):
        return p_tip_w - R @ self.tip_offset

    def measured_tip_world(self):
        return self.view.tip_W()

    def anchor(self, view: RobotView, t: float):
        """Reference A _anchor_plane, in W. The base is at the W origin at arming."""
        self.view = view
        plb_pos, plb_quat = view.plb()
        o = list(self.plane_origin_cfg)
        tmp = WritingPlane([0.0, 0.0, 0.0], self.plane_yaw)
        tip_traj_uv = self.traj.uvl
        n_w = max(1, int(round(self.prog_window / self.dt)))
        k = np.ones(n_w) / n_w
        u_pad = np.concatenate([np.full(n_w // 2, tip_traj_uv[0, 0]), tip_traj_uv[:, 0],
                                np.full(n_w - 1 - n_w // 2, tip_traj_uv[-1, 0])])
        self.u_smooth = np.convolve(u_pad, k, mode="valid")[: self.traj.N]
        self.u_smooth_vel = np.gradient(self.u_smooth, self.dt)
        tip_off_u = (self.R_des @ self.tip_offset) @ tmp.u
        self.r_nom_tip = self.r_nom_ee + tip_off_u
        if o[0] is None:
            base_u = float(np.asarray(plb_pos, dtype=np.float64) @ tmp.u)
            o_u = base_u + self.r_nom_tip - self.u_smooth[0]
            o[0] = o_u * tmp.u[0] if abs(tmp.u[0]) > 1e-6 else 0.0
            if abs(tmp.u[1]) > 1e-6 and abs(tmp.u[0]) <= 1e-6:
                o[1] = o_u * tmp.u[1]
        self.plane = WritingPlane([float(o[0]), float(o[1]), float(o[2]) + self.vertical_offset], self.plane_yaw)
        self.lateral_ref = float(np.asarray(plb_pos, dtype=np.float64) @ self.plane.n_writer)
        self.base_hold_ref = float(np.asarray(plb_pos, dtype=np.float64) @ self.plane.u)
        self.events.append((t, f"plane anchored in W at origin={np.round(self.plane.origin, 3).tolist()} "
                               f"yaw={np.rad2deg(self.plane_yaw):.1f}deg"))
        self.phase, self.phase_t0 = PHASE_ARMED, t

    def disarm(self, t, reason):
        self.events.append((t, f"disarmed: {reason}"))
        self.plane = None
        self.phase, self.phase_t0 = PHASE_READY, t
        self.ee_cmd_plb = self.hold_cmd_plb.copy()
        self.base_cmd[:] = 0.0

    def start(self, view: RobotView, t: float):
        """ARMED -> APPROACH (Reference A's STABILIZE -> APPROACH transition)."""
        self.view = view
        self.approach_p0, self.approach_R0 = view.ee_p_W.copy(), view.ee_R_W.copy()
        p_tip0, *_ = self.traj_tip_world(0.0)
        self.approach_p1 = self.tip_to_ee(p_tip0, self.R_des)
        r0 = self.ee_forward_in_plb(self.approach_p1)
        self.events.append((t, f"approach: first stroke EE target at PLB x={r0:.3f} m"))
        self.phase, self.phase_t0 = PHASE_APPROACH, t
        self.v_cmd = 0.0

    def abort(self, t, reason):
        if self.phase == PHASE_HOLD:
            return
        self.fault = reason
        self.events.append((t, f"HOLD: {reason}"))
        self.phase, self.phase_t0 = PHASE_HOLD, t
        self.base_cmd[:] = 0.0
        self.v_cmd = 0.0
        self.pen_down = False
        self.tip_des_w = None

    def traj_tip_world(self, tau):
        uvl, pen, sid, cid, kind = self.traj.sample(tau)
        p = self.plane.to_world(uvl[:2], lift=[uvl[2]])[0]
        return p, pen, sid, cid, kind

    def base_along(self):
        plb_pos, _ = self.view.plb()
        return float(np.asarray(plb_pos, dtype=np.float64) @ self.plane.u)

    def ee_forward_in_plb(self, p_ee_w):
        plb_pos, plb_quat = self.view.plb()
        return float(world_points_to_plb(p_ee_w, plb_pos, plb_quat)[0, 0])

    def _heading_cmd(self):
        yaw = self.view.yaw()
        return float(np.clip(self.k_heading * wrap_angle(self.heading_target - yaw), -self.wz_max, self.wz_max))

    def _lateral_cmd(self):
        if self.k_lat <= 0.0 or self.plane is None:
            return 0.0
        plb_pos, plb_quat = self.view.plb()
        err_w = (self.lateral_ref - float(np.asarray(plb_pos, dtype=np.float64) @ self.plane.n_writer)) * self.plane.n_writer
        err_b = quat_apply_inverse_wxyz(plb_quat, err_w.astype(np.float32))
        return float(np.clip(self.k_lat * err_b[1], -self.vy_max, self.vy_max))

    def _ramp_v(self, v_des):
        dv = self.a_cmd * self.dt
        self.v_cmd = float(np.clip(v_des, self.v_cmd - dv, self.v_cmd + dv))
        return self.v_cmd

    def _integrate_bias(self, active, t):
        if not (self.cc_enabled and active and self.tip_des_w is not None):
            return
        e = self.tip_des_w - self.measured_tip_world()
        self.bias = self.bias + self.dt * self.cc_ki * e
        n = np.linalg.norm(self.bias)
        if n > self.cc_max:
            self.bias *= self.cc_max / n
            if not self.warnings or "command correction saturated" not in self.warnings[-1]:
                self.warnings.append(f"t={t:.2f}s command correction saturated at {self.cc_max} m")

    def _cmd_from_world_pose(self, p_ee_w, R_ee_w):
        plb_pos, plb_quat = self.view.plb()
        return ee_cmd_plb_from_world_pose(p_ee_w, R_ee_w, plb_pos, plb_quat, self.kp_dx, self.kp_dz)

    # ---- main update (once per 50 Hz policy tick) -----------------------------------
    def update(self, t, view: RobotView):
        self.view = view
        t_in = t - self.phase_t0
        if self.phase in (PHASE_READY, PHASE_ARMED):
            self.ee_cmd_plb = self.hold_cmd_plb.copy()
            self.base_cmd[:] = 0.0
            self.pen_down = False
        elif self.phase == PHASE_HOLD:
            self.base_cmd[:] = 0.0
            self.pen_down = False
        elif self.phase == PHASE_APPROACH:
            self._integrate_bias(t_in >= self.cc_approach_start * self.T_approach, t)
            s = float(min_jerk(t_in / self.T_approach))
            q0 = quat_from_rotmat_wxyz(self.approach_R0.astype(np.float32))
            q1 = quat_from_rotmat_wxyz(self.R_des.astype(np.float32))
            R = quat_to_rotmat_wxyz(quat_slerp_wxyz(q0, q1, s))
            p = (1 - s) * self.approach_p0 + s * self.approach_p1
            self.ee_des_w = p
            self.tip_des_w = p + R @ self.tip_offset
            self.ee_cmd_w = p + self.bias
            self.ee_cmd_plb = self._cmd_from_world_pose(self.ee_cmd_w, R)
            if self.enable_loco:
                v = self._ramp_v(float(np.clip(self.k_prog * (self.base_hold_ref - self.base_along()),
                                               self.v_min, self.v_max)))
                self.base_cmd[:] = [v, self._lateral_cmd(), self._heading_cmd()]
            else:
                self.base_cmd[:] = 0.0
            self.pen_down = False
            if t_in >= self.T_approach:
                self.events.append((t, "write"))
                self.phase, self.phase_t0 = PHASE_WRITE, t
                self.tau, self.rate = 0.0, 1.0
                self.write_start = dict(t=t, base=view.p_WB.copy())
                return self.update(t, view)
        elif self.phase == PHASE_WRITE:
            self._integrate_bias(True, t)
            p_tip, pen, sid, cid, kind = self.traj_tip_world(self.tau)
            p_tip_la, *_ = self.traj_tip_world(self.tau + self.lookahead)
            r_now = self.ee_forward_in_plb(self.tip_to_ee(p_tip, self.R_des) + self.bias)
            r_la = self.ee_forward_in_plb(self.tip_to_ee(p_tip_la, self.R_des) + self.bias)
            r = max(r_now, r_la)
            rate_des = float(np.clip((self.r_hard - r) / max(self.r_hard - self.r_soft, 1e-6), 0.0, 1.0))
            self.rate += (rate_des - self.rate) * min(1.0, self.dt / max(self.rate_tau, 1e-6))
            if rate_des < 1.0 and (not self.warnings or "rate-limited" not in self.warnings[-1]):
                self.warnings.append(f"t={t:.2f}s writing rate-limited (EE PLB x={r:.3f} > soft {self.r_soft})")
            self.tau = min(self.tau + self.rate * self.dt, self.traj.duration)
            p_tip, pen, sid, cid, kind = self.traj_tip_world(self.tau)
            self.tip_des_w = p_tip
            self.ee_des_w = self.tip_to_ee(p_tip, self.R_des)
            if self.preview > 0.0:
                p_tip_cmd, *_ = self.traj_tip_world(min(self.tau + self.preview * self.rate, self.traj.duration))
                self.ee_cmd_w = self.tip_to_ee(p_tip_cmd, self.R_des) + self.bias
            else:
                self.ee_cmd_w = self.ee_des_w + self.bias
            self.ee_cmd_plb = self._cmd_from_world_pose(self.ee_cmd_w, self.R_des)
            self.pen_down, self.stroke_id, self.char_id = pen, sid, cid
            if self.enable_loco:
                i = int(np.clip(round(self.tau / self.dt), 0, self.traj.N - 1))
                base_ref = float(self.plane.origin @ self.plane.u) + self.u_smooth[i] - self.r_nom_tip
                err = base_ref - self.base_along()
                if self.sync_mode == "progress":
                    v_des = self.u_smooth_vel[i] * self.rate + self.k_prog * err
                elif self.sync_mode == "constant":
                    r_ee = self.ee_forward_in_plb(self.ee_des_w)
                    v_des = self.v_fwd * float(np.clip((r_ee - self.r_min_hard) /
                                                       max(self.r_min_soft - self.r_min_hard, 1e-6), 0.0, 1.0))
                else:
                    raise ValueError(f"Unknown sync_mode {self.sync_mode}")
                v = self._ramp_v(float(np.clip(v_des, self.v_min, self.v_max)))
                self.base_cmd[:] = [v, self._lateral_cmd(), self._heading_cmd()]
            else:
                self.base_cmd[:] = 0.0
            if self.tau >= self.traj.duration - 1e-9:
                self.write_end = dict(t=t, base=view.p_WB.copy())
                self.events.append((t, "complete (writing finished)"))
                self.phase, self.phase_t0 = PHASE_COMPLETE, t
                self.final_cmd_plb = self.ee_cmd_plb.copy()
                self.v_at_complete = self.v_cmd
                self.base_hold_ref = self.base_along()
            else:
                # lower reach guard (hardware only): the target fell behind the arm
                r_cmd = self.ee_forward_in_plb(self.ee_cmd_w)
                if r_cmd < self.r_min_hard:
                    self.abort(t, f"EE target PLB x={r_cmd:.3f} m < ee_forward_hard_min {self.r_min_hard}")
        elif self.phase in (PHASE_COMPLETE, PHASE_DONE):
            self.pen_down = False
            if self.enable_loco:
                a = min(1.0, t_in / max(self.T_stop, 1e-6))
                v_hold = float(np.clip(self.k_prog * (self.base_hold_ref - self.base_along()), self.v_min, self.v_max))
                v = self._ramp_v((1.0 - a) * self.v_at_complete + a * v_hold)
                self.base_cmd[:] = [v, self._lateral_cmd(), self._heading_cmd()]
            else:
                self.base_cmd[:] = 0.0
            s = float(min_jerk((t_in - self.T_stop) / max(self.T_retract, 1e-6)))
            p0, R0 = ee_pose_from_kp_plb(self.final_cmd_plb, self.kp_dx, self.kp_dz)
            p1, R1 = ee_pose_from_kp_plb(self.hold_cmd_plb, self.kp_dx, self.kp_dz)
            q = quat_slerp_wxyz(quat_from_rotmat_wxyz(R0.astype(np.float32)), quat_from_rotmat_wxyz(R1.astype(np.float32)), s)
            R = quat_to_rotmat_wxyz(q)
            p = (1 - s) * p0 + s * p1
            self.ee_cmd_plb = ee_keypoints_world(p, R, self.kp_dx, self.kp_dz).reshape(9).astype(np.float32)
            self.tip_des_w = None
            if self.phase == PHASE_COMPLETE and t_in >= self.T_stop + self.T_retract:
                self.phase = PHASE_DONE
                self.done_time = t
                self.events.append((t, "done (holding; text preserved)"))
        return self.ee_cmd_plb, self.base_cmd.copy()


# =============================================================================
# R5. Preflight: reach, trained-command workspace, heights, travel, duration
# =============================================================================

def planned_commands_in_plb(task: RealWritingTask, base_height: float):
    """Reference A plan_with_autofit's assumption: base on its progress reference,
    heading = plane yaw, plane at the anchored placement. Returns (cmds (N,9),
    ee positions in PLB (N,3), planned tip in W (N,3), planned base x in W (N,))."""
    traj, plane = task.traj, task.plane
    u = traj.uvl[:, 0]
    tip_w = plane.to_world(traj.uvl[:, :2], lift=traj.uvl[:, 2])
    base_u = float(plane.origin @ plane.u) + task.u_smooth - task.r_nom_tip
    base_w = np.outer(base_u, plane.u)
    base_w[:, 2] = 0.0
    lateral = np.outer(np.full(traj.N, task.lateral_ref), plane.n_writer)
    base_w = base_w + lateral
    R_yaw = rot_z(task.plane_yaw)
    ee_w = tip_w - (task.R_des @ task.tip_offset)[None, :]
    ee_plb = (ee_w - base_w) @ R_yaw
    ee_plb[:, 2] = ee_w[:, 2] - task.plb_z
    Rp = R_yaw.T @ task.R_des
    cmds = np.concatenate([ee_plb, ee_plb + Rp[:, 0] * task.kp_dx, ee_plb + Rp[:, 2] * task.kp_dz], axis=1)
    return cmds, ee_plb, tip_w, base_u, base_w


def run_preflight(task: RealWritingTask, ws: TrainedCommandWorkspace, cfg: dict, view: RobotView, cache=None):
    """Hard preconditions for arming. Nothing is silently adjusted.

    W is defined at arming with the base at its origin and zero yaw, so the
    anchored plane and every planned PLB command are the same for every arming:
    those checks (the expensive trained-command NN search, ~0.15 s for the full
    text) are computed once at startup and passed in as `cache`; only the base
    height is checked live, so arming never stalls the 500 Hz loop.
    """
    w = cfg["writing"]
    sc = w["safety"]
    if cache is not None:
        ok, lines, info = cache[0], list(cache[1]), dict(cache[2])
        bh = float(view.p_WB[2])
        cond = sc["min_base_height_m"] <= bh <= sc["max_base_height_m"]
        lines.append(f"[{'PASS' if cond else 'FAIL'}] base height at arming: {bh:.3f} m in "
                     f"[{sc['min_base_height_m']}, {sc['max_base_height_m']}]")
        return bool(ok and cond), lines, info
    lines, ok = [], True

    def check(name, cond, info):
        nonlocal ok
        ok &= bool(cond)
        lines.append(f"[{'PASS' if cond else 'FAIL'}] {name}: {info}")

    cmds, ee_plb, tip_w, base_u, base_w = planned_commands_in_plb(task, float(view.p_WB[2]))
    viol = ws.box_violation(cmds).max(axis=1)
    nn = ws.nn_distance(cmds[::5])
    check("trained-command box", (viol > 1e-6).sum() == 0,
          f"{int((viol > 1e-6).sum())} violating samples (table {os.path.basename(w['workspace']['reference_keypoints_path'])})")
    check("trained-command neighbourhood", nn.max() <= ws.max_nn,
          f"nn max {nn.max():.3f} <= {ws.max_nn:.3f} (mean {nn.mean():.3f})")
    p_tip0, *_ = task.traj_tip_world(0.0)
    r0 = task.ee_forward_in_plb(task.tip_to_ee(p_tip0, task.R_des))
    check("first-stroke reach (current base pose)", task.r_min_hard <= r0 <= task.r_hard,
          f"EE PLB x {r0:.3f} in [{task.r_min_hard}, {task.r_hard}]")
    zt_lo, zt_hi = float(tip_w[:, 2].min()), float(tip_w[:, 2].max())
    check("tip height window", sc["min_tip_height_m"] <= zt_lo and zt_hi <= sc["max_tip_height_m"],
          f"[{zt_lo:.3f}, {zt_hi:.3f}] m within [{sc['min_tip_height_m']}, {sc['max_tip_height_m']}]")
    ze_lo = float(ee_plb[:, 2].min() + task.plb_z)
    check("gripper ground clearance", ze_lo - sc["gripper_radius_m"] >= sc["min_ground_clearance_m"],
          f"lowest EE {ze_lo:.3f} m - gripper radius {sc['gripper_radius_m']} >= {sc['min_ground_clearance_m']} m")
    check("EE forward extent", ee_plb[:, 0].min() >= task.r_min_hard and ee_plb[:, 0].max() <= task.r_hard,
          f"PLB x in [{ee_plb[:, 0].min():.3f}, {ee_plb[:, 0].max():.3f}]")
    travel = float(np.max(np.linalg.norm(base_w[:, :2], axis=1)))
    check("planned base travel", travel <= sc["max_travel_m"], f"{travel:.2f} m <= {sc['max_travel_m']} m")
    dur = task.traj.duration + task.T_approach + task.T_stop + task.T_retract
    check("planned duration", dur <= sc["max_task_duration_s"], f"{dur:.1f} s <= {sc['max_task_duration_s']} s")
    info = dict(nn_max=float(nn.max()), nn_thresh=float(ws.max_nn), r0=float(r0), tip_z=[zt_lo, zt_hi],
                ee_plb_x=[float(ee_plb[:, 0].min()), float(ee_plb[:, 0].max())],
                ee_plb_z=[float(ee_plb[:, 2].min()), float(ee_plb[:, 2].max())],
                travel_m=travel, duration_s=dur)
    return ok, lines, info


# =============================================================================
# R6. Measured ink
# =============================================================================

class InkBuffer:
    """Reference A InkBuffer with explicit segment ids.

    A new segment starts at every pen-down onset, stroke change and after any
    invalid sample; consecutive points closer than min_spacing are merged and
    a step longer than max_step_m (a discontinuity) also opens a new segment.
    """

    def __init__(self, min_spacing: float, max_step_m: float):
        self.min_spacing = float(min_spacing)
        self.max_step = float(max_step_m)
        self.points: List[np.ndarray] = []
        self.seg: List[int] = []
        self._active = False
        self._sid = None
        self._seg_id = -1

    def update(self, ok: bool, tip_w, stroke_id):
        if not ok:
            self._active = False
            return None
        tip_w = np.asarray(tip_w, dtype=np.float64).copy()
        if self._active and self._sid == stroke_id:
            d = float(np.linalg.norm(tip_w - self.points[-1]))
            if d < self.min_spacing:
                return None
            if d <= self.max_step:
                self.points.append(tip_w)
                self.seg.append(self._seg_id)
                return self._seg_id
        self._seg_id += 1
        self._active, self._sid = True, stroke_id
        self.points.append(tip_w)
        self.seg.append(self._seg_id)
        return self._seg_id

    def strokes(self):
        out, cur, last = [], [], None
        for p, s in zip(self.points, self.seg):
            if s != last and cur:
                out.append(np.array(cur))
                cur = []
            cur.append(p)
            last = s
        if cur:
            out.append(np.array(cur))
        return out


# =============================================================================
# R7. Logging (one row per finalised measurement record, 50 Hz)
# =============================================================================

LOG_VECTOR_FIELDS = {
    "t": 1, "tick": 1, "t_meas": 1, "phase": 1, "tau": 1, "rate": 1, "pen_down": 1, "stroke_id": 1, "char_id": 1,
    "mocap_ctrl_status": 1, "mocap_ctrl_age": 1, "base_pos_M_ctrl": 3, "base_quat_M_ctrl": 4,
    "sync_status": 1, "sync_skew": 1, "base_pos_M": 3, "base_quat_M": 4, "base_pos_W": 3, "base_quat_W": 4,
    "base_yaw_W": 1, "tilt_mocap_deg": 1, "tilt_imu_deg": 1,
    "imu_quat": 4, "imu_gyro": 3, "leg_q": 12, "leg_qd": 12, "wheel_q": 4, "wheel_qd": 4,
    "z1_q": 6, "z1_qd": 6, "gripper_q": 1,
    "tip_des_W": 3, "ee_des_W": 3, "ee_cmd_W": 3, "ee_cmd_plb": 9, "base_cmd": 3, "bias_W": 3,
    "action": 22, "leg_target": 12, "arm_target": 6, "wheel_cmd": 4,
    "ee_act_b": 3, "ee_act_R_b": 9, "ee_act_W": 3, "ee_act_R_W": 9, "tip_act_W": 3, "tip_act_M": 3,
    "ink_added": 1, "ink_seg": 1,
}


class TrialLogger:
    """Preallocated float64 columns, grown by doubling (~2 KB per 50 Hz row)."""

    def __init__(self, capacity: int = 4096):
        self.cap = int(capacity)
        self.n = 0
        self.cols = {k: np.full((self.cap, n), np.nan) for k, n in LOG_VECTOR_FIELDS.items()}
        self.events: List[Tuple[float, str]] = []

    def log(self, **kw):
        if self.n >= self.cap:
            for k, n in LOG_VECTOR_FIELDS.items():
                grown = np.full((2 * self.cap, n), np.nan)
                grown[:self.cap] = self.cols[k]
                self.cols[k] = grown
            self.cap *= 2
        i = self.n
        for k, n in LOG_VECTOR_FIELDS.items():
            v = kw.get(k)
            if v is not None:
                self.cols[k][i] = np.asarray(v, dtype=np.float64).reshape(n)
        self.n += 1

    def event(self, t, msg):
        self.events.append((float(t), str(msg)))
        print(f"[EVENT {t:8.2f}s] {msg}")

    def __len__(self):
        return self.n

    def save(self, path, meta: dict, plan: Optional[dict]):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        arrs = {}
        for k, n in LOG_VECTOR_FIELDS.items():
            a = self.cols[k][:self.n]
            arrs[k] = a[:, 0] if n == 1 else a
        if plan:
            arrs.update({f"plan_{k}": np.asarray(v) for k, v in plan.items()})
        arrs["meta_json"] = np.array(json.dumps(meta, default=_json_default))
        arrs["events_json"] = np.array(json.dumps(self.events))
        np.savez_compressed(path, **arrs)
        return path


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def plan_arrays(task: RealWritingTask, frame: WritingWorldFrame):
    """Desired path for logging and the twin: pen-down strokes in W, concatenated."""
    traj, plane = task.traj, task.plane
    pts, idx = [], []
    for k, s in enumerate(traj.strokes_uv):
        pw = plane.to_world(s)
        pts.append(pw)
        idx.append(np.full(len(pw), k))
    return dict(
        strokes_W=np.vstack(pts), stroke_index=np.concatenate(idx),
        uvl=traj.uvl, pen_down=traj.pen_down.astype(np.int8), stroke_id=traj.stroke_id, char_id=traj.char_id,
        dt=np.array(traj.dt), duration=np.array(traj.duration), x_height=np.array(traj.x_height),
        plane_origin_W=plane.origin, plane_u_W=plane.u, plane_v_W=plane.v, plane_n_writer_W=plane.n_writer,
        p_MW=frame.p_MW, q_MW=frame.q_MW, yaw0=np.array(frame.yaw0), ground_z=np.array(frame.ground_z),
    )


def plan_message_from_arrays(plan: dict) -> dict:
    """W-frame plan -> M-frame drawing data for the twin."""
    frame = WritingWorldFrame.from_dict(dict(p_MW=plan["p_MW"], q_MW=plan["q_MW"], yaw0=float(plan["yaw0"]),
                                             ground_z=float(plan["ground_z"])))
    pts_M = frame.point_M(plan["strokes_W"])
    idx = np.asarray(plan["stroke_index"]).astype(int)
    strokes = [pts_M[idx == k] for k in np.unique(idx)]
    R = frame.R_MW
    uvl = np.asarray(plan["uvl"])
    return dict(kind="plan", strokes_M=strokes,
                origin_M=frame.point_M(plan["plane_origin_W"])[0], u_M=R @ plan["plane_u_W"], v_M=R @ plan["plane_v_W"],
                n_writer_M=R @ plan["plane_n_writer_W"], x_height=float(plan["x_height"]),
                u_range=[float(uvl[:, 0].min()), float(uvl[:, 0].max())],
                v_range=[float(uvl[:, 1].min()), float(uvl[:, 1].max())],
                ground_z=float(plan["ground_z"]), p_MW=np.asarray(plan["p_MW"]), q_MW=np.asarray(plan["q_MW"]))


# =============================================================================
# R8. Digital-twin scene (shared by the live viewer process and offscreen replay)
# =============================================================================

def _mj():
    import mujoco  # noqa: PLC0415
    return mujoco


def _geom(scene, gtype, size, pos, mat, rgba, emission=None):
    mujoco = _mj()
    if scene.ngeom >= scene.maxgeom:
        return False
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, dtype=np.float64), np.asarray(pos, dtype=np.float64),
                        np.asarray(mat, dtype=np.float64).reshape(-1), np.asarray(rgba, dtype=np.float32))
    if emission is not None:
        g.emission = float(emission)
    scene.ngeom += 1
    return True


def _arrow_mat(direction):
    d = np.asarray(direction, dtype=np.float64)
    n = np.linalg.norm(d)
    if n < 1e-8:
        return np.eye(3)
    z = d / n
    up = np.array([0.0, 0.0, 1.0]) if abs(z[2]) <= 0.95 else np.array([0.0, 1.0, 0.0])
    x = np.cross(up, z)
    x /= max(np.linalg.norm(x), 1e-8)
    return np.column_stack([x, np.cross(z, x), z])


def scn_capsule(scene, p0, p1, radius, rgba, emission=None):
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    L = float(np.linalg.norm(p1 - p0))
    if L < 1e-8:
        return False
    return _geom(scene, _mj().mjtGeom.mjGEOM_CAPSULE, [radius, 0.5 * L, 0.0], 0.5 * (p0 + p1),
                 _arrow_mat(p1 - p0), rgba, emission)


def scn_sphere(scene, pos, radius, rgba, emission=None):
    return _geom(scene, _mj().mjtGeom.mjGEOM_SPHERE, [radius, 0, 0], pos, np.eye(3), rgba, emission)


def scn_box(scene, pos, R, half, rgba):
    return _geom(scene, _mj().mjtGeom.mjGEOM_BOX, half, pos, R, rgba)


def scn_frame(scene, p, R, length, radius, alpha=0.9):
    for i, c in enumerate(([1, 0.2, 0.2, alpha], [0.2, 1, 0.2, alpha], [0.3, 0.45, 1, alpha])):
        scn_capsule(scene, p, p + length * R[:, i], radius, c)


class TwinScene:
    """Desired path (cyan), measured ink (magenta) and markers, in the MoCap frame M.

    Persistent geoms (plane, guides, desired path, ink) are kept at the front
    of the scene and only appended to (Reference A WritingVisualizer); the
    per-frame markers are written after them. When the geom budget runs out,
    ink is decimated (stride x2) and rebuilt once -- memory stays bounded.
    """

    def __init__(self, vcfg: dict):
        self.v = vcfg
        self.plan = None
        self.ink: Dict[int, List[np.ndarray]] = {}
        self.ink_order: List[int] = []
        self.new_segments: List[Tuple[np.ndarray, np.ndarray]] = []
        self.n_persist = 0
        self.static_built = False
        self.ink_stride = 1
        self.lock = threading.Lock()

    def set_plan(self, msg):
        with self.lock:
            self.plan = msg
            self.static_built = False

    def clear(self):
        with self.lock:
            self.plan = None
            self.ink.clear()
            self.ink_order.clear()
            self.new_segments.clear()
            self.static_built = False
            self.ink_stride = 1

    def add_ink(self, points_M, segs):
        with self.lock:
            for p, s in zip(np.atleast_2d(points_M), np.asarray(segs).reshape(-1)):
                s = int(s)
                if s not in self.ink:
                    self.ink[s] = []
                    self.ink_order.append(s)
                pts = self.ink[s]
                if pts:
                    self.new_segments.append((pts[-1], p))
                pts.append(np.asarray(p, dtype=np.float64))

    # ---- persistent part -------------------------------------------------------------
    def _static(self, scene):
        v, plan = self.v, self.plan
        if plan is None:
            return
        o, u, vv, nw = plan["origin_M"], plan["u_M"], plan["v_M"], plan["n_writer_M"]
        u0, u1 = plan["u_range"][0] - 0.08, plan["u_range"][1] + 0.08
        v0, v1 = plan["v_range"][0] - 0.06, plan["v_range"][1] + 0.06

        def pw(a, b):
            return o + a * u + b * vv

        if v.get("show_plane", True):
            c = pw(0.5 * (u0 + u1), 0.5 * (v0 + v1)) - 0.004 * nw
            scn_box(scene, c, np.column_stack([u, vv, -nw]), [0.5 * (u1 - u0), 0.5 * (v1 - v0), 0.001], v["plane_rgba"])
        if v.get("show_guides", v.get("show_plane", True)):
            for h in (0.0, plan["x_height"]):
                scn_capsule(scene, pw(u0, h), pw(u1, h), 0.0015, v["guide_rgba"])
        if v.get("show_target_path", True):
            sp = max(1e-4, float(v.get("target_path_spacing", 0.008)))
            for s in plan["strokes_M"]:
                if len(s) < 2:
                    continue
                d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))])
                keep = np.unique(np.searchsorted(d, np.arange(0.0, d[-1], sp)))
                pts = np.vstack([s[keep], s[-1:]])
                for a, b in zip(pts[:-1], pts[1:]):
                    scn_capsule(scene, a, b, v["target_path_radius"], v["target_path_rgba"])

    def _ink_all(self, scene):
        v = self.v
        if not v.get("show_actual_path", True):
            return
        for s in self.ink_order:
            pts = self.ink[s]
            sel = pts[::self.ink_stride] + ([pts[-1]] if (len(pts) - 1) % self.ink_stride else [])
            for a, b in zip(sel[:-1], sel[1:]):
                scn_capsule(scene, a, b, v["ink_radius"], v["ink_rgba"], v.get("ink_emission", 0.5))

    def draw_persistent(self, scene):
        """Incremental update of the front of the scene (live viewer)."""
        v = self.v
        reserve = int(v.get("transient_geom_reserve", 64))
        if not self.static_built:
            scene.ngeom = 0
            self._static(scene)
            self._ink_all(scene)
            self.n_persist = scene.ngeom
            self.static_built = True
            self.new_segments.clear()
        elif self.new_segments:
            scene.ngeom = self.n_persist
            if self.n_persist + len(self.new_segments) + reserve >= scene.maxgeom:
                self.ink_stride *= 2
                print(f"[VIZ] geom budget ({scene.maxgeom}) reached; ink stride -> {self.ink_stride}")
                scene.ngeom = 0
                self._static(scene)
                self._ink_all(scene)
            elif self.ink_stride == 1:
                if v.get("show_actual_path", True):
                    for a, b in self.new_segments:
                        scn_capsule(scene, a, b, v["ink_radius"], v["ink_rgba"], v.get("ink_emission", 0.5))
            else:
                scene.ngeom = 0
                self._static(scene)
                self._ink_all(scene)
            self.n_persist = scene.ngeom
            self.new_segments.clear()
        scene.ngeom = self.n_persist

    def draw_full(self, scene):
        """Full rebuild appended after existing geoms (offscreen mjvScene)."""
        self._static(scene)
        self._ink_all(scene)

    # ---- transient part ---------------------------------------------------------------
    def draw_transient(self, scene, st):
        v = self.v
        tip_act = st.get("tip_act_M")
        tip_des = st.get("tip_des_M")
        if tip_des is not None and v.get("show_target_marker", True):
            rgba = v["target_pen_down_rgba"] if st.get("pen_down") else v["target_pen_up_rgba"]
            scn_sphere(scene, tip_des, v["marker_radius"], rgba)
            if tip_act is not None and v.get("show_error_line", True):
                scn_capsule(scene, tip_des, tip_act, 0.002, [1, 1, 1, 0.6])
        if tip_act is not None and v.get("show_actual_marker", True):
            down = bool(st.get("pen_down")) and st.get("phase") == PHASE_WRITE
            rgba = v["actual_marker_rgba"] if down else v.get("actual_marker_pen_up_rgba", v["actual_marker_rgba"])
            scn_sphere(scene, tip_act, v.get("actual_marker_radius", v["marker_radius"] * 0.8), rgba,
                       v.get("actual_marker_emission", 0.8))
        if v.get("show_ee_frames", True):
            for key, ln, rad, rgba in (("ee_cmd_kps_M", 0.10, 0.005, [1.0, 0.1, 0.1, 0.8]),
                                       ("ee_act_kps_M", 0.085, 0.004, [0.1, 0.3, 1.0, 0.8])):
                k = st.get(key)
                if k is None:
                    continue
                k = np.asarray(k, dtype=np.float64).reshape(3, 3)
                x, z = k[1] - k[0], k[2] - k[0]
                if np.linalg.norm(x) < 1e-8 or np.linalg.norm(z) < 1e-8:
                    continue
                scn_sphere(scene, k[0], rad * 3.0, rgba)
                scn_capsule(scene, k[0], k[0] + ln * x / np.linalg.norm(x), rad, rgba)
                scn_capsule(scene, k[0], k[0] + ln * z / np.linalg.norm(z), rad * 0.7, rgba)
        if v.get("show_mocap_health", True) and st.get("base_pos_M") is not None:
            ok = bool(st.get("mocap_ok", False))
            scn_sphere(scene, np.asarray(st["base_pos_M"]) + np.array([0.0, 0.0, 0.45]), 0.03,
                       [0.1, 1.0, 0.2, 0.9] if ok else [1.0, 0.1, 0.1, 0.95])
        if v.get("show_w_frame", True) and self.plan is not None:
            R = q_to_mat(self.plan["q_MW"])
            p = np.asarray(self.plan["p_MW"], dtype=np.float64)
            scn_frame(scene, p, R, 0.3, 0.006, 0.8)


class CameraRig:
    """Reference A CameraRig on the M-frame plan (side view from the reader's side).

    follow : smooth tracking of the base along the text, ground..text top in view
    final  : the whole text and the robot (paper screenshot)
    free   : the mouse owns the camera
    """

    def __init__(self, cam_cfg, fovy_deg, aspect=16.0 / 9.0):
        self.c = cam_cfg
        self.fovy = np.deg2rad(float(fovy_deg))
        self.aspect = float(aspect)
        self.look = None
        self.dist = None
        self.t_last = None

    def _z_window(self, plan):
        zw = self.c.get("z_window", "auto")
        if zw not in (None, "auto"):
            return float(zw[0]), float(zw[1])
        z_top = plan["origin_M"][2] + plan["v_range"][1] + float(self.c.get("top_margin", 0.10))
        return plan["ground_z"] + float(self.c.get("ground_margin", 0.0)), z_top

    def _azimuth(self, plan):
        az = float(self.c.get("azimuth", 90.0))
        if plan is None:
            return az
        u = plan["u_M"]
        return az + float(np.degrees(np.arctan2(u[1], u[0])))

    def follow_pose(self, plan, base):
        tv = np.tan(0.5 * self.fovy)
        if plan is None:
            z_lo, z_hi = 0.0, 1.35
            dist = self.c.get("distance", "auto")
            dist = 0.5 * (z_hi - z_lo) * float(self.c.get("vertical_fill", 1.15)) / tv if dist in (None, "auto") else dist
            return np.array([base[0], base[1], 0.5 * (z_lo + z_hi)]), float(dist)
        z_lo, z_hi = self._z_window(plan)
        look_z = self.c.get("look_z", "auto")
        look_z = 0.5 * (z_lo + z_hi) if look_z in (None, "auto") else float(look_z)
        o, u, nw = plan["origin_M"], plan["u_M"], plan["n_writer_M"]
        base_u = float(np.asarray(base) @ u)
        lead = float(self.c.get("follow_lead", 0.3))
        look = o + (base_u + lead - float(o @ u)) * u
        look = look - ((look - o) @ nw) * nw
        look[2] = look_z
        dist = self.c.get("distance", "auto")
        dist = 0.5 * (z_hi - z_lo) * float(self.c.get("vertical_fill", 1.15)) / tv if dist in (None, "auto") else dist
        return look, float(dist)

    def final_pose(self, plan, base):
        if plan is None:
            return self.follow_pose(plan, base)
        o, u = plan["origin_M"], plan["u_M"]
        base_u = float(np.asarray(base) @ u) - float(o @ u)
        lo = min(plan["u_range"][0], base_u - 0.6) - float(self.c.get("final_margin", 0.15))
        hi = max(plan["u_range"][1], base_u + 0.8) + float(self.c.get("final_margin", 0.15))
        z_lo, z_hi = self._z_window(plan)
        look = o + 0.5 * (lo + hi) * u
        look[2] = 0.5 * (z_lo + z_hi)
        tv = np.tan(0.5 * self.fovy)
        dist = max(0.5 * (hi - lo) / (tv * self.aspect), 0.5 * (z_hi - z_lo) * float(self.c.get("vertical_fill", 1.15)) / tv)
        return look, float(dist) * float(self.c.get("final_distance_scale", 1.0))

    def update(self, cam, t, plan, base, completed=False, force=False, mode=None):
        mujoco = _mj()
        mode = mode or self.c.get("mode", "follow")
        if mode == "free" and not force:
            return
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth = self._azimuth(plan)
        cam.elevation = float(self.c.get("elevation", -6.0))
        if mode == "final" or (completed and self.c.get("final_shot", True)):
            look, dist = self.final_pose(plan, base)
            tau = float(self.c.get("final_transition_tau_s", 1.2))
        else:
            look, dist = self.follow_pose(plan, base)
            tau = float(self.c.get("follow_tau_s", 2.0))
        if force or self.look is None or self.t_last is None:
            self.look, self.dist = np.array(look, dtype=np.float64), dist
        else:
            a = 1.0 - np.exp(-max(t - self.t_last, 0.0) / max(tau, 1e-6))
            self.look = self.look + a * (np.asarray(look) - self.look)
            self.dist = self.dist + a * (dist - self.dist)
        self.t_last = t
        cam.lookat[:] = self.look
        cam.distance = self.dist


def twin_state_for_mj(st: dict) -> dict:
    """Viewer message -> the dict MujocoDebugVisualizer._apply_state/_draw expect."""
    return dict(
        base_pos_w=np.asarray(st["base_pos_M"], dtype=np.float64),
        base_quat_wxyz=np.asarray(st["base_quat_M"], dtype=np.float64),
        base_height=float(st["base_pos_M"][2]),
        ground_z=float(st.get("ground_z", 0.0)),
        b2w_joint_pos_policy=np.asarray(st["b2w_joint_pos_policy"], dtype=np.float64),
        z1_q=np.asarray(st["z1_q"], dtype=np.float64),
        gripper_q_training=float(st.get("gripper_q_training", 0.0)),
        root_frame=dict(pos=st["base_pos_M"], quat_wxyz=st["base_quat_M"]),
    )


def make_twin_model_host(vcfg: dict):
    """A MujocoDebugVisualizer (Reference C) used for its model, qpos mapping and helpers."""
    from utils.mj_visualizer import MujocoDebugVisualizer  # noqa: PLC0415
    xml = first_existing([vcfg.get("xml_path")] + list(vcfg.get("xml_path_fallbacks", [])))
    if xml is None:
        raise FileNotFoundError(f"visualizer.xml_path not found: {vcfg.get('xml_path')} "
                                f"(fallbacks {vcfg.get('xml_path_fallbacks')})")

    class WritingTwinViewer(MujocoDebugVisualizer):
        """Reference C's viewer: same model/floor/light, same _apply_state and _run
        (mj_forward only). Drawing is replaced by the writing scene + camera rig."""

        def __init__(self):
            super().__init__(xml_path=xml, update_hz=float(vcfg.get("fps", 25.0)),
                             show_floor=bool(vcfg.get("show_floor", True)),
                             floor_half_extent=float(vcfg.get("floor_half_extent", 6.0)),
                             show_light=bool(vcfg.get("show_light", True)),
                             ground_z=float(vcfg.get("ground_z", 0.0)))
            self.configure_world_view(show_world_origin=bool(vcfg.get("show_world_origin", False)),
                                      camera_follow=False,
                                      show_root_frame=bool(vcfg.get("show_root_frame", False)),
                                      root_frame_axis_len=0.2, root_frame_axis_radius=0.006)
            self.scene = TwinScene(vcfg)
            self.rig = CameraRig(vcfg.get("camera", {}), float(self._m.vis.global_.fovy))
            self.xml_path = xml
            self.t0 = time.monotonic()

        def _draw_markers(self, viewer, state):
            scn = viewer.user_scn
            scn.flags[_mj().mjtRndFlag.mjRND_SHADOW] = int(bool(self.scene.v.get("shadows", True)))
            with self.scene.lock:
                self.scene.draw_persistent(scn)
                st = state.get("_writing", {})
                self.scene.draw_transient(scn, st)
            if self._show_world_origin:
                self._draw_world_origin(scn, float(state.get("ground_z", 0.0)))
            if self._show_root_frame:
                self._draw_root_frame(scn, state)

        def _update_camera(self, viewer, state):
            st = state.get("_writing", {})
            if st.get("base_pos_M") is None:
                return
            self.rig.update(viewer.cam, time.monotonic() - self.t0, self.scene.plan, st["base_pos_M"],
                            completed=st.get("phase") in (PHASE_COMPLETE, PHASE_DONE))

        def handle(self, msg):
            kind = msg.get("kind")
            if kind == "state":
                s = twin_state_for_mj(msg)
                s["_writing"] = msg
                self.push_state(**s)
            elif kind == "plan":
                self.scene.clear()
                self.scene.set_plan(msg)
            elif kind == "ink":
                self.scene.add_ink(msg["points_M"], msg["segs"])
            elif kind == "clear":
                self.scene.clear()
            return kind

    return WritingTwinViewer()


def viewer_process_main(vcfg: dict, q) -> None:
    """Entry point of the visualizer process. Read-only: it never sees hardware."""
    try:
        viewer = make_twin_model_host(vcfg)
    except Exception as exc:  # noqa: BLE001
        print(f"[VIZ][ERROR] visualizer disabled: {exc!r}")
        return
    print(f"[VIZ] twin model: {viewer.xml_path} | style={vcfg.get('style')} | {vcfg.get('fps')} FPS")
    stop = threading.Event()

    def feeder():
        while not stop.is_set():
            try:
                msg = q.get(timeout=0.2)
            except queue_mod.Empty:
                continue
            except (EOFError, OSError):
                break
            try:
                if viewer.handle(msg) == "close":
                    viewer.stop()
                    break
            except Exception as exc:  # noqa: BLE001 - a debug view must never stop
                print(f"[VIZ][WARN] bad message: {exc!r}")

    th = threading.Thread(target=feeder, name="viz-feeder", daemon=True)
    th.start()
    try:
        viewer._run()  # Reference C's loop: _apply_state -> mj_forward -> draw -> sync
    finally:
        stop.set()


class VizChannel:
    """Control-side end of the visualizer: bounded queue, never blocks.

    State frames are dropped when the queue is full; plan/ink messages are kept
    pending and resent on the next push, so no ink point is ever lost.
    """

    def __init__(self, vcfg: dict, enabled: bool):
        self.enabled = bool(enabled)
        self.proc = None
        self.q = None
        self.dropped = 0
        self.pending_ink_pts: List[np.ndarray] = []
        self.pending_ink_seg: List[int] = []
        self.pending_ctrl: List[dict] = []
        if not self.enabled:
            return
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue(maxsize=int(vcfg.get("queue_size", 8)))
        self.proc = ctx.Process(target=viewer_process_main, args=(vcfg, self.q), name="writing-twin", daemon=False)
        self.proc.start()

    def _put(self, msg) -> bool:
        if self.q is None:
            return False
        try:
            self.q.put_nowait(msg)
            return True
        except queue_mod.Full:
            self.dropped += 1
            return False
        except Exception:  # noqa: BLE001
            return False

    def control(self, msg):
        self.pending_ctrl.append(msg)
        self.flush()

    def add_ink(self, p_M, seg):
        if self.enabled:
            self.pending_ink_pts.append(np.asarray(p_M, dtype=np.float64))
            self.pending_ink_seg.append(int(seg))

    def flush(self):
        while self.pending_ctrl and self._put(self.pending_ctrl[0]):
            self.pending_ctrl.pop(0)
        if self.pending_ctrl:
            return
        if self.pending_ink_pts and self._put(dict(kind="ink", points_M=np.array(self.pending_ink_pts),
                                                   segs=np.array(self.pending_ink_seg))):
            self.pending_ink_pts, self.pending_ink_seg = [], []

    def state(self, msg):
        if not self.enabled:
            return
        self.flush()
        self._put(msg)

    @property
    def alive(self):
        return self.proc is not None and self.proc.is_alive()

    def close(self, wait_for_window: bool):
        if self.proc is None:
            return
        self.flush()
        if wait_for_window and self.proc.is_alive():
            print("[VIZ] Writing preserved in the viewer. Close the MuJoCo window (or Ctrl-C) to exit.")
            try:
                self.proc.join()
            except KeyboardInterrupt:
                pass
        if self.proc.is_alive():
            self._put(dict(kind="close"))
            self.proc.join(timeout=2.0)
            if self.proc.is_alive():
                self.proc.terminate()


# =============================================================================
# R9. Configuration helpers
# =============================================================================

def apply_writing_profile(cfg, profile=None, verbose=True):
    """writing.profiles[<name>]: dotted-key overrides relative to `writing` (Reference A)."""
    w = cfg["writing"]
    profile = profile or w.get("profile")
    if profile:
        profiles = w.get("profiles", {})
        if profile not in profiles:
            raise KeyError(f"unknown profile '{profile}'; available: {sorted(profiles)}")
        for k, v in (profiles[profile] or {}).items():
            set_dotted(w, k, v, where=f"profile {profile}: ")
        w["profile"] = profile
        if verbose:
            print(f"[profile] {profile}: {profiles[profile] or '(base values)'}")
    return profile


def apply_visual_style(cfg, style=None):
    """visualizer.styles[<name>]: dotted-key overrides relative to `visualizer`."""
    vis = cfg["visualizer"]
    style = style or vis.get("style")
    if style:
        styles = vis.get("styles", {})
        if style not in styles:
            raise KeyError(f"unknown visualizer style '{style}'; available: {sorted(styles)}")
        for k, v in (styles[style] or {}).items():
            set_dotted(vis, k, v, where=f"style {style}: ")
        vis["style"] = style
    return style


def resolve_text(cfg, text=None):
    w = cfg["writing"]
    t = text if text is not None else w["text"]
    t = w.get("presets", {}).get(t, t)
    validate_text(t)
    w["text"] = t
    return t


def viz_config(cfg) -> dict:
    v = copy.deepcopy(cfg["visualizer"])
    v["ground_z"] = float(cfg["mocap"].get("ground_z", 0.0))
    v.pop("styles", None)
    return v


def sha256_short(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


def git_rev():
    try:
        return subprocess.run(["git", "-C", _PROJECT_ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=2).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# =============================================================================
# R10. Real-robot runner: Reference B, subclassed
# =============================================================================

class WritingWBCSim2Real(wbc_ref.WBCUANSim2Real):
    """Reference B with the EE/base command source replaced by the writing task.

    Inherited unchanged: YAML/ONNX/gain audit (__init__), _connect_hardware,
    _move_to_default (+ arm/leg startup), observation history, _update_policy
    (ONNX, JointPositionAction decode, live-SDK arm range check), A kill,
    _safe_hold_current, damping protection with A leg recovery, 500 Hz hold.
    """

    def __init__(self, cfg_path, mode="full-policy", task_mode="write", text=None, profile=None, style=None,
                 dry_run=False, net=None, viz_enabled=None, out_dir=None):
        super().__init__(cfg_path, mode=mode, dry_run=dry_run, net=net)
        cfg = self.cfg
        for sec in ("mocap", "writing", "visualizer"):
            if sec not in cfg:
                raise KeyError(f"config section '{sec}' missing in {cfg_path}")
        self.task_mode = task_mode
        self.profile = apply_writing_profile(cfg, profile)
        self.style = apply_visual_style(cfg, style)
        self.text = resolve_text(cfg, text)
        w = cfg["writing"]
        self.kp_dx = float(cfg.get("ee_kp_dx", 0.30))
        self.kp_dz = float(cfg.get("ee_kp_dz", 0.30))
        self.plb_z = float(cfg.get("ee_ground_z", 0.0))
        self.traj = CursiveWritingTrajectoryGenerator(w, self.policy_dt).build(self.text)
        self.traj_report = trajectory_report(self.traj)
        wsc = w["workspace"]
        self.ws = TrainedCommandWorkspace(resolve_path(wsc["reference_keypoints_path"]),
                                          tuple(wsc.get("box_percentiles", [0.5, 99.5])),
                                          wsc.get("max_nn_distance", "auto"), wsc.get("max_nn_percentile", 99.0))
        self.task = RealWritingTask(cfg, self.traj, self.policy_dt, self.kp_dx, self.kp_dz, self.plb_z)
        self.view = RobotView(self.plb_z, self.task.tip_offset)
        self.mcfg = cfg["mocap"]
        self.root_offset, self.root_offset_source = build_root_offset(self.mcfg)
        self.ground_z = float(self.mcfg.get("ground_z", 0.0))
        self.safety = w["safety"]
        self.arming = w["arming"]
        self.vcfg = viz_config(cfg)
        self.viz_enabled = bool(self.vcfg.get("enabled", True)) if viz_enabled is None else bool(viz_enabled)
        stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        safe = "".join(c if c.isalnum() else "_" for c in self.text)
        self.out_dir = out_dir or os.path.join(resolve_path(w["logging"]["output_dir"]),
                                               f"{stamp}_{safe}_{self.task_mode}")
        self.ink = InkBuffer(self.vcfg.get("ink_min_spacing", 0.004), self.vcfg.get("ink_max_step_m", 0.05))
        self.logger = TrialLogger()
        self.frame: Optional[WritingWorldFrame] = None
        self.plan = None
        self.preflight_info = None
        self.natnet = None
        self.tracker: Optional[MocapBaseTracker] = None
        self.fk = None
        self.viz: Optional[VizChannel] = None
        self._meas = None
        self._pending = deque()
        self._gate_index = 0
        self._btn_prev = {KeyMap.start: True, KeyMap.B: True}
        self._protection_reason = None
        self._last_viz_push = 0.0
        self._viz_every = max(1, int(round(self.policy_hz / float(self.vcfg.get("fps", 25.0)))))
        self._n_records = 0
        self._late_ticks = 0
        self._last_twin = None
        self._write_t0 = None
        self._last_err = float("nan")
        self._monitor_stop = threading.Event()
        self._monitor_thread = None
        self._print_summary()
        self._preflight_cache = self.offline_preflight(verbose=False, cache_only=True)
        if not dry_run and not self._preflight_cache[0]:
            for ln in self._preflight_cache[1]:
                print("   " + ln)
            raise ValueError(f"Writing preflight fails for {self.text!r} (see above); refusing to start.")

    # ---- summary / dry run -------------------------------------------------------------
    def _print_summary(self):
        rep = self.traj_report
        cc = self.cfg["writing"].get("command_correction", {})
        lc = self.cfg["writing"]["locomotion"]
        print("=" * 82)
        print("WRITING LAYER")
        print(f"Task mode:         {self.task_mode}  (mirror = startup + standing WBC, writing disabled)")
        print(f"Text / profile:    {self.text!r} / {self.profile} | style {self.style}")
        print(f"Trajectory:        {rep['duration_s']:.1f} s, {rep['n_strokes']} strokes, "
              f"pen-down path {rep['pen_down_path_m']:.2f} m, u {np.round(rep['u_extent_m'], 3).tolist()} m")
        print(f"Base sync:         vx in [{lc['min_forward_velocity']}, {lc['max_forward_velocity']}] m/s, "
              f"progress gain {lc['progress_gain']}")
        print(f"Cmd correction:    {'ON' if cc.get('enabled') else 'OFF'} | preview {cc.get('command_preview_s', 0.0)} s")
        print(f"MoCap root:        {self.root_offset_source} | {self.root_offset!r}")
        print(f"MoCap body:        name={self.mcfg.get('body_name')!r} id={self.mcfg.get('body_id')} "
              f"| control max age {self.mcfg.get('control_max_age_s')} s")
        print(f"Fault action:      {self.safety.get('fault_action', 'hold')}")
        print(f"Visualizer:        {'process' if self.viz_enabled else 'off'} @ {self.vcfg.get('fps')} FPS")
        print(f"Log dir:           {self.out_dir}")
        print("=" * 82)

    def nominal_view(self):
        h = float(self.safety.get("nominal_base_height_m", 0.55))
        v = RobotView(self.plb_z, self.task.tip_offset)
        v.set([0.0, 0.0, h], [1.0, 0.0, 0.0, 0.0], np.zeros(3), np.eye(3))
        return v

    def offline_preflight(self, verbose=True, cache_only=False):
        """Pose-invariant preflight (base at the W origin, nominal height)."""
        task = RealWritingTask(self.cfg, self.traj, self.policy_dt, self.kp_dx, self.kp_dz, self.plb_z)
        task.set_hold_command(np.zeros(9, dtype=np.float32))
        view = self.nominal_view()
        task.anchor(view, 0.0)
        cache = run_preflight(task, self.ws, self.cfg, view)
        if cache_only:
            return cache
        ok, lines, info = run_preflight(task, self.ws, self.cfg, view, cache=cache)
        if verbose:
            print(f"[preflight] text {self.text!r}, nominal base height {view.p_WB[2]:.3f} m:")
            for ln in lines:
                print("   " + ln)
        return ok, lines, info

    # ---- MoCap -----------------------------------------------------------------------
    def _start_mocap(self):
        from utils.natnet_client import NatNetClient  # noqa: PLC0415
        m = self.mcfg
        self.natnet = NatNetClient(server_ip=m.get("server_ip") or None, local_ip=str(m.get("local_ip", "")),
                                   multicast_group=str(m.get("multicast_group", "239.255.42.99")),
                                   data_port=int(m.get("data_port", 1511)), command_port=int(m.get("command_port", 1510)),
                                   join_multicast=bool(m.get("join_multicast", True)),
                                   up_axis=str(m.get("up_axis", "auto")), verbose=True)
        print("[MOCAP] connecting to Motive ...")
        self.natnet.start()
        if not self.natnet.wait_for_first_frame(timeout_s=float(m.get("timeout_s", 10.0))):
            raise RuntimeError("No NatNet frames received (Motive streaming / NIC / server IP).")
        rb_id = resolve_rigid_body_id(self.natnet, m.get("body_name"), m.get("body_id"))
        if rb_id not in self.natnet.rigid_body_ids():
            raise RuntimeError(f"Rigid body id {rb_id} not streamed; streamed ids {self.natnet.rigid_body_ids()}")
        self.rb_id = rb_id
        self.tracker = MocapBaseTracker(self.natnet, rb_id, self.root_offset, m)
        deadline = time.monotonic() + float(m.get("timeout_s", 10.0))
        while True:
            self.tracker.poll()
            s, st, age = self.tracker.latest(time.monotonic())
            if st == "OK":
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"MoCap body not valid at startup: {st}")
            time.sleep(0.01)
        r, p, y = (np.degrees(a) for a in euler_xyz_from_quat_wxyz(s.q.astype(np.float32)))
        print(f"[MOCAP] body id {rb_id} OK | up_axis={self.natnet.up_axis} | rate={self.natnet.frame_rate} Hz | "
              f"base_link M pos={np.round(s.p, 3).tolist()} height={s.p[2] - self.ground_z:.3f} m "
              f"rpy=[{r:+.1f},{p:+.1f},{y:+.1f}] deg")

    def _tilts(self, q_M):
        bs = self.b2w.get_state()
        g = wbc_ref.quat_rotate_inverse_wxyz(bs.imu_quat_wxyz, np.array([0.0, 0.0, -1.0], dtype=np.float32))
        return tilt_deg_from_quat(q_M), tilt_deg_from_gravity(g)

    def _mocap_ready(self):
        """(ready, status) for the RL-start gate and arming."""
        self.tracker.poll()
        s, st, age = self.tracker.latest(time.monotonic())
        if st != "OK":
            return False, f"MoCap {st} (age {age * 1e3:.0f} ms)", None
        tm, ti = self._tilts(s.q)
        h = s.p[2] - self.ground_z
        msg = f"MoCap OK age {age * 1e3:.0f} ms | height {h:.3f} m | tilt mocap {tm:.1f} / imu {ti:.1f} deg"
        if abs(tm - ti) > float(self.safety["max_tilt_mismatch_deg"]):
            return False, msg + " -> MoCap/IMU tilt mismatch (root offset calibration?)", s
        if not (0.15 <= h <= float(self.safety["max_base_height_m"])):
            return False, msg + " -> implausible base height (ground_z / root offset?)", s
        return True, msg, s

    # ---- hardware connection additions --------------------------------------------------
    def _connect_hardware(self):
        """Reference B _connect_hardware, with the FK cross-check between the Z1 and
        B2W connections, so a kinematics mismatch aborts before the B2W motion
        service is released."""
        from utils.z1_helper import Z1ArmAdapter  # noqa: PLC0415

        self.z1 = Z1ArmAdapter(cfg=self.cfg, project_root=wbc_ref._PROJECT_ROOT)
        self.z1.connect()
        self.z1.arm_runtime_mode = "position_pd"
        self.z1.read_state()
        kp_actual = np.asarray(self.z1.arm_kps_runtime, dtype=np.float64).reshape(6)
        kd_actual = np.asarray(self.z1.arm_kds_runtime, dtype=np.float64).reshape(6)
        if not np.allclose(kp_actual, self.arm_kp_fw, atol=1e-9, rtol=0.0):
            raise RuntimeError(f"Z1 adapter Kp differs from YAML: {kp_actual} vs {self.arm_kp_fw}")
        if not np.allclose(kd_actual, self.arm_kd_fw, atol=1e-9, rtol=0.0):
            raise RuntimeError(f"Z1 adapter Kd differs from YAML: {kd_actual} vs {self.arm_kd_fw}")
        self._fk_cross_check()
        self.b2w = wbc_ref.B2WLowLevel(self.cfg, interface=self.net)
        self.b2w.connect()

    def _fk_cross_check(self):
        self.fk = Z1SdkArmFK(self.z1)
        xml = first_existing([self.vcfg.get("xml_path")] + list(self.vcfg.get("xml_path_fallbacks", [])))
        try:
            mfk = MujocoArmFK(xml) if xml else None
        except Exception as exc:  # noqa: BLE001
            mfk = None
            print(f"[FK][WARN] MuJoCo FK unavailable ({exc!r})")
        if mfk is None:
            if self.safety.get("require_fk_cross_check", True):
                raise RuntimeError("FK cross-check required but the MuJoCo model is unavailable.")
            print("[FK][WARN] SDK FK not cross-checked against the twin model.")
            return
        rng = np.random.default_rng(0)
        lo, hi = self.arm_q_lower.astype(np.float64), self.arm_q_upper.astype(np.float64)
        qs = [np.asarray(self.z1.q, dtype=np.float64), self.default_arm.astype(np.float64)]
        qs += list(rng.uniform(lo + 0.1, hi - 0.1, size=(30, 6)))
        ep, er = 0.0, 0.0
        for q in qs:
            p1, R1 = self.fk.ee_pose_in_base(q)
            p2, R2 = mfk.ee_pose_in_base(q)
            ep = max(ep, float(np.linalg.norm(p1 - p2)))
            er = max(er, float(np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))))
        print(f"[FK] Z1 SDK FK vs MuJoCo twin ({os.path.basename(xml)}): max {ep * 1e3:.3f} mm, {er:.3f} deg "
              f"over {len(qs)} joint vectors")
        if ep > 2e-3 or er > 0.5:
            raise RuntimeError("Z1 SDK FK (YAML mount) and the MuJoCo twin disagree: check arm_base_offset_pos / "
                               "z1_fk_to_policy_ee_pos and the twin XML before writing.")

    def _wait_for_a_press(self, prompt, leg_hold=None, arm_hold=None, leg_startup_gains=True):
        """Reference B's A gate, plus: the RL-start gate (3rd) needs live, consistent MoCap."""
        assert self.b2w is not None and self.z1 is not None
        self._gate_index += 1
        need_mocap = self._gate_index >= 3

        def _stream_once():
            if leg_hold is None:
                self.b2w.send_zero()
            else:
                self.b2w.send(leg_hold, np.zeros(4, dtype=np.float32), use_startup_gains=leg_startup_gains)
            if arm_hold is not None:
                self.z1.hold_pose_lowcmd(q_cmd=np.asarray(arm_hold, dtype=np.float32).reshape(6),
                                         gripper_q_cmd=self.gripper_hold_q)

        rc = self.b2w.remote_controller
        print(f"[startup] {prompt}" + ("  (requires valid MoCap)" if need_mocap else ""))
        last_print = 0.0
        while True:
            while rc.button[KeyMap.A] == 1:
                _stream_once()
                time.sleep(self.control_dt)
            while rc.button[KeyMap.A] != 1:
                _stream_once()
                if need_mocap and time.monotonic() - last_print > 1.0:
                    last_print = time.monotonic()
                    print(f"[startup][MOCAP] {self._mocap_ready()[1]}")
                time.sleep(self.control_dt)
            if not need_mocap:
                break
            ready, status, _ = self._mocap_ready()
            if ready:
                break
            print(f"[startup] A ignored: {status}. Release A and press again when MoCap is valid.")
        print("[startup] A pressed.")

    def _make_obs_parts(self, ee_cmd_plb):
        parts = super()._make_obs_parts(ee_cmd_plb)
        if self.b2w is not None and self.z1 is not None:
            t = time.monotonic()
            bs = self.b2w.get_state()
            ms = self.b2w.low_state.motor_state
            self._meas = dict(
                t=t, z1_q=np.asarray(self.z1.q, dtype=np.float64).copy(),
                z1_qd=np.asarray(self.z1.qd, dtype=np.float64).copy(),
                gripper_q=float(self.z1.get_gripper_q_training()),
                leg_q=bs.leg_q_policy.astype(np.float64), leg_qd=bs.leg_qd_policy.astype(np.float64),
                wheel_q=np.array([ms[int(i)].q for i in self.b2w.wheel_idx], dtype=np.float64),
                wheel_qd=bs.wheel_qd_policy.astype(np.float64),
                imu_quat=bs.imu_quat_wxyz.astype(np.float64), imu_gyro=bs.imu_gyro.astype(np.float64))
        return parts

    # ---- run ---------------------------------------------------------------------------
    def run(self):
        if self.dry_run:
            super().run()
            ok, _, _ = self.offline_preflight()
            print(f"[dry-run] writing preflight {'PASS' if ok else 'FAIL'}; no MoCap, DDS or viewer was opened.")
            return
        print("\nREAL ROBOT LOW-LEVEL CONTROL WILL BE ENABLED.")
        print("Confirm B2W is supported, workspace is clear, E-stop is ready, MoCap volume covers the path.")
        print("Startup: A -> arm, A -> legs, A -> RL (MoCap required). Then START = arm writing, "
              "START again = write, B = disarm, A = kill + safe hold, SELECT = damping protection.")
        self.t_wall0 = time.time()
        self._start_mocap()  # fails here, before any robot connection, if MoCap is unusable
        self.viz = VizChannel(self.vcfg, self.viz_enabled)
        try:
            self._connect_hardware()
            s, _, _ = self.tracker.latest(time.monotonic())
            if s is not None:
                tm, ti = self._tilts(s.q)
                print(f"[MOCAP] tilt check at connect: mocap {tm:.2f} deg vs IMU {ti:.2f} deg")
        except BaseException:
            self.vcfg["keep_open_on_exit"] = False
            self._shutdown_aux()
            raise
        self._start_monitor()
        try:
            self._move_to_default()
            self._stop_monitor_feed = True
            self._rl_loop()
        except KeyboardInterrupt:
            print("\n[run] interrupted by user.")
        except Exception as e:
            print(f"\n[run][ERROR] {type(e).__name__}: {e}")
            traceback.print_exc()
            self.logger.event(self._t_now(), f"exception: {type(e).__name__}: {e}")
            raise
        finally:
            # Robot first (Reference B order): the hold / damping stream must not wait
            # for log compression. In protection the log is written in the background.
            if self._protection_reason is not None:
                saver = threading.Thread(target=self._save_log, name="log-saver", daemon=False)
                saver.start()
                self._enter_damping_protection_mode(self._protection_reason)
                saver.join()
            else:
                print("[run] holding current pose and stopping wheels.")
                self._safe_hold_current(duration_s=0.5)
                self._save_log()
            self._stop_monitor()
            self._shutdown_aux()

    def _t_now(self):
        return getattr(self, "_t_loop", 0.0)

    def _initial_hold_command(self):
        ready, status, s = self._mocap_ready()
        if s is None:
            raise RuntimeError(f"MoCap invalid at RL start: {status}")
        provisional = WritingWorldFrame(s.p, s.q, self.ground_z)
        p_WB, q_WB = provisional.base_pose_W(s.p, s.q)
        self.z1.read_state()
        p_ee_b, R_ee_b = self.fk.ee_pose_in_base(self.z1.q)
        v = RobotView(self.plb_z, self.task.tip_offset)
        v.set(p_WB, q_WB, p_ee_b, R_ee_b)
        plb_pos, plb_quat = v.plb()
        hold = measured_ee_kp_plb(v.ee_p_W, v.ee_R_W, plb_pos, plb_quat, self.kp_dx, self.kp_dz)
        print(f"[run] READY hold EE command (measured, PLB): kp0={np.round(hold[:3], 3).tolist()}")
        return hold

    def _rl_loop(self):
        self._update_base_command_from_remote()
        hold = self._initial_hold_command()
        self.task.reset()
        self.task.set_hold_command(hold)
        self._initialize_history(hold)
        self.leg_target = self.default_leg.copy()
        self.arm_target = self.default_arm.copy()
        self.wheel_cmd[:] = 0.0
        self.last_action[:] = 0.0
        self._kill_armed = False
        self.logger.event(0.0, f"RL started | READY | task_mode={self.task_mode} text={self.text!r}")
        print("[run] WBC active (READY). Sticks drive the base. START = arm writing. "
              "SELECT = damping protection; A = kill policy + safe hold.")
        t0 = time.perf_counter()
        # Offline video sync only (deploy/render_writing_overlay.py): the clock origin
        # of the loop time `t`, so t_meas (time.monotonic) maps to trial time exactly.
        self._loop_timebase = dict(perf_counter_t0=t0, monotonic_t0=time.monotonic(), wall_t0=time.time())
        tick = 0
        last_report = -1.0
        max_duration = float(self.cfg.get("max_duration_s", 180.0))
        while True:
            loop_deadline = t0 + (tick + 1) * self.control_dt
            t = tick * self.control_dt
            self._t_loop = t
            if t >= max_duration:
                self.logger.event(t, "max_duration_s reached")
                break
            kill_btn = self._kill_requested()
            if kill_btn == "SELECT":
                self._protection_reason = f"SELECT pressed at t={t:.2f}s"
                break
            if kill_btn is not None:
                self.logger.event(t, f"{kill_btn} pressed -- killing policy")
                break
            if tick % self.policy_decimation == 0:
                reason = self._policy_tick(t)
                if reason is not None:
                    self._protection_reason = reason
                    self.logger.event(t, f"PROTECTION: {reason}")
                    break
                if t - last_report >= float(self.cfg.get("report_period_s", 1.0)):
                    self._report(t)
                    last_report = t
            # 500 Hz zero-order hold of the latest 50 Hz WBC command (Reference B).
            self.b2w.send(self.leg_target, self.wheel_cmd)
            self.z1.track_target_pd_once(q_target=self.arm_target.astype(np.float32),
                                         gripper_q_target=self.gripper_hold_q, use_startup_gains=False)
            # After the sends: buffer every MoCap frame (nonblocking latest-sample read,
            # a few us) so measurement records can be interpolated, not held.
            self.tracker.poll()
            late = wbc_ref._sleep_until(loop_deadline)
            if late > 0.5 * self.control_dt:
                self._late_ticks += 1
                if tick % 500 == 0:
                    print(f"[WARN] control loop late by {late * 1e3:.2f} ms")
            tick += 1

    # ---- one 50 Hz step ----------------------------------------------------------------
    def _button_edges(self):
        rc = self.b2w.remote_controller
        edges = {}
        for k in (KeyMap.start, KeyMap.B):
            cur = rc.button[k] == 1
            edges[k] = cur and not self._btn_prev.get(k, True)
            self._btn_prev[k] = cur
        return edges[KeyMap.start], edges[KeyMap.B]

    def _stick_command(self):
        saved = self.base_command.copy()
        self.base_command[:] = 0.0
        self._update_base_command_from_remote()
        sticks = self.base_command.copy()
        self.base_command[:] = saved
        return sticks

    def _policy_tick(self, t) -> Optional[str]:
        now = time.monotonic()
        self.tracker.poll()
        s, mstat, age = self.tracker.latest(now)
        mocap_ok = mstat == "OK"
        if self.z1.get_fsm_state() == self.z1.unitree_arm_interface.ArmFSMState.PASSIVE:
            return "Z1 entered PASSIVE state"
        p_ee_b, R_ee_b = self.fk.ee_pose_in_base(self.z1.q)
        if mocap_ok:
            frame = self.frame or WritingWorldFrame(s.p, s.q, self.ground_z)
            p_WB, q_WB = frame.base_pose_W(s.p, s.q)
            self.view.set(p_WB, q_WB, p_ee_b, R_ee_b)
        start_edge, b_edge = self._button_edges()
        sticks = self._stick_command()
        sticks_active = bool(np.any(sticks != 0.0))
        task = self.task
        ph = task.phase
        if ph == PHASE_READY:
            if start_edge:
                self._try_arm(t, s, mstat, age, sticks_active)
        elif ph == PHASE_ARMED:
            reason = None
            if b_edge:
                reason = "B pressed"
            elif sticks_active:
                reason = "sticks moved"
            elif not mocap_ok:
                reason = f"MoCap {mstat}"
            else:
                d = float(np.linalg.norm(self.view.p_WB[:2]))
                dy = abs(np.degrees(wrap_angle(self.view.yaw())))
                if d > float(self.arming["disarm_move_m"]) or dy > float(self.arming["disarm_yaw_deg"]):
                    reason = f"base moved {d * 100:.1f} cm / {dy:.1f} deg since arming"
            if reason is not None:
                self._disarm(t, reason)
            elif start_edge:
                task.start(self.view, t)
                self._write_t0 = t
                self.logger.event(t, "WRITING started (approach)")
        elif ph in (PHASE_APPROACH, PHASE_WRITE, PHASE_COMPLETE, PHASE_DONE):
            fault = self._writing_fault(t, mocap_ok, mstat, age, sticks_active, ph)
            if fault is not None:
                if self.safety.get("fault_action", "hold") == "protect":
                    return f"writing fault: {fault}"
                task.abort(t, fault)
                print(f"[HOLD] {fault} -- writing stopped, EE command frozen in PLB, base command zero "
                      "(sticks drive). A = kill + safe hold, SELECT = damping protection.")
        # ---- commands -------------------------------------------------------------------
        ph = task.phase
        if ph in (PHASE_APPROACH, PHASE_WRITE, PHASE_COMPLETE, PHASE_DONE):
            ee_cmd, base_cmd = task.update(t, self.view)
            if task.phase == PHASE_HOLD:
                base_cmd = np.zeros(3, dtype=np.float32)
            self.base_command[:] = base_cmd
        elif ph == PHASE_ARMED:
            ee_cmd = task.hold_cmd_plb.copy()
            self.base_command[:] = 0.0
        else:  # READY / HOLD: operator owns the base through the sticks (Reference B)
            ee_cmd = task.ee_cmd_plb.copy()
            self._update_base_command_from_remote()
        for line in task.events[len(getattr(self, "_events_seen", [])):]:
            self.logger.event(line[0], line[1])
        self._events_seen = list(task.events)
        blend = self._compute_blend(t)
        self._update_policy(ee_cmd, blend)
        self._record(t, s, mstat, age, ee_cmd)
        return None

    def _try_arm(self, t, s, mstat, age, sticks_active):
        if self.task_mode != "write":
            print("[ARM] writing is disabled in --task mirror.")
            return
        reasons = []
        now = time.monotonic()
        if mstat != "OK":
            reasons.append(f"MoCap {mstat}")
        t_min = self.startup_hold_s + self.startup_blend_s + float(self.arming["min_ready_s"])
        if t < t_min:
            reasons.append(f"WBC running {t:.1f} s < {t_min:.1f} s")
        if sticks_active:
            reasons.append("release the sticks")
        v, wz = self.tracker.motion(float(self.arming["stationary_window_s"]), now)
        if v > float(self.arming["max_speed_mps"]) or wz > np.radians(float(self.arming["max_yaw_rate_dps"])):
            reasons.append(f"base not stationary (v={v:.3f} m/s, wz={np.degrees(wz):.1f} deg/s)")
        if s is not None:
            tm, ti = self._tilts(s.q)
            if abs(tm - ti) > float(self.safety["max_tilt_mismatch_deg"]):
                reasons.append(f"MoCap/IMU tilt mismatch {tm:.1f}/{ti:.1f} deg")
        if self.z1.get_fsm_state() == self.z1.unitree_arm_interface.ArmFSMState.PASSIVE:
            reasons.append("Z1 PASSIVE")
        if reasons:
            self.logger.event(t, "ARM refused: " + "; ".join(reasons))
            return
        frame = WritingWorldFrame(s.p, s.q, self.ground_z, t)
        p_WB, q_WB = frame.base_pose_W(s.p, s.q)
        p_ee_b, R_ee_b = self.fk.ee_pose_in_base(self.z1.q)
        self.view.set(p_WB, q_WB, p_ee_b, R_ee_b)
        self.task.anchor(self.view, t)
        ok, lines, info = run_preflight(self.task, self.ws, self.cfg, self.view, cache=self._preflight_cache)
        print("[ARM] preflight:")
        for ln in lines:
            print("   " + ln)
        if not ok:
            self.task.disarm(t, "preflight failed")
            self.logger.event(t, "ARM refused: preflight failed (see above)")
            return
        self.frame = frame
        self.preflight_info = dict(lines=lines, info=info)
        self.plan = plan_arrays(self.task, frame)
        if self.viz is not None:
            self.viz.control(plan_message_from_arrays(self.plan))
        self.logger.event(t, f"ARMED | W fixed: p_MW={np.round(frame.p_MW, 4).tolist()} "
                             f"yaw0={np.degrees(frame.yaw0):+.2f} deg | base height {p_WB[2]:.3f} m")
        print("[ARM] Check the cyan path in the twin. START = begin writing; B / sticks = disarm.")

    def _disarm(self, t, reason):
        self.task.disarm(t, reason)
        self.frame = None
        self.plan = None
        if self.viz is not None:
            self.viz.control(dict(kind="clear"))
        self.logger.event(t, f"DISARMED: {reason}")

    def _writing_fault(self, t, mocap_ok, mstat, age, sticks_active, ph) -> Optional[str]:
        sc = self.safety
        if not mocap_ok:
            return f"MoCap {mstat} (age {age * 1e3:.0f} ms)"
        if sticks_active:
            return "operator stick override"
        p = self.view.p_WB
        if not (float(sc["min_base_height_m"]) <= p[2] <= float(sc["max_base_height_m"])):
            return f"base height {p[2]:.3f} m outside [{sc['min_base_height_m']}, {sc['max_base_height_m']}]"
        tm = tilt_deg_from_quat(self.view.q_WB)
        if tm > float(sc["max_base_tilt_deg"]):
            return f"base tilt {tm:.1f} deg > {sc['max_base_tilt_deg']}"
        if self._meas is not None:
            g = wbc_ref.quat_rotate_inverse_wxyz(self._meas["imu_quat"], np.array([0.0, 0.0, -1.0], dtype=np.float32))
            if abs(tm - tilt_deg_from_gravity(g)) > float(sc["max_tilt_mismatch_deg"]):
                return "MoCap/IMU tilt mismatch (discontinuous or mis-identified MoCap pose)"
        travel = float(np.linalg.norm(p[:2]))
        if travel > float(sc["max_travel_m"]):
            return f"travel {travel:.2f} m > max_travel_m {sc['max_travel_m']}"
        if abs(np.degrees(wrap_angle(self.view.yaw() - self.task.heading_target))) > float(sc["max_heading_error_deg"]):
            return "heading error above max_heading_error_deg"
        if self._write_t0 is not None and t - self._write_t0 > float(sc["max_task_duration_s"]):
            return f"task duration > {sc['max_task_duration_s']} s"
        return None

    # ---- measurement records: time-aligned FK ink, logging, twin ------------------------
    def _record(self, t, s, mstat, age, ee_cmd):
        task = self.task
        m = self._meas
        rec = dict(
            tick=self._n_records, t=t, t_meas=m["t"], phase=task.phase, tau=task.tau, rate=task.rate,
            pen_down=float(task.pen_down and task.phase == PHASE_WRITE), stroke_id=task.stroke_id if task.pen_down else -1,
            char_id=task.char_id, mocap_ctrl_status=SYNC_CODE.get(mstat, -1), mocap_ctrl_age=age,
            base_pos_M_ctrl=None if s is None else s.p, base_quat_M_ctrl=None if s is None else s.q,
            tip_des_W=task.tip_des_w if task.phase in (PHASE_APPROACH, PHASE_WRITE) else None,
            ee_des_W=task.ee_des_w if task.phase in (PHASE_APPROACH, PHASE_WRITE) else None,
            ee_cmd_W=task.ee_cmd_w if task.phase in (PHASE_APPROACH, PHASE_WRITE) else None,
            ee_cmd_plb=ee_cmd, base_cmd=self.base_command.copy(), bias_W=task.bias.copy(),
            action=self.last_action.copy(), leg_target=self.leg_target.copy(), arm_target=self.arm_target.copy(),
            wheel_cmd=self.wheel_cmd.copy(), frame=self.frame,
            plb_ctrl=self.view.plb() if self.view.valid else None,
        )
        rec.update({k: m[k] for k in ("z1_q", "z1_qd", "gripper_q", "leg_q", "leg_qd", "wheel_q", "wheel_qd",
                                      "imu_quat", "imu_gyro")})
        self._n_records += 1
        self._pending.append(rec)
        now = time.monotonic()
        max_defer = float(self.mcfg.get("max_defer_s", 0.06))
        while self._pending:
            r = self._pending[0]
            p, q, st, skew = self.tracker.pose_at(r["t_meas"])
            # Prefer a bracketing interpolation (normally available one tick later);
            # holding the newest sample is only the fallback once max_defer_s expires.
            if st in ("PENDING", "HOLD") and now - r["t_meas"] < max_defer:
                break
            self._pending.popleft()
            self._finalize(r, p, q, st, skew)

    def _finalize(self, r, p_MB, q_MB, st, skew):
        ok_pose = st in ("OK", "HOLD")
        p_ee_b, R_ee_b = self.fk.ee_pose_in_base(r["z1_q"])
        frame = r["frame"]
        row = {k: r[k] for k in r if k in LOG_VECTOR_FIELDS}
        row.update(sync_status=SYNC_CODE.get(st, -1), sync_skew=skew, ee_act_b=p_ee_b, ee_act_R_b=R_ee_b)
        g = wbc_ref.quat_rotate_inverse_wxyz(r["imu_quat"], np.array([0.0, 0.0, -1.0], dtype=np.float32))
        row["tilt_imu_deg"] = tilt_deg_from_gravity(g)
        tip_M = tip_W = None
        if ok_pose:
            R_MB = q_to_mat(q_MB)
            tip_M, ee_M, Ree_M = tip_from_base(p_MB, R_MB, p_ee_b, R_ee_b, self.task.tip_offset)
            row.update(base_pos_M=p_MB, base_quat_M=q_MB, tip_act_M=tip_M, tilt_mocap_deg=tilt_deg_from_quat(q_MB))
            self._last_twin = (p_MB, q_MB)
            if frame is not None:
                p_WB, q_WB = frame.base_pose_W(p_MB, q_MB)
                tip_W = frame.point_W(tip_M)[0]
                row.update(base_pos_W=p_WB, base_quat_W=q_WB, base_yaw_W=yaw_of_quat(q_WB), tip_act_W=tip_W,
                           ee_act_W=frame.point_W(ee_M)[0], ee_act_R_W=frame.R_MW.T @ Ree_M)
        meas_ok = bool(np.all(np.isfinite(r["z1_q"])))
        ink_ok = (ok_pose and meas_ok and tip_W is not None and r["phase"] == PHASE_WRITE and r["pen_down"] > 0.5)
        seg = self.ink.update(ink_ok, tip_W, r["stroke_id"])
        row["ink_added"] = 0.0 if seg is None else 1.0
        row["ink_seg"] = -1.0 if seg is None else float(seg)
        if seg is not None and self.viz is not None:
            self.viz.add_ink(tip_M, seg)
        if r["tip_des_W"] is not None and tip_W is not None:
            self._last_err = float(np.linalg.norm(tip_W - r["tip_des_W"]))
        self.logger.log(**row)
        if self.viz is not None and r["tick"] % self._viz_every == 0:
            self._push_twin(r, frame, tip_M, p_ee_b, R_ee_b, ok_pose)

    def _push_twin(self, r, frame, tip_M, p_ee_b, R_ee_b, ok_pose):
        if self._last_twin is None:
            return
        p_MB, q_MB = self._last_twin
        R_MB = q_to_mat(q_MB)
        _, ee_M, Ree_M = tip_from_base(p_MB, R_MB, p_ee_b, R_ee_b, self.task.tip_offset)
        msg = dict(kind="state", t=r["t"], base_pos_M=np.asarray(p_MB), base_quat_M=np.asarray(q_MB),
                   b2w_joint_pos_policy=np.concatenate([r["leg_q"], r["wheel_q"]]), z1_q=r["z1_q"],
                   gripper_q_training=r["gripper_q"], ground_z=self.ground_z, phase=int(r["phase"]),
                   pen_down=bool(r["pen_down"] > 0.5), mocap_ok=bool(ok_pose), tip_act_M=tip_M,
                   ee_act_kps_M=np.stack([ee_M, ee_M + Ree_M[:, 0] * self.kp_dx, ee_M + Ree_M[:, 2] * self.kp_dz]))
        if frame is not None and r["tip_des_W"] is not None:
            msg["tip_des_M"] = frame.point_M(r["tip_des_W"])[0]
        if frame is not None and r["plb_ctrl"] is not None:
            kps_W = plb_points_to_world(np.asarray(r["ee_cmd_plb"]).reshape(3, 3), *r["plb_ctrl"])
            msg["ee_cmd_kps_M"] = frame.point_M(kps_W)
        self.viz.state(msg)
        self._last_viz_push = time.monotonic()

    def _report(self, t):
        task = self.task
        ci = task.char_id
        ch = self.text[ci] if 0 <= ci < len(self.text) else "-"
        s, st, age = self.tracker.latest(time.monotonic())
        arm_err = np.max(np.abs(self.arm_target - np.asarray(self.z1.q, dtype=np.float32)))
        pos = self.view.p_WB if (self.view.valid and self.frame is not None) else None
        print(f"[{t:7.2f}s] {PHASE_NAMES[task.phase]:8s} tau={task.tau:6.1f}/{self.traj.duration:.0f} "
              f"char={ch} pen={'D' if task.pen_down else 'U'} tip_err={self._last_err * 100:5.1f}cm "
              + (f"W=[{pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:.3f}] yaw={np.degrees(self.view.yaw()):+.1f} "
                 if pos is not None else "W=n/a ")
              + f"cmd=[{self.base_command[0]:+.2f},{self.base_command[1]:+.2f},{self.base_command[2]:+.2f}] "
              f"mocap={st}/{age * 1e3:.0f}ms arm_err={arm_err:.3f} late={self._late_ticks} "
              f"ink={len(self.ink.points)} viz_drop={self.viz.dropped if self.viz else 0}")

    # ---- visualizer monitor during startup (Reference C pattern) -------------------------
    def _start_monitor(self):
        if self.viz is None or not self.viz.enabled:
            return
        self._stop_monitor_feed = False
        self._monitor_stop.clear()
        self._monitor_thread = threading.Thread(target=self._monitor_loop, name="twin-monitor", daemon=True)
        self._monitor_thread.start()

    def _stop_monitor(self):
        self._monitor_stop.set()
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=2.0)
            self._monitor_thread = None

    def _monitor_loop(self):
        """Read-only twin feed while the control loop is not pushing (startup, gates)."""
        period = 1.0 / max(float(self.vcfg.get("fps", 25.0)), 1.0)
        while not self._monitor_stop.is_set():
            try:
                if (not getattr(self, "_stop_monitor_feed", False) or
                        time.monotonic() - self._last_viz_push > 0.5) and self.b2w is not None \
                        and self.b2w.low_state is not None and self.z1 is not None:
                    rb = self.natnet.latest_rigid_body(self.rb_id)
                    if rb is not None and rb.tracking_valid:
                        p, q = self.root_offset.apply(rb.pos, rb.quat_wxyz)
                        ms = self.b2w.low_state.motor_state
                        joints = np.array([ms[int(i)].q for i in list(self.b2w.leg_idx) + list(self.b2w.wheel_idx)])
                        self.viz._put(dict(kind="state", t=0.0, base_pos_M=p, base_quat_M=q,
                                           b2w_joint_pos_policy=joints,
                                           z1_q=np.asarray(self.z1.q, dtype=np.float64).copy(),
                                           gripper_q_training=float(self.z1.get_gripper_q_training()),
                                           ground_z=self.ground_z, phase=-1, pen_down=False, mocap_ok=True))
            except Exception as exc:  # noqa: BLE001 - never disturb control
                print(f"[MONITOR][WARN] {exc!r}")
                return
            time.sleep(period)

    # ---- shutdown ---------------------------------------------------------------------
    def _save_log(self):
        if len(self.logger) == 0 and not self.logger.events:
            return
        meta = dict(
            text=self.text, profile=self.profile, style=self.style, mode=self.mode, task_mode=self.task_mode,
            synthetic=False, source="real_robot", created=datetime.datetime.now().isoformat(), git=git_rev(),
            policy_path=self.policy_path, policy_sha256=sha256_short(self.policy_path),
            fk_backend=self.fk.name if self.fk else None, root_offset_source=self.root_offset_source,
            root_offset_pos=self.root_offset.pos, root_offset_quat=self.root_offset.quat,
            frame=self.frame.as_dict() if self.frame else None, trajectory=self.traj_report,
            preflight=self.preflight_info, task_events=self.task.events, warnings=self.task.warnings,
            fault=self.task.fault, final_phase=PHASE_NAMES[self.task.phase], late_ticks=self._late_ticks,
            # t = loop time since monotonic_t0 (nominal tick*control_dt); t_meas = time.monotonic()
            # of the measured Z1/B2W state; trial time of a measurement = t_meas - monotonic_t0.
            timebase=getattr(self, "_loop_timebase", None),
            viz_dropped=self.viz.dropped if self.viz else 0,
            mocap_stats=dict(samples=self.tracker.n_samples, jumps=self.tracker.n_jumps,
                             untracked=self.tracker.n_untracked) if self.tracker else None,
            config=dict(writing=self.cfg["writing"], visualizer=self.vcfg, mocap=self.mcfg,
                        policy_hz=self.policy_hz, control_hz=self.control_hz, ee_kp_dx=self.kp_dx,
                        ee_kp_dz=self.kp_dz, ee_ground_z=self.plb_z),
        )
        while self._pending:
            r = self._pending.popleft()
            self._finalize(r, None, None, "PENDING", float("nan"))
        try:
            path = self.logger.save(os.path.join(self.out_dir, "trial_log.npz"), meta, self.plan)
            print(f"[LOG] saved {path} ({len(self.logger)} rows, {len(self.ink.points)} ink points)")
            print(f"[LOG] replay: python3 deploy/b2wz1_wbc_uan_writing.py --replay {path}")
        except Exception as exc:  # noqa: BLE001
            print(f"[LOG][ERROR] could not save the trial log: {exc!r}")

    def _shutdown_aux(self):
        if self.natnet is not None:
            try:
                self.natnet.stop()
            except Exception as exc:  # noqa: BLE001
                print(f"[EXIT][WARN] NatNet stop failed: {exc!r}")
        if self.viz is not None:
            self.viz.close(wait_for_window=bool(self.vcfg.get("keep_open_on_exit", True)))


# =============================================================================
# R11. Replay (recorded real or clearly-labelled synthetic logs)
# =============================================================================

def load_log(path):
    z = np.load(path, allow_pickle=False)
    rows = {k: z[k] for k in LOG_VECTOR_FIELDS if k in z.files}
    plan = {k[5:]: z[k] for k in z.files if k.startswith("plan_")} or None
    meta = json.loads(str(z["meta_json"]))
    events = json.loads(str(z["events_json"])) if "events_json" in z.files else []
    return dict(rows=rows, plan=plan, meta=meta, events=events)


def replay_state_msg(rows, i, frame, kp_dx, kp_dz, tip_offset, plb_z, ground_z):
    """Row i of a log -> the same twin message the live control loop sends."""
    pM, qM = rows["base_pos_M"][i], rows["base_quat_M"][i]
    if not (np.all(np.isfinite(pM)) and np.all(np.isfinite(qM))):
        return None
    R_MB = q_to_mat(qM)
    p_ee_b, R_ee_b = rows["ee_act_b"][i], rows["ee_act_R_b"][i].reshape(3, 3)
    tip_M, ee_M, Ree_M = tip_from_base(pM, R_MB, p_ee_b, R_ee_b, tip_offset)
    phase = int(rows["phase"][i])
    msg = dict(kind="state", t=float(rows["t"][i]), base_pos_M=pM, base_quat_M=qM,
               b2w_joint_pos_policy=np.concatenate([rows["leg_q"][i], rows["wheel_q"][i]]),
               z1_q=rows["z1_q"][i], gripper_q_training=float(rows["gripper_q"][i]), ground_z=ground_z,
               phase=phase, pen_down=bool(rows["pen_down"][i] > 0.5),
               mocap_ok=int(rows["sync_status"][i]) in (SYNC_CODE["OK"], SYNC_CODE["HOLD"]),
               tip_act_M=tip_M,
               ee_act_kps_M=np.stack([ee_M, ee_M + Ree_M[:, 0] * kp_dx, ee_M + Ree_M[:, 2] * kp_dz]))
    if frame is not None and np.all(np.isfinite(rows["tip_des_W"][i])):
        msg["tip_des_M"] = frame.point_M(rows["tip_des_W"][i])[0]
    pc, qc = rows["base_pos_M_ctrl"][i], rows["base_quat_M_ctrl"][i]
    if frame is not None and np.all(np.isfinite(pc)) and np.all(np.isfinite(qc)) and np.all(np.isfinite(rows["ee_cmd_plb"][i])):
        p_WB, q_WB = frame.base_pose_W(pc, qc)
        kps_W = plb_points_to_world(rows["ee_cmd_plb"][i].reshape(3, 3), *plb_pose_in_W(p_WB, q_WB, plb_z))
        msg["ee_cmd_kps_M"] = frame.point_M(kps_W)
    return msg


def fk_consistency(rows, xml, tip_offset):
    """Recompute the actual tip from logged measured states with MuJoCo FK."""
    fk = MujocoArmFK(xml)
    ok = np.all(np.isfinite(rows["tip_act_M"]), axis=1) & np.all(np.isfinite(rows["base_quat_M"]), axis=1)
    errs = []
    for i in np.flatnonzero(ok):
        p_ee_b, R_ee_b = fk.ee_pose_in_base(rows["z1_q"][i])
        tip, _, _ = tip_from_base(rows["base_pos_M"][i], q_to_mat(rows["base_quat_M"][i]), p_ee_b, R_ee_b, tip_offset)
        errs.append(np.linalg.norm(tip - rows["tip_act_M"][i]))
    return (float(np.max(errs)) if errs else float("nan")), int(ok.sum())


def offscreen_render(host, rows, plan_msg, frame, consts, out_png=None, video=None, fps=30, size=(1280, 720),
                     speed=1.0, final_png=None):
    """Offscreen frames of the twin + desired path + measured ink (needs MUJOCO_GL=egl/osmesa)."""
    import mujoco  # noqa: PLC0415
    W, H = size
    m, d = host._m, host._d
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, W)
    m.vis.global_.offheight = max(m.vis.global_.offheight, H)
    renderer = mujoco.Renderer(m, height=H, width=W, max_geom=40000)
    cam = mujoco.MjvCamera()
    scene = host.scene
    scene.clear()
    if plan_msg is not None:
        scene.set_plan(plan_msg)
    rig = CameraRig(host.rig.c, float(m.vis.global_.fovy), aspect=W / H)
    writer = None
    if video:
        import cv2  # noqa: PLC0415
        os.makedirs(os.path.dirname(os.path.abspath(video)), exist_ok=True)
        writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), int(fps), (W, H))
    t_next, last_msg, n_frames = None, None, 0

    def draw(msg, mode=None, force=False):
        host._apply_state(twin_state_for_mj(msg))
        mujoco.mj_forward(m, d)
        rig.update(cam, msg["t"], scene.plan, msg["base_pos_M"],
                   completed=msg.get("phase") in (PHASE_COMPLETE, PHASE_DONE), force=force, mode=mode)
        renderer.update_scene(d, camera=cam)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(bool(scene.v.get("shadows", True)))
        scene.draw_full(renderer.scene)
        scene.draw_transient(renderer.scene, msg)
        return renderer.render()

    for i in range(len(rows["t"])):
        if rows["ink_added"][i] > 0.5 and np.all(np.isfinite(rows["tip_act_M"][i])):
            scene.add_ink(rows["tip_act_M"][i][None, :], [rows["ink_seg"][i]])
        msg = replay_state_msg(rows, i, frame, *consts)
        if msg is None:
            continue
        last_msg = msg
        if writer is not None:
            t = msg["t"]
            if t_next is None:
                t_next = t
            if t + 1e-9 >= t_next:
                t_next += speed / fps
                img = draw(msg)
                writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                n_frames += 1
    if writer is not None:
        writer.release()
        print(f"[replay] video {video}: {n_frames} frames @ {fps} fps ({speed:g}x)")
    if last_msg is not None:
        import matplotlib  # noqa: PLC0415
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
        if out_png:
            plt.imsave(out_png, draw(last_msg, mode="follow", force=True))
            print(f"[replay] snapshot {out_png}")
        if final_png:
            plt.imsave(final_png, draw(last_msg, mode="final", force=True))
            print(f"[replay] snapshot {final_png}")
    renderer.close()
    return n_frames


def run_replay(args, cfg):
    log = load_log(args.replay)
    meta, rows, plan = log["meta"], log["rows"], log["plan"]
    banner = "SYNTHETIC TEST DATA -- not a real-robot measurement" if meta.get("synthetic") else "recorded real-robot log"
    print("=" * 82)
    print(f"REPLAY {args.replay}\n  {banner}\n  source: {meta.get('source')}\n  text={meta.get('text')!r} "
          f"rows={len(rows['t'])} ink points={int(np.nansum(rows['ink_added']))} final phase={meta.get('final_phase')}")
    print("=" * 82)
    for t, e in log["events"]:
        print(f"  [{t:8.2f}s] {e}")
    apply_visual_style(cfg, args.style)
    vcfg = viz_config(cfg)
    mc = meta.get("config", {})
    vcfg["ground_z"] = float(mc.get("mocap", {}).get("ground_z", vcfg["ground_z"]))
    wcfg = mc.get("writing", cfg["writing"])
    tip_offset = np.asarray(wcfg["ee"]["tool_tip_offset"], dtype=np.float64)
    consts = (float(mc.get("ee_kp_dx", 0.3)), float(mc.get("ee_kp_dz", 0.3)), tip_offset,
              float(mc.get("ee_ground_z", 0.0)), vcfg["ground_z"])
    frame = WritingWorldFrame.from_dict(meta["frame"]) if meta.get("frame") else None
    plan_msg = plan_message_from_arrays(plan) if plan else None
    xml = first_existing([vcfg.get("xml_path")] + list(vcfg.get("xml_path_fallbacks", [])))
    if xml:
        err, n = fk_consistency(rows, xml, tip_offset)
        print(f"[replay] FK consistency: logged tip vs MuJoCo FK of logged q + base pose: max {err * 1e3:.3f} mm "
              f"over {n} samples")
    if args.headless or args.snapshot or args.video:
        host = make_twin_model_host(vcfg)
        out = args.snapshot
        final = None if out is None else os.path.splitext(out)[0] + "_final.png"
        vw, vh = (int(x) for x in args.video_size.lower().split("x"))
        offscreen_render(host, rows, plan_msg, frame, consts, out_png=out, video=args.video, fps=args.video_fps,
                         size=(vw, vh), speed=args.speed, final_png=final)
        return 0
    viz = VizChannel(vcfg, True)
    if plan_msg is not None:
        viz.control(plan_msg)
    every = max(1, int(round(float(meta.get("config", {}).get("policy_hz", 50.0)) / float(vcfg.get("fps", 25.0)))))
    t0, tw0 = None, time.monotonic()
    try:
        for i in range(len(rows["t"])):
            if rows["ink_added"][i] > 0.5 and np.all(np.isfinite(rows["tip_act_M"][i])):
                viz.add_ink(rows["tip_act_M"][i], int(rows["ink_seg"][i]))
            if i % every:
                continue
            msg = replay_state_msg(rows, i, frame, *consts)
            if msg is None:
                continue
            t0 = msg["t"] if t0 is None else t0
            delay = (msg["t"] - t0) / max(args.speed, 1e-6) - (time.monotonic() - tw0)
            if delay > 0:
                time.sleep(delay)
            viz.state(msg)
            if not viz.alive:
                break
        viz.flush()
    except KeyboardInterrupt:
        pass
    viz.close(wait_for_window=True)
    return 0


# =============================================================================
# R12. Offline validation (no DDS, no hardware, no motor command)
# =============================================================================

class _FakeRB:
    def __init__(self, rb_id, pos, quat, t, frame, valid=True):
        self.rb_id, self.pos, self.quat_wxyz = rb_id, np.asarray(pos, float), np.asarray(quat, float)
        self.recv_time, self.frame_number, self.tracking_valid, self.mean_marker_error = t, frame, valid, 0.0005


class _FakeSource:
    def __init__(self):
        self.rb = None

    def latest_rigid_body(self, rb_id):
        return self.rb


class _FakeZ1ForKp:
    def __init__(self, p, R):
        self.p, self.R = p, R

    def compute_policy_ee_pose_in_base(self):
        return self.p.astype(np.float32), self.R.astype(np.float32)


def _rand_quat(rng, tilt=0.15):
    yaw = rng.uniform(-np.pi, np.pi)
    q = q_mul(q_from_axis_angle([0, 0, 1], yaw), q_from_axis_angle(rng.normal(size=3), rng.uniform(0, tilt)))
    return q_normalize(q)


def load_reference_a(path):
    import importlib.util  # noqa: PLC0415
    spec = importlib.util.spec_from_file_location("reference_a_writing", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_synthetic_log(sim_dir, sim_cfg, out_path, xml, rng_seed=0):
    """SYNTHETIC trial log from a Reference A MuJoCo run (base pose + measured arm q).

    The base pose is re-expressed in an arbitrary MoCap frame M (yaw 37 deg,
    offset) so the replay exercises W<->M; legs are at the default stance (the
    sim log has no leg angles) and roll is 0 (not logged). Labelled synthetic.
    """
    z = np.load(os.path.join(sim_dir, "writing_log.npz"), allow_pickle=True)
    with open(os.path.join(sim_dir, "metrics.json")) as f:
        text = json.load(f)["text"]
    dt = 0.02
    traj = CursiveWritingTrajectoryGenerator(sim_cfg["writing"], dt).build(text)
    task = RealWritingTask(sim_cfg, traj, dt, 0.3, 0.3, 0.0)
    task.set_hold_command(z["ee_cmd_plb"][0])
    k = int(np.flatnonzero(z["phase"] == 1)[0])
    W_sim = WritingWorldFrame.identity()
    view = RobotView(0.0, task.tip_offset)
    view.set(z["base_pos_w"][k], quat_from_yaw_wxyz(z["base_yaw"][k]).astype(np.float64), np.zeros(3), np.eye(3))
    task.anchor(view, float(z["t"][k]))
    frame = WritingWorldFrame([1.2, -0.7, 0.9], q_from_axis_angle([0, 0, 1], np.radians(37.0)), 0.0)
    plan = plan_arrays(task, frame)
    fk = MujocoArmFK(xml)
    ink = InkBuffer(0.004, 0.05)
    logger = TrialLogger()
    default_leg = np.array([0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5])
    phase_map = {0: PHASE_READY, 1: PHASE_APPROACH, 2: PHASE_WRITE, 3: PHASE_COMPLETE, 4: PHASE_DONE}
    errs = []
    for i in range(len(z["t"])):
        q_W = q_normalize(q_mul(q_from_axis_angle([0, 0, 1], z["base_yaw"][i]),
                                q_from_axis_angle([0, 1, 0], z["base_pitch"][i])))
        p_W = z["base_pos_w"][i]
        p_M = frame.point_M(p_W)[0]
        q_M = q_normalize(q_mul(frame.q_MW, q_W))
        p_ee_b, R_ee_b = fk.ee_pose_in_base(z["arm_q"][i])
        tip_M, ee_M, Ree_M = tip_from_base(p_M, q_to_mat(q_M), p_ee_b, R_ee_b, task.tip_offset)
        tip_W = frame.point_W(tip_M)[0]
        errs.append(np.linalg.norm(tip_W - z["tip_act_w"][i]))
        ph = phase_map[int(z["phase"][i])]
        pen = float(z["pen_down"][i])
        seg = ink.update(ph == PHASE_WRITE and pen > 0.5, tip_W, int(z["stroke_id"][i]))
        tip_des = z["tip_des_w"][i]
        logger.log(t=z["t"][i], tick=i, t_meas=z["t"][i], phase=ph, tau=z["tau"][i], rate=z["rate"][i],
                   pen_down=pen, stroke_id=z["stroke_id"][i], char_id=z["char_id"][i],
                   mocap_ctrl_status=0, mocap_ctrl_age=0.0, base_pos_M_ctrl=p_M, base_quat_M_ctrl=q_M,
                   sync_status=0, sync_skew=0.0, base_pos_M=p_M, base_quat_M=q_M,
                   base_pos_W=frame.point_W(p_M)[0], base_quat_W=q_W, base_yaw_W=z["base_yaw"][i],
                   leg_q=default_leg, leg_qd=np.zeros(12), wheel_q=np.zeros(4), wheel_qd=np.zeros(4),
                   z1_q=z["arm_q"][i], z1_qd=np.zeros(6), gripper_q=0.0, imu_quat=q_W, imu_gyro=np.zeros(3),
                   tip_des_W=tip_des if np.all(np.isfinite(tip_des)) else None,  # sim world == W
                   ee_cmd_plb=z["ee_cmd_plb"][i], base_cmd=z["base_cmd"][i], action=z["action"][i],
                   ee_act_b=p_ee_b, ee_act_R_b=R_ee_b, tip_act_M=tip_M, tip_act_W=tip_W,
                   ee_act_W=frame.point_W(ee_M)[0], ee_act_R_W=frame.R_MW.T @ Ree_M,
                   ink_added=0.0 if seg is None else 1.0, ink_seg=-1.0 if seg is None else float(seg))
    meta = dict(text=text, synthetic=True,
                source=f"SYNTHETIC: Reference A MuJoCo sim2sim log {sim_dir}; arbitrary MoCap frame; legs at default; "
                       "roll=0. Not a real-robot measurement.",
                created=datetime.datetime.now().isoformat(), frame=frame.as_dict(), final_phase="done",
                config=dict(writing=sim_cfg["writing"], mocap=dict(ground_z=0.0), policy_hz=50.0,
                            ee_kp_dx=0.3, ee_kp_dz=0.3, ee_ground_z=0.0))
    # Sim world == W; plan_arrays took p_MW/q_MW from `frame`, the strokes are in W.
    logger.save(out_path, meta, plan)
    return float(np.max(errs)), float(np.median(errs)), int(sum(1 for _ in ink.points))


def run_validation(args, cfg_path):
    results = []

    def check(name, cond, info=""):
        results.append((name, "PASS" if cond else "FAIL", info))
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")

    def skip(name, why):
        results.append((name, "SKIP", why))
        print(f"  [SKIP] {name}: {why}")

    rng = np.random.default_rng(0)
    print("=" * 82)
    print("OFFLINE VALIDATION (no DDS, no NatNet, no motor command)")
    print("=" * 82)

    # ---- T1 configuration + Reference B pipeline (dry run) ------------------------------
    print("T1 configuration / Reference B dry-run construction")
    runner = WritingWBCSim2Real(cfg_path, mode="full-policy", task_mode="write", text=args.text, profile=args.profile,
                                style=args.style, dry_run=True, net=None, viz_enabled=False)
    cfg = runner.cfg
    check("ONNX I/O 400 -> 22", runner.sess.get_inputs()[0].shape[-1] == 400 and runner.sess.get_outputs()[0].shape[-1] == 22)
    check("no UAN / rate-limiter keys", "uan_model_path" not in cfg and "arm_target_rate_limit" not in cfg)
    ref_b_yaml = os.path.join(_DEPLOY_DIR, "configs", "b2wz1_wbc_uan.yaml")
    with open(ref_b_yaml) as f:
        ref_b = yaml.safe_load(f)
    allowed = set(cfg["writing"]["safety"].get("reference_b_overrides", []))
    diff = [k for k in ref_b if k not in allowed and cfg.get(k) != ref_b[k]]
    check("Reference B control keys preserved", not diff, f"(differs: {diff}; documented overrides {sorted(allowed)})")
    try:
        build_root_offset({})
        check("missing T_RB calibration refused", False)
    except ValueError:
        check("missing T_RB calibration refused", True)
    off, src = build_root_offset(cfg["mocap"])
    check("configured T_RB is calibrated", "CALIBRATED" in src or "MOTIVE-ALIGNED" in src, f"({src})")
    check("PLB ground: ee_ground_z == 0 (W floor)", float(cfg.get("ee_ground_z", 0.0)) == 0.0)

    # ---- T2 generator parity against Reference A -----------------------------------------
    print("T2 cursive generator == Reference A (bit-identical)")
    ref_a_path = resolve_path(cfg["writing"].get("reference_a_script", ""))
    ref_a = None
    if ref_a_path and os.path.isfile(ref_a_path):
        try:
            ref_a = load_reference_a(ref_a_path)
        except Exception as exc:  # noqa: BLE001
            skip("Reference A import", f"{exc!r} (needs torch + mujoco; run in env_unitree_mujoco)")
    else:
        skip("Reference A import", f"not found: {ref_a_path}")
    if ref_a is not None:
        check("GLYPHS identical", ref_a.GLYPHS == GLYPHS)
        for text in ("Loco", "Loco-Manipulation"):
            a = ref_a.CursiveWritingTrajectoryGenerator(cfg["writing"], 0.02).build(text)
            b = CursiveWritingTrajectoryGenerator(cfg["writing"], 0.02).build(text)
            same = (np.array_equal(a.uvl, b.uvl) and np.array_equal(a.pen_down, b.pen_down)
                    and np.array_equal(a.stroke_id, b.stroke_id) and np.array_equal(a.char_id, b.char_id)
                    and np.array_equal(a.kind, b.kind) and len(a.strokes_uv) == len(b.strokes_uv)
                    and all(np.array_equal(x, y) for x, y in zip(a.strokes_uv, b.strokes_uv)))
            check(f"'{text}' trajectory bit-identical", same, f"(N={b.N}, {b.duration:.1f} s)")
        rngp = np.random.default_rng(1)
        e = 0.0
        for _ in range(100):
            plb_pos = np.array([*rngp.uniform(-3, 3, 2), 0.0], dtype=np.float32)
            plb_q = quat_unique_wxyz(quat_from_yaw_wxyz(rngp.uniform(-np.pi, np.pi)))
            R = rotmat_from_rpy(*rngp.uniform(-np.pi, np.pi, 3))
            p = rngp.uniform(-3, 3, 3)
            e = max(e, float(np.abs(ref_a.ee_cmd_plb_from_world_pose(p, R, plb_pos, plb_q, 0.3, 0.3)
                                    - ee_cmd_plb_from_world_pose(p, R, plb_pos, plb_q, 0.3, 0.3)).max()))
        check("ee_cmd_plb_from_world_pose identical", e == 0.0, f"(max diff {e:.1e})")

    # ---- T3 trajectory checks (Reference A self-tests) -----------------------------------
    print("T3 trajectory checks")
    gen = CursiveWritingTrajectoryGenerator(cfg["writing"], 0.02)
    for text in ("Loco", "Loco-Manipulation"):
        tr = gen.build(text)
        rep = trajectory_report(tr)
        step = np.linalg.norm(np.diff(tr.uvl, axis=0), axis=1)
        pd = tr.pen_down
        runs = np.split(np.arange(len(pd)), np.where(np.diff(pd.astype(int)) != 0)[0] + 1)
        check(f"'{text}' finite", rep["all_finite"])
        check(f"'{text}' no jumps", step.max() < 0.02 * max(gen.v_max, gen.v_trans) * 1.5 + 1e-4,
              f"(max {step.max() * 1e3:.2f} mm/tick)")
        check(f"'{text}' pen-down lift zero", np.allclose(tr.uvl[pd, 2], 0.0))
        check(f"'{text}' one stroke id per pen-down run", all(len(set(tr.stroke_id[r])) == 1 for r in runs if pd[r[0]]))
        print(f"      {text}: {rep['duration_s']:.1f} s, {rep['n_strokes']} strokes, u {np.round(rep['u_extent_m'], 3).tolist()}, "
              f"v {np.round(rep['v_extent_m'], 3).tolist()}, max speed {rep['max_speed_mps']:.3f} m/s")

    # ---- T4 W initialisation ------------------------------------------------------------------
    print("T4 writing world frame W = initial projected base frame")
    e_origin = e_yaw = e_h = e_rt = e_fix = 0.0
    for _ in range(500):
        gz = rng.uniform(-0.05, 0.05)
        p0 = np.array([*rng.uniform(-4, 4, 2), gz + rng.uniform(0.4, 0.7)])
        q0 = _rand_quat(rng)
        F = WritingWorldFrame(p0, q0, gz)
        pW, qW = F.base_pose_W(p0, q0)
        e_origin = max(e_origin, float(np.linalg.norm(pW[:2])))
        e_yaw = max(e_yaw, abs(wrap_angle(yaw_of_quat(qW))))
        e_h = max(e_h, abs(pW[2] - (p0[2] - gz)))
        x = rng.uniform(-3, 3, 3)
        e_rt = max(e_rt, float(np.abs(F.point_M(F.point_W(x)) - x).max()))
        p1, q1 = np.array([*rng.uniform(-4, 4, 2), 0.5]), _rand_quat(rng)
        pW1, qW1 = F.base_pose_W(p1, q1)
        T_MW = np.eye(4)
        T_MW[:3, :3], T_MW[:3, 3] = rot_z(yaw_of_quat(q0)), [p0[0], p0[1], gz]
        T_MB = np.eye(4)
        T_MB[:3, :3], T_MB[:3, 3] = q_to_mat(q1), p1
        T_WB = np.linalg.inv(T_MW) @ T_MB
        e_fix = max(e_fix, float(np.abs(T_WB[:3, 3] - pW1).max()), float(np.abs(T_WB[:3, :3] - q_to_mat(qW1)).max()))
    check("base at W origin (xy)", e_origin < 1e-9, f"(max {e_origin:.1e} m)")
    check("initial base yaw in W = 0", e_yaw < 1e-6, f"(max {e_yaw:.1e} rad, float32 yaw extraction)")
    check("base height in W = height above floor", e_h < 1e-9, f"(max {e_h:.1e} m)")
    check("M -> W -> M round trip", e_rt < 1e-12, f"(max {e_rt:.1e} m)")
    check("T_WB = inv(T_MW) @ T_MB (4x4 reference)", e_fix < 1e-6, f"(max {e_fix:.1e})")

    # ---- T5 MoCap rigid body -> base_link ---------------------------------------------------
    print("T5 MoCap rigid body -> base_link (RootOffset, Reference C)")
    e = 0.0
    for _ in range(200):
        off = RootOffset(rng.uniform(-0.2, 0.2, 3), _rand_quat(rng, 0.5))
        pR, qR = rng.uniform(-3, 3, 3), _rand_quat(rng, 0.5)
        pB, qB = off.apply(pR, qR)
        T_MR = np.eye(4)
        T_MR[:3, :3], T_MR[:3, 3] = q_to_mat(qR), pR
        T_RB = np.eye(4)
        T_RB[:3, :3], T_RB[:3, 3] = q_to_mat(off.quat), off.pos
        T = T_MR @ T_RB
        e = max(e, float(np.abs(T[:3, 3] - pB).max()), float(np.abs(T[:3, :3] - q_to_mat(qB)).max()))
    check("T_MB = T_MR @ T_RB", e < 1e-12, f"(max {e:.1e})")
    src = _FakeSource()
    tr = MocapBaseTracker(src, 1, RootOffset(np.array([0.05, 0.0, -0.1]), q_from_axis_angle([0, 0, 1], 0.3)),
                          dict(cfg["mocap"]))
    src.rb = _FakeRB(1, [1.0, 2.0, 0.6], [1, 0, 0, 0], 10.0, 1)
    s = tr.poll()
    ref_p, ref_q = tr.root_offset.apply([1.0, 2.0, 0.6], [1, 0, 0, 0])
    check("tracker applies the root offset", np.allclose(s.p, ref_p) and np.allclose(s.q, ref_q))

    # ---- T6 World -> PLB and the 9-D command -----------------------------------------------
    print("T6 World -> PLB, 9-D keypoints")
    e_ref = e_meas = e_inv = e_rt = 0.0
    from utils.z1_helper import compute_ee_current_kp_plb  # noqa: PLC0415
    for _ in range(300):
        pW = np.array([*rng.uniform(-3, 3, 2), rng.uniform(0.4, 0.7)])
        qW = _rand_quat(rng)
        plb_pos, plb_q = plb_pose_in_W(pW, qW, 0.0)
        R = rotmat_from_rpy(*rng.uniform(-np.pi, np.pi, 3))
        p = pW + rng.uniform(-0.8, 0.8, 3)
        cmd = ee_cmd_plb_from_world_pose(p, R, plb_pos, plb_q, 0.3, 0.3)
        Ry = rot_z(yaw_of_quat(qW))
        kps = ee_keypoints_world(p, R, 0.3, 0.3)
        ref = ((kps - np.array([pW[0], pW[1], 0.0])) @ Ry).reshape(9)
        e_ref = max(e_ref, float(np.abs(cmd - ref).max()))
        back = plb_points_to_world(cmd.reshape(3, 3), plb_pos, plb_q)
        e_rt = max(e_rt, float(np.abs(back - kps).max()))
        p_b, R_b = rng.uniform(-0.3, 0.8, 3), rotmat_from_rpy(*rng.uniform(-np.pi, np.pi, 3))
        v = RobotView(0.0, np.zeros(3))
        v.set(pW, qW, p_b, R_b)
        mine = measured_ee_kp_plb(v.ee_p_W, v.ee_R_W, *v.plb(), 0.3, 0.3)
        theirs = compute_ee_current_kp_plb(qW.astype(np.float32), float(pW[2]), 0.0, _FakeZ1ForKp(p_b, R_b), 0.3, 0.3)
        e_meas = max(e_meas, float(np.abs(mine - theirs).max()))
        F1 = WritingWorldFrame([*rng.uniform(-3, 3, 2), 0.5], _rand_quat(rng, 0.0), 0.0)
        F2 = WritingWorldFrame([*rng.uniform(-3, 3, 2), 0.5], _rand_quat(rng, 0.0), 0.0)
        pM, qM = F1.point_M(pW)[0], q_normalize(q_mul(F1.q_MW, qW))
        tM = F1.point_M(p)[0]
        RM = F1.R_MW @ R
        outs = []
        for F in (F1, F2):
            bW, bq = F.base_pose_W(pM, qM)
            outs.append(ee_cmd_plb_from_world_pose(F.point_W(tM)[0], F.R_MW.T @ RM, *plb_pose_in_W(bW, bq, 0.0), 0.3, 0.3))
        e_inv = max(e_inv, float(np.abs(outs[0] - outs[1]).max()))
    check("kp_PLB = R_yaw^T (kp_W - p_PLB)", e_ref < 5e-5, f"(max {e_ref:.1e} m, float32 path)")
    check("PLB -> W round trip", e_rt < 5e-5, f"(max {e_rt:.1e} m)")
    check("measured keypoints == z1_helper.compute_ee_current_kp_plb (deployed WBC helper)", e_meas < 5e-5,
          f"(max {e_meas:.1e} m)")
    check("command independent of where W was initialised", e_inv < 5e-5, f"(max {e_inv:.1e} m)")

    # ---- T7 forward kinematics ----------------------------------------------------------------
    print("T7 forward kinematics and tool tip")
    xml = first_existing([cfg["visualizer"].get("xml_path")] + list(cfg["visualizer"].get("xml_path_fallbacks", [])))
    mfk = None
    try:
        mfk = MujocoArmFK(xml) if xml else None
    except Exception as exc:  # noqa: BLE001
        skip("MuJoCo FK", repr(exc))
    if mfk is not None:
        import mujoco  # noqa: PLC0415
        p_b, R_b = mfk.ee_pose_in_base(runner.default_arm)
        hn = float(runner.safety.get("nominal_base_height_m", 0.55))
        check("default arm pose: EE PLB x ~ nominal_ee_forward_offset",
              abs(p_b[0] - float(cfg["writing"]["locomotion"]["nominal_ee_forward_offset"])) < 0.08,
              f"(EE in base {np.round(p_b, 3).tolist()}, PLB z at nominal height {p_b[2] + hn:.3f} m)")
        m = mfk.m
        d = mujoco.MjData(m)
        e = 0.0
        for _ in range(100):
            q = rng.uniform(runner.arm_q_lower + 0.1, runner.arm_q_upper - 0.1)
            pB, qB = np.array([*rng.uniform(-2, 2, 2), rng.uniform(0.4, 0.7)]), _rand_quat(rng)
            d.qpos[:] = 0.0
            d.qpos[mfk.root_adr:mfk.root_adr + 3], d.qpos[mfk.root_adr + 3:mfk.root_adr + 7] = pB, qB
            for a, v in zip(mfk.arm_adr, q):
                d.qpos[a] = v
            mujoco.mj_kinematics(m, d)
            p_ee_b, R_ee_b = mfk.ee_pose_in_base(q)
            tip, ee, Ree = tip_from_base(pB, q_to_mat(qB), p_ee_b, R_ee_b, runner.task.tip_offset)
            ref_tip = d.xpos[mfk.ee_bid] + d.xmat[mfk.ee_bid].reshape(3, 3) @ runner.task.tip_offset
            e = max(e, float(np.linalg.norm(tip - ref_tip)))
        check("T_W_tip = T_WB T_B_EE(q) T_EE_tip == full-model MuJoCo FK", e < 1e-9, f"(max {e:.1e} m)")
    sdk_fk = None
    if args.with_z1_sdk_fk:
        try:
            z1_lib = resolve_path(cfg["z1_sdk_lib"])
            if z1_lib not in sys.path:
                sys.path.insert(0, z1_lib)
            import unitree_arm_interface as uai  # noqa: PLC0415
            from utils.z1_helper import rotmat_from_rpy_xyz  # noqa: PLC0415

            class _SdkModel:
                pass
            z = _SdkModel()
            z.arm_model = uai.ArmInterface(bool(cfg.get("z1_has_gripper", True)))._ctrlComp.armModel
            z.ee_index = int(cfg.get("z1_fk_ee_index", 6))
            z.sdk_ee_to_policy_pos = np.array(cfg["z1_fk_to_policy_ee_pos"], dtype=np.float32)
            z.sdk_ee_to_policy_rot = rotmat_from_rpy_xyz(*cfg["z1_fk_to_policy_ee_rpy"])
            z.arm_base_pos_in_base = np.array(cfg["arm_base_offset_pos"], dtype=np.float32)
            z.arm_base_rot_in_base = rotmat_from_rpy_xyz(*cfg["arm_base_offset_rpy"])
            sdk_fk = Z1SdkArmFK(z)
        except Exception as exc:  # noqa: BLE001
            skip("Z1 SDK FK", f"{exc!r} (set LD_LIBRARY_PATH to z1_sdk_lib)")
    qs = rng.uniform(runner.arm_q_lower + 0.1, runner.arm_q_upper - 0.1, size=(200, 6))
    qs[0] = runner.default_arm
    if args.fk_fixture and sdk_fk is not None:
        np.savez(args.fk_fixture, q=qs, p=np.array([sdk_fk.ee_pose_in_base(q)[0] for q in qs]),
                 R=np.array([sdk_fk.ee_pose_in_base(q)[1] for q in qs]))
        print(f"      wrote Z1 SDK FK fixture {args.fk_fixture}")
    if sdk_fk is not None and mfk is not None:
        ep = max(float(np.linalg.norm(sdk_fk.ee_pose_in_base(q)[0] - mfk.ee_pose_in_base(q)[0])) for q in qs)
        check("Z1 SDK FK (YAML mount) == MuJoCo gripperStator", ep < 1e-4, f"(max {ep * 1e3:.4f} mm)")
    elif args.fk_fixture and os.path.isfile(args.fk_fixture) and mfk is not None and sdk_fk is None:
        fx = np.load(args.fk_fixture)
        ep = max(float(np.linalg.norm(p - mfk.ee_pose_in_base(q)[0])) for q, p in zip(fx["q"], fx["p"]))
        er = max(float(np.degrees(np.arccos(np.clip((np.trace(R.T @ mfk.ee_pose_in_base(q)[1]) - 1) / 2, -1, 1))))
                 for q, R in zip(fx["q"], fx["R"]))
        check("Z1 SDK FK fixture (YAML mount) == MuJoCo gripperStator", ep < 1e-4 and er < 0.01,
              f"(max {ep * 1e3:.4f} mm, {er:.4f} deg over {len(fx['q'])} q)")
    elif sdk_fk is None:
        skip("Z1 SDK FK vs MuJoCo", "needs --with-z1-sdk-fk (and LD_LIBRARY_PATH) or --fk-fixture from that env")

    # ---- T8 timestamps, interpolation, freshness, ink breaks ---------------------------------
    print("T8 MoCap timestamps / bounded interpolation / ink segmentation")
    src = _FakeSource()
    mcfg = dict(cfg["mocap"])
    tr = MocapBaseTracker(src, 1, RootOffset.identity(), mcfg)
    v = np.array([0.1, 0.05, 0.0])
    w_rate = 0.2
    f = 0
    for k in range(120):
        t = 100.0 + k / 120.0
        f += 1
        src.rb = _FakeRB(1, np.array([0.0, 0.0, 0.55]) + v * (t - 100), q_from_axis_angle([0, 0, 1], w_rate * (t - 100)), t, f)
        if k % 2 == 0:
            tr.poll()
    tq = 100.0 + 50.3 / 120.0
    p, q, st, skew = tr.pose_at(tq)
    check("interpolation exact for linear motion", st == "OK" and np.allclose(p, [0, 0, 0.55] + v * (tq - 100), atol=1e-9)
          and abs(yaw_of_quat(q) - w_rate * (tq - 100)) < 1e-6, f"({st}, skew {skew * 1e3:.1f} ms)")
    newest = tr.buf[-1].t
    check("hold within max_hold_s", tr.pose_at(newest + 0.5 * tr.max_hold_s)[2] == "HOLD")
    check("no extrapolation beyond max_hold_s", tr.pose_at(newest + 0.05)[2] == "PENDING")
    check("stale sample rejected for control", tr.latest(newest + tr.max_age_s + 0.01)[1] == "STALE")
    check("fresh sample accepted for control", tr.latest(newest + 0.005)[1] == "OK")
    f += 1
    src.rb = _FakeRB(1, [0.3, 0.0, 0.55], [1, 0, 0, 0], newest + 0.2, f)
    tr.poll()
    check("gap > max_interp_gap_s not bridged", tr.pose_at(newest + 0.1)[2] == "GAP")
    f += 1
    src.rb = _FakeRB(1, [0.3, 0.0, 0.55], [1, 0, 0, 0], newest + 0.21, f, valid=False)
    tr.poll()
    check("untracked sample -> UNTRACKED", tr.latest(newest + 0.215)[1] == "UNTRACKED")
    f += 1
    src.rb = _FakeRB(1, [1.3, 0.0, 0.55], [1, 0, 0, 0], newest + 0.22, f)
    tr.poll()
    check("teleport flagged as JUMP", tr.latest(newest + 0.225)[1] == "JUMP" and tr.n_jumps == 1)
    ink = InkBuffer(0.004, 0.05)
    seq = [(True, [0, 0, 0], 0), (True, [0.01, 0, 0], 0), (True, [0.012, 0, 0], 0), (False, [0.02, 0, 0], 0),
           (True, [0.03, 0, 0], 0), (True, [0.04, 0, 0], 1), (True, [0.2, 0, 0], 1)]
    for ok_, p_, s_ in seq:
        ink.update(ok_, p_, s_)
    check("ink: min spacing, breaks at pen-up / stroke change / jump", ink.seg == [0, 0, 1, 2, 3],
          f"(segments {ink.seg})")

    # ---- T9 task parity against a Reference A closed-loop log -----------------------------------
    print("T9 writing task == Reference A LocoWritingTask on a closed-loop sim log")
    if args.parity_log:
        sim_cfg_path = resolve_path(cfg["writing"]["reference_a_config"])
        with open(sim_cfg_path) as f_:
            sim_cfg = yaml.safe_load(f_)
        apply_writing_profile(sim_cfg, None, verbose=False)
        z = np.load(os.path.join(args.parity_log, "writing_log.npz"), allow_pickle=True)
        with open(os.path.join(args.parity_log, "metrics.json")) as f_:
            text = json.load(f_)["text"]
        traj = CursiveWritingTrajectoryGenerator(sim_cfg["writing"], 0.02).build(text)
        task = RealWritingTask(sim_cfg, traj, 0.02, 0.3, 0.3, 0.0)
        task.set_hold_command(z["ee_cmd_plb"][0])
        k = int(np.flatnonzero(z["phase"] == 1)[0])
        e_cmd = e_base = e_tip = 0.0
        n = 0
        for j in range(k, len(z["t"])):
            yaw = float(z["base_yaw"][j])
            view = RobotView(0.0, task.tip_offset)
            p_plb, R_plb = ee_pose_from_kp_plb(z["ee_act_plb"][j], 0.3, 0.3)
            view.p_WB, view.q_WB = z["base_pos_w"][j].astype(np.float64), quat_from_yaw_wxyz(yaw).astype(np.float64)
            view.ee_p_W, view.ee_R_W = z["ee_act_w"][j], rot_z(yaw) @ R_plb
            if j == k:
                task.anchor(view, float(z["t"][j]))
                task.start(view, float(z["t"][j]))
            cmd, base = task.update(float(z["t"][j]), view)
            e_cmd = max(e_cmd, float(np.abs(cmd - z["ee_cmd_plb"][j]).max()))
            e_base = max(e_base, float(np.abs(base - z["base_cmd"][j]).max()))
            if task.tip_des_w is not None and np.all(np.isfinite(z["tip_des_w"][j])):
                e_tip = max(e_tip, float(np.abs(task.tip_des_w - z["tip_des_w"][j]).max()))
            n += 1
        check("9-D PLB command matches Reference A", e_cmd < 2e-4, f"(max {e_cmd:.1e} m over {n} ticks)")
        check("base velocity command matches Reference A", e_base < 2e-4, f"(max {e_base:.1e})")
        check("desired tip path matches Reference A", e_tip < 2e-4, f"(max {e_tip:.1e} m)")
        check("task reaches DONE with the sim log", task.phase == PHASE_DONE, f"(final {PHASE_NAMES[task.phase]})")
    else:
        skip("task parity", "pass --parity-log <Reference A result dir>")

    # ---- T10 preflight with the hardware YAML ------------------------------------------------
    print("T10 preflight (nominal base pose at W origin) with the hardware workspace limits")
    for text in ("Loco", "Loco-Manipulation"):
        r = WritingWBCSim2Real.__new__(WritingWBCSim2Real)
        r.__dict__.update(runner.__dict__)
        r.cfg = copy.deepcopy(runner.cfg)
        r.text = resolve_text(r.cfg, text)
        r.traj = CursiveWritingTrajectoryGenerator(r.cfg["writing"], r.policy_dt).build(text)
        ok, lines, info = r.offline_preflight(verbose=True)
        check(f"'{text}' preflight", ok)

    # ---- T11 logger + replay pipeline on SYNTHETIC data --------------------------------------------
    print("T11 log -> replay pipeline on SYNTHETIC data (derived from a Reference A sim log)")
    if args.parity_log and mfk is not None:
        out = args.synthetic_out or os.path.join(runner.out_dir, "SYNTHETIC_trial_log.npz")
        sim_cfg_path = resolve_path(cfg["writing"]["reference_a_config"])
        with open(sim_cfg_path) as f_:
            sim_cfg = yaml.safe_load(f_)
        apply_writing_profile(sim_cfg, None, verbose=False)
        emax, emed, n_ink = build_synthetic_log(args.parity_log, sim_cfg, out, xml)
        check("FK reconstruction vs sim-measured tip (roll not logged)", emax < 0.02,
              f"(median {emed * 1e3:.1f} mm, max {emax * 1e3:.1f} mm)")
        log = load_log(out)
        check("synthetic log flagged synthetic", log["meta"]["synthetic"] is True)
        err, nn_ = fk_consistency(log["rows"], xml, runner.task.tip_offset)
        check("replay FK consistency", err < 1e-9, f"(max {err:.1e} m over {nn_} rows)")
        check("ink only in pen-down write rows",
              bool(np.all((log["rows"]["ink_added"] < 0.5) | ((log["rows"]["pen_down"] > 0.5) & (log["rows"]["phase"] == PHASE_WRITE)))),
              f"({n_ink} ink points)")
        print(f"      synthetic log: {out}")
        if args.render:
            try:
                rargs = argparse.Namespace(replay=out, style=args.style, headless=True,
                                           snapshot=os.path.splitext(out)[0] + ".png", video=None, video_fps=30,
                                           video_size="1280x720", speed=1.0)
                run_replay(rargs, copy.deepcopy(cfg))
                check("offscreen replay snapshot", os.path.isfile(rargs.snapshot), rargs.snapshot)
            except Exception as exc:  # noqa: BLE001
                skip("offscreen replay snapshot", f"{exc!r} (MUJOCO_GL=egl)")
    else:
        skip("synthetic replay", "needs --parity-log and the MuJoCo model")

    n_fail = sum(1 for _, s, _ in results if s == "FAIL")
    n_skip = sum(1 for _, s, _ in results if s == "SKIP")
    print("=" * 82)
    print(f"VALIDATION: {len(results) - n_fail - n_skip} pass, {n_fail} fail, {n_skip} skipped")
    print("=" * 82)
    return 0 if n_fail == 0 else 1


# =============================================================================
# R13. CLI
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="B2W+Z1 RL-WBC handwriting on the real robot (MoCap + digital twin)")
    ap.add_argument("net", nargs="?", help="Unitree network interface (robot modes only)")
    ap.add_argument("yaml_path", nargs="?", default=os.path.join(_DEPLOY_DIR, "configs", "b2wz1_wbc_uan_writing.yaml"))
    ap.add_argument("--mode", choices=["pd-stand", "lock-arm-policy", "full-policy"], default="full-policy",
                    help="Reference B policy mode.")
    ap.add_argument("--task", choices=["write", "mirror"], default="write",
                    help="mirror: real startup + standing WBC + twin; arming is disabled.")
    ap.add_argument("--text", default=None, help="writing.text or a preset (short=Loco, full=Loco-Manipulation).")
    ap.add_argument("--profile", default=None, help="writing.profiles entry")
    ap.add_argument("--style", default=None, help="visualizer.styles entry: presentation | debug")
    ap.add_argument("--no-viz", action="store_true", help="Run without the visualizer process.")
    ap.add_argument("--out", default=None, help="Log directory override.")
    ap.add_argument("--dry-run", action="store_true", help="Reference B dry run + writing preflight (no hardware).")
    ap.add_argument("--validate", action="store_true", help="Offline validation suite (no hardware).")
    ap.add_argument("--parity-log", default=None, help="Reference A result dir for task parity + synthetic replay.")
    ap.add_argument("--synthetic-out", default=None, help="Where to write the SYNTHETIC replay log.")
    ap.add_argument("--render", action="store_true", help="--validate: also render an offscreen replay snapshot.")
    ap.add_argument("--with-z1-sdk-fk", action="store_true",
                    help="--validate: build a Z1 SDK ArmInterface object for FK only (no loopOn, no sendRecv).")
    ap.add_argument("--fk-fixture", default=None, help="--validate: write (SDK env) / read (MuJoCo env) an FK fixture.")
    ap.add_argument("--replay", default=None, help="Replay a trial log (.npz) in the twin.")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--snapshot", default=None, help="Replay: offscreen PNG path (also writes *_final.png).")
    ap.add_argument("--video", default=None, help="Replay: offscreen MP4 path.")
    ap.add_argument("--video-fps", type=int, default=30)
    ap.add_argument("--video-size", default="1280x720")
    args = ap.parse_args()

    if args.net and args.net.endswith((".yaml", ".yml")) and args.yaml_path.endswith((".yaml", ".yml")) \
            and (args.validate or args.replay or args.dry_run):
        args.yaml_path, args.net = args.net, None
    cfg_path = os.path.abspath(args.yaml_path)

    if args.validate:
        sys.exit(run_validation(args, cfg_path))
    if args.replay:
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        sys.exit(run_replay(args, cfg))

    if not args.dry_run and not args.net:
        ap.error("net is required for robot modes (or use --validate / --replay / --dry-run)")
    # NatNet receive thread + DDS callback share this interpreter with the 500 Hz
    # loop (Reference C): bound the GIL hand-off to a quarter tick.
    sys.setswitchinterval(5e-4)
    runner = WritingWBCSim2Real(cfg_path, mode=args.mode, task_mode=args.task, text=args.text, profile=args.profile,
                                style=args.style, dry_run=args.dry_run, net=args.net,
                                viz_enabled=False if args.no_viz else None, out_dir=args.out)
    if not args.dry_run:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize  # noqa: PLC0415
        ChannelFactoryInitialize(0, args.net)
    runner.run()


if __name__ == "__main__":
    main()
