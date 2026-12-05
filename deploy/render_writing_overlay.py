#!/usr/bin/env python3
"""
Offline real-camera handwriting overlay for the B2W + Z1 RL-WBC writing demo.

    python3 deploy/render_writing_overlay.py --inspect-log LOG.npz
    python3 deploy/render_writing_overlay.py --video CAM.mp4 --log LOG.npz --calibrate
    python3 deploy/render_writing_overlay.py --video CAM.mp4 --log LOG.npz --alignment camera_alignment.json --preview
    python3 deploy/render_writing_overlay.py --video CAM.mp4 --log LOG.npz --alignment camera_alignment.json --render
    python3 deploy/render_writing_overlay.py --selftest

Real camera footage + faint cyan desired handwriting + magenta "light painting"
of the MEASURED tool tip, growing in the recorded order and timing.

Strictly offline: this tool never imports the Unitree SDK, opens DDS, talks to
the B2W / Z1 or joins the NatNet stream. It reads the trial_log.npz written by
deploy/b2wz1_wbc_uan_writing.py (imported only for its log/frame helpers,
which do not touch hardware) and a camera file.

Data reused from the trial log (nothing is regenerated)
------------------------------------------------------
  desired : plan_strokes_W split by plan_stroke_index (pen-down strokes only,
            the exact command profile of the trial), plane basis plan_plane_*.
  actual  : rows with ink_added == 1. Their tip_act_W is exactly the point the
            live InkBuffer appended (MoCap base pose interpolated to t_meas,
            Z1 FK of the measured joints, virtual tool tip), ink_seg is the
            InkBuffer segment id: a new id at every pen-down onset, stroke
            change, invalid/stale sample and discontinuity. Consecutive ink
            points are connected ONLY within one ink_seg. --inspect-log replays
            the InkBuffer over the rows to prove the log reproduces it.
  timing  : an ink point becomes visible at its measurement time
            t_meas - monotonic_t0 (meta.timebase; for older logs estimated as
            min(t_meas - t)), not at the plan time or the writing progress tau.
  tip     : tip_act_M of every row -> W (meta.frame) for calibration clicks and
            the preview crosshair.

Coordinates
-----------
  W   writing world frame of the trial (meta.frame / plan_p_MW, plan_q_MW)
  uv  writing-plane coordinates  u = (p_W - o).u_hat, v = (p_W - o).v_hat
      with the logged plane basis (not W's X/Z axes)
  px  source-image pixels (OpenCV convention: integer = pixel centre)

Sync convention:  robot_time = video_time + time_offset_s (+ time_offset_adjust_s).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

_DEPLOY_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_DEPLOY_DIR, ".."))
for _p in (_PROJECT_ROOT, _DEPLOY_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Log/frame helpers of the deployment script. Importing it does not touch
# hardware (its SDK imports are lazy); see --selftest "no SDK imported".
import b2wz1_wbc_uan_writing as wr  # noqa: E402

DEFAULT_CONFIG = os.path.join(_DEPLOY_DIR, "configs", "writing_video_overlay.yaml")
EVENT_NAMES = ["log_start", "rl_start", "armed", "approach", "write_start", "first_ink", "last_ink",
               "write_end", "done", "hold", "log_end"]


def sha256_short(path, n=12):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return str(o)


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_jsonable)


# =============================================================================
# O1. Trial log -> timeline, desired strokes, timestamped actual ink
# =============================================================================

class TrialLog:
    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        log = wr.load_log(path)
        self.meta, self.events_raw, self.plan = log["meta"], log["events"], log["plan"]
        n = len(log["rows"]["t"])
        self.rows = {k: log["rows"].get(k, np.full((n, d), np.nan) if d > 1 else np.full(n, np.nan))
                     for k, d in wr.LOG_VECTOR_FIELDS.items()}
        self.n = n
        self.synthetic = bool(self.meta.get("synthetic", False))
        self.source = str(self.meta.get("source", "unknown"))
        self.text = self.meta.get("text")
        self.sha = sha256_short(path)
        fr = self.meta.get("frame")
        if fr:
            self.frame = wr.WritingWorldFrame.from_dict(fr)
        elif self.plan is not None:
            self.frame = wr.WritingWorldFrame.from_dict(dict(p_MW=self.plan["p_MW"], q_MW=self.plan["q_MW"],
                                                             yaw0=float(self.plan["yaw0"]),
                                                             ground_z=float(self.plan["ground_z"])))
        else:
            self.frame = None
        # ---- timebase: robot_time = t_meas - monotonic_t0 ----
        t, tm = self.rows["t"], self.rows["t_meas"]
        tb = self.meta.get("timebase") or {}
        if tb.get("monotonic_t0") is not None:
            self.mono0, self.timebase_source = float(tb["monotonic_t0"]), "meta.timebase.monotonic_t0"
        else:
            d = tm - t
            d = d[np.isfinite(d)]
            self.mono0 = float(np.min(d)) if len(d) else 0.0
            self.timebase_source = "estimated min(t_meas - t) (log has no meta.timebase)"
        self.wall_t0 = tb.get("wall_t0")
        self.t_robot = tm - self.mono0           # physical trial time of every row
        self.lag = self.t_robot - t              # measurement time - nominal loop time
        self._events()
        self._desired()
        self._ink()
        self._tip_track()

    # ---- events in robot time ------------------------------------------------------
    def loop_to_robot(self, t_loop):
        ok = np.isfinite(self.t_robot)
        return float(np.interp(t_loop, self.rows["t"][ok], self.t_robot[ok]))

    def _events(self):
        tr, ph = self.t_robot, self.rows["phase"]
        ev = dict(log_start=float(np.nanmin(tr)), log_end=float(np.nanmax(tr)))
        armed = rl = None
        for te, msg in self.events_raw:
            if msg.startswith("ARMED"):
                armed = te                          # the last arming defines the logged frame/plan
            elif msg.startswith("RL started"):
                rl = te
        if armed is None and self.meta.get("frame") and self.meta["frame"].get("t_init") is not None:
            ti = self.meta["frame"]["t_init"]
            armed = ti if ti is not None and math.isfinite(float(ti)) else None
        if rl is not None:
            ev["rl_start"] = self.loop_to_robot(rl)
        if armed is not None:
            ev["armed"] = self.loop_to_robot(armed)
        t_after = ev.get("armed", -np.inf)
        for name, code in (("approach", wr.PHASE_APPROACH), ("write_start", wr.PHASE_WRITE),
                           ("write_end", wr.PHASE_COMPLETE), ("done", wr.PHASE_DONE), ("hold", wr.PHASE_HOLD)):
            idx = np.flatnonzero((ph == code) & (tr >= t_after - 1e-9))
            if len(idx):
                ev[name] = float(tr[idx[0]])
        self.ev = ev

    def event(self, name, fallbacks=()):
        for n in (name,) + tuple(fallbacks):
            if n in self.ev:
                return self.ev[n], n
        return None, None

    # ---- desired ----------------------------------------------------------------------
    def _desired(self):
        self.desired_W: List[np.ndarray] = []
        self.plane = None
        if self.plan is None:
            return
        pts, idx = np.asarray(self.plan["strokes_W"], float), np.asarray(self.plan["stroke_index"]).astype(int)
        self.desired_W = [pts[idx == k] for k in np.unique(idx)]
        self.plane = dict(origin=np.asarray(self.plan["plane_origin_W"], float),
                          u=np.asarray(self.plan["plane_u_W"], float), v=np.asarray(self.plan["plane_v_W"], float),
                          n=np.asarray(self.plan["plane_n_writer_W"], float))

    def plane_uv(self, p_W):
        d = np.atleast_2d(p_W) - self.plane["origin"]
        return np.column_stack([d @ self.plane["u"], d @ self.plane["v"]])

    def plane_depth(self, p_W):
        return (np.atleast_2d(p_W) - self.plane["origin"]) @ self.plane["n"]

    # ---- actual ink (InkBuffer decisions as logged) ------------------------------------
    def _ink(self):
        r = self.rows
        m = (r["ink_added"] > 0.5) & np.all(np.isfinite(r["tip_act_W"]), axis=1)
        self.ink_rows = np.flatnonzero(m)
        self.ink_t = self.t_robot[m]
        self.ink_W = r["tip_act_W"][m].copy()
        self.ink_seg = r["ink_seg"][m].astype(int)
        self.ink_stroke = r["stroke_id"][m].astype(int)
        if len(self.ink_t):
            self.ev["first_ink"] = float(self.ink_t[0])
            self.ev["last_ink"] = float(self.ink_t[-1])

    def ink_strokes_W(self):
        return [self.ink_W[self.ink_seg == s] for s in np.unique(self.ink_seg)]

    def replay_inkbuffer(self):
        """Re-run wr.InkBuffer over the rows with the logged validity conditions of
        _finalize(); returns (decisions identical, seg ids identical, n points)."""
        vis = (self.meta.get("config") or {}).get("visualizer") or {}
        ib = wr.InkBuffer(vis.get("ink_min_spacing", 0.004), vis.get("ink_max_step_m", 0.05))
        r = self.rows
        ok_sync = np.isin(np.nan_to_num(r["sync_status"], nan=-1), [wr.SYNC_CODE["OK"], wr.SYNC_CODE["HOLD"]])
        added, segs = np.zeros(self.n, bool), np.full(self.n, -1)
        for i in range(self.n):
            ok = (ok_sync[i] and np.all(np.isfinite(r["z1_q"][i])) and np.all(np.isfinite(r["tip_act_W"][i]))
                  and int(r["phase"][i]) == wr.PHASE_WRITE and r["pen_down"][i] > 0.5)
            s = ib.update(ok, r["tip_act_W"][i] if ok else None, int(r["stroke_id"][i]))
            if s is not None:
                added[i], segs[i] = True, s
        logged = r["ink_added"] > 0.5
        same_dec = bool(np.array_equal(added, logged))
        same_seg = same_dec and bool(np.array_equal(segs[added], r["ink_seg"][logged].astype(int)))
        return same_dec, same_seg, int(added.sum())

    # ---- measured tip of every row (calibration / preview crosshair) -------------------
    def _tip_track(self):
        tM = self.rows["tip_act_M"]
        ok = np.all(np.isfinite(tM), axis=1) & np.isfinite(self.t_robot)
        self.tip_t = self.t_robot[ok]
        self.tip_W = self.frame.point_W(tM[ok]) if (self.frame is not None and ok.any()) else np.zeros((0, 3))
        self.tip_M = tM[ok]

    def tip_at(self, rt, max_gap=0.1):
        """Measured tip in W at robot time rt: interpolation between two bracketing
        valid rows (gap <= max_gap) or the nearest row within max_gap/2. Else None."""
        t = self.tip_t
        if len(t) == 0:
            return None
        i = int(np.searchsorted(t, rt))
        if 0 < i < len(t) and t[i] - t[i - 1] <= max_gap:
            a = (rt - t[i - 1]) / max(t[i] - t[i - 1], 1e-12)
            return (1 - a) * self.tip_W[i - 1] + a * self.tip_W[i]
        j = int(np.argmin(np.abs(t - rt)))
        return self.tip_W[j].copy() if abs(t[j] - rt) <= 0.5 * max_gap else None

    def phase_at(self, rt):
        i = int(np.searchsorted(self.t_robot, rt, side="right")) - 1
        return wr.PHASE_NAMES[int(self.rows["phase"][i])] if i >= 0 and np.isfinite(self.rows["phase"][i]) else "-"


def inspect_log(path):
    L = TrialLog(path)
    print("=" * 82)
    print(f"TRIAL LOG {L.path}  (sha {L.sha})")
    print(f"  data      : {'SYNTHETIC (not a real-robot measurement)' if L.synthetic else 'recorded (meta.synthetic=False)'}")
    print(f"  source    : {L.source}")
    print(f"  text      : {L.text!r}   final phase: {L.meta.get('final_phase')}   fault: {L.meta.get('fault')}")
    print(f"  rows      : {L.n}   robot time [{L.ev['log_start']:.3f}, {L.ev['log_end']:.3f}] s "
          f"(duration {L.ev['log_end'] - L.ev['log_start']:.2f} s)")
    print(f"  timebase  : {L.timebase_source}   robot_time = t_meas - {L.mono0:.6f}")
    lag = L.lag[np.isfinite(L.lag)]
    dtm = np.diff(L.t_robot[np.isfinite(L.t_robot)])
    print(f"  timestamps: t_meas monotonic: {bool(np.all(dtm > 0))} | row period median {np.median(dtm) * 1e3:.2f} ms, "
          f"max {dtm.max() * 1e3:.1f} ms | t_meas - loop t: min {lag.min() * 1e3:.2f} / median "
          f"{np.median(lag) * 1e3:.2f} / max {lag.max() * 1e3:.2f} ms")
    if L.wall_t0:
        print(f"  wall clock: RL loop started {datetime.datetime.fromtimestamp(L.wall_t0).isoformat()} "
              "(coarse cross-check against the camera file's creation time only)")
    print("  events (robot time, s):")
    for k in EVENT_NAMES:
        if k in L.ev:
            print(f"     {k:12s} {L.ev[k]:9.3f}")
    for te, msg in L.events_raw:
        print(f"     [loop {te:8.2f}] {msg}")
    print(f"  frame W   : {'p_MW=' + str(np.round(L.frame.p_MW, 4).tolist()) + ' yaw0=' + f'{np.degrees(L.frame.yaw0):+.2f} deg' if L.frame else 'NONE (never armed)'}")
    if L.plan is not None:
        tot = sum(float(np.sum(np.linalg.norm(np.diff(s, axis=0), axis=1))) for s in L.desired_W)
        uv = L.plane_uv(np.vstack(L.desired_W))
        print(f"  desired   : {len(L.desired_W)} pen-down strokes, {tot:.2f} m, plane u [{uv[:, 0].min():.3f}, "
              f"{uv[:, 0].max():.3f}] v [{uv[:, 1].min():.3f}, {uv[:, 1].max():.3f}] m, "
              f"plan duration {float(L.plan['duration']):.1f} s")
    else:
        print("  desired   : NO plan_* arrays in this log")
    n_seg = len(np.unique(L.ink_seg))
    print(f"  actual ink: {len(L.ink_t)} points in {n_seg} segments", end="")
    if len(L.ink_t):
        lens = [float(np.sum(np.linalg.norm(np.diff(s, axis=0), axis=1))) for s in L.ink_strokes_W()]
        dt = np.diff(L.ink_t)
        print(f", {sum(lens):.2f} m, robot t [{L.ink_t[0]:.2f}, {L.ink_t[-1]:.2f}] s, sample gaps median "
              f"{np.median(dt) * 1e3:.0f} ms / max {dt.max():.2f} s")
        if L.plane is not None:
            dep = L.plane_depth(L.ink_W)
            print(f"              off-plane depth (along n_writer): mean {dep.mean() * 100:+.1f} cm, "
                  f"std {dep.std() * 100:.1f} cm, range [{dep.min() * 100:+.1f}, {dep.max() * 100:+.1f}] cm")
        print(f"              time-ordered: {bool(np.all(dt >= 0))}, segment ids non-decreasing: "
              f"{bool(np.all(np.diff(L.ink_seg) >= 0))}")
    else:
        print()
    if L.frame is not None and len(L.ink_t):
        e = float(np.abs(L.frame.point_W(L.rows['tip_act_M'][L.ink_rows]) - L.ink_W).max())
        print(f"  check     : tip_act_W == frame.point_W(tip_act_M) on ink rows: max {e:.1e} m")
    same_dec, same_seg, n_rep = L.replay_inkbuffer()
    print(f"  check     : InkBuffer replay over rows reproduces ink_added: {same_dec}, ink_seg: {same_seg} "
          f"({n_rep} points)")
    print(f"  tip track : {len(L.tip_t)} rows with a measured tip (tip_act_M)")
    print("=" * 82)
    return L


# =============================================================================
# O2. Camera video: per-frame presentation timestamps
# =============================================================================

def ffprobe_json(path, args):
    exe = shutil.which("ffprobe")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "-v", "error", "-of", "json"] + args + [path], capture_output=True, text=True,
                             timeout=600)
        return json.loads(out.stdout) if out.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def _rate(s):
    try:
        a, b = str(s).split("/")
        return float(a) / float(b) if float(b) else float("nan")
    except Exception:  # noqa: BLE001
        return float("nan")


class VideoSource:
    """Frame timestamps from the container (ffprobe packet pts, sorted), so variable
    frame rate recordings are handled; video_time of frame 0 is 0.0."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        if not os.path.isfile(self.path):
            raise FileNotFoundError(self.path)
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV cannot open {self.path}")
        ok, fr = cap.read()
        if not ok:
            raise RuntimeError(f"cannot decode a frame of {self.path}")
        self.height, self.width = fr.shape[:2]
        fps_cv = cap.get(cv2.CAP_PROP_FPS)
        n_cv = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        info = ffprobe_json(self.path, ["-select_streams", "v:0", "-show_entries",
                                        "stream=avg_frame_rate,r_frame_rate,nb_frames,codec_name:format_tags=creation_time"])
        st = (info or {}).get("streams", [{}])[0] if info else {}
        self.creation_time = ((info or {}).get("format", {}).get("tags", {}) or {}).get("creation_time")
        self.codec = st.get("codec_name")
        pk = ffprobe_json(self.path, ["-select_streams", "v:0", "-show_entries", "packet=pts_time"])
        pts = []
        for p in (pk or {}).get("packets", []):
            try:
                pts.append(float(p["pts_time"]))
            except (KeyError, ValueError, TypeError):
                pass
        if len(pts) >= 2:
            pts = np.sort(np.asarray(pts))
            self.timestamps = pts - pts[0]
            self.timestamp_source = "container pts (ffprobe)"
        else:
            fps = fps_cv if fps_cv > 0 else 30.0
            self.timestamps = np.arange(max(n_cv, 1)) / fps
            self.timestamp_source = f"constant frame rate assumed ({fps:.3f} fps, no ffprobe pts)"
        self.n = len(self.timestamps)
        d = np.diff(self.timestamps)
        avg = _rate(st.get("avg_frame_rate"))
        self.fps = avg if math.isfinite(avg) and avg > 0 else (1.0 / np.median(d) if len(d) else fps_cv)
        self.vfr = bool(len(d) > 2 and np.std(d) > 0.01 * np.mean(d))
        self.duration = float(self.timestamps[-1] + (np.median(d) if len(d) else 0.0))

    def index_at(self, vt):
        """Frame on screen at video time vt (last frame with timestamp <= vt)."""
        return int(np.clip(np.searchsorted(self.timestamps, vt + 1e-6, side="right") - 1, 0, self.n - 1))

    def describe(self):
        return (f"{self.path}: {self.width}x{self.height}, {self.n} frames, {self.duration:.2f} s, "
                f"{self.fps:.3f} fps avg{' (VARIABLE frame rate)' if self.vfr else ''}, codec {self.codec}, "
                f"timestamps from {self.timestamp_source}")


class FrameReader:
    """Sequential decoder with frame-accurate positioning (grab() to skip, no seek)."""

    def __init__(self, src: VideoSource):
        self.src = src
        self._open()

    def _open(self):
        self.cap = cv2.VideoCapture(self.src.path)
        self.idx = -1
        self.frame = None

    def get(self, i):
        if i == self.idx and self.frame is not None:
            return self.frame
        if i < self.idx:
            self.cap.release()
            self._open()
        while self.idx < i - 1:
            if not self.cap.grab():
                return None
            self.idx += 1
        ok, fr = self.cap.read()
        if not ok:
            return None
        self.idx, self.frame = i, fr
        return fr

    def close(self):
        self.cap.release()


# =============================================================================
# O3. Time synchronisation
# =============================================================================

def resolve_sync(cfg, args, L: TrialLog, align_json: Optional[dict]):
    """robot_time = video_time + offset;  offset = base + adjust."""
    s = cfg.get("sync", {})
    anchors = list(s.get("anchors") or [])
    if args is not None and getattr(args, "sync_event", None) is not None:
        anchors = [dict(event=args.sync_event, video_time_s=float(args.sync_video_time))]
    base, source, spread = None, None, None
    if args is not None and getattr(args, "time_offset", None) is not None:
        base, source = float(args.time_offset), "CLI --time-offset"
    elif s.get("time_offset_s") is not None:
        base, source = float(s["time_offset_s"]), "config sync.time_offset_s"
    elif anchors:
        offs = []
        for a in anchors:
            te = L.ev.get(a["event"])
            if te is None:
                raise KeyError(f"sync anchor event {a['event']!r} not in log; available {sorted(L.ev)}")
            offs.append(te - float(a["video_time_s"]))
        base = float(np.mean(offs))
        spread = float(np.ptp(offs)) if len(offs) > 1 else None
        source = "event anchors " + ", ".join(f"{a['event']}@{float(a['video_time_s']):.3f}s" for a in anchors)
    elif align_json and align_json.get("sync", {}).get("time_offset_s") is not None:
        base, source = float(align_json["sync"]["time_offset_s"]), "alignment file"
        anchors = align_json["sync"].get("anchors", [])
    adjust = float(s.get("time_offset_adjust_s", 0.0) or 0.0)
    if args is not None and getattr(args, "time_offset_adjust", None) is not None:
        adjust = float(args.time_offset_adjust)
    return dict(convention="robot_time = video_time + time_offset_s + time_offset_adjust_s",
                time_offset_s=base, time_offset_adjust_s=adjust,
                offset=None if base is None else base + adjust, source=source, anchors=anchors,
                anchor_spread_s=spread, timebase_source=L.timebase_source)


# =============================================================================
# O4. Spatial alignment
# =============================================================================

class Alignment:
    """Maps W points to source-image pixels; then an optional output transform
    (crop/resize) is applied. Invalid projections are NaN."""

    def __init__(self, mode, params, plane=None, intrinsics=None, image_size=None):
        self.mode = mode
        self.params = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
        self.plane = plane
        self.intr = None
        if intrinsics:
            self.intr = dict(K=np.asarray(intrinsics["K"], float).reshape(3, 3),
                             dist=np.asarray(intrinsics.get("dist", [0, 0, 0, 0, 0]), float).reshape(-1))
        self.image_size = None if image_size is None else (int(image_size[0]), int(image_size[1]))
        self.post = np.eye(3)

    def set_output_transform(self, M3):
        self.post = np.asarray(M3, float)

    def _uv(self, p_W):
        d = np.atleast_2d(p_W) - self.plane["origin"]
        return np.column_stack([d @ self.plane["u"], d @ self.plane["v"]])

    def project_src(self, p_W):
        p_W = np.atleast_2d(np.asarray(p_W, float))
        if self.mode == "pnp":
            K, dist = self.intr["K"], self.intr["dist"]
            R, _ = cv2.Rodrigues(self.params["rvec"])
            z = p_W @ R[2] + self.params["tvec"].reshape(3)[2]
            q, _ = cv2.projectPoints(p_W.reshape(-1, 1, 3), self.params["rvec"], self.params["tvec"], K, dist)
            q = q.reshape(-1, 2)
            q[z <= 1e-6] = np.nan
            return q
        uv = self._uv(p_W)
        if self.mode == "affine":
            q = uv @ self.params["A"][:, :2].T + self.params["A"][:, 2]
        elif self.mode == "homography":
            h = np.column_stack([uv, np.ones(len(uv))]) @ self.params["H"].T
            q = h[:, :2] / h[:, 2:3]
            q[h[:, 2] <= 1e-9] = np.nan
        else:
            raise ValueError(self.mode)
        return distort_pixels(q, self.intr) if self.intr else q

    def project(self, p_W):
        q = self.project_src(p_W)
        return q @ self.post[:2, :2].T + self.post[:2, 2]


def undistort_pixels(px, intr):
    px = np.asarray(px, float).reshape(-1, 1, 2)
    return cv2.undistortPoints(px, intr["K"], intr["dist"], P=intr["K"]).reshape(-1, 2)


def distort_pixels(px, intr):
    K = intr["K"]
    px = np.asarray(px, float).reshape(-1, 2)
    good = np.all(np.isfinite(px), axis=1)
    out = np.full_like(px, np.nan)
    if good.any():
        n = (np.column_stack([px[good], np.ones(good.sum())]) @ np.linalg.inv(K).T)
        q, _ = cv2.projectPoints(n.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, intr["dist"])
        out[good] = q.reshape(-1, 2)
    return out


def _spread_ok(uv, min_ratio=2e-3):
    c = uv - uv.mean(0)
    s = np.linalg.svd(c, compute_uv=False)
    return len(s) == 2 and s[0] > 1e-9 and s[1] / s[0] > min_ratio


def fit_alignment(mode, p_W, px, plane, intrinsics=None, image_size=None):
    """Least-squares fit from correspondences: W tip positions <-> pixels."""
    p_W, px = np.asarray(p_W, float).reshape(-1, 3), np.asarray(px, float).reshape(-1, 2)
    n = len(p_W)
    tmp = Alignment(mode, {}, plane, intrinsics, image_size)
    target = undistort_pixels(px, tmp.intr) if (tmp.intr is not None and mode != "pnp") else px
    if mode == "affine":
        if n < 3:
            raise ValueError("affine alignment needs >= 3 correspondences")
        uv = tmp._uv(p_W)
        if not _spread_ok(uv):
            raise ValueError("affine alignment: correspondences are (nearly) collinear on the writing plane")
        X = np.column_stack([uv, np.ones(n)])
        sol, *_ = np.linalg.lstsq(X, target, rcond=None)
        params = dict(A=sol.T)
    elif mode == "homography":
        if n < 4:
            raise ValueError("homography alignment needs >= 4 correspondences")
        uv = tmp._uv(p_W)
        if not _spread_ok(uv, 1e-2):
            raise ValueError("homography alignment: correspondences are (nearly) collinear on the writing plane")
        H, _ = cv2.findHomography(uv.reshape(-1, 1, 2), target.reshape(-1, 1, 2), 0)
        if H is None:
            raise ValueError("homography fit failed (degenerate correspondences)")
        w = np.column_stack([uv, np.ones(n)]) @ H[2]
        if np.mean(w) < 0:
            H = -H
        params = dict(H=H / np.linalg.norm(H))
    elif mode == "pnp":
        if tmp.intr is None:
            raise ValueError("pnp alignment needs alignment.intrinsics (K, dist)")
        if n < 4:
            raise ValueError("pnp alignment needs >= 4 correspondences")
        ok, rvec, tvec = cv2.solvePnP(p_W.reshape(-1, 1, 3), px.reshape(-1, 1, 2), tmp.intr["K"], tmp.intr["dist"],
                                      flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            raise ValueError("solvePnP failed")
        rvec, tvec = cv2.solvePnPRefineLM(p_W.reshape(-1, 1, 3), px.reshape(-1, 1, 2), tmp.intr["K"],
                                          tmp.intr["dist"], rvec, tvec)
        params = dict(rvec=rvec.reshape(3), tvec=tvec.reshape(3))
    else:
        raise ValueError(f"unknown alignment mode {mode!r}")
    al = Alignment(mode, params, plane, intrinsics, image_size)
    res = np.linalg.norm(al.project_src(p_W) - px, axis=1)
    return al, res


def correspondences_arrays(corr, L: TrialLog):
    p_W = np.array([c["p_W"] for c in corr], float).reshape(-1, 3)
    px = np.array([c["pixel"] for c in corr], float).reshape(-1, 2)
    return p_W, px


def resolve_correspondence(c, L: TrialLog, offset, max_gap):
    """Attach the measured tip (W and M) at robot time video_time + offset."""
    rt = float(c["video_time_s"]) + float(offset)
    p = L.tip_at(rt, max_gap)
    if p is None:
        return None
    out = dict(c)
    out.update(robot_time_s=rt, p_W=p.tolist(), p_M=L.frame.point_M(p)[0].tolist(),
               uv=L.plane_uv(p)[0].tolist() if L.plane is not None else None, source="tip_act_M -> W (measured)")
    return out


def alignment_summary(mode, corr, L, intrinsics, image_size):
    p_W, px = correspondences_arrays(corr, L)
    al, res = fit_alignment(mode, p_W, px, L.plane, intrinsics, image_size)
    alt = {}
    for m in ("affine", "homography", "pnp"):
        try:
            _, r = fit_alignment(m, p_W, px, L.plane, intrinsics, image_size)
            alt[m] = dict(rms_px=float(np.sqrt(np.mean(r ** 2))), max_px=float(r.max()))
        except ValueError:
            pass
    return al, res, alt


def save_alignment(path, al: Alignment, res, alt, corr, L: TrialLog, video: VideoSource, sync, intrinsics):
    obj = dict(
        version=1, created=datetime.datetime.now().isoformat(), tool="deploy/render_writing_overlay.py",
        mode=al.mode, params={k: v.tolist() for k, v in al.params.items()},
        intrinsics=intrinsics, image_size=[video.width, video.height], video=video.path,
        video_timestamps=video.timestamp_source,
        trial_log=L.path, trial_log_sha=L.sha, trial_log_synthetic=L.synthetic,
        coordinate_source="writing_plane (u, v) of the logged plane" if al.mode != "pnp" else "W (3-D)",
        trajectory_frame=L.frame.as_dict(),
        plane={k: v.tolist() for k, v in L.plane.items()} if L.plane else None,
        correspondences=corr,
        residual_px=dict(rms=float(np.sqrt(np.mean(res ** 2))), max=float(res.max()),
                         per_point=[float(r) for r in res]),
        alternative_models=alt,
        # time_offset_s is the base offset reused by later runs; the adjust active while
        # calibrating is recorded separately so it is never applied twice.
        sync=dict(convention=sync["convention"], time_offset_s=sync["offset"] - sync.get("adjust", 0.0),
                  time_offset_adjust_s_at_calibration=sync.get("adjust", 0.0), effective_offset_s=sync["offset"],
                  source=sync["source"], anchors=sync["anchors"], timebase_source=L.timebase_source),
    )
    write_json(path, obj)
    return obj


def load_alignment(path, L: TrialLog, cfg, sync):
    """Load camera_alignment.json; refit when it belongs to another trial (fixed
    camera: MoCap-frame points re-expressed in this trial's W) or when the
    effective time offset moved (clicks re-matched to the measured tip)."""
    with open(path) as f:
        A = json.load(f)
    acfg = cfg["alignment"]
    intr = A.get("intrinsics")
    same_log = A.get("trial_log_sha") == L.sha
    fr = A.get("trajectory_frame") or {}
    frame_diff = (float(np.linalg.norm(np.asarray(fr["p_MW"]) - L.frame.p_MW))
                  + abs(abs(float(np.asarray(fr["q_MW"]) @ L.frame.q_MW)) - 1.0)) if fr else np.inf
    corr = A.get("correspondences", [])
    note = "as saved"
    if not same_log or frame_diff > float(acfg.get("max_frame_mismatch_m", 0.001)):
        if not same_log:
            print("[align][WARN] alignment was made on another trial log; assuming the SAME FIXED CAMERA and "
                  "re-fitting from its MoCap-frame tip points. Recalibrate if the camera moved.")
        corr = [dict(c, p_W=L.frame.point_W(np.asarray(c["p_M"]))[0].tolist()) for c in corr]
        note = "re-fitted (other trial, MoCap-frame points)"
    elif sync.get("offset") is not None and _saved_offset(A) is not None and abs(sync["offset"] - _saved_offset(A)) > 1e-6:
        new = [resolve_correspondence(c, L, sync["offset"], float(acfg.get("tip_lookup_max_gap_s", 0.1))) for c in corr]
        if all(c is not None for c in new):
            corr = new
            note = f"re-fitted (clicks re-matched with offset {sync['offset']:+.3f} s)"
        else:
            print("[align][WARN] some clicks have no measured tip at the new offset; keeping the saved fit.")
    if note == "as saved":
        al = Alignment(A["mode"], A["params"], L.plane, intr, A.get("image_size"))
        res = np.asarray(A.get("residual_px", {}).get("per_point", []), float)
    else:
        al, res, _ = alignment_summary(A["mode"], corr, L, intr, A.get("image_size"))
    return al, res, A, note


def _saved_offset(A):
    s = A.get("sync", {})
    v = s.get("effective_offset_s", s.get("time_offset_s"))
    return None if v is None else float(v)


def output_transform(src_wh, align_wh, crop, out_h):
    """3x3 pixel transform: alignment image -> (resize to source) -> crop -> output scale."""
    M = np.eye(3)
    if align_wh is not None and tuple(align_wh) != tuple(src_wh):
        sx, sy = src_wh[0] / align_wh[0], src_wh[1] / align_wh[1]
        if abs(sx - sy) > 0.01 * sx:
            raise ValueError(f"alignment image size {align_wh} vs video {src_wh}: aspect ratio differs, recalibrate")
        print(f"[align][WARN] alignment made at {align_wh}, video is {src_wh}: rescaling pixel mapping by {sx:.4f}")
        M = np.diag([sx, sy, 1.0]) @ M
    x0, y0, w, h = (0, 0, src_wh[0], src_wh[1]) if crop is None else [int(v) for v in crop]
    M = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float) @ M
    s = 1.0 if out_h is None else float(out_h) / h
    out_wh = (int(round(w * s)) // 2 * 2, int(round(h * s)) // 2 * 2)
    M = np.diag([out_wh[0] / w, out_wh[1] / h, 1.0]) @ M
    return M, (x0, y0, w, h), out_wh


# =============================================================================
# O5. Rendering: static desired guide + progressive measured ink
# =============================================================================

SHIFT = 4
_SC = float(1 << SHIFT)


def _P(p):
    return int(round(p[0] * _SC)), int(round(p[1] * _SC))


def _rgb2bgr01(c):
    c = np.asarray(c, float) / 255.0
    return np.array([c[2], c[1], c[0]], np.float32)


class BBox:
    def __init__(self):
        self.x0 = self.y0 = 10 ** 9
        self.x1 = self.y1 = -10 ** 9

    def add(self, p, r):
        self.x0, self.y0 = min(self.x0, int(p[0] - r)), min(self.y0, int(p[1] - r))
        self.x1, self.y1 = max(self.x1, int(p[0] + r) + 1), max(self.y1, int(p[1] + r) + 1)

    @property
    def empty(self):
        return self.x1 < self.x0


class ProgressiveInkRenderer:
    """Measured ink, revealed in recorded order at the recorded measurement times.

    Samples (t_i, pixel_i, seg_i) are time-sorted. At robot time t, every sample
    with t_i <= t is drawn; sample i is joined to i-1 only if both are valid and
    share the ink segment (InkBuffer decision). Within one segment the growing
    tip may be interpolated toward the next sample (t_{i+1} - t_i <= max_gap),
    never across segments or invalid samples. The coverage only ever grows, so
    it is drawn incrementally; the two glow buffers are Gaussian blurs of the
    coverage, updated exactly inside the changed region only.
    """

    def __init__(self, t, pix, seg, size_wh, width_px, sigmas, max_gap):
        self.t = np.asarray(t, float)
        self.pix = np.asarray(pix, float).reshape(-1, 2)
        self.seg = np.asarray(seg, int)
        self.W, self.H = size_wh
        self.width = max(1, int(round(width_px)))
        self.sigmas = [float(s) for s in sigmas if s and s > 0]
        self.max_gap = float(max_gap)
        valid = np.all(np.isfinite(self.pix), axis=1)
        self.valid = valid
        self.link = np.zeros(len(self.t), bool)
        if len(self.t) > 1:
            self.link[1:] = valid[1:] & valid[:-1] & (self.seg[1:] == self.seg[:-1])
        self.reset()

    def reset(self):
        self.cov = np.zeros((self.H, self.W), np.uint8)
        self.blur = {s: np.zeros((self.H, self.W), np.float32) for s in self.sigmas}
        self.n = 0
        self.t_last = -np.inf
        self.head = None
        self.n_visible = 0

    def _line(self, a, b, bb):
        cv2.line(self.cov, _P(a), _P(b), 255, self.width, cv2.LINE_AA, SHIFT)
        r = self.width + 2
        bb.add(a, r)
        bb.add(b, r)

    def _dot(self, a, bb):
        cv2.circle(self.cov, _P(a), int(round(0.5 * self.width * _SC)), 255, -1, cv2.LINE_AA, SHIFT)
        bb.add(a, self.width + 2)

    def advance(self, t):
        if t < self.t_last:
            self.reset()
        self.t_last = t
        bb = BBox()
        n_new = int(np.searchsorted(self.t, t, side="right"))
        for i in range(self.n, n_new):
            if not self.valid[i]:
                continue
            if self.link[i]:
                self._line(self.pix[i - 1], self.pix[i], bb)
            else:
                self._dot(self.pix[i], bb)
        self.n = n_new
        self.n_visible = n_new
        self.head = None
        if 0 < self.n < len(self.t) and self.link[self.n]:        # pen down, inside a segment
            i0, i1 = self.n - 1, self.n
            dt = self.t[i1] - self.t[i0]
            if dt <= self.max_gap:
                a = float(np.clip((t - self.t[i0]) / max(dt, 1e-9), 0.0, 1.0))
                p = self.pix[i0] + a * (self.pix[i1] - self.pix[i0])
                self._line(self.pix[i0], p, bb)
                self.head = p
            else:
                self.head = self.pix[i0].copy()
        if not bb.empty:
            self._update_blur(bb)
        return bb

    def _update_blur(self, bb):
        cov = None
        for s, buf in self.blur.items():
            r = int(math.ceil(3.0 * s))
            k = 2 * r + 1
            ox0, oy0 = max(0, bb.x0 - r), max(0, bb.y0 - r)
            ox1, oy1 = min(self.W, bb.x1 + r), min(self.H, bb.y1 + r)
            if ox1 <= ox0 or oy1 <= oy0:
                continue
            ix0, iy0 = max(0, ox0 - r), max(0, oy0 - r)
            ix1, iy1 = min(self.W, ox1 + r), min(self.H, oy1 + r)
            if cov is None:
                cov = self.cov
            src = cov[iy0:iy1, ix0:ix1].astype(np.float32) * (1.0 / 255.0)
            b = cv2.GaussianBlur(src, (k, k), s, borderType=cv2.BORDER_CONSTANT)
            buf[oy0:oy1, ox0:ox1] = b[oy0 - iy0:oy1 - iy0, ox0 - ix0:ox1 - ix0]

    def full_blur(self, s):
        r = int(math.ceil(3.0 * s))
        return cv2.GaussianBlur(self.cov.astype(np.float32) / 255.0, (2 * r + 1, 2 * r + 1), s,
                                borderType=cv2.BORDER_CONSTANT)


class OverlayRenderer:
    """Desired guide + three-layer neon ink, composited with the 'over' operator in
    premultiplied float; the same (C, A) gives the composite and the RGBA export."""

    def __init__(self, cfg, L: TrialLog, al: Alignment, out_wh, t_desired_on):
        self.cfg = cfg
        self.W, self.H = out_wh
        sc = self.H / 1080.0
        self.sc = sc
        d, a = cfg["desired"], cfg["actual"]
        self.d, self.a = d, a
        self.t_des_on = t_desired_on
        # ---- desired: drawn once ----
        self.des_mask = np.zeros((self.H, self.W), np.float32)
        self.des_pix = [al.project(s) for s in L.desired_W]
        if d.get("visible", True) and L.desired_W:
            m = np.zeros((self.H, self.W), np.uint8)
            wdes = max(1, int(round(float(d["line_width"]) * sc)))
            for q in self.des_pix:
                good = np.all(np.isfinite(q), axis=1)
                for k0, k1 in _runs(good):
                    pts = np.round(q[k0:k1] * _SC).astype(np.int32).reshape(-1, 1, 2)
                    if len(pts) >= 2:
                        cv2.polylines(m, [pts], False, 255, wdes, cv2.LINE_AA, SHIFT)
            self.des_mask = m.astype(np.float32) / 255.0
            # Sub-pixel guide width: thinner than one pixel is shown as reduced opacity.
            self.des_alpha = float(d["alpha"]) * min(1.0, float(d["line_width"]) * sc / wdes)
        else:
            self.des_alpha = 0.0
        self.des_color = _rgb2bgr01(d["color_rgb"])
        # ---- actual ----
        self.ink_pix = al.project(L.ink_W) if len(L.ink_W) else np.zeros((0, 2))
        self.width = float(a["line_width"]) * sc
        self.glow = bool(a.get("glow_enabled", True)) and float(a.get("glow_intensity", 0.0)) > 0
        self.s_in = float(a["glow_inner_sigma"]) * sc
        self.s_out = float(a["glow_outer_sigma"]) * sc
        sig = [self.s_in, self.s_out] if self.glow else []
        self.ink = ProgressiveInkRenderer(L.ink_t, self.ink_pix, L.ink_seg, (self.W, self.H), self.width, sig,
                                          float(a.get("interp_max_gap_s", 0.25)))
        wr_ = max(1, int(round(self.width)))
        # blurred straight line of width w has peak erf(w / (2 sqrt(2) sigma)); normalise to 1
        self.g_in = 1.0 / math.erf(wr_ / (2 * math.sqrt(2) * self.s_in)) if self.glow else 0.0
        self.g_out = 1.0 / math.erf(wr_ / (2 * math.sqrt(2) * self.s_out)) if self.glow else 0.0
        col = _rgb2bgr01(a["color_rgb"])
        self.c_core = (1 - float(a.get("core_whiten", 0.0))) * col + float(a.get("core_whiten", 0.0))
        self.c_in = col
        self.c_out = _rgb2bgr01(a.get("glow_outer_color_rgb", a["color_rgb"]))
        # ---- region that can ever hold overlay pixels ----
        pad = int(math.ceil(3 * max([self.s_out, self.s_in, float(a.get("tip_marker_glow_sigma", 0)) * sc, 1.0])
                            + self.width + 4))
        allp = [p for p in self.des_pix if len(p)] + ([self.ink_pix] if len(self.ink_pix) else [])
        allp = np.vstack(allp) if allp else np.zeros((0, 2))
        allp = allp[np.all(np.isfinite(allp), axis=1)]
        if len(allp):
            x0, y0 = np.floor(allp.min(0)).astype(int) - pad
            x1, y1 = np.ceil(allp.max(0)).astype(int) + pad
            self.roi = (max(0, x0), max(0, y0), min(self.W, x1), min(self.H, y1))
        else:
            self.roi = (0, 0, 0, 0)
        self.on_screen = self._fraction_on_screen(allp)

    def _fraction_on_screen(self, p):
        if len(p) == 0:
            return 0.0
        return float(np.mean((p[:, 0] >= 0) & (p[:, 0] < self.W) & (p[:, 1] >= 0) & (p[:, 1] < self.H)))

    def desired_fade(self, rt):
        if self.t_des_on is None:
            return 1.0
        f = float(self.d.get("fade_in_s", 0.0))
        if rt < self.t_des_on:
            return 0.0
        return 1.0 if f <= 0 else float(np.clip((rt - self.t_des_on) / f, 0.0, 1.0))

    def layers(self, rt):
        """(C premultiplied BGR float32, A float32) over the ROI at robot time rt."""
        x0, y0, x1, y1 = self.roi
        h, w = y1 - y0, x1 - x0
        C = np.zeros((h, w, 3), np.float32)
        A = np.zeros((h, w), np.float32)
        if h <= 0 or w <= 0:
            return C, A
        a = self.a
        stack = []
        fade = self.desired_fade(rt)
        if self.des_alpha > 0 and fade > 0:
            stack.append((self.des_color, self.des_mask[y0:y1, x0:x1] * (self.des_alpha * fade)))
        if a.get("visible", True):
            self.ink.advance(rt)
            if self.glow:
                gi = float(a["glow_intensity"])
                stack.append((self.c_out, np.minimum(self.ink.blur[self.s_out][y0:y1, x0:x1] * self.g_out, 1.0)
                              * (gi * float(a["glow_outer_opacity"]))))
                stack.append((self.c_in, np.minimum(self.ink.blur[self.s_in][y0:y1, x0:x1] * self.g_in, 1.0)
                              * (gi * float(a["glow_inner_opacity"]))))
            stack.append((self.c_core, self.ink.cov[y0:y1, x0:x1].astype(np.float32)
                          * (float(a.get("core_opacity", 1.0)) / 255.0)))
            if a.get("tip_marker", False) and self.ink.head is not None and np.all(np.isfinite(self.ink.head)):
                stack.append((self.c_core, self._head_mask(self.ink.head, x0, y0, w, h)))
        for col, al in stack:
            inv = 1.0 - al
            C *= inv[..., None]
            C += al[..., None] * col
            A *= inv
            A += al
        return C, A

    def _head_mask(self, p, x0, y0, w, h):
        a = self.a
        sc = self.sc
        r = float(a.get("tip_marker_radius", 5.0)) * sc
        sg = max(float(a.get("tip_marker_glow_sigma", 8.0)) * sc, 1e-3)
        R = int(math.ceil(r + 3 * sg))
        m = np.zeros((h, w), np.float32)
        cx, cy = p[0] - x0, p[1] - y0
        xa, xb = max(0, int(cx) - R), min(w, int(cx) + R + 1)
        ya, yb = max(0, int(cy) - R), min(h, int(cy) + R + 1)
        if xb <= xa or yb <= ya:
            return m
        yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        core = np.clip(r + 0.5 - d, 0.0, 1.0)
        glow = np.exp(-0.5 * (np.maximum(d - r, 0.0) / sg) ** 2) * 0.6
        m[ya:yb, xa:xb] = np.maximum(core, glow) * float(a.get("tip_marker_opacity", 0.9))
        return m

    def composite(self, bg, rt, want_rgba=False):
        out = bg.copy()
        x0, y0, x1, y1 = self.roi
        C, A = self.layers(rt)
        rgba = None
        if x1 > x0 and y1 > y0:
            roi = out[y0:y1, x0:x1].astype(np.float32)
            roi = C * 255.0 + roi * (1.0 - A)[..., None]
            out[y0:y1, x0:x1] = np.clip(roi + 0.5, 0, 255).astype(np.uint8)
        if want_rgba:
            rgba = np.zeros((self.H, self.W, 4), np.uint8)
            if x1 > x0 and y1 > y0:
                straight = np.where(A[..., None] > 1e-6, C / np.maximum(A, 1e-6)[..., None], 0.0)
                rgba[y0:y1, x0:x1, :3] = np.clip(straight * 255.0 + 0.5, 0, 255).astype(np.uint8)
                rgba[y0:y1, x0:x1, 3] = np.clip(A * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return out, rgba


def _runs(mask):
    """[start, stop) index ranges of consecutive True."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


# =============================================================================
# O6. Video output
# =============================================================================

class FFmpegWriter:
    def __init__(self, path, wh, fps, pix_in="bgr24", codec_args=None, audio=None):
        exe = shutil.which("ffmpeg")
        if exe is None:
            raise RuntimeError("ffmpeg not found")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", pix_in, "-s", f"{wh[0]}x{wh[1]}",
               "-r", f"{fps:.6f}", "-i", "-"]
        if audio:
            cmd += ["-ss", f"{audio[1]:.6f}", "-t", f"{audio[2]:.6f}", "-i", audio[0], "-map", "0:v", "-map", "1:a?",
                    "-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += list(codec_args or []) + [path]
        self.path = path
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, img):
        self.proc.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.path}")


def h264_args(cfg):
    o = cfg["output"]
    return ["-c:v", "libx264", "-preset", str(o.get("preset", "slow")), "-crf", str(o.get("crf", 17)),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart"]


PRORES_ALPHA_ARGS = ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-alpha_bits", "16",
                     "-vendor", "apl0"]


# =============================================================================
# O7. Session: config + log + video + sync + alignment
# =============================================================================

def load_config(path, style=None):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    style = style or cfg.get("style")
    if style:
        styles = cfg.get("styles", {})
        if style not in styles:
            raise KeyError(f"unknown style {style!r}; available {sorted(styles)}")
        for k, v in (styles[style] or {}).items():
            wr.set_dotted(cfg, k, v, where=f"style {style}: ")
        cfg["style"] = style
    return cfg


class Session:
    def __init__(self, args, need_alignment=True):
        self.args = args
        self.cfg = load_config(args.config, args.style)
        cfg = self.cfg
        log_path = args.log or cfg["input"].get("trial_log")
        vid_path = args.video or cfg["input"].get("video")
        if not log_path or not vid_path:
            raise SystemExit("--log and --video (or input.trial_log / input.video) are required")
        self.L = TrialLog(log_path)
        if self.L.frame is None or self.L.plane is None:
            raise SystemExit("the trial log has no writing world frame / plan (writing was never armed)")
        self.V = VideoSource(vid_path)
        stem = os.path.splitext(os.path.basename(self.V.path))[0]
        self.out_dir = os.path.abspath(args.out or cfg["output"].get("directory")
                                       or os.path.join(os.path.dirname(self.L.path), f"overlay_{stem}"))
        os.makedirs(self.out_dir, exist_ok=True)
        apath = args.alignment or cfg["input"].get("alignment")
        self.align_json = None
        if apath and os.path.isfile(apath):
            with open(apath) as f:
                self.align_json = json.load(f)
        self.align_path = apath
        self.sync = resolve_sync(cfg, args, self.L, self.align_json)
        self.al = self.res = None
        self.align_note = None
        if need_alignment:
            if not apath:
                raise SystemExit("--alignment <camera_alignment.json> is required (create it with --calibrate)")
            if self.sync["offset"] is None:
                raise SystemExit("no time offset: set --time-offset, sync.time_offset_s, an anchor, or calibrate")
            self.al, self.res, _, self.align_note = load_alignment(apath, self.L, cfg, self.sync)
        print(f"[video] {self.V.describe()}")
        print(f"[log]   {self.L.path} | {'SYNTHETIC' if self.L.synthetic else 'recorded'} | text {self.L.text!r} | "
              f"{len(self.L.ink_t)} ink points / {len(np.unique(self.L.ink_seg))} segments")
        if self.sync["offset"] is not None:
            print(f"[sync]  {self.sync['convention']} | offset {self.sync['offset']:+.4f} s "
                  f"(base {self.sync['time_offset_s']:+.4f} from {self.sync['source']}, adjust "
                  f"{self.sync['time_offset_adjust_s']:+.4f})"
                  + (f" | anchor spread {self.sync['anchor_spread_s'] * 1e3:.1f} ms" if self.sync["anchor_spread_s"]
                     is not None else ""))
        if self.al is not None:
            rms = float(np.sqrt(np.mean(self.res ** 2))) if len(self.res) else float("nan")
            print(f"[align] {self.al.mode} from {apath} ({self.align_note}), residual rms {rms:.2f} px")

    def offset(self):
        return float(self.sync["offset"])

    def to_video(self, rt):
        return rt - self.offset()

    def anchor_video_time(self, spec, fallbacks):
        if isinstance(spec, (int, float)):
            return float(spec), f"{float(spec):.3f} s"
        t, name = self.L.event(str(spec), fallbacks)
        if t is None:
            raise KeyError(f"clip anchor {spec!r} not found in the log (events {sorted(self.L.ev)})")
        return self.to_video(t), name

    def clip(self):
        c = self.cfg["clip"]
        v0, n0 = self.anchor_video_time(c.get("start", "armed"), ("approach", "first_ink", "log_start"))
        v0 += float(c.get("start_offset_s", 0.0))
        v1, n1 = self.anchor_video_time(c.get("end", "done"), ("write_end", "last_ink", "log_end"))
        v1 += float(c.get("final_hold_s", 0.0))
        v_end = self.V.timestamps[-1]
        if v0 < 0:
            print(f"[clip][WARN] clip start {v0:.2f} s is before the recording; starting at 0")
            v0 = 0.0
        frozen = 0.0
        if v1 > v_end:
            if c.get("freeze_final_frame", False):
                frozen = v1 - v_end
                print(f"[clip] recording ends {frozen:.2f} s before the clip end: last frame frozen (requested)")
            else:
                print(f"[clip][WARN] recording ends at {v_end:.2f} s, before the requested end {v1:.2f} s: "
                      "clip truncated (set clip.freeze_final_frame: true to hold the last frame instead)")
                v1 = v_end
        if v1 <= v0:
            raise SystemExit(f"empty clip: video [{v0:.2f}, {v1:.2f}] s; check the time offset")
        return v0, v1, n0, n1, frozen

    def desired_on_time(self):
        d = self.cfg["desired"]
        t_show, _ = self.L.event(str(d.get("show_from", "armed")), ("approach", "first_ink"))
        t_armed = self.L.ev.get("armed")
        if t_armed is not None:
            t_show = max(t_show, t_armed) if t_show is not None else t_armed
        return t_show

    def renderer_and_frames(self):
        vcfg = self.cfg["video"]
        M, crop, out_wh = output_transform((self.V.width, self.V.height), self.al.image_size, vcfg.get("crop"),
                                           vcfg.get("output_height"))
        self.al.set_output_transform(M)
        R = OverlayRenderer(self.cfg, self.L, self.al, out_wh, self.desired_on_time())
        if R.on_screen < 0.98:
            print(f"[render][WARN] only {R.on_screen * 100:.0f}% of the trajectory projects inside the frame")
        return R, crop, out_wh

    def prep_frame(self, fr, crop, out_wh):
        x0, y0, w, h = crop
        fr = fr[y0:y0 + h, x0:x0 + w]
        if (fr.shape[1], fr.shape[0]) != tuple(out_wh):
            fr = cv2.resize(fr, out_wh, interpolation=cv2.INTER_AREA if out_wh[1] < h else cv2.INTER_CUBIC)
        return fr


def _label(img, lines, org=(16, 30), scale=None):
    scale = scale or img.shape[0] / 1080.0 * 0.8
    y = org[1]
    for ln in lines:
        (tw, th), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.rectangle(img, (org[0] - 6, y - th - 6), (org[0] + tw + 6, y + 8), (0, 0, 0), -1)
        cv2.putText(img, ln, (org[0], y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
        y += int(th * 1.9)


def _crosshair(img, p, color=(0, 255, 255), r=14):
    if p is None or not np.all(np.isfinite(p)):
        return
    x, y = int(round(p[0])), int(round(p[1]))
    cv2.circle(img, (x, y), r, color, 2, cv2.LINE_AA)
    cv2.line(img, (x - 2 * r, y), (x - r // 2, y), color, 2, cv2.LINE_AA)
    cv2.line(img, (x + r // 2, y), (x + 2 * r, y), color, 2, cv2.LINE_AA)
    cv2.line(img, (x, y - 2 * r), (x, y - r // 2), color, 2, cv2.LINE_AA)
    cv2.line(img, (x, y + r // 2), (x, y + 2 * r), color, 2, cv2.LINE_AA)


def effective_params(S: Session, extra=None):
    al = S.al
    p = dict(created=datetime.datetime.now().isoformat(), tool="deploy/render_writing_overlay.py",
             video=S.V.path, video_info=dict(size=[S.V.width, S.V.height], frames=S.V.n, fps=S.V.fps, vfr=S.V.vfr,
                                             timestamps=S.V.timestamp_source),
             trial_log=S.L.path, trial_log_sha=S.L.sha, trial_log_synthetic=S.L.synthetic, trial_source=S.L.source,
             events_robot_time=S.L.ev, sync=S.sync,
             alignment=dict(file=S.align_path, mode=al.mode, note=S.align_note,
                            params={k: v.tolist() for k, v in al.params.items()},
                            output_transform=al.post.tolist(),
                            residual_px=dict(rms=float(np.sqrt(np.mean(S.res ** 2))) if len(S.res) else None,
                                             max=float(S.res.max()) if len(S.res) else None)),
             config=S.cfg)
    p.update(extra or {})
    return p


# =============================================================================
# O8. Preview and final render
# =============================================================================

def run_preview(S: Session, times=None):
    R, crop, out_wh = S.renderer_and_frames()
    L = S.L
    out = os.path.join(S.out_dir, S.cfg["output"].get("preview_dir", "preview"))
    os.makedirs(out, exist_ok=True)
    v0, v1, *_ = S.clip()
    if times:
        marks = [(f"t{rt:.2f}", float(rt)) for rt in times]
    else:
        f0, f1 = L.ev.get("first_ink"), L.ev.get("last_ink")
        if f0 is None:
            raise SystemExit("no ink in this log")
        t_on = S.desired_on_time() or f0
        before = max(f0 - 1.0, min(t_on + float(S.cfg["desired"].get("fade_in_s", 0.0)), f0 - 0.05))
        marks = [("before_writing", before)] + [(f"writing_{int(q * 100):02d}pct", f0 + q * (f1 - f0))
                                                for q in (0.25, 0.5, 0.75)] + [("completion", v1 + S.offset())]
    reader = FrameReader(S.V)
    tiles, saved = [], []
    for k, (name, rt) in enumerate(marks):
        vt = S.to_video(rt)
        if vt < 0 or vt > S.V.timestamps[-1] + 1e-6:
            print(f"[preview][WARN] {name}: video time {vt:.2f} s outside the recording, skipped")
            continue
        fi = S.V.index_at(vt)
        fr = reader.get(fi)
        if fr is None:
            continue
        fr = S.prep_frame(fr, crop, out_wh)
        img, _ = R.composite(fr, rt)
        tip = L.tip_at(rt, 0.1)
        if tip is not None:
            _crosshair(img, S.al.project(tip)[0])
        _label(img, [f"{name}: robot t={rt:.2f} s  video t={vt:.3f} s (frame {fi})  phase={L.phase_at(rt)}",
                     f"ink {R.ink.n_visible}/{len(L.ink_t)}  offset {S.offset():+.3f} s  "
                     f"[{'SYNTHETIC log' if L.synthetic else 'recorded log'}]",
                     "yellow ring = projected MEASURED tip; it should sit on the visible EE tip"])
        p = os.path.join(out, f"preview_{k}_{name}.png")
        cv2.imwrite(p, img)
        saved.append(p)
        tw = 640
        tiles.append(cv2.resize(img, (tw, int(round(img.shape[0] * tw / img.shape[1]))), interpolation=cv2.INTER_AREA))
    reader.close()
    if tiles:
        th, tw = tiles[0].shape[:2]
        cols = 3
        rows_ = int(math.ceil(len(tiles) / cols))
        sheet = np.zeros((rows_ * th, cols * tw, 3), np.uint8)
        for i, t in enumerate(tiles):
            sheet[(i // cols) * th:(i // cols + 1) * th, (i % cols) * tw:(i % cols + 1) * tw] = t
        sp = os.path.join(out, "preview_sheet.png")
        cv2.imwrite(sp, sheet)
        saved.append(sp)
    write_json(os.path.join(S.out_dir, S.cfg["output"]["render_params"]),
               effective_params(S, dict(preview=dict(marks=marks, files=saved))))
    for p in saved:
        print(f"[preview] {p}")
    return saved


def run_render(S: Session, alpha_frames=None, alpha_video=None, final_video=True):
    cfg = S.cfg
    o = cfg["output"]
    R, crop, out_wh = S.renderer_and_frames()
    v0, v1, n0, n1, frozen = S.clip()
    fps = S.V.fps if str(cfg["video"].get("fps", "source")) == "source" else float(cfg["video"]["fps"])
    n_out = int(math.floor((v1 + frozen - v0) * fps + 1e-6)) + 1
    off = S.offset()
    print(f"[render] clip video [{v0:.3f}, {v1:.3f}] s (+{frozen:.2f} s frozen) = robot [{v0 + off:.3f}, "
          f"{v1 + off:.3f}] s | start '{n0}', end '{n1}' + {cfg['clip'].get('final_hold_s', 0)} s | "
          f"{n_out} frames @ {fps:.3f} fps | {out_wh[0]}x{out_wh[1]} | style {cfg.get('style')}")
    afd = alpha_frames if alpha_frames is not None else o.get("overlay_frames_dir")
    avp = alpha_video if alpha_video is not None else o.get("alpha_video")
    afd = os.path.join(S.out_dir, afd) if afd else None
    avp = os.path.join(S.out_dir, avp) if avp else None
    if afd:
        os.makedirs(afd, exist_ok=True)
    fv = os.path.join(S.out_dir, o["final_video"]) if final_video else None
    audio = (S.V.path, v0, v1 - v0) if (o.get("keep_audio") and fv) else None
    W1 = FFmpegWriter(fv, out_wh, fps, "bgr24", h264_args(cfg), audio) if fv else None
    W2 = FFmpegWriter(avp, out_wh, fps, "bgra", PRORES_ALPHA_ARGS) if avp else None
    reader = FrameReader(S.V)
    rows = []
    last = None
    t_start = time.time()
    fr_prev = None
    try:
        for k in range(n_out):
            vt = v0 + k / fps
            fi = S.V.index_at(min(vt, S.V.timestamps[-1]))
            fr = reader.get(fi)
            if fr is None:
                if fr_prev is None:
                    raise RuntimeError(f"cannot decode source frame {fi}")
                if not cfg["clip"].get("freeze_final_frame", False):
                    print(f"[render][WARN] decoder ended at frame {fi}; stopping")
                    break
                fr = fr_prev
            else:
                fr = S.prep_frame(fr, crop, out_wh)
                fr_prev = fr
            rt = vt + off
            img, rgba = R.composite(fr, rt, want_rgba=bool(afd or avp))
            if W1:
                W1.write(img)
            if W2:
                W2.write(rgba)
            if afd:
                cv2.imwrite(os.path.join(afd, f"overlay_{k:06d}.png"), rgba)
            rows.append((k, vt, fi, float(S.V.timestamps[fi]), rt, S.L.phase_at(rt), R.ink.n_visible,
                         R.desired_fade(rt)))
            last = (fr, rt)
            if k % 300 == 0:
                el = time.time() - t_start
                print(f"[render] {k:6d}/{n_out} video t={vt:7.2f} robot t={rt:7.2f} ink {R.ink.n_visible:5d}/"
                      f"{len(S.L.ink_t)}  ({(k + 1) / max(el, 1e-6):.1f} fps)")
    finally:
        reader.close()
        if W1:
            W1.close()
        if W2:
            W2.close()
    files = {}
    if fv:
        files["final_video"] = fv
    if avp:
        files["alpha_video"] = avp
    if afd:
        files["overlay_frames_dir"] = afd
    if last is not None:
        last_img, last_rgba = R.composite(last[0], last[1], want_rgba=True)   # same instant, idempotent
        p = os.path.join(S.out_dir, o["final_image"])
        cv2.imwrite(p, last_img)
        files["final_image"] = p
        if o.get("final_overlay_image"):
            p = os.path.join(S.out_dir, o["final_overlay_image"])
            cv2.imwrite(p, last_rgba)
            files["final_overlay_image"] = p
    tl = os.path.join(S.out_dir, o["timeline_csv"])
    with open(tl, "w") as f:
        f.write("out_frame,video_time_s,source_frame,source_frame_time_s,robot_time_s,phase,ink_points_visible,"
                "desired_fade\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]:.6f},{r[2]},{r[3]:.6f},{r[4]:.6f},{r[5]},{r[6]},{r[7]:.3f}\n")
    files["timeline_csv"] = tl
    write_json(os.path.join(S.out_dir, o["render_params"]),
               effective_params(S, dict(render=dict(clip_video=[v0, v1], frozen_s=frozen, fps=fps, frames=len(rows),
                                                    size=list(out_wh), roi=list(R.roi), files=files))))
    el = time.time() - t_start
    print(f"[render] {len(rows)} frames in {el:.1f} s; ink visible at the end {R.ink.n_visible}/{len(S.L.ink_t)}")
    for k, v in files.items():
        print(f"[render] {k:20s} {v}")
    return files, rows


# =============================================================================
# O9. Calibration (interactive OpenCV window, or a correspondence file)
# =============================================================================

class Calibrator:
    """Keys: space play/pause | a d -/+1 frame | j l -/+1 s | J L -/+10 s
       click: EE tip at this frame | u / right click: undo | m: model
       n: next sync event | e: THIS frame = that event | [ ] -/+1 frame offset | { } -/+0.25 s
       o: overlay | w: save | q / Esc: save + quit | x: quit without saving"""

    def __init__(self, S: Session, out_path, mode, corr=None):
        self.S, self.L, self.V = S, S.L, S.V
        self.out_path = out_path
        self.mode = mode
        self.intr = S.cfg["alignment"].get("intrinsics")
        self.max_gap = float(S.cfg["alignment"].get("tip_lookup_max_gap_s", 0.1))
        self.offset = S.sync["offset"]
        self.adjust = float(S.sync.get("time_offset_adjust_s") or 0.0)
        self.anchors = list(S.sync.get("anchors") or [])
        self.sync_source = S.sync.get("source")
        self.clicks = [dict(video_time_s=c["video_time_s"], pixel=c["pixel"],
                            frame_index=c.get("frame_index")) for c in (corr or [])]
        self.events = [e for e in ("approach", "write_start", "first_ink", "armed", "write_end", "done", "last_ink")
                       if e in self.L.ev]
        self.ev_i = 0
        self.fi = self.V.index_at(self.L.ev.get("first_ink", 0.0) - (self.offset or 0.0)) if self.offset is not None else 0
        self.reader = FrameReader(self.V)
        self.playing = False
        self.show_overlay = True
        self.mouse = None
        self.msg = ""
        self.al, self.res, self.alt, self.corr = None, np.zeros(0), {}, []
        self.saved = False
        self.refit()

    # ---- state --------------------------------------------------------------------
    def vt(self):
        return float(self.V.timestamps[self.fi])

    def refit(self):
        self.corr, bad = [], 0
        if self.offset is None:
            self.al = None
            return
        for c in self.clicks:
            r = resolve_correspondence(c, self.L, self.offset, self.max_gap)
            if r is None:
                bad += 1
            else:
                self.corr.append(r)
        try:
            self.al, self.res, self.alt = alignment_summary(self.mode, self.corr, self.L, self.intr,
                                                            (self.V.width, self.V.height))
        except (ValueError, cv2.error) as e:
            self.al, self.res, self.alt = None, np.zeros(0), {}
            self.msg = str(e)
        if bad:
            self.msg = f"{bad} click(s) have no measured tip at their robot time (MoCap gap / outside log)"

    def set_offset(self, off, source):
        self.offset, self.sync_source = float(off), source
        self.refit()

    def click(self, x, y):
        if self.offset is None:
            self.msg = "set the time offset first (n / e on a sync event)"
            return
        c = dict(video_time_s=self.vt(), frame_index=int(self.fi), pixel=[float(x), float(y)])
        if resolve_correspondence(c, self.L, self.offset, self.max_gap) is None:
            self.msg = f"no measured tip at robot t={self.vt() + self.offset:.2f} s: click rejected"
            return
        self.clicks.append(c)
        self.refit()
        self.msg = f"added point {len(self.clicks)} at video t={self.vt():.3f}"

    def key(self, k):
        ch = chr(k) if 0 <= k < 256 else ""
        step = {"a": -1, "d": 1}
        if ch in step:
            self.fi = int(np.clip(self.fi + step[ch], 0, self.V.n - 1))
        elif ch in "jlJL" and ch:
            dt = {"j": -1.0, "l": 1.0, "J": -10.0, "L": 10.0}[ch]
            self.fi = self.V.index_at(np.clip(self.vt() + dt, 0, self.V.timestamps[-1]))
        elif ch == " ":
            self.playing = not self.playing
        elif ch == "u":
            if self.clicks:
                self.clicks.pop()
                self.refit()
        elif ch == "m":
            modes = ["affine", "homography"] + (["pnp"] if self.intr else [])
            self.mode = modes[(modes.index(self.mode) + 1) % len(modes)] if self.mode in modes else "affine"
            self.refit()
        elif ch == "n" and self.events:
            self.ev_i = (self.ev_i + 1) % len(self.events)
        elif ch == "e" and self.events:
            ev = self.events[self.ev_i]
            self.anchors = [dict(event=ev, video_time_s=self.vt())]
            self.set_offset(self.L.ev[ev] - self.vt(), f"event anchor {ev}@{self.vt():.3f}s (GUI)")
            self.msg = f"sync: video t={self.vt():.3f} s = {ev} -> offset {self.offset:+.3f} s"
        elif ch in "[]{}" and ch and self.offset is not None:
            d = {"[": -1.0 / self.V.fps, "]": 1.0 / self.V.fps, "{": -0.25, "}": 0.25}[ch]
            src = self.sync_source or ""
            self.set_offset(self.offset + d, src if src.endswith("(nudged in GUI)") else src + " (nudged in GUI)")
        elif ch == "o":
            self.show_overlay = not self.show_overlay
        elif ch == "w":
            self.save()
        elif ch in ("q", "\x1b"):
            self.save()
            return False
        elif ch == "x":
            return False
        return True

    def sync_dict(self):
        return dict(convention="robot_time = video_time + time_offset_s + time_offset_adjust_s", offset=self.offset,
                    adjust=self.adjust, source=self.sync_source, anchors=self.anchors)

    def save(self):
        if self.al is None:
            self.msg = "nothing to save: " + (self.msg or "need more correspondences")
            print(f"[calib] {self.msg}")
            return None
        obj = save_alignment(self.out_path, self.al, self.res, self.alt, self.corr, self.L, self.V, self.sync_dict(),
                             self.intr)
        prev = self.render_view(full=True, for_file=True)
        p = os.path.splitext(self.out_path)[0] + "_preview.png"
        cv2.imwrite(p, prev)
        self.saved = True
        self.msg = f"saved {self.out_path}"
        print(f"[calib] saved {self.out_path} ({self.al.mode}, {len(self.corr)} points, rms "
              f"{obj['residual_px']['rms']:.2f} px, max {obj['residual_px']['max']:.2f} px) + {p}")
        for m, r in self.alt.items():
            print(f"[calib]   {m:10s} rms {r['rms_px']:.2f} px  max {r['max_px']:.2f} px")
        return obj

    # ---- drawing ------------------------------------------------------------------
    def render_view(self, full=False, for_file=False):
        fr = self.reader.get(self.fi)
        img = fr.copy() if fr is not None else np.zeros((self.V.height, self.V.width, 3), np.uint8)
        sc = img.shape[0] / 1080.0
        rt = None if self.offset is None else self.vt() + self.offset
        if self.al is not None and (self.show_overlay or for_file):
            for s in self.L.desired_W:
                q = self.al.project(s)
                for k0, k1 in _runs(np.all(np.isfinite(q), axis=1)):
                    cv2.polylines(img, [np.round(q[k0:k1] * _SC).astype(np.int32).reshape(-1, 1, 2)], False,
                                  (255, 235, 120), max(1, int(sc)), cv2.LINE_AA, SHIFT)
            m = self.L.ink_t <= (rt if (rt is not None and not for_file) else np.inf)
            q = self.al.project(self.L.ink_W)
            for s in np.unique(self.L.ink_seg[m]):
                sel = m & (self.L.ink_seg == s)
                if sel.sum() >= 2:
                    cv2.polylines(img, [np.round(q[sel] * _SC).astype(np.int32).reshape(-1, 1, 2)], False,
                                  (180, 40, 255), max(2, int(3 * sc)), cv2.LINE_AA, SHIFT)
            if rt is not None:
                tip = self.L.tip_at(rt, self.max_gap)
                if tip is not None:
                    _crosshair(img, self.al.project(tip)[0], (0, 255, 255), int(14 * sc))
        if self.al is not None:
            proj = self.al.project(np.array([c["p_W"] for c in self.corr])) if self.corr else np.zeros((0, 2))
        else:
            proj = None
        for i, c in enumerate(self.corr):
            p = np.asarray(c["pixel"])
            cv2.circle(img, (int(p[0]), int(p[1])), int(8 * sc), (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(img, str(i + 1), (int(p[0] + 10 * sc), int(p[1] - 10 * sc)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7 * sc, (0, 255, 0), 2, cv2.LINE_AA)
            if proj is not None:
                q = proj[i]
                cv2.drawMarker(img, (int(q[0]), int(q[1])), (0, 0, 255), cv2.MARKER_TILTED_CROSS, int(14 * sc), 2)
                cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), (0, 0, 255), 1, cv2.LINE_AA)
        rms = float(np.sqrt(np.mean(self.res ** 2))) if len(self.res) else float("nan")
        lines = [f"video t={self.vt():.3f} s (frame {self.fi}/{self.V.n - 1})  robot t="
                 + (f"{rt:.3f} s  phase {self.L.phase_at(rt)}" if rt is not None else "? (no sync)"),
                 f"offset {'?' if self.offset is None else f'{self.offset:+.3f}'} s  sync event [n]: "
                 f"{self.events[self.ev_i] if self.events else '-'}"
                 + (f" @ robot {self.L.ev[self.events[self.ev_i]]:.2f} s" if self.events else ""),
                 f"model {self.mode}  points {len(self.corr)}/{len(self.clicks)}  residual rms {rms:.2f} px"
                 + "".join(f" | {m} {r['rms_px']:.1f}" for m, r in self.alt.items())]
        if not for_file:
            lines.append("click EE tip | a/d frame j/l 1s J/L 10s | n/e sync [ ] { } nudge | m model u undo o overlay "
                         "w save q quit")
        if self.msg:
            lines.append(self.msg)
        _label(img, lines, scale=0.7 * sc)
        return img

    def run_gui(self):
        gcfg = self.S.cfg.get("calibration_gui", {})
        disp_w = min(int(gcfg.get("display_max_width", 1600)), self.V.width)
        self.disp_scale = disp_w / self.V.width
        zoom = int(gcfg.get("zoom", 4))
        win = "writing overlay calibration"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

        def on_mouse(ev, x, y, flags, _):
            X, Y = x / self.disp_scale, y / self.disp_scale
            self.mouse = (X, Y)
            if ev == cv2.EVENT_LBUTTONDOWN:
                self.click(X, Y)
            elif ev == cv2.EVENT_RBUTTONDOWN and self.clicks:
                self.clicks.pop()
                self.refit()

        cv2.setMouseCallback(win, on_mouse)
        print(self.__doc__)
        while True:
            img = self.render_view()
            if self.mouse is not None:      # magnifier, top-right
                X, Y = int(self.mouse[0]), int(self.mouse[1])
                r = int(60 / zoom * 4)
                x0, y0 = max(0, X - r), max(0, Y - r)
                patch = img[y0:y0 + 2 * r, x0:x0 + 2 * r]
                if patch.size:
                    z = cv2.resize(patch, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
                    cv2.drawMarker(z, ((X - x0) * zoom, (Y - y0) * zoom), (0, 255, 0), cv2.MARKER_CROSS, 20, 1)
                    h, w = z.shape[:2]
                    img[0:h, img.shape[1] - w:] = z
            show = cv2.resize(img, None, fx=self.disp_scale, fy=self.disp_scale, interpolation=cv2.INTER_AREA)
            cv2.imshow(win, show)
            k = cv2.waitKey(max(1, int(1000 / self.V.fps)) if self.playing else 30)
            if self.playing:
                self.fi = min(self.fi + 1, self.V.n - 1)
            if k != -1 and not self.key(k & 0xFF):
                break
        cv2.destroyWindow(win)
        self.reader.close()


def run_calibrate(S: Session, args):
    out = args.alignment_out or os.path.join(S.out_dir, "camera_alignment.json")
    mode = args.mode or S.cfg["alignment"]["mode"]
    clicks = []
    if args.correspondences:
        with open(args.correspondences) as f:
            j = json.load(f)
        clicks = j.get("correspondences", j.get("points", j if isinstance(j, list) else []))
        print(f"[calib] {len(clicks)} correspondences from {args.correspondences}")
    elif S.align_json:
        clicks = S.align_json.get("correspondences", [])
        mode = args.mode or S.align_json.get("mode", mode)
    C = Calibrator(S, out, mode, clicks)
    if args.no_gui:
        if C.offset is None:
            raise SystemExit("--no-gui needs a time offset (--time-offset or --sync-event/--sync-video-time)")
        if C.msg:
            print(f"[calib] {C.msg}")
        obj = C.save()
        C.reader.close()
        return obj
    C.run_gui()
    return None


# =============================================================================
# O10. SYNTHETIC camera video (MuJoCo twin from a fixed camera) for testing
# =============================================================================

def make_synthetic_video(log_path, out_dir, writing_yaml, size=(1920, 1080), fps=30.0, video_start_robot_time=None,
                         n_clicks=8, click_noise_px=1.5, seed=0):
    """Render the MuJoCo twin of a trial log from a FIXED camera as a stand-in camera
    recording, with ground truth (K, W->camera pose, time offset) and simulated
    clicks. Burned-in label: SYNTHETIC. Needs mujoco (env_unitree_mujoco, MUJOCO_GL=egl)."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco  # noqa: PLC0415
    with open(writing_yaml) as f:
        wcfg = yaml.safe_load(f)
    wr.apply_visual_style(wcfg, "presentation")
    vcfg = wr.viz_config(wcfg)
    L = TrialLog(log_path)
    host = wr.make_twin_model_host(vcfg)
    m, d = host._m, host._d
    W, H = size
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, W)
    m.vis.global_.offheight = max(m.vis.global_.offheight, H)
    renderer = mujoco.Renderer(m, height=H, width=W)
    # ---- fixed camera on the reader's side, framing the whole text and the base path ----
    plan_msg = wr.plan_message_from_arrays(L.plan)
    o, u, v, nw = plan_msg["origin_M"], plan_msg["u_M"], plan_msg["v_M"], plan_msg["n_writer_M"]
    u0, u1 = plan_msg["u_range"]
    look = o + 0.5 * (u0 + u1) * u + 0.25 * v + 0.25 * nw
    look[2] = 0.62
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = look
    cam.azimuth = float(np.degrees(np.arctan2(u[1], u[0]))) + 90.0 + 12.0
    cam.elevation = -9.0
    fovy = float(m.vis.global_.fovy)
    cam.distance = 0.5 * (u1 - u0 + 1.6) / (np.tan(np.radians(fovy) / 2) * W / H) * 1.08
    consts = (0.3, 0.3, np.asarray(L.meta["config"]["writing"]["ee"]["tool_tip_offset"], float), 0.0,
              float(L.frame.ground_z))
    # ---- timing ----
    if video_start_robot_time is None:
        video_start_robot_time = (L.ev.get("approach", L.ev["first_ink"]) - 4.37)
    t_end = L.ev.get("done", L.ev["last_ink"]) + 6.0
    n_frames = int((t_end - video_start_robot_time) * fps)
    os.makedirs(out_dir, exist_ok=True)
    vpath = os.path.join(out_dir, "SYNTHETIC_camera.mp4")
    wtr = FFmpegWriter(vpath, (W, H), fps, "rgb24", ["-c:v", "libx264", "-preset", "medium", "-crf", "16",
                                                    "-pix_fmt", "yuv420p"])
    rows = L.rows
    tr = L.t_robot
    K = Rwc = t_wc = None
    for k in range(n_frames):
        rt = video_start_robot_time + k / fps
        i = int(np.clip(np.searchsorted(tr, rt, side="right") - 1, 0, L.n - 1))
        msg = wr.replay_state_msg(rows, i, L.frame, *consts)
        if msg is not None:
            host._apply_state(wr.twin_state_for_mj(msg))
            mujoco.mj_forward(m, d)
        renderer.update_scene(d, camera=cam)
        if K is None:
            # free camera (mjv_cameraFrame): forward from azimuth/elevation, symmetric frustum of vertical fovy
            az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
            fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            up = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
            pos = np.asarray(cam.lookat, float) - cam.distance * fwd
            right = np.cross(fwd, up)
            f = 0.5 * H / np.tan(0.5 * np.radians(fovy))
            K = np.array([[f, 0, 0.5 * W - 0.5], [0, f, 0.5 * H - 0.5], [0, 0, 1]])
            R_cM = np.stack([right, -up, fwd])
            t_cM = -R_cM @ pos
            Rwc = R_cM @ L.frame.R_MW                    # W -> camera
            t_wc = R_cM @ L.frame.p_MW + t_cM
            # independent check of K / pose: centroids of rendered probe spheres vs projection
            errs = []
            for pr in (look, o + u0 * u + 0.3 * v, o + u1 * u, o + 0.5 * (u0 + u1) * u - 0.3 * v):
                renderer.update_scene(d, camera=cam)
                wr.scn_sphere(renderer.scene, pr, 0.02, [1.0, 0.0, 0.0, 1.0], 1.0)
                im = renderer.render()
                mk = (im[..., 0] > 200) & (im[..., 1] < 70) & (im[..., 2] < 70)
                if mk.sum() < 5:
                    continue
                ys, xs = np.nonzero(mk)
                pc = K @ (R_cM @ pr + t_cM)
                errs.append(float(np.hypot(xs.mean() - pc[0] / pc[2], ys.mean() - pc[1] / pc[2])))
            print(f"[synthetic] ground-truth camera check: probe centroid vs K/pose projection "
                  f"max {max(errs):.2f} px over {len(errs)} probes")
            renderer.update_scene(d, camera=cam)
        img = renderer.render().copy()
        _label(img, ["SYNTHETIC TEST VIDEO - MuJoCo twin render of a synthetic log, not a camera recording"],
               org=(20, H - 24), scale=0.6 * H / 1080)
        wtr.write(img)
        if k % 600 == 0:
            print(f"[synthetic] frame {k}/{n_frames}")
    wtr.close()
    renderer.close()
    rvec = cv2.Rodrigues(Rwc)[0].reshape(3)
    truth = dict(label="SYNTHETIC ground truth", video=vpath, trial_log=L.path, size=[W, H], fps=fps,
                 time_offset_s=video_start_robot_time,
                 convention="robot_time = video_time + time_offset_s",
                 K=K.tolist(), dist=[0, 0, 0, 0, 0], rvec_W_to_cam=rvec.tolist(), tvec_W_to_cam=t_wc.tolist())
    # simulated operator clicks on the measured tip, spread over the writing
    rng = np.random.default_rng(seed)
    f0, f1 = L.ev["first_ink"], L.ev["last_ink"]
    clicks = []
    for q in np.linspace(0.03, 0.97, n_clicks):
        rt = f0 + q * (f1 - f0)
        p = L.tip_at(rt, 0.1)
        if p is None:
            continue
        px, _ = cv2.projectPoints(p.reshape(1, 1, 3), rvec, t_wc, K, np.zeros(5))
        vt = rt - video_start_robot_time
        clicks.append(dict(video_time_s=vt, pixel=(px.reshape(2) + rng.normal(0, click_noise_px, 2)).tolist(),
                           note="SYNTHETIC click = ground-truth projection of the measured tip + noise"))
    write_json(os.path.join(out_dir, "SYNTHETIC_truth.json"), truth)
    write_json(os.path.join(out_dir, "SYNTHETIC_clicks.json"), dict(correspondences=clicks))
    print(f"[synthetic] {vpath}: {n_frames} frames, offset {video_start_robot_time:+.3f} s, "
          f"{len(clicks)} simulated clicks (noise {click_noise_px} px)")
    return vpath, truth


# =============================================================================
# O11. Self-tests (no hardware, no robot log needed)
# =============================================================================

def run_selftest(args):
    results = []
    tmp = args.out or os.path.join(_PROJECT_ROOT, "deploy", "logs", "writing_overlay_selftest")
    os.makedirs(tmp, exist_ok=True)

    def check(name, cond, info=""):
        results.append((name, bool(cond)))
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")

    rng = np.random.default_rng(0)
    print("=" * 82 + "\nOVERLAY SELF-TEST (synthetic data only; no DDS / robot / MoCap)\n" + "=" * 82)
    check("no Unitree SDK / NatNet module imported", not any(m.startswith(("unitree_sdk2py", "unitree_arm_interface"))
                                                             for m in sys.modules)
          and "utils.natnet_client" not in sys.modules)

    # ---- T2 progressive ink ----------------------------------------------------------
    print("T2 progressive ink")
    W_, H_ = 640, 360
    segs, ts, pix = [], [], []
    t = 1.0
    strokes = [np.column_stack([np.linspace(60, 300, 60), 120 + 40 * np.sin(np.linspace(0, 6, 60))]),
               np.column_stack([np.linspace(340, 360, 5), np.linspace(100, 110, 5)]),          # dot-like stroke
               np.column_stack([np.linspace(400, 600, 50), np.linspace(250, 200, 50)])]
    for s_id, s in enumerate(strokes):
        dts = rng.uniform(0.01, 0.04, len(s))
        if s_id == 2:
            dts[20] = 3.0                                  # pause (rate guard) inside a stroke
        for p, dt in zip(s, dts):
            t += dt
            ts.append(t)
            pix.append(p)
            segs.append(s_id)
        t += 1.5                                           # pen up
    ts, pix, segs = np.array(ts), np.array(pix), np.array(segs)
    ink = ProgressiveInkRenderer(ts, pix, segs, (W_, H_), 4, [3.0, 10.0], 0.25)
    ink.advance(ts[0] - 1e-3)
    check("no ink before the first pen-down sample", ink.cov.max() == 0)
    prev, mono, ok_future = 0, True, True
    for tq in np.arange(ts[0] - 0.5, ts[-1] + 1.0, 0.033):
        ink.advance(tq)
        cov = int((ink.cov > 0).sum())
        mono &= cov >= prev
        prev = cov
        ref = ProgressiveInkRenderer(ts, pix, segs, (W_, H_), 4, [], 0.0)  # no interpolation, fresh
        ref.advance(tq)
        kk = int(np.searchsorted(ts, tq, 'right')) + 1
        nxt = ProgressiveInkRenderer(ts[:kk], pix[:kk], segs[:kk], (W_, H_), 4, [], 1e9)
        nxt.advance(1e9)
        # <= next sample; 1-px tolerance only for the anti-aliasing fringe of a partially drawn line end
        ok_future &= bool(np.all(ink.cov[ref.cov > 200] > 0)) and bool(
            np.all(cv2.dilate(nxt.cov, np.ones((3, 3), np.uint8))[ink.cov > 0] > 0))
    check("ink grows monotonically", mono)
    check("ink never shows a sample before its timestamp (<= next sample)", ok_future)
    gap_mid = 0.5 * (strokes[0][-1] + strokes[1][0])
    gap2 = 0.5 * (strokes[1][-1] + strokes[2][0])
    check("pen-up transitions draw nothing", ink.cov[int(gap_mid[1]), int(gap_mid[0])] == 0
          and ink.cov[int(gap2[1]), int(gap2[0])] == 0)
    t_mid = 0.5 * (ts[segs == 0][-1] + ts[segs == 1][0])
    ink.advance(t_mid)
    first_done = all(ink.cov[int(p[1]), int(p[0])] > 0 for p in strokes[0])
    later_empty = all(ink.cov[int(p[1]), int(p[0])] == 0 for p in np.vstack(strokes[1:]))
    check("stroke order preserved (stroke 1 complete, strokes 2-3 absent between them)", first_done and later_empty)
    ink.advance(ts[-1] + 1.0)
    full = ProgressiveInkRenderer(ts, pix, segs, (W_, H_), 4, [3.0, 10.0], 0.25)
    full.advance(ts[-1] + 1.0)
    check("final frame == complete recorded trajectory", np.array_equal(ink.cov, full.cov)
          and all(ink.cov[int(p[1]), int(p[0])] > 0 for p in pix))
    e_blur = max(float(np.abs(ink.blur[s] - ink.full_blur(s)).max()) for s in (3.0, 10.0))
    check("incremental glow == full-frame blur", e_blur < 1e-5, f"(max {e_blur:.1e})")
    i_p = int(np.flatnonzero(segs == 2)[20])
    ink2 = ProgressiveInkRenderer(ts, pix, segs, (W_, H_), 4, [], 0.25)
    ink2.advance(ts[i_p] - 1.5)                            # inside the 3 s pause
    tip_held = ink2.head is not None and np.allclose(ink2.head, pix[i_p - 1])
    check("pause inside a stroke: no interpolation across the 3 s gap, pen head held", tip_held)
    p_inv = pix.copy()
    p_inv[10] = np.nan
    ink3 = ProgressiveInkRenderer(ts, p_inv, segs, (W_, H_), 4, [], 0.25)
    check("invalid sample breaks the line", not ink3.link[10] and not ink3.link[11])

    # ---- T3 spatial alignment --------------------------------------------------------
    print("T3 spatial alignment")
    plane = dict(origin=np.array([0.4, -0.15, 0.6]), u=np.array([np.cos(0.3), np.sin(0.3), 0.0]),
                 v=np.array([0.0, 0.0, 1.0]), n=np.array([np.sin(0.3), -np.cos(0.3), 0.0]))
    uv = rng.uniform([-0.2, -0.2], [2.8, 0.6], (12, 2))
    pW = plane["origin"] + uv[:, :1] * plane["u"] + uv[:, 1:] * plane["v"] + rng.normal(0, 0.01, (12, 1)) * plane["n"]
    th, sx, sy, sh = 0.2, 600.0, -650.0, 0.15
    A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.array([[sx, sh * sx], [0, sy]])
    b = np.array([300.0, 800.0])
    px = uv @ A.T + b
    al, res = fit_alignment("affine", pW, px, plane)
    check("affine: translation/rotation/scale/shear recovered", res.max() < 1e-6
          and np.allclose(al.params["A"][:, :2], A) and np.allclose(al.params["A"][:, 2], b), f"(max {res.max():.1e} px)")
    try:
        fit_alignment("affine", pW[:3] * 0 + plane["origin"] + np.outer([0, 1, 2], plane["u"]), px[:3], plane)
        check("affine: collinear points rejected", False)
    except ValueError:
        check("affine: collinear points rejected", True)
    Hm = np.array([[520.0, 40.0, 310.0], [15.0, -560.0, 790.0], [0.06, 0.02, 1.0]])
    hp = np.column_stack([uv, np.ones(12)]) @ Hm.T
    pxh = hp[:, :2] / hp[:, 2:]
    al, res = fit_alignment("homography", pW, pxh, plane)
    test_uv = rng.uniform([-0.2, -0.2], [2.8, 0.6], (50, 2))
    th_ = np.column_stack([test_uv, np.ones(50)]) @ Hm.T
    e = np.abs(al.project(plane["origin"] + test_uv[:, :1] * plane["u"] + test_uv[:, 1:] * plane["v"])
               - th_[:, :2] / th_[:, 2:]).max()
    check("homography: recovered, generalises to unseen plane points", res.max() < 1e-4 and e < 1e-4,
          f"(fit {res.max():.1e}, test {e:.1e} px)")
    _, res_aff = fit_alignment("affine", pW, pxh, plane)
    check("affine residual reports perspective misfit", res_aff.max() > 1.0, f"(affine rms on perspective data "
          f"{np.sqrt(np.mean(res_aff ** 2)):.1f} px)")
    K = np.array([[1400.0, 0, 960], [0, 1400.0, 540], [0, 0, 1]])
    dist = np.array([-0.12, 0.05, 0.0005, -0.0003, 0.0])
    rvec, tvec = np.array([1.5, -0.1, 0.05]), np.array([-1.2, 0.3, 3.5])
    q, _ = cv2.projectPoints(pW.reshape(-1, 1, 3), rvec, tvec, K, dist)
    intr = dict(K=K.tolist(), dist=dist.tolist())
    al, res = fit_alignment("pnp", pW, q.reshape(-1, 2), plane, intr)
    check("pnp with intrinsics + distortion: exact", res.max() < 1e-3, f"(max {res.max():.1e} px)")
    qd = q.reshape(-1, 2)
    e_rt = np.abs(distort_pixels(undistort_pixels(qd, dict(K=K, dist=dist)), dict(K=K, dist=dist)) - qd).max()
    check("distortion round trip", e_rt < 1e-3, f"(max {e_rt:.1e} px)")
    M, crop, owh = output_transform((1920, 1080), (1920, 1080), [100, 50, 1600, 900], 720)
    p = np.array([500.0, 400.0, 1.0])
    exp = np.array([(500 - 100) * owh[0] / 1600, (400 - 50) * owh[1] / 900])
    check("crop + resize transform", np.allclose((M @ p)[:2], exp), f"({owh})")

    # ---- T4 temporal alignment ---------------------------------------------------------
    print("T4 temporal alignment (VFR timestamps, offset, pause)")
    vts = np.cumsum(np.r_[0.0, rng.choice([1 / 30, 1 / 30, 1 / 24, 0.05, 1 / 60], 400)])
    offset = 2.345
    ok = True
    ink4 = ProgressiveInkRenderer(ts, pix, segs, (W_, H_), 3, [], 0.0)
    for vt in vts:
        ink4.advance(vt + offset)
        ok &= ink4.n_visible == int(np.sum(ts <= vt + offset))
    check("ink count per frame == samples with t_meas <= video_t + offset", ok)

    class _FakeVS(VideoSource):
        def __init__(self, ts_):
            self.timestamps, self.n = ts_, len(ts_)
    fv = _FakeVS(vts)
    check("frame on screen = last frame with pts <= t",
          all(fv.index_at(t_) == int(np.searchsorted(vts, t_ + 1e-6, 'right') - 1) for t_ in rng.uniform(0, vts[-1], 200)))

    # ---- T5 video pipeline on a SYNTHETIC VFR clip -------------------------------------
    print("T5 video pipeline (synthetic VFR clip with frame-index barcodes)")
    vdir = os.path.join(tmp, "vfr")
    os.makedirs(vdir, exist_ok=True)
    Wv, Hv, nf = 320, 180, 90
    for i in range(nf):
        img = np.full((Hv, Wv, 3), 40, np.uint8)
        for bit in range(7):
            if (i >> bit) & 1:
                img[0:16, bit * 16:(bit + 1) * 16] = 255
        cv2.imwrite(os.path.join(vdir, f"f{i:04d}.png"), img)
    src = os.path.join(vdir, "SYNTHETIC_vfr.mp4")
    # irregular presentation times t_N = 0.05 N + 0.015 (N mod 3): steps 65, 65, 20 ms, exact on a 1 ms timebase
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", os.path.join(vdir, "f%04d.png"),
                    "-vf", "settb=1/1000,setpts=(0.05*N+0.015*mod(N\\,3))/TB", "-fps_mode", "passthrough",
                    "-enc_time_base", "1/1000", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", src], check=True)
    V = VideoSource(src)
    exp_ts = np.array([0.05 * n + 0.015 * (n % 3) for n in range(nf)])[:V.n]
    check("VFR timestamps read from the container", V.vfr and np.abs(V.timestamps - exp_ts).max() < 2e-3,
          f"({V.n} frames, max err {np.abs(V.timestamps - exp_ts).max() * 1e3:.2f} ms)")
    rd = FrameReader(V)
    dec_ok = all(sum(((rd.get(i)[8, b * 16 + 8, 0] > 128) << b) for b in range(7)) == i for i in (0, 5, 37, 36, 80))
    rd.close()
    check("frame-accurate decoding (barcode)", dec_ok)
    # a minimal trial log: one straight 3-segment ink path in W, plane = W x/z
    lpath = os.path.join(tmp, "SYNTHETIC_mini_trial_log.npz")
    _write_mini_log(lpath, ts_offset=0.0)
    cfgp = os.path.join(tmp, "cfg.yaml")
    cfg = load_config(args.config)
    cfg["clip"].update(start="first_ink", start_offset_s=-0.5, end="last_ink", final_hold_s=0.3)
    cfg["video"]["fps"] = 25
    with open(cfgp, "w") as f:
        yaml.safe_dump(cfg, f)
    Lm = TrialLog(lpath)
    clicks = []
    for vt in (0.5, 1.2, 2.0, 2.6):
        p = Lm.tip_at(vt + 1.0, 0.1)
        uvp = Lm.plane_uv(p)[0]
        clicks.append(dict(video_time_s=vt, pixel=[40 + uvp[0] * 200, 150 - uvp[1] * 200]))
    write_json(os.path.join(tmp, "clicks.json"), dict(correspondences=clicks))
    ns = argparse.Namespace(config=cfgp, style=None, log=lpath, video=src, out=os.path.join(tmp, "out"),
                            alignment=None, time_offset=1.0, time_offset_adjust=None, sync_event=None,
                            sync_video_time=None, alignment_out=os.path.join(tmp, "out", "camera_alignment.json"),
                            correspondences=os.path.join(tmp, "clicks.json"), no_gui=True, mode="affine")
    S = Session(ns, need_alignment=False)
    run_calibrate(S, ns)
    ns.alignment = ns.alignment_out
    S = Session(ns)
    files, rows = run_render(S, alpha_frames="overlay_frames", alpha_video="overlay_alpha.mov")
    pr = ffprobe_json(files["final_video"], ["-show_entries", "stream=width,height,avg_frame_rate,nb_frames,pix_fmt",
                                             "-show_entries", "format=duration"])
    st = pr["streams"][0]
    v0, v1 = rows[0][1], rows[-1][1]
    check("output resolution / fps / frame count", st["width"] == Wv and st["height"] == Hv
          and abs(_rate(st["avg_frame_rate"]) - 25) < 1e-3 and int(st["nb_frames"]) == len(rows),
          f"({st['width']}x{st['height']} {st['avg_frame_rate']} {st['nb_frames']} frames)")
    check("output duration", abs(float(pr["format"]["duration"]) - len(rows) / 25) < 0.05,
          f"({float(pr['format']['duration']):.2f} s for clip {v1 - v0:.2f} s)")
    cap = cv2.VideoCapture(files["final_video"])
    src_ok = True
    for r in rows:
        okr, fr = cap.read()
        idx = sum(((fr[8, b * 16 + 8, 0] > 128) << b) for b in range(7))
        src_ok &= idx == r[2] == V.index_at(r[1])
    cap.release()
    check("each output frame shows the source frame on screen at its video time (VFR)", src_ok)
    cnt_ok = all(r[6] == int(np.sum(Lm.ink_t <= r[4])) for r in rows)
    check("ink visible per output frame == measured samples with t <= robot time", cnt_ok)
    pngs = sorted(os.listdir(files["overlay_frames_dir"]))
    a0 = cv2.imread(os.path.join(files["overlay_frames_dir"], pngs[0]), cv2.IMREAD_UNCHANGED)
    a1 = cv2.imread(os.path.join(files["overlay_frames_dir"], pngs[-1]), cv2.IMREAD_UNCHANGED)
    check("alpha PNG frames: RGBA, transparent background, ink opaque at the end",
          len(pngs) == len(rows) and a0.shape[2] == 4 and a1[..., 3].max() == 255 and (a1[..., 3] == 0).mean() > 0.5)
    fin = cv2.imread(files["final_image"])
    cap = cv2.VideoCapture(src)
    for _ in range(rows[-1][2] + 1):
        _, bgsrc = cap.read()
    cap.release()
    al_ = a1[..., 3:].astype(np.float32) / 255
    rec = a1[..., :3].astype(np.float32) * al_ + bgsrc.astype(np.float32) * (1 - al_)
    e_c = float(np.abs(rec - fin.astype(np.float32)).max())
    check("composite == RGBA overlay 'over' the camera frame", e_c <= 2.0, f"(max {e_c:.1f} / 255)")
    ap = ffprobe_json(files["alpha_video"], ["-show_entries", "stream=pix_fmt,codec_name"])["streams"][0]
    dec = os.path.join(tmp, "alpha_check.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.1", "-i", files["alpha_video"], "-frames:v",
                    "1", "-pix_fmt", "rgba", dec], check=True)
    ad = cv2.imread(dec, cv2.IMREAD_UNCHANGED)
    check("ProRes 4444 alpha video keeps alpha", "a" in ap["pix_fmt"] and ad.shape[2] == 4 and ad[..., 3].max() > 250
          and (ad[..., 3] == 0).mean() > 0.5, f"({ap['codec_name']} {ap['pix_fmt']})")
    first_ink_frame = next((r for r in rows if r[6] > 0), None)
    check("no magenta before the first ink sample", first_ink_frame is not None
          and first_ink_frame[4] >= Lm.ink_t[0] and all(r[6] == 0 for r in rows if r[4] < Lm.ink_t[0]))
    n_fail = sum(1 for _, c in results if not c)
    print("=" * 82 + f"\nSELF-TEST: {len(results) - n_fail} pass, {n_fail} fail  (artifacts in {tmp})\n" + "=" * 82)
    return 0 if n_fail == 0 else 1


def _write_mini_log(path, ts_offset=0.0):
    """SYNTHETIC minimal trial log: W = M shifted, plane = W x/z, 3 ink segments."""
    n = 200
    t = np.arange(n) * 0.02
    rows = {k: (np.full((n, d), np.nan) if d > 1 else np.full(n, np.nan)) for k, d in wr.LOG_VECTOR_FIELDS.items()}
    rows["t"], rows["t_meas"] = t, t + 1000.0 + ts_offset + 0.0015
    phase = np.full(n, wr.PHASE_READY)
    phase[50:60] = wr.PHASE_APPROACH
    phase[60:180] = wr.PHASE_WRITE
    phase[180:] = wr.PHASE_DONE
    rows["phase"] = phase.astype(float)
    frame = wr.WritingWorldFrame([0.5, 0.2, 0.55], [1, 0, 0, 0], 0.0)
    s = np.clip((t - 1.2) / 2.4, 0, 1)
    tipW = np.column_stack([0.2 + 1.0 * s, -0.15 + 0 * s, 0.4 + 0.15 * np.sin(6 * s)])
    rows["tip_act_M"] = frame.point_M(tipW)
    rows["tip_act_W"] = tipW
    rows["sync_status"] = np.zeros(n)
    rows["z1_q"] = np.zeros((n, 6))
    pen = np.zeros(n)
    pen[60:100] = 1
    pen[110:140] = 1
    pen[150:180] = 1
    rows["pen_down"] = pen
    sid = np.where(pen > 0, np.digitize(np.arange(n), [105, 145]), -1)
    rows["stroke_id"] = sid.astype(float)
    ib = wr.InkBuffer(0.004, 0.05)
    rows["ink_added"], rows["ink_seg"] = np.zeros(n), np.full(n, -1.0)
    for i in range(n):
        ok = phase[i] == wr.PHASE_WRITE and pen[i] > 0.5
        sg = ib.update(ok, tipW[i] if ok else None, int(sid[i]))
        if sg is not None:
            rows["ink_added"][i], rows["ink_seg"][i] = 1.0, sg
    plan = dict(strokes_W=np.vstack([tipW[60:100], tipW[110:140], tipW[150:180]]),
                stroke_index=np.r_[np.zeros(40), np.ones(30), 2 * np.ones(30)],
                uvl=np.zeros((3, 3)), duration=np.array(3.0), x_height=np.array(0.1),
                plane_origin_W=np.array([0.0, -0.15, 0.4]), plane_u_W=np.array([1.0, 0, 0]),
                plane_v_W=np.array([0, 0, 1.0]), plane_n_writer_W=np.array([0, -1.0, 0]),
                p_MW=frame.p_MW, q_MW=frame.q_MW, yaw0=np.array(frame.yaw0), ground_z=np.array(0.0))
    meta = dict(text="mini", synthetic=True, source="SYNTHETIC self-test log", frame=frame.as_dict(),
                timebase=dict(monotonic_t0=1000.0 + ts_offset), final_phase="done")
    arrs = {k: (v[:, 0] if v.ndim == 2 and v.shape[1] == 1 else v) for k, v in rows.items()}
    arrs.update({f"plan_{k}": np.asarray(v) for k, v in plan.items()})
    arrs["meta_json"] = np.array(json.dumps(meta, default=_jsonable))
    arrs["events_json"] = np.array(json.dumps([[0.0, "RL started"], [0.98, "ARMED | test"]]))
    np.savez_compressed(path, **arrs)


# =============================================================================
# O12. CLI
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="Offline real-camera handwriting overlay (B2W+Z1 WBC writing)")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--style", default=None, help="neon | academic")
    ap.add_argument("--inspect-log", metavar="LOG", help="print timeline / ink / plan summary of a trial log")
    ap.add_argument("--video", help="camera recording")
    ap.add_argument("--log", help="trial_log.npz")
    ap.add_argument("--alignment", help="camera_alignment.json")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--calibrate", action="store_true", help="correspondence + sync tool (OpenCV window)")
    ap.add_argument("--alignment-out", help="--calibrate: where to save camera_alignment.json")
    ap.add_argument("--correspondences", help="--calibrate: JSON of {video_time_s, pixel} clicks (or an alignment)")
    ap.add_argument("--no-gui", action="store_true", help="--calibrate: fit from --correspondences and save")
    ap.add_argument("--mode", choices=["affine", "homography", "pnp"], help="alignment model")
    ap.add_argument("--preview", action="store_true", help="diagnostic frames before/25/50/75%%/completion")
    ap.add_argument("--preview-times", type=float, nargs="*", help="--preview at these robot times instead")
    ap.add_argument("--render", action="store_true", help="final composited video + final PNG")
    ap.add_argument("--alpha-frames", nargs="?", const="overlay_frames", default=None,
                    help="also write the RGBA PNG overlay sequence (directory name)")
    ap.add_argument("--alpha-video", nargs="?", const="overlay_alpha.mov", default=None,
                    help="also write a ProRes 4444 alpha overlay (file name)")
    ap.add_argument("--no-final-video", action="store_true", help="--render: only overlay outputs + PNGs")
    ap.add_argument("--time-offset", type=float, help="robot_time = video_time + OFFSET")
    ap.add_argument("--time-offset-adjust", type=float, help="added to the offset (fine nudge)")
    ap.add_argument("--sync-event", choices=EVENT_NAMES, help="log event visible in the video ...")
    ap.add_argument("--sync-video-time", type=float, help="... at this video time [s]")
    ap.add_argument("--selftest", action="store_true", help="synthetic tests of the whole pipeline")
    ap.add_argument("--make-synthetic-video", action="store_true",
                    help="render a SYNTHETIC fixed-camera MuJoCo video of --log (testing only)")
    ap.add_argument("--writing-yaml", default=os.path.join(_DEPLOY_DIR, "configs", "b2wz1_wbc_uan_writing.yaml"))
    args = ap.parse_args()
    if (args.sync_event is None) != (args.sync_video_time is None):
        ap.error("--sync-event and --sync-video-time go together")

    if args.inspect_log:
        inspect_log(args.inspect_log)
        return 0
    if args.selftest:
        return run_selftest(args)
    if args.make_synthetic_video:
        if not args.log:
            ap.error("--make-synthetic-video needs --log")
        make_synthetic_video(args.log, args.out or os.path.join(os.path.dirname(os.path.abspath(args.log)),
                                                                 "SYNTHETIC_camera"), args.writing_yaml)
        return 0
    if args.calibrate:
        S = Session(args, need_alignment=False)
        run_calibrate(S, args)
        return 0
    if args.preview or args.render:
        S = Session(args)
        if args.preview:
            run_preview(S, args.preview_times)
        if args.render:
            run_render(S, args.alpha_frames, args.alpha_video, final_video=not args.no_final_video)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
