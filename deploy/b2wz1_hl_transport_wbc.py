#!/usr/bin/env python3
"""
B2WZ1 transport WBC ONLY (no high-level policy) -> real robot.

The frozen transport WBC (the WBC under both transport HL policies) tracks

    base velocity command   operator sticks (b2wz1_wbc_uan.py mapping),
                            clipped to the transport base reference range;
    EE pose command         one of the 4 canonical transport EE poses
                            (D-pad up/down/left/right = HIGH/LOW/LEFT/RIGHT):
                              position    minimum-jerk transition from the
                                          current reference (1.5 s, LOW 2.0 s),
                              orientation the training HIGH [yaw, pitch, roll]
                                          for all four targets,
                            -> 9-D PLB keypoints with the training adapter
                               build_keypoints_from_kp0_yaw_pitch_roll_plb.

This is the command the transport HL stack feeds the WBC when the HL residual
is ZERO (sim2sim --hl-action-mode zero):
    base_command = base reference,  ee_cmd = keypoints(kp0_ref, ypr_ref).
Uses: hardware validation of the transport WBC before any HL run, and the
zero-residual baseline the HL policies are compared against.

Control stack (loop shape of deploy/b2wz1_wbc_uan.py)
-----------------------------------------------------
    EE / base reference   ee_reference_rate_hz (default 50 Hz; 25 or 10 Hz
                          reproduces the HL zero-action staircase exactly)
      -> frozen WBC       50 Hz   leg / arm / wheel joint targets
      -> hardware        500 Hz   zero-order hold on B2W + Z1 lowcmd

UAN is simulation-only: the real arm runs the Z1 firmware PD the UAN was
fitted against; the gains are audited (Kp*25.6 / Kd*0.0128 == training PD).
No mocap: the WBC observation is proprioceptive (IMU, encoders, commands).

HIGH = training_high_kp0 / training_high_ypr: the gripperStator pose of the
transport training reset state (default joints, base at [0, 0, 0.6017],
level), the same constant the HL deployments use. The WBC starts on it,
with the small EE error between the standing robot and the reset pose, as in
training.

Faults -> damping protection (transport semantics)
--------------------------------------------------
SELECT, Z1 PASSIVE, non-finite observation/action, WBC arm target outside
the SDK range, any exception. Protection: B2W kp=0/high kd, Z1 holds q with
high kd; A then folds the legs. The policy never resumes. Ctrl-C during the
run sends one damping command and exits.

Run from the repository root:

    python3 deploy/b2wz1_hl_transport_wbc.py \
        enxa0cec819e15f \
        deploy/configs/b2wz1_hl_transport_wbc.yaml
    python3 deploy/b2wz1_hl_transport_wbc.py enxa0cec819e15f \
        deploy/configs/b2wz1_hl_transport_wbc.yaml --dry-run   # no robot I/O
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import yaml

_DEPLOY_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_DEPLOY_DIR, ".."))
for _p in (PROJECT_ROOT, _DEPLOY_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.math import quat_rotate_inverse_numpy, quat_unique_wxyz  # noqa: E402
from utils.remote_controller import KeyMap, RemoteController  # noqa: E402


# Z1 firmware gains the UAN was fitted against, and the training-space PD
# they must scale to (identical to the transport / retrieval audit).
Z1_KP_FIRMWARE = np.array([2.5, 4.5, 2.5, 2.5, 2.5, 2.5], dtype=np.float64)
Z1_KD_FIRMWARE = np.array(
    [234.375, 312.5, 234.375, 234.375, 234.375, 234.375], dtype=np.float64
)
Z1_KP_TRAINING = np.array([64.0, 115.2, 64.0, 64.0, 64.0, 64.0], dtype=np.float64)
Z1_KD_TRAINING = np.array([3.0, 4.0, 3.0, 3.0, 3.0, 3.0], dtype=np.float64)

# Low-level (WBC) frame, 80-D (sim2sim LL_FEATURES).
LL_FEATURE_DIMS = (3, 3, 3, 9, 12, 6, 12, 6, 4, 22)

# Canonical EE targets, in the sim2sim index order.
EE_TARGET_NAMES = ("HIGH", "LOW", "LEFT", "RIGHT")
EE_TARGET_HIGH, EE_TARGET_LOW = 0, 1
EE_TARGET_BUTTONS = (
    (KeyMap.up, 0),
    (KeyMap.down, 1),
    (KeyMap.left, 2),
    (KeyMap.right, 3),
)

# Keys the real deployment must never carry (simulation-only actuator model).
SIM_ONLY_KEYS = (
    "uan_model_path", "uan_history_length", "uan_action_scale",
    "uan_nominal_torque_limits", "uan_final_torque_limits",
    "enable_arm_target_rate_limit", "arm_target_rate_limit",
)


# ======================================================================
# Pure helpers (no hardware)
# ======================================================================


def sleep_until(deadline: float) -> float:
    """Sleep to `deadline`. Returns how late we already were, 0.0 if on time."""
    remaining = deadline - time.perf_counter()
    if remaining > 0.0:
        time.sleep(remaining)
        return 0.0
    return -remaining


def build_keypoints_from_kp0_yaw_pitch_roll_plb(
    kp0: np.ndarray,
    yaw: float,
    pitch: float,
    roll: float,
    kp_dx: float = 0.30,
    kp_dz: float = 0.30,
    eps: float = 1.0e-6,
) -> np.ndarray:
    """VERBATIM copy of the sim2sim training-adapter keypoint builder.

      kp1 = kp0 + kp_dx * local +X     (yaw/pitch define +X directly)
      kp2 = kp0 + kp_dz * local +Z     (most-upward direction orthogonal to
                                        +X, then rotated by roll about +X)
    """
    kp0 = np.asarray(kp0, dtype=np.float32).reshape(3,)
    yaw = float(yaw)
    pitch = float(pitch)
    roll = float(roll)
    cp = math.cos(pitch)
    vx = np.array(
        [cp * math.cos(yaw), cp * math.sin(yaw), math.sin(pitch)],
        dtype=np.float32,
    )
    vx /= max(float(np.linalg.norm(vx)), eps)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    vz0 = up - float(np.dot(up, vx)) * vx
    vz0_norm = float(np.linalg.norm(vz0))
    if vz0_norm > eps:
        vz0 /= vz0_norm
    else:
        vz0 = np.array([-math.sin(yaw), math.cos(yaw), 0.0], dtype=np.float32)
        vz0 /= max(float(np.linalg.norm(vz0)), eps)
    vy0 = np.cross(vz0, vx).astype(np.float32)
    vy0 /= max(float(np.linalg.norm(vy0)), eps)
    vz = math.cos(roll) * vz0 - math.sin(roll) * vy0
    vz = vz.astype(np.float32)
    vz /= max(float(np.linalg.norm(vz)), eps)
    kp1 = kp0 + float(kp_dx) * vx
    kp2 = kp0 + float(kp_dz) * vz
    return np.concatenate([kp0, kp1, kp2]).astype(np.float32)


def minimum_jerk_blend(tau: float) -> np.float32:
    """Fifth-order smoothstep, float32 exactly as Isaac / sim2sim."""
    tau = np.float32(min(max(float(tau), 0.0), 1.0))
    return np.float32(tau ** 3 * (np.float32(10.0) - np.float32(15.0) * tau + np.float32(6.0) * tau ** 2))


class FeatureHistory:
    """Feature-major observation history (identical to the transport class).

        [feature_0(t-H+1 .. t), feature_1(t-H+1 .. t), ...]
    """

    def __init__(self, feature_dims: Sequence[int], length: int) -> None:
        self.dims = [int(d) for d in feature_dims]
        self.length = int(length)
        self.frame_dim = sum(self.dims)
        self.total_dim = self.frame_dim * self.length
        self._features = [deque(maxlen=self.length) for _ in self.dims]

    def _split(self, frame: np.ndarray) -> List[np.ndarray]:
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        if frame.shape[0] != self.frame_dim:
            raise ValueError(
                f"Observation frame is {frame.shape[0]}-D, expected {self.frame_dim}."
            )
        out, start = [], 0
        for dim in self.dims:
            out.append(frame[start:start + dim].copy())
            start += dim
        return out

    def reset(self, frame: np.ndarray) -> None:
        """Fill the whole history with one frame, as training does on reset."""
        for feature_history, feature in zip(self._features, self._split(frame)):
            feature_history.clear()
            for _ in range(self.length):
                feature_history.append(feature.copy())

    def append(self, frame: np.ndarray) -> None:
        for feature_history, feature in zip(self._features, self._split(frame)):
            feature_history.append(feature)

    def flat(self) -> np.ndarray:
        obs = np.concatenate(
            [np.asarray(f, dtype=np.float32).reshape(-1) for f in self._features],
            dtype=np.float32,
        )
        if obs.shape != (self.total_dim,):
            raise RuntimeError(f"History flattened to {obs.shape}, expected {self.total_dim}.")
        return obs


def build_wbc_obs_frame(
    *,
    base_ang_vel_b: np.ndarray,
    projected_gravity_b: np.ndarray,
    base_command: np.ndarray,
    ee_cmd_plb: np.ndarray,
    leg_pos_rel: np.ndarray,
    arm_pos_rel: np.ndarray,
    leg_vel: np.ndarray,
    arm_vel: np.ndarray,
    wheel_vel: np.ndarray,
    last_action: np.ndarray,
) -> np.ndarray:
    """The 80-D WBC frame (sim2sim build_ll_frame order)."""
    parts = (
        (base_ang_vel_b, 3), (projected_gravity_b, 3), (base_command, 3),
        (ee_cmd_plb, 9), (leg_pos_rel, 12), (arm_pos_rel, 6), (leg_vel, 12),
        (arm_vel, 6), (wheel_vel, 4), (last_action, 22),
    )
    obs = np.concatenate(
        [np.asarray(v, dtype=np.float32).reshape(n) for v, n in parts], dtype=np.float32
    )
    if not np.isfinite(obs).all():
        raise FloatingPointError("Non-finite value in the WBC observation.")
    return obs


class CanonicalEECommand:
    """The transport reference process with ZERO HL residual.

    Arithmetic (float32) of Isaac _advance_command_references_for_next_step
    and the sim2sim TransportReferenceProcess; only the SOURCE of the target
    switches differs (D-pad instead of the training sampler), and the step
    period is `step_dt` (the reference rate) instead of the HL period.

        kp0_ref : minimum-jerk from the current reference to the target
        ypr_ref : HIGH orientation, constant for the whole run
        ee_cmd  : build_keypoints_from_kp0_yaw_pitch_roll_plb(kp0_ref, ypr_ref)
    """

    def __init__(self, cfg: Dict[str, Any], step_dt: float) -> None:
        f32 = lambda k: np.asarray(cfg[k], dtype=np.float32)  # noqa: E731
        self.step_dt = float(step_dt)
        self.kp_dx = float(cfg["ee_kp_dx"])
        self.kp_dz = float(cfg["ee_kp_dz"])
        self.pos_min = np.array(
            [cfg["kp0_x_range"][0], cfg["kp0_y_range"][0], cfg["kp0_z_range"][0]], dtype=np.float32
        )
        self.pos_max = np.array(
            [cfg["kp0_x_range"][1], cfg["kp0_y_range"][1], cfg["kp0_z_range"][1]], dtype=np.float32
        )
        self.rot_min = np.array(
            [cfg["ee_yaw_range"][0], cfg["ee_pitch_range"][0], cfg["ee_roll_range"][0]],
            dtype=np.float32,
        )
        self.rot_max = np.array(
            [cfg["ee_yaw_range"][1], cfg["ee_pitch_range"][1], cfg["ee_roll_range"][1]],
            dtype=np.float32,
        )
        self.canonical_positions = f32("canonical_ee_positions")
        if self.canonical_positions.shape != (4, 3):
            raise ValueError("canonical_ee_positions must have shape [4,3].")
        if np.any(self.canonical_positions < self.pos_min) or np.any(self.canonical_positions > self.pos_max):
            raise ValueError("canonical_ee_positions must lie inside the WBC kp0 bounds.")

        dt = self.step_dt
        self.fast_steps = int(round(float(cfg["ee_fast_transition_time_s"]) / dt))
        self.low_steps = int(round(float(cfg["ee_low_transition_time_s"]) / dt))
        self.min_switch_steps = int(round(float(cfg["ee_min_switch_interval_s"]) / dt))
        if min(self.fast_steps, self.low_steps) <= 0:
            raise ValueError("EE transition times must be at least one reference step.")
        if self.min_switch_steps < max(self.fast_steps, self.low_steps):
            raise ValueError(
                "ee_min_switch_interval_s must be >= the longest EE transition, so a "
                "transition always completes before the next one starts."
            )
        self.reset(self.canonical_positions[0], np.zeros(3, dtype=np.float32))

    def reset(self, high_kp0: np.ndarray, high_ypr: np.ndarray) -> None:
        """HIGH (position AND orientation), clipped to the WBC bounds, is the
        first target (no transition); its orientation is the whole-run reference."""
        kp0 = np.asarray(high_kp0, dtype=np.float32).reshape(3)
        ypr = np.asarray(high_ypr, dtype=np.float32).reshape(3)
        if not (np.isfinite(kp0).all() and np.isfinite(ypr).all()):
            raise FloatingPointError(f"Non-finite HIGH pose: kp0={kp0} ypr={ypr}")
        kp0 = np.maximum(np.minimum(kp0, self.pos_max), self.pos_min).astype(np.float32)
        ypr = np.maximum(np.minimum(ypr, self.rot_max), self.rot_min).astype(np.float32)
        self.high_kp0 = kp0.copy()
        self.ee_kp0_ref = kp0.copy()
        self.ee_ypr_ref = ypr.copy()
        self.current_target = EE_TARGET_HIGH
        self.transition_start = kp0.copy()
        self.transition_target = kp0.copy()
        self.transition_step = 0
        self.transition_total = 1
        self.steps_since_switch = 0
        self.pending_target: Optional[int] = None
        self.last_event = "reset"
        self.ee_cmd_plb = self._keypoints()

    def _keypoints(self) -> np.ndarray:
        r = self.ee_ypr_ref
        return build_keypoints_from_kp0_yaw_pitch_roll_plb(
            self.ee_kp0_ref, float(r[0]), float(r[1]), float(r[2]), self.kp_dx, self.kp_dz
        )

    def request_target(self, index: int) -> None:
        index = int(index)
        if not 0 <= index < len(EE_TARGET_NAMES):
            raise ValueError(f"EE target index {index} out of range.")
        self.pending_target = index

    def _start_transition(self, index: int) -> None:
        self.current_target = int(index)
        target = self.high_kp0 if index == EE_TARGET_HIGH else self.canonical_positions[index]
        self.transition_start = self.ee_kp0_ref.copy()
        self.transition_target = np.asarray(target, dtype=np.float32).copy()
        self.transition_step = 0
        self.transition_total = self.low_steps if index == EE_TARGET_LOW else self.fast_steps
        self.steps_since_switch = 0

    def advance(self) -> str:
        """One reference step: interpolation, then a pending D-pad target
        (starting at the current reference). Returns an event string."""
        self.steps_since_switch += 1
        total = max(int(self.transition_total), 1)
        self.transition_step = min(int(self.transition_step) + 1, total)
        blend = minimum_jerk_blend(np.float32(self.transition_step) / np.float32(total))
        self.ee_kp0_ref = (
            self.transition_start + blend * (self.transition_target - self.transition_start)
        ).astype(np.float32)
        self.last_event = ""
        if self.pending_target is not None:
            target = self.pending_target
            self.pending_target = None
            if self.steps_since_switch >= self.min_switch_steps:
                self._start_transition(target)
                self.last_event = f"target -> {EE_TARGET_NAMES[target]}"
            else:
                wait_s = (self.min_switch_steps - self.steps_since_switch) * self.step_dt
                self.last_event = (
                    f"target {EE_TARGET_NAMES[target]} REJECTED (min switch interval; "
                    f"retry in {wait_s:.1f}s)"
                )
        self.ee_cmd_plb = self._keypoints()
        return self.last_event


def validate_wbc_setup(cfg: Dict[str, Any]) -> List[str]:
    """Every config fact that is missing or invalid; empty before the robot is touched."""
    problems: List[str] = []
    for key in SIM_ONLY_KEYS:
        if key in cfg:
            problems.append(f"{key}: simulation-only key must not be in the real config")
    for key in ("high_policy_path", "mocap_puck_name", "hl_obs_dim"):
        if key in cfg:
            problems.append(f"{key}: this WBC-only deployment has no HL policy / mocap; remove it")
    for key in ("training_high_kp0", "training_high_ypr"):
        try:
            v = np.asarray(cfg.get(key), dtype=np.float64).reshape(3)
            if not np.isfinite(v).all():
                raise ValueError
        except Exception:  # noqa: BLE001
            problems.append(f"{key}: must be 3 finite numbers (MuJoCo/Isaac reset EE pose)")
    try:
        rate = float(cfg["ee_reference_rate_hz"])
        ratio = 50.0 / rate
        if rate <= 0.0 or ratio < 1.0 - 1e-9 or abs(ratio - round(ratio)) > 1e-6:
            raise ValueError
    except Exception:  # noqa: BLE001
        problems.append("ee_reference_rate_hz: must divide 50 Hz (50, 25, 10, ...)")
    scale = np.asarray(cfg.get("command_scale", [np.inf] * 3), dtype=np.float64).reshape(3)
    ranges = np.asarray(cfg["base_ref_ranges"], dtype=np.float64).reshape(3, 2)
    if np.any(scale < 0.0) or np.any(scale > np.minimum(-ranges[:, 0], ranges[:, 1]) + 1e-9):
        problems.append("command_scale: must be within base_ref_ranges")
    bound = np.asarray(cfg["base_cmd_scale"], dtype=np.float64).reshape(3)
    if np.any(ranges[:, 0] < -bound - 1e-9) or np.any(ranges[:, 1] > bound + 1e-9):
        problems.append("base_ref_ranges: must stay inside the frozen-WBC base_cmd_scale")
    return problems


# ======================================================================
# Controller
# ======================================================================


class B2WZ1TransportWBCController:
    """Frozen transport WBC on the real B2W+Z1, canonical EE + stick base commands.

    Hardware objects are injectable for offline tests: pass a `z1` fake and
    `connect_dds=False`; nothing is then sent anywhere.
    """

    def __init__(self, cfg_path: str, *, z1: Any = None, connect_dds: bool = True) -> None:
        with open(cfg_path, "r") as f:
            self.cfg: Dict[str, Any] = yaml.safe_load(f)
        problems = validate_wbc_setup(self.cfg)
        if problems:
            raise ValueError("WBC setup is invalid -- refusing to start:\n  - " + "\n  - ".join(problems))

        self._configure_timing()
        self._configure_robot_layout()
        self._configure_task()
        self._configure_protection()
        self._load_policy()

        if z1 is None:
            from utils.z1_helper import Z1ArmAdapter  # noqa: PLC0415 - hardware only

            z1 = Z1ArmAdapter(self.cfg, PROJECT_ROOT)
        self.z1 = z1
        self._audit_z1_runtime_alignment()

        if connect_dds:
            self._connect_dds()
        self._reset_runtime_state()

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def _resolve_path(self, path_str: str) -> str:
        path_str = str(path_str)
        if os.path.isabs(path_str):
            return path_str
        return os.path.abspath(os.path.join(PROJECT_ROOT, path_str))

    def _configure_timing(self) -> None:
        cfg = self.cfg
        self.control_dt = float(cfg["control_dt"])
        if abs(1.0 / self.control_dt - 50.0) > 1e-5:
            raise ValueError(f"WBC must run at 50 Hz; control_dt={self.control_dt}.")
        self.reference_decimation = int(round(1.0 / (self.control_dt * float(cfg["ee_reference_rate_hz"]))))
        self.reference_dt = self.control_dt * self.reference_decimation

        self.hardware_hz = float(cfg["hardware_command_hz"])
        self.hardware_dt = 1.0 / self.hardware_hz
        ratio = self.hardware_hz * self.control_dt
        if ratio < 1.0 - 1e-9 or abs(ratio - round(ratio)) > 1e-6:
            raise ValueError(
                f"hardware_command_hz={self.hardware_hz:g} must be an integer multiple of 50 Hz."
            )
        self.hardware_ticks_per_wbc_step = int(round(ratio))
        self.runtime_settle_s = float(cfg.get("z1_runtime_settle_s", 0.5))

        self.ll_obs_dim = int(cfg["ll_obs_dim"])
        self.ll_action_dim = int(cfg["ll_action_dim"])
        self.ll_history = FeatureHistory(LL_FEATURE_DIMS, int(cfg["ll_history_length"]))
        if self.ll_history.frame_dim != int(cfg["ll_obs_dim_per_step"]) or self.ll_history.total_dim != self.ll_obs_dim:
            raise ValueError(
                f"WBC observation layout mismatch: build has {self.ll_history.frame_dim}/"
                f"{self.ll_history.total_dim}, YAML {cfg['ll_obs_dim_per_step']}/{self.ll_obs_dim}."
            )
        if self.ll_action_dim != 22:
            raise ValueError(f"Expected a 22-D WBC action, got {self.ll_action_dim}.")

    def _configure_robot_layout(self) -> None:
        """Policy joint order and its mapping onto hardware motor order."""
        cfg = self.cfg
        self.policy_leg_joint_names = [
            "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
            "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
            "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
        ]
        self.policy_wheel_joint_names = [
            "FL_wheel_joint", "FR_wheel_joint", "RL_wheel_joint", "RR_wheel_joint",
        ]
        self.hardware_joint_names = [
            "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
            "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
            "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
            "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
            "FR_wheel_joint", "FL_wheel_joint", "RR_wheel_joint", "RL_wheel_joint",
        ]
        policy_joint_names = self.policy_leg_joint_names + self.policy_wheel_joint_names
        self.num_b2w_dof = 16
        self.hardware_to_policy = [self.hardware_joint_names.index(n) for n in policy_joint_names]
        self.policy_to_hardware = [policy_joint_names.index(n) for n in self.hardware_joint_names]
        self.leg_policy_indices = list(range(12))
        self.leg_hardware_indices = [
            self.hardware_joint_names.index(n) for n in self.policy_leg_joint_names
        ]
        self.wheel_hardware_indices = [
            self.hardware_joint_names.index(n) for n in self.policy_wheel_joint_names
        ]
        self.hardware_to_wheel_cmd = {
            self.hardware_joint_names.index(n): i
            for i, n in enumerate(self.policy_wheel_joint_names)
        }

        self.default_b2w_pos_policy = np.asarray(cfg["default_b2w_pos_policy"], dtype=np.float32).reshape(16)
        self.squat_b2w_pos_policy = np.asarray(cfg["squat_b2w_pos_policy"], dtype=np.float32).reshape(16)
        self.default_leg_pos_policy = self.default_b2w_pos_policy[:12].copy()
        self.default_arm_pos = np.asarray(cfg["default_arm_pos"], dtype=np.float32).reshape(6)
        self.default_joint_pos_policy = np.asarray(
            cfg["default_joint_pos_policy"], dtype=np.float32
        ).reshape(18)
        self.gripper_hold_pos = float(cfg["gripper_hold_pos"])

        def gains_hw(key: str) -> np.ndarray:
            return np.asarray(cfg[key], dtype=np.float32).reshape(16)[self.policy_to_hardware]

        self.kps_rl_hw = gains_hw("kps_rl")
        self.kds_rl_hw = gains_hw("kds_rl")
        self.kps_pd_hw = gains_hw("kps_pd")
        self.kds_pd_hw = gains_hw("kds_pd")

        self.leg_action_scale = float(cfg["leg_action_scale"])
        self.arm_action_scale = np.asarray(cfg["arm_action_scale"], dtype=np.float32).reshape(6)
        self.wheel_action_scale = float(cfg["wheel_action_scale"])
        self.arm_q_lower = np.asarray(cfg["arm_q_lower"], dtype=np.float32).reshape(6)
        self.arm_q_upper = np.asarray(cfg["arm_q_upper"], dtype=np.float32).reshape(6)

    def _configure_task(self) -> None:
        cfg = self.cfg
        self.ee = CanonicalEECommand(cfg, self.reference_dt)
        self.training_high_kp0 = np.asarray(cfg["training_high_kp0"], dtype=np.float32).reshape(3)
        self.training_high_ypr = np.asarray(cfg["training_high_ypr"], dtype=np.float32).reshape(3)

        self.base_ref_ranges = np.asarray(cfg["base_ref_ranges"], dtype=np.float32).reshape(3, 2)
        self.command_scale = np.asarray(cfg["command_scale"], dtype=np.float32).reshape(3)
        self.command_deadband_lin = float(cfg["command_deadband_lin"])
        self.command_deadband_ang = float(cfg["command_deadband_ang"])

        self.debug_print_period_steps = int(cfg.get("debug_print_period_steps", 50))
        self.log_enabled = bool(cfg.get("log_enabled", False))
        self.log_dir = self._resolve_path(cfg.get("log_dir", "Log/transport_wbc"))

    def _configure_protection(self) -> None:
        cfg = self.cfg
        self.damping_kd_b2w = float(cfg.get("damping_kd_b2w", 150.0))
        self.damping_kd_wheel = float(cfg.get("damping_kd_wheel", 10.0))
        self.damping_kp_z1 = np.asarray(cfg.get("damping_kp_z1", [0.0] * 6), dtype=np.float32).reshape(6)
        self.damping_kd_z1 = np.asarray(cfg.get("damping_kd_z1", [2000.0] * 6), dtype=np.float32).reshape(6)
        self.damping_print_period = int(cfg.get("damping_print_period", 100))
        self.leg_recovery_enabled = bool(cfg.get("damping_leg_recovery_enabled", True))
        self.leg_recovery_duration_s = float(cfg.get("damping_recover_leg_duration_s", 4.0))
        self.leg_recovery_tolerance_rad = float(cfg.get("damping_recover_leg_tolerance_rad", 0.15))
        self.leg_recovery_target = np.asarray(
            cfg.get("damping_recover_leg_target", self.squat_b2w_pos_policy[:12].tolist()),
            dtype=np.float32,
        ).reshape(12)
        if self.leg_recovery_duration_s <= 0.0 or self.leg_recovery_tolerance_rad <= 0.0:
            raise ValueError("damping_recover_leg_duration_s and _tolerance_rad must be > 0.")
        self.status_print_s = float(cfg.get("status_print_s", 1.0))

    def _load_policy(self) -> None:
        self.low_policy_path = self._resolve_path(self.cfg["low_policy_path"])
        if not os.path.isfile(self.low_policy_path):
            raise FileNotFoundError(f"WBC policy not found: {self.low_policy_path}")
        self.low_session = ort.InferenceSession(self.low_policy_path, providers=["CPUExecutionProvider"])
        self.low_input_name = self.low_session.get_inputs()[0].name
        self.low_output_name = self.low_session.get_outputs()[0].name
        in_dim = self.low_session.get_inputs()[0].shape[-1]
        out_dim = self.low_session.get_outputs()[0].shape[-1]
        if isinstance(in_dim, int) and in_dim != self.ll_obs_dim:
            raise RuntimeError(f"WBC takes {in_dim}-D obs, expected {self.ll_obs_dim}.")
        if isinstance(out_dim, int) and out_dim != self.ll_action_dim:
            raise RuntimeError(f"WBC emits {out_dim}-D actions, expected {self.ll_action_dim}.")

    def _audit_z1_runtime_alignment(self) -> None:
        """Refuse to run unless the real arm reproduces the training actuator."""
        cfg = self.cfg
        if str(cfg.get("z1_arm_runtime_mode", "")).strip().lower() != "position_pd":
            raise ValueError('z1_arm_runtime_mode must be "position_pd" (UAN is simulation-only).')
        if str(cfg.get("z1_gripper_runtime_mode", "")).strip().lower() not in ("dcmotor", "position_pd"):
            raise ValueError("z1_gripper_runtime_mode must be 'dcmotor' or 'position_pd'.")

        kp_fw = np.asarray(cfg["arm_kps_runtime"], dtype=np.float64).reshape(6)
        kd_fw = np.asarray(cfg["arm_kds_runtime"], dtype=np.float64).reshape(6)
        kp_train = np.asarray(cfg["arm_kp_training"], dtype=np.float64).reshape(6)
        kd_train = np.asarray(cfg["arm_kd_training"], dtype=np.float64).reshape(6)
        kp_scale = float(cfg.get("z1_kp_protocol_scale", 25.6))
        kd_scale = float(cfg.get("z1_kd_protocol_scale", 0.0128))
        for label, actual, expected, tol in (
            ("firmware Kp", kp_fw, Z1_KP_FIRMWARE, 1e-9),
            ("firmware Kd", kd_fw, Z1_KD_FIRMWARE, 1e-9),
            ("training Kp", kp_train, Z1_KP_TRAINING, 1e-6),
            ("training Kd", kd_train, Z1_KD_TRAINING, 1e-6),
            ("scaled Kp", kp_fw * kp_scale, kp_train, 1e-6),
            ("scaled Kd", kd_fw * kd_scale, kd_train, 1e-6),
        ):
            if not np.allclose(actual, expected, atol=tol, rtol=0.0):
                raise ValueError(
                    f"Z1 gain alignment failed on {label}:\n  got      {np.round(actual, 6)}\n"
                    f"  expected {np.round(expected, 6)}"
                )
        for label, adapter_value, yaml_value in (
            ("Kp", self.z1.arm_kps_runtime, kp_fw),
            ("Kd", self.z1.arm_kds_runtime, kd_fw),
        ):
            if not np.allclose(np.asarray(adapter_value, dtype=np.float64).reshape(6), yaml_value,
                               atol=1e-9, rtol=0.0):
                raise RuntimeError(f"Z1 adapter runtime {label} {adapter_value} differs from the YAML.")
        self.z1_kp_effective = kp_fw * kp_scale
        self.z1_kd_effective = kd_fw * kd_scale

    def _connect_dds(self) -> None:
        """B2W low-level DDS. ChannelFactoryInitialize() is done once in main()."""
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber  # noqa: PLC0415
        from unitree_sdk2py.idl.default import (  # noqa: PLC0415
            unitree_go_msg_dds__LowCmd_,
            unitree_go_msg_dds__LowState_,
        )
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_ as LowCmdGo  # noqa: PLC0415
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_ as LowStateGo  # noqa: PLC0415
        from unitree_sdk2py.utils.crc import CRC  # noqa: PLC0415

        self.remote_controller = RemoteController()
        self.low_cmd = unitree_go_msg_dds__LowCmd_()
        self.low_state = unitree_go_msg_dds__LowState_()
        self.crc = CRC()
        self.lowcmd_publisher = ChannelPublisher("rt/lowcmd", LowCmdGo)
        self.lowcmd_publisher.Init()
        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowStateGo)
        self.lowstate_subscriber.Init(self._low_state_handler, 10)

    def _reset_runtime_state(self) -> None:
        self.base_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.base_ang_vel_b = np.zeros(3, dtype=np.float32)
        self.projected_gravity_b = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self.b2w_joint_pos = np.zeros(16, dtype=np.float32)
        self.b2w_joint_vel = np.zeros(16, dtype=np.float32)

        self.base_command = np.zeros(3, dtype=np.float32)
        self.last_ll_action = np.zeros(self.ll_action_dim, dtype=np.float32)
        self.leg_target = self.default_leg_pos_policy.copy()
        self.arm_target = self.default_arm_pos.copy()
        self.wheel_cmd = np.zeros(4, dtype=np.float32)

        self.ll_tick = 0
        self.ll_infer_ms = 0.0
        self.ll_infer_ms_max = 0.0
        self._ee_buttons_prev = {button: 1 for button, _ in EE_TARGET_BUTTONS}
        self._t_start = time.monotonic()
        self._log_file = None
        self._log_writer = None

    # ------------------------------------------------------------------
    # Sensing
    # ------------------------------------------------------------------

    def _low_state_handler(self, msg: Any) -> None:
        self.low_state = msg
        self.remote_controller.set(msg.wireless_remote)

    def wait_for_low_state(self) -> None:
        print("[TWBC] Waiting for the first B2W lowstate...")
        while getattr(self.low_state, "tick", 0) == 0:
            time.sleep(self.control_dt)
        print(f"[TWBC] First lowstate received: tick={self.low_state.tick}")

    def read_b2w_state(self) -> None:
        raw_quat = self.low_state.imu_state.quaternion
        quat = quat_unique_wxyz(np.asarray(raw_quat, dtype=np.float32).reshape(4))
        self.base_quat_wxyz[:] = quat / max(float(np.linalg.norm(quat)), 1e-8)
        self.base_ang_vel_b[:] = np.asarray(self.low_state.imu_state.gyroscope, dtype=np.float32).reshape(3)
        self.projected_gravity_b[:] = quat_rotate_inverse_numpy(
            self.base_quat_wxyz, np.array([0.0, 0.0, -1.0], dtype=np.float32)
        )
        motors = self.low_state.motor_state
        for policy_idx in range(self.num_b2w_dof):
            motor = motors[self.hardware_to_policy[policy_idx]]
            self.b2w_joint_pos[policy_idx] = motor.q
            self.b2w_joint_vel[policy_idx] = motor.dq

    def read_robot_state(self) -> None:
        self.read_b2w_state()
        self.z1.read_state()

    def measure_ee_in_base(self) -> Tuple[np.ndarray, np.ndarray]:
        """gripperStator FK in base_link: (position, R_BE). Logging only."""
        pos, rot = self.z1.compute_policy_ee_pose_in_base()
        return np.asarray(pos, dtype=np.float32).reshape(3), np.asarray(rot, dtype=np.float32).reshape(3, 3)

    # ------------------------------------------------------------------
    # Operator commands
    # ------------------------------------------------------------------

    def read_operator_base_command(self) -> np.ndarray:
        """Sticks -> base command (b2wz1_wbc_uan.py mapping/deadband), clipped
        to the transport base reference range."""
        rc = self.remote_controller
        cmd = np.zeros(3, dtype=np.float32)
        cmd[0] = np.clip(rc.ly, -1.0, 1.0) * self.command_scale[0]
        cmd[1] = np.clip(-rc.lx, -1.0, 1.0) * self.command_scale[1]
        cmd[2] = np.clip(-rc.rx, -1.0, 1.0) * self.command_scale[2]
        lin_norm = float(np.linalg.norm(cmd[:2], ord=2))
        if lin_norm < self.command_deadband_lin * max(self.command_scale[0], self.command_scale[1]):
            cmd[0] = 0.0
            cmd[1] = 0.0
        if abs(cmd[2]) < self.command_deadband_ang * self.command_scale[2]:
            cmd[2] = 0.0
        if not np.isfinite(cmd).all():
            raise FloatingPointError(f"Non-finite operator base command: {cmd}")
        return np.clip(cmd, self.base_ref_ranges[:, 0], self.base_ref_ranges[:, 1]).astype(np.float32)

    def poll_operator_ee_request(self) -> None:
        """Latch a D-pad press (rising edge) as the next EE target request."""
        rc = self.remote_controller
        for button, index in EE_TARGET_BUTTONS:
            pressed = rc.button[button] == 1
            if pressed and not self._ee_buttons_prev[button]:
                self.ee.request_target(index)
            self._ee_buttons_prev[button] = int(pressed)

    # ------------------------------------------------------------------
    # Frozen WBC, 50 Hz
    # ------------------------------------------------------------------

    def build_ll_obs_frame(self) -> np.ndarray:
        return build_wbc_obs_frame(
            base_ang_vel_b=self.base_ang_vel_b,
            projected_gravity_b=self.projected_gravity_b,
            base_command=self.base_command,
            ee_cmd_plb=self.ee.ee_cmd_plb,
            leg_pos_rel=self.b2w_joint_pos[:12] - self.default_joint_pos_policy[:12],
            arm_pos_rel=np.asarray(self.z1.q, dtype=np.float32) - self.default_joint_pos_policy[12:18],
            leg_vel=self.b2w_joint_vel[:12],
            arm_vel=np.asarray(self.z1.qd, dtype=np.float32),
            wheel_vel=self.b2w_joint_vel[12:16],
            last_action=self.last_ll_action,
        )

    def run_low_level_policy(self) -> None:
        self.ll_history.append(self.build_ll_obs_frame())
        obs = self.ll_history.flat()
        t0 = time.perf_counter()
        action = self.low_session.run(
            [self.low_output_name], {self.low_input_name: obs[None, :]}
        )[0][0].astype(np.float32)
        self.ll_infer_ms = 1e3 * (time.perf_counter() - t0)
        self.ll_infer_ms_max = max(self.ll_infer_ms_max, self.ll_infer_ms)
        if action.shape != (self.ll_action_dim,) or not np.isfinite(action).all():
            raise FloatingPointError(f"Invalid WBC action: {action}")
        self.last_ll_action[:] = action
        self.leg_target[:] = (self.default_leg_pos_policy + self.leg_action_scale * action[0:12]).astype(np.float32)
        self.arm_target[:] = (self.default_arm_pos + self.arm_action_scale * action[12:18]).astype(np.float32)
        self.wheel_cmd[:] = (self.wheel_action_scale * action[18:22]).astype(np.float32)

    def check_arm_target_range(self) -> Optional[str]:
        below = self.arm_target < self.arm_q_lower
        above = self.arm_target > self.arm_q_upper
        if not (below.any() or above.any()):
            return None
        joint = int(np.argmax(below | above))
        return (
            f"WBC arm target outside the live SDK range at joint{joint + 1}: "
            f"q_des={np.round(self.arm_target, 4).tolist()}"
        )

    def initialize_policy_state_and_history(self) -> None:
        """Training reset: HIGH command, base command now, zero last action,
        WBC history filled with the reset frame."""
        self.read_robot_state()
        self.ee.reset(self.training_high_kp0, self.training_high_ypr)
        self.base_command[:] = self.read_operator_base_command()
        self.last_ll_action[:] = 0.0
        self.leg_target[:] = self.default_leg_pos_policy
        self.arm_target[:] = self.default_arm_pos
        self.wheel_cmd[:] = 0.0
        self.ll_history.reset(self.build_ll_obs_frame())
        self.ll_tick = 0
        self._ee_buttons_prev = {b: int(self.remote_controller.button[b] == 1) for b, _ in EE_TARGET_BUTTONS}
        print(
            "[TWBC] WBC state initialized | HIGH kp0="
            + np.array2string(self.ee.ee_kp0_ref, precision=4)
            + " ypr=" + np.array2string(self.ee.ee_ypr_ref, precision=4)
            + " base_cmd=" + np.array2string(self.base_command, precision=3)
        )

    def wbc_step(self) -> Optional[str]:
        """One 50 Hz step. Returns a protection reason, or None to continue.

        Reference steps (every reference_decimation WBC steps, never on the
        first step after initialization) advance the base command and the EE
        reference BEFORE the WBC observation, as the HL stack does.
        """
        self.read_robot_state()
        if self.remote_controller.button[KeyMap.select] == 1:
            return "SELECT pressed"
        if self.z1.get_fsm_state() == self.z1.unitree_arm_interface.ArmFSMState.PASSIVE:
            return "Z1 entered PASSIVE state"

        self.poll_operator_ee_request()
        if self.ll_tick > 0 and self.ll_tick % self.reference_decimation == 0:
            self.base_command[:] = self.read_operator_base_command()
            event = self.ee.advance()
            if event:
                print(f"[TWBC] t={self.ll_tick * self.control_dt:.2f}s {event}")

        self.run_low_level_policy()
        out_of_range = self.check_arm_target_range()
        if out_of_range is not None:
            return out_of_range

        self.write_log_row()
        self.ll_tick += 1
        if self.debug_print_period_steps > 0 and self.ll_tick % self.debug_print_period_steps == 0:
            self.print_runtime_debug()
        return None

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    LOG_HEADER = (
        ["t_s", "ll_tick", "ee_target", "event"]
        + [f"base_cmd_{a}" for a in ("vx", "vy", "wz")]
        + [f"kp0_ref_{a}" for a in "xyz"] + ["yaw_ref", "pitch_ref", "roll_ref"]
        + [f"ee_cmd_plb_{i}" for i in range(9)]
        # measured gripperStator (Z1 FK) in base_link: position, local +X, local +Y
        + [f"ee_pos_base_{a}" for a in "xyz"]
        + [f"ee_xaxis_base_{a}" for a in "xyz"] + [f"ee_yaxis_base_{a}" for a in "xyz"]
        + [f"proj_gravity_{a}" for a in "xyz"] + [f"ang_vel_{a}" for a in "xyz"]
        + [f"wheel_qd_{i}" for i in range(4)] + [f"wheel_cmd_{i}" for i in range(4)]
        + [f"arm_q_{i}" for i in range(6)] + [f"arm_target_{i}" for i in range(6)]
        + ["ll_infer_ms"]
    )

    def open_log(self) -> None:
        if not self.log_enabled:
            return
        os.makedirs(self.log_dir, exist_ok=True)
        path = os.path.join(self.log_dir, time.strftime("transport_wbc_%Y%m%d_%H%M%S.csv"))
        self._log_file = open(path, "w", newline="")
        self._log_writer = csv.writer(self._log_file)
        self._log_writer.writerow(self.LOG_HEADER)
        print(f"[TWBC] log: {path}")

    def write_log_row(self) -> None:
        """One row per WBC step, after inference."""
        if self._log_writer is None:
            return
        try:
            ee_pos, ee_rot = self.measure_ee_in_base()
            ee_terms = ee_pos.tolist() + ee_rot[:, 0].tolist() + ee_rot[:, 1].tolist()
        except Exception:  # noqa: BLE001 - logging must never fault the run
            ee_terms = [float("nan")] * 9
        e = self.ee
        self._log_writer.writerow(
            [f"{time.monotonic() - self._t_start:.4f}", self.ll_tick,
             EE_TARGET_NAMES[e.current_target], e.last_event]
            + self.base_command.tolist() + e.ee_kp0_ref.tolist() + e.ee_ypr_ref.tolist()
            + e.ee_cmd_plb.tolist() + ee_terms
            + self.projected_gravity_b.tolist() + self.base_ang_vel_b.tolist()
            + self.b2w_joint_vel[12:16].tolist() + self.wheel_cmd.tolist()
            + np.asarray(self.z1.q, dtype=np.float64).tolist() + self.arm_target.tolist()
            + [round(self.ll_infer_ms, 3)]
        )
        if self.ll_tick % 50 == 0:
            self._log_file.flush()

    def close_log(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:  # noqa: BLE001
                pass
            self._log_file = None
            self._log_writer = None

    def print_runtime_debug(self) -> None:
        e = self.ee
        try:
            ee_pos, _ = self.measure_ee_in_base()
            ee_txt = np.array2string(ee_pos, precision=3)
        except Exception:  # noqa: BLE001
            ee_txt = "n/a"
        arm_err = float(np.max(np.abs(self.arm_target - np.asarray(self.z1.q, dtype=np.float32))))
        print(
            f"[TWBC] t={self.ll_tick * self.control_dt:7.2f}s tgt={EE_TARGET_NAMES[e.current_target]:5s} "
            f"base_cmd={np.round(self.base_command, 2)} kp0_ref={np.round(e.ee_kp0_ref, 3)} "
            f"ee_base(FK)={ee_txt} | max|arm_target-q|={arm_err:.3f} "
            f"wheel|cmd|max={np.max(np.abs(self.wheel_cmd)):.2f} | "
            f"WBC {self.ll_infer_ms:.2f}ms (max {self.ll_infer_ms_max:.2f})"
        )

    # ------------------------------------------------------------------
    # Actuation (transport sim2real, unchanged)
    # ------------------------------------------------------------------

    def send_b2w_cmd(self) -> None:
        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.lowcmd_publisher.Write(self.low_cmd)

    def _write_b2w_pose_cmd(self, target_b2w_pos_policy: np.ndarray, *, use_pd_gains: bool) -> None:
        target_hw = np.asarray(target_b2w_pos_policy, dtype=np.float32).reshape(16)[self.policy_to_hardware]
        kps_hw = self.kps_pd_hw if use_pd_gains else self.kps_rl_hw
        kds_hw = self.kds_pd_hw if use_pd_gains else self.kds_rl_hw
        for hw_idx in range(self.num_b2w_dof):
            motor = self.low_cmd.motor_cmd[hw_idx]
            is_leg = hw_idx in self.leg_hardware_indices
            motor.q = float(target_hw[hw_idx]) if is_leg else 0.0
            motor.dq = 0.0
            motor.kp = float(kps_hw[hw_idx])
            motor.kd = float(kds_hw[hw_idx])
            motor.tau = 0.0

    def _write_b2w_wbc_cmd(self) -> None:
        target_policy = self.default_b2w_pos_policy.copy()
        target_policy[self.leg_policy_indices] = self.leg_target
        target_hw = target_policy[self.policy_to_hardware]
        for hw_idx in range(self.num_b2w_dof):
            motor = self.low_cmd.motor_cmd[hw_idx]
            motor.kp = float(self.kps_rl_hw[hw_idx])
            motor.kd = float(self.kds_rl_hw[hw_idx])
            motor.tau = 0.0
            if hw_idx in self.leg_hardware_indices:
                motor.q = float(target_hw[hw_idx])
                motor.dq = 0.0
            else:
                motor.q = 0.0
                motor.dq = float(self.wheel_cmd[self.hardware_to_wheel_cmd[hw_idx]])

    def send_hardware_targets(self) -> None:
        """One 500-Hz tick: re-send the WBC targets to B2W and Z1."""
        self._write_b2w_wbc_cmd()
        self.send_b2w_cmd()
        self.z1.track_target_pd_runtime_once(
            q_target=self.arm_target.copy(),
            gripper_q_target_training=float(self.gripper_hold_pos),
            use_startup_gains=False,
        )

    # ------------------------------------------------------------------
    # Damping protection (transport sim2real, unchanged)
    # ------------------------------------------------------------------

    def _write_b2w_damping_cmd(self) -> None:
        for hw_idx in range(self.num_b2w_dof):
            motor = self.low_cmd.motor_cmd[hw_idx]
            motor.q = 0.0
            motor.dq = 0.0
            motor.kp = 0.0
            motor.kd = float(
                self.damping_kd_wheel if hw_idx in self.wheel_hardware_indices else self.damping_kd_b2w
            )
            motor.tau = 0.0

    def send_b2w_damping_once(self) -> None:
        self._write_b2w_damping_cmd()
        self.send_b2w_cmd()

    def send_z1_damping_once(self) -> None:
        """Hold-in-place; never forces a PASSIVE arm back into LOWCMD."""
        with self.z1._comm_lock:  # noqa: SLF001
            self.z1._send_arm_command_once(  # noqa: SLF001
                q_cmd=self.z1.q.copy(),
                gripper_q_cmd=float(self.z1.gripper_q),
                kp_cmd=self.damping_kp_z1,
                kd_cmd=self.damping_kd_z1,
                qd_cmd=np.zeros(6, dtype=np.float32),
                tau_cmd=np.zeros(6, dtype=np.float32),
            )

    def _move_legs_to_recovery_target(self) -> bool:
        self.read_b2w_state()
        start_leg = self.b2w_joint_pos[self.leg_policy_indices].copy()
        target_leg = self.leg_recovery_target.copy()
        num_steps = max(1, int(round(self.leg_recovery_duration_s / self.control_dt)))
        print(f"[RECOVERY] leg12 -> target over {self.leg_recovery_duration_s:.2f}s | arm untouched")
        deadline = time.perf_counter()
        for step in range(num_steps):
            alpha = float(step + 1) / float(num_steps)
            pose = np.zeros(self.num_b2w_dof, dtype=np.float32)
            pose[self.leg_policy_indices] = (1.0 - alpha) * start_leg + alpha * target_leg
            self._write_b2w_pose_cmd(pose, use_pd_gains=True)
            self.send_b2w_cmd()
            try:
                self.send_z1_damping_once()
            except Exception as exc:  # noqa: BLE001
                print(f"[RECOVERY][WARN] Z1 protection command failed: {exc!r}")
            deadline += self.control_dt
            sleep_until(deadline)
        self.read_b2w_state()
        error = float(np.max(np.abs(self.b2w_joint_pos[self.leg_policy_indices] - target_leg)))
        print(f"[RECOVERY] max_abs_err={error:.4f} rad (tol {self.leg_recovery_tolerance_rad:.4f})")
        return bool(np.isfinite(error) and error <= self.leg_recovery_tolerance_rad)

    def recover_legs(self) -> bool:
        print("\n" + "=" * 96 + "\n[RECOVERY] MANUAL LEG RECOVERY -- the arm is NOT moved.\n" + "=" * 96)
        try:
            self.read_robot_state()
            ok = self._move_legs_to_recovery_target()
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"[RECOVERY][ERROR] {exc!r}")
            return False
        print("[RECOVERY] SUCCESS." if ok else "[RECOVERY] FAILED.", "The policy will NOT resume.")
        return ok

    def enter_damping_protection_mode(self, reason: str) -> None:
        print("\n" + "!" * 96)
        print(f"[TWBC][PROTECT] {reason}")
        print("[TWBC][PROTECT] B2W: kp=0, high kd. Z1: hold q, high kd.")
        if self.leg_recovery_enabled:
            print("[TWBC][PROTECT] Release A, then press A to fold the legs down.")
        print("[TWBC][PROTECT] Press Ctrl-C to quit.")
        print("!" * 96 + "\n")
        recovery_armed = self.remote_controller.button[KeyMap.A] != 1
        counter = 0
        try:
            while True:
                loop_start = time.perf_counter()
                for label, action in (
                    ("sensor read", self.read_robot_state),
                    ("B2W damping", self.send_b2w_damping_once),
                    ("Z1 damping", self.send_z1_damping_once),
                ):
                    try:
                        action()
                    except Exception as exc:  # noqa: BLE001
                        print(f"[PROTECT][WARN] {label} failed: {exc!r}")
                if self.leg_recovery_enabled:
                    pressed = self.remote_controller.button[KeyMap.A] == 1
                    if not recovery_armed:
                        if not pressed:
                            recovery_armed = True
                            print("[PROTECT] A released; leg recovery armed.")
                    elif pressed:
                        recovery_armed = False
                        self.recover_legs()
                        loop_start = time.perf_counter()
                if counter % max(1, self.damping_print_period) == 0:
                    print(f"[PROTECT] active | z1_fsm={self.z1.get_fsm_state()} | "
                          f"recovery_armed={int(recovery_armed)}")
                counter += 1
                sleep_until(loop_start + self.control_dt)
        except KeyboardInterrupt:
            print("[TWBC][PROTECT] Ctrl-C received.")

    def send_exit_damping_once(self) -> None:
        for action in (self.read_robot_state, self.send_b2w_damping_once, self.send_z1_damping_once):
            try:
                action()
            except Exception as exc:  # noqa: BLE001
                print(f"[EXIT][WARN] {exc!r}")

    # ------------------------------------------------------------------
    # Startup (transport sequence without the mocap / puck gates)
    # ------------------------------------------------------------------

    def _hold_arm_default_lowcmd(self) -> None:
        self.z1.hold_pose_lowcmd(
            self.default_arm_pos.copy(), self.z1.gripper_training_to_sdk(self.gripper_hold_pos)
        )

    def zero_torque_state(self) -> None:
        from utils.command_helper import create_zero_cmd  # noqa: PLC0415

        print("[TWBC] Zero torque. Press START to continue.")
        while self.remote_controller.button[KeyMap.start] != 1:
            create_zero_cmd(self.low_cmd)
            self.send_b2w_cmd()
            time.sleep(self.control_dt)

    def move_arm_to_default(self) -> None:
        print("[TWBC] Moving the arm to DEFAULT (gripper held at the training position)...")
        self.z1.move_to_pose_official(
            target_q=self.default_arm_pos.copy(),
            target_gripper=self.z1.gripper_training_to_sdk(self.gripper_hold_pos),
            duration_s=float(self.cfg["arm_default_transition_s"]),
            step_callback=None,
        )
        self.z1.read_state()
        print(f"[TWBC] Arm at DEFAULT, max err={np.max(np.abs(self.z1.q - self.default_arm_pos)):.4f} rad.")

    def hold_arm_default_until_A(self) -> None:
        from utils.command_helper import create_zero_cmd  # noqa: PLC0415

        print("[TWBC] Holding arm DEFAULT. Press A to stand up.")
        while self.remote_controller.button[KeyMap.A] != 1:
            create_zero_cmd(self.low_cmd)
            self.send_b2w_cmd()
            self._hold_arm_default_lowcmd()
            time.sleep(self.control_dt)
        while self.remote_controller.button[KeyMap.A] == 1:  # require release
            create_zero_cmd(self.low_cmd)
            self.send_b2w_cmd()
            self._hold_arm_default_lowcmd()
            time.sleep(self.control_dt)

    def move_b2w_to_pose(self, target_b2w_pos_policy: np.ndarray, duration_s: float) -> None:
        target = np.asarray(target_b2w_pos_policy, dtype=np.float32).reshape(16)
        num_steps = max(1, int(round(duration_s / self.control_dt)))
        start_hw = np.array([self.low_state.motor_state[i].q for i in range(self.num_b2w_dof)], dtype=np.float32)
        start_policy = start_hw[self.hardware_to_policy]
        deadline = time.perf_counter()
        for step in range(num_steps):
            alpha = float(step + 1) / float(num_steps)
            self._write_b2w_pose_cmd((1.0 - alpha) * start_policy + alpha * target, use_pd_gains=True)
            self.send_b2w_cmd()
            self._hold_arm_default_lowcmd()
            deadline += self.control_dt
            sleep_until(deadline)

    def hold_default_until_A(self) -> None:
        """Hold DEFAULT (stiff startup gains) until A enables the WBC."""
        print("[TWBC] Holding DEFAULT. Press A to ENABLE the transport WBC.")
        last_print = 0.0
        while self.remote_controller.button[KeyMap.A] != 1:
            self._write_b2w_pose_cmd(self.default_b2w_pos_policy, use_pd_gains=True)
            self.send_b2w_cmd()
            self._hold_arm_default_lowcmd()
            self.read_robot_state()
            now = time.monotonic()
            if now - last_print >= self.status_print_s:
                last_print = now
                try:
                    ee_pos, _ = self.measure_ee_in_base()
                    ee_txt = np.array2string(ee_pos, precision=4)
                except Exception as exc:  # noqa: BLE001
                    ee_txt = f"n/a ({exc!r})"
                print(f"[READY-WAIT] proj_g={np.round(self.projected_gravity_b, 3)} "
                      f"ee_base(FK)={ee_txt}")
            time.sleep(self.control_dt)
        print("[TWBC] ENABLED by operator.")

    def settle_on_runtime_gains(self) -> None:
        num_ticks = int(round(self.runtime_settle_s * self.hardware_hz))
        t0 = time.perf_counter()
        for tick in range(num_ticks):
            self._write_b2w_pose_cmd(self.default_b2w_pos_policy, use_pd_gains=False)
            self.send_b2w_cmd()
            self.z1.track_target_pd_runtime_once(
                q_target=self.default_arm_pos.copy(),
                gripper_q_target_training=float(self.gripper_hold_pos),
                use_startup_gains=False,
            )
            sleep_until(t0 + (tick + 1) * self.hardware_dt)

    # ------------------------------------------------------------------
    # Control loop / run
    # ------------------------------------------------------------------

    def policy_loop(self) -> str:
        """500-Hz hardware loop with the WBC on a decimation."""
        print(
            f"[TWBC] Main loop | references {1.0 / self.reference_dt:g} Hz -> WBC 50 Hz -> "
            f"hardware {self.hardware_hz:g} Hz. Sticks = base command, D-pad = EE target, "
            "SELECT = damping protection."
        )
        deadline = time.perf_counter()
        tick = 0
        while True:
            if tick % self.hardware_ticks_per_wbc_step == 0:
                reason = self.wbc_step()
                if reason is not None:
                    return reason
            self.send_hardware_targets()
            deadline += self.hardware_dt
            now = time.perf_counter()
            if deadline < now - self.control_dt:
                print("[TIMING][WARN] hardware loop overrun; re-anchoring.")
                deadline = now + self.hardware_dt
            elif deadline > now:
                time.sleep(deadline - now)
            tick += 1

    def print_banner(self) -> None:
        e = self.ee
        print("=" * 100)
        print("B2WZ1 TRANSPORT WBC ONLY (no HL policy) -> REAL ROBOT")
        print("=" * 100)
        print(f"WBC policy  : {self.low_policy_path}")
        print("UAN         : NOT LOADED (simulation-only); Z1 firmware POSITION_PD")
        print(f"Z1 gains    : Kp={np.round(self.z1_kp_effective, 3)} Kd={np.round(self.z1_kd_effective, 3)}")
        print(f"EE command  : canonical HIGH/LOW/LEFT/RIGHT, orientation = training HIGH "
              f"ypr={np.round(self.training_high_ypr.astype(np.float64), 4).tolist()}")
        print(f"              HIGH kp0={np.round(self.training_high_kp0.astype(np.float64), 4).tolist()} | others "
              f"{np.round(e.canonical_positions[1:].astype(np.float64), 3).tolist()}")
        print(f"References  : {1.0 / self.reference_dt:g} Hz | transitions {e.fast_steps * self.reference_dt:.2f}s "
              f"(LOW {e.low_steps * self.reference_dt:.2f}s) min-jerk | min switch interval "
              f"{e.min_switch_steps * self.reference_dt:.2f}s")
        print(f"Operator    : base sticks x{np.round(self.command_scale.astype(np.float64), 3).tolist()} "
              f"(clip {np.round(self.base_ref_ranges.astype(np.float64), 3).tolist()}); "
              "D-pad up/down/left/right = HIGH/LOW/LEFT/RIGHT")
        print(f"Log         : {self.log_dir if self.log_enabled else 'OFF'}")
        print("=" * 100)

    def run(self) -> None:
        protection_reason: Optional[str] = None
        try:
            self.print_banner()
            from utils.command_helper import InitLowCmd  # noqa: PLC0415

            self.wait_for_low_state()
            InitLowCmd(self.low_cmd)
            self.z1.connect()
            self.read_robot_state()

            self.zero_torque_state()
            self.move_arm_to_default()
            self.hold_arm_default_until_A()
            self.move_b2w_to_pose(self.squat_b2w_pos_policy, float(self.cfg["squat_transition_s"]))
            self.move_b2w_to_pose(self.default_b2w_pos_policy, float(self.cfg["default_transition_s"]))
            self.hold_default_until_A()
            self.settle_on_runtime_gains()
            self.initialize_policy_state_and_history()
            self.open_log()
            protection_reason = self.policy_loop()
        except KeyboardInterrupt:
            print("[TWBC] KeyboardInterrupt received.")
        except Exception as exc:  # noqa: BLE001 - any fault must reach protection
            protection_reason = f"{type(exc).__name__}: {exc}"
            print(f"[TWBC][ERROR] {protection_reason}")
        finally:
            self.close_log()
            if protection_reason is not None:
                self.enter_damping_protection_mode(protection_reason)
            else:
                self.send_exit_damping_once()
            print("[TWBC] Exit.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="B2WZ1 transport WBC only (canonical EE poses + stick base velocity), real robot."
    )
    parser.add_argument("net", type=str, help="Unitree network interface, e.g. enxa0cec819e15f")
    parser.add_argument(
        "config", type=str, nargs="?",
        default="deploy/configs/b2wz1_hl_transport_wbc.yaml",
        help="Path to the deployment YAML.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate the YAML, the ONNX shape and the Z1 gains; open no robot connection.",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    problems = validate_wbc_setup(cfg)
    if problems:
        print("[TWBC] Setup invalid -- nothing was started:\n  - " + "\n  - ".join(problems))
        sys.exit(2)

    if args.dry_run:
        controller = B2WZ1TransportWBCController(cfg_path=args.config, connect_dds=False)
        controller.print_banner()
        print("[TWBC][dry-run] config, WBC ONNX and Z1 gain alignment are valid; no robot I/O opened.")
        return

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize  # noqa: PLC0415

    sys.setswitchinterval(5e-4)
    ChannelFactoryInitialize(0, args.net)
    B2WZ1TransportWBCController(cfg_path=args.config).run()


if __name__ == "__main__":
    main()
