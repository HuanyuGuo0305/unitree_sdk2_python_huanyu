#!/usr/bin/env python3
"""
Real-robot deployment for the B2W + Z1 low-level WBC policy trained with UAN,
with the end-effector position TELEOPERATED from the keyboard.

Identical to b2wz1_wbc_uan.py (same WBC, same 500/50 Hz loop, same startup
gates, same remote base-velocity command, same protection), except for where
the 9-D EE keypoint command (PLB frame) comes from:

  * b2wz1_wbc_uan.py        : random sample-and-hold from a keypoint dataset.
  * this script             : the EE pose MEASURED when the RL policy starts
                              (Z1 FK + IMU roll/pitch + nominal_base_height),
                              then its position is moved from the keyboard.
                              The orientation stays the initial one for the
                              whole run (kp1 - kp0 and kp2 - kp0 are frozen).

Keyboard (read from the terminal running this script; PLB axes, i.e. the
yaw-only base frame: +x forward, +y left, +z up):

    w / s   up / down          (+z / -z)
    a / d   left / right       (+y / -y)
    q / e   forward / back     (+x / -x)
    r       back to the initial EE position

Each key press moves the goal by ee_teleop_step_m (holding a key auto-repeats).
The commanded position follows the goal at <= ee_teleop_max_speed_mps, never
lags it by more than ee_teleop_max_lead_m per axis, and stays inside the
ee_teleop_pos_min/max box (PLB). Ctrl-C works as usual.

Important:
  * UAN is NOT deployed on the real robot.
  * The WBC policy runs at 50 Hz.
  * B2W lowcmd and Z1 lowcmd are refreshed at 500 Hz.
  * Z1 receives position targets through its firmware position-PD loop.
  * There is NO arm target rate limiter.
  * No mocap: PLB height uses the constant nominal_base_height. An error in it
    only offsets the EE height of the whole run by the same amount.

Control path:
    WBC ONNX -> arm q_des @ 50 Hz
             -> zero-order hold @ 500 Hz
             -> Z1 firmware position PD
             -> real Z1

The firmware gains are audited against the training-space gains using Unitree's
documented communication scaling:
    Kp_effective = kp_fw * 25.6
    Kd_effective = kd_fw * 0.0128
"""

from __future__ import annotations

import argparse
import os
import queue
import select
import sys
import termios
import threading
import time
import tty
from collections import deque
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import onnxruntime as ort
import yaml


_DEPLOY_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_DEPLOY_DIR, ".."))
for _p in (_PROJECT_ROOT, _DEPLOY_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


from utils.remote_controller import KeyMap, RemoteController

POS_STOP_F = 2.146e9
VEL_STOP_F = 16000.0


def _resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(_PROJECT_ROOT, path))


def _sleep_until(deadline: float) -> float:
    now = time.perf_counter()
    dt = deadline - now
    if dt > 0.0:
        time.sleep(dt)
    return max(0.0, time.perf_counter() - deadline)


def quat_rotate_inverse_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v from world to body by inverse unit quaternion q=[w,x,y,z]."""
    q = np.asarray(q, dtype=np.float64).reshape(4)
    v = np.asarray(v, dtype=np.float64).reshape(3)
    n = np.linalg.norm(q)
    if n < 1e-12:
        raise RuntimeError("Invalid IMU quaternion norm.")
    q = q / n
    w = q[0]
    xyz = q[1:4]
    # inverse rotation R(q)^T v
    return (
        v * (2.0 * w * w - 1.0)
        - 2.0 * w * np.cross(xyz, v)
        + 2.0 * xyz * np.dot(xyz, v)
    ).astype(np.float32)


class KeyboardEETeleopPLB:
    """Keyboard-teleoperated EE keypoint command in the PLB frame.

    The orientation is frozen at reset: kp1 - kp0 and kp2 - kp0 keep their
    initial values, so only kp0 (the gripperStator position) moves.

        goal  : moved by `step_m` per key press, clipped to the position box
                and to `max_lead_m` (per axis) around the current command;
        kp0   : follows the goal at <= `max_speed_mps` (straight line).

    Pure logic, no I/O: the same class drives the sim2sim check.
    """

    # key -> (PLB axis, sign). PLB: +x forward, +y left, +z up.
    KEY_AXES = {
        "w": (2, +1.0), "s": (2, -1.0),
        "a": (1, +1.0), "d": (1, -1.0),
        "q": (0, +1.0), "e": (0, -1.0),
    }
    RESET_KEY = "r"

    def __init__(
        self,
        policy_dt: float,
        step_m: float,
        max_speed_mps: float,
        max_lead_m: float,
        pos_min,
        pos_max,
    ):
        self.policy_dt = float(policy_dt)
        self.step_m = float(step_m)
        self.max_speed_mps = float(max_speed_mps)
        self.max_lead_m = float(max_lead_m)
        self.pos_min_cfg = np.asarray(pos_min, dtype=np.float32).reshape(3)
        self.pos_max_cfg = np.asarray(pos_max, dtype=np.float32).reshape(3)
        if not (self.step_m > 0.0 and self.max_speed_mps > 0.0 and self.max_lead_m > 0.0):
            raise ValueError("ee_teleop_step_m, _max_speed_mps and _max_lead_m must be > 0.")
        if self.max_lead_m < self.step_m:
            raise ValueError("ee_teleop_max_lead_m must be >= ee_teleop_step_m.")
        if np.any(self.pos_min_cfg >= self.pos_max_cfg):
            raise ValueError("ee_teleop_pos_min must be < ee_teleop_pos_max on every axis.")

        self.initial_kp0 = np.zeros(3, dtype=np.float32)
        self.kp1_offset = np.zeros(3, dtype=np.float32)
        self.kp2_offset = np.zeros(3, dtype=np.float32)
        self.pos_min = self.pos_min_cfg.copy()
        self.pos_max = self.pos_max_cfg.copy()
        self.box_expanded = False
        self.goal = np.zeros(3, dtype=np.float32)
        self.kp0 = np.zeros(3, dtype=np.float32)

    def reset(self, initial_kps_plb: np.ndarray):
        kps = np.asarray(initial_kps_plb, dtype=np.float32).reshape(9)
        if not np.all(np.isfinite(kps)):
            raise RuntimeError(f"Non-finite initial EE keypoints: {kps}")
        self.initial_kp0 = kps[0:3].copy()
        self.kp1_offset = (kps[3:6] - kps[0:3]).astype(np.float32)
        self.kp2_offset = (kps[6:9] - kps[0:3]).astype(np.float32)
        # The initial pose must stay reachable with 'r': widen the box to it.
        self.pos_min = np.minimum(self.pos_min_cfg, self.initial_kp0)
        self.pos_max = np.maximum(self.pos_max_cfg, self.initial_kp0)
        self.box_expanded = bool(
            np.any(self.pos_min != self.pos_min_cfg) or np.any(self.pos_max != self.pos_max_cfg)
        )
        self.goal = self.initial_kp0.copy()
        self.kp0 = self.initial_kp0.copy()

    def apply_key(self, key: str) -> Optional[str]:
        """Apply one key press. Returns a short event string, or None if ignored."""
        k = key.lower()
        if k == self.RESET_KEY:
            self.goal = self.initial_kp0.copy()
            return "reset -> initial EE position"
        if k not in self.KEY_AXES:
            return None
        axis, sign = self.KEY_AXES[k]
        goal = self.goal.copy()
        goal[axis] += np.float32(sign * self.step_m)
        goal = np.clip(goal, self.pos_min, self.pos_max)
        goal = self.kp0 + np.clip(goal - self.kp0, -self.max_lead_m, self.max_lead_m)
        self.goal = goal.astype(np.float32)
        return f"'{k}' {'xyz'[axis]}{'+' if sign > 0 else '-'}"

    def update(self) -> np.ndarray:
        """Advance one policy step and return the 9-D command."""
        delta = (self.goal - self.kp0).astype(np.float64)
        dist = float(np.linalg.norm(delta))
        max_step = self.max_speed_mps * self.policy_dt
        if dist > max_step:
            delta *= max_step / dist
        self.kp0 = (self.kp0 + delta).astype(np.float32)
        return self.command

    @property
    def command(self) -> np.ndarray:
        kp0 = self.kp0
        return np.concatenate(
            [kp0, kp0 + self.kp1_offset, kp0 + self.kp2_offset]
        ).astype(np.float32)

    @property
    def offset(self) -> np.ndarray:
        """Current command position minus the initial one (PLB)."""
        return (self.kp0 - self.initial_kp0).astype(np.float32)


class TerminalKeyReader:
    """Single-keypress reader on stdin (same as b2w_mocap_root_calibration.py).

    A background thread reads the terminal in cbreak mode and queues the keys;
    the control loop drains the queue without ever blocking. cbreak leaves
    ISIG enabled, so Ctrl-C still raises KeyboardInterrupt. ANSI escape
    sequences (arrow keys, ...) are dropped.
    """

    def __init__(self) -> None:
        self.enabled = sys.stdin.isatty()
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._fd = sys.stdin.fileno() if self.enabled else -1
        self._saved: Optional[list] = None

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._saved = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        # Drop anything typed during the startup gates.
        termios.tcflush(self._fd, termios.TCIFLUSH)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="ee-teleop-keys", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._saved is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
            self._saved = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                ready, _, _ = select.select([self._fd], [], [], 0.1)
            except (OSError, ValueError):
                return
            if not ready:
                continue
            try:
                chunk = os.read(self._fd, 64)
            except OSError:
                return
            if not chunk:
                return
            self._push(chunk.decode("utf-8", "ignore"))

    def _push(self, text: str) -> None:
        i = 0
        while i < len(text):
            char = text[i]
            if char != "\x1b":
                self._queue.put(char)
                i += 1
                continue
            if i == len(text) - 1:
                return  # bare Escape: ignored
            i += 1
            if i < len(text) and text[i] in "[O":
                i += 1
                while i < len(text) and not ("@" <= text[i] <= "~"):
                    i += 1
            i += 1

    def drain(self) -> List[str]:
        keys: List[str] = []
        while True:
            try:
                keys.append(self._queue.get_nowait())
            except queue.Empty:
                return keys


@dataclass
class B2WState:
    leg_q_policy: np.ndarray
    leg_qd_policy: np.ndarray
    wheel_qd_policy: np.ndarray
    imu_quat_wxyz: np.ndarray
    imu_gyro: np.ndarray


class B2WLowLevel:
    """
    Thin B2W low-level DDS adapter.

    Policy-space joint order is intentionally explicit and configured by motor
    indices in YAML. This avoids silently assuming that SDK motor order equals
    the policy/IsaacLab order.
    """

    def __init__(self, cfg: dict, interface: str = None):
        self.cfg = cfg
        b = cfg["b2w"]

        self.interface = str(interface) if interface else str(b["network_interface"])
        self.remote_controller = RemoteController()
        self.lowcmd_topic = str(b.get("lowcmd_topic", "rt/lowcmd"))
        self.lowstate_topic = str(b.get("lowstate_topic", "rt/lowstate"))
        self.release_motion_service = bool(b.get("release_motion_service", True))

        self.leg_idx = np.asarray(b["policy_leg_motor_indices"], dtype=np.int32)
        self.wheel_idx = np.asarray(b["policy_wheel_motor_indices"], dtype=np.int32)

        self.leg_kp = np.asarray(b["leg_kp"], dtype=np.float32)
        self.leg_kd = np.asarray(b["leg_kd"], dtype=np.float32)

        # Stiffer gains for the startup ramp and the operator-hold gates: the
        # training-aligned RL gains are too soft to lift the robot into the
        # default pose cleanly. Falls back to the RL gains if unset.
        self.leg_kp_startup = np.asarray(
            b.get("leg_kp_startup", b["leg_kp"]), dtype=np.float32
        )
        self.leg_kd_startup = np.asarray(
            b.get("leg_kd_startup", b["leg_kd"]), dtype=np.float32
        )
        self.wheel_kd = np.asarray(b["wheel_kd"], dtype=np.float32)
        self.wheel_vel_limit = np.asarray(b["wheel_velocity_limits"], dtype=np.float32)

        if self.leg_idx.shape != (12,):
            raise ValueError("b2w.policy_leg_motor_indices must contain 12 entries.")
        if self.wheel_idx.shape != (4,):
            raise ValueError("b2w.policy_wheel_motor_indices must contain 4 entries.")
        if len(set(self.leg_idx.tolist() + self.wheel_idx.tolist())) != 16:
            raise ValueError("B2W leg/wheel motor indices must be unique.")
        if np.any(self.leg_idx < 0) or np.any(self.leg_idx >= 20):
            raise ValueError("B2W leg motor index out of [0,19].")
        if np.any(self.wheel_idx < 0) or np.any(self.wheel_idx >= 20):
            raise ValueError("B2W wheel motor index out of [0,19].")

        for name, arr, shape in [
            ("leg_kp", self.leg_kp, (12,)),
            ("leg_kd", self.leg_kd, (12,)),
            ("wheel_kd", self.wheel_kd, (4,)),
            ("wheel_velocity_limits", self.wheel_vel_limit, (4,)),
        ]:
            if arr.shape != shape:
                raise ValueError(f"b2w.{name} must have shape {shape}, got {arr.shape}")

        self.low_state = None
        self.low_cmd = None
        self.publisher = None
        self.subscriber = None
        self.crc = None
        self._sdk = None

    def connect(self):
        # Lazy imports allow --dry-run on a machine without the robot SDK.
        from unitree_sdk2py.core.channel import (
            ChannelPublisher,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self._sdk = {
            "ChannelPublisher": ChannelPublisher,
            "ChannelSubscriber": ChannelSubscriber,
            "LowCmd_": LowCmd_,
            "LowState_": LowState_,
        }

        self.low_cmd = unitree_go_msg_dds__LowCmd_()
        self.low_cmd.head[0] = 0xFE
        self.low_cmd.head[1] = 0xEF
        self.low_cmd.level_flag = 0xFF
        self.low_cmd.gpio = 0

        for i in range(20):
            mc = self.low_cmd.motor_cmd[i]
            mc.mode = 0x01
            mc.q = POS_STOP_F
            mc.kp = 0.0
            mc.dq = VEL_STOP_F
            mc.kd = 0.0
            mc.tau = 0.0

        self.crc = CRC()

        self.publisher = ChannelPublisher(self.lowcmd_topic, LowCmd_)
        self.publisher.Init()

        self.subscriber = ChannelSubscriber(self.lowstate_topic, LowState_)
        self.subscriber.Init(self._lowstate_handler, 10)

        deadline = time.time() + float(self.cfg["b2w"].get("state_timeout_s", 5.0))
        while self.low_state is None and time.time() < deadline:
            time.sleep(0.01)
        if self.low_state is None:
            raise RuntimeError(f"No B2W lowstate received on {self.lowstate_topic}")

        if self.release_motion_service:
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
                MotionSwitcherClient,
            )
            msc = MotionSwitcherClient()
            msc.SetTimeout(5.0)
            msc.Init()
            status, result = msc.CheckMode()
            while result.get("name", ""):
                print(f"[B2W] releasing active motion service: {result}")
                ret = msc.ReleaseMode()
                if ret != 0:
                    raise RuntimeError(f"MotionSwitcher ReleaseMode failed: {ret}")
                time.sleep(1.0)
                status, result = msc.CheckMode()

        print("[B2W] low-level DDS connected.")
        print(f"[B2W] policy leg motor indices  : {self.leg_idx.tolist()}")
        print(f"[B2W] policy wheel motor indices: {self.wheel_idx.tolist()}")

    def _lowstate_handler(self, msg):
        self.low_state = msg
        self.remote_controller.set(msg.wireless_remote)

    def get_state(self) -> B2WState:
        if self.low_state is None:
            raise RuntimeError("B2W lowstate not available.")

        ms = self.low_state.motor_state
        leg_q = np.array([ms[int(i)].q for i in self.leg_idx], dtype=np.float32)
        leg_qd = np.array([ms[int(i)].dq for i in self.leg_idx], dtype=np.float32)
        wheel_qd = np.array([ms[int(i)].dq for i in self.wheel_idx], dtype=np.float32)

        imu = self.low_state.imu_state
        quat = np.asarray(imu.quaternion, dtype=np.float32).reshape(4)
        gyro = np.asarray(imu.gyroscope, dtype=np.float32).reshape(3)

        return B2WState(
            leg_q_policy=leg_q,
            leg_qd_policy=leg_qd,
            wheel_qd_policy=wheel_qd,
            imu_quat_wxyz=quat,
            imu_gyro=gyro,
        )

    def send_zero(self):
        """Zero-torque B2W command: keeps the lowcmd stream alive without holding.

        Used by the startup gates, where the legs must stay compliant while we
        wait on the operator.
        """
        if self.low_cmd is None or self.publisher is None:
            raise RuntimeError("B2W low-level interface is not connected.")

        for motor_idx in list(self.leg_idx) + list(self.wheel_idx):
            mc = self.low_cmd.motor_cmd[int(motor_idx)]
            mc.mode = 0x01
            mc.q = 0.0
            mc.kp = 0.0
            mc.dq = 0.0
            mc.kd = 0.0
            mc.tau = 0.0

        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.publisher.Write(self.low_cmd)

    def send_damping(self, kd_leg: float, kd_wheel: float):
        """Damping-protection command: kp=0, zero targets, high kd on every joint."""
        if self.low_cmd is None or self.publisher is None:
            raise RuntimeError("B2W low-level interface is not connected.")

        wheel_set = set(int(i) for i in self.wheel_idx)
        for motor_idx in list(self.leg_idx) + list(self.wheel_idx):
            mc = self.low_cmd.motor_cmd[int(motor_idx)]
            mc.mode = 0x01
            mc.q = 0.0
            mc.kp = 0.0
            mc.dq = 0.0
            mc.kd = float(kd_wheel if int(motor_idx) in wheel_set else kd_leg)
            mc.tau = 0.0

        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.publisher.Write(self.low_cmd)

    def send(
        self,
        leg_q_target_policy: np.ndarray,
        wheel_dq_target_policy: np.ndarray,
        use_startup_gains: bool = False,
    ):
        if self.low_cmd is None or self.publisher is None:
            raise RuntimeError("B2W low-level interface is not connected.")

        leg_kp = self.leg_kp_startup if use_startup_gains else self.leg_kp
        leg_kd = self.leg_kd_startup if use_startup_gains else self.leg_kd

        leg_q_target_policy = np.asarray(leg_q_target_policy, dtype=np.float32).reshape(12)
        wheel_dq_target_policy = np.asarray(wheel_dq_target_policy, dtype=np.float32).reshape(4)
        wheel_dq_target_policy = np.clip(
            wheel_dq_target_policy, -self.wheel_vel_limit, self.wheel_vel_limit
        )

        # Position-PD legs.
        for j, motor_idx in enumerate(self.leg_idx):
            mc = self.low_cmd.motor_cmd[int(motor_idx)]
            mc.mode = 0x01
            mc.q = float(leg_q_target_policy[j])
            mc.kp = float(leg_kp[j])
            mc.dq = 0.0
            mc.kd = float(leg_kd[j])
            mc.tau = 0.0

        # Velocity-PD wheels.
        for j, motor_idx in enumerate(self.wheel_idx):
            mc = self.low_cmd.motor_cmd[int(motor_idx)]
            mc.mode = 0x01
            mc.q = 0.0
            mc.kp = 0.0
            mc.dq = float(wheel_dq_target_policy[j])
            mc.kd = float(self.wheel_kd[j])
            mc.tau = 0.0

        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.publisher.Write(self.low_cmd)


class WBCUANSim2Real:
    def __init__(self, cfg_path: str, mode: str, dry_run: bool = False, net: str = None):
        self.cfg_path = os.path.abspath(cfg_path)
        self.net = net
        with open(self.cfg_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        self.mode = mode
        self.dry_run = dry_run

        # A-button kill switch; armed only after A is seen released once.
        self._kill_armed = False

        # Explicitly reject stale deployment semantics.
        if "uan_model_path" in self.cfg:
            raise ValueError(
                "uan_model_path must not exist in real deployment config. "
                "UAN is simulation-only."
            )
        if "enable_arm_target_rate_limit" in self.cfg or "arm_target_rate_limit" in self.cfg:
            raise ValueError(
                "Arm target rate limiter keys are not allowed: current WBC training "
                "uses plain JointPositionActionCfg."
            )
        if "ee_command_path" in self.cfg:
            raise ValueError(
                "ee_command_path must not exist in the teleop config: the EE command "
                "comes from the keyboard (use b2wz1_wbc_uan.py for dataset sampling)."
            )

        self.policy_path = _resolve_path(self.cfg["policy_path"])

        self.control_hz = float(self.cfg.get("control_hz", 500.0))
        self.policy_hz = float(self.cfg.get("policy_hz", 50.0))
        self.control_dt = 1.0 / self.control_hz
        self.policy_dt = 1.0 / self.policy_hz
        ratio = self.control_hz / self.policy_hz
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError("control_hz / policy_hz must be an integer.")
        self.policy_decimation = int(round(ratio))

        self.history_length = int(self.cfg["history_length"])
        self.obs_dim_per_step = int(self.cfg["obs_dim_per_step"])
        self.obs_dim = int(self.cfg["obs_dim"])
        self.action_dim = int(self.cfg["action_dim"])

        if self.history_length != 5 or self.obs_dim_per_step != 80 or self.obs_dim != 400:
            raise ValueError("Expected WBC observation layout: history=5, 80/step, 400 total.")
        if self.action_dim != 22:
            raise ValueError("Expected WBC action_dim=22.")

        self.base_command = np.asarray(self.cfg["base_command"], dtype=np.float32).reshape(3)

        # Remote-driven base velocity command (vx, vy, wz), matching
        # b2wz1_locomanipulation_plb.py. base_command stays the fallback used
        # when the sticks are inside the deadband or the remote is disabled.
        self.use_remote_base_command = bool(
            self.cfg.get("use_remote_base_command", True)
        )
        self.command_scale = np.asarray(
            self.cfg.get("command_scale", [0.6, 0.6, 0.6]), dtype=np.float32
        ).reshape(3)
        self.command_deadband_lin = float(self.cfg.get("command_deadband_lin", 0.2))
        self.command_deadband_ang = float(self.cfg.get("command_deadband_ang", 0.2))

        # Policy-space order matches the working MuJoCo sim2sim:
        # legs = [FL,FR,RL,RR] hips, then thighs, then calves.
        self.default_leg = np.asarray(self.cfg["default_leg_pos_policy"], dtype=np.float32).reshape(12)
        # Startup squat pose (policy leg order), as in b2w_locomotion.py: the
        # legs go zero-torque -> squat -> default stand.
        self.squat_leg = np.asarray(self.cfg["squat_leg_pos_policy"], dtype=np.float32).reshape(12)
        self.default_arm = np.asarray(self.cfg["default_arm_pos"], dtype=np.float32).reshape(6)
        self.default_gripper = float(self.cfg.get("default_gripper_pos", 0.0))

        self.leg_action_scale = float(self.cfg["leg_action_scale"])
        self.arm_action_scale = np.asarray(self.cfg["arm_action_scale"], dtype=np.float32).reshape(6)
        self.wheel_action_scale = float(self.cfg["wheel_action_scale"])

        self.startup_hold_s = float(self.cfg.get("startup_hold_s", 1.0))
        self.startup_blend_s = float(self.cfg.get("startup_blend_s", 2.0))
        self.move_to_default_s = float(self.cfg.get("move_to_default_s", 3.0))
        self.squat_transition_s = float(self.cfg.get("squat_transition_s", 2.0))
        self.z1_runtime_settle_s = float(self.cfg.get("z1_runtime_settle_s", 0.5))

        self.arm_q_lower = np.asarray(self.cfg["arm_q_lower"], dtype=np.float32).reshape(6)
        self.arm_q_upper = np.asarray(self.cfg["arm_q_upper"], dtype=np.float32).reshape(6)

        self.gripper_hold_q = float(self.cfg.get("gripper_hold_q", self.default_gripper))

        self._configure_protection()

        # Verify Z1 firmware gains map EXACTLY to training-space nominal PD.
        self.arm_kp_fw = np.asarray(self.cfg["arm_kps_runtime"], dtype=np.float64).reshape(6)
        self.arm_kd_fw = np.asarray(self.cfg["arm_kds_runtime"], dtype=np.float64).reshape(6)
        self.arm_kp_train = np.asarray(self.cfg["arm_kp_training"], dtype=np.float64).reshape(6)
        self.arm_kd_train = np.asarray(self.cfg["arm_kd_training"], dtype=np.float64).reshape(6)

        kp_eff = self.arm_kp_fw * float(self.cfg.get("z1_kp_protocol_scale", 25.6))
        kd_eff = self.arm_kd_fw * float(self.cfg.get("z1_kd_protocol_scale", 0.0128))

        if not np.allclose(kp_eff, self.arm_kp_train, atol=1e-6, rtol=0.0):
            raise ValueError(
                f"Z1 Kp mismatch after protocol scaling:\n"
                f"  fw*25.6 = {kp_eff}\n"
                f"  training = {self.arm_kp_train}"
            )
        if not np.allclose(kd_eff, self.arm_kd_train, atol=1e-6, rtol=0.0):
            raise ValueError(
                f"Z1 Kd mismatch after protocol scaling:\n"
                f"  fw*0.0128 = {kd_eff}\n"
                f"  training = {self.arm_kd_train}"
            )

        # PLB keypoint geometry and the initial-pose measurement.
        self.ee_ground_z = float(self.cfg.get("ee_ground_z", 0.0))
        self.ee_kp_dx = float(self.cfg.get("ee_kp_dx", 0.30))
        self.ee_kp_dz = float(self.cfg.get("ee_kp_dz", 0.30))
        self.nominal_base_height = float(self.cfg["nominal_base_height"])
        if not (0.3 < self.nominal_base_height < 1.0):
            raise ValueError(f"nominal_base_height={self.nominal_base_height} m is implausible.")

        self.teleop = KeyboardEETeleopPLB(
            policy_dt=self.policy_dt,
            step_m=float(self.cfg.get("ee_teleop_step_m", 0.01)),
            max_speed_mps=float(self.cfg.get("ee_teleop_max_speed_mps", 0.10)),
            max_lead_m=float(self.cfg.get("ee_teleop_max_lead_m", 0.05)),
            pos_min=self.cfg["ee_teleop_pos_min"],
            pos_max=self.cfg["ee_teleop_pos_max"],
        )
        self.key_reader: Optional[TerminalKeyReader] = None

        print("=" * 82)
        print("B2WZ1 WBC-UAN-trained policy | REAL ROBOT deployment | KEYBOARD EE TELEOP")
        print("=" * 82)
        print(f"Mode:              {self.mode}")
        print(f"Policy:            {self.policy_path}")
        print("EE command:        measured initial pose, keyboard position, fixed orientation")
        print("  keys:            w/s up/down | a/d left/right | q/e forward/back | r reset")
        print(
            f"  step / speed:    {self.teleop.step_m:.3f} m per key | "
            f"<= {self.teleop.max_speed_mps:.3f} m/s | lead <= {self.teleop.max_lead_m:.3f} m"
        )
        print(
            f"  box (PLB):       min {np.round(self.teleop.pos_min_cfg.astype(np.float64), 3).tolist()} "
            f"max {np.round(self.teleop.pos_max_cfg.astype(np.float64), 3).tolist()}"
        )
        print(f"  base height:     {self.nominal_base_height:.4f} m (nominal, no mocap)")
        print("UAN model:         NOT DEPLOYED (simulation-only)")
        print(f"Hardware loop:     {self.control_hz:.1f} Hz")
        print(f"WBC inference:     {self.policy_hz:.1f} Hz (every {self.policy_decimation} ticks)")
        print("Arm target RL:     NONE")
        print(f"Z1 kp_fw:          {self.arm_kp_fw}")
        print(f"Z1 kd_fw:          {self.arm_kd_fw}")
        print(f"Scaled Kp:         {kp_eff}")
        print(f"Scaled Kd:         {kd_eff}")
        print(f"Training Kp:       {self.arm_kp_train}")
        print(f"Training Kd:       {self.arm_kd_train}")
        print("Gain alignment:    PASS")
        print("=" * 82)

        if not os.path.isfile(self.policy_path):
            raise FileNotFoundError(f"Policy not found: {self.policy_path}")

        self.sess = ort.InferenceSession(
            self.policy_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name
        if self.sess.get_inputs()[0].shape[-1] != 400:
            raise RuntimeError(f"ONNX input shape mismatch: {self.sess.get_inputs()[0].shape}")
        if self.sess.get_outputs()[0].shape[-1] != 22:
            raise RuntimeError(f"ONNX output shape mismatch: {self.sess.get_outputs()[0].shape}")

        self.b2w: Optional[B2WLowLevel] = None
        self.z1 = None

        self.last_action = np.zeros(22, dtype=np.float32)
        self.leg_target = self.default_leg.copy()
        self.arm_target = self.default_arm.copy()
        self.wheel_cmd = np.zeros(4, dtype=np.float32)

        self._init_history_buffers()

    def _configure_protection(self):
        """Damping protection settings (same keys/semantics as the retrieval/transport sim2real)."""
        cfg = self.cfg
        self.damping_kd_b2w = float(cfg.get("damping_kd_b2w", 150.0))
        self.damping_kd_wheel = float(cfg.get("damping_kd_wheel", 10.0))
        self.damping_kp_z1 = np.asarray(
            cfg.get("damping_kp_z1", [0.0] * 6), dtype=np.float32
        ).reshape(6)
        self.damping_kd_z1 = np.asarray(
            cfg.get("damping_kd_z1", [2000.0] * 6), dtype=np.float32
        ).reshape(6)
        self.damping_print_period = int(cfg.get("damping_print_period", 100))
        self.leg_recovery_enabled = bool(cfg.get("damping_leg_recovery_enabled", True))
        self.leg_recovery_duration_s = float(cfg.get("damping_recover_leg_duration_s", 4.0))
        self.leg_recovery_tolerance_rad = float(
            cfg.get("damping_recover_leg_tolerance_rad", 0.15)
        )
        # Policy-space leg order (same as default_leg_pos_policy).
        self.leg_recovery_target = np.asarray(
            cfg.get(
                "damping_recover_leg_target",
                [0.1, -0.1, 0.1, -0.1] + [1.57] * 4 + [-2.65] * 4,
            ),
            dtype=np.float32,
        ).reshape(12)
        if self.leg_recovery_duration_s <= 0.0 or self.leg_recovery_tolerance_rad <= 0.0:
            raise ValueError("damping_recover_leg_duration_s and _tolerance_rad must be > 0.")

    def _init_history_buffers(self):
        self.base_ang_vel_hist = deque(maxlen=self.history_length)
        self.projected_gravity_hist = deque(maxlen=self.history_length)
        self.base_cmd_hist = deque(maxlen=self.history_length)
        self.ee_cmd_hist = deque(maxlen=self.history_length)
        self.joint_pos_leg_hist = deque(maxlen=self.history_length)
        self.joint_pos_arm_hist = deque(maxlen=self.history_length)
        self.joint_vel_leg_hist = deque(maxlen=self.history_length)
        self.joint_vel_arm_hist = deque(maxlen=self.history_length)
        self.joint_vel_wheel_hist = deque(maxlen=self.history_length)
        self.last_action_hist = deque(maxlen=self.history_length)

    def _make_obs_parts(self, ee_cmd_plb: np.ndarray):
        assert self.b2w is not None and self.z1 is not None

        bs = self.b2w.get_state()
        self.z1.read_state()

        base_ang_vel = bs.imu_gyro.astype(np.float32)
        projected_gravity = quat_rotate_inverse_wxyz(
            bs.imu_quat_wxyz, np.array([0.0, 0.0, -1.0], dtype=np.float32)
        )

        leg_pos_rel = bs.leg_q_policy - self.default_leg
        arm_q = np.asarray(self.z1.q, dtype=np.float32).reshape(6)
        arm_qd = np.asarray(self.z1.qd, dtype=np.float32).reshape(6)
        arm_pos_rel = arm_q - self.default_arm

        return (
            base_ang_vel,
            projected_gravity,
            self.base_command.copy(),
            np.asarray(ee_cmd_plb, dtype=np.float32).reshape(9),
            leg_pos_rel.astype(np.float32),
            arm_pos_rel.astype(np.float32),
            bs.leg_qd_policy.astype(np.float32),
            arm_qd,
            bs.wheel_qd_policy.astype(np.float32),
            self.last_action.copy(),
        )

    def _append_parts(self, parts):
        (
            base_ang_vel,
            projected_gravity,
            base_cmd,
            ee_cmd,
            q_leg,
            q_arm,
            qd_leg,
            qd_arm,
            qd_wheel,
            last_action,
        ) = parts

        self.base_ang_vel_hist.append(base_ang_vel.copy())
        self.projected_gravity_hist.append(projected_gravity.copy())
        self.base_cmd_hist.append(base_cmd.copy())
        self.ee_cmd_hist.append(ee_cmd.copy())
        self.joint_pos_leg_hist.append(q_leg.copy())
        self.joint_pos_arm_hist.append(q_arm.copy())
        self.joint_vel_leg_hist.append(qd_leg.copy())
        self.joint_vel_arm_hist.append(qd_arm.copy())
        self.joint_vel_wheel_hist.append(qd_wheel.copy())
        self.last_action_hist.append(last_action.copy())

    def _initialize_history(self, ee_cmd_plb: np.ndarray):
        parts = self._make_obs_parts(ee_cmd_plb)
        for _ in range(self.history_length):
            self._append_parts(parts)

    def _obs_stack(self) -> np.ndarray:
        obs = np.concatenate(
            [
                np.asarray(self.base_ang_vel_hist).reshape(-1),
                np.asarray(self.projected_gravity_hist).reshape(-1),
                np.asarray(self.base_cmd_hist).reshape(-1),
                np.asarray(self.ee_cmd_hist).reshape(-1),
                np.asarray(self.joint_pos_leg_hist).reshape(-1),
                np.asarray(self.joint_pos_arm_hist).reshape(-1),
                np.asarray(self.joint_vel_leg_hist).reshape(-1),
                np.asarray(self.joint_vel_arm_hist).reshape(-1),
                np.asarray(self.joint_vel_wheel_hist).reshape(-1),
                np.asarray(self.last_action_hist).reshape(-1),
            ],
            dtype=np.float32,
        )
        if obs.shape != (self.obs_dim,):
            raise RuntimeError(f"Observation shape {obs.shape}, expected {(self.obs_dim,)}")
        if not np.all(np.isfinite(obs)):
            raise RuntimeError("Non-finite value in WBC observation.")
        return obs

    def _compute_blend(self, t: float) -> float:
        if t < self.startup_hold_s:
            return 0.0
        if t < self.startup_hold_s + self.startup_blend_s:
            return float((t - self.startup_hold_s) / max(self.startup_blend_s, 1e-6))
        return 1.0

    def _update_policy(self, ee_cmd_plb: np.ndarray, blend: float):
        parts = self._make_obs_parts(ee_cmd_plb)
        self._append_parts(parts)
        obs = self._obs_stack()

        if self.mode == "pd-stand":
            action = np.zeros(22, dtype=np.float32)
        else:
            action = self.sess.run(
                [self.output_name], {self.input_name: obs[None, :]}
            )[0][0].astype(np.float32)

        if action.shape != (22,) or not np.all(np.isfinite(action)):
            raise RuntimeError(f"Invalid policy action: shape={action.shape}, action={action}")

        self.last_action[:] = action
        leg_act = action[0:12]
        arm_act = action[12:18]
        wheel_act = action[18:22]

        if self.mode == "pd-stand":
            self.leg_target = self.default_leg.copy()
            self.arm_target = self.default_arm.copy()
            self.wheel_cmd[:] = 0.0
        elif self.mode == "lock-arm-policy":
            self.leg_target = self.default_leg + blend * self.leg_action_scale * leg_act
            self.arm_target = self.default_arm.copy()
            self.wheel_cmd = blend * self.wheel_action_scale * wheel_act
        elif self.mode == "full-policy":
            self.leg_target = self.default_leg + blend * self.leg_action_scale * leg_act
            # IMPORTANT: exact training semantics. No target rate limiter.
            self.arm_target = self.default_arm + blend * self.arm_action_scale * arm_act
            self.wheel_cmd = blend * self.wheel_action_scale * wheel_act
        else:
            raise ValueError(self.mode)

        if np.any(self.arm_target < self.arm_q_lower) or np.any(
            self.arm_target > self.arm_q_upper
        ):
            raise RuntimeError(
                "WBC requested Z1 target outside live-SDK hard range:\n"
                f"  q_des={np.round(self.arm_target, 3)}\n"
                f"  lower={self.arm_q_lower}\n"
                f"  upper={self.arm_q_upper}"
            )

    def _connect_hardware(self):
        # Z1 adapter used in the UAN hardware collection / prior deployment stack.
        from utils.z1_helper import Z1ArmAdapter

        self.z1 = Z1ArmAdapter(cfg=self.cfg, project_root=_PROJECT_ROOT)
        self.z1.connect()
        self.z1.arm_runtime_mode = "position_pd"
        self.z1.read_state()

        # Audit the adapter's actual runtime gains, not just YAML.
        kp_actual = np.asarray(self.z1.arm_kps_runtime, dtype=np.float64).reshape(6)
        kd_actual = np.asarray(self.z1.arm_kds_runtime, dtype=np.float64).reshape(6)
        if not np.allclose(kp_actual, self.arm_kp_fw, atol=1e-9, rtol=0.0):
            raise RuntimeError(f"Z1 adapter Kp differs from YAML: {kp_actual} vs {self.arm_kp_fw}")
        if not np.allclose(kd_actual, self.arm_kd_fw, atol=1e-9, rtol=0.0):
            raise RuntimeError(f"Z1 adapter Kd differs from YAML: {kd_actual} vs {self.arm_kd_fw}")

        self.b2w = B2WLowLevel(self.cfg, interface=self.net)
        self.b2w.connect()

    def _move_arm_to_default(self):
        """Startup phase 1: Z1 arm to policy default, B2W left uncommanded.

        Mirrors b2wz1_locomanipulation_plb.py, which drives the arm with the
        official Z1 trajectory generator before any B2W motion, so the arm is
        already parked at the default pose when the legs start moving.
        """
        assert self.z1 is not None

        self.z1.read_state()
        arm0 = np.asarray(self.z1.q, dtype=np.float32).reshape(6).copy()
        duration_s = float(
            self.cfg.get("arm_default_transition_s", self.move_to_default_s)
        )
        print(
            f"[startup 1/3] moving arm to default over {duration_s:.1f}s\n"
            f"  arm start={np.round(arm0, 3)} -> {np.round(self.default_arm, 3)}"
        )

        self.z1.move_to_pose_official(
            target_q=self.default_arm.astype(np.float32).copy(),
            target_gripper=self.gripper_hold_q,
            duration_s=duration_s,
            step_callback=None,
        )

        self.z1.read_state()
        arm_err = np.asarray(self.z1.q, dtype=np.float32).reshape(6) - self.default_arm
        print(f"[startup 1/3] arm at default, max err={np.max(np.abs(arm_err)):.4f} rad")

    def _move_legs_to(self, target_leg: np.ndarray, duration_s: float, label: str):
        """Ramp the B2W legs from the measured pose to target_leg while the arm holds default."""
        assert self.b2w is not None and self.z1 is not None

        bs0 = self.b2w.get_state()
        leg0 = bs0.leg_q_policy.astype(np.float32).copy()
        target_leg = np.asarray(target_leg, dtype=np.float32).reshape(12)

        n = max(1, int(round(duration_s * self.control_hz)))
        t0 = time.perf_counter()
        print(
            f"{label} moving legs over {duration_s:.1f}s\n"
            f"  leg start={np.round(leg0, 3)} -> {np.round(target_leg, 3)}"
        )

        for i in range(n):
            u = (i + 1) / n
            blend = 0.5 * (1.0 - np.cos(np.pi * u))
            leg_cmd = (1.0 - blend) * leg0 + blend * target_leg
            self.b2w.send(
                leg_cmd, np.zeros(4, dtype=np.float32), use_startup_gains=True
            )
            self.z1.hold_pose_lowcmd(
                q_cmd=self.default_arm.astype(np.float32),
                gripper_q_cmd=self.gripper_hold_q,
            )
            _sleep_until(t0 + (i + 1) * self.control_dt)

        leg_err = self.b2w.get_state().leg_q_policy - target_leg
        print(f"{label} legs reached target, max err={np.max(np.abs(leg_err)):.4f} rad")

    def _move_legs_to_squat(self):
        """Startup phase 2: B2W legs from zero torque to the squat pose."""
        self._move_legs_to(self.squat_leg, self.squat_transition_s, "[startup 2/3] squat:")

    def _move_legs_to_default(self):
        """Startup phase 3: B2W legs from squat up to the policy default stand."""
        self._move_legs_to(self.default_leg, self.move_to_default_s, "[startup 3/3] stand:")

    def _wait_for_a_press(
        self, prompt: str, leg_hold=None, arm_hold=None, leg_startup_gains: bool = True
    ):
        """Block until A is pressed, streaming a hold command the whole time.

        leg_hold=None keeps the B2W in zero torque; otherwise the legs are held
        at that policy-space pose with PD gains. arm_hold=None leaves the Z1
        alone; otherwise the arm is held there via lowcmd.

        A press is edge-detected: the button must first be seen released, so one
        long press cannot cascade through several gates.
        """
        assert self.b2w is not None and self.z1 is not None

        def _stream_once():
            if leg_hold is None:
                self.b2w.send_zero()
            else:
                self.b2w.send(
                    leg_hold,
                    np.zeros(4, dtype=np.float32),
                    use_startup_gains=leg_startup_gains,
                )
            if arm_hold is not None:
                self.z1.hold_pose_lowcmd(
                    q_cmd=np.asarray(arm_hold, dtype=np.float32).reshape(6),
                    gripper_q_cmd=self.gripper_hold_q,
                )

        rc = self.b2w.remote_controller
        print(f"[startup] {prompt}")

        while rc.button[KeyMap.A] == 1:
            _stream_once()
            time.sleep(self.control_dt)

        while rc.button[KeyMap.A] != 1:
            _stream_once()
            time.sleep(self.control_dt)

        print("[startup] A pressed.")

    def _move_to_default(self):
        """A-gated staged startup: A -> arm to default, A -> legs to squat,
        A -> legs to default stand, A -> RL (leg sequence as in b2w_locomotion.py)."""
        assert self.b2w is not None and self.z1 is not None

        self.z1.read_state()
        arm_at_connect = np.asarray(self.z1.q, dtype=np.float32).reshape(6).copy()

        self._wait_for_a_press(
            "Press A to move the ARM to default.",
            leg_hold=None,
            arm_hold=arm_at_connect,
        )
        self._move_arm_to_default()

        self._wait_for_a_press(
            "Press A to move the LEGS to SQUAT.",
            leg_hold=None,
            arm_hold=self.default_arm,
        )
        self._move_legs_to_squat()

        self._wait_for_a_press(
            "Holding squat. Press A to STAND the legs to default.",
            leg_hold=self.squat_leg,
            arm_hold=self.default_arm,
        )
        self._move_legs_to_default()

        self._wait_for_a_press(
            "Press A to START the RL policy.",
            leg_hold=self.default_leg,
            arm_hold=self.default_arm,
        )

        # Hand off from startup gains to deployment runtime firmware gains.
        self.z1.arm_runtime_mode = "position_pd"
        settle_n = max(1, int(round(self.z1_runtime_settle_s * self.control_hz)))
        t0 = time.perf_counter()
        for i in range(settle_n):
            self.b2w.send(
                self.default_leg, np.zeros(4, dtype=np.float32), use_startup_gains=False
            )
            self.z1.track_target_pd_once(
                q_target=self.default_arm.astype(np.float32),
                gripper_q_target=self.gripper_hold_q,
                use_startup_gains=False,
            )
            _sleep_until(t0 + (i + 1) * self.control_dt)

        print("[startup] default pose reached; runtime gains engaged.")

    def _update_base_command_from_remote(self):
        """Map the left/right sticks onto the base velocity command.

        Axis mapping and deadband follow b2wz1_locomanipulation_plb.py:
        ly -> vx, -lx -> vy, -rx -> wz. The linear deadband is applied to the
        vx/vy norm so a diagonal push is not clipped per-axis.
        """
        if not self.use_remote_base_command or self.b2w is None:
            return

        rc = self.b2w.remote_controller
        cmd = np.zeros(3, dtype=np.float32)
        cmd[0] = np.clip(rc.ly, -1.0, 1.0) * self.command_scale[0]
        cmd[1] = np.clip(-rc.lx, -1.0, 1.0) * self.command_scale[1]
        cmd[2] = np.clip(-rc.rx, -1.0, 1.0) * self.command_scale[2]

        lin_norm = float(np.linalg.norm(cmd[:2], ord=2))
        if lin_norm < self.command_deadband_lin * max(
            self.command_scale[0], self.command_scale[1]
        ):
            cmd[0] = 0.0
            cmd[1] = 0.0
        if abs(cmd[2]) < self.command_deadband_ang * self.command_scale[2]:
            cmd[2] = 0.0

        self.base_command[:] = cmd

    def _measure_initial_ee_cmd(self) -> np.ndarray:
        """9-D PLB keypoints of the CURRENT gripperStator pose.

        Same construction as the sim2sim's compute_ee_current_kp_plb(): Z1 FK
        (joint6 + mount offsets) in base_link, rotated by the IMU attitude
        into the yaw-only PLB frame, lifted by nominal_base_height.
        """
        assert self.b2w is not None and self.z1 is not None
        from utils.z1_helper import compute_ee_current_kp_plb

        bs = self.b2w.get_state()
        self.z1.read_state()
        kps = compute_ee_current_kp_plb(
            base_quat_wxyz=bs.imu_quat_wxyz,
            base_height=self.nominal_base_height,
            ground_z=self.ee_ground_z,
            z1_adapter=self.z1,
            kp_dx=self.ee_kp_dx,
            kp_dz=self.ee_kp_dz,
        )
        kps = np.asarray(kps, dtype=np.float32).reshape(9)
        if not np.all(np.isfinite(kps)):
            raise RuntimeError(f"Non-finite measured EE keypoints: {kps}")
        return kps

    def _poll_teleop_keys(self):
        """Drain the keyboard queue into the teleop goal (one print per batch)."""
        if self.key_reader is None:
            return
        events = []
        for key in self.key_reader.drain():
            ev = self.teleop.apply_key(key)
            if ev is not None:
                events.append(ev)
        if events:
            goal_off = self.teleop.goal - self.teleop.initial_kp0
            print(
                f"[teleop] {', '.join(events)} | goal offset="
                f"[{goal_off[0]:+.3f},{goal_off[1]:+.3f},{goal_off[2]:+.3f}] m"
            )

    def _kill_requested(self) -> Optional[str]:
        """Name of the remote button asking the policy loop to stop, else None.

        A is the armed kill: it arms only after A has been observed released
        once, so the A press that started the policy cannot kill it instantly.
        SELECT is never used by the startup gates, so it acts immediately and
        sends run() into damping protection (A only kills + safe-holds).
        """
        if self.b2w is None:
            return None

        rc = self.b2w.remote_controller
        if rc.button[KeyMap.select] == 1:
            return "SELECT"

        pressed = rc.button[KeyMap.A] == 1
        if not self._kill_armed:
            self._kill_armed = not pressed
            return None
        return "A" if pressed else None

    def _safe_hold_current(self, duration_s: float = 0.5):
        if self.b2w is None or self.z1 is None:
            return
        try:
            bs = self.b2w.get_state()
            self.z1.read_state()
            leg_hold = bs.leg_q_policy.copy()
            arm_hold = np.asarray(self.z1.q, dtype=np.float32).copy()
            n = max(1, int(round(duration_s * self.control_hz)))
            for _ in range(n):
                # Stiff hold at the measured pose: the pose error is ~0 at this
                # instant, so the higher gains resist sagging without a jerk.
                self.b2w.send(
                    leg_hold, np.zeros(4, dtype=np.float32), use_startup_gains=True
                )
                self.z1.track_target_pd_once(
                    q_target=arm_hold,
                    gripper_q_target=self.gripper_hold_q,
                    use_startup_gains=False,
                )
                time.sleep(self.control_dt)
        except Exception as e:
            print(f"[WARN] safe-hold failed: {e}")

    # ------------------------------------------------------------------
    # Damping protection (same semantics as the retrieval/transport sim2real)
    # ------------------------------------------------------------------

    def _send_b2w_damping_once(self):
        assert self.b2w is not None
        self.b2w.send_damping(self.damping_kd_b2w, self.damping_kd_wheel)

    def _send_z1_damping_once(self):
        """Hold-in-place with high kd; never forces a PASSIVE arm back into LOWCMD."""
        assert self.z1 is not None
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
        assert self.b2w is not None
        start_leg = self.b2w.get_state().leg_q_policy.copy()
        target_leg = self.leg_recovery_target.copy()
        n = max(1, int(round(self.leg_recovery_duration_s * self.control_hz)))
        print(
            f"[RECOVERY] leg12 -> target over {self.leg_recovery_duration_s:.2f}s | arm untouched"
        )
        t0 = time.perf_counter()
        for i in range(n):
            alpha = float(i + 1) / float(n)
            leg_cmd = (1.0 - alpha) * start_leg + alpha * target_leg
            self.b2w.send(leg_cmd, np.zeros(4, dtype=np.float32), use_startup_gains=True)
            try:
                self._send_z1_damping_once()
            except Exception as exc:  # noqa: BLE001
                print(f"[RECOVERY][WARN] Z1 protection command failed: {exc!r}")
            _sleep_until(t0 + (i + 1) * self.control_dt)
        error = float(
            np.max(np.abs(self.b2w.get_state().leg_q_policy - target_leg))
        )
        print(
            f"[RECOVERY] max_abs_err={error:.4f} rad (tol {self.leg_recovery_tolerance_rad:.4f})"
        )
        return bool(np.isfinite(error) and error <= self.leg_recovery_tolerance_rad)

    def _recover_legs(self) -> bool:
        print("\n" + "=" * 82 + "\n[RECOVERY] MANUAL LEG RECOVERY -- the arm is NOT moved.\n" + "=" * 82)
        try:
            ok = self._move_legs_to_recovery_target()
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"[RECOVERY][ERROR] {exc!r}")
            return False
        print("[RECOVERY] SUCCESS." if ok else "[RECOVERY] FAILED.", "The policy will NOT resume.")
        return ok

    def _enter_damping_protection_mode(self, reason: str):
        """Block in damping protection until Ctrl-C. The policy never resumes."""
        if self.b2w is None or self.z1 is None:
            return
        print("\n" + "!" * 82)
        print(f"[WBC][PROTECT] {reason}")
        print("[WBC][PROTECT] B2W: kp=0, high kd. Z1: hold q, high kd.")
        if self.leg_recovery_enabled:
            print("[WBC][PROTECT] Release A, then press A to fold the legs down.")
        print("[WBC][PROTECT] Press Ctrl-C to quit.")
        print("!" * 82 + "\n")

        rc = self.b2w.remote_controller
        recovery_armed = rc.button[KeyMap.A] != 1
        counter = 0
        try:
            while True:
                loop_start = time.perf_counter()
                for label, action in (
                    ("B2W damping", self._send_b2w_damping_once),
                    ("Z1 damping", self._send_z1_damping_once),
                ):
                    try:
                        action()
                    except Exception as exc:  # noqa: BLE001
                        print(f"[PROTECT][WARN] {label} failed: {exc!r}")
                if self.leg_recovery_enabled:
                    pressed = rc.button[KeyMap.A] == 1
                    if not recovery_armed:
                        if not pressed:
                            recovery_armed = True
                            print("[PROTECT] A released; leg recovery armed.")
                    elif pressed:
                        recovery_armed = False
                        self._recover_legs()
                        loop_start = time.perf_counter()
                if counter % max(1, self.damping_print_period) == 0:
                    print(
                        f"[PROTECT] active | z1_fsm={self.z1.get_fsm_state()} | "
                        f"recovery_armed={int(recovery_armed)}"
                    )
                counter += 1
                _sleep_until(loop_start + self.control_dt)
        except KeyboardInterrupt:
            print("[WBC][PROTECT] Ctrl-C received.")

    def run(self):
        if self.dry_run:
            print("[dry-run] configuration, ONNX shape, paths, and gain alignment are valid.")
            print("[dry-run] No robot communication was opened.")
            return

        if not sys.stdin.isatty():
            raise RuntimeError(
                "stdin is not a terminal: keyboard EE teleop needs an interactive "
                "terminal (use `ssh -t` when running remotely)."
            )

        print("\nREAL ROBOT LOW-LEVEL CONTROL WILL BE ENABLED.")
        print("Confirm B2W is supported, workspace is clear, E-stop is ready.")
        print("Startup is gated by the remote: A -> arm, A -> squat, A -> stand, A -> RL.")

        self._connect_hardware()

        protection_reason: Optional[str] = None
        try:
            self._move_to_default()

            self._update_base_command_from_remote()

            # Initial EE command = the EE pose right now (arm at default).
            ee_cmd = self._measure_initial_ee_cmd()
            self.teleop.reset(ee_cmd)
            ee_cmd = self.teleop.command
            print(
                f"[teleop] initial EE (PLB) kp0={np.round(ee_cmd[0:3].astype(np.float64), 4).tolist()} "
                f"kp1={np.round(ee_cmd[3:6].astype(np.float64), 4).tolist()} "
                f"kp2={np.round(ee_cmd[6:9].astype(np.float64), 4).tolist()}"
            )
            if self.teleop.box_expanded:
                print(
                    "[teleop][WARN] initial EE position is outside ee_teleop_pos_min/max; "
                    f"box widened to min {np.round(self.teleop.pos_min.astype(np.float64), 3).tolist()} "
                    f"max {np.round(self.teleop.pos_max.astype(np.float64), 3).tolist()}"
                )
            self._initialize_history(ee_cmd)

            self.leg_target = self.default_leg.copy()
            self.arm_target = self.default_arm.copy()
            self.wheel_cmd[:] = 0.0
            self.last_action[:] = 0.0

            self._kill_armed = False
            self.key_reader = TerminalKeyReader()
            self.key_reader.start()
            print(
                "[run] WBC active. SELECT = damping protection; A = kill policy + safe hold."
            )
            print(
                "[run] EE keys: w/s up/down | a/d left/right | q/e forward/back | r reset"
            )
            t0 = time.perf_counter()
            tick = 0
            last_report = -1.0
            max_duration = float(self.cfg.get("max_duration_s", 180.0))

            while True:
                loop_deadline = t0 + (tick + 1) * self.control_dt
                t = tick * self.control_dt
                if t >= max_duration:
                    print("[run] max_duration_s reached.")
                    break

                kill_btn = self._kill_requested()
                if kill_btn == "SELECT":
                    protection_reason = f"SELECT pressed at t={t:.2f}s"
                    break
                if kill_btn is not None:
                    print(f"[run] {kill_btn} pressed at t={t:.2f}s -- killing policy.")
                    break

                if tick % self.policy_decimation == 0:
                    self._update_base_command_from_remote()
                    if self.mode != "pd-stand":
                        self._poll_teleop_keys()
                        ee_cmd = self.teleop.update()
                    blend = self._compute_blend(t)
                    self._update_policy(ee_cmd, blend)

                    if t - last_report >= float(self.cfg.get("report_period_s", 1.0)):
                        assert self.z1 is not None
                        self.z1.read_state()
                        arm_err = self.arm_target - np.asarray(self.z1.q, dtype=np.float32)
                        ee_off = self.teleop.offset
                        print(
                            f"[{t:7.2f}s] blend={blend:.2f} "
                            f"| cmd=[{self.base_command[0]:+.2f},"
                            f"{self.base_command[1]:+.2f},{self.base_command[2]:+.2f}] "
                            f"| ee off=[{ee_off[0]:+.3f},{ee_off[1]:+.3f},{ee_off[2]:+.3f}] "
                            f"| action arm=[{self.last_action[12:18].min():+.2f},"
                            f"{self.last_action[12:18].max():+.2f}] "
                            f"| max arm err={np.max(np.abs(arm_err)):.3f} rad "
                            f"| wheel cmd max={np.max(np.abs(self.wheel_cmd)):.2f}"
                        )
                        last_report = t

                # 500-Hz zero-order hold of the latest 50-Hz WBC command.
                assert self.b2w is not None and self.z1 is not None
                self.b2w.send(self.leg_target, self.wheel_cmd)
                self.z1.track_target_pd_once(
                    q_target=self.arm_target.astype(np.float32),
                    gripper_q_target=self.gripper_hold_q,
                    use_startup_gains=False,
                )

                late = _sleep_until(loop_deadline)
                if late > 0.5 * self.control_dt and tick % 500 == 0:
                    print(f"[WARN] control loop late by {late * 1e3:.2f} ms")

                tick += 1

        except KeyboardInterrupt:
            print("\n[run] interrupted by user.")
        except Exception as e:
            print(f"\n[run][ERROR] {type(e).__name__}: {e}")
            raise
        finally:
            # Restore the terminal before anything else prints or blocks.
            if self.key_reader is not None:
                self.key_reader.stop()
                self.key_reader = None
            if protection_reason is not None:
                self._enter_damping_protection_mode(protection_reason)
            else:
                print("[run] holding current pose and stopping wheels.")
                self._safe_hold_current(duration_s=0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("net", type=str, help="Network interface, e.g. enp3s0")
    parser.add_argument("yaml_path", type=str, help="Path to yaml config")
    parser.add_argument(
        "--mode",
        choices=["pd-stand", "lock-arm-policy", "full-policy"],
        default="full-policy",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate YAML, ONNX, and Z1 gain scaling without touching hardware.",
    )
    args = parser.parse_args()

    runner = WBCUANSim2Real(
        args.yaml_path, mode=args.mode, dry_run=args.dry_run, net=args.net
    )

    # DDS must come up before the Z1 SDK and the B2W adapter, exactly as in
    # b2wz1_locomanipulation_plb.py. --dry-run stays completely offline.
    if not args.dry_run:
        # Lazy import keeps --dry-run usable on machines without the robot SDK.
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize

        ChannelFactoryInitialize(0, args.net)

    runner.run()


if __name__ == "__main__":
    main()
