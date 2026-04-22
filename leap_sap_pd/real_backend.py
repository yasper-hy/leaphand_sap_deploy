"""Real LEAP hand backend (Dynamixel-driven).

Runs against a physical LEAP hand wired through a U2D2 on ``/dev/ttyUSB*``.
The module mirrors the control pattern in
``LEAP_Hand_Isaac_Lab/source/LEAP_Isaaclab/LEAP_Isaaclab/deployment_scripts/reorient_z.py``
but normalises everything to the sim-order / controller interface shared with
:class:`SimLeapHandBackend` (see ``README.md`` Section 4).

Import is cheap on sim-only hosts: the ``dynamixel_sdk`` /
``DynamixelClient`` imports happen only inside :meth:`__init__`, so
``import leap_sap_pd.real_backend`` by itself raises nothing on a host that
doesn't have the hand wired up. Instantiation on such a host raises
:class:`RuntimeError` with a full reproduction recipe pointing at
``README.md``.

Safety notes (see ``README.md`` Section 5 for the full checklist):

- :meth:`reset` interpolates linearly from the servo's current position to
  ``q0`` over 4 seconds, then holds for 1 additional second. The prior
  revision simply spammed the target 120 times, which with ``kP=800`` was a
  step command — you almost never want that on a freshly powered-up hand.
- :meth:`close` disables torque on every servo. ``joint_demo.py`` wraps its
  control loop in ``try/finally`` so torque is always released on exit,
  including ``KeyboardInterrupt``.
- :meth:`__init__` programs ``kP=800``, ``kD=200``, ``kI=0``, and a 500 mA
  current limit. Override via the constructor kwargs only when you have
  thermal / mechanical evidence.
"""

from __future__ import annotations

import importlib
import os
from typing import Sequence

import numpy as np
import torch

from .constants import (
    CONTROL_HZ_DEFAULT,
    DEFAULT_GRASP_POSE_SIM,
    DYNAMIXEL_DEFAULT_CURRENT_LIMIT_MA,
    DYNAMIXEL_DEFAULT_KD,
    DYNAMIXEL_DEFAULT_KI,
    DYNAMIXEL_DEFAULT_KP,
    LEAP_SIM_JOINT_ORDER,
    NUM_JOINTS,
    REAL_TO_SIM_IDX,
    SIM_TO_REAL_IDX,
    SIM_TO_REAL_RAD_OFFSET,
    validate_constants,
)


class RealLeapHandBackend:
    """Dynamixel-backed LEAP hand controller.

    On the deployment host, install::

        pip install dynamixel_sdk
        # and make sure LEAP_Hand_Isaac_Lab is on PYTHONPATH so we can reuse
        # its utils.leap_hand_utils.dynamixel_client module.

    Construction performs three side-effectful steps, in order:

    1. Import ``DynamixelClient`` from the LEAP utilities package.
    2. Open ``/dev/ttyUSB0..2`` and enable torque.
    3. Program the documented PD gains (``kP=800``, ``kD=200``) into the
       servos' built-in controllers.

    From that point on, :meth:`step` is the only API that should be called on
    the hot path. It mirrors ``LEAPHandController.command_joint_position`` /
    ``poll_joint_position`` from ``reorient_z.py`` but returns data in the
    LEAP sim-order convention shared with :class:`SimLeapHandBackend`.
    """

    DEFAULT_USB_PORTS: Sequence[str] = (
        "/dev/ttyUSB0",
        "/dev/ttyUSB1",
        "/dev/ttyUSB2",
        "/dev/ttyUSB3",
    )
    DEFAULT_BAUDRATE: int = 4_000_000

    def __init__(
        self,
        *,
        control_hz: float = CONTROL_HZ_DEFAULT,
        device: str = "cpu",
        dynamixel_client_module: str = "utils.leap_hand_utils.dynamixel_client",
        kp: float = DYNAMIXEL_DEFAULT_KP,
        ki: float = DYNAMIXEL_DEFAULT_KI,
        kd: float = DYNAMIXEL_DEFAULT_KD,
        current_limit_ma: float = DYNAMIXEL_DEFAULT_CURRENT_LIMIT_MA,
        usb_port: str | None = None,
        baudrate: int | None = None,
        reset_ramp_seconds: float = 4.0,
        reset_hold_seconds: float = 1.0,
    ):
        validate_constants()
        self._device = torch.device(device)
        self._control_hz = float(control_hz)
        self._dt = 1.0 / self._control_hz
        self._kp = kp
        self._ki = ki
        self._kd = kd
        self._current_limit_ma = current_limit_ma
        self._baudrate = int(baudrate) if baudrate is not None else self.DEFAULT_BAUDRATE
        self._reset_ramp_seconds = float(reset_ramp_seconds)
        self._reset_hold_seconds = float(reset_hold_seconds)

        try:
            module = importlib.import_module(dynamixel_client_module)
        except ImportError as exc:
            raise RuntimeError(self._missing_hardware_message(exc, dynamixel_client_module)) from exc

        DynamixelClient = getattr(module, "DynamixelClient", None)
        if DynamixelClient is None:
            raise RuntimeError(
                f"Module {dynamixel_client_module!r} does not expose DynamixelClient. "
                "Check that LEAP_Hand_Isaac_Lab is on PYTHONPATH."
            )

        self._motors = list(range(NUM_JOINTS))
        self._dxl_client = None
        candidate_ports: Sequence[str]
        if usb_port is not None:
            candidate_ports = (usb_port,)
        else:
            candidate_ports = self.DEFAULT_USB_PORTS
        last_exc: Exception | None = None
        tried: list[str] = []
        for port in candidate_ports:
            if usb_port is None and not os.path.exists(port):
                continue
            tried.append(port)
            try:
                client = DynamixelClient(self._motors, port, self._baudrate)
                client.connect()
                self._dxl_client = client
                self._usb_port = port
                break
            except Exception as exc:
                last_exc = exc
                continue
        if self._dxl_client is None:
            if not tried:
                raise RuntimeError(
                    "No Dynamixel USB device found. Looked at "
                    f"{list(candidate_ports)} but none of them exist. "
                    "Plug in the LEAP hand (U2D2) and re-run, or pass "
                    "--usb-port /dev/... explicitly."
                )
            raise RuntimeError(
                f"Failed to open any Dynamixel USB port in {tried}. "
                f"Last error: {last_exc!r}. Ensure the LEAP hand is powered, "
                "the USB cable is plugged in, the baudrate matches the servos, "
                "and the current user has access to /dev/ttyUSB*."
            )

        # Program the servo-side PD (mirrors reorient_z.py:51-61).
        self._dxl_client.sync_write(self._motors, np.ones(NUM_JOINTS) * 5, 11, 1)
        self._dxl_client.set_torque_enabled(self._motors, True)
        self._dxl_client.sync_write(self._motors, np.ones(NUM_JOINTS) * self._kp, 84, 2)
        self._dxl_client.sync_write([0, 4, 8], np.ones(3) * (self._kp * 0.75), 84, 2)
        self._dxl_client.sync_write(self._motors, np.ones(NUM_JOINTS) * self._ki, 82, 2)
        self._dxl_client.sync_write(self._motors, np.ones(NUM_JOINTS) * self._kd, 80, 2)
        self._dxl_client.sync_write([0, 4, 8], np.ones(3) * (self._kd * 0.75), 80, 2)
        self._dxl_client.sync_write(self._motors, np.ones(NUM_JOINTS) * self._current_limit_ma, 102, 2)

        self._sim_to_real = np.asarray(SIM_TO_REAL_IDX, dtype=np.int64)
        self._real_to_sim = np.asarray(REAL_TO_SIM_IDX, dtype=np.int64)

    # -- Backend interface -------------------------------------------------

    @property
    def num_instances(self) -> int:
        return 1

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def joint_names(self) -> tuple[str, ...]:
        return LEAP_SIM_JOINT_ORDER

    def reset(self, q0: torch.Tensor) -> None:
        """Interpolate linearly from the current servo pose to ``q0``.

        Prior revisions of this method simply spammed the target to the bus
        120 times, which with ``kP=800`` is a step command, not a ramp.
        Here we:

        1. read the current servo positions once,
        2. step a linear interpolation ``p_cur --> q0`` over
           ``reset_ramp_seconds`` at ``control_hz``,
        3. hold the final pose for ``reset_hold_seconds`` so the loop
           converges before :meth:`step` takes over.
        """

        import time

        q0_np = q0.detach().cpu().numpy().reshape(-1, NUM_JOINTS)[0].astype(np.float64)

        pos_real_np = np.asarray(self._dxl_client.read_pos(), dtype=np.float64)
        p_cur_sim = pos_real_np[self._real_to_sim] - SIM_TO_REAL_RAD_OFFSET

        ramp_ticks = max(1, int(round(self._reset_ramp_seconds * self._control_hz)))
        hold_ticks = max(0, int(round(self._reset_hold_seconds * self._control_hz)))

        for tick in range(ramp_ticks):
            alpha = (tick + 1) / ramp_ticks
            target = p_cur_sim + alpha * (q0_np - p_cur_sim)
            self._command_sim(target)
            time.sleep(self._dt)

        for _ in range(hold_ticks):
            self._command_sim(q0_np)
            time.sleep(self._dt)

    def step(self, target_sim: torch.Tensor) -> dict[str, torch.Tensor]:
        tgt = target_sim.detach().cpu().numpy().reshape(-1, NUM_JOINTS)[0]
        self._command_sim(tgt)
        pos_real_np = self._dxl_client.read_pos()
        pos_sim_np = pos_real_np[self._real_to_sim] - SIM_TO_REAL_RAD_OFFSET
        pos = torch.as_tensor(pos_sim_np, device=self._device, dtype=torch.float32).view(1, NUM_JOINTS)
        return {"position": pos, "velocity": torch.zeros_like(pos)}

    def close(self) -> None:
        if self._dxl_client is not None:
            try:
                self._dxl_client.set_torque_enabled(self._motors, False)
            except Exception:
                pass
            self._dxl_client = None

    # -- Internal ---------------------------------------------------------

    def _command_sim(self, target_sim_np: np.ndarray) -> None:
        if target_sim_np.shape != (NUM_JOINTS,):
            raise ValueError(
                f"Expected (16,) target in sim order, got shape {target_sim_np.shape}"
            )
        target_real = target_sim_np[self._sim_to_real] + SIM_TO_REAL_RAD_OFFSET
        self._dxl_client.write_desired_pos(self._motors, target_real.astype(float))

    @staticmethod
    def _missing_hardware_message(exc: Exception, module_name: str) -> str:
        return (
            "RealLeapHandBackend requires real LEAP hand hardware and the Dynamixel "
            "SDK. This host appears to be sim-only.\n"
            f"  Failed import: {module_name!r} ({exc!r}).\n"
            "To enable this backend on a deployment host:\n"
            "  1. `pip install -r requirements.txt` (installs dynamixel-sdk).\n"
            "  2. Clone LEAP_Hand_Isaac_Lab next to this repo:\n"
            "       git clone https://github.com/leap-hand/LEAP_Hand_Isaac_Lab.git ../LEAP_Hand_Isaac_Lab\n"
            "  3. Add it to PYTHONPATH so `utils.leap_hand_utils.dynamixel_client` resolves:\n"
            "       export PYTHONPATH=\"$PWD/../LEAP_Hand_Isaac_Lab/source/LEAP_Isaaclab/LEAP_Isaaclab:$PYTHONPATH\"\n"
            "  4. Plug the LEAP hand into /dev/ttyUSB* and re-run with --backend real\n"
            "     (pass --usb-port /dev/... if your device enumerates elsewhere).\n"
            "See README.md for the full deployment walk-through."
        )

    @classmethod
    def default_grasp_pose_sim(cls) -> torch.Tensor:
        """Convenience: return the documented init pose as a torch tensor."""

        return torch.tensor(DEFAULT_GRASP_POSE_SIM, dtype=torch.float32).view(1, NUM_JOINTS)


__all__ = ["RealLeapHandBackend"]
