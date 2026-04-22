"""Real LEAP hand backend (Dynamixel-driven).

This module is deliberately a stub. It is **not** exercised on sim-only hosts
(including the machine where this file was authored). Its purpose is to:

1. Document the sim <-> real contract in one place next to the constants.
2. Provide a copy-pasteable reference implementation for the deployment host
   that delegates to
   ``LEAP_Hand_Isaac_Lab/source/LEAP_Isaaclab/LEAP_Isaaclab/deployment_scripts/reorient_z.py``.
3. Fail loudly and clearly when ``--backend real`` is requested on a host that
   does not have the required dependencies or hardware.

The actual Dynamixel imports happen inside :meth:`__init__`, so importing this
module on a machine without ``dynamixel_sdk`` or the LEAP hand wired up costs
nothing.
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

    USB_PORTS: Sequence[str] = ("/dev/ttyUSB0", "/dev/ttyUSB1", "/dev/ttyUSB2")
    BAUDRATE: int = 4_000_000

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
    ):
        validate_constants()
        self._device = torch.device(device)
        self._control_hz = float(control_hz)
        self._dt = 1.0 / self._control_hz
        self._kp = kp
        self._ki = ki
        self._kd = kd
        self._current_limit_ma = current_limit_ma

        # Fail fast on sim-only hosts.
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
        last_exc: Exception | None = None
        for port in self.USB_PORTS:
            if not os.path.exists(port):
                continue
            try:
                client = DynamixelClient(self._motors, port, self.BAUDRATE)
                client.connect()
                self._dxl_client = client
                break
            except Exception as exc:
                last_exc = exc
                continue
        if self._dxl_client is None:
            raise RuntimeError(
                "Failed to open any Dynamixel USB port in "
                f"{list(self.USB_PORTS)}. Last error: {last_exc!r}. "
                "Ensure the LEAP hand is powered, the USB cable is plugged in, "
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
        # Ramp to q0 over ~4 s at control_hz, to match reorient_z.py's boot.
        import time

        q0_np = q0.detach().cpu().numpy().reshape(-1, NUM_JOINTS)[0]
        for _ in range(int(round(4.0 * self._control_hz))):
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
            "  1. Clone this repository alongside LEAP_Hand_Isaac_Lab.\n"
            "  2. `pip install dynamixel_sdk`.\n"
            "  3. Put LEAP_Hand_Isaac_Lab/source/LEAP_Isaaclab on PYTHONPATH so\n"
            "     `utils.leap_hand_utils.dynamixel_client` resolves.\n"
            "  4. Plug the LEAP hand into /dev/ttyUSB0..2 and re-run with --backend real.\n"
            "See IsaacLab_v3/docs/leap_sap_pd_deployment.md for the full walk-through."
        )

    @classmethod
    def default_grasp_pose_sim(cls) -> torch.Tensor:
        """Convenience: return the documented init pose as a torch tensor."""

        return torch.tensor(DEFAULT_GRASP_POSE_SIM, dtype=torch.float32).view(1, NUM_JOINTS)


__all__ = ["RealLeapHandBackend"]
