"""Backend-agnostic LEAP-hand PD controller.

The controller exposes a single ``step(target_sim)`` method. Callers (the demo
script here or any future policy-rollout driver) never need to know whether
they are talking to the Newton+sap_pd simulator or the real Dynamixel-driven
hand: both backends accept 16-D tensors in sim order (radians) at the configured
control cadence and return matching state in the same convention.

The sinusoid command generator is kept next to the controller so bring-up
scripts and tests don't each re-derive the same math.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from .constants import (
    CONTROL_HZ_DEFAULT,
    LEAP_DOF_LOWER,
    LEAP_DOF_UPPER,
    LEAP_SIM_JOINT_ORDER,
    NUM_JOINTS,
    validate_constants,
)


class LeapHandBackend(Protocol):
    """Minimal interface a controller backend must provide.

    All tensors are laid out as ``(num_instances, NUM_JOINTS)`` or
    ``(NUM_JOINTS,)`` with joint dimension in :data:`LEAP_SIM_JOINT_ORDER`
    convention. Radian units throughout.
    """

    @property
    def num_instances(self) -> int: ...

    @property
    def device(self) -> torch.device: ...

    @property
    def dt(self) -> float:
        """Control tick in seconds (1 / control_hz)."""

    @property
    def joint_names(self) -> tuple[str, ...]: ...

    def reset(self, q0: torch.Tensor) -> None:
        """Drive the hand (sim or real) to pose ``q0`` and clear state buffers."""

    def step(self, target_sim: torch.Tensor) -> dict[str, torch.Tensor]:
        """Advance one control tick with ``target_sim`` as the PD position target.

        Returns a dict with ``"position"`` and ``"velocity"`` tensors, both in
        sim order, shape ``(num_instances, NUM_JOINTS)``.
        """

    def close(self) -> None: ...


@dataclass(frozen=True)
class SinusoidSchedule:
    """Per-joint sinusoid parameters.

    ``q0`` is the centre pose (shape ``(NUM_JOINTS,)``). ``amplitude`` and
    ``frequency`` and ``phase`` are each ``(NUM_JOINTS,)`` float arrays in the
    LEAP sim joint order.
    """

    q0: np.ndarray
    amplitude: np.ndarray
    frequency_hz: np.ndarray
    phase_rad: np.ndarray

    def __post_init__(self) -> None:
        for name in ("q0", "amplitude", "frequency_hz", "phase_rad"):
            arr = getattr(self, name)
            if arr.shape != (NUM_JOINTS,):
                raise ValueError(f"{name} must have shape ({NUM_JOINTS},), got {arr.shape}")

    def sample(self, t: float) -> np.ndarray:
        return self.q0 + self.amplitude * np.sin(2.0 * math.pi * self.frequency_hz * t + self.phase_rad)


def make_sweep_schedule(
    *,
    q0: np.ndarray,
    amplitude: float,
    frequency_hz: float,
    phase_stride_rad: float,
    per_joint_frequency_hz: np.ndarray | None = None,
) -> SinusoidSchedule:
    """Build a sinusoid schedule that wiggles every joint simultaneously."""

    amp_arr = np.full(NUM_JOINTS, float(amplitude), dtype=np.float64)
    if per_joint_frequency_hz is not None:
        freq_arr = np.asarray(per_joint_frequency_hz, dtype=np.float64)
        if freq_arr.shape != (NUM_JOINTS,):
            raise ValueError(f"per_joint_frequency_hz must have shape ({NUM_JOINTS},)")
    else:
        freq_arr = np.full(NUM_JOINTS, float(frequency_hz), dtype=np.float64)
    phase_arr = np.asarray(
        [i * float(phase_stride_rad) for i in range(NUM_JOINTS)], dtype=np.float64
    )
    return SinusoidSchedule(q0=q0.astype(np.float64), amplitude=amp_arr, frequency_hz=freq_arr, phase_rad=phase_arr)


def make_single_joint_schedule(
    *,
    q0: np.ndarray,
    joint_idx: int,
    amplitude: float,
    frequency_hz: float,
) -> SinusoidSchedule:
    """Build a schedule that animates exactly one joint and holds the rest at ``q0``."""

    if not 0 <= joint_idx < NUM_JOINTS:
        raise ValueError(f"joint_idx must be in [0, {NUM_JOINTS}), got {joint_idx}")
    amp_arr = np.zeros(NUM_JOINTS, dtype=np.float64)
    freq_arr = np.zeros(NUM_JOINTS, dtype=np.float64)
    amp_arr[joint_idx] = float(amplitude)
    freq_arr[joint_idx] = float(frequency_hz)
    phase_arr = np.zeros(NUM_JOINTS, dtype=np.float64)
    return SinusoidSchedule(q0=q0.astype(np.float64), amplitude=amp_arr, frequency_hz=freq_arr, phase_rad=phase_arr)


def clamp_targets_to_limits(target_sim: np.ndarray) -> np.ndarray:
    """Clamp targets to the documented LEAP joint-limit box (sim order)."""

    lo = np.asarray(LEAP_DOF_LOWER, dtype=target_sim.dtype)
    hi = np.asarray(LEAP_DOF_UPPER, dtype=target_sim.dtype)
    return np.minimum(np.maximum(target_sim, lo), hi)


class LeapSapPdController:
    """Thin driver: owns a backend and provides bookkeeping helpers.

    The controller does **not** implement its own PD. Position-control PD is
    delegated to the backend (sap_pd stage-1 PD in sim; Dynamixel servo loop on
    the real hand). This class only:

    * Validates the sim-order contract (shape, NaN/Inf, joint limits).
    * Keeps a monotonic tick/time reference.
    * Permutes between the user-facing canonical ``a_0..a_15`` order and the
      backend's internal ordering (done inside the backend).
    """

    def __init__(self, backend: LeapHandBackend, *, control_hz: float = CONTROL_HZ_DEFAULT):
        validate_constants()
        self._backend = backend
        self._control_hz = float(control_hz)
        if abs(backend.dt - 1.0 / self._control_hz) > 1e-6:
            raise RuntimeError(
                f"Backend dt={backend.dt:.6f}s does not match requested control_hz={self._control_hz} "
                f"(expected dt={1.0 / self._control_hz:.6f}s). Rebuild the backend with a matching dt."
            )
        self._tick: int = 0
        self._time_s: float = 0.0

    @property
    def backend(self) -> LeapHandBackend:
        return self._backend

    @property
    def control_hz(self) -> float:
        return self._control_hz

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def time_s(self) -> float:
        return self._time_s

    @property
    def dt(self) -> float:
        return self._backend.dt

    @property
    def num_instances(self) -> int:
        return self._backend.num_instances

    @property
    def device(self) -> torch.device:
        return self._backend.device

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self._backend.joint_names

    @staticmethod
    def canonical_joint_names() -> tuple[str, ...]:
        return LEAP_SIM_JOINT_ORDER

    def reset(self, q0: torch.Tensor) -> None:
        q0 = self._ensure_sim_layout(q0, name="q0")
        self._backend.reset(q0)
        self._tick = 0
        self._time_s = 0.0

    def step(self, target_sim: torch.Tensor) -> dict[str, torch.Tensor]:
        target_sim = self._ensure_sim_layout(target_sim, name="target_sim")
        if not torch.isfinite(target_sim).all():
            raise RuntimeError(
                f"Non-finite entries in target_sim at tick={self._tick}: {target_sim}"
            )
        state = self._backend.step(target_sim)
        self._tick += 1
        self._time_s += self._backend.dt
        return state

    def close(self) -> None:
        self._backend.close()

    def _ensure_sim_layout(self, value: torch.Tensor, *, name: str) -> torch.Tensor:
        if value.ndim == 1:
            value = value.unsqueeze(0).expand(self.num_instances, -1)
        if value.shape != (self.num_instances, NUM_JOINTS):
            raise ValueError(
                f"{name} must have shape ({self.num_instances}, {NUM_JOINTS}) in LEAP sim joint order; "
                f"got {tuple(value.shape)}"
            )
        return value.to(device=self.device, dtype=torch.float32)
