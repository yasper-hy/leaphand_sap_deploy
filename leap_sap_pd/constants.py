"""Constants shared by the sap_pd LEAP-hand controller (sim + real).

All values are mirrored from the LEAP reference deployment script
``LEAP_Hand_Isaac_Lab/source/LEAP_Isaaclab/LEAP_Isaaclab/deployment_scripts/reorient_z.py``
so that the sim-side stack defined in this repository and a real-hardware host
that runs against a Dynamixel-driven LEAP hand use identical conventions for
joint order, joint limits, index permutations and radian/offset mapping.

This module is intentionally dependency-free: it imports nothing from
``isaaclab`` or ``dynamixel_sdk``. It is safe to import on any Python 3
installation (for example on the deployment host before the hardware backend
is wired up).
"""

from __future__ import annotations

from typing import Final

LEAP_SIM_JOINT_ORDER: Final[tuple[str, ...]] = tuple(f"a_{i}" for i in range(16))
"""Canonical LEAP-hand joint order used by every call into ``LeapSapPdController``.

The controller always accepts/returns tensors whose last dimension is 16 and
indexed as ``[a_0, a_1, ..., a_15]``. The sim backend permutes to the
``Articulation.joint_names`` order internally; the real backend permutes to
the Dynamixel bus order via :data:`SIM_TO_REAL_IDX`.
"""

NUM_JOINTS: Final[int] = 16
CONTROL_HZ_DEFAULT: Final[float] = 30.0
"""Default control cadence [Hz]. Matches ``reorient_z.py:self.hz = 30``."""

LEAP_DOF_LOWER: Final[tuple[float, ...]] = (
    -0.3140, -0.3490, -0.3140, -0.3140,
    -1.0470, -0.4700, -1.0470, -1.0470,
    -0.5060, -1.2000, -0.5060, -0.5060,
    -0.3660, -1.3400, -0.3660, -0.3660,
)
"""Lower joint limits in sim order (radians). Source: ``get_leap_hand_joint_limits``."""

LEAP_DOF_UPPER: Final[tuple[float, ...]] = (
    2.2300, 2.0940, 2.2300, 2.2300,
    1.0470, 2.4430, 1.0470, 1.0470,
    1.8850, 1.9000, 1.8850, 1.8850,
    2.0420, 1.8800, 2.0420, 2.0420,
)
"""Upper joint limits in sim order (radians). Source: ``get_leap_hand_joint_limits``."""

SIM_TO_REAL_IDX: Final[tuple[int, ...]] = (4, 0, 8, 12, 6, 2, 10, 14, 7, 3, 11, 15, 1, 5, 9, 13)
"""Permutation: given a 16-vector in sim order, ``v[SIM_TO_REAL_IDX]`` yields Dynamixel order."""

REAL_TO_SIM_IDX: Final[tuple[int, ...]] = (1, 12, 5, 9, 0, 13, 4, 8, 2, 14, 6, 10, 3, 15, 7, 11)
"""Inverse permutation: given a 16-vector in Dynamixel order, ``v[REAL_TO_SIM_IDX]`` yields sim order."""

SIM_TO_REAL_RAD_OFFSET: Final[float] = 3.14159
"""``q_real = q_sim + SIM_TO_REAL_RAD_OFFSET`` applied before writing to Dynamixel."""

DEFAULT_GRASP_POSE_SIM: Final[tuple[float, ...]] = (
    0.000, 0.500, 0.000, 0.000,
    -0.750, 1.300, 0.000, 0.750,
    1.750, 1.500, 1.750, 1.750,
    0.000, 1.000, 0.000, 0.000,
)
"""Sim-order grasp pose from ``reorient_z.py:fetch_grasp_state``.

This is the pose the real hand is commanded to before policy execution. We
expose it so bring-up scripts can optionally use it as ``q0`` instead of zeros.
"""

DYNAMIXEL_DEFAULT_KP: Final[float] = 800.0
DYNAMIXEL_DEFAULT_KI: Final[float] = 0.0
DYNAMIXEL_DEFAULT_KD: Final[float] = 200.0
DYNAMIXEL_DEFAULT_CURRENT_LIMIT_MA: Final[float] = 500.0
"""Dynamixel servo defaults documented in ``reorient_z.py``. Not used by the
sim backend; kept here so the real backend can stay in one place."""


def _assert_permutation(name: str, perm: tuple[int, ...]) -> None:
    if sorted(perm) != list(range(NUM_JOINTS)):
        raise RuntimeError(f"{name} is not a valid permutation of 0..{NUM_JOINTS - 1}: {perm}")


def validate_constants() -> None:
    """Defensive sanity check; call during backend init to fail fast on corruption."""

    if len(LEAP_SIM_JOINT_ORDER) != NUM_JOINTS:
        raise RuntimeError(f"LEAP_SIM_JOINT_ORDER must have {NUM_JOINTS} entries")
    if len(LEAP_DOF_LOWER) != NUM_JOINTS or len(LEAP_DOF_UPPER) != NUM_JOINTS:
        raise RuntimeError("Joint-limit tables must have length 16")
    _assert_permutation("SIM_TO_REAL_IDX", SIM_TO_REAL_IDX)
    _assert_permutation("REAL_TO_SIM_IDX", REAL_TO_SIM_IDX)
    for i in range(NUM_JOINTS):
        if REAL_TO_SIM_IDX[SIM_TO_REAL_IDX[i]] != i:
            raise RuntimeError(
                f"REAL_TO_SIM_IDX is not the inverse of SIM_TO_REAL_IDX at position {i}"
            )
        if LEAP_DOF_LOWER[i] >= LEAP_DOF_UPPER[i]:
            raise RuntimeError(
                f"LEAP_DOF_LOWER[{i}]={LEAP_DOF_LOWER[i]} is not strictly less than "
                f"LEAP_DOF_UPPER[{i}]={LEAP_DOF_UPPER[i]}"
            )
