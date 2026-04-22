"""Newton + ``sap_pd`` backend for :class:`LeapSapPdController`.

This module imports Isaac Lab and Warp. It must therefore only be imported
**after** :class:`isaaclab.app.AppLauncher` has been instantiated. The
deployment host that wires up the real Dynamixel backend does not import this
module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .constants import (
    CONTROL_HZ_DEFAULT,
    LEAP_SIM_JOINT_ORDER,
    NUM_JOINTS,
    validate_constants,
)


@dataclass
class SimBackendCfg:
    """Knobs the demo script exposes to the sim backend."""

    num_envs: int = 1
    device: str = "cuda:0"
    env_spacing: float = 0.75
    """Matches ``LeapHandEnvCfg.scene.env_spacing``."""

    control_hz: float = CONTROL_HZ_DEFAULT
    """Sim physics dt is ``1 / (control_hz * decimation)`` = ``1 / 120`` by default."""

    decimation: int = 4
    """Physics steps per control tick. Kept equal to the upstream leap_hand env."""

    num_substeps: int = 10
    """Forwarded to ``NewtonCfg.num_substeps``; same as the ``sap_gpu_pd`` preset."""

    use_cuda_graph: bool = False
    debug_mode: bool = False

    # sap_pd solver knobs (mirror the sap_gpu_pd preset in
    # isaaclab_tasks/direct/leap_hand/leap_hand_env_cfg.py:148-167)
    sap_k: float = 1e4
    sap_tau_d: float = 0.01
    sap_mu: float = 0.5
    sap_max_rigid_contact: int = 200
    sap_contact_margin: float = 0.003
    sap_joint_target_ke: float = 1.0
    sap_joint_target_kd: float = 0.1
    sap_joint_target_mode: str = "position"
    sap_shape_material_ke: float = 1e3
    sap_max_iters: int = 16
    sap_float_precision: str = "fp64"
    sap_pd_stage: str = "stage2"
    sap_limit_stage: str = "stage2"

    # Isaac Lab ImplicitActuatorCfg knobs. When ``bypass_actuator_pd`` is True
    # we clobber stiffness/damping to zero so PD is owned entirely by sap_pd
    # stage-1 (the "fixed-PD" semantics the deployment target cares about).
    actuator_stiffness: float = 3.0
    actuator_damping: float = 0.2
    actuator_effort_limit: float = 0.2196
    actuator_friction: float = 0.02
    actuator_armature: float = 0.00149376
    bypass_actuator_pd: bool = False


class SimLeapHandBackend:
    """Wraps :class:`InteractiveScene` + :class:`Articulation` over Newton sap_pd.

    The caller is expected to have already launched the Kit app via
    :class:`isaaclab.app.AppLauncher` before constructing this backend.
    """

    def __init__(self, cfg: SimBackendCfg):
        validate_constants()
        self._cfg = cfg

        # Lazy imports (Kit must already be running).
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg, AssetBaseCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sim import SimulationCfg, SimulationContext
        from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
        from isaaclab.utils import configclass

        from isaaclab_assets.robots.leap_hand import LEAP_HAND_NEWTON_SAP_FIXED_CFG
        from isaaclab_newton.physics import NewtonCfg, SapPdSolverCfg

        # Build SimulationCfg with Newton + sap_pd inline (no task dependency).
        dt_physics = 1.0 / (cfg.control_hz * cfg.decimation)
        sim_cfg = SimulationCfg(
            dt=dt_physics,
            render_interval=cfg.decimation,
            device=cfg.device,
            physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
            physics=NewtonCfg(
                solver_cfg=SapPdSolverCfg(
                    k=cfg.sap_k,
                    tau_d=cfg.sap_tau_d,
                    mu=cfg.sap_mu,
                    max_rigid_contact=cfg.sap_max_rigid_contact,
                    contact_margin=cfg.sap_contact_margin,
                    joint_target_ke=cfg.sap_joint_target_ke,
                    joint_target_kd=cfg.sap_joint_target_kd,
                    joint_target_mode=cfg.sap_joint_target_mode,
                    shape_material_ke=cfg.sap_shape_material_ke,
                    sap_max_iters=cfg.sap_max_iters,
                    float_precision=cfg.sap_float_precision,
                    pd_stage=cfg.sap_pd_stage,
                    limit_stage=cfg.sap_limit_stage,
                ),
                num_substeps=cfg.num_substeps,
                use_cuda_graph=cfg.use_cuda_graph,
                debug_mode=cfg.debug_mode,
            ),
        )
        self._sim = SimulationContext(sim_cfg)

        # Articulation: reuse the repaired Newton/SAP LEAP asset, overriding
        # actuator gains when we want the PD to live entirely inside sap_pd.
        actuator_stiffness = 0.0 if cfg.bypass_actuator_pd else cfg.actuator_stiffness
        actuator_damping = 0.0 if cfg.bypass_actuator_pd else cfg.actuator_damping
        robot_cfg = LEAP_HAND_NEWTON_SAP_FIXED_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            init_state=LEAP_HAND_NEWTON_SAP_FIXED_CFG.init_state.replace(
                pos=(0.0, 0.0, 0.5),
                rot=(0.5, 0.5, -0.5, 0.5),
                joint_pos={"a_.*": 0.0},
            ),
            actuators={
                "fingers": ImplicitActuatorCfg(
                    joint_names_expr=[".*"],
                    effort_limit_sim=cfg.actuator_effort_limit,
                    stiffness=actuator_stiffness,
                    damping=actuator_damping,
                    friction=cfg.actuator_friction,
                    armature=cfg.actuator_armature,
                ),
            },
        )

        @configclass
        class _LeapSapPdSceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(
                prim_path="/World/defaultGroundPlane",
                spawn=sim_utils.GroundPlaneCfg(),
            )
            dome_light = AssetBaseCfg(
                prim_path="/World/Light",
                spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
            )
            robot: ArticulationCfg = robot_cfg

        scene_cfg = _LeapSapPdSceneCfg(
            num_envs=cfg.num_envs, env_spacing=cfg.env_spacing, replicate_physics=True
        )
        self._scene = InteractiveScene(scene_cfg)

        self._sim.reset()
        self._robot = self._scene["robot"]

        # Build the permutation LEAP-sim-order -> Articulation joint order.
        joint_name_to_idx = {name: i for i, name in enumerate(self._robot.joint_names)}
        missing = [name for name in LEAP_SIM_JOINT_ORDER if name not in joint_name_to_idx]
        if missing:
            raise RuntimeError(
                "Articulation is missing expected LEAP joints; got "
                f"{list(self._robot.joint_names)}, missing {missing}"
            )
        self._sim_to_art = torch.tensor(
            [joint_name_to_idx[name] for name in LEAP_SIM_JOINT_ORDER],
            dtype=torch.long,
            device=self._sim.device,
        )
        self._art_to_sim = torch.empty_like(self._sim_to_art)
        self._art_to_sim[self._sim_to_art] = torch.arange(
            NUM_JOINTS, device=self._sim.device, dtype=torch.long
        )

        if self._robot.num_joints != NUM_JOINTS:
            raise RuntimeError(
                f"Expected {NUM_JOINTS} joints on the LEAP articulation, got {self._robot.num_joints}"
            )

        self._dt_control = float(cfg.decimation) * dt_physics
        self._dt_physics = dt_physics
        self._sim_time = 0.0
        self._is_closed = False

    # -- Backend interface -------------------------------------------------

    @property
    def num_instances(self) -> int:
        return int(self._robot.num_instances)

    @property
    def device(self) -> torch.device:
        return torch.device(self._sim.device)

    @property
    def dt(self) -> float:
        return self._dt_control

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(self._robot.joint_names)

    @property
    def sim_to_articulation_index(self) -> torch.Tensor:
        """Permutation such that ``v[sim_to_articulation_index]`` maps sim-order to art-order."""
        return self._sim_to_art

    @property
    def articulation_to_sim_index(self) -> torch.Tensor:
        """Permutation such that ``v[articulation_to_sim_index]`` maps art-order to sim-order."""
        return self._art_to_sim

    def reset(self, q0: torch.Tensor) -> None:
        """Drive joints to ``q0`` (sim order) and write root pose from the asset default."""

        import warp as wp

        self._ensure_open()
        q0 = q0.to(device=self.device, dtype=torch.float32)

        root_pose = wp.to_torch(self._robot.data.default_root_pose).clone()
        root_pose[:, :3] += self._scene.env_origins
        self._robot.write_root_pose_to_sim_index(root_pose=root_pose)
        root_vel = wp.to_torch(self._robot.data.default_root_vel).clone()
        self._robot.write_root_velocity_to_sim_index(root_velocity=root_vel)

        joint_pos_art = q0[:, self._art_to_sim]
        joint_vel_art = torch.zeros_like(joint_pos_art)
        self._robot.write_joint_position_to_sim_index(position=joint_pos_art)
        self._robot.write_joint_velocity_to_sim_index(velocity=joint_vel_art)

        self._scene.reset()
        self._sim_time = 0.0

    def step(self, target_sim: torch.Tensor) -> dict[str, torch.Tensor]:
        """Apply ``target_sim`` for one control tick (``decimation`` physics steps)."""

        import warp as wp

        self._ensure_open()
        target_sim = target_sim.to(device=self.device, dtype=torch.float32)
        target_art = target_sim[:, self._art_to_sim]

        self._robot.set_joint_position_target_index(target=target_art)

        for _ in range(self._cfg.decimation):
            self._scene.write_data_to_sim()
            self._sim.step()
            self._scene.update(self._dt_physics)
        self._sim_time += self._dt_control

        # ``robot.data.joint_pos`` / ``joint_vel`` are Warp arrays. Convert to
        # torch before applying the sim-order permutation (Warp's fancy index
        # path does not accept torch index tensors).
        pos_art = wp.to_torch(self._robot.data.joint_pos)
        vel_art = wp.to_torch(self._robot.data.joint_vel)
        pos_sim = pos_art[:, self._sim_to_art]
        vel_sim = vel_art[:, self._sim_to_art]
        return {"position": pos_sim, "velocity": vel_sim}

    def close(self) -> None:
        self._is_closed = True

    # -- Introspection helpers used by the demo ---------------------------

    def env_origins(self) -> torch.Tensor:
        return self._scene.env_origins

    def sim_context(self):
        return self._sim

    def is_app_running(self) -> bool:
        return bool(self._sim.app.is_running()) if hasattr(self._sim, "app") else True

    # -- Internal ---------------------------------------------------------

    def _ensure_open(self) -> None:
        if self._is_closed:
            raise RuntimeError("SimLeapHandBackend has been closed")


__all__ = ["SimBackendCfg", "SimLeapHandBackend"]
