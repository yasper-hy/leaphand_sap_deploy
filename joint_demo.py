#!/usr/bin/env python3
"""Per-joint PD bring-up for a physical LEAP hand (and optional sap_pd sim).

Two backends are exposed via ``--backend``:

* ``real`` : Dynamixel-driven physical LEAP hand. This is the primary use
             case for this repository. Requires ``dynamixel_sdk`` and
             ``DynamixelClient`` (from ``LEAP_Hand_Isaac_Lab`` on
             ``PYTHONPATH``). Fails loudly on hosts without the hand.
* ``sim``  : Newton + ``sap_pd`` inside Isaac Lab. Only functional when this
             script is invoked from the upstream fork
             (``yasper-hy/repose_newton``, branch
             ``codex/leap-sap-repro-sync``) with Isaac Lab installed.
             Included here for reference; importing Isaac Lab is lazy.

Usage on the hardware host::

    python joint_demo.py --backend real --hold-joint-idx 0 \
        --amplitude 0.1 --frequency 0.25 --duration 3
    python joint_demo.py --backend real --amplitude 0.25 --duration 8

See ``README.md`` for the full deployment walk-through and safety checklist.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from leap_sap_pd.constants import (  # noqa: E402  (import after sys.path edit)
    CONTROL_HZ_DEFAULT,
    DEFAULT_GRASP_POSE_SIM,
    LEAP_SIM_JOINT_ORDER,
    NUM_JOINTS,
)


def _parse_args() -> tuple[argparse.Namespace, list[str]]:
    """Parse our args; leave AppLauncher flags (``--headless`` etc.) as extras.

    Returns:
        The parsed :class:`argparse.Namespace` and the list of unknown tokens
        that the sim backend forwards verbatim to :class:`AppLauncher`.
    """

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("sim", "real"), default="sim")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--duration", type=float, default=10.0, help="Seconds of closed-loop control.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--control-hz", type=float, default=CONTROL_HZ_DEFAULT)
    parser.add_argument("--amplitude", type=float, default=0.3, help="Sinusoid amplitude [rad].")
    parser.add_argument("--frequency", type=float, default=0.5, help="Sinusoid frequency [Hz].")
    parser.add_argument(
        "--phase-stride",
        type=float,
        default=2.0 * math.pi / NUM_JOINTS,
        help="Per-joint phase offset [rad]. Default staggers all 16 joints evenly.",
    )
    parser.add_argument(
        "--per-joint-freq",
        default=None,
        help="Comma-separated 16 floats overriding --frequency per joint.",
    )
    parser.add_argument(
        "--hold-joint-idx",
        type=int,
        default=None,
        help="If set, lock every joint at q0 except this index and animate only that one.",
    )
    parser.add_argument(
        "--use-grasp-pose",
        dest="use_grasp_pose",
        action="store_true",
        default=None,
        help=(
            "Force q0 to the LEAP reference grasp pose (mirrors reorient_z.py). "
            "Default: ON for --backend real, OFF for --backend sim."
        ),
    )
    parser.add_argument(
        "--zero-pose",
        dest="use_grasp_pose",
        action="store_false",
        help=(
            "Force q0 to zeros(16). Only pass this for --backend real if you "
            "have verified the hand is physically near sim-zero; the default "
            "grasp pose is the safer home."
        ),
    )
    parser.add_argument(
        "--usb-port",
        default=None,
        help="(real only) Dynamixel USB device path. Default: probe /dev/ttyUSB0..3.",
    )
    parser.add_argument(
        "--baudrate",
        type=int,
        default=None,
        help="(real only) Dynamixel baudrate. Default: 4_000_000 (LEAP stock).",
    )
    parser.add_argument(
        "--bypass-actuator-pd",
        action="store_true",
        help="(sim only) Zero ImplicitActuatorCfg stiffness/damping so PD lives entirely in sap_pd.",
    )
    parser.add_argument("--log-every", type=int, default=30, help="Print diagnostics every N ticks.")
    parser.add_argument("--dump-npz", default=None, help="Optional path to dump trajectories.")
    parser.add_argument("--seed", type=int, default=1234)
    # Sim-only flags, forwarded to SimBackendCfg.
    parser.add_argument("--num-substeps", type=int, default=10)
    parser.add_argument("--decimation", type=int, default=4)
    parser.add_argument("--use-cuda-graph", action="store_true")
    # Swallow the legacy AppLauncher flag so users who reach for it out of habit
    # don't get an argparse error. sap_pd is Newton-only, so Kit is never
    # launched and there is nothing to put in a viewer anyway.
    parser.add_argument("--headless", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_known_args()


def _parse_per_joint_freq(value: str | None, default: float) -> np.ndarray:
    if value is None:
        return np.full(NUM_JOINTS, default, dtype=np.float64)
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if len(parts) != NUM_JOINTS:
        raise SystemExit(
            f"--per-joint-freq expects {NUM_JOINTS} comma-separated floats, got {len(parts)}"
        )
    return np.asarray([float(p) for p in parts], dtype=np.float64)


def _build_q0(args: argparse.Namespace) -> np.ndarray:
    if args.use_grasp_pose is None:
        use_grasp = args.backend == "real"
    else:
        use_grasp = bool(args.use_grasp_pose)
    if use_grasp:
        return np.asarray(DEFAULT_GRASP_POSE_SIM, dtype=np.float64)
    return np.zeros(NUM_JOINTS, dtype=np.float64)


# ------------------------------- Sim backend --------------------------------


def _run_sim(args: argparse.Namespace, launcher_extras: list[str]) -> int:
    """Build the sap_pd backend and run the control loop.

    sap_pd is a pure Newton + Warp pipeline, so we deliberately **do not** call
    :class:`isaaclab.app.AppLauncher` here. This mirrors what
    :func:`isaaclab_tasks.utils.sim_launcher.launch_simulation` does when it
    detects ``NewtonCfg``: skip Kit bring-up entirely and let
    :class:`SimulationContext` operate in standalone Newton mode.
    """

    if launcher_extras:
        raise SystemExit(f"Unknown CLI arguments: {launcher_extras}")

    import torch

    from leap_sap_pd.controller import LeapSapPdController
    from leap_sap_pd.sim_backend import SimBackendCfg, SimLeapHandBackend

    cfg = SimBackendCfg(
        num_envs=args.num_envs,
        device=args.device,
        control_hz=args.control_hz,
        decimation=args.decimation,
        num_substeps=args.num_substeps,
        use_cuda_graph=args.use_cuda_graph,
        bypass_actuator_pd=args.bypass_actuator_pd,
    )
    backend = SimLeapHandBackend(cfg)
    ctrl = LeapSapPdController(backend, control_hz=args.control_hz)
    print(
        f"[leap_sap_pd] sim backend ready: num_envs={ctrl.num_instances}, "
        f"joint_names={list(ctrl.joint_names)}, dt={ctrl.dt:.6f}s"
    )

    q0_np = _build_q0(args)
    q0_t = torch.as_tensor(q0_np, dtype=torch.float32, device=ctrl.device)
    ctrl.reset(q0_t)

    schedule = _build_schedule(args, q0_np)
    exit_code = _run_control_loop(args, ctrl, schedule)

    ctrl.close()
    return exit_code


# ------------------------------- Real backend -------------------------------


def _run_real(args: argparse.Namespace, launcher_extras: list[str]) -> int:  # noqa: ARG001
    """Wrap :class:`RealLeapHandBackend`. Fails loudly on sim-only hosts.

    Torque is always disabled on exit, including on ``KeyboardInterrupt`` and
    on exceptions raised inside the control loop. Otherwise a panicked Ctrl+C
    would leave the servos hot and locked to the last target.
    """

    import torch

    from leap_sap_pd.controller import LeapSapPdController
    from leap_sap_pd.real_backend import RealLeapHandBackend

    if args.num_envs != 1:
        raise SystemExit("--backend real only supports --num-envs 1.")

    q0_np = _build_q0(args)
    print(
        "[leap_sap_pd] real backend: q0 ="
        f" {'GRASP_POSE' if np.allclose(q0_np, DEFAULT_GRASP_POSE_SIM) else 'ZEROS'}"
        f" (pass --zero-pose or --use-grasp-pose to override)"
    )

    backend = RealLeapHandBackend(
        control_hz=args.control_hz,
        device="cpu",
        usb_port=args.usb_port,
        baudrate=args.baudrate,
    )
    ctrl = LeapSapPdController(backend, control_hz=args.control_hz)

    exit_code = 0
    try:
        q0_t = torch.as_tensor(q0_np, dtype=torch.float32).view(1, NUM_JOINTS)
        ctrl.reset(q0_t)
        schedule = _build_schedule(args, q0_np)
        exit_code = _run_control_loop(args, ctrl, schedule)
    except KeyboardInterrupt:
        print("[leap_sap_pd] KeyboardInterrupt: disabling torque and exiting.")
        exit_code = 130
    finally:
        try:
            ctrl.close()
        except Exception as exc:  # noqa: BLE001 -- best-effort torque disable
            print(f"[leap_sap_pd] warning: ctrl.close() failed: {exc!r}")
    return exit_code


# ----------------------------- Shared control loop --------------------------


def _build_schedule(args: argparse.Namespace, q0: np.ndarray):
    from leap_sap_pd.controller import make_single_joint_schedule, make_sweep_schedule

    if args.hold_joint_idx is not None:
        return make_single_joint_schedule(
            q0=q0,
            joint_idx=args.hold_joint_idx,
            amplitude=args.amplitude,
            frequency_hz=args.frequency,
        )
    per_joint_freq = _parse_per_joint_freq(args.per_joint_freq, args.frequency)
    return make_sweep_schedule(
        q0=q0,
        amplitude=args.amplitude,
        frequency_hz=args.frequency,
        phase_stride_rad=args.phase_stride,
        per_joint_frequency_hz=per_joint_freq,
    )


def _run_control_loop(args: argparse.Namespace, ctrl, schedule) -> int:
    import torch

    from leap_sap_pd.controller import clamp_targets_to_limits

    num_ticks = max(1, int(round(args.duration * ctrl.control_hz)))
    device = ctrl.device
    recorded_t: list[float] = []
    recorded_target: list[np.ndarray] = []
    recorded_q: list[np.ndarray] = []
    recorded_qd: list[np.ndarray] = []

    max_abs_err = 0.0
    max_abs_qd = 0.0
    exit_code = 0

    for tick in range(num_ticks):
        t = ctrl.time_s
        target_np = clamp_targets_to_limits(schedule.sample(t))
        target_tensor = torch.as_tensor(target_np, dtype=torch.float32, device=device)

        try:
            state = ctrl.step(target_tensor)
        except Exception as exc:  # noqa: BLE001 -- diagnostics aid during bring-up
            import traceback

            print(f"[leap_sap_pd] step failed at tick={tick} t={t:.3f}s: {exc}")
            traceback.print_exc()
            exit_code = 1
            break

        q = state["position"]
        qd = state["velocity"]
        if not torch.isfinite(q).all() or not torch.isfinite(qd).all():
            print(f"[leap_sap_pd] non-finite state at tick={tick} t={t:.3f}s")
            exit_code = 1
            break

        err = (q[0] - target_tensor).abs().max().item()
        qd_inf = qd.abs().max().item()
        max_abs_err = max(max_abs_err, err)
        max_abs_qd = max(max_abs_qd, qd_inf)

        if args.dump_npz is not None:
            recorded_t.append(t)
            recorded_target.append(target_np.astype(np.float32))
            recorded_q.append(q[0].detach().cpu().numpy().astype(np.float32))
            recorded_qd.append(qd[0].detach().cpu().numpy().astype(np.float32))

        if tick % max(1, args.log_every) == 0 or tick == num_ticks - 1:
            print(
                f"[leap_sap_pd] tick={tick:5d} t={t:6.3f}s  "
                f"max|q-tgt|={err:+.4f} rad  max|qd|={qd_inf:+.4f} rad/s"
            )

    print(
        f"[leap_sap_pd] summary: ticks={ctrl.tick}, duration={ctrl.time_s:.3f}s, "
        f"max|q-tgt|={max_abs_err:.4f} rad, max|qd|={max_abs_qd:.4f} rad/s, exit_code={exit_code}"
    )

    if args.dump_npz is not None and recorded_t:
        path = Path(args.dump_npz).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            t=np.asarray(recorded_t, dtype=np.float32),
            target=np.stack(recorded_target),
            q=np.stack(recorded_q),
            qd=np.stack(recorded_qd),
            joint_names=np.asarray(LEAP_SIM_JOINT_ORDER),
        )
        print(f"[leap_sap_pd] trajectory dumped to {path}")

    return exit_code


# ----------------------------------- main ----------------------------------


def main() -> int:
    args, launcher_extras = _parse_args()
    if args.backend == "sim":
        return _run_sim(args, launcher_extras)
    return _run_real(args, launcher_extras)


if __name__ == "__main__":
    raise SystemExit(main())
