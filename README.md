# leaphand_sap_deploy

Self-contained deployment bundle for driving a physical LEAP hand with the
same command interface used by the `sap_pd` (Newton + generalized GPU SAP with
PD / limit stages) simulator.

The simulator side lives in the upstream fork
[`yasper-hy/repose_newton`](https://github.com/yasper-hy/repose_newton),
branch `codex/leap-sap-repro-sync`. This repo is intentionally minimal — it
only needs `numpy`, `torch`, and `dynamixel-sdk` plus a public clone of
[`LEAP_Hand_Isaac_Lab`](https://github.com/leap-hand/LEAP_Hand_Isaac_Lab)
for `DynamixelClient`. No Isaac Sim / Isaac Lab / CUDA is required on the
hardware host.

## Layout

```
leaphand_sap_deploy/
├── leap_sap_pd/
│   ├── __init__.py
│   ├── constants.py        # sim<->real permutations, joint limits, Dynamixel defaults
│   ├── controller.py       # backend-agnostic LeapSapPdController + sinusoid schedules
│   ├── real_backend.py     # Dynamixel-driven RealLeapHandBackend
│   └── sim_backend.py      # (reference only; needs the upstream sim fork to run)
├── joint_demo.py           # CLI: per-joint periodic sweep against either backend
├── requirements.txt
├── LICENSE
└── README.md
```

## 1. Install on the hardware host

```bash
git clone https://github.com/yasper-hy/leaphand_sap_deploy.git
cd leaphand_sap_deploy
python3 -m venv .venv
source .venv/bin/activate

# For a CPU-only hardware host (typical), install CPU torch first so pip
# does NOT pull the 2GB+ CUDA wheel as a transitive dep:
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

If the hardware host happens to have an NVIDIA GPU and you want CUDA torch
for other reasons, skip the CPU wheel and run `pip install -r
requirements.txt` directly.

`DynamixelClient` ships with LEAP's reference repo; clone it next to this one
and put its utils package on `PYTHONPATH`:

```bash
cd ..
git clone https://github.com/leap-hand/LEAP_Hand_Isaac_Lab.git
cd leaphand_sap_deploy
export PYTHONPATH="$(pwd)/../LEAP_Hand_Isaac_Lab/source/LEAP_Isaaclab/LEAP_Isaaclab:$PYTHONPATH"
```

USB device access for Dynamixel (one-time):

```bash
sudo usermod -a -G dialout "$USER"
# log out and back in, or run: newgrp dialout
```

Verify the hand is enumerated:

```bash
ls -la /dev/ttyUSB*
# should list e.g. /dev/ttyUSB0
```

If your U2D2 shows up under a different path (some udev setups prefer
`/dev/serial/by-id/usb-ROBOTIS_*`), note the path — you will pass it via
`--usb-port` in Section 3.

## 2. Smoke-test the Python side (no hardware needed)

```bash
python -c "from leap_sap_pd import validate_constants; validate_constants(); print('constants OK')"
python -c "from leap_sap_pd import LeapSapPdController, make_sweep_schedule; print('controller OK')"
```

If either line raises `ImportError`, `requirements.txt` isn't fully installed
in the active environment.

## 3. Real-hardware bring-up

### Initial pose (`q0`)

For `--backend real` the CLI defaults `q0` to the LEAP reference **grasp
pose** (see `DEFAULT_GRASP_POSE_SIM` in `leap_sap_pd/constants.py`).
`RealLeapHandBackend.reset()` then reads the servo positions once and
*linearly interpolates* from there to `q0` over 4 seconds before the
sinusoid starts. This is intentional: sim-order zero is not the mechanical
neutral of the LEAP hand, so booting every servo to `q_real = π` in a
single step at `kP=800` can slam a finger.

- Default for `--backend real`: grasp pose (safe home, matches
  `reorient_z.py`).
- Default for `--backend sim`: zeros (matches the sim stack).
- `--zero-pose`: force zeros even for real. Only use this after you've
  confirmed the hand is already physically near sim-zero.
- `--use-grasp-pose`: force grasp pose even for sim. Useful when you want
  the two backends to share an identical trajectory.

### First run

Always start with **one** joint at a small amplitude:

```bash
python joint_demo.py --backend real \
    --hold-joint-idx 0 --amplitude 0.1 --frequency 0.25 --duration 3
```

If the USB device is not at `/dev/ttyUSB[0-3]`, add `--usb-port`:

```bash
python joint_demo.py --backend real \
    --usb-port /dev/serial/by-id/usb-ROBOTIS_USB_to_Dynamixel-... \
    --hold-joint-idx 0 --amplitude 0.1 --frequency 0.25 --duration 3
```

If that joint moves cleanly and the controller's summary line shows finite
`max|q-tgt|` and `max|qd|`, step up slowly:

```bash
# Two joints, still low amplitude
python joint_demo.py --backend real \
    --amplitude 0.15 --frequency 0.35 --duration 5

# Full 16-joint phased sweep (default)
python joint_demo.py --backend real \
    --amplitude 0.25 --frequency 0.5 --duration 8
```

`--backend real` on a host without the hand (or without `dynamixel_sdk` /
`DynamixelClient` on `PYTHONPATH`) raises `RuntimeError` with a full
reproduction recipe rather than silently succeeding.

### Ctrl+C is safe

The CLI wraps the control loop in `try/finally`, so `KeyboardInterrupt`
disables torque on every servo before the process exits (mechanical slop
resumes, servos cool down). You do **not** have to kill power in a hurry.

### Flags

| Flag | Default | Effect |
| ---- | ------- | ------ |
| `--hold-joint-idx N` | off | Lock every joint at `q0` except index `N`, animate only that one. Safest starting point on a new hand. |
| `--use-grasp-pose` | on for real, off for sim | Force q0 to `DEFAULT_GRASP_POSE_SIM`. |
| `--zero-pose` | off | Force q0 to `zeros(16)`. Dangerous for real unless the hand is already near sim-zero. |
| `--amplitude` | 0.3 rad | Sinusoid half-swing. Keep ≤ 0.15 for first power-on. |
| `--frequency` | 0.5 Hz | Sinusoid frequency. Raise gradually. |
| `--per-joint-freq` | `None` | 16 comma-separated floats overriding `--frequency` per joint. |
| `--duration` | 10 s | Closed-loop run length. |
| `--control-hz` | 30 Hz | Outer command rate. |
| `--usb-port` | auto-probe `/dev/ttyUSB[0-3]` | Explicit Dynamixel device path. |
| `--baudrate` | 4000000 | Override Dynamixel baudrate (LEAP stock is 4 Mbps). |
| `--dump-npz PATH` | off | Save target / q / qd trajectories for post-run analysis. |

## 4. Sim <-> real contract (what the controller promises)

Both backends expose the same interface and speak **sim order** on the wire:

- Command: `target_sim: torch.Tensor[num_instances, 16]`, float, radians,
  joint order `a_0 … a_15`.
- State: `{"position": Tensor[num_instances, 16], "velocity": ...}` in the
  same order.
- Rate: 30 Hz control tick. The sim backend (if used) maps this to
  `dt_physics = 1 / 120` with `decimation=4`.

Real-side hardware bus order is the LEAP canonical permutation:

```text
sim_to_real = (4, 0, 8, 12, 6, 2, 10, 14, 7, 3, 11, 15, 1, 5, 9, 13)
real_to_sim = (1, 12, 5, 9, 0, 13, 4, 8, 2, 14, 6, 10, 3, 15, 7, 11)
```

with a scalar offset `q_real = q_sim + π`. These are sourced verbatim from
`LEAP_Hand_Isaac_Lab/source/LEAP_Isaaclab/LEAP_Isaaclab/deployment_scripts/reorient_z.py`.

Joint limits (sim order, radians):

| Joint | Lower  | Upper |
| ----- | ------ | ----- |
| a_0   | -0.314 | 2.230 |
| a_1   | -0.349 | 2.094 |
| a_2   | -0.314 | 2.230 |
| a_3   | -0.314 | 2.230 |
| a_4   | -1.047 | 1.047 |
| a_5   | -0.470 | 2.443 |
| a_6   | -1.047 | 1.047 |
| a_7   | -1.047 | 1.047 |
| a_8   | -0.506 | 1.885 |
| a_9   | -1.200 | 1.900 |
| a_10  | -0.506 | 1.885 |
| a_11  | -0.506 | 1.885 |
| a_12  | -0.366 | 2.042 |
| a_13  | -1.340 | 1.880 |
| a_14  | -0.366 | 2.042 |
| a_15  | -0.366 | 2.042 |

All targets are clamped to this box before they reach either backend. See
`leap_sap_pd/constants.py` for the canonical tables.

## 5. Safety checklist (every run)

- Start with `--hold-joint-idx` and `--amplitude 0.1`. Never dive straight
  into the 16-joint sweep on a freshly powered-up hand.
- Default Dynamixel current limit is 500 mA (programmed by
  `RealLeapHandBackend.__init__`). Do **not** raise without a thermal plan.
- `RealLeapHandBackend.close()` disables torque. Let the script exit
  cleanly, or wrap `KeyboardInterrupt` yourself before disconnecting.
- If a joint buzzes, clicks, or refuses to track: stop immediately. The
  target is past the mechanical limit, the servo is saturating, or a
  gear has slipped.
- The sim-side sap_pd PD (`joint_target_ke / kd`) is **not** involved on the
  real hand — only the Dynamixel servo PD is. `kP / kD / kI` defaults come
  from `leap_sap_pd/constants.py`.

## 6. Optional: simulate on this host too

If you want the same periodic sweep under `sap_pd` simulation (identical
commands, same joint order, same limits), clone the upstream fork and run
`--backend sim`:

```bash
git clone -b codex/leap-sap-repro-sync \
    https://github.com/yasper-hy/repose_newton.git
cd repose_newton/IsaacLab_v3
./isaaclab.sh -i
# then run the copy of joint_demo.py shipped in that tree
./isaaclab.sh -p scripts/tools/leap_sap_pd_joint_demo.py --backend sim --duration 5
```

`--backend sim` inside *this* repo will fail with a clear `ImportError` on
`isaaclab.*` unless Isaac Lab is installed. That is expected.

## 7. Related repositories

- [`yasper-hy/repose_newton`](https://github.com/yasper-hy/repose_newton)
  (branch `codex/leap-sap-repro-sync`) — Newton + sap_pd simulator, policy
  training, sim-side task.
- [`leap-hand/LEAP_Hand_Isaac_Lab`](https://github.com/leap-hand/LEAP_Hand_Isaac_Lab)
  — LEAP hand reference code; source of `DynamixelClient` and the canonical
  `reorient_z.py` deployment script this controller mirrors.

## 8. License

BSD-3-Clause (see `LICENSE`). The `leap_sap_pd/` package is adapted from
code in The Isaac Lab Project and the LEAP hand project; it does not ship
Isaac Lab or LEAP hardware code itself.
