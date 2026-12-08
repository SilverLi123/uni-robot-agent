#!/usr/bin/env python3
"""Convert easy_handeye2 `.calib` files (calibrated against x_trainer.urdf) into an
XTrainerCalibrationManifest JSON file for both MuJoCo simulation and hardware Direct mode."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from uni_robot_agent.integrations.dobot_xtrainer.environment.calibration import (
    HANDEYE_CALIBRATION_PATH,
    VENDORED_URDF_PATH,
    convert_easy_handeye2_calibrations,
    save_calibration_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=Path, required=True, help="Path to top_cam_cal.calib (eye_on_base)")
    parser.add_argument("--left", type=Path, required=True, help="Path to left_cam_cal.calib (eye_in_hand on L1_6)")
    parser.add_argument("--right", type=Path, required=True, help="Path to right_cam_cal.calib (eye_in_hand on L2_6)")
    parser.add_argument("--urdf", type=Path, default=VENDORED_URDF_PATH, help="Path to reference x_trainer.urdf")
    parser.add_argument("--station-id", default="xtrainer-lab-01", help="Station identifier written to the manifest")
    parser.add_argument(
        "--output",
        type=Path,
        default=HANDEYE_CALIBRATION_PATH,
        help="Output JSON path (default: gitignored sim/assets/xtrainer_handeye_calibration.json)",
    )
    parser.add_argument("--tcp-offset-m", type=float, default=None, help="Override nominal flange-to-grasp-center offset")
    parser.add_argument("--flange-to-tip-m", type=float, default=None, help="Override flange-to-tip length")
    args = parser.parse_args()

    manifest = convert_easy_handeye2_calibrations(
        top_calib=args.top,
        left_calib=args.left,
        right_calib=args.right,
        urdf_path=args.urdf,
        station_id=args.station_id,
        nominal_tcp_offset_m=args.tcp_offset_m,
        flange_to_tip_m=args.flange_to_tip_m,
    )
    save_calibration_manifest(manifest, args.output)

    print(f"Saved validated calibration manifest -> {args.output.resolve()}")
    print(f"  station_id         : {manifest.station_id}")
    print(f"  physically_verified: {manifest.physically_verified}")
    print(f"  mounts             : left={manifest.mounts['left'].position_m}, right={manifest.mounts['right'].position_m}")
    print(f"  gripper            : tcp={manifest.gripper.nominal_tcp_offset_m:.4f} m, tip={manifest.gripper.flange_to_tip_m:.4f} m")
    for name in ("top", "left_wrist", "right_wrist"):
        t = manifest.cameras[name].transform_array()
        pos = np.round(t[:3, 3], 5).tolist()
        fwd = np.round(t[:3, 2], 5).tolist()
        up = np.round(-t[:3, 1], 5).tolist()
        print(f"  camera[{name:11s}] ({manifest.cameras[name].mount_frame:11s}): pos={pos} fwd={fwd} up={up}")


if __name__ == "__main__":
    main()
