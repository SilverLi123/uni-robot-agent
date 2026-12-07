"""MuJoCo dual-arm physics simulation package for Dobot X-Trainer.

Do not import this package from lightweight CLI/config-validation paths so
checking help or doctor commands never pulls in MuJoCo or OpenGL.
"""
from .devices import (
    MuJoCoXTrainerArm,
    MuJoCoXTrainerCamera,
    MuJoCoXTrainerGripper,
    build_mujoco_xtrainer_devices,
)
from .simulator import DobotXTrainerMuJoCoSimulator

__all__ = [
    "DobotXTrainerMuJoCoSimulator",
    "MuJoCoXTrainerArm",
    "MuJoCoXTrainerCamera",
    "MuJoCoXTrainerGripper",
    "build_mujoco_xtrainer_devices",
]
