"""MuJoCo dual-arm physics simulation package for Dobot X-Trainer.

Do not import this package from lightweight CLI/config-validation paths so
checking help or doctor commands never pulls in MuJoCo or OpenGL.
"""
from .simulator import DobotXTrainerMuJoCoSimulator

__all__ = ["DobotXTrainerMuJoCoSimulator"]
