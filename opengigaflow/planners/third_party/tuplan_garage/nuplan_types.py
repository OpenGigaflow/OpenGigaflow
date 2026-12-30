"""Minimal stand-ins for the nuplan-devkit types read by the LQR tracker."""

PACIFICA_WHEELBASE_M = 3.089


class VehicleParameters:
    def __init__(self, wheel_base):
        self.wheel_base = float(wheel_base)


class SimulationIteration:
    def __init__(self, index):
        self.index = int(index)


class StateSE2:
    """Named only in type annotations."""


def get_pacifica_parameters():
    return VehicleParameters(PACIFICA_WHEELBASE_M)
