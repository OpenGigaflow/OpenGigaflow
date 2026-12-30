"""The array functions of the native extension, called through ctypes."""

import ctypes
from functools import lru_cache

import numpy as np

from . import binding


POINTER, INTEGER = ctypes.c_void_p, ctypes.c_int
# name -> (result, arguments); the first argument is always the planner world
SIGNATURES = {
    "forget_vehicles": (None, [POINTER]),
    "hold_standing_vehicles": (None, [POINTER, POINTER]),
    "update_after_step": (None, [POINTER]),
    "update_after_placement": (None, [POINTER, INTEGER, POINTER]),
    "install_agent_route": (INTEGER, [POINTER, INTEGER, INTEGER, POINTER]),
    "project_tracked_reference": (
        INTEGER,
        [POINTER, INTEGER, POINTER, INTEGER, POINTER, INTEGER, POINTER, POINTER],
    ),
    "check_tracked_command_execution": (
        INTEGER,
        [POINTER, INTEGER, POINTER, INTEGER, INTEGER, POINTER, INTEGER, POINTER, POINTER],
    ),
    "project_stop_line_command": (
        INTEGER,
        [POINTER, INTEGER, INTEGER, POINTER, POINTER, INTEGER, POINTER, INTEGER, POINTER],
    ),
    "path_scorer_surroundings": (INTEGER, [POINTER, INTEGER, POINTER, POINTER]),
    "path_scorer_score": (INTEGER, [POINTER, INTEGER, INTEGER, POINTER, INTEGER, POINTER, POINTER]),
    "path_scorer_is_clear_of_stop_lines": (INTEGER, [POINTER, INTEGER, POINTER, INTEGER]),
}


@lru_cache(maxsize=1)
def native_library() -> ctypes.CDLL:
    library = ctypes.CDLL(binding.__file__)
    for name, (result_type, argument_types) in SIGNATURES.items():
        function = getattr(library, name)
        function.restype, function.argtypes = result_type, argument_types
    return library


def address(array: np.ndarray | None) -> int | None:
    return None if array is None else array.ctypes.data
