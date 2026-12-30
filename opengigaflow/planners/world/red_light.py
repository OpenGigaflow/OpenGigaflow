"""Decide whether an engine red-light flag belongs to the vehicle's own lane: a widened line also flags neighbours."""

from collections.abc import Sequence

from opengigaflow.ocean.drive import binding


RED, YELLOW = binding.TRAFFIC_CONTROL_STATE_RED, binding.TRAFFIC_CONTROL_STATE_YELLOW
TRAFFIC_LIGHT = binding.TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT
APPROACH_JOIN_M = 0.5
NOT_RED_LABELS = frozenset(("OWN_LANE_NOT_RED", "OWN_APPROACH_NOT_RED"))


def lane_lights(traffic: list[dict]) -> dict[int, list[int]]:
    """Lane index -> indices of the lights that control it."""
    lights = {}
    for light_idx, element in enumerate(traffic):
        if element["type"] != TRAFFIC_LIGHT:
            continue
        for lane in element["controlled_lanes"]:
            lights.setdefault(int(lane), []).append(light_idx)
    return lights


def approach_lights(traffic: list[dict], roads: list[dict]) -> dict[int, list[int]]:
    """Lane index -> lights of the lanes that start where this lane ends (controlled lanes lie past the stop line)."""
    starts = [
        (light_idx, int(lane), float(roads[int(lane)]["x"][0]), float(roads[int(lane)]["y"][0]))
        for light_idx, element in enumerate(traffic)
        if element["type"] == TRAFFIC_LIGHT
        for lane in element["controlled_lanes"]
    ]
    lights = {}
    for lane_idx, road in enumerate(roads):
        if not len(road["x"]):
            continue
        end_x, end_y = float(road["x"][-1]), float(road["y"][-1])
        joined = {
            light_idx
            for light_idx, lane, x, y in starts
            if lane != lane_idx and (end_x - x) ** 2 + (end_y - y) ** 2 <= APPROACH_JOIN_M**2
        }
        if joined:
            lights[lane_idx] = sorted(joined)
    return lights


def classify_red_flag(
    own_lights: dict[int, list[int]],
    own_approach_lights: dict[int, list[int]],
    light_states: Sequence[int],
    lanes: list[int],
) -> str:
    """Label one flag from the lights of the lanes the vehicle was on just before and after it."""
    states = {int(light_states[light]) for lane in lanes for light in own_lights.get(lane, [])}
    if states:
        return "OWN_LANE_RED" if RED in states else "OWN_LANE_YELLOW" if YELLOW in states else "OWN_LANE_NOT_RED"
    states = {int(light_states[light]) for lane in lanes for light in own_approach_lights.get(lane, [])}
    if not states:
        return "NO_CONTROLLED_LANE"
    if states == {RED}:
        return "OWN_APPROACH_RED"
    if RED in states:
        return "OWN_APPROACH_MIXED"
    return "OWN_APPROACH_YELLOW" if YELLOW in states else "OWN_APPROACH_NOT_RED"
