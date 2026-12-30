#ifndef OPENGIGAFLOW_PLANNERS_NATIVE_LANE_LABEL_H
#define OPENGIGAFLOW_PLANNERS_NATIVE_LANE_LABEL_H

#include "planner_interface.h"

typedef struct {
    bool offroad;
    int lane_idx;
    float score; // the engine's lane score without its switch threshold, lower is better
} LaneLabel;

// the engine's lane choice for a vehicle that was on previous_lane_idx
static LaneLabel engine_lane_label(Drive *env, const Agent *agent, int previous_lane_idx) {
    LaneLabel label = {.offroad = true, .lane_idx = -1};
    int cell_idx = get_grid_index(env, agent->sim_x, agent->sim_y);
    if (cell_idx < 0) {
        return label;
    }
    Agent probe = *agent;
    probe.current_lane_idx = previous_lane_idx;
    int segment_idx;
    float signed_distance_meters, lane_heading;
    find_lane_and_offroad(
        env,
        &probe,
        cell_idx,
        &label.offroad,
        &label.lane_idx,
        &segment_idx,
        &signed_distance_meters,
        &lane_heading);
    float distance_penalty = fabsf(signed_distance_meters) / LANE_DISTANCE_NORMALIZATION;
    float heading_penalty = fabsf(compute_heading_diff(agent->sim_heading, lane_heading)) / M_PI;
    label.score = LANE_SELECTION_DISTANCE_WEIGHT * distance_penalty + LANE_SELECTION_HEADING_WEIGHT * heading_penalty;
    return label;
}

// the visit of lane_idx being driven: entered from the previous lane first, then not behind the route progress
static int active_route_visit(const Agent *agent, const VehicleMemory *memory, int lane_idx) {
    int progress_idx = agent->current_route_idx > 0 ? agent->current_route_idx - 1 : 0;
    int best_route_idx = -1;
    int best_rank = -1;
    for (int route_idx = 0; route_idx < agent->route_length; route_idx++) {
        if (agent->route[route_idx] != lane_idx) {
            continue;
        }
        bool entered_from_previous = route_idx > 0 && agent->route[route_idx - 1] == memory->previous_lane_idx;
        int rank = 2 * entered_from_previous + (route_idx >= progress_idx);
        if (rank > best_rank) {
            best_rank = rank;
            best_route_idx = route_idx;
        }
    }
    return best_route_idx;
}

static int next_route_lane(const Agent *agent, const VehicleMemory *memory) {
    if (agent->route == NULL || agent->current_lane_idx == -1) {
        return -1;
    }
    int route_idx = active_route_visit(agent, memory, agent->current_lane_idx);
    return route_idx >= 0 && route_idx + 1 < agent->route_length ? agent->route[route_idx + 1] : -1;
}

// the engine's lane choice, but the next lane of the route needs no switch threshold
static LaneLabel route_lane_label(Drive *env, const Agent *agent, const VehicleMemory *memory) {
    LaneLabel label = engine_lane_label(env, agent, agent->current_lane_idx);
    int next_lane_idx = next_route_lane(agent, memory);
    if (next_lane_idx == -1 || label.lane_idx == next_lane_idx) {
        return label;
    }
    LaneLabel next = engine_lane_label(env, agent, next_lane_idx);
    if (next.lane_idx != next_lane_idx) {
        return label;
    }
    bool keeps_lane = label.lane_idx == agent->current_lane_idx && label.score <= next.score;
    return keeps_lane ? label : next;
}

static void forget_vehicle(PlannerWorld *world, int agent_idx) {
    int lane_idx = world->env->agents[agent_idx].current_lane_idx;
    world->memory[agent_idx] = (VehicleMemory) {
        .label_lane_idx = lane_idx,
        .driven_lane_idx = lane_idx,
        .previous_lane_idx = -1,
        .stop_sign_idx = -1,
    };
}

// relabels a vehicle that the engine has just moved, starting from its label before that move
static void refresh_lane_label(PlannerWorld *world, int agent_idx, bool offroad_has_no_lane) {
    Agent *agent = &world->env->agents[agent_idx];
    VehicleMemory *memory = &world->memory[agent_idx];
    if (agent->controller == CONTROLLER_POLICY && agent->sim_x != INVALID_POSITION) {
        agent->current_lane_idx = memory->label_lane_idx;
        LaneLabel label = route_lane_label(world->env, agent, memory);
        agent->current_lane_idx = offroad_has_no_lane && label.offroad ? -1 : label.lane_idx;
    }
    int lane_idx = memory->label_lane_idx = agent->current_lane_idx;
    if (lane_idx == -1 || lane_idx == memory->driven_lane_idx) {
        return;
    }
    if (memory->driven_lane_idx != -1) {
        memory->previous_lane_idx = memory->driven_lane_idx;
    }
    memory->driven_lane_idx = lane_idx;
}

#endif
