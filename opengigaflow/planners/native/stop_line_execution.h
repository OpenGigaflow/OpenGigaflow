#ifndef OPENGIGAFLOW_PLANNERS_NATIVE_STOP_LINE_EXECUTION_H
#define OPENGIGAFLOW_PLANNERS_NATIVE_STOP_LINE_EXECUTION_H

#include "tracked_dynamics.h"

#include <Python.h>

static float full_braking_distance(const PlannerWorld *world, int agent_idx) {
    DetachedVehicle vehicle;
    detach_vehicle(world, agent_idx, &vehicle);
    if (vehicle_is_disturbed(&vehicle.env, &vehicle.agent)) {
        return INFINITY;
    }
    float distance_meters = 0.0f;
    for (int tick = 1; tick < PDM_MAX_ROLLOUT_STEPS; tick++) {
        float speed_mps = vehicle.agent.sim_speed_signed;
        if (vehicle_is_at_rest(&vehicle.agent)) {
            return distance_meters;
        }
        command_full_stop(&vehicle, 0.0f);
        move_vehicle(&vehicle);
        distance_meters
            += 0.5f * (fmaxf(speed_mps, 0.0f) + fmaxf(vehicle.agent.sim_speed_signed, 0.0f)) * world->env->dt;
    }
    return vehicle.agent.sim_speed_signed <= PDM_SPEED_EPSILON_MPS ? distance_meters : INFINITY;
}

// whether the tail of a vehicle at a route pose is past the stop line
static bool tail_has_cleared(const Agent *agent, const StopLineFrame *frame, const PDMRoutePose *pose) {
    float heading_x = cosf(pose->heading_radians);
    float heading_y = sinf(pose->heading_radians);
    float along = heading_x * frame->along_x + heading_y * frame->along_y;
    float across = fabsf(heading_y * frame->along_x - heading_x * frame->along_y);
    float rear_offset_meters = 0.5f * agent->sim_length * along
        + fmaxf(0.5f * agent->sim_width * across, RED_LIGHT_TAIL_CLEARANCE_M * along);
    float center_past_meters = (pose->x - frame->mid_x) * frame->along_x + (pose->y - frame->mid_y) * frame->along_y;
    return along > 0.0f && center_past_meters > rear_offset_meters;
}

// whether full throttle takes the whole vehicle over the line before the light turns red
static bool yellow_can_clear(
    const PlannerWorld *world,
    int agent_idx,
    IDMLaneProjection projection,
    const PDMControlStop *control,
    int yellow_ticks) {
    DetachedVehicle vehicle;
    detach_vehicle(world, agent_idx, &vehicle);
    if (yellow_ticks <= 0 || vehicle_is_disturbed(&vehicle.env, &vehicle.agent)) {
        return false;
    }
    Drive *env = world->env;
    Agent *live = &env->agents[agent_idx];
    vehicle.command[0] = 1.0f;
    vehicle.command[1] = 0.0f;
    float speed_scale = live->reward_coefs[REWARD_COEF_SPEED];
    if (speed_scale > 0.0f) {
        float route_speed_mps = fmaxf(live->sim_speed_signed, pdm_desired_speed(env, live));
        vehicle.env.base_max_speed_mps = fminf(env->base_max_speed_mps, route_speed_mps / speed_scale);
    }
    float distance_meters = 0.0f;
    for (int tick = 0; tick < yellow_ticks && tick < PDM_MAX_ROLLOUT_STEPS - 1; tick++) {
        float previous_speed_mps = vehicle.agent.sim_speed_signed;
        move_vehicle(&vehicle);
        distance_meters += 0.5f * (previous_speed_mps + vehicle.agent.sim_speed_signed) * env->dt;
        if (distance_meters <= control->route_distance_meters) {
            continue;
        }
        PDMRoutePose pose;
        if (!pdm_sample_route_pose(env, live, projection, distance_meters, 0.0f, &pose)) {
            return false;
        }
        if (tail_has_cleared(live, &control->frame, &pose)) {
            return true;
        }
    }
    return false;
}

static int yellow_onset_timestep(const Drive *env, const TrafficControlElement *light) {
    int onset = env->timestep;
    if (light->states == NULL || onset < 0 || onset >= light->state_size) {
        return onset;
    }
    while (onset > 0 && light->states[onset - 1] == TRAFFIC_CONTROL_STATE_YELLOW) {
        onset--;
    }
    return onset;
}

// stop when that is comfortable; else drive on when the line can be cleared in time; else stop if that is possible
static bool should_stop_at_yellow(
    const PlannerWorld *world,
    int agent_idx,
    IDMLaneProjection projection,
    const PDMControlStop *control,
    int onset) {
    const Drive *env = world->env;
    const Agent *agent = &env->agents[agent_idx];
    float usable_meters = pdm_usable_gap(agent, control);
    float comfortable_meters = pdm_comfortable_stop_meters(env, fmaxf(0.0f, agent->sim_speed_signed));
    bool can_stop = full_braking_distance(world, agent_idx) <= usable_meters;
    if (can_stop && comfortable_meters <= usable_meters) {
        return true;
    }
    bool training_cycle = !env->eval_mode || env->eval_training_render;
    float yellow_seconds = training_cycle ? env->traffic_light_yellow_min_s : TL_DEFAULT_YELLOW_DURATION;
    int yellow_ticks = onset > 0 ? duration_to_steps(yellow_seconds, env->dt) - (env->timestep - onset) - 1 : 0;
    return can_stop && !yellow_can_clear(world, agent_idx, projection, control, yellow_ticks);
}

// 1 to stop, 0 to drive on, -1 with a Python error; the first decision of a yellow phase is kept in yellow_decisions
static int yellow_stop_decision(
    const PlannerWorld *world,
    int agent_idx,
    IDMLaneProjection projection,
    const PDMControlStop *control,
    PyObject *yellow_decisions) {
    int onset = yellow_onset_timestep(world->env, &world->env->traffic_elements[control->traffic_idx]);
    PyObject *key = Py_BuildValue("(ii)", control->traffic_idx, onset);
    if (key == NULL) {
        return -1;
    }
    PyObject *decided = PyDict_GetItemWithError(yellow_decisions, key);
    if (decided != NULL || PyErr_Occurred()) {
        Py_DECREF(key);
        return decided != NULL ? PyObject_IsTrue(decided) : -1;
    }
    bool stop = should_stop_at_yellow(world, agent_idx, projection, control, onset);
    int status = PyDict_SetItem(yellow_decisions, key, stop ? Py_True : Py_False);
    Py_DECREF(key);
    return status < 0 ? -1 : stop;
}

// the nearest control on the route that the vehicle has to stop for; a Python error may be pending afterwards
static PDMControlStop select_control_stop(
    const PlannerWorld *world,
    int agent_idx,
    IDMLaneProjection projection,
    float lookahead_meters,
    PyObject *yellow_decisions) {
    PDMControlStop nearest = {.traffic_idx = -1, .route_distance_meters = INFINITY};
    for (int traffic_idx = 0; traffic_idx < world->env->num_traffic_elements; traffic_idx++) {
        PDMControlStop stop;
        if (!pdm_route_control_stop(world, agent_idx, projection, traffic_idx, CONTROLS_ALL, lookahead_meters, &stop)) {
            continue;
        }
        int must_stop
            = stop.is_yellow ? yellow_stop_decision(world, agent_idx, projection, &stop, yellow_decisions) : 1;
        if (must_stop < 0) {
            break;
        }
        if (must_stop && stop.route_distance_meters < nearest.route_distance_meters) {
            nearest = stop;
        }
    }
    return nearest;
}

// yellow_decisions belongs to the caller: {(light, onset timestep): stop}
static PDMQueryResult plan_vehicle(
    const PlannerWorld *world,
    int agent_idx,
    float prediction_horizon_s,
    PyObject *yellow_decisions,
    int lateral_idx) {
    Drive *env = world->env;
    IDMLaneProjection projection;
    PDMQueryInvalidReason reason = pdm_query_project(env, agent_idx, &projection);
    if (reason != PDM_QUERY_OK) {
        return pdm_query_invalid(reason);
    }
    float lookahead_meters = pdm_control_lookahead(env, &env->agents[agent_idx], prediction_horizon_s);
    PDMControlStop control = select_control_stop(world, agent_idx, projection, lookahead_meters, yellow_decisions);
    return pdm_query_plan_on_route(env, agent_idx, projection, prediction_horizon_s, control, lateral_idx);
}

typedef struct {
    const double (*reference)[PLAN_COLUMN_COUNT]; // NULL: brake to a stop
    int count;
    const float *first_command; // NULL: the reference decides
    int brake_tick;
    bool ends_at_rest;
} StopLineDrive;

// 1 when the front crosses the stop line on the way, 0 when it stays behind, -1 when the drive cannot be projected
static int drive_crosses_line(
    DetachedVehicle vehicle,
    const StopLineFrame *frame,
    StopLineDrive drive,
    float first_out[2]) {
    vehicle.env.agents = &vehicle.agent;
    vehicle.env.actions = (void *) vehicle.command;
    int crossed = 0;
    for (int tick = 1; tick < drive.count; tick++) {
        if (tick == 1 && drive.first_command) {
            memcpy(vehicle.command, drive.first_command, sizeof(vehicle.command));
        } else if (drive.reference) {
            tracked_command(&vehicle, drive.reference, tick, drive.count, drive.brake_tick);
        } else {
            command_full_stop(&vehicle, drive.first_command ? drive.first_command[1] : 0.0f);
        }
        if (tick == 1 && first_out) {
            memcpy(first_out, vehicle.command, sizeof(vehicle.command));
        }
        double state[TRACKED_STATE_COUNT];
        bool offroad;
        if (!tracked_advance(&vehicle, state, &offroad)) {
            return -1;
        }
        crossed |= pdm_agent_front_gap(&vehicle.agent, frame) <= 0.0f;
        if (drive.ends_at_rest && vehicle_is_at_rest(&vehicle.agent)) {
            return crossed;
        }
    }
    return crossed;
}

// keeps the command when it and full braking after it both stay behind the line, else writes the braking fallback
EXPORT int project_stop_line_command(
    const PlannerWorld *world,
    int agent_idx,
    int light_idx,
    const double (*retimed)[PLAN_COLUMN_COUNT],
    const double (*native)[PLAN_COLUMN_COUNT],
    int count,
    const float first[2],
    int brake_tick,
    float fallback[2]) {
    DetachedVehicle vehicle;
    StopLineFrame frame;
    if (count < 2 || count > PDM_MAX_ROLLOUT_STEPS || !tracked_detach(world, agent_idx, &vehicle) || light_idx < 0
        || light_idx >= vehicle.env.num_traffic_elements
        || !compute_stop_line_frame(&vehicle.env.traffic_elements[light_idx], &frame)) {
        return STOP_COMMAND_UNAVAILABLE;
    }
    StopLineDrive planned = {retimed, count, first, brake_tick, false};
    int crosses = drive_crosses_line(vehicle, &frame, planned, NULL);
    StopLineDrive braked = {native, count, first, 1, true};
    int loses_stop = crosses < 0 ? -1 : drive_crosses_line(vehicle, &frame, braked, NULL);
    if (loses_stop < 0) {
        return STOP_COMMAND_UNAVAILABLE;
    }
    if (!crosses && !loses_stop) {
        return STOP_COMMAND_CLEAR;
    }
    StopLineDrive replaced = {native, count, NULL, 1, true};
    int fallback_crosses = drive_crosses_line(vehicle, &frame, replaced, fallback);
    if (fallback_crosses < 0) {
        return STOP_COMMAND_UNAVAILABLE;
    }
    return fallback_crosses ? STOP_COMMAND_FALLBACK_CROSSES : STOP_COMMAND_FALLBACK;
}

#endif
