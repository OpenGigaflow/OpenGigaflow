#ifndef OPENGIGAFLOW_PLANNERS_NATIVE_TRACKED_DYNAMICS_H
#define OPENGIGAFLOW_PLANNERS_NATIVE_TRACKED_DYNAMICS_H

#include "lane_label.h"
#include "pdm_query.h"

#define TRACKED_DT_SECONDS 0.1f
#define TRACKED_DT_TOLERANCE_SECONDS 1e-6f
#define TRACKED_CLOCK_TOLERANCE_SECONDS 1e-5
#define TRACKED_MIN_LOOKAHEAD_TICKS 3
#define TRACKED_MIN_AIM_DISTANCE_METERS 0.1f
#define TRACKED_MIN_STEERING_SPEED_MPS 1.0f

// one vehicle in a world that stands still: moving it changes nothing in the live environment
typedef struct {
    Drive env;
    Agent agent;
    float command[2];
    const VehicleMemory *memory;
} DetachedVehicle;

static bool vehicle_is_disturbed(const Drive *env, const Agent *agent) {
    return agent->is_phantom_braker || agent->phantom_braking_counter > 0 || env->pose_noise_xy_m != 0
        || env->pose_noise_yaw_rad != 0;
}

static void detach_vehicle(const PlannerWorld *world, int agent_idx, DetachedVehicle *vehicle) {
    vehicle->env = *world->env;
    vehicle->agent = world->env->agents[agent_idx];
    vehicle->memory = &world->memory[agent_idx];
    vehicle->env.agents = &vehicle->agent;
    vehicle->env.actions = (void *) vehicle->command;
}

// detach_vehicle for a vehicle whose drive can be forecast tick by tick
static int tracked_detach(const PlannerWorld *world, int agent_idx, DetachedVehicle *vehicle) {
    if (!world_has_agent(world, agent_idx)
        || fabsf(world->env->dt - TRACKED_DT_SECONDS) > TRACKED_DT_TOLERANCE_SECONDS) {
        return 0;
    }
    const Agent *live = &world->env->agents[agent_idx];
    if (live->removed || live->stopped || vehicle_is_disturbed(world->env, live)) {
        return 0;
    }
    detach_vehicle(world, agent_idx, vehicle);
    return 1;
}

// the jerk model would roll a standing vehicle backwards under braking
static void hold_at_rest(const Agent *agent, float command[2]) {
    if (agent->sim_speed_signed <= 0.0f && agent->accel_long <= 0.0f && command[0] < 0.0f) {
        command[0] = 0.0f;
    }
}

static void release_brake_at_rest(Agent *agent) {
    if (agent->sim_speed_signed <= 0.0f && agent->accel_long < 0.0f) {
        agent->accel_long = 0.0f;
    }
}

// one tick as the engine drives it between hold_standing_vehicles and update_after_step
static void move_vehicle(DetachedVehicle *vehicle) {
    hold_at_rest(&vehicle->agent, vehicle->command);
    move_dynamics(&vehicle->env, 0, 0);
    release_brake_at_rest(&vehicle->agent);
}

static void command_full_stop(DetachedVehicle *vehicle, float lateral_command) {
    bool moving = vehicle->agent.sim_speed_signed > 0.0f || vehicle->agent.accel_long > 0.0f;
    vehicle->command[0] = moving ? -1.0f : 0.0f;
    vehicle->command[1] = lateral_command;
}

static bool vehicle_is_at_rest(const Agent *agent) {
    return agent->sim_speed_signed <= PDM_SPEED_EPSILON_MPS && agent->accel_long <= 0.0f;
}

static int tracked_advance(DetachedVehicle *vehicle, double out[TRACKED_STATE_COUNT], bool *offroad) {
    const float *command = vehicle->command;
    if (!isfinite(command[0]) || fabsf(command[0]) > 1 || !isfinite(command[1]) || fabsf(command[1]) > 1) {
        return 0;
    }
    move_vehicle(vehicle);
    Agent *agent = &vehicle->agent;
    LaneLabel label = route_lane_label(&vehicle->env, agent, vehicle->memory);
    agent->current_lane_idx = label.lane_idx;
    *offroad = label.offroad;
    memcpy(
        out,
        (double[]) {agent->sim_x,
                    agent->sim_y,
                    agent->sim_heading,
                    agent->sim_speed_signed,
                    agent->accel_long,
                    agent->accel_lat,
                    agent->steering_angle,
                    agent->sim_z},
        TRACKED_STATE_COUNT * sizeof(double));
    return 1;
}

static float tracked_longitudinal_command(const Drive *env, const Agent *agent, float target_speed_mps) {
    const float dt = env->dt;
    const float speed_mps = agent->sim_speed_signed;
    const float speed_limit_mps = env->base_max_speed_mps * agent->reward_coefs[REWARD_COEF_SPEED];
    float next_accel_mps2 = 2.0f * (target_speed_mps - speed_mps) / dt - agent->accel_long;
    if (speed_mps >= speed_limit_mps && target_speed_mps >= speed_limit_mps) {
        next_accel_mps2 = 0.0f;
    }
    float accel_change_mps2 = next_accel_mps2 - agent->accel_long;
    float full_jerk_mps3 = accel_change_mps2 < 0.0f ? -JERK_LONG[0] : JERK_LONG[3];
    float jerk_gain = full_jerk_mps3 * agent->reward_coefs[REWARD_COEF_THROTTLE] * dt;
    return jerk_gain > 0.0f ? clip(accel_change_mps2 / jerk_gain, -1.0f, 1.0f) : 0.0f;
}

static float tracked_target_speed(const Drive *env, const Agent *agent, float reference_speed_mps) {
    const float speed_limit_mps = env->base_max_speed_mps * agent->reward_coefs[REWARD_COEF_SPEED];
    const float steer_floor = fmaxf(0.0f, fabsf(agent->steering_angle) - MAX_STEERING_RATE_RADPS * env->dt);
    const float lateral_limit_mps
        = steer_floor > 0.0f ? sqrtf(ACCEL_LAT_LIMIT[1] * agent->wheelbase / tanf(steer_floor)) : speed_limit_mps;
    return clip(
        reference_speed_mps,
        -fminf(-MAX_BACKWARD_SPEED, lateral_limit_mps),
        fminf(speed_limit_mps, lateral_limit_mps));
}

// pure pursuit from the current pose, for the speed the longitudinal command will reach
static float tracked_lateral_command(
    DetachedVehicle *vehicle,
    const double (*reference)[PLAN_COLUMN_COUNT],
    int tick,
    int count,
    float target_speed_mps) {
    const Agent *agent = &vehicle->agent;
    const float dt = vehicle->env.dt;
    Agent before_trial = *agent;
    move_vehicle(vehicle);
    float v_eff = fmaxf(TRACKED_MIN_STEERING_SPEED_MPS, fabsf(agent->sim_speed_signed));
    vehicle->agent = before_trial;
    int ahead = (int) roundf(PDM_PURSUIT_MIN_LOOKAHEAD_METERS / v_eff / dt);
    if (ahead < TRACKED_MIN_LOOKAHEAD_TICKS) {
        ahead = TRACKED_MIN_LOOKAHEAD_TICKS;
    }
    int aim = (tick + ahead < count) ? tick + ahead : count - 1;
    float dx = reference[aim][PLAN_X] - agent->sim_x;
    float dy = reference[aim][PLAN_Y] - agent->sim_y;
    float aim_distance_meters = hypotf(dx, dy);
    float steer = reference[tick][PLAN_STEERING];
    if (aim_distance_meters > TRACKED_MIN_AIM_DISTANCE_METERS) {
        float direction = target_speed_mps < 0.0f ? -1.0f : 1.0f;
        float heading_error = compute_heading_diff(atan2f(direction * dy, direction * dx), agent->sim_heading);
        steer = atanf(2.0f * agent->wheelbase * sinf(heading_error) / aim_distance_meters);
    }
    steer = clip(steer, -MAX_STEERING_ANGLE_RAD, MAX_STEERING_ANGLE_RAD);
    float lat_target = clip(tanf(steer) * v_eff * v_eff / agent->wheelbase, ACCEL_LAT_LIMIT[0], ACCEL_LAT_LIMIT[1]);
    float steer_gain = JERK_LAT[2] * agent->reward_coefs[REWARD_COEF_STEER] * dt;
    return steer_gain > 0.0f ? clip((lat_target - agent->accel_lat) / steer_gain, -1.0f, 1.0f) : 0.0f;
}

static void tracked_command(
    DetachedVehicle *vehicle,
    const double (*reference)[PLAN_COLUMN_COUNT],
    int tick,
    int count,
    int brake_tick) {
    float target_speed_mps = tracked_target_speed(&vehicle->env, &vehicle->agent, reference[tick][PLAN_SPEED]);
    if (brake_tick > 0 && tick >= brake_tick) {
        // hold full braking here: the inverse speed request can release it too early near standstill
        command_full_stop(vehicle, 0.0f);
    } else {
        vehicle->command[0] = tracked_longitudinal_command(&vehicle->env, &vehicle->agent, target_speed_mps);
        vehicle->command[1] = 0.0f;
    }
    vehicle->command[1] = tracked_lateral_command(vehicle, reference, tick, count, target_speed_mps);
}

static bool reference_is_usable(const Drive *env, const double (*reference)[PLAN_COLUMN_COUNT], int count) {
    if (count < 2 || count > PDM_MAX_ROLLOUT_STEPS) {
        return false;
    }
    for (int row = 0; row < count; row++) {
        for (int col = 0; col < PLAN_COLUMN_COUNT; col++) {
            if (!isfinite(reference[row][col])) {
                return false;
            }
        }
        if (fabs(reference[row][PLAN_TIME] - row * (double) env->dt) > TRACKED_CLOCK_TOLERANCE_SECONDS) {
            return false;
        }
    }
    return true;
}

// drives first_action, then the reference, for tick_count ticks; first_offroad_tick counts from 1, 0 for none
static int project_reference_ticks(
    const PlannerWorld *world,
    int agent_idx,
    const double (*reference)[PLAN_COLUMN_COUNT],
    int count,
    const float *first_action,
    int brake_tick,
    float (*actions)[2],
    double (*states)[TRACKED_STATE_COUNT],
    int tick_count,
    int *first_offroad_tick) {
    DetachedVehicle vehicle;
    if (tick_count < 1 || tick_count >= count || !tracked_detach(world, agent_idx, &vehicle)
        || !reference_is_usable(&vehicle.env, reference, count)) {
        return 0;
    }
    *first_offroad_tick = 0;
    for (int tick = 1; tick <= tick_count; tick++) {
        if (tick == 1 && first_action) {
            memcpy(vehicle.command, first_action, sizeof(vehicle.command));
        } else {
            tracked_command(&vehicle, reference, tick, count, brake_tick);
        }
        memcpy(actions[tick - 1], vehicle.command, sizeof(vehicle.command));
        bool offroad;
        if (!tracked_advance(&vehicle, states[tick - 1], &offroad)) {
            return 0;
        }
        if (offroad && *first_offroad_tick == 0) {
            *first_offroad_tick = tick;
        }
    }
    return 1;
}

EXPORT int project_tracked_reference(
    const PlannerWorld *world,
    int agent_idx,
    const double (*reference)[PLAN_COLUMN_COUNT],
    int count,
    const float *first_action,
    int brake_tick,
    float (*actions)[2],
    double (*states)[TRACKED_STATE_COUNT]) {
    int first_offroad_tick;
    return project_reference_ticks(
        world,
        agent_idx,
        reference,
        count,
        first_action,
        brake_tick,
        actions,
        states,
        count - 1,
        &first_offroad_tick);
}

#endif
