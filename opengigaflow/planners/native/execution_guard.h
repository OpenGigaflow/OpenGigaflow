#ifndef OPENGIGAFLOW_PLANNERS_NATIVE_EXECUTION_GUARD_H
#define OPENGIGAFLOW_PLANNERS_NATIVE_EXECUTION_GUARD_H

#include "tracked_dynamics.h"

// drives first and then brakes to a stop, for a vehicle without a valid plan
static int project_braking_ticks(
    const PlannerWorld *world,
    int agent_idx,
    const float first[2],
    double (*states)[TRACKED_STATE_COUNT],
    int tick_count,
    int *first_offroad_tick) {
    DetachedVehicle vehicle;
    if (!tracked_detach(world, agent_idx, &vehicle)) {
        return 0;
    }
    *first_offroad_tick = 0;
    memcpy(vehicle.command, first, sizeof(vehicle.command));
    for (int tick = 1; tick <= tick_count; tick++) {
        bool offroad;
        if (!tracked_advance(&vehicle, states[tick - 1], &offroad)) {
            return 0;
        }
        if (offroad && *first_offroad_tick == 0) {
            *first_offroad_tick = tick;
        }
        command_full_stop(&vehicle, first[1]);
    }
    return 1;
}

static void write_plan_row(const PDMRolloutStep *step, double row[PLAN_COLUMN_COUNT]) {
    row[PLAN_TIME] = step->time_seconds;
    row[PLAN_X] = step->x;
    row[PLAN_Y] = step->y;
    row[PLAN_Z] = step->z;
    row[PLAN_HEADING] = step->heading_radians;
    row[PLAN_SPEED] = step->speed_mps;
    row[PLAN_STEERING] = step->steering_angle_radians;
}

// impacts: first tick over the road edge and first tick in a collision, counted from 1; 0 when the drive stays clear
EXPORT int check_tracked_command_execution(
    const PlannerWorld *world,
    int agent_idx,
    const double (*reference)[PLAN_COLUMN_COUNT],
    int count,
    int tick_count,
    const float first[2],
    int brake_tick,
    int impacts[2],
    double (*poses)[PLAN_COLUMN_COUNT]) {
    if (!world_has_agent(world, agent_idx) || tick_count < 1 || tick_count >= PDM_MAX_ROLLOUT_STEPS) {
        return EXECUTION_UNAVAILABLE;
    }
    Drive *env = world->env;
    const Agent *live = &env->agents[agent_idx];
    if (live->removed || live->stopped) {
        return EXECUTION_INACTIVE;
    }
    double states[PDM_MAX_ROLLOUT_STEPS - 1][TRACKED_STATE_COUNT];
    float actions[PDM_MAX_ROLLOUT_STEPS - 1][2];
    int known = reference ? project_reference_ticks(
                                world,
                                agent_idx,
                                reference,
                                count,
                                first,
                                brake_tick,
                                actions,
                                states,
                                tick_count,
                                &impacts[0])
                          : project_braking_ticks(world, agent_idx, first, states, tick_count, &impacts[0]);
    if (!known) {
        return EXECUTION_UNAVAILABLE;
    }

    PDMCandidate candidate = {.next_speed_mps = fabsf(live->sim_speed_signed), .rollout.step_count = tick_count + 1};
    PDMRolloutStep *steps = candidate.rollout.steps;
    steps[0] = pdm_current_state(live);
    write_plan_row(&steps[0], poses[0]);
    poses[0][PLAN_SPEED] = live->sim_speed_signed;
    for (int tick = 1; tick <= tick_count; tick++) {
        const double *state = states[tick - 1];
        steps[tick] = (PDMRolloutStep) {
            .time_seconds = tick * env->dt,
            .x = state[TRACKED_X],
            .y = state[TRACKED_Y],
            .z = state[TRACKED_Z],
            .heading_radians = state[TRACKED_HEADING],
            .speed_mps = state[TRACKED_SPEED],
            .steering_angle_radians = state[TRACKED_STEERING],
        };
        write_plan_row(&steps[tick], poses[tick]);
        candidate.next_speed_mps = fmaxf(candidate.next_speed_mps, fabsf(steps[tick].speed_mps));
    }
    // pdm_collision_ttc searches as far as next_speed_mps reaches: add the speed of the fastest oncoming vehicle
    candidate.next_speed_mps += env->base_max_speed_mps;
    const float no_hit_seconds = (tick_count + 1) * env->dt;
    float collision_seconds = pdm_collision_ttc(env, agent_idx, &candidate, no_hit_seconds);
    impacts[1] = collision_seconds < no_hit_seconds ? (int) lroundf(collision_seconds / env->dt) : 0;
    return EXECUTION_CHECKED;
}

#endif
