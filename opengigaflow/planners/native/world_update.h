#ifndef OPENGIGAFLOW_PLANNERS_NATIVE_WORLD_UPDATE_H
#define OPENGIGAFLOW_PLANNERS_NATIVE_WORLD_UPDATE_H

#include "route_install.h"
#include "tracked_dynamics.h"

EXPORT void forget_vehicles(PlannerWorld *world) {
    for (int agent_idx = 0; agent_idx < world->env->num_total_agents; agent_idx++) {
        forget_vehicle(world, agent_idx);
    }
}

// actions hold one row per active vehicle; rewrites those that would roll a standing vehicle backwards
EXPORT void hold_standing_vehicles(const PlannerWorld *world, float (*actions)[2]) {
    const Drive *env = world->env;
    for (int slot = 0; slot < env->active_agent_count; slot++) {
        hold_at_rest(&env->agents[env->active_agent_indices[slot]], actions[slot]);
    }
}

// brings labels and memories up to date after the engine moved every vehicle by one tick or started a new episode
EXPORT void update_after_step(PlannerWorld *world) {
    const Drive *env = world->env;
    if (env->timestep == env->init_step) {
        forget_vehicles(world);
        return;
    }
    for (int slot = 0; slot < env->active_agent_count; slot++) {
        int agent_idx = env->active_agent_indices[slot];
        Agent *agent = &env->agents[agent_idx];
        if (agent->stopped || agent->removed) {
            continue;
        }
        release_brake_at_rest(agent);
        refresh_lane_label(world, agent_idx, false);
        if (env->stop_signs_enabled) {
            record_stop_sign_wait(world, agent_idx);
        }
    }
}

// brings labels up to date after the engine placed these vehicles somewhere else
EXPORT void update_after_placement(PlannerWorld *world, int count, const int *agent_indices) {
    for (int i = 0; i < count; i++) {
        refresh_lane_label(world, agent_indices[i], true);
    }
}

// 0 when the route is refused; then nothing changes
EXPORT int install_agent_route(PlannerWorld *world, int agent_idx, int route_length, const int *lane_indices) {
    return world_has_agent(world, agent_idx)
        && install_route(world->env, &world->env->agents[agent_idx], route_length, lane_indices) == 0;
}

#endif
