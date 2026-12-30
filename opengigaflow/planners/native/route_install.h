#ifndef OPENGIGAFLOW_PLANNERS_NATIVE_ROUTE_INSTALL_H
#define OPENGIGAFLOW_PLANNERS_NATIVE_ROUTE_INSTALL_H

#include "planner_interface.h"

#define INSTALLED_ROUTE_SEARCH_METERS 40.0f

static bool lane_exits_to(const RoadMapElement *lane, int next_lane_idx) {
    for (int exit_slot = 0; exit_slot < lane->num_exits; exit_slot++) {
        if (lane->exit_lanes[exit_slot] == next_lane_idx) {
            return true;
        }
    }
    return false;
}

static bool route_is_drivable(const Drive *env, int route_length, const int *lane_indices) {
    for (int route_idx = 0; route_idx < route_length; route_idx++) {
        int lane_idx = lane_indices[route_idx];
        if (lane_idx < 0 || lane_idx >= env->num_road_elements
            || !is_drivable_road_lane(env->road_elements[lane_idx].type)
            || env->road_elements[lane_idx].segment_size < 2) {
            return false;
        }
        if (route_idx > 0 && !lane_exits_to(&env->road_elements[lane_indices[route_idx - 1]], lane_idx)) {
            return false;
        }
    }
    return true;
}

// goals chained along the route from the vehicle on, at the mean spacing so that no random number is drawn
static void place_route_goals(Drive *env, Agent *agent) {
    int base_route_idx = 0;
    float base_s_on_lane = 0.0f;
    float best_dist_sq = INFINITY;
    // only the start of the route: a route that crosses itself passes the vehicle again later
    float lane_start_meters = -env->road_elements[agent->route[0]].length;
    for (int route_idx = 0; route_idx < agent->route_length && lane_start_meters <= INSTALLED_ROUTE_SEARCH_METERS;
         route_idx++) {
        RoadMapElement *lane = &env->road_elements[agent->route[route_idx]];
        lane_start_meters += lane->length;
        float lane_dist_sq;
        float lane_progress = compute_lane_progress(
            lane,
            agent->sim_x,
            agent->sim_y,
            agent->cos_heading,
            agent->sin_heading,
            true,
            &lane_dist_sq);
        if (lane_dist_sq < best_dist_sq) {
            best_dist_sq = lane_dist_sq;
            base_route_idx = route_idx;
            base_s_on_lane = lane_progress;
        }
    }
    float goal_spacings_meters[MAX_GOALS];
    for (int goal_idx = 0; goal_idx < env->num_goals; goal_idx++) {
        goal_spacings_meters[goal_idx] = 0.5f * (env->min_goal_spacing + env->max_goal_spacing);
    }
    float goal_x[MAX_GOALS], goal_y[MAX_GOALS], goal_z[MAX_GOALS];
    int goal_lane[MAX_GOALS];
    int placed_goal_count = chain_goals(
        env,
        agent->route,
        agent->route_length,
        base_route_idx,
        base_s_on_lane,
        0.0f,
        goal_spacings_meters,
        env->num_goals,
        goal_x,
        goal_y,
        goal_z,
        goal_lane);
    if (placed_goal_count != env->num_goals) {
        return; // too short a route keeps the previous goals
    }
    agent->current_route_idx = base_route_idx;
    commit_goals(env, agent, goal_x, goal_y, goal_z, goal_lane, placed_goal_count, 0);
}

static int install_route(Drive *env, Agent *agent, int route_length, const int *lane_indices) {
    if (route_length < 1 || route_length > MAX_ROUTE_LENGTH || !route_is_drivable(env, route_length, lane_indices)) {
        return -1;
    }
    int *route = (int *) malloc(route_length * sizeof(int));
    if (route == NULL) {
        return -1;
    }
    memcpy(route, lane_indices, route_length * sizeof(int));
    free(agent->route);
    agent->route = route;
    agent->route_length = route_length;
    agent->current_route_idx = 0;
    if (env->timestep == env->init_step) {
        place_route_goals(env, agent);
    }
    return 0;
}

#endif
