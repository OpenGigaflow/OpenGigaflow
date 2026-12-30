#ifndef OPENGIGAFLOW_PLANNERS_NATIVE_PATH_SCORER_H
#define OPENGIGAFLOW_PLANNERS_NATIVE_PATH_SCORER_H

#include "tracked_dynamics.h"

#define SCORER_CLOCK_TOLERANCE_SECONDS 1e-5
#define SCORER_START_TOLERANCE_METERS 1e-3f
#define SURROUNDINGS_HORIZON_SECONDS 2.1f
#define SURROUNDINGS_SAMPLE_METERS 0.5f
#define CENTERED_OFFSET_METERS 0.10f
#define FULL_POINTS 100
#define MIN_SPEED_LIMIT_MPS 1.0f

// violation bits of one tick
enum {
    VIOLATION_COLLISION = 1,
    VIOLATION_SIGNAL = 2,
    VIOLATION_EDGE = 4,
    VIOLATION_ROUTE = 8,
    VIOLATION_REVERSE = 16
};

enum {
    SIGNAL_CLEAR = 0, // no light, green or yellow
    SIGNAL_RED = 1,
    SIGNAL_UNKNOWN = 2
};

typedef struct {
    bool has_collision;
    bool has_signal;
    float collision_seconds; // the scored horizon when there is none
    float signal_seconds;
    float side_offset_meters; // largest distance from the route centre
} PathEvents;

static bool path_can_be_scored(const PlannerWorld *world, int ego_idx) {
    if (!world_has_agent(world, ego_idx) || fabsf(world->env->dt - TRACKED_DT_SECONDS) > TRACKED_DT_TOLERANCE_SECONDS) {
        return false;
    }
    const Agent *ego = &world->env->agents[ego_idx];
    return !ego->removed && !ego->stopped && ego->sim_valid && !vehicle_is_disturbed(world->env, ego)
        && ego->route != NULL && ego->current_route_idx >= 0 && ego->current_route_idx < ego->route_length;
}

static bool route_contains(const Agent *agent, int lane_idx) {
    for (int route_idx = 0; lane_idx >= 0 && route_idx < agent->route_length; route_idx++) {
        if (agent->route[route_idx] == lane_idx) {
            return true;
        }
    }
    return false;
}

static bool light_is_at_pose(const TrafficControlElement *light, const Agent *ego, const PDMRoutePose *pose) {
    float mid_x = (light->stop_line[0] + light->stop_line[3]) * 0.5f;
    float mid_y = (light->stop_line[1] + light->stop_line[4]) * 0.5f;
    float mid_z = (light->stop_line[2] + light->stop_line[5]) * 0.5f;
    return hypotf(mid_x - pose->x, mid_y - pose->y) <= ego->sim_length && fabsf(mid_z - pose->z) <= Z_BUFFER
        && fabsf(compute_heading_diff(light->heading, pose->heading_radians)) <= STOP_LINE_HEADING_THRESHOLD;
}

static int governing_signal(Drive *env, const Agent *ego, const PDMRoutePose *pose) {
    int signal = SIGNAL_CLEAR;
    for (int traffic_idx = 0; traffic_idx < env->num_traffic_elements; traffic_idx++) {
        TrafficControlElement *light = &env->traffic_elements[traffic_idx];
        if (light->type != TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT || !idm_traffic_light_controls_lane(light, pose->lane_idx)
            || !light_is_at_pose(light, ego, pose)) {
            continue;
        }
        int state = traffic_control_state(env, light);
        if (state == TRAFFIC_CONTROL_STATE_RED) {
            signal = SIGNAL_RED;
        } else if (state != TRAFFIC_CONTROL_STATE_GREEN && state != TRAFFIC_CONTROL_STATE_YELLOW) {
            return SIGNAL_UNKNOWN;
        }
    }
    return signal;
}

// counts the vehicles ahead on the route and reads the light that governs it; 0 when the route is too short for that
EXPORT int path_scorer_surroundings(const PlannerWorld *world, int ego_idx, int *lead_count, int *signal) {
    if (!path_can_be_scored(world, ego_idx)) {
        return 0;
    }
    Drive *env = world->env;
    Agent *ego = &env->agents[ego_idx];
    IDMLaneProjection projection = idm_project_to_route_lanes(env, ego);
    if (!projection.valid || projection.lane_idx < 0) {
        return 0;
    }
    const float horizon_seconds = SURROUNDINGS_HORIZON_SECONDS;
    float reach_meters = fmaxf(0.0f, ego->sim_speed_signed) * horizon_seconds
        + 0.5f * pdm_max_accel_mps2(ego) * horizon_seconds * horizon_seconds;
    float range_meters = fmaxf(ego->sim_length, reach_meters);
    int nearby[PDM_MAX_NEARBY_AGENTS];
    bool counted[PDM_MAX_NEARBY_AGENTS] = {false};
    int nearby_count = pdm_collect_nearby_agents(env, ego_idx, range_meters, nearby);
    if (nearby_count == PDM_MAX_NEARBY_AGENTS) {
        return 0;
    }
    *lead_count = 0;
    *signal = SIGNAL_CLEAR;
    for (float distance_meters = 0.0f; distance_meters <= range_meters; distance_meters += SURROUNDINGS_SAMPLE_METERS) {
        PDMRoutePose pose;
        if (!pdm_sample_route_pose(env, ego, projection, distance_meters, 0.0f, &pose)) {
            return 0;
        }
        int pose_signal = governing_signal(env, ego, &pose);
        *signal = pose_signal > *signal ? pose_signal : *signal;
        Agent sample = pdm_make_sample_agent(ego, pose.x, pose.y, pose.z, pose.heading_radians);
        for (int i = 0; i < nearby_count; i++) {
            const Agent *other = &env->agents[nearby[i]];
            float ahead_meters
                = (other->sim_x - ego->sim_x) * ego->cos_heading + (other->sim_y - ego->sim_y) * ego->sin_heading;
            if (!counted[i] && ahead_meters > 0.0f && pdm_sample_hits_agent(&sample, other, 0.0f)) {
                counted[i] = true;
                ++*lead_count;
            }
        }
    }
    return 1;
}

// farthest distance of the path from the vehicle, -1 when it is not a clocked path that starts at the vehicle
static float path_reach_meters(const Agent *ego, const double (*path)[PLAN_COLUMN_COUNT], int tick_count) {
    float reach_meters = 0.0f;
    for (int tick = 0; tick <= tick_count; tick++) {
        const double *row = path[tick];
        for (int column = 0; column < PLAN_COLUMN_COUNT; column++) {
            if (!isfinite(row[column])) {
                return -1.0f;
            }
        }
        float distance_meters = hypotf(row[PLAN_X] - ego->sim_x, row[PLAN_Y] - ego->sim_y);
        if (fabs(row[PLAN_TIME] - tick * TRACKED_DT_SECONDS) > SCORER_CLOCK_TOLERANCE_SECONDS
            || (tick == 0 && distance_meters > SCORER_START_TOLERANCE_METERS)) {
            return -1.0f;
        }
        reach_meters = fmaxf(reach_meters, distance_meters);
    }
    return reach_meters;
}

static Agent agent_at_row(const Agent *previous, const double row[PLAN_COLUMN_COUNT]) {
    Agent sample = *previous;
    copy_pose_to_prev(&sample);
    sample.sim_x = row[PLAN_X];
    sample.sim_y = row[PLAN_Y];
    sample.sim_z = row[PLAN_Z];
    sample.sim_heading = row[PLAN_HEADING];
    sample.cos_heading = cosf(sample.sim_heading);
    sample.sin_heading = sinf(sample.sim_heading);
    return sample;
}

// a red light always stops the path, a yellow one only when the native plan decided to stop for it
static bool crosses_closed_light(Drive *env, Agent *sample, int lane_idx, int stop_light_idx) {
    // shallow copy that shows the engine's red light test one light at a time
    Drive single_light_env = *env;
    single_light_env.num_traffic_elements = 1;
    for (int traffic_idx = 0; traffic_idx < env->num_traffic_elements; traffic_idx++) {
        TrafficControlElement *light = &env->traffic_elements[traffic_idx];
        bool open = traffic_control_state(env, light) == TRAFFIC_CONTROL_STATE_YELLOW && traffic_idx != stop_light_idx;
        single_light_env.traffic_elements = light;
        if (!open && idm_sample_hits_red_light(&single_light_env, sample, lane_idx)) {
            return true;
        }
    }
    return false;
}

static bool path_crosses_closed_light(
    Drive *env,
    const Agent *previous,
    Agent *sample,
    IDMLaneProjection projection,
    int stop_light_idx) {
    int previous_lane_idx = previous->current_lane_idx;
    if (previous_lane_idx != projection.lane_idx && route_contains(sample, previous_lane_idx)
        && crosses_closed_light(env, sample, previous_lane_idx, stop_light_idx)) {
        return true;
    }
    for (int ahead = 0; ahead <= PDM_CONTROL_LANES_AHEAD && projection.route_idx + ahead < sample->route_length;
         ahead++) {
        if (crosses_closed_light(env, sample, sample->route[projection.route_idx + ahead], stop_light_idx)) {
            return true;
        }
    }
    return false;
}

// route and light bits of one pose; moves the sample's route cursor along
static unsigned route_violations(
    Drive *env,
    const Agent *previous,
    Agent *sample,
    int lane_idx,
    int stop_light_idx,
    PathEvents *events) {
    IDMLaneProjection projection = idm_project_to_route_lanes(env, sample);
    if (projection.lane_idx < 0) {
        return VIOLATION_ROUTE;
    }
    unsigned violations = route_contains(sample, lane_idx) ? 0 : VIOLATION_ROUTE;
    PDMRoutePose center;
    if (pdm_sample_route_pose(env, sample, projection, 0.0f, 0.0f, &center)) {
        float dx = sample->sim_x - center.x;
        float dy = sample->sim_y - center.y;
        float side_meters = fabsf(-dx * sinf(center.heading_radians) + dy * cosf(center.heading_radians));
        events->side_offset_meters = fmaxf(events->side_offset_meters, side_meters);
    } else {
        violations |= VIOLATION_ROUTE;
    }
    sample->current_route_idx = projection.route_idx;
    if (path_crosses_closed_light(env, previous, sample, projection, stop_light_idx)) {
        violations |= VIOLATION_SIGNAL;
    }
    return violations;
}

static float path_points(Drive *env, Agent *ego, float first_speed_mps, float horizon_seconds, PathEvents events) {
    const bool has_event = events.has_collision || events.has_signal;
    float ttc_seconds = fminf(events.collision_seconds, events.signal_seconds);
    float speed_limit_mps = pdm_desired_speed(env, ego);
    float speed_score = clip(first_speed_mps / fmaxf(speed_limit_mps, MIN_SPEED_LIMIT_MPS), 0.0f, 1.0f);
    if (has_event && ttc_seconds <= PDM_SAFE_SPEED_TTC_SECONDS) {
        speed_score = 0.0f;
    }
    // without an event the time to collision is only the end of the forecast, which is not a danger
    bool in_danger = has_event && ttc_seconds < pdm_danger_ttc_seconds(fmaxf(0.0f, ego->sim_speed_signed));
    float reward = PDM_SPEED_WEIGHT * speed_score + PDM_TTC_WEIGHT * clip(ttc_seconds / horizon_seconds, 0.0f, 1.0f)
        + (events.side_offset_meters <= CENTERED_OFFSET_METERS ? PDM_CENTER_BONUS : 0.0f)
        - (in_danger ? PDM_COLLISION_PENALTY : 0.0f);
    const float best_reward = PDM_SPEED_WEIGHT + PDM_TTC_WEIGHT + PDM_CENTER_BONUS;
    return FULL_POINTS * clip(reward / best_reward, 0.0f, 1.0f);
}

// path holds tick_count + 1 rows; stop_light_idx is the light the plan stops for, or -1; 0 when it cannot be scored
EXPORT int path_scorer_score(
    const PlannerWorld *world,
    int ego_idx,
    int stop_light_idx,
    const double (*path)[PLAN_COLUMN_COUNT],
    int tick_count,
    unsigned *violations,
    double *points) {
    if (tick_count < 1 || !path_can_be_scored(world, ego_idx)) {
        return 0;
    }
    Drive *env = world->env;
    Agent *ego = &env->agents[ego_idx];
    const float horizon_seconds = tick_count * TRACKED_DT_SECONDS;
    float reach_meters = path_reach_meters(ego, path, tick_count);
    if (reach_meters < 0.0f) {
        return 0;
    }
    // wide enough for traffic that closes from behind or enters the corridor
    float range_meters = reach_meters + horizon_seconds * env->base_max_speed_mps;
    int nearby[PDM_MAX_NEARBY_AGENTS];
    int nearby_count = pdm_collect_nearby_agents(env, ego_idx, range_meters, nearby);
    if (nearby_count == PDM_MAX_NEARBY_AGENTS) {
        return 0;
    }
    PathEvents events = {.collision_seconds = horizon_seconds, .signal_seconds = horizon_seconds};
    Agent previous = *ego;
    for (int tick = 1; tick <= tick_count; tick++) {
        const double *row = path[tick];
        const float time_seconds = (float) row[PLAN_TIME];
        Agent sample = agent_at_row(&previous, row);
        LaneLabel label = route_lane_label(env, &sample, &world->memory[ego_idx]);
        unsigned tick_violations = label.offroad ? VIOLATION_EDGE : 0;
        tick_violations |= route_violations(env, &previous, &sample, label.lane_idx, stop_light_idx, &events);
        if (pdm_first_agent_hit(env, &sample, nearby, nearby_count, time_seconds) != -1) {
            tick_violations |= VIOLATION_COLLISION;
        }
        if (row[PLAN_SPEED] < -PDM_SPEED_EPSILON_MPS) {
            tick_violations |= VIOLATION_REVERSE;
        }
        if ((tick_violations & VIOLATION_SIGNAL) && !events.has_signal) {
            events.has_signal = true;
            events.signal_seconds = time_seconds;
        }
        if ((tick_violations & VIOLATION_COLLISION) && !events.has_collision) {
            events.has_collision = true;
            events.collision_seconds = time_seconds;
        }
        violations[tick - 1] = tick_violations;
        sample.current_lane_idx = label.lane_idx;
        previous = sample;
    }
    // the speed after the first tick, not the current one
    *points = path_points(env, ego, path[1][PLAN_SPEED], horizon_seconds, events);
    return 1;
}

static bool path_follows_route(const PlannerWorld *world, int ego_idx, const PDMRollout *rollout) {
    const Agent *ego = &world->env->agents[ego_idx];
    for (int step_idx = 1; step_idx < rollout->step_count; step_idx++) {
        const PDMRolloutStep *step = &rollout->steps[step_idx];
        Agent sample = pdm_make_sample_agent(ego, step->x, step->y, step->z, step->heading_radians);
        if (!idm_project_to_route_lanes(world->env, &sample).valid) {
            return false;
        }
    }
    return true;
}

// 1 when a driven path stays on its route and behind every stop line that the vehicle can still respect
EXPORT int path_scorer_is_clear_of_stop_lines(
    const PlannerWorld *world,
    int ego_idx,
    const double (*path)[PLAN_COLUMN_COUNT],
    int tick_count) {
    if (tick_count < 1 || tick_count >= PDM_MAX_ROLLOUT_STEPS || !path_can_be_scored(world, ego_idx)) {
        return 0;
    }
    Drive *env = world->env;
    Agent *ego = &env->agents[ego_idx];
    IDMLaneProjection projection = idm_project_to_route_lanes(env, ego);
    PDMRollout rollout = {.step_count = tick_count + 1};
    float top_speed_mps = 0.0f;
    for (int tick = 0; tick <= tick_count; tick++) {
        const double *row = path[tick];
        rollout.steps[tick] = (PDMRolloutStep) {
            .time_seconds = row[PLAN_TIME],
            .x = row[PLAN_X],
            .y = row[PLAN_Y],
            .z = row[PLAN_Z],
            .heading_radians = row[PLAN_HEADING],
            .speed_mps = row[PLAN_SPEED],
        };
        top_speed_mps = fmaxf(top_speed_mps, fabsf((float) row[PLAN_SPEED]));
    }
    if (!projection.valid || !path_follows_route(world, ego_idx, &rollout)) {
        return 0;
    }
    const float horizon_seconds = rollout.steps[tick_count].time_seconds;
    float lookahead_meters = fmaxf(
        PDM_MIN_LEADER_LOOKAHEAD_METERS,
        top_speed_mps * horizon_seconds + ego->sim_length + PDM_ROUTE_MARGIN_METERS);
    for (int traffic_idx = 0; traffic_idx < env->num_traffic_elements; traffic_idx++) {
        PDMControlStop stop;
        if (pdm_route_control_stop(
                world,
                ego_idx,
                projection,
                traffic_idx,
                CONTROLS_COMFORTABLE,
                lookahead_meters,
                &stop)
            && pdm_control_rollout_ttc(ego, &rollout, horizon_seconds, &stop) < horizon_seconds) {
            return 0;
        }
    }
    return 1;
}

#endif
