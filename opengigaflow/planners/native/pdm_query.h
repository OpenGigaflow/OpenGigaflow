#ifndef OPENGIGAFLOW_PLANNERS_NATIVE_PDM_QUERY_H
#define OPENGIGAFLOW_PLANNERS_NATIVE_PDM_QUERY_H

#include "pdm_controls.h"

// Read-only: ranks candidates as move_pdm does, within the engine's acceleration limit and for controls on the route
#define PDM_QUERY_MAX_HORIZON_S 8.0f
#define PDM_QUERY_CENTERLINE_POINTS 120
#define PDM_QUERY_CENTERLINE_INTERVAL_M 1.0f
#define PDM_QUERY_ANY_LATERAL -1

typedef enum {
    PDM_QUERY_OK,
    PDM_QUERY_REMOVED,
    PDM_QUERY_STOPPED,
    PDM_QUERY_NO_ROUTE,
    PDM_QUERY_SHORT_ROUTE,
    PDM_QUERY_NO_CANDIDATE,
    PDM_QUERY_SHORT_ROLLOUT,
} PDMQueryInvalidReason;

typedef struct {
    int valid;
    PDMQueryInvalidReason invalid_reason;
    int candidate_idx; // offset_idx * PDM_SPEED_FRACTION_COUNT + speed_idx
    PDMRollout rollout;
    PDMControlStop control;
} PDMQueryResult;

// pdm_compute_acceleration with the engine's acceleration limit
static float pdm_query_acceleration(Drive *env, const Agent *agent, float desired_speed_mps, IDMLeader leader) {
    float max_accel_mps2 = pdm_max_accel_mps2(agent);
    float current_speed_mps = fmaxf(0.0f, agent->sim_speed_signed);
    desired_speed_mps = clip(desired_speed_mps, PDM_MIN_DESIRED_SPEED_MPS, env->base_max_speed_mps);
    float free_road_term = powf(current_speed_mps / desired_speed_mps, PDM_DELTA);
    float leader_term = 0.0f;
    if (leader.has_leader) {
        float desired_gap_meters = PDM_MIN_SPACING_METERS
            + fmaxf(0.0f,
                    current_speed_mps * PDM_SAFE_TIME_HEADWAY_SECONDS
                        + current_speed_mps * (current_speed_mps - leader.leader_speed_mps)
                            / (2.0f * sqrtf(max_accel_mps2 * PDM_MAX_DECEL_MPS2)));
        float gap_meters = fmaxf(leader.gap_meters, PDM_MIN_LEADER_GAP_METERS);
        leader_term = (desired_gap_meters / gap_meters) * (desired_gap_meters / gap_meters);
    }
    float accel_mps2 = max_accel_mps2 * (1.0f - free_road_term - leader_term);
    return clip(accel_mps2, -PDM_MAX_DECEL_MPS2, max_accel_mps2);
}

static PDMRollout pdm_query_rollout(
    Drive *env,
    const Agent *agent,
    IDMLaneProjection projection,
    float lateral_offset_meters,
    float accel_mps2,
    float target_speed_mps,
    const PDMControlStop *control) {
    if (control->traffic_idx < 0) {
        return pdm_generate_rollout(env, agent, projection, lateral_offset_meters, accel_mps2, target_speed_mps);
    }
    return pdm_generate_control_rollout(
        env,
        agent,
        projection,
        lateral_offset_meters,
        accel_mps2,
        target_speed_mps,
        control);
}

// pdm_build_candidate for one traffic control on the route instead of every light near the path
static PDMCandidate pdm_query_candidate(
    Drive *env,
    int agent_idx,
    IDMLaneProjection projection,
    float lateral_offset_meters,
    IDMLeader leader,
    float target_speed_mps,
    float speed_limit_mps,
    const PDMControlStop *control) {
    Agent *agent = &env->agents[agent_idx];
    float current_speed_mps = fmaxf(0.0f, agent->sim_speed_signed);
    float accel_mps2 = pdm_query_acceleration(env, agent, target_speed_mps, leader);
    float next_speed_mps = fmaxf(0.0f, current_speed_mps + accel_mps2 * env->dt);
    accel_mps2 = (next_speed_mps - current_speed_mps) / env->dt;
    PDMRollout rollout
        = pdm_query_rollout(env, agent, projection, lateral_offset_meters, accel_mps2, target_speed_mps, control);
    if (control->traffic_idx >= 0) {
        next_speed_mps = rollout.first_step.speed_mps;
    }
    PDMCandidate candidate = {
        .valid = rollout.valid,
        .lateral_offset_meters = lateral_offset_meters,
        .next_speed_mps = next_speed_mps,
        .score = -INFINITY,
        .rollout = rollout,
    };
    if (!candidate.valid) {
        return candidate;
    }

    float horizon_seconds = pdm_agent_horizon_seconds(env, agent);
    candidate.min_ttc_seconds = fminf(
        pdm_collision_ttc(env, agent_idx, &candidate, horizon_seconds),
        pdm_control_rollout_ttc(agent, &rollout, horizon_seconds, control));
    float ttc_score = clip(candidate.min_ttc_seconds / horizon_seconds, 0.0f, 1.0f);
    float speed_score = clip(next_speed_mps / fmaxf(speed_limit_mps, PDM_MIN_DESIRED_SPEED_MPS), 0.0f, 1.0f);
    if (candidate.min_ttc_seconds < horizon_seconds && candidate.min_ttc_seconds <= PDM_SAFE_SPEED_TTC_SECONDS) {
        speed_score = 0.0f;
    }
    float collision_penalty
        = (candidate.min_ttc_seconds < pdm_danger_ttc_seconds(current_speed_mps)) ? PDM_COLLISION_PENALTY : 0.0f;
    float center_bonus = (fabsf(lateral_offset_meters) < PDM_DISTANCE_EPSILON_METERS) ? PDM_CENTER_BONUS : 0.0f;
    candidate.score = -collision_penalty + PDM_SPEED_WEIGHT * speed_score + PDM_TTC_WEIGHT * ttc_score + center_bonus;
    return candidate;
}

static void pdm_query_candidates(
    Drive *env,
    int agent_idx,
    IDMLaneProjection projection,
    const PDMControlStop *control,
    PDMCandidate *candidates) {
    float speed_limit_mps = pdm_desired_speed(env, &env->agents[agent_idx]);
    // shallow copy without lights: the leader search would stop for every red or yellow line near the path
    Drive lightless_env = *env;
    lightless_env.num_traffic_elements = 0;
    for (int candidate_idx = 0; candidate_idx < PDM_CANDIDATE_COUNT; candidate_idx += PDM_SPEED_FRACTION_COUNT) {
        float lateral_offset_meters = PDM_LATERAL_OFFSETS_METERS[candidate_idx / PDM_SPEED_FRACTION_COUNT];
        IDMLeader leader = pdm_find_leader(&lightless_env, agent_idx, projection, lateral_offset_meters);
        for (int speed_idx = 0; speed_idx < PDM_SPEED_FRACTION_COUNT; speed_idx++) {
            candidates[candidate_idx + speed_idx] = pdm_query_candidate(
                env,
                agent_idx,
                projection,
                lateral_offset_meters,
                leader,
                PDM_SPEED_FRACTIONS[speed_idx] * speed_limit_mps,
                speed_limit_mps,
                control);
        }
    }
}

// pdm_prepare_route's sufficiency test without pdm_extend_route: route and random state stay as they are
static int pdm_query_route_ready(Drive *env, const Agent *agent, IDMLaneProjection projection) {
    if (env->simulation_mode == SIMULATION_MODE_REPLAY) {
        return 1;
    }
    float max_next_speed_mps
        = fminf(env->base_max_speed_mps, fmaxf(0.0f, agent->sim_speed_signed) + pdm_max_accel_mps2(agent) * env->dt);
    float required_meters = pdm_agent_horizon_seconds(env, agent) * max_next_speed_mps + PDM_ROUTE_MARGIN_METERS;
    return pdm_remaining_route_distance(env, agent, projection) >= required_meters;
}

// farthest route distance within horizon_seconds; a braking profile can peak before the horizon ends
static float pdm_query_rollout_reach(
    const Drive *env,
    float current_speed_mps,
    float accel_mps2,
    float target_speed_mps,
    float horizon_seconds) {
    float speed_mps, distance_meters;
    pdm_speed_profile(
        current_speed_mps,
        accel_mps2,
        target_speed_mps,
        horizon_seconds,
        env->base_max_speed_mps,
        &speed_mps,
        &distance_meters);
    if (accel_mps2 >= -PDM_ACCEL_EPSILON_MPS2) {
        return distance_meters;
    }
    float stopping_seconds = fminf(horizon_seconds, current_speed_mps / -accel_mps2);
    float stopping_distance_meters;
    pdm_speed_profile(
        current_speed_mps,
        accel_mps2,
        target_speed_mps,
        stopping_seconds,
        env->base_max_speed_mps,
        &speed_mps,
        &stopping_distance_meters);
    return fmaxf(distance_meters, stopping_distance_meters);
}

static float pdm_control_lookahead(Drive *env, Agent *agent, float prediction_horizon_seconds) {
    float current_speed_mps = fmaxf(0.0f, agent->sim_speed_signed);
    float maximum_speed_mps = fmaxf(current_speed_mps, pdm_desired_speed(env, agent));
    float accel_mps2 = maximum_speed_mps > current_speed_mps ? pdm_max_accel_mps2(agent) : 0.0f;
    float reach_speed_mps, reach_meters;
    pdm_speed_profile(
        current_speed_mps,
        accel_mps2,
        maximum_speed_mps,
        fmaxf(prediction_horizon_seconds, pdm_agent_horizon_seconds(env, agent)),
        env->base_max_speed_mps,
        &reach_speed_mps,
        &reach_meters);
    return fmaxf(PDM_MIN_LEADER_LOOKAHEAD_METERS, reach_meters + 0.5f * agent->sim_length + PDM_ROUTE_MARGIN_METERS);
}

static PDMQueryResult pdm_query_invalid(PDMQueryInvalidReason reason) {
    return (PDMQueryResult) {.invalid_reason = reason, .candidate_idx = -1, .control = {.traffic_idx = -1}};
}

// PDM_QUERY_OK and the vehicle's place on its route, or why no plan is possible
static PDMQueryInvalidReason pdm_query_project(Drive *env, int agent_idx, IDMLaneProjection *projection) {
    Agent *agent = &env->agents[agent_idx];
    if (agent->removed) {
        return PDM_QUERY_REMOVED;
    }
    if (agent->stopped || agent->sim_x == INVALID_POSITION) {
        return PDM_QUERY_STOPPED;
    }
    *projection = idm_project_to_route_lanes(env, agent);
    return projection->valid ? PDM_QUERY_OK : PDM_QUERY_NO_ROUTE;
}

// stretches the selected candidate to prediction_horizon_s: fills result->rollout, or returns why it cannot
static PDMQueryInvalidReason pdm_query_extend(
    Drive *env,
    Agent *agent,
    IDMLaneProjection projection,
    const PDMCandidate *best,
    float prediction_horizon_s,
    PDMQueryResult *result) {
    const PDMControlStop *control = &result->control;
    float current_speed_mps = fmaxf(0.0f, agent->sim_speed_signed);
    float target_speed_mps
        = PDM_SPEED_FRACTIONS[result->candidate_idx % PDM_SPEED_FRACTION_COUNT] * pdm_desired_speed(env, agent);
    float accel_mps2 = (best->next_speed_mps - current_speed_mps) / env->dt;
    // move_pdm's danger test: keep the chosen path, brake as hard as allowed
    if (best->min_ttc_seconds < pdm_danger_ttc_seconds(current_speed_mps)) {
        accel_mps2 = -PDM_MAX_DECEL_MPS2;
        target_speed_mps = 0.0f;
    }

    // shallow copy only to stretch the horizon: its pointers alias env's buffers, which the rollout only reads
    Drive horizon_env = *env;
    horizon_env.pdm_horizon_seconds = prediction_horizon_s;
    float rollout_horizon_s = pdm_agent_horizon_seconds(&horizon_env, agent);
    // a stop may take longer than the requested horizon, but the one-tick time grid ends at the longest one
    if (rollout_horizon_s > PDM_QUERY_MAX_HORIZON_S + PDM_TIME_EPSILON_SECONDS) {
        return PDM_QUERY_SHORT_ROLLOUT;
    }
    float required_meters
        = pdm_query_rollout_reach(env, current_speed_mps, accel_mps2, target_speed_mps, rollout_horizon_s)
        + PDM_ROUTE_MARGIN_METERS;
    if (control->traffic_idx >= 0) {
        required_meters = fminf(required_meters, control->route_distance_meters + PDM_ROUTE_MARGIN_METERS);
    }
    if (pdm_remaining_route_distance(env, agent, projection) < required_meters) {
        return PDM_QUERY_SHORT_ROUTE;
    }

    PDMRollout rollout = pdm_query_rollout(
        &horizon_env,
        agent,
        projection,
        best->lateral_offset_meters,
        accel_mps2,
        target_speed_mps,
        control);
    int kept_step_count = 0;
    while (kept_step_count < rollout.step_count
           && rollout.steps[kept_step_count].time_seconds <= prediction_horizon_s + PDM_TIME_EPSILON_SECONDS) {
        kept_step_count++;
    }
    rollout.step_count = kept_step_count;
    // a replay route may end inside the horizon and still report valid: no further step may fit into the horizon
    float step_seconds = fmaxf(env->dt, rollout_horizon_s / (float) (PDM_MAX_ROLLOUT_STEPS - 1));
    if (!rollout.valid || rollout.step_count == 0
        || rollout.steps[rollout.step_count - 1].time_seconds + step_seconds
            <= prediction_horizon_s + PDM_TIME_EPSILON_SECONDS) {
        return PDM_QUERY_SHORT_ROLLOUT;
    }
    result->rollout = rollout;
    return PDM_QUERY_OK;
}

// lateral_idx PDM_QUERY_ANY_LATERAL: every lateral offset competes
static PDMQueryResult pdm_query_plan_on_route(
    Drive *env,
    int agent_idx,
    IDMLaneProjection projection,
    float prediction_horizon_s,
    PDMControlStop control,
    int lateral_idx) {
    PDMQueryResult result = pdm_query_invalid(PDM_QUERY_SHORT_ROUTE);
    result.control = control;
    Agent *agent = &env->agents[agent_idx];
    if (!pdm_query_route_ready(env, agent, projection)) {
        return result;
    }

    PDMCandidate candidates[PDM_CANDIDATE_COUNT];
    pdm_query_candidates(env, agent_idx, projection, &control, candidates);
    for (int i = 0; lateral_idx != PDM_QUERY_ANY_LATERAL && i < PDM_CANDIDATE_COUNT; i++) {
        if (i / PDM_SPEED_FRACTION_COUNT != lateral_idx) {
            candidates[i].valid = 0;
        }
    }
    PDMCandidate *best = pdm_select_candidate(env, agent_idx, candidates);
    if (best == NULL) {
        result.invalid_reason = PDM_QUERY_NO_CANDIDATE;
        return result;
    }
    result.candidate_idx = (int) (best - candidates);
    result.invalid_reason = pdm_query_extend(env, agent, projection, best, prediction_horizon_s, &result);
    result.valid = result.invalid_reason == PDM_QUERY_OK;
    return result;
}

#endif
