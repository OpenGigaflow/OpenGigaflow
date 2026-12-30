#ifndef OPENGIGAFLOW_PLANNERS_NATIVE_PDM_CONTROLS_H
#define OPENGIGAFLOW_PLANNERS_NATIVE_PDM_CONTROLS_H

#include "planner_interface.h"

#define PDM_SAMPLE_MAX_GRADE 0.15f // steepest lane grade a sample follows away from the vehicle
#define PDM_CONTROL_LANES_AHEAD 2  // a short connector may lie between a stop line and the lane its light controls
#define PDM_CONTROL_Z_GATE_METERS 2.0f
#define PDM_CONTROL_DECEL_MPS2 COMFORT_ACCEL_THRESHOLD_MPS2
#define PDM_CONTROL_STOP_MARGIN_METERS 0.35f
#define PDM_CONTROL_SETTLE_METERS 0.03f
#define PDM_STOP_DWELL_SECONDS 1.0f
#define PDM_STOP_EXIT_SECONDS 3.0f
#define PDM_STOP_EXIT_SPEED_MPS 4.0f

// which traffic controls a search considers
typedef enum {
    CONTROLS_ALL,
    CONTROLS_COMFORTABLE, // as CONTROLS_ALL without the yellow lights that need more than comfortable braking
    CONTROLS_STOP_SIGNS,  // stop signs only, also those already waited at
} ControlFilter;

typedef struct {
    int traffic_idx; // -1 for no stop
    int is_yellow;
    StopLineFrame frame;
    float route_distance_meters;
} PDMControlStop;

// the engine executes no more than this, which is less than PDM_MAX_ACCEL_MPS2
static inline float pdm_max_accel_mps2(const Agent *agent) {
    return fminf(PDM_MAX_ACCEL_MPS2, ACCEL_LONG_LIMIT[1] * agent->reward_coefs[REWARD_COEF_ACC]);
}

static int traffic_control_state(const Drive *env, const TrafficControlElement *traffic) {
    if (env->timestep < 0 || env->timestep >= traffic->state_size || traffic->states == NULL) {
        return TRAFFIC_CONTROL_STATE_UNKNOWN;
    }
    return traffic->states[env->timestep];
}

static float pdm_control_front_gap(const Agent *agent, const StopLineFrame *frame, float x, float y, float heading) {
    float heading_x = cosf(heading);
    float heading_y = sinf(heading);
    float nose_meters = 0.5f * agent->sim_length * (heading_x * frame->along_x + heading_y * frame->along_y);
    float corner_meters = 0.5f * agent->sim_width * fabsf(heading_y * frame->along_x - heading_x * frame->along_y);
    return (frame->mid_x - x) * frame->along_x + (frame->mid_y - y) * frame->along_y - nose_meters - corner_meters;
}

static float pdm_agent_front_gap(const Agent *agent, const StopLineFrame *frame) {
    return pdm_control_front_gap(agent, frame, agent->sim_x, agent->sim_y, agent->sim_heading);
}

static float pdm_control_next_speed(
    const Agent *agent,
    const PDMControlStop *control,
    PDMRolloutStep state,
    float desired_speed_mps,
    float duration_seconds) {
    float gap_meters = pdm_control_front_gap(agent, &control->frame, state.x, state.y, state.heading_radians)
        - PDM_CONTROL_STOP_MARGIN_METERS;
    float braking_tick_mps = PDM_CONTROL_DECEL_MPS2 * duration_seconds;
    float capped_speed_mps = gap_meters <= PDM_CONTROL_SETTLE_METERS
        ? 0.0f
        : sqrtf(braking_tick_mps * braking_tick_mps + 2.0f * PDM_CONTROL_DECEL_MPS2 * gap_meters) - braking_tick_mps;
    if (control->is_yellow) {
        capped_speed_mps = fmaxf(capped_speed_mps, state.speed_mps - braking_tick_mps);
    }
    return fminf(desired_speed_mps, capped_speed_mps);
}

// pdm_generate_rollout with the speed capped so that the vehicle stops at the line of control
static PDMRollout pdm_generate_control_rollout(
    Drive *env,
    const Agent *agent,
    IDMLaneProjection projection,
    float lateral_offset_meters,
    float accel_mps2,
    float target_speed_mps,
    const PDMControlStop *control) {
    PDMRollout rollout = {0};
    PDMRolloutStep state = pdm_current_state(agent);
    state.lane_idx = projection.lane_idx;
    state.route_idx = projection.route_idx;
    rollout.steps[rollout.step_count++] = state;
    float horizon_seconds = pdm_agent_horizon_seconds(env, agent);
    float rollout_dt_seconds = fmaxf(env->dt, horizon_seconds / (float) (PDM_MAX_ROLLOUT_STEPS - 1));
    float distance_meters = 0.0f;
    for (int step_idx = 1; step_idx < PDM_MAX_ROLLOUT_STEPS; step_idx++) {
        float time_seconds = step_idx * rollout_dt_seconds;
        if (time_seconds > horizon_seconds + PDM_TIME_EPSILON_SECONDS) {
            break;
        }
        float tick_seconds = time_seconds - state.time_seconds;
        float desired_speed_mps, unused_distance_meters;
        pdm_speed_profile(
            rollout.steps[0].speed_mps,
            accel_mps2,
            target_speed_mps,
            time_seconds,
            env->base_max_speed_mps,
            &desired_speed_mps,
            &unused_distance_meters);
        float speed_mps = clip(
            pdm_control_next_speed(agent, control, state, desired_speed_mps, tick_seconds),
            fmaxf(0.0f, state.speed_mps - PDM_MAX_DECEL_MPS2 * tick_seconds),
            fminf(env->base_max_speed_mps, state.speed_mps + pdm_max_accel_mps2(agent) * tick_seconds));
        distance_meters += speed_mps * tick_seconds;
        PDMRoutePose target;
        if (!pdm_sample_route_pose(env, agent, projection, distance_meters, lateral_offset_meters, &target)) {
            rollout.valid = env->simulation_mode == SIMULATION_MODE_REPLAY && rollout.step_count > 1;
            return rollout;
        }
        PDMRoutePose aim
            = pdm_sample_pursuit_aim(env, agent, projection, lateral_offset_meters, distance_meters, speed_mps, target);
        state = pdm_track_step(env, agent, state, aim, speed_mps, tick_seconds);
        state.time_seconds = time_seconds;
        state.lane_idx = target.lane_idx;
        state.route_idx = target.route_idx;
        rollout.steps[rollout.step_count++] = state;
    }
    float first_speed_mps = clip(rollout.steps[0].speed_mps + accel_mps2 * env->dt, 0.0f, env->base_max_speed_mps);
    first_speed_mps = pdm_control_next_speed(agent, control, rollout.steps[0], first_speed_mps, env->dt);
    first_speed_mps = fmaxf(first_speed_mps, rollout.steps[0].speed_mps - PDM_MAX_DECEL_MPS2 * env->dt);
    rollout.valid
        = pdm_build_first_step(env, agent, projection, lateral_offset_meters, first_speed_mps, &rollout.first_step);
    return rollout;
}

static float pdm_grade_limited_z(const Agent *agent, float lane_z, float route_origin_z, float distance_meters) {
    float max_dz = PDM_SAMPLE_MAX_GRADE * distance_meters;
    return agent->sim_z + clip(lane_z - route_origin_z, -max_dz, max_dz);
}

static int pdm_control_governs_route(
    const Agent *agent,
    const VehicleMemory *memory,
    IDMLaneProjection projection,
    const PDMRoutePose *pose,
    TrafficControlElement *traffic) {
    if (traffic->type == TRAFFIC_CONTROL_TYPE_STOP_SIGN && traffic->num_controlled_lanes == 0) {
        return 1;
    }
    int previous_lane_idx = pose->route_idx == projection.route_idx ? memory->previous_lane_idx : -1;
    if (previous_lane_idx < 0 && pose->route_idx > 0) {
        previous_lane_idx = agent->route[pose->route_idx - 1];
    }
    if (idm_traffic_light_controls_lane(traffic, previous_lane_idx)) {
        return 1;
    }
    for (int lanes_ahead = 0; lanes_ahead <= PDM_CONTROL_LANES_AHEAD; lanes_ahead++) {
        int route_idx = pose->route_idx + lanes_ahead;
        if (route_idx < agent->route_length && idm_traffic_light_controls_lane(traffic, agent->route[route_idx])) {
            return 1;
        }
    }
    return 0;
}

// route distance at which the vehicle centre crosses the stop line, within search_meters; 0 when it does not
static int pdm_control_route_crossing(
    Drive *env,
    const Agent *agent,
    const VehicleMemory *memory,
    IDMLaneProjection projection,
    TrafficControlElement *traffic,
    const StopLineFrame *frame,
    float search_meters,
    float *distance_to_line_meters) {
    PDMRoutePose origin;
    if (!pdm_sample_route_pose(env, agent, projection, 0.0f, 0.0f, &origin)) {
        return 0;
    }
    PDMRoutePose previous = origin;
    previous.x = agent->sim_x;
    previous.y = agent->sim_y;
    float line_z = (traffic->stop_line[2] + traffic->stop_line[5]) * 0.5f;
    const bool is_sign = traffic->type == TRAFFIC_CONTROL_TYPE_STOP_SIGN;
    float heading_threshold = is_sign ? STOP_SIGN_APPROACH_HEADING_THRESHOLD : RED_LIGHT_ENTER_HEADING_THRESHOLD;
    // a light is judged beyond its painted line, on every lane it controls
    float extension_meters = is_sign ? IDM_BBOX_MARGIN_METERS : RED_LIGHT_LATERAL_EXTENSION_M;
    for (float distance_meters = IDM_ROUTE_SAMPLE_DISTANCE_METERS; distance_meters <= search_meters;
         distance_meters += IDM_ROUTE_SAMPLE_DISTANCE_METERS) {
        PDMRoutePose pose;
        if (!pdm_sample_route_pose(env, agent, projection, distance_meters, 0.0f, &pose)) {
            return 0;
        }
        float lateral_meters;
        if (segment_crosses_stop_line_frame(frame, previous.x, previous.y, pose.x, pose.y, &lateral_meters)
            && lateral_meters <= frame->half_len + extension_meters
            && fabsf(compute_heading_diff(pose.heading_radians, traffic->heading)) < heading_threshold
            && fabsf(pdm_grade_limited_z(agent, pose.z, origin.z, distance_meters) - line_z)
                <= PDM_CONTROL_Z_GATE_METERS
            && (pdm_control_governs_route(agent, memory, projection, &previous, traffic)
                || pdm_control_governs_route(agent, memory, projection, &pose, traffic))) {
            float along_after_meters
                = (pose.x - frame->mid_x) * frame->along_x + (pose.y - frame->mid_y) * frame->along_y;
            float normal_motion_meters
                = (pose.x - previous.x) * frame->along_x + (pose.y - previous.y) * frame->along_y;
            *distance_to_line_meters
                = distance_meters - IDM_ROUTE_SAMPLE_DISTANCE_METERS * along_after_meters / normal_motion_meters;
            return 1;
        }
        previous = pose;
    }
    return 0;
}

static int pdm_stop_dwell_required_ticks(const Drive *env) {
    return (int) ceilf(PDM_STOP_DWELL_SECONDS / env->dt - PDM_TIME_EPSILON_SECONDS);
}

static int pdm_stop_exit_is_clear(Drive *env, int agent_idx, IDMLaneProjection projection) {
    const Agent *agent = &env->agents[agent_idx];
    int nearby[PDM_MAX_NEARBY_AGENTS];
    float search_meters = (PDM_STOP_EXIT_SPEED_MPS + env->base_max_speed_mps) * PDM_STOP_EXIT_SECONDS;
    int nearby_count = pdm_collect_nearby_agents(env, agent_idx, search_meters, nearby);
    if (nearby_count == 0) {
        return 1;
    }
    PDMRoutePose origin;
    if (!pdm_sample_route_pose(env, agent, projection, 0.0f, 0.0f, &origin)) {
        return 0;
    }
    PDMRolloutStep state = pdm_current_state(agent);
    float distance_meters = 0.0f;
    int preview_steps = (int) ceilf(PDM_STOP_EXIT_SECONDS / env->dt);
    for (int step_idx = 1; step_idx <= preview_steps; step_idx++) {
        float speed_mps = fminf(PDM_STOP_EXIT_SPEED_MPS, state.speed_mps + pdm_max_accel_mps2(agent) * env->dt);
        distance_meters += speed_mps * env->dt;
        PDMRoutePose target;
        if (!pdm_sample_route_pose(env, agent, projection, distance_meters, 0.0f, &target)) {
            return 0;
        }
        PDMRoutePose aim = pdm_sample_pursuit_aim(env, agent, projection, 0.0f, distance_meters, speed_mps, target);
        state = pdm_track_step(env, agent, state, aim, speed_mps, env->dt);
        float z = pdm_grade_limited_z(agent, target.z, origin.z, distance_meters);
        Agent sample = pdm_make_sample_agent(agent, state.x, state.y, z, state.heading_radians);
        if (pdm_first_agent_hit(env, &sample, nearby, nearby_count, step_idx * env->dt) != -1) {
            return 0;
        }
    }
    return 1;
}

static float pdm_comfortable_stop_meters(const Drive *env, float speed_mps) {
    return speed_mps * env->dt + speed_mps * speed_mps / (2.0f * PDM_CONTROL_DECEL_MPS2);
}

// room between the front of the vehicle and the place where it should stop
static float pdm_usable_gap(const Agent *agent, const PDMControlStop *control) {
    float gap_meters = pdm_agent_front_gap(agent, &control->frame);
    float route_gap_meters = control->route_distance_meters - 0.5f * agent->sim_length;
    return fmaxf(0.0f, fminf(gap_meters, route_gap_meters) - PDM_CONTROL_STOP_MARGIN_METERS);
}

static bool traffic_control_can_stop(
    const Drive *env,
    const Agent *agent,
    const TrafficControlElement *traffic,
    ControlFilter filter) {
    if (traffic->type == TRAFFIC_CONTROL_TYPE_STOP_SIGN) {
        return env->stop_signs_enabled && agent->sim_speed_signed >= -STOP_SIGN_REVERSING_SPEED_MPS;
    }
    if (filter == CONTROLS_STOP_SIGNS || !env->traffic_lights_enabled
        || traffic->type != TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT) {
        return false;
    }
    int state = traffic_control_state(env, traffic);
    return state == TRAFFIC_CONTROL_STATE_RED || state == TRAFFIC_CONTROL_STATE_YELLOW;
}

// whether the vehicle has to stop for one traffic control on its route
static int pdm_route_control_stop(
    const PlannerWorld *world,
    int agent_idx,
    IDMLaneProjection projection,
    int traffic_idx,
    ControlFilter filter,
    float lookahead_meters,
    PDMControlStop *control) {
    Drive *env = world->env;
    const Agent *agent = &env->agents[agent_idx];
    const VehicleMemory *memory = &world->memory[agent_idx];
    TrafficControlElement *traffic = &env->traffic_elements[traffic_idx];
    if (!traffic_control_can_stop(env, agent, traffic, filter)) {
        return 0;
    }
    float dx = 0.5f * (traffic->stop_line[0] + traffic->stop_line[3]) - agent->sim_x;
    float dy = 0.5f * (traffic->stop_line[1] + traffic->stop_line[4]) - agent->sim_y;
    PDMControlStop stop = {.traffic_idx = traffic_idx};
    if (dx * dx + dy * dy > lookahead_meters * lookahead_meters || !compute_stop_line_frame(traffic, &stop.frame)
        || pdm_agent_front_gap(agent, &stop.frame) <= 0.0f
        || !pdm_control_route_crossing(
            env,
            agent,
            memory,
            projection,
            traffic,
            &stop.frame,
            lookahead_meters,
            &stop.route_distance_meters)) {
        return 0;
    }
    bool is_sign = traffic->type == TRAFFIC_CONTROL_TYPE_STOP_SIGN;
    stop.is_yellow = !is_sign && traffic_control_state(env, traffic) == TRAFFIC_CONTROL_STATE_YELLOW;
    if (stop.is_yellow && filter == CONTROLS_COMFORTABLE
        && pdm_comfortable_stop_meters(env, fmaxf(0.0f, agent->sim_speed_signed)) > pdm_usable_gap(agent, &stop)) {
        return 0;
    }
    if (is_sign && filter != CONTROLS_STOP_SIGNS && memory->stop_sign_idx == traffic_idx
        && memory->stop_sign_dwell_ticks >= pdm_stop_dwell_required_ticks(env)
        && pdm_stop_exit_is_clear(env, agent_idx, projection)) {
        return 0;
    }
    *control = stop;
    return 1;
}

static bool vehicle_stands_still(const Drive *env, const Agent *agent) {
    float stationary_step_meters = PDM_SPEED_EPSILON_MPS * env->dt;
    float step_x = agent->sim_x - agent->prev_x;
    float step_y = agent->sim_y - agent->prev_y;
    return agent->sim_speed <= PDM_SPEED_EPSILON_MPS
        && step_x * step_x + step_y * step_y <= stationary_step_meters * stationary_step_meters;
}

// the stop sign in whose box the vehicle stands still, -1 for none
static int occupied_stop_sign(const PlannerWorld *world, int agent_idx) {
    Drive *env = world->env;
    Agent *agent = &env->agents[agent_idx];
    if (!vehicle_stands_still(env, agent)) {
        return -1;
    }
    IDMLaneProjection projection = idm_project_to_route_lanes(env, agent);
    if (!projection.valid) {
        return -1;
    }
    PDMControlStop nearest = {.traffic_idx = -1, .route_distance_meters = INFINITY};
    float search_meters = sqrtf(STOP_SIGN_PROXIMITY_DIST_SQ);
    for (int traffic_idx = 0; traffic_idx < env->num_traffic_elements; traffic_idx++) {
        PDMControlStop stop;
        if (pdm_route_control_stop(world, agent_idx, projection, traffic_idx, CONTROLS_STOP_SIGNS, search_meters, &stop)
            && stop.route_distance_meters < nearest.route_distance_meters) {
            nearest = stop;
        }
    }
    bool stands_in_box = nearest.traffic_idx >= 0 && agent->sim_speed < STOP_SIGN_STOP_SPEED_MPS
        && check_agent_in_stop_sign_box(agent, &nearest.frame);
    return stands_in_box ? nearest.traffic_idx : -1;
}

// a finished wait counts until the vehicle has passed the line, reversed or left the sign
static bool stop_sign_wait_still_counts(const PlannerWorld *world, int agent_idx) {
    Drive *env = world->env;
    Agent *agent = &env->agents[agent_idx];
    const VehicleMemory *memory = &world->memory[agent_idx];
    StopLineFrame frame;
    return memory->stop_sign_dwell_ticks >= pdm_stop_dwell_required_ticks(env)
        && agent->sim_speed_signed >= -STOP_SIGN_REVERSING_SPEED_MPS
        && env->traffic_elements[memory->stop_sign_idx].type == TRAFFIC_CONTROL_TYPE_STOP_SIGN
        && !stop_sign_beyond_proximity(env, agent, memory->stop_sign_idx)
        && compute_stop_line_frame(&env->traffic_elements[memory->stop_sign_idx], &frame)
        && pdm_agent_front_gap(agent, &frame) > 0.0f;
}

static void record_stop_sign_wait(PlannerWorld *world, int agent_idx) {
    if (stop_sign_wait_still_counts(world, agent_idx)) {
        return;
    }
    VehicleMemory *memory = &world->memory[agent_idx];
    int stop_sign_idx = occupied_stop_sign(world, agent_idx);
    if (stop_sign_idx != memory->stop_sign_idx) {
        memory->stop_sign_idx = stop_sign_idx;
        memory->stop_sign_dwell_ticks = 0;
    }
    if (stop_sign_idx >= 0) {
        memory->stop_sign_dwell_ticks++;
    }
}

// time at which the front of the vehicle crosses the line of control along a rollout; horizon_seconds when it does not
static float pdm_control_rollout_ttc(
    const Agent *agent,
    const PDMRollout *rollout,
    float horizon_seconds,
    const PDMControlStop *control) {
    if (control->traffic_idx < 0) {
        return horizon_seconds;
    }
    const StopLineFrame *frame = &control->frame;
    PDMRolloutStep previous = pdm_current_state(agent);
    float previous_gap_meters = pdm_control_front_gap(agent, frame, previous.x, previous.y, previous.heading_radians);
    // the route already matched the line: also count a turned body that only reaches it
    float reach_meters = frame->half_len + 0.5f * hypotf(agent->sim_length, agent->sim_width);
    for (int step_idx = 1; step_idx < rollout->step_count; step_idx++) {
        const PDMRolloutStep *step = &rollout->steps[step_idx];
        float gap_meters = pdm_control_front_gap(agent, frame, step->x, step->y, step->heading_radians);
        if (previous_gap_meters > 0.0f && gap_meters <= 0.0f) {
            float frac = previous_gap_meters / (previous_gap_meters - gap_meters);
            float x = previous.x + frac * (step->x - previous.x);
            float y = previous.y + frac * (step->y - previous.y);
            float lateral_meters = fabsf((x - frame->mid_x) * frame->along_y - (y - frame->mid_y) * frame->along_x);
            if (lateral_meters <= reach_meters) {
                return step->time_seconds;
            }
        }
        previous = *step;
        previous_gap_meters = gap_meters;
    }
    return horizon_seconds;
}

#endif
