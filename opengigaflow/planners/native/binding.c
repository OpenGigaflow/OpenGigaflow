#define PY_SSIZE_T_CLEAN
#include "execution_guard.h"
#include "path_scorer.h"
#include "stop_line_execution.h"
#include "world_update.h"

#include <Python.h>

#define ENGINE_DT_TOLERANCE_SECONDS 1e-6

static const char *const PLAN_INVALID_REASONS[] = {
    [PDM_QUERY_OK] = "OK",
    [PDM_QUERY_REMOVED] = "REMOVED",
    [PDM_QUERY_STOPPED] = "STOPPED",
    [PDM_QUERY_NO_ROUTE] = "NO_ROUTE",
    [PDM_QUERY_SHORT_ROUTE] = "SHORT_ROUTE",
    [PDM_QUERY_NO_CANDIDATE] = "NO_CANDIDATE",
    [PDM_QUERY_SHORT_ROLLOUT] = "SHORT_ROLLOUT",
};

static PyObject *create_world(PyObject *self __attribute__((unused)), PyObject *args) {
    PyObject *handle_object;
    double dt_seconds;
    int agent_count;
    if (!PyArg_ParseTuple(args, "O!di", &PyLong_Type, &handle_object, &dt_seconds, &agent_count)) {
        return NULL;
    }
    const EngineHandle *handle = PyLong_AsVoidPtr(handle_object);
    if (handle == NULL || handle->num_envs != 1) {
        PyErr_SetString(PyExc_ValueError, "The planners need an engine with exactly one world");
        return NULL;
    }
    Drive *env = handle->envs[0];
    if (fabs(env->dt - dt_seconds) > ENGINE_DT_TOLERANCE_SECONDS || env->active_agent_count != agent_count) {
        PyErr_SetString(PyExc_RuntimeError, "The planner and engine extensions do not match: build them again");
        return NULL;
    }
    if (env->goal_source != GOAL_SOURCE_ROUTE) {
        PyErr_SetString(PyExc_ValueError, "The planners need an engine with route goals");
        return NULL;
    }
    PlannerWorld *world = PyMem_Malloc(sizeof(PlannerWorld));
    VehicleMemory *memory = PyMem_Calloc(env->num_total_agents, sizeof(VehicleMemory));
    if (world == NULL || memory == NULL) {
        PyMem_Free(world);
        PyMem_Free(memory);
        return PyErr_NoMemory();
    }
    *world = (PlannerWorld) {.env = env, .memory = memory};
    forget_vehicles(world);
    return PyLong_FromVoidPtr(world);
}

static int parse_world(PyObject *object, void *world_out) {
    PlannerWorld *world = PyLong_Check(object) ? PyLong_AsVoidPtr(object) : NULL;
    if (world == NULL) {
        PyErr_SetString(PyExc_RuntimeError, "The planner world is closed");
        return 0;
    }
    *(PlannerWorld **) world_out = world;
    return 1;
}

static PyObject *destroy_world(PyObject *self __attribute__((unused)), PyObject *args) {
    PlannerWorld *world;
    if (!PyArg_ParseTuple(args, "O&", parse_world, &world)) {
        return NULL;
    }
    PyMem_Free(world->memory);
    PyMem_Free(world);
    Py_RETURN_NONE;
}

static bool agent_exists(const PlannerWorld *world, int agent_idx) {
    if (!world_has_agent(world, agent_idx)) {
        PyErr_Format(PyExc_ValueError, "The world has no agent %d", agent_idx);
        return false;
    }
    return true;
}

// appends item, which may be NULL after a failed conversion, and drops the caller's reference
static bool append_item(PyObject *list, PyObject *item) {
    bool appended = item != NULL && PyList_Append(list, item) == 0;
    Py_XDECREF(item);
    return appended;
}

static PyObject *traffic_control_state_list(const Drive *env) {
    PyObject *states = PyList_New(0);
    for (int traffic_idx = 0; states != NULL && traffic_idx < env->num_traffic_elements; traffic_idx++) {
        int state = traffic_control_state(env, &env->traffic_elements[traffic_idx]);
        if (!append_item(states, PyLong_FromLong(state))) {
            Py_CLEAR(states);
        }
    }
    return states;
}

static bool agent_is_unmasked(const Drive *env, int agent_idx) {
    for (int slot = 0; slot < env->active_agent_count; slot++) {
        if (env->active_agent_indices[slot] == agent_idx) {
            return env->masks[slot];
        }
    }
    return false;
}

static PyObject *get_agent_kinematics(PyObject *self __attribute__((unused)), PyObject *args) {
    PlannerWorld *world;
    int agent_idx;
    if (!PyArg_ParseTuple(args, "O&i", parse_world, &world, &agent_idx) || !agent_exists(world, agent_idx)) {
        return NULL;
    }
    const Drive *env = world->env;
    const Agent *agent = &env->agents[agent_idx];
    const VehicleMemory *memory = &world->memory[agent_idx];
    const double x = agent->sim_x + env->world_mean_x;
    const double y = agent->sim_y + env->world_mean_y;
    const float cos_heading = agent->cos_heading, sin_heading = agent->sin_heading;
    float previous_heading = atan2f(agent->prev_sin_heading, agent->prev_cos_heading);
    return Py_BuildValue(
        "{s:[ddddddd],s:(ddd),s:(dd),s:(dd),s:(dd),s:(dd),"
        "s:d,s:d,s:d,s:d,s:d,s:d,s:d,s:d,s:d,s:d,s:d,"
        "s:{s:d,s:d,s:d},"
        "s:N,s:N,s:N,s:N,s:N,s:N,s:N,s:N,"
        "s:i,s:i,s:i,s:N}",
        "state",
        x,
        y,
        (double) agent->sim_heading,
        (double) agent->sim_speed_signed,
        (double) agent->accel_long,
        (double) agent->accel_lat,
        (double) agent->steering_angle,
        "center_world_xyz",
        x,
        y,
        (double) agent->sim_z,
        "native_local_xy",
        (double) agent->sim_x,
        (double) agent->sim_y,
        "world_origin_xy_m",
        (double) env->world_mean_x,
        (double) env->world_mean_y,
        "velocity_world_xy",
        (double) agent->sim_vx,
        (double) agent->sim_vy,
        "acceleration_world_xy",
        (double) (agent->accel_long * cos_heading - agent->accel_lat * sin_heading),
        (double) (agent->accel_long * sin_heading + agent->accel_lat * cos_heading),
        "z_m",
        (double) agent->sim_z,
        "heading_rad",
        (double) agent->sim_heading,
        "speed_signed_mps",
        (double) agent->sim_speed_signed,
        "accel_long_mps2",
        (double) agent->accel_long,
        "accel_lat_mps2",
        (double) agent->accel_lat,
        "yaw_rate_radps",
        (double) (compute_heading_diff(agent->sim_heading, previous_heading) / env->dt),
        "max_speed_mps",
        (double) (env->base_max_speed_mps * agent->reward_coefs[REWARD_COEF_SPEED]),
        "length_m",
        (double) agent->sim_length,
        "width_m",
        (double) agent->sim_width,
        "wheelbase_m",
        (double) agent->wheelbase,
        "rear_axle_to_center_m",
        (double) (PDM_REAR_AXLE_RATIO * agent->wheelbase),
        "conditioning",
        "throttle",
        (double) agent->reward_coefs[REWARD_COEF_THROTTLE],
        "steer",
        (double) agent->reward_coefs[REWARD_COEF_STEER],
        "accel",
        (double) agent->reward_coefs[REWARD_COEF_ACC],
        "removed",
        PyBool_FromLong(agent->removed),
        "stopped",
        PyBool_FromLong(agent->stopped),
        "mask",
        PyBool_FromLong(agent_is_unmasked(env, agent_idx)),
        "autoreset_pending",
        PyBool_FromLong(env->autoreset_pending),
        "collision",
        PyBool_FromLong(agent->metrics_array[COLLISION_IDX] > 0.0f),
        "offroad",
        PyBool_FromLong(agent->metrics_array[OFFROAD_IDX] > 0.0f),
        "red_light",
        PyBool_FromLong(agent->metrics_array[RED_LIGHT_IDX] > 0.0f),
        "stop_sign",
        PyBool_FromLong(agent->metrics_array[STOP_SIGN_IDX] > 0.0f),
        "current_lane_idx",
        agent->current_lane_idx,
        "previous_lane_idx",
        memory->previous_lane_idx,
        "red_light_latched_idx",
        agent->red_light_latched_idx,
        "traffic_control_states",
        traffic_control_state_list(env));
}

static PyObject *lane_list(const int *lane_indices, int count) {
    PyObject *lanes = PyList_New(0);
    for (int i = 0; lanes != NULL && i < count; i++) {
        if (!append_item(lanes, PyLong_FromLong(lane_indices[i]))) {
            Py_CLEAR(lanes);
        }
    }
    return lanes;
}

// all goals of the window, those already reached included
static PyObject *get_agent_goal_state(PyObject *self __attribute__((unused)), PyObject *args) {
    PlannerWorld *world;
    int agent_idx;
    if (!PyArg_ParseTuple(args, "O&i", parse_world, &world, &agent_idx) || !agent_exists(world, agent_idx)) {
        return NULL;
    }
    const Drive *env = world->env;
    const Agent *agent = &env->agents[agent_idx];
    PyObject *goals = PyList_New(0);
    for (int goal_idx = 0; goals != NULL && goal_idx < agent->goal_count; goal_idx++) {
        PyObject *goal = Py_BuildValue(
            "(ddd)",
            (double) (agent->list_goal_x[goal_idx] + env->world_mean_x),
            (double) (agent->list_goal_y[goal_idx] + env->world_mean_y),
            (double) agent->list_goal_z[goal_idx]);
        if (!append_item(goals, goal)) {
            Py_CLEAR(goals);
        }
    }
    return Py_BuildValue(
        "{s:N,s:N,s:N,s:i,s:i,s:i}",
        "goals_world_xyz",
        goals,
        "goal_lanes",
        lane_list(agent->list_goal_lane, agent->goal_count),
        "route_lanes",
        lane_list(agent->route, agent->route_length),
        "goal_count",
        agent->goal_count,
        "current_goal_idx",
        agent->current_goal_idx,
        "current_route_idx",
        agent->current_route_idx);
}

static PyObject *rollout_rows(const Drive *env, const PDMRollout *rollout) {
    PyObject *rows = PyList_New(0);
    for (int step_idx = 0; rows != NULL && step_idx < rollout->step_count; step_idx++) {
        const PDMRolloutStep *step = &rollout->steps[step_idx];
        PyObject *row = Py_BuildValue(
            "[ddddddd]",
            (double) step->time_seconds,
            (double) (step->x + env->world_mean_x),
            (double) (step->y + env->world_mean_y),
            (double) step->z,
            (double) step->heading_radians,
            (double) step->speed_mps,
            (double) step->steering_angle_radians);
        if (!append_item(rows, row)) {
            Py_CLEAR(rows);
        }
    }
    return rows;
}

// world poses every PDM_QUERY_CENTERLINE_INTERVAL_M along the route from the rear axle on, fewer when the route ends
static PyObject *route_centerline(Drive *env, int agent_idx) {
    Agent rear_axle = env->agents[agent_idx];
    float axle_meters = PDM_REAR_AXLE_RATIO * rear_axle.wheelbase;
    rear_axle.sim_x -= axle_meters * rear_axle.cos_heading;
    rear_axle.sim_y -= axle_meters * rear_axle.sin_heading;
    IDMLaneProjection projection = idm_project_to_route_lanes(env, &rear_axle);
    PyObject *points = PyList_New(0);
    for (int point_idx = 0; points != NULL && projection.valid && point_idx < PDM_QUERY_CENTERLINE_POINTS;
         point_idx++) {
        PDMRoutePose pose;
        float distance_meters = point_idx * PDM_QUERY_CENTERLINE_INTERVAL_M;
        if (!pdm_sample_route_pose(env, &rear_axle, projection, distance_meters, 0.0f, &pose)) {
            break;
        }
        PyObject *point = Py_BuildValue(
            "[ddd]",
            (double) (pose.x + env->world_mean_x),
            (double) (pose.y + env->world_mean_y),
            (double) pose.heading_radians);
        if (!append_item(points, point)) {
            Py_CLEAR(points);
        }
    }
    return points;
}

static bool control_is_light(const Drive *env, const PDMControlStop *control) {
    return control->traffic_idx >= 0
        && env->traffic_elements[control->traffic_idx].type == TRAFFIC_CONTROL_TYPE_TRAFFIC_LIGHT;
}

// (world, agent_idx, horizon_seconds, yellow_decisions, lateral_idx); only yellow_decisions changes
static PyObject *get_pdm_plan(PyObject *self __attribute__((unused)), PyObject *args) {
    PlannerWorld *world;
    int agent_idx, lateral_idx;
    float horizon_seconds;
    PyObject *yellow_decisions;
    if (!PyArg_ParseTuple(
            args,
            "O&ifO!i",
            parse_world,
            &world,
            &agent_idx,
            &horizon_seconds,
            &PyDict_Type,
            &yellow_decisions,
            &lateral_idx)
        || !agent_exists(world, agent_idx)) {
        return NULL;
    }
    Drive *env = world->env;
    if (!(horizon_seconds >= env->dt && horizon_seconds <= PDM_QUERY_MAX_HORIZON_S)) {
        PyErr_SetString(PyExc_ValueError, "The plan horizon must lie between one tick and 8 seconds");
        return NULL;
    }
    if (lateral_idx < PDM_QUERY_ANY_LATERAL || lateral_idx >= PDM_LATERAL_OFFSET_COUNT) {
        PyErr_Format(PyExc_ValueError, "The planner has no lateral offset %d", lateral_idx);
        return NULL;
    }
    PDMQueryResult plan = plan_vehicle(world, agent_idx, horizon_seconds, yellow_decisions, lateral_idx);
    if (PyErr_Occurred()) {
        return NULL;
    }
    return Py_BuildValue(
        "{s:N,s:s,s:i,s:i,s:N,s:N}",
        "valid",
        PyBool_FromLong(plan.valid),
        "invalid_reason",
        PLAN_INVALID_REASONS[plan.invalid_reason],
        "candidate_idx",
        plan.candidate_idx,
        "stop_light_idx",
        control_is_light(env, &plan.control) ? plan.control.traffic_idx : -1,
        "trajectory",
        rollout_rows(env, &plan.rollout),
        "centerline_world_se2",
        route_centerline(env, agent_idx));
}

static PyMethodDef PLANNER_METHODS[] = {
    {"create_world", create_world, METH_VARARGS, "Planner view of an engine with one world; free it before the engine"},
    {"destroy_world", destroy_world, METH_VARARGS, "Free a planner view"},
    {"get_agent_kinematics", get_agent_kinematics, METH_VARARGS, "State of one vehicle; changes nothing"},
    {"get_agent_goal_state", get_agent_goal_state, METH_VARARGS, "Goals and route of one vehicle; changes nothing"},
    {"get_pdm_plan", get_pdm_plan, METH_VARARGS, "PDM-Closed plan of one vehicle along its route"},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef planner_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "opengigaflow.planners.native.binding",
    .m_doc = "Plans, forecasts and scores on the state of a running engine",
    .m_size = -1,
    .m_methods = PLANNER_METHODS,
};

static bool add_constants(PyObject *module) {
    const struct {
        const char *name;
        double value;
    } float_constants[] = {
        {"ACCEL_LONG_MIN", ACCEL_LONG_LIMIT[0]},
        {"ACCEL_LONG_MAX", ACCEL_LONG_LIMIT[1]},
        {"ACCEL_LAT_MAX", ACCEL_LAT_LIMIT[1]},
        {"JERK_LONG_BRAKE", -JERK_LONG[0]},
        {"JERK_LONG_FORWARD", JERK_LONG[3]},
        {"JERK_LAT_MAX", JERK_LAT[2]},
        {"MAX_BACKWARD_SPEED", MAX_BACKWARD_SPEED},
        {"MAX_STEERING_ANGLE_RAD", MAX_STEERING_ANGLE_RAD},
        {"MAX_STEERING_RATE_RADPS", MAX_STEERING_RATE_RADPS},
        {"STANDSTILL_SPEED_EPSILON_MPS", STANDSTILL_SPEED_EPSILON_MPS},
        {"PDM_PURSUIT_MIN_LOOKAHEAD_METERS", PDM_PURSUIT_MIN_LOOKAHEAD_METERS},
        {"PDM_QUERY_MAX_HORIZON_S", PDM_QUERY_MAX_HORIZON_S},
        {"TRACKED_MIN_STEERING_SPEED_MPS", TRACKED_MIN_STEERING_SPEED_MPS},
    };
    const struct {
        const char *name;
        long value;
    } integer_constants[] = {
        {"PLAN_COLUMN_COUNT", PLAN_COLUMN_COUNT},
        {"TRACKED_STATE_COUNT", TRACKED_STATE_COUNT},
        {"PDM_MAX_ROLLOUT_STEPS", PDM_MAX_ROLLOUT_STEPS},
        {"PDM_QUERY_CENTERLINE_POINTS", PDM_QUERY_CENTERLINE_POINTS},
        {"PDM_QUERY_ANY_LATERAL", PDM_QUERY_ANY_LATERAL},
        {"PDM_LATERAL_OFFSET_COUNT", PDM_LATERAL_OFFSET_COUNT},
        {"PDM_SPEED_FRACTION_COUNT", PDM_SPEED_FRACTION_COUNT},
        {"MAX_ROUTE_LENGTH", MAX_ROUTE_LENGTH},
        {"LANE_FREEWAY", LANE_FREEWAY},
        {"LANE_SURFACE_STREET", LANE_SURFACE_STREET},
        {"STOP_COMMAND_UNAVAILABLE", STOP_COMMAND_UNAVAILABLE},
        {"STOP_COMMAND_CLEAR", STOP_COMMAND_CLEAR},
        {"STOP_COMMAND_FALLBACK", STOP_COMMAND_FALLBACK},
        {"EXECUTION_CHECKED", EXECUTION_CHECKED},
        {"EXECUTION_INACTIVE", EXECUTION_INACTIVE},
        {"VIOLATION_COLLISION", VIOLATION_COLLISION},
        {"VIOLATION_SIGNAL", VIOLATION_SIGNAL},
        {"VIOLATION_EDGE", VIOLATION_EDGE},
        {"VIOLATION_ROUTE", VIOLATION_ROUTE},
        {"VIOLATION_REVERSE", VIOLATION_REVERSE},
        {"SIGNAL_CLEAR", SIGNAL_CLEAR},
    };
    for (size_t i = 0; i < sizeof(float_constants) / sizeof(float_constants[0]); i++) {
        PyObject *value = PyFloat_FromDouble(float_constants[i].value);
        int status = value == NULL ? -1 : PyObject_SetAttrString(module, float_constants[i].name, value);
        Py_XDECREF(value);
        if (status < 0) {
            return false;
        }
    }
    for (size_t i = 0; i < sizeof(integer_constants) / sizeof(integer_constants[0]); i++) {
        if (PyModule_AddIntConstant(module, integer_constants[i].name, integer_constants[i].value) < 0) {
            return false;
        }
    }
    return true;
}

PyMODINIT_FUNC PyInit_binding(void) {
    PyObject *module = PyModule_Create(&planner_module);
    if (module != NULL && !add_constants(module)) {
        Py_CLEAR(module);
    }
    return module;
}
