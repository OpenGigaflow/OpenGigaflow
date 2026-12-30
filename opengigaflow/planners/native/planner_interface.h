#ifndef OPENGIGAFLOW_PLANNERS_NATIVE_PLANNER_INTERFACE_H
#define OPENGIGAFLOW_PLANNERS_NATIVE_PLANNER_INTERFACE_H

#include "drive.h"

#define EXPORT __attribute__((visibility("default")))

// columns of a plan row; x and y are local or world, as each function states
enum {
    PLAN_TIME,
    PLAN_X,
    PLAN_Y,
    PLAN_Z,
    PLAN_HEADING,
    PLAN_SPEED,
    PLAN_STEERING,
    PLAN_COLUMN_COUNT
};

// columns of a projected vehicle state; x and y are local
enum {
    TRACKED_X,
    TRACKED_Y,
    TRACKED_HEADING,
    TRACKED_SPEED,
    TRACKED_ACCEL_LONG,
    TRACKED_ACCEL_LAT,
    TRACKED_STEERING,
    TRACKED_Z,
    TRACKED_STATE_COUNT
};

// result of project_stop_line_command
#define STOP_COMMAND_UNAVAILABLE -1
#define STOP_COMMAND_CLEAR 0
#define STOP_COMMAND_FALLBACK 1
#define STOP_COMMAND_FALLBACK_CROSSES 2

// result of check_tracked_command_execution
#define EXECUTION_UNAVAILABLE 0
#define EXECUTION_CHECKED 1
#define EXECUTION_INACTIVE 2

// the handle that the engine binding returns as c_envs
typedef struct {
    Drive **envs;
    int num_envs;
} EngineHandle;

// what a planner remembers about one vehicle; -1 for none
typedef struct {
    int label_lane_idx;    // lane label after the last tick
    int driven_lane_idx;   // last lane label other than -1
    int previous_lane_idx; // lane driven before driven_lane_idx
    int stop_sign_idx;
    int stop_sign_dwell_ticks;
} VehicleMemory;

typedef struct {
    Drive *env;
    VehicleMemory *memory; // one per agent of env
} PlannerWorld;

static bool world_has_agent(const PlannerWorld *world, int agent_idx) {
    return world != NULL && agent_idx >= 0 && agent_idx < world->env->num_total_agents;
}

#endif
