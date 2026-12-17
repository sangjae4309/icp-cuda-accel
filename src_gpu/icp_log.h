#pragma once
#include "point_cloud.h"
#include <cstdio>

struct IterationLog
{
    char directory[256];
    FILE* timings;
};

IcpStatus openIterationLog(const char* label, IterationLog* log);
IcpStatus recordIteration(IterationLog* log, int iteration, float time_ms,
    const Pose* pose, bool converged);
IcpStatus closeIterationLog(IterationLog* log);
