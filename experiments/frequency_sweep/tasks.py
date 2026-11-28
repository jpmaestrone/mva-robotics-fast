"""Registry of task variants across the pick-and-place and curve-tracing simulators."""

import sim
import trace_sim

TASKS = {**sim.TASKS, **trace_sim.TASKS}


def module(task):
    return trace_sim if isinstance(task, trace_sim.TraceTask) else sim


def make_env(task, n, hz, seed):
    return module(task).make_env(n, hz, seed, task)


def collect_demos(task, count, hz, seed):
    return module(task).collect_demos(count, hz, seed, task)
