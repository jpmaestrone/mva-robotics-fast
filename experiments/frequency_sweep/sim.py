"""Vectorized pick-and-place simulator with a point gripper and a scripted expert.

Dynamics are defined in continuous time; the control frequency only sets the step
size, so episodes at 10 Hz and 100 Hz describe the same physical task.

Two task variants share the dynamics:
- easy: 1.5 cm grasp and 2 cm goal tolerances, straight carry, replan every 0.5 s.
- hard: tolerances about 3x tighter, the cube must be carried through two random
  waypoints before the goal, and the policy executes each full 1 s plan.
"""

from dataclasses import dataclass

import numpy as np

CUBE_HALF = 0.02  # cube centre height when resting on the table (m)
HOVER_Z = 0.10
START_Z = 0.15
WORKSPACE = 0.15  # cube, goal and waypoint xy are sampled in [-WORKSPACE, WORKSPACE]
MIN_SEPARATION = 0.08
V_MAX = 0.25  # end-effector speed limit (m/s)
KP = 5.0  # expert proportional gain (1/s)
GRIP_RATE = 4.0  # aperture change per second (0 closed, 1 open)
GRASP_APERTURE = 0.3  # closing through this aperture near the cube grasps it
RELEASE_APERTURE = 0.5
HOLD_SECONDS = 0.5  # demos continue this long after success
ACTION_DIM = 4  # vx, vy, vz (m/s), gripper command (>0 open, <=0 close)


@dataclass(frozen=True)
class Task:
    name: str
    grasp_xy: float = 0.015
    grasp_z: float = 0.015
    success_xy: float = 0.02
    waypoints: int = 0
    waypoint_radius: float = 0.02
    episode_seconds: float = 8.0
    execute_seconds: float = 0.5  # default open-loop execution per plan
    demo_noise_std: float = 0.05  # maximum OU velocity noise in demos (m/s); scaled per episode
    fast_scale: float = 10.0  # default FAST rounding scale; hard needs finer rounding for 1 s open-loop plans

    @property
    def obs_dim(self):
        # ee xyz, aperture, cube xyz, goal xy, grasped [, waypoints xy, progress fraction]
        return 10 + (2 * self.waypoints + 1 if self.waypoints else 0)


TASKS = {
    "easy": Task("easy"),
    "hard": Task("hard", grasp_xy=0.005, grasp_z=0.005, success_xy=0.007, waypoints=2,
                 waypoint_radius=0.015, episode_seconds=12.0, execute_seconds=1.0, demo_noise_std=0.015, fast_scale=20.0),
}
EASY = TASKS["easy"]
# Backward-compatible names for the easy task.
OBS_DIM = EASY.obs_dim
EPISODE_SECONDS = EASY.episode_seconds


def sample_points(rng, n, count, avoid):
    """Sample `count` xy points per env, each at least MIN_SEPARATION from all points in `avoid`."""
    points = rng.uniform(-WORKSPACE, WORKSPACE, (n, count, 2))
    for k in range(count):
        others = list(avoid) + [points[:, j] for j in range(k)]
        bad = np.zeros(n, bool)
        for other in others:
            bad |= np.linalg.norm(points[:, k] - other, axis=1) < MIN_SEPARATION
        while bad.any():
            points[bad, k] = rng.uniform(-WORKSPACE, WORKSPACE, (bad.sum(), 2))
            bad = np.zeros(n, bool)
            for other in others:
                bad |= np.linalg.norm(points[:, k] - other, axis=1) < MIN_SEPARATION
    return points


class PickPlace:
    def __init__(self, n, hz, seed, task=EASY):
        self.n, self.hz, self.dt, self.task = n, hz, 1.0 / hz, task
        self.rng = np.random.default_rng(seed)

    def reset(self):
        n, rng = self.n, self.rng
        self.ee = np.column_stack([rng.uniform(-0.05, 0.05, (n, 2)), np.full(n, START_Z)])
        self.aperture = np.ones(n)
        cube = rng.uniform(-WORKSPACE, WORKSPACE, (n, 2))
        goal = sample_points(rng, n, 1, [cube])[:, 0]
        self.cube = np.column_stack([cube, np.full(n, CUBE_HALF)])
        self.goal = goal
        self.waypoints = sample_points(rng, n, self.task.waypoints, [cube, goal]) if self.task.waypoints else np.zeros((n, 0, 2))
        self.progress = np.zeros(n, dtype=np.int64)
        self.grasped = np.zeros(n, bool)
        self.success = np.zeros(n, bool)
        return self.observe()

    def observe(self):
        parts = [self.ee, self.aperture[:, None], self.cube, self.goal, self.grasped[:, None]]
        if self.task.waypoints:
            parts += [self.waypoints.reshape(self.n, -1), (self.progress / self.task.waypoints)[:, None]]
        return np.concatenate(parts, 1).astype(np.float32)

    def step(self, action):
        task = self.task
        action = np.asarray(action, dtype=np.float64)
        velocity = clip_norm(action[:, :3], V_MAX)
        self.ee = self.ee + velocity * self.dt
        self.ee[:, :2] = np.clip(self.ee[:, :2], -0.25, 0.25)
        self.ee[:, 2] = np.clip(self.ee[:, 2], CUBE_HALF, 0.30)

        previous = self.aperture
        target = (action[:, 3] > 0).astype(np.float64)
        change = np.clip(target - previous, -GRIP_RATE * self.dt, GRIP_RATE * self.dt)
        self.aperture = previous + change

        near = (np.linalg.norm(self.ee[:, :2] - self.cube[:, :2], axis=1) < task.grasp_xy) & (
            np.abs(self.ee[:, 2] - self.cube[:, 2]) < task.grasp_z)
        grasp = ~self.grasped & near & (previous > GRASP_APERTURE) & (self.aperture <= GRASP_APERTURE)
        release = self.grasped & (self.aperture > RELEASE_APERTURE)
        self.grasped = (self.grasped | grasp) & ~release
        self.cube[self.grasped] = self.ee[self.grasped]
        self.cube[release, :2] = self.ee[release, :2]
        self.cube[release, 2] = CUBE_HALF

        if task.waypoints:
            pending = self.grasped & (self.progress < task.waypoints)
            current = self.waypoints[np.arange(self.n), np.minimum(self.progress, task.waypoints - 1)]
            reached = pending & (np.linalg.norm(self.ee[:, :2] - current, axis=1) < task.waypoint_radius)
            self.progress = self.progress + reached

        placed = ~self.grasped & (self.cube[:, 2] <= CUBE_HALF + 1e-9) & (
            np.linalg.norm(self.cube[:, :2] - self.goal, axis=1) < task.success_xy) & (self.progress >= task.waypoints)
        self.success |= placed
        return self.observe()


def clip_norm(vectors, limit):
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors * np.minimum(1.0, limit / np.maximum(norm, 1e-12))


def expert_action(obs, task=EASY):
    """State-feedback expert: approach, descend, grasp, lift, carry (via waypoints), descend, release, retreat."""
    obs = np.asarray(obs, dtype=np.float64)
    ee, aperture, cube, goal = obs[:, 0:3], obs[:, 3], obs[:, 4:7], obs[:, 7:9]
    grasped = obs[:, 9] > 0.5
    n = len(obs)
    if task.waypoints:
        waypoints = obs[:, 10:10 + 2 * task.waypoints].reshape(n, task.waypoints, 2)
        progress = np.rint(obs[:, 10 + 2 * task.waypoints] * task.waypoints).astype(np.int64)
    else:
        progress = np.zeros(n, dtype=np.int64)
    target = np.empty((n, 3))
    grip = np.ones(n)
    tol_xy, tol_z = 0.6 * task.grasp_xy, 0.6 * task.grasp_z

    on_table = cube[:, 2] <= CUBE_HALF + 1e-6
    placed = ~grasped & on_table & (np.linalg.norm(cube[:, :2] - goal, axis=1) < task.success_xy) & (progress >= task.waypoints)
    approach = ~grasped & ~placed
    over_cube = np.linalg.norm(ee[:, :2] - cube[:, :2], axis=1) < tol_xy
    low = np.abs(ee[:, 2] - cube[:, 2]) < tol_z
    target[approach, :2] = cube[approach, :2]
    target[approach, 2] = np.where(over_cube[approach], cube[approach, 2], HOVER_Z)
    grip[approach & over_cube & low & (aperture > GRASP_APERTURE)] = -1.0

    destination = goal.copy()
    via = progress < task.waypoints
    if task.waypoints:
        destination[via] = waypoints[np.arange(n)[via], progress[via]]
    over_goal = ~via & (np.linalg.norm(ee[:, :2] - goal, axis=1) < tol_xy)
    lifted = ee[:, 2] > HOVER_Z - 0.02
    target[grasped, :2] = np.where((lifted | over_goal)[grasped, None], destination[grasped], ee[grasped, :2])
    target[grasped, 2] = np.where(over_goal[grasped], CUBE_HALF, HOVER_Z)
    grip[grasped] = np.where(over_goal[grasped] & (ee[grasped, 2] - CUBE_HALF < tol_z), 1.0, -1.0)

    target[placed, :2] = ee[placed, :2]
    target[placed, 2] = HOVER_Z

    velocity = clip_norm(KP * (target - ee), V_MAX)
    return np.column_stack([velocity, grip]).astype(np.float32)


def collect_demos(count, hz, seed, task=EASY, noise_std=None, noise_tau=0.3):
    """Run the expert with temporally correlated velocity noise; return successful episodes.

    The recorded action is the clean expert action at the visited state (DART-style),
    so the policy learns to recover from perturbations. Noise is an Ornstein-Uhlenbeck
    process in continuous time, so its effect does not depend on the control frequency.
    """
    noise_std = task.demo_noise_std if noise_std is None else noise_std
    env = PickPlace(count, hz, seed, task)
    obs = env.reset()
    rng = np.random.default_rng(seed + 1)
    scale = rng.uniform(0.0, 1.0, (count, 1)) * noise_std
    decay = np.exp(-env.dt / noise_tau)
    noise = np.zeros((count, 3))
    max_steps = int(round(task.episode_seconds * hz))
    hold = int(round(HOLD_SECONDS * hz))
    observations, actions = [], []
    success_step = np.full(count, -1)
    for step in range(max_steps):
        action = expert_action(obs, task)
        observations.append(obs)
        actions.append(action)
        noise = noise * decay + np.sqrt(1 - decay ** 2) * rng.standard_normal((count, 3))
        executed = action.copy()
        executed[:, :3] += scale * noise
        obs = env.step(executed)
        newly = env.success & (success_step < 0)
        success_step[newly] = step
        if (success_step >= 0).all() and step >= success_step.max() + hold:
            break
    observations, actions = np.stack(observations, 1), np.stack(actions, 1)
    episodes = []
    for i in np.flatnonzero(success_step >= 0):
        end = min(success_step[i] + hold + 1, observations.shape[1])
        episodes.append((observations[i, :end], actions[i, :end]))
    return episodes, float((success_step >= 0).mean())
