"""Vectorized pick-and-place simulator with a point gripper and a scripted expert.

Dynamics are defined in continuous time; the control frequency only sets the step
size, so episodes at 10 Hz and 100 Hz describe the same physical task.
"""

import numpy as np

CUBE_HALF = 0.02  # cube centre height when resting on the table (m)
HOVER_Z = 0.10
START_Z = 0.15
WORKSPACE = 0.15  # cube and goal xy are sampled in [-WORKSPACE, WORKSPACE]
MIN_SEPARATION = 0.08
V_MAX = 0.25  # end-effector speed limit (m/s)
KP = 5.0  # expert proportional gain (1/s)
GRIP_RATE = 4.0  # aperture change per second (0 closed, 1 open)
GRASP_APERTURE = 0.3  # closing through this aperture near the cube grasps it
RELEASE_APERTURE = 0.5
GRASP_XY = 0.015
GRASP_Z = 0.015
SUCCESS_XY = 0.02
EPISODE_SECONDS = 8.0
HOLD_SECONDS = 0.5  # demos continue this long after success
ACTION_DIM = 4  # vx, vy, vz (m/s), gripper command (>0 open, <=0 close)
OBS_DIM = 10  # ee xyz, aperture, cube xyz, goal xy, grasped


class PickPlace:
    def __init__(self, n, hz, seed):
        self.n, self.hz, self.dt = n, hz, 1.0 / hz
        self.rng = np.random.default_rng(seed)

    def reset(self):
        n, rng = self.n, self.rng
        self.ee = np.column_stack([rng.uniform(-0.05, 0.05, (n, 2)), np.full(n, START_Z)])
        self.aperture = np.ones(n)
        cube = rng.uniform(-WORKSPACE, WORKSPACE, (n, 2))
        goal = rng.uniform(-WORKSPACE, WORKSPACE, (n, 2))
        close = np.linalg.norm(cube - goal, axis=1) < MIN_SEPARATION
        while close.any():
            goal[close] = rng.uniform(-WORKSPACE, WORKSPACE, (close.sum(), 2))
            close = np.linalg.norm(cube - goal, axis=1) < MIN_SEPARATION
        self.cube = np.column_stack([cube, np.full(n, CUBE_HALF)])
        self.goal = goal
        self.grasped = np.zeros(n, bool)
        self.success = np.zeros(n, bool)
        return self.observe()

    def observe(self):
        return np.column_stack([self.ee, self.aperture, self.cube, self.goal, self.grasped]).astype(np.float32)

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        velocity = clip_norm(action[:, :3], V_MAX)
        self.ee = self.ee + velocity * self.dt
        self.ee[:, :2] = np.clip(self.ee[:, :2], -0.25, 0.25)
        self.ee[:, 2] = np.clip(self.ee[:, 2], CUBE_HALF, 0.30)

        previous = self.aperture
        target = (action[:, 3] > 0).astype(np.float64)
        change = np.clip(target - previous, -GRIP_RATE * self.dt, GRIP_RATE * self.dt)
        self.aperture = previous + change

        near = (np.linalg.norm(self.ee[:, :2] - self.cube[:, :2], axis=1) < GRASP_XY) & (
            np.abs(self.ee[:, 2] - self.cube[:, 2]) < GRASP_Z)
        grasp = ~self.grasped & near & (previous > GRASP_APERTURE) & (self.aperture <= GRASP_APERTURE)
        release = self.grasped & (self.aperture > RELEASE_APERTURE)
        self.grasped = (self.grasped | grasp) & ~release
        self.cube[self.grasped] = self.ee[self.grasped]
        self.cube[release, :2] = self.ee[release, :2]
        self.cube[release, 2] = CUBE_HALF

        placed = ~self.grasped & (self.cube[:, 2] <= CUBE_HALF + 1e-9) & (
            np.linalg.norm(self.cube[:, :2] - self.goal, axis=1) < SUCCESS_XY)
        self.success |= placed
        return self.observe()


def clip_norm(vectors, limit):
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors * np.minimum(1.0, limit / np.maximum(norm, 1e-12))


def expert_action(obs):
    """State-feedback expert: approach, descend, grasp, lift, carry, descend, release, retreat."""
    obs = np.asarray(obs, dtype=np.float64)
    ee, aperture, cube, goal = obs[:, 0:3], obs[:, 3], obs[:, 4:7], obs[:, 7:9]
    grasped = obs[:, 9] > 0.5
    n = len(obs)
    target = np.empty((n, 3))
    grip = np.ones(n)
    tol_xy, tol_z = 0.6 * GRASP_XY, 0.6 * GRASP_Z

    on_table = cube[:, 2] <= CUBE_HALF + 1e-6
    placed = ~grasped & on_table & (np.linalg.norm(cube[:, :2] - goal, axis=1) < SUCCESS_XY)
    approach = ~grasped & ~placed
    over_cube = np.linalg.norm(ee[:, :2] - cube[:, :2], axis=1) < tol_xy
    low = np.abs(ee[:, 2] - cube[:, 2]) < tol_z
    target[approach, :2] = cube[approach, :2]
    target[approach, 2] = np.where(over_cube[approach], cube[approach, 2], HOVER_Z)
    grip[approach & over_cube & low & (aperture > GRASP_APERTURE)] = -1.0

    over_goal = np.linalg.norm(ee[:, :2] - goal, axis=1) < tol_xy
    lifted = ee[:, 2] > HOVER_Z - 0.02
    target[grasped, :2] = np.where((lifted | over_goal)[grasped, None], goal[grasped], ee[grasped, :2])
    target[grasped, 2] = np.where(over_goal[grasped], CUBE_HALF, HOVER_Z)
    grip[grasped] = np.where(over_goal[grasped] & (ee[grasped, 2] - CUBE_HALF < tol_z), 1.0, -1.0)

    target[placed, :2] = ee[placed, :2]
    target[placed, 2] = HOVER_Z

    velocity = clip_norm(KP * (target - ee), V_MAX)
    return np.column_stack([velocity, grip]).astype(np.float32)


def collect_demos(count, hz, seed, noise_std=0.05, noise_tau=0.3):
    """Run the expert with temporally correlated velocity noise; return successful episodes.

    The recorded action is the clean expert action at the visited state (DART-style),
    so the policy learns to recover from perturbations. Noise is an Ornstein-Uhlenbeck
    process in continuous time, so its effect does not depend on the control frequency.
    """
    env = PickPlace(count, hz, seed)
    obs = env.reset()
    rng = np.random.default_rng(seed + 1)
    scale = rng.uniform(0.0, 1.0, (count, 1)) * noise_std
    decay = np.exp(-env.dt / noise_tau)
    noise = np.zeros((count, 3))
    max_steps = int(round(EPISODE_SECONDS * hz))
    hold = int(round(HOLD_SECONDS * hz))
    observations, actions = [], []
    success_step = np.full(count, -1)
    for step in range(max_steps):
        action = expert_action(obs)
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
