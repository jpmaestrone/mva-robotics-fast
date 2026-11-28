"""Vectorized curve-tracing task: a point end effector follows a random smooth path in the plane.

The task is built so that success depends on the shape of every action chunk, which is
what the FAST paper's argument is about:
- the reference path is a uniform cubic B-spline in time, so the expert's velocities vary
  continuously, with no speed saturation, phase switches or gripper;
- an episode succeeds only if the end effector stays within a tube around the moving
  reference point for the whole episode;
- with `obstacle=True`, a pillar sits just inside the path's sharpest turn, so a policy that
  lags and cuts that corner hits it;
- with `gates=k`, k pairs of pillars flank the path at its sharpest turns, leaving a narrow
  passage, so a policy must be precise on both sides of the curve, not only on the inside.

As in `sim.py`, dynamics are defined in continuous time and the control frequency only
sets the step size.
"""

from dataclasses import dataclass

import numpy as np

SEGMENT_SECONDS = 0.4  # time between B-spline knots
WINDOW = 7  # control points in the observation: enough to define any 1 s chunk ahead
KP = 5.0  # expert feedback gain (1/s)
V_LIMIT = 0.8  # end-effector speed limit (m/s); the expert stays well below it
STEP_STD = 0.06  # std of each control-point increment per axis (m)
MEAN_REVERSION = 0.15  # pulls control points back towards the origin
OBSTACLE_RADIUS = 0.02
OBSTACLE_EARLIEST = 1.0  # seconds; the pillar's turn is not at the very start
OBSTACLE_LATEST_MARGIN = 0.5  # nor in the last half second
EXTRA_DEMO_SECONDS = 1.0  # demos run one chunk past the episode so every chunk has expert actions
DENSE_HZ = 200  # resolution for placing the pillar and drawing reference curves
GATE_SEPARATION = 1.2  # seconds between gates along the path


@dataclass(frozen=True)
class TraceTask:
    name: str
    episode_seconds: float = 6.0
    execute_seconds: float = 0.5
    demo_noise_std: float = 0.03  # maximum OU velocity noise in demos (m/s); scaled per episode
    fast_scale: float = 40.0  # codec-only tracking error below 1 mm at 10-100 Hz (0.7 mm at 10 Hz)
    tube: float = 0.02  # maximum allowed distance to the moving reference point (m)
    obstacle: bool = False
    clearance: float = 0.01  # gap between the reference path and the pillar's surface (m)
    gates: int = 0  # pairs of pillars flanking the path
    gate_clearance: float = 0.007  # gap between the reference path and each gate pillar's surface (m)
    # Codec normalization over the full training range: with 1st-99th percentile bounds, naive bins clip
    # the fastest moments and fail 6-16% of episodes even on the expert's own plans.
    bounds_percentile: float = 0.0
    action_dim = 2  # vx, vy (m/s)
    gripper_dim = None

    @property
    def pillar_count(self):
        return (1 if self.obstacle else 0) + 2 * self.gates

    @property
    def obs_dim(self):
        # phase within the current segment, WINDOW control points relative to the end effector, pillars relative
        return 1 + 2 * WINDOW + 2 * self.pillar_count


TASKS = {
    "trace": TraceTask("trace"),
    "trace-obstacle": TraceTask("trace-obstacle", obstacle=True),
    "trace-gates": TraceTask("trace-gates", gates=2),
}


def basis(u):
    """Uniform cubic B-spline weights and their derivatives with respect to u, shape (..., 4)."""
    u2, u3 = u * u, u * u * u
    weights = np.stack([(1 - u) ** 3, 3 * u3 - 6 * u2 + 4, -3 * u3 + 3 * u2 + 3 * u + 1, u3], -1) / 6
    slopes = np.stack([-3 * (1 - u) ** 2, 9 * u2 - 12 * u, -9 * u2 + 6 * u + 3, 3 * u2], -1) / 6
    curvature = np.stack([6 * (1 - u), 18 * u - 12, -18 * u + 6, 6 * u], -1) / 6
    return weights, slopes, curvature


def segment(t):
    s = np.asarray(t, dtype=np.float64) / SEGMENT_SECONDS
    index = np.floor(s + 1e-9).astype(np.int64)
    return index, np.clip(s - index, 0.0, 1.0)


def evaluate(points, t):
    """Position, velocity and acceleration of each env's curve at times t (n,) or (n, m)."""
    t = np.asarray(t, dtype=np.float64)
    squeeze = t.ndim == 1
    t = t[:, None] if squeeze else t
    index, u = segment(t)
    n = len(points)
    gathered = points[np.arange(n)[:, None, None], index[..., None] + np.arange(4)]  # (n, m, 4, 2)
    w, dw, ddw = basis(u)
    position = np.einsum("nmj,nmjd->nmd", w, gathered)
    velocity = np.einsum("nmj,nmjd->nmd", dw, gathered) / SEGMENT_SECONDS
    acceleration = np.einsum("nmj,nmjd->nmd", ddw, gathered) / SEGMENT_SECONDS ** 2
    if squeeze:
        return position[:, 0], velocity[:, 0], acceleration[:, 0]
    return position, velocity, acceleration


def control_point_count(task):
    return int(np.ceil((task.episode_seconds + EXTRA_DEMO_SECONDS + 1.0) / SEGMENT_SECONDS)) + WINDOW + 1


def sample_curves(rng, n, count):
    points = np.empty((n, count, 2))
    points[:, 0] = rng.uniform(-0.05, 0.05, (n, 2))
    for k in range(1, count):
        points[:, k] = (1 - MEAN_REVERSION) * points[:, k - 1] + STEP_STD * rng.standard_normal((n, 2))
    return points


def turn_geometry(points, task):
    """Dense curve samples with the strength and direction of each turn, inside the allowed time window."""
    n = len(points)
    times = np.arange(0, task.episode_seconds + 1e-9, 1 / DENSE_HZ)
    position, velocity, acceleration = evaluate(points, np.broadcast_to(times, (n, len(times))))
    speed = np.maximum(np.linalg.norm(velocity, axis=-1), 1e-9)
    tangent = velocity / speed[..., None]
    normal_acceleration = acceleration - np.sum(acceleration * tangent, -1, keepdims=True) * tangent
    strength = np.linalg.norm(normal_acceleration, axis=-1)  # how fast the velocity turns
    window = (times >= OBSTACLE_EARLIEST) & (times <= task.episode_seconds - OBSTACLE_LATEST_MARGIN)
    return times, position, normal_acceleration, strength, window


def place_gates(points, task):
    """task.gates pairs of pillars flanking each curve at its sharpest turns, shape (n, 2 * gates, 2).

    Gates are at least GATE_SEPARATION apart in time, and every pillar keeps gate_clearance from
    the whole path. NaN where the curve has no such set of turns.
    """
    n = len(points)
    times, position, normal_acceleration, strength, window = turn_geometry(points, task)
    reach = OBSTACLE_RADIUS + task.gate_clearance
    centres = np.full((n, 2 * task.gates, 2), np.nan)
    for i in range(n):
        candidates = np.flatnonzero(window)
        candidates = candidates[np.argsort(-strength[i, candidates])][:200]
        chosen = []
        for k in candidates:
            if any(abs(times[k] - times[j]) < GATE_SEPARATION for j in chosen):
                continue
            inward = normal_acceleration[i, k] / max(strength[i, k], 1e-9)
            pair = position[i, k] + reach * np.stack([inward, -inward])
            gaps = np.linalg.norm(position[i][None] - pair[:, None], axis=-1).min(1)
            if np.all(gaps >= reach - 1e-4):
                centres[i, 2 * len(chosen):2 * len(chosen) + 2] = pair
                chosen.append(k)
                if len(chosen) == task.gates:
                    break
        if len(chosen) < task.gates:
            centres[i] = np.nan
    return centres


def place_pillars(points, task):
    """Pillar centre just inside each curve's sharpest turn; NaN where no turn gives enough clearance."""
    n = len(points)
    times, position, normal_acceleration, strength, window = turn_geometry(points, task)
    reach = OBSTACLE_RADIUS + task.clearance
    centres = np.full((n, 2), np.nan)
    for i in range(n):
        candidates = np.flatnonzero(window)
        candidates = candidates[np.argsort(-strength[i, candidates])][:40]
        for k in candidates:
            inward = normal_acceleration[i, k] / max(strength[i, k], 1e-9)
            centre = position[i, k] + reach * inward
            if np.min(np.linalg.norm(position[i] - centre, axis=-1)) >= reach - 1e-4:
                centres[i] = centre
                break
    return centres


def clip_norm(vectors, limit):
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors * np.minimum(1.0, limit / np.maximum(norm, 1e-12))


class Trace:
    def __init__(self, n, hz, seed, task):
        self.n, self.hz, self.dt, self.task = n, hz, 1.0 / hz, task
        self.rng = np.random.default_rng(seed)
        self.end_step = int(round(task.episode_seconds * hz))

    def reset(self):
        n, rng, task = self.n, self.rng, self.task
        count = control_point_count(task)
        self.points = sample_curves(rng, n, count)
        self.obstacle = self.place(self.points)
        bad = np.isnan(self.obstacle).any((1, 2))
        while bad.any():
            self.points[bad] = sample_curves(rng, int(bad.sum()), count)
            self.obstacle[bad] = self.place(self.points[bad])
            bad = np.isnan(self.obstacle).any((1, 2))
        self.step_index = 0
        self.ee = evaluate(self.points, np.zeros(n))[0]
        self.error_sum, self.error_max = np.zeros(n), np.zeros(n)
        self.violated = np.zeros(n, bool)
        self.collided = np.zeros(n, bool)
        self.success = np.zeros(n, bool)
        return self.observe()

    def place(self, points):
        """All pillar centres, shape (n, pillar_count, 2)."""
        parts = [np.zeros((len(points), 0, 2))]
        if self.task.obstacle:
            parts.append(place_pillars(points, self.task)[:, None])
        if self.task.gates:
            parts.append(place_gates(points, self.task))
        return np.concatenate(parts, 1)

    @property
    def time(self):
        return self.step_index * self.dt

    def reference(self):
        return evaluate(self.points, np.full(self.n, self.time))[0]

    def observe(self):
        index, u = segment(np.full(self.n, self.time))
        window = self.points[np.arange(self.n)[:, None], index[:, None] + np.arange(WINDOW)] - self.ee[:, None]
        parts = [u[:, None], window.reshape(self.n, -1)]
        if self.task.pillar_count:
            parts.append((self.obstacle - self.ee[:, None]).reshape(self.n, -1))
        return np.concatenate(parts, 1).astype(np.float32)

    def step(self, action):
        velocity = clip_norm(np.asarray(action, dtype=np.float64)[:, :2], V_LIMIT)
        self.ee = self.ee + velocity * self.dt
        self.step_index += 1
        if self.step_index <= self.end_step:
            error = np.linalg.norm(self.ee - self.reference(), axis=1)
            self.error_sum += error
            self.error_max = np.maximum(self.error_max, error)
            self.violated |= error > self.task.tube
            if self.task.pillar_count:
                self.collided |= (np.linalg.norm(self.ee[:, None] - self.obstacle, axis=-1) < OBSTACLE_RADIUS).any(1)
            if self.step_index == self.end_step:
                self.success = ~self.violated & ~self.collided
        return self.observe()

    def expert(self, obs):
        return expert_action(obs, self.task, self.dt)

    def trace_row(self, count):
        return np.concatenate([self.ee[:count], self.reference()[:count]], 1)

    def render_info(self, count):
        times = np.arange(0, self.task.episode_seconds + 1e-9, 1 / DENSE_HZ)
        reference = evaluate(self.points[:count], np.broadcast_to(times, (count, len(times))))[0]
        return {"kind": "trace", "reference": reference, "obstacle_xy": self.obstacle[:count],
                "obstacle_radius": OBSTACLE_RADIUS, "tube": self.task.tube}

    def extra_metrics(self):
        steps = max(1, min(self.step_index, self.end_step))
        return {"tracking_error_mean_mm": float(np.mean(self.error_sum / steps) * 1000),
                "tracking_error_max_mm": float(np.mean(self.error_max) * 1000),
                "tube_violation_rate": float(self.violated.mean())}


def window_position(window, s):
    """Curve position at s segments past the start of the window's first segment (0 <= s < WINDOW - 3)."""
    index = np.minimum(np.floor(s + 1e-9).astype(np.int64), WINDOW - 4)
    weights = basis(np.clip(s - index, 0.0, 1.0))[0]
    gathered = window[np.arange(len(window))[:, None], index[:, None] + np.arange(4)]
    return np.einsum("nj,njd->nd", weights, gathered)


def expert_action(obs, task, dt):
    """Feedforward along the reference plus proportional feedback, from the observation and the step size.

    The feedforward term is the reference's exact displacement over the next step divided by dt,
    so a velocity held for one step lands on the reference at every control frequency.
    """
    obs = np.asarray(obs, dtype=np.float64)
    u, window = obs[:, 0], obs[:, 1:1 + 2 * WINDOW].reshape(len(obs), WINDOW, 2)
    now = window_position(window, u)  # reference minus end effector
    ahead = window_position(window, u + dt / SEGMENT_SECONDS)
    return clip_norm((ahead - now) / dt + KP * now, V_LIMIT).astype(np.float32)


def make_env(n, hz, seed, task):
    return Trace(n, hz, seed, task)


def collect_demos(count, hz, seed, task, noise_std=None, noise_tau=0.3):
    """Expert with Ornstein-Uhlenbeck velocity noise; records the clean expert action (DART-style).

    Episodes that leave the tube or hit the pillar are dropped. Demos continue one chunk past
    the episode end so that chunks starting near the end still contain expert actions.
    """
    noise_std = task.demo_noise_std if noise_std is None else noise_std
    env = Trace(count, hz, seed, task)
    obs = env.reset()
    rng = np.random.default_rng(seed + 1)
    scale = rng.uniform(0.0, 1.0, (count, 1)) * noise_std
    decay = np.exp(-env.dt / noise_tau)
    noise = np.zeros((count, 2))
    observations, actions = [], []
    for _ in range(int(round((task.episode_seconds + EXTRA_DEMO_SECONDS) * hz))):
        action = expert_action(obs, task, env.dt)
        observations.append(obs)
        actions.append(action)
        noise = noise * decay + np.sqrt(1 - decay ** 2) * rng.standard_normal((count, 2))
        obs = env.step(action + scale * noise)
    observations, actions = np.stack(observations, 1), np.stack(actions, 1)
    episodes = [(observations[i], actions[i]) for i in np.flatnonzero(env.success)]
    return episodes, float(env.success.mean())
