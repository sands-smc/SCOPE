"""The original SCOPE escape rule, evaluated entirely from an observation."""

import numpy as np

from envs.math_tools import directions, limit


_DIRECTIONS = directions(16)
_EPS = 1e-6


def _unit(vector):
    norm = np.linalg.norm(vector)
    return vector / norm if norm > _EPS else np.zeros_like(vector)


def evader_policy(obs):
    """Return one physical acceleration, shaped (1, 2). No world access."""
    pos = obs["position"]
    bounds = obs["bounds"]
    threat = np.zeros(len(_DIRECTIONS))

    def add_threat(delta, distance, weight):
        if distance < obs["d_escape"]:
            strength = min(1.0, weight / (distance ** 2 + _EPS))
            threat[:] += strength * np.clip(_DIRECTIONS @ (delta / distance), 0.0, 1.0)

    for hunter in obs["hunter_positions"]:
        delta = hunter - pos
        add_threat(delta, max(np.linalg.norm(delta), _EPS), 0.1)

    centers, radii = obs["obstacle_positions"], obs["obstacle_radii"]
    for center, radius in zip(centers, radii):
        delta = center - pos
        add_threat(delta, max(np.linalg.norm(delta) - radius, 0.01), 0.02)

    for axis in range(2):
        for wall in (0.0, bounds[axis]):
            delta = np.zeros(2)
            delta[axis] = wall - pos[axis]
            add_threat(delta, max(abs(delta[axis]), 0.01), 0.03)

    threat = np.sqrt(threat)
    total = threat.sum() + _EPS
    if threat.min() > 0.5:
        acceleration = -0.5 * obs["velocity"]
    else:
        away = -_unit(np.sum(_DIRECTIONS * threat[:, None], axis=0))
        escape = 0.6 * _DIRECTIONS[threat.argmin()] + 0.4 * away
        tangent = _unit(np.array([-escape[1], escape[0]]))
        theta = 0.1 + 0.3 * total / len(threat)
        escape = _unit((1 - theta) * escape + theta * tangent)
        magnitude = obs["max_acceleration"] / (1 + np.exp(-5 * (total - 1)))
        acceleration = escape * magnitude * 0.5

        for center, radius in zip(centers, radii):
            delta = pos - center
            distance = np.linalg.norm(delta) - radius - obs["radius"]
            if distance < obs["laser_range"]:
                force = 0.03 / (1 + np.exp(10 * (distance - 0.5)))
                acceleration += delta / max(distance, _EPS) * force

    for axis in range(2):
        if pos[axis] < 1.0:
            acceleration[axis] += 0.03 / (pos[axis] + _EPS)
        elif pos[axis] > bounds[axis] - 1.0:
            acceleration[axis] -= 0.03 / (bounds[axis] - pos[axis] + _EPS)

    return limit(acceleration, obs["max_acceleration"])[None, :]
