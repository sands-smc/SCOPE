"""Disc dynamics in world coordinates. All agents move simultaneously."""

from itertools import combinations

import numpy as np

from .math_tools import limit, nearest_free_position


class Agent:
    def __init__(self, name, params, laser):
        self.name = name
        self.radius = params["radius"]
        self.max_speed = params["max_speed"]
        self.max_acceleration = params["max_acceleration"]
        self.laser_range = laser["laser_range"]
        self.lasers = np.full(laser["num_lasers"], self.laser_range, dtype=float)
        self.pos = np.zeros(2)
        self.vel = np.zeros(2)
        self.last_pos = np.zeros(2)
        self.preview_pos = np.zeros(2)
        self.history = []

    def reset(self, position):
        self.pos[:] = self.last_pos[:] = self.preview_pos[:] = position
        self.vel.fill(0)
        self.history = [self.pos.copy()]

    def preview(self, acceleration, dt):
        self.last_pos[:] = self.pos
        acceleration = limit(acceleration, self.max_acceleration)
        self.vel[:] = limit(self.vel + acceleration * dt, self.max_speed)
        self.preview_pos[:] = self.pos + self.vel * dt

    def commit(self):
        self.pos[:] = self.preview_pos
        self.history.append(self.pos.copy())


class Hunter(Agent):
    def __init__(self, index, cfg):
        super().__init__(f"hunter_{index}", cfg["hunter"], cfg["laser"])
        self.obs_radius = cfg["hunter"]["obs_radius"]
        self.interference_radius = cfg["interference"]["radius"]
        self.interference_strength = cfg["interference"]["strength"]


class Evader(Agent):
    def __init__(self, cfg):
        super().__init__("evader_0", cfg["evader"], cfg["laser"])
        self.d_escape = cfg["evader"]["d_escape"]
        self.max_interference = cfg["interference"]["max_interference"]
        self.decay_rate = cfg["interference"]["decay_rate"]
        self.interference = 0.0

    def reset(self, position):
        super().reset(position)
        self.interference = 0.0


class Obstacle:
    def __init__(self, index):
        self.name = f"obstacle_{index}"
        self.pos = np.zeros(2)
        self.last_pos = np.zeros(2)
        self.vel = np.zeros(2)
        self.radius = 0.0

    def advance(self, dt, bounds):
        self.last_pos[:] = self.pos
        self.pos += self.vel * dt
        for axis, extent in enumerate(bounds):
            if self.pos[axis] < self.radius:
                self.pos[axis] = self.radius
                self.vel[axis] = abs(self.vel[axis])
            elif self.pos[axis] > extent - self.radius:
                self.pos[axis] = extent - self.radius
                self.vel[axis] = -abs(self.vel[axis])


def _separation(delta, radius):
    distance = np.hypot(*delta)
    if distance >= radius - 1e-10:
        return None
    if distance == 0:
        return np.array([radius, 0.0])
    return delta * ((radius - distance) / distance)


def _resolve_pinned_agents(agents, obstacles, bounds, pairs, flags):
    """Finish simultaneous contacts when alternating corrections stall."""
    def project(agent, peers=()):
        centers = [o.pos for o in obstacles] + [p.preview_pos for p in peers]
        radii = [agent.radius + o.radius for o in obstacles]
        radii.extend(agent.radius + p.radius for p in peers)
        low = np.full(2, agent.radius)
        high = bounds - agent.radius
        point = np.clip(agent.preview_pos, low, high)
        if not centers:
            return point
        return nearest_free_position(point, low, high, np.array(centers), np.array(radii))

    # Walls and obstacles cannot yield. First respect these constraints alone
    # so a pinned agent is not moved through a neighbor that could move away.
    for i, agent in enumerate(agents):
        if flags[i].any():
            agent.preview_pos[:] = project(agent)

    for i, j in pairs:
        a, b = agents[i], agents[j]
        if np.linalg.norm(a.preview_pos - b.preview_pos) >= a.radius + b.radius - 1e-10:
            continue
        _flag(flags, i, j)
        # Each candidate clears every other agent as well as the fixed
        # constraints. Choose the smaller displacement independently of ID.
        choices = []
        for agent in (a, b):
            point = project(agent, [peer for peer in agents if peer is not agent])
            choices.append((np.linalg.norm(point - agent.preview_pos), agent, point))
        _, agent, point = min(choices, key=lambda choice: choice[0])
        agent.preview_pos[:] = point


# Contact distances are in world units, times in simulation units.
_GAP = 1e-10
_SPEED = 1e-12
_WALLS = (("left", "right"), ("bottom", "top"))


def _flag(flags, i, other):
    """Coalesce all solver visits into the two public per-agent flags."""
    if flags is None:  # Exact end-of-step tangency, with no penetration this step.
        return
    if isinstance(other, str):
        flags[i, 0] = True
    else:
        flags[i, 1] = flags[other, 1] = True


def _normal_speed(v, normal, speed, maximum):
    """Set the normal component first. Only cap tangent if the speed ball binds."""
    tangent = v - (v @ normal) * normal
    speed = min(maximum, max(-maximum, speed))
    budget = maximum * maximum - speed * speed
    length_sq = tangent @ tangent
    if length_sq > budget:
        tangent *= np.sqrt(budget / length_sq)
    v[:] = tangent + speed * normal


def _coupled_normals(contacts, velocity, agents):
    """Finish slowly converging, nearly parallel constraints with a joint impulse.

    Each row measures one relative normal velocity. Accept the minimum-change
    solution only if no contact pulls, all constraints hold and speeds fit.
    """
    count = len(agents)
    rows = np.zeros((len(contacts), count, 2))
    target = np.zeros(len(contacts))
    for k, (i, j, normal) in enumerate(contacts):
        rows[k, i] = normal
        if not isinstance(j, str):
            if j < count:
                rows[k, j] = -normal
            else:
                target[k] = velocity[j] @ normal
    matrix = rows.reshape(len(contacts), -1)
    initial = velocity[:count].ravel()
    residual = target - matrix @ initial
    active = residual >= -_SPEED
    jacobian = matrix[active]
    impulses = np.linalg.lstsq(jacobian @ jacobian.T, residual[active], rcond=None)[0]
    candidate = initial + jacobian.T @ impulses
    if (np.any(impulses < -_SPEED) or np.any(matrix @ candidate < target - _SPEED)
            or any(np.linalg.norm(v) > a.max_speed for a, v in zip(agents, candidate.reshape(-1, 2)))):
        return
    candidate[np.abs(candidate) < 1e-15] = 0.
    velocity[:count] = candidate.reshape(-1, 2)


def _respond(contacts, velocity, agents, obstacles, flags):
    """Project closing velocities at one instant. No new acceleration or elapsed time."""
    count = len(agents)
    for iteration in range(128):
        if iteration == 8:
            _coupled_normals(contacts, velocity, agents)
        if iteration:
            previous = velocity[:count].copy()
        changed = False
        for i, j, normal in contacts:
            vi = velocity[i]
            if isinstance(j, str):
                # Walls remove only the velocity pointing out of bounds.
                speed = vi @ normal
                if speed >= 0:
                    continue
                vi -= speed * normal
                if speed >= -_SPEED:
                    continue
                _flag(flags, i, j)
            else:
                vj = velocity[j]
                approach = (vi - vj) @ normal
                if approach >= -_SPEED:
                    continue
                if j < count:
                    common = .5 * ((vi + vj) @ normal)
                    cap = min(agents[i].max_speed, agents[j].max_speed)
                    common = min(cap, max(-cap, common))
                    _normal_speed(vi, normal, common, agents[i].max_speed)
                    _normal_speed(vj, normal, common, agents[j].max_speed)
                    _flag(flags, i, j)
                else:
                    _normal_speed(vi, normal, vj @ normal, agents[i].max_speed)
                    _flag(flags, i, obstacles[j - count].name)
            changed = True
        if not changed:
            return True
        if iteration and np.array_equal(velocity[:count], previous):
            break  # a driven disc and a wall can impose incompatible velocities
    return False


def _first_hit(p, v, duration, edges, radii, bounds):
    """Earliest entering intersection among swept discs and walls."""
    i, j, radius = edges
    start = p[i] - p[j]
    delta = (v[i] - v[j]) * duration
    # A stationary or separating pair cannot enter. Ignore a purely grazing touch.
    approach = -np.einsum("ij,ij->i", start, delta)
    speed_sq = np.einsum("ij,ij->i", delta, delta)
    gap = np.einsum("ij,ij->i", start, start) - radius**2
    disc = approach**2 - speed_sq * gap
    valid = (approach > 0) & (disc > 1e-12 * speed_sq)
    fraction = 1.
    endpoint = False
    if valid.any():
        # Rationalized smaller root avoids cancellation at near-zero time.
        t = gap[valid] / (approach[valid] + np.sqrt(disc[valid]))
        first = float(t.min())
        endpoint = abs(first - 1.) <= 1e-12
        fraction = max(0., min(1., first))

    points = p[:len(radii)]
    motion = v[:len(radii)] * duration
    end = points + motion
    low, high = radii[:, None], bounds - radii[:, None]
    clipped = np.clip(end, low, high)
    outside = (end != clipped) & (np.abs(motion) > _SPEED * duration)
    if outside.any():
        times = (clipped[outside] - points[outside]) / motion[outside]
        fraction = max(0., min(fraction, float(times.min())))
    return duration * fraction, endpoint


def _contacts(p, edges, radii, bounds):
    i, j, radius = edges
    delta = p[i] - p[j]
    distance = np.linalg.norm(delta, axis=1)
    contacts = [(int(i[k]), int(j[k]), delta[k] / distance[k])
                for k in np.flatnonzero((distance <= radius + _GAP) & (distance > 0))]
    points = p[:len(radii)]
    for side, gap in enumerate((points - radii[:, None], bounds - radii[:, None] - points)):
        for index, axis in np.argwhere(gap <= _GAP):
            normal = np.zeros(2)
            normal[axis] = 1 - 2 * side
            contacts.append((int(index), _WALLS[axis][side], normal))
    return contacts


def _advance_segment(p, v, duration, edges, radii, bounds, agents, obstacles, flags):
    """Move on a shared clock until the next obstacle endpoint or boundary stop."""
    for _ in range(32):
        hit, endpoint = _first_hit(p, v, duration, edges, radii, bounds)
        p += v * hit
        duration -= hit
        if duration <= 1e-13:
            if endpoint:
                # No remaining penetration to flag, but the velocity for the
                # next step must already respect the new contact normal.
                contacts = _contacts(p, edges, radii, bounds)
                _respond(contacts, v, agents, obstacles, None)
            return
        contacts = _contacts(p, edges, radii, bounds)
        if not contacts:
            break
        before = v.copy()
        if not _respond(contacts, v, agents, obstacles, flags):
            # A squeeze may have no instantaneous solution. Do not commit the
            # last iteration's arbitrary impulse. Continue sweeping other pairs.
            pinned = set()
            for a, b, normal in contacts:
                relative = v[a] if isinstance(b, str) else v[a] - v[b]
                if relative @ normal < -_SPEED:
                    pinned.add(a)
            # Only discard impulses in the infeasible connected component.
            for _ in range(len(agents)):
                for a, b, _normal in contacts:
                    if not isinstance(b, str) and b < len(agents) and (a in pinned or b in pinned):
                        pinned.update((a, b))
            for a in pinned:
                v[a] = before[a]
            i, j, radius = edges
            keep = np.ones(len(i), dtype=bool)
            for a, b, normal in contacts:
                if a not in pinned:
                    continue
                if not isinstance(b, str):
                    keep &= (i != a) | (j != b)
                else:
                    v[a] -= min(0., v[a] @ normal) * normal
            edges = i[keep], j[keep], radius[keep]
    # Incompatible instantaneous constraints (e.g. opposing moving obstacles).
    # Leave residual overlap to the existing bounded geometric projection.
    p += v * duration


def _finish_positions(agents, obstacles, bounds, pairs, flags):
    """Resolve residual overlap after crowded or infeasible contacts."""
    for iteration in range(32):
        changed = False
        for i, agent in enumerate(agents):
            pos = agent.preview_pos
            for obstacle in obstacles:
                radius = agent.radius + obstacle.radius
                shift = _separation(pos - obstacle.pos, radius)
                if shift is not None:
                    pos += shift
                    _flag(flags, i, obstacle.name)
                    changed = True
            for axis, extent in enumerate(bounds):
                clipped = min(max(pos[axis], agent.radius), extent - agent.radius)
                if clipped != pos[axis]:
                    if abs(pos[axis] - clipped) > _SPEED:
                        _flag(flags, i, _WALLS[axis][int(pos[axis] > clipped)])
                        agent.vel[axis] = 0
                        changed = True
                    pos[axis] = clipped
        for i, j in pairs:
            a, b = agents[i], agents[j]
            radius = a.radius + b.radius
            shift = _separation(a.preview_pos - b.preview_pos, radius)
            if shift is not None:
                a.preview_pos += shift / 2
                b.preview_pos -= shift / 2
                _flag(flags, i, j)
                changed = True
        if not changed:
            return iteration > 0
    _resolve_pinned_agents(agents, obstacles, bounds, pairs, flags)
    return True


def resolve_collisions(agents, obstacles, bounds, dt):
    """Sweep each step once with inelastic, frictionless circular contacts."""
    n = len(agents)
    flags = np.zeros((n, 2), dtype=bool)
    radii = np.array([a.radius for a in agents])
    bodies = agents + obstacles
    i, j = np.triu_indices(len(bodies), 1)
    i, j = i[i < n], j[i < n]
    sizes = np.array([b.radius for b in bodies])
    edges = i, j, sizes[i] + sizes[j]
    p = np.array([a.last_pos for a in bodies])
    v = np.array([a.vel for a in bodies])

    # Obstacle.advance has already clamped and reflected each coordinate.
    # Replay only the actual path to the clamp, without moving the obstacle again.
    stops = []
    for k, obstacle in enumerate(obstacles, n):
        travel = obstacle.pos - obstacle.last_pos
        for axis in (0, 1):
            if travel[axis] * v[k, axis] < 0:
                v[k, axis] *= -1
                stops.append((min(dt, travel[axis] / v[k, axis]), k, axis))
            elif travel[axis] == 0:
                v[k, axis] = 0
    elapsed = 0.
    for end, k, axis in sorted(stops):
        if end > elapsed:
            _advance_segment(p, v, end - elapsed, edges, radii, bounds, agents, obstacles, flags)
        v[k, axis] = 0
        elapsed = end
    if dt > elapsed:
        _advance_segment(p, v, dt - elapsed, edges, radii, bounds, agents, obstacles, flags)

    for k, agent in enumerate(agents):
        agent.preview_pos[:] = p[k]
        agent.vel[:] = v[k]
    if _finish_positions(agents, obstacles, bounds, list(combinations(range(n), 2)), flags):
        # After geometric projection, enforce the new contact normals, not the
        # infeasible normals at the old position.
        p[:n] = [a.preview_pos for a in agents]
        v[:n] = [a.vel for a in agents]
        contacts = _contacts(p, edges, radii, bounds)
        if _respond(contacts, v, agents, obstacles, flags):
            for agent, speed in zip(agents, v):
                agent.vel[:] = speed
    for agent in agents:
        agent.commit()
    return flags
