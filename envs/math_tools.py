"""Geometry shared by motion, lidar and the external escape policy."""

import numpy as np


def point_to_segment_distance(point, start, end):
    """Minimum distance to the closed segment, including coincident endpoints."""
    segment = np.subtract(end, start)
    offset = np.subtract(point, start)
    length_sq = segment @ segment
    if length_sq == 0:
        return np.linalg.norm(offset)
    t = np.clip((offset @ segment) / length_sq, 0.0, 1.0)
    return np.linalg.norm(offset - t * segment)


def is_capture_blocked(hunter_pos, evader_pos, obstacles):
    """Tangency to a physical obstacle blocks capture. No lidar inflation."""
    return any(
        point_to_segment_distance(o.pos, hunter_pos, evader_pos) <= o.radius + 1e-12
        for o in obstacles
    )


def limit(vector, maximum):
    # A pair of finite components can have an unrepresentable Euclidean norm.
    peak = max(abs(vector[0]), abs(vector[1]))
    if peak > maximum:
        direction = vector / peak
        return direction * (maximum / np.hypot(*direction))
    magnitude = np.hypot(*vector)
    return vector if magnitude <= maximum else vector * (maximum / magnitude)


def directions(count):
    angles = np.linspace(0.0, 2 * np.pi, count, endpoint=False)
    return np.column_stack((np.cos(angles), np.sin(angles)))


def laser_distances(agent, rays, bounds, centers, radii):
    """Distance to walls and obstacles, using SCOPE's inflated obstacle circles."""
    to_wall = np.where(rays > 0, bounds - agent.pos, agent.pos)
    wall = np.divide(to_wall, np.abs(rays), out=np.full_like(rays, np.inf),
                     where=np.abs(rays) > 1e-12)
    distances = np.minimum(wall.min(axis=1), agent.laser_range)
    if len(centers):
        delta = centers - agent.pos
        projection = delta @ rays.T
        gap = np.sum(delta ** 2, axis=1) - (radii + agent.radius) ** 2
        disc = projection ** 2 - gap[:, None]
        entry = projection - np.sqrt(np.maximum(disc, 0))
        hit = (projection >= 0) & (disc >= 0)
        distances = np.minimum(distances, np.where(hit, entry, np.inf).min(axis=0))
    return np.maximum(distances, 0)


def contact_fraction(start, end, radius):
    """First penetration along a relative displacement, including fast crossings."""
    movement = end - start
    speed_sq = movement @ movement
    if speed_sq == 0:
        return None
    approach = -start @ movement
    if approach <= 0:
        return None
    closest = start + movement * min(1.0, approach / speed_sq)
    if closest @ closest >= radius ** 2 - 1e-12:
        return None
    gap = start @ start - radius ** 2
    disc = max(0.0, approach ** 2 - speed_sq * gap)
    return max(0.0, (approach - np.sqrt(disc)) / speed_sq)


def nearest_free_position(pos, low, high, centers, radii):
    """Resolve a residual overlap in a box with circular exclusion zones.

    From a point inside the box, the nearest feasible point is on a circle.
    It is either the radial projection or an endpoint of a feasible arc
    (circle/wall or circle/circle intersection).
    """
    distances = np.linalg.norm(centers - pos, axis=1)
    if np.all(distances >= radii - 1e-10):
        return pos

    candidates = []
    for i, (center, radius) in enumerate(zip(centers, radii)):
        normal = (pos - center) / distances[i] if distances[i] else np.array([1.0, 0.0])
        candidates.append(center + radius * normal)
        for axis in (0, 1):
            for wall in (low[axis], high[axis]):
                height_sq = radius**2 - (wall - center[axis])**2
                if height_sq >= 0:
                    for sign in (-1, 1):
                        point = center.copy()
                        point[axis] = wall
                        point[1 - axis] += sign * np.sqrt(height_sq)
                        candidates.append(point)

        for j in range(i):
            delta = centers[j] - center
            distance = np.linalg.norm(delta)
            if not distance or not abs(radius - radii[j]) <= distance <= radius + radii[j]:
                continue
            direction = delta / distance
            along = (distance**2 + radius**2 - radii[j]**2) / (2 * distance)
            base = center + along * direction
            offset = np.array([-direction[1], direction[0]]) * np.sqrt(max(0, radius**2 - along**2))
            candidates.extend((base + offset, base - offset))

    points = np.clip(candidates, low, high)
    gaps = np.linalg.norm(points[:, None, :] - centers, axis=2) - radii
    valid = points[np.all(gaps >= -1e-10, axis=1)]
    if not len(valid):
        raise RuntimeError("No collision-free position available in this scene")
    return valid[np.linalg.norm(valid - pos, axis=1).argmin()]
