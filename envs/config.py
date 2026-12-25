"""Shared configuration for the two-dimensional pursuit environment."""

import math
from pathlib import Path

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def _number(value, path, *, allow_inf=False):
    if type(value) not in (int, float) or not (
        math.isfinite(value) or (allow_inf and value == math.inf)
    ):
        raise ValueError(f"{path} must be a number in the supported range")


def _positive(value, path):
    _number(value, path)
    if value <= 0:
        raise ValueError(f"{path} must be positive")


def _nonnegative(value, path):
    _number(value, path, allow_inf=path == "hunter.obs_radius")
    if value < 0:
        raise ValueError(f"{path} must be nonnegative")


def _count(value, path):
    minimum = 0 if path == "obstacle.count" else 1
    if type(value) is not int or value < minimum:
        raise ValueError(f"{path} must be an integer >= {minimum}")


def _interval(value, path):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{path} must be a [minimum, maximum] pair")
    for item in value:
        _nonnegative(item, path)
    if value[0] > value[1]:
        raise ValueError(f"{path} minimum exceeds maximum")


_SPAWN = dict(count=_count, spawn_x=_interval, spawn_y=_interval)
_AGENT = dict(**_SPAWN, radius=_positive, max_speed=_positive, max_acceleration=_positive)
_SCHEMA = {
    "environment": dict(length=_positive, width=_positive, time_step=_positive, max_steps=_count),
    "hunter": dict(**_AGENT, obs_radius=_nonnegative),
    "evader": dict(**_AGENT, d_escape=_positive),
    "obstacle": dict(**_SPAWN, radius_range=_interval, speed=_nonnegative),
    "laser": dict(num_lasers=_count, laser_range=_positive),
    "interference": dict(radius=_positive, strength=_positive, min_hunters=_count,
                         max_interference=_positive, decay_rate=_nonnegative),
    "reward": dict(obstacle_collision=_number, agent_collision=_number, first_discovery=_number,
                   distance_decay=_nonnegative, capture_success=_number, time_penalty=_number),
}


def validate_config(cfg):
    if not isinstance(cfg, dict):
        raise ValueError("The configuration must be a mapping")
    for section, fields in _SCHEMA.items():
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f"Missing or invalid configuration section: {section}")
        for name, check in fields.items():
            path = f"{section}.{name}"
            if name not in cfg[section]:
                raise ValueError(f"Missing configuration field: {path}")
            check(cfg[section][name], path)

    if cfg["evader"]["count"] != 1:
        raise ValueError("evader.count must be 1 for single-evader pursuit")
    if cfg["interference"]["decay_rate"] > 1:
        raise ValueError("interference.decay_rate must be in [0, 1]")
    if cfg["interference"]["min_hunters"] > cfg["hunter"]["count"]:
        raise ValueError("interference.min_hunters exceeds hunter.count")
    if cfg["obstacle"]["radius_range"][0] <= 0:
        raise ValueError("obstacle.radius_range must be positive")

    world = cfg["environment"]
    for section in ("hunter", "evader", "obstacle"):
        params = cfg[section]
        if not params["count"]:
            continue
        for key, extent in (("spawn_x", "length"), ("spawn_y", "width")):
            if params[key][1] > world[extent]:
                raise ValueError(f"{section}.{key} exceeds environment.{extent}")
        radius_key = "radius_range" if section == "obstacle" else "radius"
        radius = params[radius_key][1] if section == "obstacle" else params[radius_key]
        if 2 * radius > min(world["length"], world["width"]):
            raise ValueError(f"{section}.{radius_key} does not fit in the map")


def load_config(path=DEFAULT_CONFIG):
    with Path(path).open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    validate_config(cfg)
    return cfg
