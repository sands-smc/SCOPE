"""Replay the 2D pursuit dynamics in the interactive MuJoCo viewer."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
from xml.etree import ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from trainer.scope.pursuit import add_evaluation_args, evaluation_setup, read_config, run_episode


def scene_xml(env, scale):
    """Reuse the existing aircraft and obstacle templates without temporary XML files."""
    base = PROJECT_ROOT / "crazyfile"
    root = ET.parse(base / "scene.xml").getroot()
    drone = ET.parse(base / "cf2.xml").getroot()
    root.remove(root.find("include"))
    # Only visual assets are needed. The standalone drone's actuators, extra
    # body and fixed-length keyframe do not belong to this multi-agent scene.
    for tag in ("compiler", "default", "asset"):
        root.insert(0, drone.find(tag))
    root.find("compiler").set("meshdir", str(base / "assets"))
    world = root.find("worldbody")
    hunter = world.find("body[@name='hunter0']")
    evader = world.find("body[@name='target_cf']")
    obstacle = world.find("body[@name='obs0']")
    for body in world.findall("body"):
        world.remove(body)

    length, width = env.bounds * scale
    walls = {
        "top": (length / 2, width, length / 2, 0.005),
        "bottom": (length / 2, 0, length / 2, 0.005),
        "left": (0, width / 2, 0.005, width / 2),
        "right": (length, width / 2, 0.005, width / 2),
    }
    for name, (x, y, dx, dy) in walls.items():
        wall = world.find(f"geom[@name='boundary_{name}']")
        wall.set("pos", f"{x} {y} 0.25")
        wall.set("size", f"{dx} {dy} 0.25")

    for entity in env.agents + env.obstacles:
        if entity is env.evader:
            body = deepcopy(evader)
            for mesh in body.findall("geom[@class='visual']"):
                mesh.set("material", "target_red")
        elif entity in env.hunters:
            body = deepcopy(hunter)
        else:
            body = deepcopy(obstacle)
        body.set("name", entity.name)
        body.find("joint").set("name", entity.name)
        sphere = body.find("geom[@type='sphere']")
        sphere.set("name", entity.name)
        sphere.set("size", str(entity.radius * scale))
        world.append(body)
    return ET.tostring(root, encoding="unicode")


def draw_trails(scene, env, scale):
    scene.ngeom = 0
    length = min(100, scene.maxgeom // len(env.agents) + 1)
    for agent in env.agents:
        color = [1, 0.25, 0.2, 1] if agent is env.evader else [0.2, 0.9, 0.8, 1]
        trail = np.asarray(agent.history[-length:])
        points = np.column_stack((trail, np.full(len(trail), 0.1))) * scale
        for start, end in zip(points, points[1:]):
            if np.array_equal(start, end):
                continue
            geom = scene.geoms[scene.ngeom]
            scene.ngeom += 1
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.ones(3), np.zeros(3),
                                np.eye(3).ravel(), np.asarray(color, dtype=np.float32))
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 2, start, end)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_args(parser)
    args = parser.parse_args()
    cfg = read_config(args.config, args.max_steps)
    env, policy = evaluation_setup(cfg, args.checkpoint_dir)
    # Scale world units to the radius of the original Crazyflie visual mesh.
    scale = 0.035 / env.hunters[0].radius
    initial = env.reset(seed=args.seed)
    model = mujoco.MjModel.from_xml_string(scene_xml(env, scale))
    data = mujoco.MjData(model)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [env.length * scale / 2, env.width * scale / 2, 0.0]
            viewer.cam.distance = 1.4 * max(env.bounds) * scale
            viewer.cam.azimuth = 90.0
            viewer.cam.elevation = -90.0

        def display(current):
            if not viewer.is_running():
                return False
            start = time.monotonic()
            with viewer.lock():
                for entity in current.agents + current.obstacles:
                    pose = data.joint(entity.name).qpos
                    pose[:2] = entity.pos * scale
                    pose[2] = (0.1 if entity in current.agents else 0.05) * scale
                    half_yaw = np.arctan2(entity.vel[1], entity.vel[0]) / 2
                    pose[3:] = [np.cos(half_yaw), 0, 0, np.sin(half_yaw)]
                mujoco.mj_forward(model, data)
                draw_trails(viewer.user_scn, current, scale)
            viewer.sync()
            time.sleep(max(0.0, 1 / 15 - (time.monotonic() - start)))
            return True

        result = run_episode(env, policy, initial, on_frame=display)
    print(json.dumps({"policy": type(policy).__name__, "seed": args.seed, **result}, indent=2))


if __name__ == "__main__":
    main()
