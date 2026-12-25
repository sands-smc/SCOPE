"""Optional Matplotlib view. Rendering never advances the simulation."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle


INK = "#193345"
MUTED = "#536d7c"
HUNTER = "#1266b1"
EVADER = "#ca3e32"
SIGHT = "#008674"
JAM = "#bf7109"
COLLISION = "#ac247b"


class Renderer:
    def __init__(self):
        self.figure = None
        self.interactive = False

    def render(self, env, mode):
        if mode not in ("rgb_array", "rgba_array", "human"):
            raise ValueError("render mode must be rgb_array, rgba_array or human")
        human = mode == "human"
        if self.figure is None or human != self.interactive:
            self.close()
            self.interactive = human
            if human:
                from matplotlib import pyplot as plt
                self.figure = plt.figure(figsize=(9.6, 6.6), facecolor="white")
                plt.show(block=False)
            else:
                self.figure = Figure(figsize=(9.6, 6.6), dpi=100, facecolor="white")
                FigureCanvasAgg(self.figure)
            self.world = self.figure.add_axes([0.055, 0.075, 0.61, 0.87])
            self.panel = self.figure.add_axes([0.71, 0.075, 0.265, 0.87])

        self._draw_world(env)
        self._draw_panel(env)
        canvas = self.figure.canvas
        canvas.draw()
        if human:
            canvas.flush_events()
            return None
        channels = 3 if mode == "rgb_array" else 4
        return np.asarray(canvas.buffer_rgba())[:, :, :channels].copy()

    def _draw_world(self, env):
        ax = self.world
        ax.clear()
        ax.set(xlim=(0, env.length), ylim=(0, env.width), aspect="equal", facecolor="#f7fafc")
        ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(color="#dfebf0", linewidth=0.6)
        for spine in ax.spines.values():
            spine.set_color(INK)

        for obstacle in env.obstacles:
            ax.add_patch(Circle(obstacle.pos, obstacle.radius, fc="#a4b6c4", ec="#758b9b"))
            if np.any(obstacle.vel):
                tip = obstacle.pos + obstacle.radius * obstacle.vel / np.linalg.norm(obstacle.vel)
                ax.annotate("", tip, obstacle.pos, arrowprops=dict(arrowstyle="->", color=INK,
                            lw=1, shrinkA=0, shrinkB=0, mutation_scale=8))

        def ring(center, radius, color, style):
            if 0 < radius <= np.linalg.norm(env.bounds):
                ax.add_patch(Circle(center, radius, fill=False, linestyle=style,
                                    lw=1.1, color=color, alpha=0.65))

        for i, hunter in enumerate(env.hunters):
            ring(hunter.pos, hunter.obs_radius, HUNTER, ":")
            if env.visible[i]:
                ax.plot(*np.stack((hunter.pos, env.evader.pos)).T, color=SIGHT, lw=1.1, alpha=0.8)
        ring(env.evader.pos, env.evader.d_escape, EVADER, ":")
        ring(env.evader.pos, env.hunters[0].interference_radius, JAM, "--")

        for i, agent in enumerate(env.agents):
            is_evader = agent is env.evader
            color = EVADER if is_evader else HUNTER
            trail = np.asarray(agent.history[-40:])
            ax.plot(*trail.T, color=color, alpha=0.55, lw=1.5)
            tips = agent.pos + env.rays * agent.lasers[:, None]
            beams = np.stack((np.broadcast_to(agent.pos, tips.shape), tips), axis=1)
            ax.add_collection(LineCollection(beams, colors=color, alpha=0.32, linewidths=0.8))
            if env.collisions[i].any():
                ring(agent.pos, agent.radius * 2, COLLISION, "-")
            ax.add_patch(Circle(agent.pos, agent.radius, fc=color, ec="white", lw=0.7, zorder=4))
            if np.any(agent.vel):
                end = agent.pos + agent.radius * agent.vel / np.linalg.norm(agent.vel)
                ax.plot(*np.stack((agent.pos, end)).T, color="white", lw=1.2, zorder=5)
            label = "E" if is_evader else f"H{i}"
            offset = -16 if agent.pos[1] > env.width * 0.94 else 9
            ax.annotate(label, agent.pos, xytext=(0, offset), textcoords="offset points",
                        ha="center", color=color, fontsize=9, fontweight="bold", zorder=6)

    def _draw_panel(self, env):
        ax = self.panel
        ax.clear()
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        status = "Captured" if env.terminated else "Time limit" if env.truncated else "In pursuit"
        ax.text(0, 0.94, status, color=INK, size=19, weight="bold")
        ax.text(0, 0.88, f"Step {env.current_step} / {env.max_steps}", color=MUTED, size=12)
        ratio = env.evader.interference / env.evader.max_interference
        ax.text(0, 0.77, "Interference", color=INK, weight="bold")
        ax.text(1, 0.77, f"{ratio:.1%}", color=JAM, ha="right", weight="bold")
        ax.add_patch(Rectangle((0, 0.71), 1, 0.028, fc="#e8eef2"))
        ax.add_patch(Rectangle((0, 0.71), min(1, ratio), 0.028, fc=JAM))
        for index, (label, value) in enumerate((
            ("Seeing evader", f"{env.visible.sum()} / {env.num_hunters}"),
            ("Ever discovered", f"{env.has_discovered.sum()} / {env.num_hunters}"),
            ("Hunter collisions", str(env.collision_num)),
        )):
            y = 0.63 - 0.06 * index
            ax.text(0, y, label, color=MUTED)
            ax.text(1, y, value, color=INK, ha="right", weight="bold")
        ax.axhline(0.445, color="#dfebf0")
        for index, (label, color, style) in enumerate((
            ("Hunter sight radius", HUNTER, ":"),
            ("Visible to hunter", SIGHT, "-"),
            ("Evader threat radius", EVADER, ":"),
            ("Interference radius", JAM, "--"),
            ("Lidar beams", MUTED, "-"),
            ("Collision", COLLISION, "-"),
        )):
            y = 0.37 - 0.064 * index
            ax.plot([0, 0.14], [y, y], color=color, ls=style, lw=1.7)
            ax.text(0.2, y, label, color=INK, va="center", size=10)

    def close(self):
        if self.figure is not None:
            if self.interactive:
                from matplotlib import pyplot as plt
                plt.close(self.figure)
            self.figure.clear()
            self.figure = None
