# SCOPE 二维追逃环境

默认在 4 × 4 地图中使用 4 个 Hunter、1 个 Evader 和 7 个动态障碍物。双方在环境外决策。物理推进、碰撞、雷达、目标可见性、干扰、奖励和回合结束由环境统一处理。

- [环境设计与公式](SCOPE_二维追逃环境设计.md)
- [配置文件](config.yaml)
- [兼容性、实现约定与实验注意事项](Problem.md)
- [环境解耦与单元测试报告](环境解耦与单元测试报告.md)

## 使用环境

独立环境只需 `requirements-env.txt`。运行 pytest 使用 `requirements-test.txt`，已经包含环境依赖。原 SCOPE 训练与二维可视化依赖见 `requirements.txt`，MuJoCo 可视化另需 `requirements-extra.txt`。

```bash
conda activate /personal_fast_storage/miniconda3/envs/scope
python -B examples/random_rollout.py --episodes 3 --seed 0
python -B -m pytest -s --tb=short tests
```

随机示例直接向环境提交双方的物理加速度，不加载模型。下面的示例改用演示 Hunter 和外部规则 Evader。

```python
from agents.evader_policy import evader_policy
from envs import PursuitEnv, load_config
from trainer.scope.pursuit import DemoPolicy

cfg = load_config()
env = PursuitEnv(cfg)
hunter_policy = DemoPolicy(env)
obs, evader_obs, state, info = env.reset(seed=42)
hunter_policy.reset()

while True:
    hunter_actions = hunter_policy(obs, info["current_step"])
    evader_actions = evader_policy(evader_obs)
    obs, evader_obs, state, rewards, terminated, truncated, info = env.step(
        hunter_actions, evader_actions
    )
    if terminated or truncated:
        break
env.close()
```

可替换任一方策略。传给 `step` 的动作均为世界坐标系下的物理加速度。环境按角色限制加速度和速度的向量模长。

| 接口 | 默认形状 | 内容 |
|---|---|---|
| `hunter_actions` / `evader_actions` | (4, 2) / (1, 2) | 按编号排列的二维动作 |
| `obs` | (4, 29) | 自身位置和速度、队友相对位置、Evader 相对位置与可见标志、雷达。不可见时目标三项为零 |
| `evader_obs` | 只读映射 | 物理单位下的自身状态、Hunter 位置、障碍物几何、边界及规则参数 |
| `state` | (60,) | 真实位置和速度、干扰进度、障碍物状态、历史发现标志，仅供集中式训练和统计 |
| `rewards` | (4,) | 每个 Hunter 的三项个体奖励与三项团队奖励之和 |
| `terminated` / `truncated` | 两个布尔值 | 成功捕获 / 到达步数上限。最后一步捕获优先 |
| `info` | 字典 | 步数、可见标志、发现记录、碰撞、干扰值、成功标志、分项奖励 `reward_terms` |

所有入口默认从仓库根目录读取 `config.yaml`，也可传入 `--config`。修改后重新加载配置并创建环境。`hunter.obs_radius` 默认 1.5，设为 `.inf` 时目标全程可见。`environment.max_steps` 默认 200，命令行 `--max-steps` 可覆盖本次运行的上限。雷达量程和干扰半径相互独立。

## 可视化与评估

```bash
bash run_scope.sh test --seed 42 --render
bash run_scope.sh sim --seed 42
bash run_scope.sh evaluate --episodes 200 --scenarios static moving
```

省略 `--checkpoint-dir` 时使用演示策略。测试和评估只在终端输出统计，不自动保存帧或 GIF。窗口显示需要图形桌面。无显示器时可在 Python 中调用 `env.render()` 获得 RGB 数组，或使用 `env.render("rgba_array")`。调用 `env.render("human")` 可显示实时窗口。图上虚线圆标注感知与干扰范围，绿色连线仅连接当前能看到 Evader 的 Hunter。渲染不改变轨迹。

## 训练与加载新权重

原 SCOPE 权重与新观测、全局状态不兼容。训练入口沿用 CUDA，输出目录需为新目录。训练日志 `episodes.csv` 包含捕获率、捕获耗时、分项回报、碰撞和最终干扰值。保存的配置与检查点可用于复现实验。

```bash
bash run_scope.sh train --output-dir runs/pursuit
bash run_scope.sh test --config runs/pursuit/config.yaml --checkpoint-dir runs/pursuit/checkpoints/best --render
bash run_scope.sh evaluate --config runs/pursuit/config.yaml --checkpoint-dir runs/pursuit/checkpoints/last
```

## 原项目来源

- 动力学预测模型移植自 THUML 的 [Time-Series-Library](https://github.com/thuml/Time-Series-Library)。
- 三维可视化使用 [MuJoCo](https://github.com/google-deepmind/mujoco)。
- `crazyfile` 四旋翼模型改编自 LGQWakkk 的 [Quadrotor-NMPC-Control](https://github.com/LGQWakkk/Quadrotor-NMPC-Control/tree/main/crazyfile)。
