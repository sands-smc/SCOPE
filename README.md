# SCOPE 二维追逃环境

默认在 4 × 4 地图中使用 4 个 Hunter、1 个 Evader 和 7 个动态障碍物。双方在环境外决策。物理推进、碰撞、雷达、目标可见性、捕获、奖励和回合结束由环境统一处理。

- [环境设计与公式](SCOPE_二维追逃环境设计2.md)
- [配置文件](config.yaml)
- [兼容性、实现约定与实验注意事项](Problem.md)
- [捕获机制修改与回归测试报告](捕获机制修改与回归测试报告.md)

## 捕获与观测

环境在每步碰撞处理完成后判定一次捕获。**全队 Hunter 本步无碰撞，且至少一名 Hunter 距 Evader 中心不超过 0.2、两者中心连线段无遮挡**，当步即成功。障碍物按实际半径判定，相切也算遮挡。每名 Hunter 单独检查距离和遮挡。

任一 Hunter 撞墙、撞障碍物、撞队友或撞 Evader 都会阻止本步捕获。上一时间步的碰撞、Evader 单独撞墙或撞障碍物均不影响本步资格。第 200 步成功优先于超时。

目标可见性只取决于感知半径。障碍物可以挡住捕获路径，同时 Hunter 仍能看到目标。若感知半径小于捕获半径，也可能在目标不可见时完成捕获。局部观测不含捕获判定信息。

## 使用环境

独立环境只需 `requirements-env.txt`。运行 pytest 使用 `requirements-test.txt`，已经包含环境依赖。完整的 Critic 和渲染集成测试另需 PyTorch 和 Matplotlib。原 SCOPE 训练与二维可视化依赖见 `requirements.txt`，MuJoCo 可视化另需 `requirements-extra.txt`。

```bash
conda activate /personal_fast_storage/miniconda3/envs/scope
python -B examples/random_rollout.py --episodes 3 --seed 0
python -B -m pytest -q -s --tb=short tests
```

本工作区的 `tests/` 受 Git 忽略规则影响。全量测试保留了一个会失败的角落挤压检查，详见 [Problem.md](Problem.md)。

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
| `state` | (59,) | 双方位置和速度、障碍物位置速度和半径、历史发现标志，仅供集中式训练和统计 |
| `rewards` | (4,) | 每个 Hunter 的三项个体奖励与两项团队奖励之和 |
| `terminated` / `truncated` | 两个布尔值 | 成功捕获 / 到达步数上限。最后一步捕获优先 |
| `info` | 字典 | 步数、可见标志、发现记录、碰撞、成功标志、分项奖励 `reward_terms` |

所有入口默认从仓库根目录读取 `config.yaml`，也可传入 `--config`。修改后重新加载配置并创建环境。`hunter.obs_radius` 默认 1.5，设为 `.inf` 时目标全程可见。`environment.max_steps` 默认 200，命令行 `--max-steps` 可覆盖本次运行的上限。`hunter.capture_radius` 默认 0.2，必须是有限正数。捕获半径、感知半径和雷达量程独立配置。

`reset()` 返回 4 项，`step()` 返回 7 项。N 名 Hunter、1 名 Evader 和 M 个障碍物对应 `4*(N+1) + 5*M + N` 维全局状态。默认各段长度为 16、4、35、4。

当前五项奖励直接求和。安全项为最近雷达距离除以量程再减 1，两类碰撞各扣 2。首次发现得 2，开局可见不计分。距离项为 `exp(-6*d)`，d 是双方表面距离。成功当步每个 Hunter 得 50，每步每人扣 0.1。新版设计第 6 节仅作历史存档。

## 可视化与评估

```bash
bash run_scope.sh test --seed 42 --render
bash run_scope.sh sim --seed 42
bash run_scope.sh evaluate --episodes 200 --scenarios static moving
```

省略 `--checkpoint-dir` 时使用演示策略。测试和评估只在终端输出统计，不自动保存帧或 GIF。窗口显示需要图形桌面。无显示器时可在 Python 中调用 `env.render()` 获得 RGB 数组，或使用 `env.render("rgba_array")`。调用 `env.render("human")` 可显示实时窗口。紫色虚线圆标注目标周围的捕获半径，蓝色点线圆标注 Hunter 感知范围，绿色连线仅连接当前能看到 Evader 的 Hunter。渲染不改变轨迹。

## 训练与加载新权重

原 SCOPE 权重与新接口不兼容。使用 60 维状态训练的旧 Critic 无法直接加载到默认 59 维环境。请使用匹配的配置和权重，保留旧实验目录。训练入口沿用 CUDA，输出目录需为新目录。训练日志 `episodes.csv` 包含捕获率、捕获耗时、五项分项回报和碰撞统计。保存的配置与检查点可用于复现实验。

```bash
bash run_scope.sh train --output-dir runs/pursuit
bash run_scope.sh test --config runs/pursuit/config.yaml --checkpoint-dir runs/pursuit/checkpoints/best --render
bash run_scope.sh evaluate --config runs/pursuit/config.yaml --checkpoint-dir runs/pursuit/checkpoints/last
```

## 原项目来源

- 动力学预测模型移植自 THUML 的 [Time-Series-Library](https://github.com/thuml/Time-Series-Library)。
- 三维可视化使用 [MuJoCo](https://github.com/google-deepmind/mujoco)。
- `crazyfile` 四旋翼模型改编自 LGQWakkk 的 [Quadrotor-NMPC-Control](https://github.com/LGQWakkk/Quadrotor-NMPC-Control/tree/main/crazyfile)。
