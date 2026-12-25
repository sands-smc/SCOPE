# 基于 SCOPE 的二维追逃环境设计

**默认场景 · 4 个 Hunter 追捕 1 个 Evader · 7 个动态障碍物**

本环境用于测试不同局部感知范围下的协同追捕策略。每个 Hunter 始终知道所有队友的位置，目标观测只受感知半径 1.5 限制。障碍物参与测距、碰撞和捕获判定，不改变目标观测。

**捕获成功**要求本步所有 Hunter 均未发生碰撞，且至少有一个 Hunter 与 Evader 的中心距离不超过 0.2、二者之间没有障碍物遮挡。满足条件即结束回合，无需持续多步。

双方策略在环境外分别决策，环境通过 `step(hunter_actions, evader_actions)` 同时接收动作。保留 SCOPE 的逃逸策略和初始场景。捕获规则见第 5.4 节，配置示例见第 8 节。第 6 节保留旧版奖励方案，留待单独修订。

## 1. 从 SCOPE 到通用环境

| 模块 | 原始实现 | 当前设计 |
|---|---|---|
| 智能体 | 每次 `reset()` 重建 Hunter 和 Target | 创建时设置固定属性，重置时更新动态状态。Target 统一称为 Evader |
| 动作 | 二维加速度，Hunter 的限幅依赖外部策略 | 保留物理加速度，环境对双方统一进行向量模长限幅 |
| Hunter 观测 | 队友绝对位置，目标距离与方位角始终可知 | 队友相对位置，目标相对位置与可见性标记 |
| 全局状态 | 训练脚本拼接各 Hunter 的策略输入 | 环境独立输出实体物理状态和发现记录 |
| 环境推进 | 接收双方动作和 CBF 约束违反信息 `modified` | 只接收双方动作，保留物理碰撞处理，去掉 CBF 相关输入和代价 |
| 捕获判定 | 多个 Hunter 累积干扰值 | 至少一名 Hunter 同时满足距离与无遮挡条件，且全队本步无碰撞 |
| 回合结束 | 奖励函数判断捕获，训练脚本判断超时 | 环境分别返回捕获标志 `terminated` 和超时标志 `truncated` |
| 奖励 | 9 项奖励，包含队形、角度和面积等约束 | 保留奖励接口，具体方案待修订 |

原代码主要对应 `envs/UAVEnv.py` 中的 `UAVAgent`、`reset()`、`targets_choose_action()`、`step()`、`get_multiUAVs_observation()` 和 `cal_rewards_dones()`。原训练入口为 `trainer/scope/scope_train.py`。

## 2. 智能体与初始场景

### 2.1 智能体初始化

`Agent` 保存位置、速度、半径及运动参数，负责计算速度和预期位置。`Hunter` 分别设置目标感知半径和捕获半径。`Evader` 保留原逃逸策略所需的参数。环境在每步结束时根据位置和当步碰撞记录判定捕获，双方都不保存捕获进度。

| 属性 | Hunter | Evader |
|---|---|---|
| 编号示例 | `hunter_0` 至 `hunter_3` | `evader_0` |
| 初始速度 | (0, 0) | (0, 0) |
| 最大速度 | 0.12 | 0.12 |
| 最大加速度 | 0.04 | 0.035 |
| 物理半径 | 0.03 | 0.04 |
| 激光雷达 | 16 条射线，量程 0.25 | 16 条射线，量程 0.25 |
| 目标感知与逃逸 | `obs_radius = 1.5`，可配置 | 沿用原逃逸规则，威胁检测参数 `d_escape = 0.5` |
| 捕获设置 | `capture_radius = 0.2` | 无需累计状态 |
| 决策来源 | 外部追捕策略 | 外部逃逸策略，默认使用 SCOPE 规则 |

`obs_radius` 决定能否获得目标相对坐标，`laser_range` 决定避障测距范围，`capture_radius` 决定能否进入捕获判定的距离范围。三者独立配置。

### 2.2 初始分布

保留原始 $4\times4$ 地图与均匀采样区域。

| 实体 | 初始横坐标 | 初始纵坐标 | 其他设置 |
|---|---|---|---|
| Hunter | [0.1, 3.9] | [0.1, 0.4] | 地图底部 |
| Evader | [1.7, 2.3] | [1.7, 2.3] | 地图中心附近 |
| 障碍物中心 | [0.45, 3.45] | [0.6, 3.45] | 半径在 [0.10, 0.15] 内均匀采样，速度大小 0.02，方向随机 |

所有随机采样使用同一个环境随机数生成器。检查智能体是否越界、是否与其他智能体或障碍物重叠。采样次数达到上限仍找不到合法位置时，报告冲突实体和场景配置。

初始时 Hunter 与 Evader 的纵向距离至少为 1.3。若 `obs_radius < 1.3`，所有 Hunter 开局均看不到目标。保留这一分布，不强制指定开局可见人数。

## 3. 动作空间与运动更新

每个智能体提交世界坐标系下的二维加速度 $a=(a_x,a_y)$。接口按各自的最大加速度声明两个分量的上下界，环境再检查向量模长。策略如需把网络输出转换为物理加速度，在调用 `step()` 前完成。

定义限幅函数 $\mathrm{limit}(u,c)=u/\max(1,\|u\|_2/c)$。仿真时间间隔固定为 $\Delta t=0.5$，每步依次计算

$$
a_{\mathrm{exec}}=\mathrm{limit}(a,a_{\max}),\qquad
v_{t+1}=\mathrm{limit}(v_t+a_{\mathrm{exec}}\Delta t,v_{\max}),\qquad
p_{\mathrm{preview}}=p_t+v_{t+1}\Delta t.
$$

例如，Hunter 输入 $(0.04,0.04)$ 时，实际加速度约为 $(0.0283,0.0283)$。零加速度表示保持当前速度。所有智能体完成预期位置计算后，环境统一检测碰撞并修正位置。

## 4. 局部观测与全局状态

运动、碰撞、目标可见性和奖励均使用原始物理量。环境在输出观测和全局状态时进行归一化。位置向量分别按地图长 $L$ 和宽 $W$ 缩放，实体按编号固定排序。

### 4.1 Hunter 局部观测

设 $p_i$ 为自己的位置，$p_j$ 为队友位置，$p_e$ 为 Evader 位置。每个 Hunter 独立计算 $m_i=\mathbf{1}[\|p_e-p_i\|_2\le R_{\mathrm{obs}}]$。恰好位于感知边界时可见。一个 Hunter 发现目标后，其他 Hunter 不会自动收到该目标的坐标。

| 拼接顺序 | 字段 | 输出方式 | 4 追 1 维度 |
|---|---|---|---:|
| 1 | 自身绝对位置 | $(x_i/L,y_i/W)$ | 2 |
| 2 | 自身速度 | $v_i/v_{\max}$ | 2 |
| 3 | 队友相对位置 | 对每位队友输出 $((x_j-x_i)/L,(y_j-y_i)/W)$，跳过自己 | 6 |
| 4 | 目标相对位置与可见性 | $(m_i(x_e-x_i)/L,m_i(y_e-y_i)/W,m_i)$ | 3 |
| 5 | 障碍物和边界测距 | 每条射线测距除以 0.25 | 16 |
| | **每个 Hunter 合计** | **单目标、$N$ 个 Hunter 时为 $4+2(N-1)+3+16$** | **29** |

例如，Hunter 在 $(1,1)$，Evader 在 $(1.6,1)$。感知半径为 0.8 时，目标字段为 `[0.15, 0, 1]`。半径改为 0.5 后，该字段变为 `[0, 0, 0]`，队友字段保持不变。

局部观测不提供队友速度、目标速度、目标历史坐标或上一步动作。需要动作历史的策略可自行记录。将 `obs_radius` 设为正无穷即可测试目标全程可见的情形。

### 4.2 Evader 策略输入

保留 `get_evader_obs()` 接口。原 SCOPE 规则根据附近 Hunter、障碍物和边界评估 16 个候选方向，再结合切向扰动、避障和边界斥力生成加速度。Hunter 的目标感知半径不改变该规则。

原规则直接读取场景几何信息。为使规则能在环境外运行，建议第一版通过 `evader_obs` 提供只读数据，包括自身位置与速度、Hunter 位置、障碍物中心与半径、地图边界和所需的规则参数。此处使用物理单位。后续学习型 Evader 的观测范围和向量维度另行确定。

### 4.3 全局状态

全局状态 `state` 供集中式训练和评估使用。Hunter 的执行策略只读取自己的局部观测。即使所有 Hunter 都看不到目标，`state` 仍保留目标的真实状态。

| 拼接顺序 | 字段 | 归一化方式 | 维度 |
|---|---|---|---:|
| 1 | 4 个 Hunter 的位置和速度 | 位置除以地图长宽，速度除以各自最大速度 | 16 |
| 2 | Evader 的位置和速度 | 同上 | 4 |
| 3 | 7 个障碍物的位置、速度和半径 | 位置除以地图长宽，速度除以 0.02，半径除以 0.15 | 35 |
| 4 | 每个 Hunter 是否已经发现过目标 | `has_discovered`，每个标记为 0 或 1 | 4 |
| | **合计** | **55 维物理状态 + 4 维发现记录** | **59** |

取消累计干扰值后，默认场景的全局状态从 60 维减至 59 维。保留 4 个 Hunter 的历史发现记录，局部观测仍为每个 Hunter 29 维。捕获时的遮挡关系由当前位置和障碍物半径直接计算，不额外占用观测维度。

## 5. 环境框架

### 5.1 回合初始化 `reset()`

程序启动时读取 `config.yaml`，将配置传入环境，用于创建智能体。每次重置清空上一回合的动态信息，重新生成初始场景。传入相同种子和相同配置时，应得到相同初始场景。

```python
def reset(seed=None):

    # 1. 准备随机数生成器，重置回合记录
    if seed is not None:
        设置环境随机种子(seed)
    current_step = 0
    清空轨迹和碰撞记录()

    # 2. 按原始分布生成场景
    初始化动态障碍物()
    采样并检查所有智能体位置()
    速度清零并将历史位置和预期位置设为初始位置()
    清空本步碰撞标记()

    # 3. 计算初始感知，开局可见不触发首次发现奖励
    update_lasers()
    visible = update_visibility_mask(obs_radius)
    has_discovered = visible.copy()

    # 4. 返回双方初始观测和全局状态
    return get_hunter_obs(), get_evader_obs(), get_global_state(), get_info()
```

### 5.2 环境外部的策略调用

双方根据同一时刻的信息选择动作。替换 Evader 策略时，仍通过同一个 `step()` 接口提交动作。

```python
hunter_obs, evader_obs, state, info = env.reset(seed=42)

while True:
    hunter_actions = hunter_policy(hunter_obs)
    evader_actions = evader_policy(evader_obs)

    (hunter_obs, evader_obs, state, rewards,
     terminated, truncated, info) = env.step(hunter_actions, evader_actions)

    if terminated or truncated:
        break
```

### 5.3 每个时间步的执行逻辑 `step()`

`current_step` 记录本回合已经执行的动作次数，每次推进加 1，默认上限为 200 步。`time_step` 是计算速度和位置时使用的固定时间间隔 0.5。二者分别控制回合长度和物理运动。

```python
def step(hunter_actions, evader_actions):

    # 1. 接收双方动作，更新回合计数
    检查双方动作的数量和维度()
    current_step += 1

    # 2. 同步计算所有智能体的预期位置
    for agent in all_agents:
        读取该智能体的输入动作()
        加速度模长限幅()
        更新速度并进行速度模长限幅()
        计算预期位置()

    # 3. 推进动态障碍物
    更新障碍物位置()
    处理障碍物边界反弹()

    # 4. 记录本步碰撞，修正位置后仍保留本步标记
    清空本步碰撞标记()
    检测智能体与障碍物及边界的碰撞()
    检测智能体之间的碰撞()
    hunter_collisions = 汇总每个Hunter本步的四类碰撞()  # 每个 Hunter 对应一个布尔值
    修正预期位置()
    更新所有智能体真实位置()

    # 5. 更新雷达和目标观测，目标可见性只按距离计算
    update_lasers()
    visible = update_visibility_mask(obs_radius)

    # 6. 判断捕获和超时，最后一步捕获优先
    terminated = check_capture(
        hunters, evader, obstacles, hunter_collisions, capture_radius
    )
    truncated = (current_step >= max_steps and not terminated)

    # 7. 先用旧记录判断首次发现，再更新历史
    first_seen = visible & ~has_discovered
    rewards = reward_calculate(first_seen, terminated)
    has_discovered = has_discovered | visible

    # 8. 输出更新后的观测、全局状态和统计信息
    hunter_obs = get_hunter_obs()
    evader_obs = get_evader_obs()
    state = get_global_state()
    info = get_info()

    return (hunter_obs, evader_obs, state, rewards,
            terminated, truncated, info)
```

### 5.4 捕获判定 `check_capture()`

每个时间步只判定一次。使用碰撞修正后的智能体位置、本步更新后的障碍物位置，以及碰撞检测阶段记录的事件。

1. **检查全队碰撞。** 只要任一 Hunter 在本步碰到障碍物、地图边界、其他 Hunter 或 Evader，本步就不能捕获。即使位置修正后已分开，碰撞记录仍有效。上一步的碰撞不影响本步。
2. **检查中心距离。** 逐个计算 Hunter 与 Evader 的欧氏距离。距离大于 `capture_radius` 的 Hunter 跳过。距离恰好为 0.2 时满足默认距离条件，无需扣除双方物理半径。
3. **检查同一对智能体之间的遮挡。** 对每个距离合格的 Hunter，检查其与 Evader 的中心连线段。只要其中一条线段未被障碍物遮挡，立即判定捕获成功。若某个 Hunter 被挡住，继续检查其他 Hunter。

记 $C_j$ 为 Hunter $j$ 本步是否发生上述任一碰撞，$B_i$ 为 Hunter $i$ 与 Evader 之间是否有障碍物遮挡。判定条件为

$$
\mathrm{success}_t =
\left(\forall j,\ C_j=0\right)
\land
\left(\exists i,\ \|p_i-p_e\|_2 \le R_{\mathrm{cap}} \land B_i=0\right),
\qquad R_{\mathrm{cap}}=0.2.
$$

**圆形障碍物的遮挡约定。** 若障碍物圆心到两者中心连线段的最短距离小于或等于障碍物的实际半径，则该障碍物遮挡捕获路径。这里约定相切也算遮挡。检查范围仅限两者之间的线段，不延伸到端点之外，不叠加智能体的物理半径。

```python
def check_capture(hunters, evader, obstacles, hunter_collisions, capture_radius):

    # 1. 任一 Hunter 本步发生碰撞，全队本步均不能捕获
    if any(hunter_collisions):
        return False

    # 2. 同一个 Hunter 必须同时满足距离和无遮挡条件
    for hunter in hunters:
        if distance(hunter.pos, evader.pos) > capture_radius:
            continue

        blocked = any(
            point_to_segment_distance(obs.pos, hunter.pos, evader.pos) <= obs.radius
            for obs in obstacles
        )
        if not blocked:
            return True

    return False
```

**与局部观测的区别。** 目标在 1.5 的感知范围内时，Hunter 仍能得到目标相对坐标。即使距离已小于 0.2，只要该 Hunter 与目标之间有障碍物，它就不能完成捕获。遮挡检查不改变 `visible`、`first_seen` 或队友观测。

未成功时，下一步根据新位置和新碰撞记录重新判定。第 200 步成功则正常结束，未成功则超时。

### 5.5 输入和返回值

| 名称 | 默认场景的形状或类型 | 含义 |
|---|---|---|
| `hunter_actions` | `(4, 2)` | 4 个 Hunter 的物理加速度 |
| `evader_actions` | `(1, 2)` | 1 个 Evader 的物理加速度 |
| `hunter_obs` | `(4, 29)` | 每行对应一个 Hunter 的局部观测 |
| `evader_obs` | 建议使用结构化数据 | 当前逃逸规则需要的输入 |
| `state` | `(59,)` | 全局状态，含本步更新后的发现记录 |
| `rewards` | `(4,)` | 每个 Hunter 的总奖励，第一版不训练 Evader |
| `terminated` | 布尔值 | 捕获成功 |
| `truncated` | 布尔值 | 达到最大步数且尚未捕获 |
| `info` | 字典 | 建议记录步数、碰撞、可见人数、成功标志与各项奖励，仅供统计和调试 |

## 6. 奖励函数 `reward_calculate()`（旧版存档，待修订）

> **本节保留修改前的奖励设计。** 当前环境已取消累计干扰值，下文的干扰奖励、含该项的总奖励、伪代码和算例均不再适用。本次保留 `reward_calculate(first_seen, terminated)` 的调用位置和参数，不新增替代奖励。捕获成功与否仅由第 5.4 节决定。

**每个 Hunter 的奖励由 3 项个体奖励与 3 项团队奖励直接相加。** 下表给出每项实际得分，不另设权重。取消原 SCOPE 的队友间距、速度方向、包围面积、包围关系和角度均匀性奖励。

| 奖励项 | 归属 | 每步实际得分 |
|---|---|---|
| 安全奖励 | 个体 | $(l_i^{\min}-0.25)/0.25-2C_i^{obs}-2C_i^{agent}$ |
| 首次发现奖励 | 个体 | 本回合首次发现目标得 2 分，其他情况为 0 |
| 靠近目标奖励 | 个体 | $e^{-6d_i}$ |
| 干扰奖励 | 团队 | $I_t/I_{\max}$，其中 $I_{\max}=100$ |
| 捕获成功奖励 | 团队 | 成功当步每个 Hunter 得 50 分 |
| 时间惩罚 | 团队 | 每步每个 Hunter 扣 0.1 分，包括最后一步 |

### 6.1 计算细节

- **安全奖励**使用最近一条雷达射线的物理测距 $l_i^{\min}$。$C_i^{obs}$ 表示本步是否撞到障碍物或边界，$C_i^{agent}$ 表示是否撞到其他智能体。两类碰撞各扣 2 分，同一步可叠加。
- **首次发现奖励**按 Hunter 单独记录。开局可见的 Hunter 已经发现过目标。后续目标离开感知范围再返回，不重复得分。
- **靠近目标奖励**使用表面距离 $d_i=\|p_i-p_e\|_2-0.03-0.04$。目标不可见时，环境仍按真实位置计算。可见性和干扰判定均使用中心距离。
- **干扰奖励**按本步累计值计算。干扰值保持在 90 时，每个 Hunter 每步获得 0.9 分。累计值超过 100 时，该项可超过 1。
- **团队奖励**将相同分值加到每个 Hunter 的奖励中，无需除以 Hunter 数量。

### 6.2 奖励伪代码

```python
def reward_calculate(first_seen, terminated):

    reward_cfg = cfg["reward"]
    rewards = zeros(num_hunters)

    # 团队奖励
    r_interference = interference / max_interference
    r_success = reward_cfg["capture_success"] if terminated else 0
    r_time = reward_cfg["time_penalty"]

    for i in range(num_hunters):

        # 个体安全奖励
        r_safe = (min_laser[i] - laser_range) / laser_range
        if obstacle_or_boundary_collision[i]:
            r_safe += reward_cfg["obstacle_collision"]
        if agent_collision[i]:
            r_safe += reward_cfg["agent_collision"]

        # 个体发现奖励和距离奖励
        r_discovery = reward_cfg["first_discovery"] if first_seen[i] else 0
        d = center_distance[i] - hunter_radius - evader_radius
        r_dis = exp(-reward_cfg["distance_decay"] * d)

        # 直接求和
        rewards[i] = (r_safe + r_discovery + r_dis
                      + r_interference + r_success + r_time)

    return rewards
```

### 6.3 单步计算示例

某 Hunter 与 Evader 的中心距离为 0.2，刚好进入干扰范围。假设本步 3 个 Hunter 参与干扰，累计值从 50 增至 56。该 Hunter 此前已发现目标，雷达测距均为满量程，且本步无碰撞。

此时表面距离为 $0.2-0.03-0.04=0.13$，该 Hunter 得分为 $0+0+e^{-6\times0.13}+0.56+0-0.1\approx0.9184$。

**训练时需关注拖延捕获的情况。** 当 1 至 2 个 Hunter 维持较高干扰值时，团队可以持续获得正奖励。建议同时记录捕获成功率、捕获耗时、累计干扰值与各项回报，检查高回报是否对应更快的捕获。

## 7. 实现后的检查清单

| 检查场景 | 预期结果 |
|---|---|
| 相同配置连续两次调用 `reset(seed=42)` | 初始布局、障碍物运动方向和初始观测一致 |
| 同一时刻只有 Hunter A 看见目标 | A 获得目标相对坐标，其他 Hunter 的目标字段为 `[0, 0, 0]`，各自仍能看到所有队友位置 |
| 障碍物位于 Hunter 与感知半径内的目标之间 | 障碍物影响雷达测距，目标仍可见 |
| 首次发现、丢失、再次发现 | 对应发现奖励依次为 2、0、0 |
| 仅 A 距目标 0.20，无遮挡，全队本步无碰撞 | 当步捕获成功，无需等待其他 Hunter |
| A 距目标 0.19 但被挡，B 距目标 0.21 且无遮挡，其他 Hunter 更远 | 未捕获，不能将 A 的距离与 B 的无遮挡条件合并 |
| A 被挡，B 距目标 0.20 且无遮挡，全队本步无碰撞 | B 满足两个条件，捕获成功 |
| 唯一在捕获范围内的 Hunter 与目标的中心连线段和障碍物相切 | 目标观测仍可见，捕获被阻挡 |
| A 符合捕获条件，但任一 Hunter 本步碰到障碍物、边界、其他 Hunter 或 Evader | 对四类碰撞分别测试，本步均未捕获。若下一步全队无碰撞且 A 仍符合条件，则成功 |
| 最后允许的一步完成捕获 | `terminated=True` 且 `truncated=False` |
| 达到最大步数仍未捕获 | `terminated=False` 且 `truncated=True` |

## 8. 环境参数与 `config.yaml` 管理

### 8.1 当前默认值

| 配置路径 | 默认值 | 实际含义 |
|---|---:|---|
| `hunter.obs_radius` | **1.5** | Hunter 与 Evader 的中心距离不超过 1.5 时可见。该限制只作用于目标位置，队友位置始终可见 |
| `hunter.capture_radius` | **0.2** | 同一 Hunter 必须同时满足中心距离不超过该值和连线无遮挡，且当步全队无碰撞 |
| `environment.max_steps` | **200** | 训练和测试每回合最多执行 200 次 `step()`。第 200 步捕获仍算成功，未捕获才记为超时 |

仿真间隔保持 0.5。完整执行 200 步对应 100 个仿真时间单位。默认仍为 4 追 1，单个 Hunter 即可完成捕获，无需设置最低协同人数。

### 8.2 配置文件示例

环境参数统一放在项目根目录的 `config.yaml` 中。训练、测试和可视化程序共用同一套读取逻辑。`reward` 字段暂时保留旧版数值，待奖励方案确定后再更新。

```yaml
environment:
  length: 4.0
  width: 4.0
  time_step: 0.5
  max_steps: 200

hunter:
  count: 4
  radius: 0.03
  max_speed: 0.12
  max_acceleration: 0.04
  obs_radius: 1.5
  capture_radius: 0.2
  spawn_x: [0.1, 3.9]
  spawn_y: [0.1, 0.4]

evader:
  count: 1
  radius: 0.04
  max_speed: 0.12
  max_acceleration: 0.035
  d_escape: 0.5
  spawn_x: [1.7, 2.3]
  spawn_y: [1.7, 2.3]

obstacle:
  count: 7
  radius_range: [0.10, 0.15]
  speed: 0.02
  spawn_x: [0.45, 3.45]
  spawn_y: [0.6, 3.45]

laser:
  num_lasers: 16
  laser_range: 0.25

reward:
  obstacle_collision: -2
  agent_collision: -2
  first_discovery: 2
  distance_decay: 6
  capture_success: 50
  time_penalty: -0.1
```

### 8.3 程序如何读取配置

1. 程序启动时，统一的配置加载函数读取 `config.yaml`，检查必填字段、类型和取值范围。缺少字段时，报错信息指出对应配置路径。
2. 将校验后的配置传给环境构造函数。环境据此创建智能体和障碍物，并将相关参数传给感知、运动、捕获和奖励模块。观测维度从实体数和雷达射线数计算。
3. `reset()` 和 `step()` 使用当前环境实例保存的参数。修改 YAML 后，重新加载配置并创建环境，新参数即可生效。每回合的步数、碰撞记录和历史发现标记由环境在运行时维护。

以下伪代码假设入口程序与 `config.yaml` 位于同一目录。

```python
from pathlib import Path
import yaml

def load_config(path):
    with path.open("r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    validate_config(cfg)
    return cfg

cfg = load_config(Path(__file__).resolve().with_name("config.yaml"))
env = PursuitEnv(cfg)

# 环境在初始化时保存参数
obs_radius = cfg["hunter"]["obs_radius"]
capture_radius = cfg["hunter"]["capture_radius"]
max_steps = cfg["environment"]["max_steps"]
```

例如，要单独研究目标感知范围，只需修改 `hunter.obs_radius`。雷达量程、捕获半径和回合上限分别由各自的字段控制。
