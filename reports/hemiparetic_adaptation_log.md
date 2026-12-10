# 偏瘫患者步态适配：实验总日志

目标不是堆算力，而是用单因素对照定位 `checkpoint_12500`（`mm-10m-2`）在
`Stroke50/TVC03/BWA6_knee80` 上于 **1.86–2.26 s（第一次支撑转换）** 跌倒的物理与控制根因，
再按证据决定改参考（2A）还是改 PPO 机制/奖励（2B）。

红线：不动 `musclemimic_models==1.0.5`；观测维度 `2418` 与 17 个 `sites_for_mimic` 不变；
不覆盖 `BWA6` / `BWA6_knee80`；新参考/新训练只写 `runs/`；不改 `external/MuscleMimic` 源码；
显存峰值 < 7.5 GiB；不做已证伪的六条路线（stage2_iters↑、smpl 重定向、幅值校准、
防滑惩罚、σ=10° 窄核 gate、`v_foot<0.15 m/s` 触地判据）。

---

## Phase 0：只读核查与机制确认（2026-12-10）

### 0.1 工作区状态

| 项 | 值 |
|---|---|
| 主仓 HEAD | `61790fa`（工作区干净） |
| `external/MuscleMimic` | `47b653d`，`git status` 干净，**未打任何补丁** |
| `configs/constraints.txt` | `musclemimic_models==1.0.5`（1.0.6 翻转左膝等式约束符号） |
| GPU | RTX 5060 Laptop，8151 MiB（空闲 404 MiB） |

### 0.2 参考加载核对（`scripts/verify_reference_loading.py`）

| key | 路径 | sha256（前 16） | 帧数 / dt | 右膝 ROM | 检查 |
|---|---|---|---|---|---|
| `Stroke50/TVC03/BWA6` | `~/.musclemimic/caches/AMASS/MyoFullBody/gmr/Stroke50/TVC03/BWA6.npz` | `241b6a3f24719b1e` | 676 / 10 ms | **8.90°**（38.19…47.10） | 全过 |
| `Stroke50/TVC03/BWA6_knee80` | 同上 `_knee80.npz` | `2d9117c598dfab03` | 676 / 10 ms | **17.61°**（31.63…49.23） | 全过 |

两条参考都与环境内持有的 `traj.data.qpos` 逐元素相同（不是相信路径）。

### 0.3 Q1：`GoalTrajMimic` 的前瞻根位置增量是开环还是闭环

**答：完全开环（`ref − ref`）。**

`musclemimic/core/goals/trajectory.py:214–226`：

```
ref_root_pos = ref_traj_data.qpos[root_qpos_ind]          # 当前参考帧
future = traj_state.subtraj_step_no + k * n_step_stride    # k=1..4, stride=20
root_pos_delta_k = future.qpos[root_ind] − ref_root_pos    # 参考减参考
root_vel_delta_k = future.qvel[root_ind] − ref_root_vel
```

仿真自身的根位置**从不进入观测**：`q_free_joint` 用 `FreeJointPosNoXY`（去掉 x, y，只留 z + 四元数，
实测 dim 5），`site_rpos` 是相对躯干（`upper_body_xml_name=torso`）的位置（姿态，不含全局位置）；
唯一的仿真侧全局信息是 `dq_free_joint`（世界系线速度 3 + 角速度 3）。

**推论**：侧向漂移在观测里没有直接误差项，策略只能靠速度积分"记住"自己偏了多少。
这就是"10 s 能走完但 20 s 侧偏中位 0.831 m"的结构性原因，也是本文档止损条件里的那一条。
前瞻 4 步 × stride 20 帧 = 0.8 s，步距 0.2 s。

### 0.4 Q2：终止条件的 Hydra 覆盖键名（已验证）

```
experiment.env_params.terminal_state_params.root_deviation_threshold=0.4
experiment.env_params.terminal_state_params.mean_site_deviation_threshold=0.4
```

用 `--cfg job` 合成后实测生效（`terminal_state_params` 下变成 0.4，`root_orientation_threshold` 仍 1.0）。
注意 `experiment.validation.*` 是另一套（`MeanRelativeSiteDeviationTerminalStateHandler`，
`mean_site_deviation_threshold: 0.5`），不要混淆。

### 0.5 Q3：PPOJax 的学习率/冻结开关

| 能力 | 结论 | 依据 |
|---|---|---|
| 关闭退火 | **支持**：`experiment.anneal_lr=false` → `current_lr = base_lr`（常数） | `musclemimic/algorithms/ppo/runner.py:499–516` |
| 退火类型 | `lr_schedule_type: linear`（默认）**不吃 `min_lr_ratio`**，线性降到 0；只有 `warmup_cosine` 才用 `min_lr_ratio`/`warmup_steps` | 同上 |
| 网络冻结 / 仅更新 Critic 预热 | **不支持**（代码里没有 actor freeze 或 critic-only 的分支） | 全仓 grep 无命中 |
| RSI（训练期随机起始帧） | **默认开启**：`loco_mujoco/trajectory/handler.py:47` `start_from_random_step=True`；评估端 `scripts/_env_builder.py:74` 强制 `False` | 代码 + 实测 |

**由此得到的重要结论**：此前三次微调都用 `anneal_lr=true` + `reset_lr_schedule_on_resume=true`，
即 100 次更新内把 LR 从 5e-5 线性退到 0——后 50 次几乎学不动，与实测"第 50 次与第 100 次等价"
完全一致。Arm 1 因此关闭退火。

### 0.6 Q4：`checkpoint_12500` 的观测归一化统计量

`train_state.run_stats["RunningMeanStd_0"]`：`count`（标量）、`mean (2418,)`、`var (2418,)`。

**先实测了 2418 维观测的真实布局**（不靠猜：在在线环境里对单个自由度做有限差分，看哪些维度响应）：

| 块 | 维度区间 | 证据 |
|---|---|---|
| `q_free`（FreeJointPosNoXY，无世界 xy） | 0–4 | 结构 |
| `q_all_pos`（82） | 5–86 | 结构 |
| `dq_free_joint`（世界线速度 3 + 角速度 3） | 87–92 | `qvel[0]/[1] += 0.1` → 仅 87/88、89/90 变化 |
| `dq_all_vel`（82） | 93–174 | 结构 |
| 5 × 354 肌肉观测 | 175–1944 | 结构 |
| 4 个 touch | 1945–1948 | 结构 |
| `GoalTrajMimic` site **rpos**（16 site × 3，相对 `pelvis_mimic` **site** 位置、并在该 site 系下表达） | 1949–1996 | `knee_angle_r += 0.1 rad` → 仅 1991–1996（末两个 site = `right_ankle`/`right_toes`）变化；膝 site 在铰链轴上，自身不动 |
| site **rangles**（16 × 3 rotvec） | 1997–2092 | 同上 |
| site **rvel**（16 × 3） | 2093–2140 | 同上 |
| 轨迹目标（当前 ref rpos 48 + 4 段前瞻 ×(3+6+48)=228） | 2141–2416 | 2141 之后**对模拟状态完全不敏感** → 确认整块是开环参考 |
| motion phase | 2417 | 末维 0→1 单调 |

`pelvis_mimic`（site 0）被 `calculate_relative_site_quantities` 删除，所以是 16 个 site、48 维而非 51 维
（`loco_mujoco/core/utils/math.py:377`）。

用冻结统计量把 `0.5–2.0 s`（8 种子合并）逐维归一化后的 p1–p99 行程（`runs/phase1/obs_norm.json`）：

| 量 | 维 | BWA6 归一化 p1…p99 | `BWA6_knee80` 归一化 p1…p99 |
|---|---|---|---|
| 根速度 x（前向） | 87 | 0.33…1.79 | 0.28…2.81 |
| **根速度 y（侧向）** | 88 | −1.37…0.70 | **−0.80…+4.67** |
| 根速度 z（竖直） | 89 | −1.41…1.42 | **−11.17…+1.66** |
| `right_knee_mimic` rpos x/y/z | 1988/89/90 | 1.47…2.56 σ | **z: +0.67…+11.17** |
| `right_knee_mimic` rangles | 2075–2080 | 2.3…4.0 σ | 4.7…7.4 σ |
| `right_knee_mimic` rvel | 2132–2134 | 2.7…3.2 σ | 5.2…7.4 σ |
| `knee_angle_r`（q_all_pos） | 64 | −0.84…1.39 | −1.00…2.53 |

**结论**：归一化**没有压平**任何右膝或慢速信号——恰恰相反，`BWA6_knee80` 上这些量的 z 值在跌倒前
被推到 **+4.7σ（侧向根速度）到 +11.2σ（右膝 site 横向位置 / 竖直根速度）**，即模拟状态早已远离
训练分布。所以"信号被冻结统计量冻结/压平"这个假设**证伪**；数据支持的是 Q1 那条结构缺陷：
侧向位移无可观测误差项，策略只能看到侧向速度（第 88 维），而它在同样 1.5 s 内已到 +4.7σ。
这条 11σ 的偏离同时给出一个免费的前置警报量，实测（`z>2` 首次越线时刻 vs 回合结束时刻）：

| 回合 | `z(dim 88) > 2` 首次时刻 | 回合结束 | 提前量 |
|---|---|---|---|
| `BWA6_knee80` seed 1 | 1.75 s | 2.17 s（跌倒） | 0.42 s |
| seed 2 | 1.62 s | 2.22 s（跌倒） | 0.60 s |
| seed 3 | 1.28 s | 1.95 s（跌倒） | 0.67 s |
| seed 4 | 1.42 s | 2.20 s（跌倒） | 0.78 s |
| seed 6 | 1.24 s | 1.89 s（跌倒） | 0.65 s |
| seed 7 | 1.36 s | 2.15 s（跌倒） | 0.79 s |
| `BWA6_knee80` seed 0 / 5 | 从未越线 | 3.01 s（存活） | — |
| `BWA6` seed 0–7 | 从未越线 | 3.01 s（存活） | — |

即"归一化侧向根速度越过 2σ"在 6 个失败回合中全部于跌倒前 0.42–0.79 s 出现，2 个存活回合与
`BWA6` 全部 8 个回合均不触发（14/14 分离）。这只是描述性的早期失效指示，不作为验收门槛。

---

## Phase 1：量化第一次支撑转换失败

### 1.0 采集方法

`scripts/phase1_capture.py`：冻结 `checkpoint_12500`、`F0=1.0`、无拐杖、stochastic、起始帧 0、
每种子 3.0 s。控制率（10 ms）记录 `qpos/qvel/ctrl/act/actuator_force/`**策略实际收到的 2418 维 obs**；
物理率（2 ms）用"每 10 ms 窗口按其记录的 `ctrl` 重放"重建（该重放在 qpos 上逐位复现），
记录左右脚的**世界系地面反力分量**（`mj_contactForce` 经接触系旋转到世界，按法向朝上定向）、
接触点数与接触点横向范围、全身质心 `subtree_com[1]`、两侧 `calcn` 位置。
参考侧用同一模型对参考 `qpos` 做前向运动学（100 Hz），取质心、足端、躯干系与 16 个 mimic site 的横向偏移。

产物：`runs/phase1/{BWA6,BWA6_knee80}/seed{0..7}.npz` + `reference.npz`；
分析 `scripts/phase1_analyse.py` → `reports/phase1_transitions.csv`、`runs/phase1/summary.json`。

复现的结局与既有记录一致：knee80 的种子 0、5 走到窗口末尾；1、2、3、4、6、7 分别在
**2.17 / 2.22 / 1.95 / 2.20 / 1.89 / 2.15 s** 结束（与旧记录的 2.16/2.21/1.94/2.19/1.88/2.14 同一量级）。

### 1.1 策略侧：质心相对承重足的横向速度（核心量）

定义 `d_com_foot = d/dt(y_CoM − y_承重足)`，向外为正（左脚 +y、右脚 −y）。
按承重相统计（2 ms 竖直力 > 20 N，间隔 < 0.15 s 合并，< 0.10 s 丢弃）：

| 承重相 | BWA6 | BWA6_knee80（跌倒 6 种子） |
|---|---|---|
| **第一个（左）承重相** 均值 ± 范围 | **−3.1 … −26.8 cm/s**（8 种子均值 −10.4） | **+18 … +31 cm/s**（均值 +24） |
| 同相参考值 | −0.6 … −8.7 cm/s | −1.5 … +0.1 cm/s |
| **Δ（仿真 − 参考）** | −0.5 … −19.2 cm/s（均值 −6.9） | **+21 … +32 cm/s** |
| **该相内净漂移** | −9.7 … −20.8 cm | **+43 … +67 cm** |
| 峰值后是否反向（负=会收回） | −17 … −126 cm/s（会收回） | **+37 … +68（持续外加速，从不回头）** |

**符号翻转**：同一条参考族、同一个策略，在 `BWA6` 上第一个承重相里质心相对左脚以约 −10 cm/s
向右移动并能收回；在 `BWA6_knee80` 上以 **+20…+30 cm/s 持续向左**移动且从不减速，
一个承重相内就漂出去 **43–67 cm**。
3.0 s 内质心 y 的总漂移：`BWA6` −0.26…+0.50 m（多为负），`knee80` 跌倒种子 **+0.68…+1.14 m**（全部为正）。

### 1.2 外推质心（XCoM）与支撑多边形

`XCoM_y = y_CoM + ẏ_CoM / ω0`，`ω0 = sqrt(g/l)`，`l = 质心高度 − 足端高度`；
支撑多边形取承重足**接触点的 y 范围**（要求相开始 ≥80 ms 且多边形宽度 ≥5 cm 才判定）。

**结论：这一项不能区分两组，也不能作为判据。** 单足站立时 XCoM 本来就会越出脚掌
（这正是人要走下一步的原因）：`BWA6` 越界时刻 0.12–2.34 s 分布与 `knee80` 的 0.11–1.37 s 重叠。
真正区分的是 1.1 里的**持续单向外加速**，而不是"某一瞬间越界"。

### 1.3 参考侧前额面审计（0.5–2.0 s，`BWA6` vs `BWA6_knee80`）

| 关节（模型零位） | BWA6 均值 | knee80 均值 | max\|Δ\| | 相关 |
|---|---|---|---|---|
| `lat_bending`（骨盆侧倾的等价量） | −2.37° | −2.38° | **1.14°** | 0.995 |
| `axial_rotation`（骨盆旋转） | −3.11° | −3.58° | **1.00°** | 0.997 |
| `hip_adduction_l` | −13.68° | −13.91° | 2.26° | 0.993 |
| `hip_adduction_r` | −19.99° | −19.58° | 5.93° | 0.857 |
| `hip_flexion_l` | 21.65° | 21.61° | 0.56° | 1.000 |
| `flex_extension` | 2.61° | 2.24° | 1.10° | 0.942 |

16 个 mimic site 的横向偏移（躯干系）：**最大差 1.77 cm**（`right_ankle_mimic`），
髋/膝/踝/趾的髋部级 site ≤1.8 cm；质心横向漂移到 2.3 s 时两条参考相差 **2.6 mm**。

`hip_adduction_r` 的 5.93° 差异是瞬时项（相关仍 0.857），出现在右膝屈曲峰附近，
不是持续的前额面改写。

### 1.4 策略侧：侧向地面反力与髋内外展肌

承重相内承重足的 `Fy` 冲量（N·s，向外为正）：`BWA6` 的第一个左承重相全部为负（−6.3…−84.5，
把身体推回右侧）；`knee80` 跌倒种子里出现正号（+9.5 / +9.9 / +12.8：把身体继续推向左侧），
其余为 −0.3…−69.2，方向不一致。

第一个左承重相（0.10–1.30 s）内髋内外展肌（8 种子均值）：

| 肌群 | BWA6 act | knee80 act | Δ | BWA6 \|F\| | knee80 \|F\| |
|---|---|---|---|---|---|
| `glmed_l`（外展） | 0.406 | 0.333 | **−18 %** | 381 N | 329 N |
| `glmin_l` | 0.323 | 0.389 | +20 % | 122 N | 141 N |
| `tfl_l` | 0.867 | 0.987 | +14 % | 229 N | 267 N |
| **`add_l`（内收）** | 0.182 | **0.020** | **−89 %** | 113 N | **13 N** |
| `glmed_r`（外展） | 0.641 | 0.508 | **−21 %** | 537 N | 426 N |
| `add_r`（内收） | 0.457 | 0.482 | +6 % | 281 N | 299 N |

左髋内收肌几乎被关掉、双侧 gluteus medius 各降约 20 %。**但**这些是整体出力差，
指向"前额面控制整体减弱"，不支持把某个单一肌肉认定为因果——不足以单独归因。

---

## Gate 1 判定：**进入 Phase 2B**（跳过 2A）

判据（预设）：
- 若 `knee80` 的前额面参考明显偏离 `BWA6` 且与异常 `Fy` 同步 → 2A；
- 若前额面参考干净、异常侧向冲量来自冻结策略在慢速不对称支撑相上的误响应 → 2B。

实测：**骨盆侧倾/旋转差 ≤1.14°（相关 ≥0.995）、16 个 site 横向差 ≤1.8 cm、质心横向轨迹差 2.6 mm**，
而策略侧的质心相对承重足横向速度从 **−10 cm/s 翻到 +24 cm/s** 并持续到跌倒。
→ 参考的前额面是干净的，跌倒不是重定向副产物。**走 2B，不生成 `_frontal` 参考。**

### Phase 1 的物理解释（一句话）

在 `BWA6_knee80` 上，冻结策略在第一个（左）承重相里给质心注入了持续 **+20…+30 cm/s** 的侧向速度
并且**不减速**（BWA6 上同一量是 −10 cm/s 且会收回），一个承重相内就把质心送出 **43–67 cm**，
于是右足 1.3–1.9 s 落地时身体已经无法被接住，1.9–2.2 s 侧向跌倒。
这不是参考的前额面问题，也不是脚打滑问题（前一轮已排除），而是**侧向速度没有被奖励约束**：
官方奖励里 `root_vel_w_exp=10`、权重 0.1，0.15 m/s 的侧向速度只扣约 0.28 % 总奖励。

---

## Phase 2B：PPO 机制 + 慢速步态奖励（进行中）

Arm 1：`STEPS=64`（0.64 s 跨过单支撑相）、`NENV=32`、`MINIBATCHES=8`、`LR=3e-5` 常数
（`anneal_lr=false`）、`UPDATES=100`、训练 seed 0、RSI 开启、奖励与终止条件不变。
Arm 2：Arm 1 + 奖励权重/exp 与终止阈值覆盖（见下）。

---

## Phase 2B Arm 1：只修 PPO 续训机制（结果：**未通过**）

### 命令与环境

```bash
MOTION=Stroke50/TVC03/BWA6_knee80 NENV=32 STEPS=64 UPDATES=100 MINIBATCHES=8 \
LR=3e-5 SEED=0 RUN=$PWD/runs/finetune/phase2b_arm1_32x64_100u \
EXTRA_ARGS="experiment.anneal_lr=false" bash scripts/train_patient_finetune.sh
```

- 主仓 `61790fa`，`external/MuscleMimic` `47b653d`（未打补丁，逐位一致）。
- 源 checkpoint `artifacts/checkpoints/checkpoint_12500` → 产物
  `runs/finetune/phase2b_arm1_32x64_100u/checkpoints/261210T131458-pid32424-5ebac4/checkpoint_12600`
  （`checkpoint_12550` 为第 50 次更新，仅看趋势）。
- 参考 `Stroke50/TVC03/BWA6_knee80`，sha256 前缀 `2d9117c598dfab03`，676 帧 @10 ms，ROM 17.61°。
- 训练：128,000 transitions，`anneal_lr=false` → LR 恒为 3e-5；RSI 默认开启。
- **资源**：峰值显存 **6522 MiB**（< 7.5 GiB 红线），wall 4:36，最大 RSS 5.9 GiB，单进程。
- 验证集 combined sweep metric：update 50 = 2.5574，update 100 = 2.4881。

### 配对评估（stochastic，seed 0–7，起始帧 0，8 s / 800 步，F0=1.0，无拐杖）

`scripts/eval_walk.py` → `runs/phase2b/arm1_12600/stochastic/`；
冻结组复用 `runs/right_knee_fix/knee80/stochastic/`（协议逐字段核对一致：
`mode/horizon/target_seconds/start_step/f0_*` 全同，仅 checkpoint 不同）。
打分脚本 `scripts/phase2b_gate.py`，输出 `runs/phase2b/gate_arm1/{perseed.csv,gate.json}`。
`v_ref = 0.2621 m/s`（参考片段净位移 1.769 m / 6.75 s，直接由参考 npz 算出）。

| seed | 冻结 结局 | 冻结 d / v | 冻结 航向 / 侧偏 | Arm1 结局 | Arm1 d / v | Arm1 航向 / 侧偏 |
|---|---|---|---|---|---|---|
| 0 | clip_end | 2.55 / 0.377 | 46.3° / 0.57 | clip_end | 1.92 / 0.284 | 38.6° / 0.30 |
| 1 | 跌倒 2.17 s | 1.03 / 0.476 | 84.2° / 1.18 | 跌倒 2.23 s | 0.97 / 0.434 | 82.8° / 1.17 |
| 2 | 跌倒 2.22 s | 0.67 / 0.302 | 105.7° / 1.25 | 跌倒 2.01 s | 0.87 / 0.432 | 71.7° / 0.99 |
| 3 | 跌倒 1.95 s | 1.13 / 0.580 | 60.1° / 1.20 | 跌倒 1.91 s | 1.02 / 0.534 | 63.7° / 1.15 |
| 4 | 跌倒 2.20 s | 1.01 / 0.461 | 85.3° / 1.34 | 跌倒 2.05 s | 0.99 / 0.483 | 78.8° / 1.22 |
| 5 | clip_end | 1.76 / 0.261 | 67.3° / 0.32 | clip_end | 1.78 / 0.263 | 72.1° / 0.34 |
| 6 | 跌倒 1.89 s | 1.23 / 0.649 | 44.2° / 0.93 | 跌倒 1.94 s | 1.19 / 0.615 | 49.2° / 0.90 |
| 7 | 跌倒 2.15 s | 0.90 / 0.419 | 84.8° / 1.29 | **clip_end** | 2.25 / 0.333 | 66.2° / 1.14 |

**Gate 判定（预先固定）**：

| 条件 | 阈值 | Arm 1 实测 | 通过 |
|---|---|---|---|
| G1 完成率 | ≥ 6/8 | 3/8（seed 0、5、7） | 否 |
| G2 走完回合平均前进 | ≥ 1.9 m | 1.98 m | 是 |
| G3 真实沿参考行走（v/v_ref ∈[0.85,1.15] 且航向 <30°） | ≥ 6/8 | 0/8 | 否 |
| G4 官方奖励不低于冻结组 90 % | — | 560.8 vs 560.4（均值） | 是 |

### 右膝承重期指标（`scripts/analyze_knee80_finetune.py`，输出 `runs/phase2b/analysis_arm1`）

| 指标 | 冻结 | Arm 1 | 患者 |
|---|---|---|---|
| 走完回合承重期右膝活动范围 | 19.14°（seed 0/5） | 21.43°（seed 0/5/7） | 16.6°（目标 15–18°） |
| 走完回合最伸直时刻 | 0.78 s | 0.83 s | 0.47 s（参考 0.51 s） |

### 结论与判读

1. **Arm 1 基本没改变失败机制**：6 个失败种子仍在 1.91–2.23 s（冻结 1.89–2.22 s）跌倒，
   只把 seed 7 从跌倒变成走完，完成率 2/8 → 3/8。说明"STEPS 20→64 + LR 不退火"
   这一组机制修复**不足以**跨过第一次支撑转换。
2. **一个此前没被量化的事实**：*所有*回合的前进速度都显著高于参考——失败回合
   `v/v_ref` 为 1.66–2.35，冻结两个"走完"回合为 1.44 和 1.00。也就是说策略在头 2 s
   是"冲"着走的，参考 0.262 m/s 的慢速患者步态它并不打算跟。这给 Arm 2（加重
   `root_vel` 项、收紧 `root_pos` exp）提供了直接的单因子动机。
3. **航向误差全部 ≥ 38°**，即使走完的回合也一样（冻结 46°/67°，Arm 1 39°/72°/66°），
   侧偏 0.30–1.15 m。G3 因此 0/8。这与 Q1 的开环结构一致：侧向*位置*不可观测，
   只能靠侧向*速度*（第 88 维）间接约束。
4. 右膝承重期活动范围反而从 19.14° 变到 21.43°，时刻从 0.78 s 推到 0.83 s，
   离患者（16.6°、0.47 s）更远。**"只修 PPO 机制"没有带来任何右膝改善。**

---

## Phase 2B Arm 2：Arm 1 + 慢速步态奖励与终止阈值覆盖（结果：**未通过**）

### 命令与生效配置

```bash
MOTION=Stroke50/TVC03/BWA6_knee80 NENV=32 STEPS=64 UPDATES=100 MINIBATCHES=8 \
LR=3e-5 SEED=0 RUN=$PWD/runs/finetune/phase2b_arm2_32x64_100u \
EXTRA_ARGS="experiment.anneal_lr=false \
  experiment.env_params.reward_params.root_vel_w_sum=0.25 \
  +experiment.env_params.reward_params.root_vel_w_exp=50.0 \
  experiment.env_params.reward_params.root_pos_w_sum=0.20 \
  +experiment.env_params.reward_params.root_pos_w_exp=35.0 \
  experiment.env_params.reward_params.qpos_w_sum=0.35 \
  experiment.env_params.reward_params.rquat_w_sum=0.10 \
  experiment.env_params.terminal_state_params.root_deviation_threshold=0.4 \
  experiment.env_params.terminal_state_params.mean_site_deviation_threshold=0.4" \
  bash scripts/train_patient_finetune.sh
```

**生效核对**：`runs/finetune/phase2b_arm2_32x64_100u/hydra/.hydra/config.yaml` 里
`root_vel_w_sum: 0.25`、`root_vel_w_exp: 50.0`、`root_pos_w_exp: 35.0`、`qpos_w_sum: 0.35`、
`rquat_w_sum: 0.1`、两个终止阈值 `0.4`、`anneal_lr: false` 均已落地（评估仍用 validation 的 0.5 阈值，
与冻结组协议保持一致）。产物
`runs/finetune/phase2b_arm2_32x64_100u/checkpoints/261210T132132-pid43616-ee615a/checkpoint_12600`。
峰值显存 6520 MiB，wall 4:36。

### 配对评估（同协议，seed 0–7）

| seed | 冻结 | Arm 2 | 冻结 v/v_ref | Arm 2 v/v_ref | 冻结 侧偏 | Arm 2 侧偏 |
|---|---|---|---|---|---|---|
| 0 | clip_end | clip_end | 1.44 | 1.38 | 0.57 | 0.55 |
| 1 | 跌倒 2.17 | 跌倒 2.18 | 1.82 | 1.74 | 1.18 | 1.17 |
| 2 | 跌倒 2.22 | 跌倒 2.22 | 1.15 | 1.20 | 1.25 | 1.26 |
| 3 | 跌倒 1.95 | 跌倒 1.99 | 2.21 | 2.14 | 1.20 | 1.18 |
| 4 | 跌倒 2.20 | 跌倒 2.32 | 1.76 | 1.43 | 1.34 | 1.38 |
| 5 | clip_end | clip_end | 1.00 | 1.11 | 0.32 | 0.36 |
| 6 | 跌倒 1.89 | 跌倒 1.89 | 2.48 | 2.40 | 0.93 | 0.93 |
| 7 | 跌倒 2.15 | 跌倒 2.26 | 1.60 | 0.77 | 1.29 | 1.45 |

Gate：G1 2/8 ✗、G2 2.09 m ✓、G3 0/8 ✗、G4 ✓。**Arm 2 与冻结组在每一个种子上都落在同一结局，
跌倒时刻差 ≤ 0.11 s，侧偏差 ≤ 0.16 m。**

### Arm 2 的机制量（与 Phase 1 同一度量，`runs/phase2b/capture_arm2`）

3 s 高分辨率重放复现了评估结局（跌倒 2.18/2.22/1.99/2.32/1.89/2.26 s，seed 0、5 存活），
第一次左侧支撑期"质心相对承重足的横向速度"：

| seed | 冻结 knee80 | Arm 2 | 冻结 净漂移 | Arm 2 净漂移 |
|---|---|---|---|---|
| 0（存活） | -2.8 cm/s | -5.2 | -7.1 cm | -11.9 cm |
| 1 | +20.2 cm/s | +21.6 | +43.0 cm | +46.9 cm |
| 2 | +30.5 cm/s | +29.3 | +67.3 cm | +64.7 cm |
| 3 | +28.0 cm/s | +26.2 | +54.3 cm | +51.9 cm |
| 4 | +22.9 cm/s | +21.7 | +50.0 cm | +50.0 cm |
| 5（存活） | -8.7 cm/s | -2.7 | -20.5 cm | -8.2 cm |
| 6 | +19.2 cm/s | +19.8 | +36.2 cm | +37.2 cm |
| 7 | +24.3 cm/s | +31.3 | +51.6 cm | +70.4 cm |

**加权的侧向速度惩罚、收紧的终止阈值、0.64 s 的 rollout 都没有改变这条曲线**——数量级完全一致。

## Phase 2B 的关键诊断：这一轮训练**功率不足**，不是奖励假设被证伪

把两个 Arm 的 checkpoint 与 `checkpoint_12500` 逐叶比较全参数相对变化（`scripts/phase2b_weight_delta.py`，读 `train_state.params`，53 个叶节点）：

| checkpoint | ‖Δθ‖/‖θ‖ | `actor/block0_proj/kernel` 最大 \|Δ\| | `actor/res_gate_0/1` 最大 \|Δ\| |
|---|---|---|
| Arm 1 `checkpoint_12600` | **3.09e-3** | 7.1e-4 | 9.2e-4 / 1.6e-3 |
| Arm 2 `checkpoint_12600` | **3.26e-3** | 9.2e-4 | 1.5e-4 / 2.8e-4 |

即 128,000 transitions 只让策略参数动了 **0.31–0.33 %**（原训练 budget 2.05e9 步，本轮为其 0.006 %），
且 `residual_gate_init=-2.0`（λ≈0.12）把残差支路的动作权限也压在 12 % 附近。
Arm 2 验证集 combined sweep metric 还从 2.5550 降到 2.5066。

**因此"奖励改动没有改变行为"的正确表述是：这一轮没有足够权限把它改变。**
冻结组与两个 Arm 的跌倒时刻、侧向漂移速率、航向误差都在同一水平，是因为策略几乎没被训练动，
而不是因为"奖励对侧向漂移无效"。把 Arm 1/Arm 2 当作"奖励路径已证伪"会犯证据强度错误。

### 由此启动的单因子补测：Arm 3（只改训练预算，12×）

配置与 Arm 2 逐字段相同，只把 `UPDATES` 100 → 1200（2.46 M transitions），LR 仍为常数 3e-5，
其余完全不改。目的：把 ‖Δθ‖/‖θ‖ 至少推进一个数量级，再看侧向漂移曲线是否移动。
若 1200 次更新后机制量仍不变，才能说"在本策略容量与观测结构下，调奖励权重无法跨过第一次支撑转换"。

## 验收门槛 G3 自身的校准问题（用已验收的 BWA6 基线做对照）

冻结策略在**原始 `BWA6`**（此前已按 8/8 走完接受）上的实测（`runs/right_knee_fix/base/stochastic`，
同协议 8 s / 800 步 / stochastic / seed 0–7，`v_ref` 同为 0.2621 m/s）：

| seed | 结局 | v/v_ref | 最大航向误差 | 最大侧偏 |
|---|---|---|---|---|
| 0 | clip_end | 1.39 | 28° | 0.53 |
| 1 | clip_end | 1.18 | 68° | 0.30 |
| 2 | clip_end | 1.50 | 30° | 0.56 |
| 3 | clip_end | 0.80 | 49° | 0.27 |
| 4 | clip_end | 1.21 | 32° | 0.33 |
| 5 | clip_end | 1.11 | 33° | 0.21 |
| 6 | clip_end | 1.07 | 62° | 0.74 |
| 7 | clip_end | 1.04 | 30° | 0.30 |

**结论 1**：`v/v_ref ∈[0.85,1.15]` 与"航向 <30°"这两条绝对门槛，连已验收的 BWA6 基线自己都过不了
（BWA6 上 v/v_ref 0.80–1.50、航向 28–68°，8/8 却都走完了）。所以 G3 必须改成**相对判据**
（"不比 BWA6 基线更差"），不能当成绝对通过线；本轮所有 G3 失败都应据此重新解读。
**结论 2**：真正把"走完"和"跌倒"分开的量是**前 2 s 的侧偏幅度**——
BWA6 全程最大侧偏 0.21–0.74 m；`knee80` 上两个走完回合 0.32 / 0.57 m，
六个跌倒回合 0.93–1.34 m。这条 0.9 m 附近的分界与 Phase 1 的 +20…+30 cm/s 单向横向质心速度一致。
**结论 3**：过速（1.2–1.5×）是本策略在 BWA6 上**本来就有**的行为，不是 knee80 特有的触发条件，
因此不宜把"降低前向速度"当作首要修复目标。

---

## Phase 2B Arm 3：只把训练预算放大 12×（Arm 2 配置不变）

```bash
MOTION=Stroke50/TVC03/BWA6_knee80 NENV=32 STEPS=64 UPDATES=1200 MINIBATCHES=8 \
LR=3e-5 SEED=0 RUN=$PWD/runs/finetune/phase2b_arm3_32x64_1200u EXTRA_ARGS="<与 Arm 2 完全相同>" \
bash scripts/train_patient_finetune.sh
```

- 2.46 M transitions，常数 LR 3e-5，单进程，峰值显存 **6524 MiB**，wall **43:55**，RSS 5.9 GiB。
- checkpoint：`…/261210T132855-pid50597-fc94df/checkpoint_13100`（600 次更新，中途）
  与 `checkpoint_13700`（1200 次更新，主结果）。
- 验证集 combined sweep metric：600 → 2.5380，1200 → **2.4136**（**下降**）。

### 结果：非单调，先改善后崩溃

| 回合 | 冻结（100 % 预算=0.006 %） | Arm 3 @600 次更新（1.23 M） | Arm 3 @1200 次更新（2.46 M） |
|---|---|---|---|
| 走完（clip_end） | 2/8（s0、s5） | **5/8（s0、s2、s4、s5、s7）** | **0/8** |
| 跌倒时刻 | 1.89–2.22 s | 2.16、2.33、2.05 s | 2.04–3.62 s |
| 最大侧偏（走完回合） | 0.57 / 0.32 m | 0.28、1.33、1.70、0.32、0.43 m | — |
| 最大航向误差（走完回合） | 46°/67° | 41°、100°、106°、67°、93° | — |
| 前进距离 | 2.55 / 1.76 m | 1.92、1.77、2.23、1.82、1.60 m（均值 1.87） | **−0.09 / −0.30 / −0.84 m（后退出走）** |
| 参数相对变化 ‖Δθ‖/‖θ‖ | — | **6.12e-3** | （更多） |

Arm 3 @1200 出现**倒退**：seed 0、4、7 的前进距离为负、航向误差 140–180°，即策略学会了掉头/横move，
而修改后的奖励并不排斥这种解。验证集指标同步下滑。

### 右膝承重期指标（Arm 3 @600，5 个走完回合；`runs/phase2b/analysis_arm3_600`）

| 指标 | 冻结（2 回合） | Arm 1（3） | Arm 3 @600（5） | 患者 |
|---|---|---|---|---|
| 承重期右膝活动范围 | 19.14° | 21.43° | 20.26° | 16.6°（工程目标 15–18°） |
| 最伸直时刻 | 0.78 s | 0.83 s | **0.70 s** | 0.47 s（参考 0.51 s） |

## Gate 2 判定：**未通过（Phase 2B 的两个方向都失败）**

| 臂 | 完成率 | 走完平均前进 | 承重期右膝活动 | 最伸直时刻 | 结论 |
|---|---|---|---|---|---|
| 冻结 `checkpoint_12500` | 2/8 | 2.16 m | 19.14° | 0.78 s | 基线 |
| Arm 1 机制修复 | 3/8 | 1.98 m | 21.43° | 0.83 s | 无改善 |
| Arm 2 奖励+终止覆盖 | 2/8 | 2.09 m | 未跑（0–2 完成者同冻结） | — | 无改善 |
| Arm 3 @600（12× 预算） | 5/8 | 1.87 m | 20.26° | 0.70 s | 接近但未达门槛，侧偏恶化 |
| Arm 3 @1200 | 0/8 | —（出现负前进） | — | — | 崩坏 |

- 硬性验收要求"≥6/8 走完 + 走完平均 ≥1.9 m + 真实沿参考行走"。**最好一臂（Arm 3 @600）为 5/8、1.87 m**，
  且走完回合的侧偏 1.33–1.70 m、航向 93–106°，明显差于 BWA6 基线（侧偏 ≤0.74 m、航向 ≤68°）。
- 右膝没有任何一臂落进 15–18°；最伸直时刻从 0.78 s 改善到 0.70 s，仍远未到 0.47 s。
- **因此不进入 Phase 3。**

## 止损判定与决策请求

Phase 2B 三条路径（机制、奖励权重、预算）实测结论：

1. **奖励权重方向**不是"无效"，而是"有效但方向不对"：加重 `root_vel`/`root_pos` 并收紧终止阈值后，
   短预算下行为几乎不动（‖Δθ‖/‖θ‖ = 3.3e-3，侧向漂移曲线逐种子一致），
   12× 预算下先改善到 5/8，再在 1200 次更新崩坏成 0/8 并出现后退出走。
   说明这条奖励形状在慢速不对称参考上**不稳定**，不是"再多算力就能过"。
2. 三个臂的所有失败回合仍然精确落在 **1.9–2.3 s 的第一次支撑转换**，与冻结组一致；
   Phase 1 的机制量（质心相对承重足 +20…+30 cm/s 单向横向速度、`add_l` 激活 0.182→0.020）
   在两个 Arm 中都没有被改变。**根因定位不变，修复手段用尽。**
3. 与 Q1 合起来看，结构性缺陷是：**侧向位置在观测里完全不存在（开环）**，
   策略只能看到侧向速度；一旦参考让它进入 1.9–2.3 s 的支撑转换，
   没有位置误差可用来纠偏，任何奖励权重都只能间接、缓慢地塑造它。

**决策请求（需要你确认后才执行）**：允许把这个能力交给策略——二选一，均为单因子：

- **选项 A（推荐，最小侵入）**：在观测里追加 2 维"交叉偏移反馈"，即
  `root x,y` 相对参考当前帧的水平差（当前被 `FreeJointPosNoXY` 移除）。
  观测维数 2418 → 2420，首层 kernel 需扩两列（新列零初始化，其余权重逐位保留，
  因此初始策略行为与 `checkpoint_12500` 完全一致）。预期判据：冻结权重 + 2 维反馈（不训练）
  若仍失败，则微调 600 次更新后 ≥6/8 走完、侧偏 ≤0.9 m、航向 ≤68°（BWA6 基线水平）。
- **选项 B（不碰观测）**：把 `residual_gate_init` 从 −2.0 提到 0.0（残差权限 12 % → 50 %），
  其余同 Arm 3 @600。预期判据：若 600 次更新后仍 <6/8，则"不改观测无法解决"成立，
  回到选项 A。代价：多一次 ~25 min 训练 + ~5 min 评估。

在得到你的选择前，不再消耗算力训练。

---

## 交付索引（Phase 0–2）

- 精简总结与决策请求：[`reports/hemiparetic_adaptation_summary.md`](hemiparetic_adaptation_summary.md)
- 逐种子配对表（5 个臂 × 8 种子）：[`reports/phase2b_perseed.csv`](phase2b_perseed.csv)
- 汇总图：[`reports/figures/phase2b_arms_overview.png`](figures/phase2b_arms_overview.png)
- 新增脚本：`scripts/phase1_capture.py`、`scripts/phase1_analyse.py`、`scripts/phase1_obs_norm.py`、
  `scripts/phase2b_gate.py`、`scripts/phase2b_plot.py`、`scripts/phase2b_weight_delta.py`
- 参考文件未被改动：`BWA6` sha256 前缀 `241b6a3f…`、`BWA6_knee80` sha256 前缀 `2d9117c598dfab03`
- `external/MuscleMimic` 仍为 `47b653d`，无本地补丁；`musclemimic_models==1.0.5` 未变。
