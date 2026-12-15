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

**坐标系更正（2026-12-14 实测）**：这段 rpos 是 `p_site − p_pelvis_mimic` 的**世界系**差值
（与 `mj_forward` 逐位吻合到 0.000000），不是先前写的"在 pelvis site 系下表达"；`dq_free`
第 87–89 维同样是**世界系**线速度。本片段的初始朝向是 `yaw = 1.331 rad ≈ 76°`，
因此世界 y 主要是**沿轨方向**、世界 x 主要是**横向**。下面的数值（由记录到的 obs 直接算出）
不受影响，但**不能**把第 88 维称作"侧向速度"、把第 1990 维称作"横向位置"；
第 1990 维是**竖直**分量（膝盖/根高度下沉）。

用冻结统计量把 `0.5–2.0 s`（8 种子合并）逐维归一化后的 p1–p99 行程（`runs/phase1/obs_norm.json`）：

| 量 | 维 | BWA6 归一化 p1…p99 | `BWA6_knee80` 归一化 p1…p99 |
|---|---|---|---|
| 根速度 世界 x | 87 | 0.33…1.79 | 0.28…2.81 |
| **根速度 世界 y** | 88 | −1.37…0.70 | **−0.80…+4.67** |
| 根速度 世界 z | 89 | −1.41…1.42 | **−11.17…+1.66** |
| `right_knee_mimic` rpos（世界 x/y/z） | 1988/89/90 | 1.47…2.56 σ | **z: +0.67…+11.17** |
| `right_knee_mimic` rangles | 2075–2080 | 2.3…4.0 σ | 4.7…7.4 σ |
| `right_knee_mimic` rvel | 2132–2134 | 2.7…3.2 σ | 5.2…7.4 σ |
| `knee_angle_r`（q_all_pos） | 64 | −0.84…1.39 | −1.00…2.53 |

**结论**：归一化**没有压平**任何右膝或慢速信号——恰恰相反，`BWA6_knee80` 上这些量的 z 值在跌倒前
被推到 **+4.7σ（世界 y 根速度）到 +11.2σ（右膝 site 竖直位置 / 世界 z 根速度）**，即模拟状态早已
远离训练分布。所以"信号被冻结统计量冻结/压平"这个假设**证伪**；数据支持的是 Q1 那条结构缺陷：
水平位移没有可观测误差项，策略只能看到**世界系**速度（87–89 维），而它不会自己把世界系换成
机身航向系。这条 11σ 的偏离同时给出一个描述性的前置警报量，实测（`z(dim 88) > 2` 首次越线时刻
vs 回合结束时刻）：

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

即"归一化世界 y 根速度越过 2σ"在 6 个失败回合中全部于跌倒前 0.42–0.79 s 出现，2 个存活回合与
`BWA6` 全部 8 个回合均不触发（14/14 分离）。这只是描述性的早期失效指示，不作为验收门槛；
它与"过速"是同一现象的两面（所有回合 v/v_ref 都偏高），因此不构成独立诊断。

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

---

## Phase 2C（选项 A）：局部航向系 3 维闭环反馈（观测 2418 → 2421）

决策依据见 `reports/hemiparetic_adaptation_summary.md` §6：Phase 2B 三条路径失败后，
唯一未被触及的结构缺陷是"水平位置与航向不可观测"（Q1 开环）。本轮按你的指示执行选项 A，
并做三项实现修正：投影到**角色当前 yaw-only 航向系**、同时扩 **Actor 与 Critic** 首层和归一化统计量、
把 Arm 3 过激的奖励/终止阈值回调到温和档。

### 2C.0 代码改动（可逆补丁）

- `patches/0002-obs-local-root-xy-yaw-feedback.patch`（+62 行，2 个文件）：
  `musclemimic/core/goals/trajectory.py` 新增 `enable_root_xy_yaw_feedback`（默认 `false`）
  与 `_root_xy_yaw_feedback()`；`fullbody/conf_fullbody.yaml` 的 `goal_params` 增加同名开关默认关闭。
- `patches/apply_root_xy_yaw_feedback.sh`：与 0001 同规范的幂等 apply/reverse 脚本（已实测正向、
  幂等、反向三条路径干净，反向后 `git status` 为空）。
- 反馈量的定义（`t` 为当前控制步）：

  ```
  d_xy  = qpos_sim[0:2] - (qpos_ref[0:2] - qpos_ref_init[0:2])     # 与 MimicReward 的 root_pos 同一基准
  dx_local =  cos(yaw_sim)·dx + sin(yaw_sim)·dy                     # 前后
  dy_local = -sin(yaw_sim)·dx + cos(yaw_sim)·dy                     # 左右
  dyaw     = wrap_to_pi(yaw_sim - yaw_ref)                          # [-π, π]
  ```

  其中 `yaw = atan2(2(wz+xy), 1-2(y²+z²))`，与奖励里 `quat_to_yaw` 完全同一公式。

### 2C.1 Gate 0：0 步逐位自检（全部通过，`runs/gate0_obs2421/report.json`）

命令：`PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/obs2421_gate0.py`

| 检查 | 内容 | 结果 |
|---|---|---|
| C1 默认关闭 | 开关关闭时 120 步 rollout 对比**打补丁前**采集的 `runs/phase1/BWA6_knee80/seed0.npz` | `obs` 维 2418；`qpos/qvel/ctrl/act/obs` 最大 \|Δ\| 全部 **0.0** ✅ |
| C2 扩维未训练 | 扩维 checkpoint（2421）对冻结 checkpoint（2418），同种子 120 步 | `qpos/qvel/ctrl/act/reward` 最大 \|Δ\| 全部 **0.0**；同时新增 3 维逐帧非零（max 0.652），证明它们是活的 ✅ |
| C3 有限差分 | 手动 +0.1 m 根 x / +0.1 m 根 y / +0.1 rad yaw | 仅末 3 维（+ 合法联动维）变化；`yaw+0.1` → `dyaw = 0.09999999`；x/y 扰动投影后模长 0.1、互相正交（旋转角 ψ=1.331 rad 一致）；t=0 时三维 = `(0, 0, −2.8e-8)` ✅ |
| C4 归一化 | 新维初值 | `var = [0.0625, 0.0625, 0.1225]`（正初值），`mean = 0`；冻结 `count = 2.048e9` 使这三项在整个微调期间基本不动 ✅ |

C2 的 0.0 说明三列零权重让新输入在数学上完全不可见（`x_new @ 0 = 0`），所以**初始策略与
`checkpoint_12500` 完全等价**；C3 说明前向/侧向不会在偏航后互换含义（这是直接选用航向系而非
世界系的理由）。

### 2C.2 扩维 checkpoint

`scripts/expand_ckpt_obs.py` → `runs/finetune/ckpt_12500_obs2421/checkpoint_12500`
（`expand_summary.json` 记录全部 8 个被扩维的叶节点：actor/critic 各 2 个 `block0*` kernel，
以及 opt_state 里对应的 4 个 Muon `mu` 缓冲；`run_stats` 的 mean/var 各补 3 项）。
**checkpoint 自带 config 也写了 `enable_root_xy_yaw_feedback: true`**，因此
`build_eval_bundle` 会据此重建 2421 维环境，评估端不需要额外开关。

### 2C.3 训练（单训练种子，600 次更新，温和奖励）

```bash
RESUME=$PWD/runs/finetune/ckpt_12500_obs2421/checkpoint_12500 \
MOTION=Stroke50/TVC03/BWA6_knee80 NENV=32 STEPS=64 UPDATES=600 MINIBATCHES=8 LR=3e-5 SEED=0 \
RUN=$PWD/runs/finetune/obs2421_a_32x64_600u \
EXTRA_ARGS="experiment.anneal_lr=false \
  experiment.env_params.goal_params.enable_root_xy_yaw_feedback=true \
  +experiment.checkpoint_interval=100 \
  experiment.env_params.reward_params.root_vel_w_sum=0.20 \
  +experiment.env_params.reward_params.root_vel_w_exp=25.0 \
  experiment.env_params.reward_params.root_pos_w_sum=0.15 \
  +experiment.env_params.reward_params.root_pos_w_exp=20.0 \
  experiment.env_params.reward_params.qpos_w_sum=0.25 \
  experiment.env_params.reward_params.rquat_w_sum=0.05 \
  experiment.env_params.terminal_state_params.root_deviation_threshold=0.6 \
  experiment.env_params.terminal_state_params.mean_site_deviation_threshold=0.6" \
  bash scripts/train_patient_finetune.sh
```

- 1.23 M transitions（32×64×600），常数 LR 3e-5，RSI 开，`residual_gate_init=-2.0` 不变。
- **峰值显存 7075 MiB**（< 7.5 GiB 红线；比 Arm 3 的 6524 高，是 2421 维首层的开销），wall **33:48**，RSS 5.84 GiB，单进程。
- checkpoint（**step 计数从头开始**，所以名字是 99/199/…；映射为 100/200/…/600 次更新）：
  `runs/finetune/obs2421_a_32x64_600u/checkpoints/261214T075309-pid23712-184949/checkpoint_{99,199,299,399,499,599}`
- 验证集 combined sweep metric：@300 = 2.5399，@600 = **2.4477**（与 Arm 3 的 2.5380/2.4136 同量级，同样后期下滑）。

### 2C.4 配对 8 种子评估（同协议：stochastic / seed 0–7 / 8 s / 800 步 / 起始帧 0 / F0=1.0 / 无拐杖）

| seed | 冻结 | obs2421 @200 | @400 | @600 |
|---|---|---|---|---|
| 0 | clip_end (2.55 m, 侧偏 0.57) | **clip_end** (1.47, 0.29) | 跌倒 2.62 s（转头） | 跌倒 2.31 s（转头） |
| 1 | 跌倒 2.17 | 跌倒 2.33（1.02） | 跌倒 2.34（1.09） | 跌倒 2.18（1.06） |
| 2 | 跌倒 2.22 | **clip_end** (1.59, 0.40) | **clip_end** (1.92, 0.33) | 跌倒 3.18（倒退） |
| 3 | 跌倒 1.95 | 跌倒 2.07（1.32） | 跌倒 2.03（1.23） | 跌倒 2.04（1.22） |
| 4 | 跌倒 2.20 | **clip_end** (1.71, 0.30) | 跌倒 2.35（倒退） | 跌倒 2.69（倒退） |
| 5 | clip_end (1.76, 0.32) | **clip_end** (1.52, 0.27) | **clip_end** (1.63, 1.19) | 跌倒 2.71（倒退） |
| 6 | 跌倒 1.89 | 跌倒 2.09（1.18） | 跌倒 2.09（1.12） | 跌倒 1.97（0.97） |
| 7 | 跌倒 2.15 | **clip_end** (1.86, 0.41) | **clip_end** (1.49, 0.38) | 跌倒 3.38（倒退） |
| **走完** | **2/8** | **5/8** | **3/8** | **0/8** |
| 走完平均前进 | 2.16 m | **1.63 m** | 1.68 m | — |
| 走完最大侧偏 | 0.57 m | **0.27–0.41 m** | 0.33–1.19 m | — |
| 走完最大航向 | 46–67° | **37–61°** | 62–105° | — |
| 走完官方奖励 | 531 / 589 | **574–616** | 521–624 | — |

逐种子原始表：`reports/phase2b_perseed.csv`（新增 obs2421_200/400/600 三组）；
图：`reports/figures/obs2421_arms_overview.png`。

**Gate（预先固定）**：

| 条件 | 阈值 | @200 | @400 | @600 |
|---|---|---|---|---|
| G1 完成率 | ≥ 6/8 | 5/8 ✗ | 3/8 ✗ | 0/8 ✗ |
| G2 走完平均前进 | ≥ 1.85 m | 1.63 ✗ | 1.68 ✗ | — |
| G3 侧偏 ≤0.80 m 且航向 ≤68° | 全部走完回合 | **5/5 ✓** | 1/3 ✗ | — |
| G4 奖励不低于冻结 | — | ✓（599 vs 560） | ✓ | ✗ |

### 2C.5 右膝承重期（`scripts/analyze_knee80_finetune.py`，@200 的 5 个走完回合）

| 指标 | 冻结（2 回合） | Arm 3 @600（5） | obs2421 @200（5） | 患者 |
|---|---|---|---|---|
| 承重期右膝活动范围 | 19.14° | 20.26° | **21.03°** | 16.6°（目标 15–18°） |
| 最伸直时刻 | 0.78 s | 0.70 s | **0.78 s** | 0.47 s |

### 2C.6 机制复核（@200，`runs/obs2421/capture_at199`，3 s / 8 种子）

3 s 重放精确复现评估结局（存活 0/2/4/5/7，跌倒 2.33/2.07/2.09 s）。
第一左侧支撑期"质心相对承重足的横向速度"（负值 = 向支撑足内侧、即 BWA6 的健康方向）：

| seed | 冻结 knee80 | obs2421 @200 | 是否走完 |
|---|---|---|---|
| 0 | −2.8 cm/s | **−9.5** cm/s（净 −22.8 cm，反向 −107.8） | 是 |
| 2 | +30.5 | **−4.8**（净 −12.0） | 是 |
| 4 | +22.9 | **−3.3**（净 −9.9） | 是 |
| 5 | −8.7 | **−7.8**（净 −18.9） | 是 |
| 7 | +24.3 | **−9.4**（净 −22.3，反向 −106.9） | 是 |
| 1 | +20.2 | **+10.9**（净 +25.2） | 否 |
| 3 | +28.0 | **+29.6**（净 +61.1） | 否 |
| 6 | +19.2 | 第二支撑期 **+43.9** | 否 |

即：**5 个存活回合的横向质心速度全部转成负值并出现反向（BWA6 型），3 个跌倒回合全部保持正值**——
与"侧偏幅度 ≤0.41 m vs ≥0.97 m"完全一致。

髋内收肌（`addlong_l`，0.5–2.0 s 均值，逐种子）：

| 策略 | act（8 种子） | 力 |
|---|---|---|
| 冻结 `checkpoint_12500` | 0.219 / 0.044 / 0.024 / 0.098 / 0.054 / 0.339 / 0.059 / 0.065（均值 0.113） | −195…−4 N |
| obs2421 @200 | 0.470 / 0.022 / 0.263 / 0.122 / 0.445 / 0.352 / 0.078 / 0.260（均值 **0.252**） | −422…−9 N |

即 Phase 1 里被"关掉"的那组肌肉在本权重下**激活约翻倍**（0.113 → 0.252）。
*注：本轮顺带修掉了 `phase1_analyse.py` 的两个缺陷——`muscle_audit` 之前把 checkpoint 硬编码成
`checkpoint_12500`（对微调策略做审核时会读错策略），以及 `per_muscle` 里用列位置而不是执行器索引
取值（会让左右两侧打印成同一组数）。上表是修正后重跑的。*

### 2C.7 关键诊断：策略几乎**没有读取**新增的 3 维

**权重层面**（`scripts/phase2b_weight_delta.py`，新增列 rms 对比原有行 rms）：

| checkpoint | ‖Δθ‖/‖θ‖ | actor 首层新增 3 行 rms | 原有行 rms | 比值 |
|---|---|---|---|---|
| @100 | — | 6.6e-5 | 3.78e-2 | 0.002 |
| @600 | 5.9e-3 | **1.8e-4** | 3.49e-2 | **0.005** |

**动作层面**（`scripts/obs2421_sensitivity.py`：在真实回放状态上把单个观测维 +1（一个归一化单位），
量确定性动作的平均变化；42 个旧维取中位数作参照，@200）：

| 探针 | 3 个帧的敏感性（均值） | 相对旧维中位数 |
|---|---|---|
| 单个旧观测维 | 4.3e-2 | 1.00 |
| `dx_local` | 1.06e-4 | 0.25 % |
| `dy_local` | 2.3e-4 | 0.55 % |
| `dyaw` | 4.1e-5 | 0.10 % |
| 三维同时 | 1.9e-4 | **0.45 %** |

**结论：@200 的 5/8 改善不能归因于新反馈——策略基本没在用它。** 归因只能落在
"200 次更新的普通权重漂移（‖Δθ‖/‖θ‖≈5.9e-3）+ 温和奖励/终止覆盖"上，而这条路径
（Arm 3 @600 同样是 5/8、但侧偏 1.33–1.70 m）无法稳定越过 6/8。

零初始化输入通道要用起来，其权重必须从 0 长到 ~3.5e-2（原来行的量级），即 **~200 倍**；
600 次更新只走到 0.5 %。**在 3e-5 常数 LR、Muon 归一化更新、2.46 M transitions 的预算下，
安装一条新的输入通道本身就不在可达范围内**，这与"奖励权重改动无效"是同一类功率问题。

## Gate 2C 判定：**未通过（情况 3，按预设止损）**

- 三个检查点全部 < 6/8（5/8、3/8、0/8），且 @400 起再次出现**后退出走**（前进 −0.64 / −0.81 m，航向 137–180°），
  说明这条奖励/终止设置仍然不稳定，与本轮是否加了 3 维反馈无关（Arm 3 在同样预算下也是 @600 崩坏）。
- 唯一实质改善：**侧偏与航向**。走完回合侧偏从 0.57 m 降到 0.27–0.41 m、航向从 46–67° 降到 37–61°，
  机制量（横向质心速度）也从单向正转成负并出现反向；但这条改善出现在策略**没有使用新观测**的情况下，
  因此它是"温和奖励 + 权重漂移"的产物，不是闭环反馈的证据。
- 右膝承重期反而略差（21.03° vs 冻结 19.14°，目标 15–18°），最伸直时刻无改善（0.78 s）。
- 按 §2C 预设的止损规则：**不再加预算、不再调奖励、不跑 SEED=1**。

### 下一步（需要你决策，本轮不执行）

1. **要让 3 维反馈真正生效，必须让它"不必从零长出权重"**：把新增列的初始化改成小但非零
   （例如与其他输入行同分布、按 1e-2 缩放），或在扩维后先做一段只训练首层的预热；
   当前 0 初始化 + 3e-5 LR + 600 updates 的组合在结构上不可能用上它。
2. **奖励/终止设置仍会后期崩坏**：@400 起出现转头倒退。若要继续，应先把"倒退"从奖励里显式排除
   （例如对 `root` 前进方向与参考方向夹角设硬终止），再做预算加长，而不是继续加步数。
3. 右膝跟踪需要在参考层再动（`BWA6_knee80` 承重期幅度仅 13.69°，患者 16.6°/0.47 s），
   这与策略层无关，是上一轮已确认的结论。

---

## 交付索引（Phase 2C 追加）

- 补丁：`patches/0002-obs-local-root-xy-yaw-feedback.patch`、`patches/apply_root_xy_yaw_feedback.sh`
- 扩维与自检：`scripts/expand_ckpt_obs.py`（→ `runs/finetune/ckpt_12500_obs2421/checkpoint_12500`）、
  `scripts/obs2421_gate0.py`（报告 `runs/gate0_obs2421/report.json`）
- 新通道利用度：`scripts/phase2b_weight_delta.py`、`scripts/obs2421_sensitivity.py`
  （`runs/obs2421/sensitivity_at199.json`）
- 训练：`runs/finetune/obs2421_a_32x64_600u/`（峰值显存 7075 MiB，33:48）
- 评估：`runs/obs2421/at{199,399,599}/`、门槛 `runs/obs2421/gate_{199,399,599}/`
- 逐种子表：`reports/phase2b_perseed.csv`（含 obs2421_200/400/600）；
  `reports/obs2421_perseed_at200.csv`（@200 明细）
- 图：`reports/figures/obs2421_arms_overview.png`（存活 + 侧偏）、`reports/figures/obs2421_at200_knee.png`
- 机制复核：`runs/obs2421/capture_at199/`（3 s × 8 种子，2421 维）

---

## Phase 2D Step 0：补齐 `@0–@600` 完整曲线（零训练）

对 Phase 2C 已保存的 `checkpoint_99`（@100）与 `checkpoint_299`（@300）补跑同协议 8 种子评估
（stochastic / seed 0–7 / 8 s / 800 步 / 起始帧 0 / F0=1.0 / 无拐杖，输出 `runs/obs2421/at99`、`at299`）。

| 更新 | 走完 | 走完平均前进 | 走完侧偏 | 走完航向 | 负前进种子 | 跌倒时刻 |
|---|---|---|---|---|---|---|
| @0（冻结） | 2/8 | 2.15 m | 0.57、0.32 | 46°、67° | 0 | 1:2.17 2:2.22 3:1.95 4:2.20 6:1.89 7:2.15 |
| @100 | 4/8 | 2.13 m | 0.57、0.99、0.30、0.99 | 46°、65°、79°、63° | 0 | 1:2.27 2:1.97 3:2.03 6:1.95 |
| **@200** | **5/8** | 1.63 m | **0.29、0.40、0.30、0.27、0.41** | **37–61°** | 0 | 1:2.33 3:2.07 6:2.09 |
| @300 | 4/8 | 1.58 m | 0.25、0.25、0.30、0.41 | 42°、44°、81°、81° | **1** | 1:2.44 3:2.13 5:2.92 6:1.98 |
| @400 | 3/8 | 1.68 m | 0.33、1.19、0.38 | 62°、105°、67° | 1 | 0:2.62 1:2.34 3:2.03 4:2.35 6:2.09 |
| @600 | **0/8** | — | — | — | **4** | 0:2.31 1:2.18 2:3.18 3:2.04 4:2.69 5:2.71 6:1.97 7:3.38 |

- **`@299` 并未达标（4/8）**，因此没有"意外过线"的 checkpoint。
- **退化拐点在 update 300**：@300 首次出现 1 个负前进种子与 81° 航向，@400 已 1 个倒退、@600 全部崩坏。
  → Step 1 的训练预算定在 **400 updates**，主看 @100/@200/@300，@400 只作边界观察。

### 门槛口径修正（本轮起生效）

`scripts/phase2b_gate.py` 的 **G2 从 `≥1.9 m` 改为 `≥1.50 m`**（`0.85 × 1.769 m`：
`Stroke50/TVC03/BWA6_knee80` 参考片段自身净位移只有 1.769 m / 6.75 s，旧门槛比参考还长）。
`v_policy / v_ref ∈ [0.85, 1.15]` 保留为参考指标。

## Phase 2D Step 1.1：两个机制核实（只读）

### (a) `root_orientation_threshold` 的精确数学定义与 TH_ORI

`musclemimic/core/terminal_state_handler/enhanced_fullbody.py:735-759`：

```
dot = |q_sim · q_ref|            # 归一化后的四元数点积
angular_distance = 2 * arccos(clip(dot, 0, 1))    # SO(3) 测地距离，弧度，含航向+俯仰+侧倾
terminal ⇔ angular_distance > root_orientation_threshold
```

即阈值单位是**弧度**，量的是**全身朝向的 SO(3) 测地距离**（不只是航向）。用已存档的 eval npz
（`qpos[3:7]` vs `ref_qpos[3:7]`，逐控制步）实测每个回合的该距离：

| 类别 | 最大朝向偏离 |
|---|---|
| 已验收的 **BWA6 冻结基线** 8/8 全部回合 | 16.3°–41.6°（最坏瞬间 41.6°） |
| `BWA6_knee80` 上所有**走完**的回合（冻结/@100–@400 共 14 次） | 30.3°–41.6° |
| 所有**跌倒**回合（22 次）在跌倒瞬间 | 54.0°–79.1° |

于是取 **`TH_ORI = 0.8727 rad = 50°`**：比任何已验收/已走完回合的最坏瞬间高 8.4°（余量 20 %），
且比全部跌倒瞬间（≥54°）低至少 4°，能在真正跌倒**之前**触发。

**重要口径**：评估端的终止器是 `MeanRelativeSiteDeviationTerminalStateHandler`（只看
`mean_site_deviation_threshold=0.5`，**不含** root 位置/朝向检查），所以 eval 协议保持不变——
TH_ORI 只作为**训练**信号；它不会让评估里的跌倒变成 `clip_end`（评估仍按原协议判定）。

### (b) 学习率退火与多轨迹混合的支持情况

- 退火：`experiment.anneal_lr=true` + `experiment.lr_schedule_type=warmup_cosine`
  + `experiment.min_lr_ratio=0.1` + `experiment.warmup_steps=1`
  → `optax.warmup_cosine_decay_schedule(peak=3e-5, decay_steps=num_updates, end=3e-6)`
  （`musclemimic/algorithms/common/optimizer.py:42-97`，`warmup_steps=0` 有除零风险，故用 1）。
  `anneal_lr=false`（此前所有臂）时 `current_lr = base_lr` **恒定**——这正是 @300 之后一直漂移的原因。
- 多轨迹混合：`rel_dataset_path` 支持列表（`loco_mujoco/task_factories/imitation_factory.py:208-214`），
  但 `dataset_paths = list(dict.fromkeys(dataset_paths))` **会去重**，所以"列表重复实现 3:1"不可行。
  `TrajectoryHandler.reset_state` 在无 `sampling_weights` 时用 `randint(0, n_trajectories)`（**均匀**），
  而 `sampling_weights` 只由 adaptive sampling 写入 → **两条轨迹 = 50:50**，无法指定 75:25。
  若 Step 1B 需要混合，将按 1:1 执行并在报告里注明这一偏离。

## Phase 2D Step 1.2：Arm 1A（2418 维 + 温和奖励 + 防倒退终止 + 余弦退火）

```bash
RESUME=$PWD/artifacts/checkpoints/checkpoint_12500 \
MOTION=Stroke50/TVC03/BWA6_knee80 NENV=32 STEPS=64 UPDATES=400 MINIBATCHES=8 LR=3e-5 SEED=0 \
RUN=$PWD/runs/finetune/arm1a_2418_400u EXTRA_ARGS="experiment.anneal_lr=true \
  experiment.lr_schedule_type=warmup_cosine experiment.warmup_steps=1 experiment.min_lr_ratio=0.1 \
  +experiment.checkpoint_interval=100 \
  experiment.env_params.reward_params.root_vel_w_sum=0.20 \
  +experiment.env_params.reward_params.root_vel_w_exp=25.0 \
  experiment.env_params.reward_params.root_pos_w_sum=0.15 \
  +experiment.env_params.reward_params.root_pos_w_exp=20.0 \
  experiment.env_params.reward_params.qpos_w_sum=0.25 \
  experiment.env_params.reward_params.rquat_w_sum=0.05 \
  experiment.env_params.terminal_state_params.root_deviation_threshold=0.6 \
  experiment.env_params.terminal_state_params.mean_site_deviation_threshold=0.6 \
  experiment.env_params.terminal_state_params.root_orientation_threshold=0.8727" \
  bash scripts/train_patient_finetune.sh
```

- 生效核对（`hydra/.hydra/config.yaml`）：`anneal_lr=true`、`lr_schedule_type=warmup_cosine`、
  `warmup_steps=1`、`min_lr_ratio=0.1`、`root_orientation_threshold=0.8727`、
  `enable_root_xy_yaw_feedback=false`（2418 维）。
- **峰值显存 6747 MiB**，wall 22:31，RSS 5.84 GiB。checkpoint 命名从全局步数继续：
  `checkpoint_12600…12900` = +100…+400 updates。
- 验证集 combined sweep metric：@200 = 2.5081，@400 = 2.4709。

### 结果：**没有达到 6/8，峰值反而低于 Phase 2C**

| 更新 | 走完 | 走完平均前进 | 走完侧偏 | 走完航向 | 负前进 | 跌倒时刻 |
|---|---|---|---|---|---|---|
| @0（冻结） | 2/8 | 2.15 | 0.57、0.32 | 46、67 | 0 | 1:2.17 2:2.22 3:1.95 4:2.20 6:1.89 7:2.15 |
| @100 | 2/8 | 1.76 | 0.30、1.08 | 79、79 | 1 | 0:2.93 1:2.16 2:2.06 3:1.98 4:2.15 6:1.96 |
| @200 | 3/8 | 1.97 | 0.60、0.31、0.49 | 44、63、73 | 0 | 1:2.17 2:2.20 3:1.93 4:2.15 6:1.95 |
| @300 | 3/8 | 2.13 | 0.75、0.30、0.65 | 52、73、74 | 0 | 1:2.28 2:2.23 3:1.94 4:2.21 6:1.96 |
| @400 | 3/8 | 2.13 | 0.75、0.30、0.65 | 52、73、74 | 0 | —（同 @300 的三例完成） |

**结论 1（止崩成功）**：`@300/@400` 没有再出现 Phase 2C 那种"转头倒退"——负前进 0 个、
最大航向 74°（Phase 2C @400 为 105°、@600 有 4 个负前进）。防倒退终止 + 退火**确实堵死了掉头**。

**结论 2（但把峰值也压下去了）**：完成率从 Phase 2C 的 5/8 掉到 3/8。两条改动（TH_ORI、退火）
是捆绑施加的，但可以从学习率曲线**反推责任**：`warmup_cosine` 在 update 100 处 LR 仍为
base 的 93 %、update 200 处为 76 %，而 @100 已完成率是 2/8 vs Phase 2C 的 4/8、@200 是 3/8 vs 5/8
→ **差异基本只能来自 TH_ORI 终止**。机制上也讲得通：TH_ORI=50° 在合法回合里就会触发
（BWA6 基线最坏瞬间 41.6°、走完回合最高 41.6°），训练时每条 64 步 rollout 一旦越过 50° 就被
判 absorbing，等于把"大步幅/大躯干摆动"的探索全部掐死，而患者步态恰恰需要较大的躯干朝向变化。

**Gate 1 判定：分支 2（止崩但仍 < 6/8）→ 进入 Step 2。**

## Phase 2D Step 2：Arm 2A（2421 维"活通道"，Stage-2.1 + Stage-2.2 合并实现）

### 2.1 实现方式与偏离说明（重要）

计划里的 Stage 2.1 是"冻结原有参数、只解冻新增 3 列、用 Adam + 3e-4~1e-3 预热 100 updates"。
核对代码后确认 **PPOJax 不支持按叶节点/参数组的优化器或梯度掩码**：
`build_optimizer`（`algorithms/common/optimizer.py:99-138`）只接受全局
`optimizer_type ∈ {adamw, muon}` + 单一 LR + 全局梯度裁剪，`_update_step` 里没有任何 mask 钩子。
要严格实现"只训 3 列 + Adam"必须改 `runner.py` 的 `_update_step`，风险远大于收益。

改用**等价目标、零框架改动**的做法：给新增 3 行一个**小而非零**的初值
（`--init_scale 3.5e-3`，即典型原有行 rms 3.5e-2 的 10%，Gaussian，seed 0）。
这样通道从第 0 步就是"活"的，绕开 Muon 对单行更新的稀释，也避免零初始化需要 ~5000 updates 才能
长到可用量级的外推（Phase 2C 实测 100→600 updates 只从 6.6e-5 长到 1.8e-4）。

**代价（必须记录）**：这一改动破坏了 Phase 2C 的"扩维后与冻结策略逐位一致"性质。
因此本轮重新定义 Gate 2.1 为**敏感性门槛**（与计划一致），并在训练前实测。

### Gate 2.1（训练前）：`runs/gate21_sensitivity_live_init.json`

| 探针 | 零初始化（Phase 2C） | 小初值（本轮） |
|---|---|---|
| 三维合计敏感性 / 旧维中位 | **0.45 %** | **10.4 %（frame 30）/ 13.0 %（frame 100）** |
| `dx_local` | 0.25 % | 6.5 % |
| `dy_local` | 0.55 % | 9.4 % |
| `dyaw` | 0.10 % | 5.2 % |

→ **≥5–10 % 的要求满足**（提升 23–29 倍），进入 Stage 2.2。

### Stage 2.2 训练（400 updates，沿用 Phase 2C 的胜出配置以保持单因子）

```bash
RESUME=$PWD/runs/finetune/ckpt_12500_obs2421_live/checkpoint_12500 \
MOTION=Stroke50/TVC03/BWA6_knee80 NENV=32 STEPS=64 UPDATES=400 MINIBATCHES=8 LR=3e-5 SEED=0 \
RUN=$PWD/runs/finetune/arm2a_2421live_400u EXTRA_ARGS="experiment.anneal_lr=false \
  experiment.env_params.goal_params.enable_root_xy_yaw_feedback=true \
  +experiment.checkpoint_interval=100 <与 Phase 2C 相同的温和奖励与 0.6 终止阈值>" \
  bash scripts/train_patient_finetune.sh
```

**为什么不用 TH_ORI 与退火**：Step 1.2 已推断这两项（捆绑）把峰值从 5/8 压到 3/8，
且责任主要在 TH_ORI。为了与 Phase 2C 保持**唯一变量（零初始化 vs 小初值）**，本臂回到
Phase 2C 的配置（常数 LR、无 TH_ORI）。

- **峰值显存 6747 MiB**，wall 22:41。checkpoint `checkpoint_{99,199,299,399}` = +100…+400 updates。
- 验证集 combined sweep metric：@200 = 2.5325，@400 = 2.4866。

### 结果

| 更新 | 走完 | 走完平均前进 | 走完侧偏 | 走完航向 | 负前进 | 跌倒时刻 |
|---|---|---|---|---|---|---|
| @0（冻结） | 2/8 | 2.15 | 0.57、0.32 | 46、67 | 0 | 1:2.17 2:2.22 3:1.95 4:2.20 6:1.89 7:2.15 |
| @100 | 2/8 | 2.15 | 0.37、0.28 | 46、51 | 1 | 1:2.24 2:2.13 3:1.95 4:2.19 6:1.96 7:4.53 |
| @200 | 2/8 | 1.65 | 0.30、1.03 | 85、68 | 1 | 0:2.88 1:2.29 2:2.17 3:2.02 4:2.37 6:1.99 |
| @300 | 3/8 | 1.57 | 0.22、0.36、0.34 | 36、64、108 | 1 | 1:2.14 2:2.17 3:2.02 6:1.96 7:2.63 |
| @400 | 4/8 | 1.63 | 0.25、0.34、0.46、0.39 | 51、70、87、94 | 1 | 1:2.22 2:2.79 3:2.04 6:2.08 |

**训练后的敏感性（`runs/arm2a/sensitivity_at399.json`）**：三维合计 **8.6 %–13.3 %** 于旧维中位
（`dx`/`dy`/`dyaw` 分别在 6–9 % 量级）——**通道在训练后仍然是活的，没有退回到 Phase 2C 的 0.45 %**。

**右膝（4 个走完回合，`runs/arm2a/analysis_at399`）**：承重期活动 **18.86°**（冻结 19.14°，
Phase 2C @200 为 21.03°，目标 15–18°）；最伸直 **0.735 s**（冻结 0.78 s，患者 0.47 s）。

**机制（`runs/arm2a/capture_at399`，3 s / 8 种子）**：走完的 4 个种子（0、4、5、7）第一左支撑期
横向质心速度 **−6.0…−8.3 cm/s**（净 −14…−20 cm，反向 −54…−144 cm/s）；跌倒的 3 个（1、2、3）
仍是 **+21.7 / +24.7 / +29.4 cm/s**（净 +48/+68/+60 cm），seed 6 在第二支撑期 +45.8。
`addlong_l` 激活均值 **0.237**（冻结 0.113，Phase 2C @200 0.252）。

### 统一门槛表（G2 已修正为 1.50 m，G3 已按 BWA6 包络校准）

| 臂 | 走完 | G1 ≥6/8 | G2 ≥1.50 m | G3 全部走完回合侧偏≤0.80 m且航向≤68° | G4 奖励≥冻结90% |
|---|---|---|---|---|---|
| `obs2421@100` | 4/8 | ✗ | ✓ | ✗ | ✓ |
| **`obs2421@200`** | **5/8** | ✗ | ✓ | **✓** | ✓ |
| `obs2421@300` | 4/8 | ✗ | ✓ | ✗ | ✓ |
| `obs2421@400` | 3/8 | ✗ | ✓ | ✗ | ✓ |
| `obs2421@600` | 0/8 | ✗ | ✗ | ✗ | ✗ |
| `arm1a@100/200/300/400` | 2/2/3/3 | ✗ | ✓ | ✓/✗/✗/✗ | ✓ |
| `arm2a@100/200/300/400` | 2/2/3/4 | ✗ | ✓ | ✓/✗/✗/✗ | ✓ |

**没有任何一个臂满足 G1 ≥6/8。** 全程最好的是 `obs2421@200`（5/8 且 G2/G3/G4 全过），
但它来自"零初始化 + 权重漂移"，不是闭环反馈；真正让通道变活（10 %）的 `arm2a` 反而只有 4/8。

## Gate 2 → **止损**

按计划"若仍 <6/8，触发止损并结束"：
- 六个训练臂（arm1/arm2/arm3@600/@1200、obs2421、arm1a、arm2a）全部未达 6/8；
- 三个"永远跌倒"的种子（**1、3、6**）在**每一个**臂里都跌倒，跌倒时刻集中在 2.0–2.3 s，
  即第一次支撑转换；这一现象对奖励权重、终止阈值、训练预算、观测闭环（活/死通道）**均不敏感**；
- 因此不再追加训练、不再搜索权重、不再更换观测初始化。

**未利用 vs 被利用的判定（计划要求二选一）**：
- Phase 2C（零初始化）：**未被利用**（0.45 %）；
- Arm 2A（小初值）：**被利用（8.6–13.3 %）但仍无法拉住第一次支撑转换**（4/8）。
两者都不足以越过 6/8，因此"给策略侧向闭环"这一假设在本参考上**证伪**，而不是"没试够"。

---

## 交付索引（Phase 2D 追加）

- 口径修正：`scripts/phase2b_gate.py`（G2 `1.50 m`、G3 按 BWA6 包络 `0.80 m / 68°`，`v/v_ref` 改为参考指标）
- 脚本增强：`scripts/expand_ckpt_obs.py --init_scale`（小初值扩维）、
  `scripts/obs2421_sensitivity.py`（Gate 2.1 敏感性）
- Step 0 评估：`runs/obs2421/at{99,299}`；曲线见上表
- Arm 1A：`runs/finetune/arm1a_2418_400u/`（`checkpoint_12600…12900`，峰值显存 6747 MiB，22:31）
  评估 `runs/arm1a/at{12600,12700,12800,12900}/`、门槛 `runs/arm1a/gate_*`
- Arm 2A：`runs/finetune/ckpt_12500_obs2421_live/checkpoint_12500`（小初值扩维）、
  `runs/finetune/arm2a_2421live_400u/`（`checkpoint_99…399`，峰值显存 6747 MiB，22:41）
  评估 `runs/arm2a/at{99,199,299,399}/`、门槛 `runs/arm2a/gate_*`
- Gate 2.1 证据：`runs/gate21_sensitivity_live_init.json`；训练后：`runs/arm2a/sensitivity_at399.json`
- 右膝 / 机制：`runs/arm2a/analysis_at399/`、`runs/arm2a/capture_at399/`
- 逐种子表：`reports/phase2b_perseed.csv`（18 个臂 × 8 种子）、`reports/phase2d_arm2a_perseed.csv`
- 图：`reports/figures/phase2d_arms_overview.png`、`reports/figures/phase2d_arm2a_at400_knee.png`

### 环境与合规复核（Phase 2D 结束）

- 主仓 `4ab7371`（工作区干净）；`external/MuscleMimic` 仍为 `47b653d` + 仅 `patches/0002`（`git status` 只有该补丁的 2 个文件）。
- `Arm 1A` checkpoint 配置 `enable_root_xy_yaw_feedback=false`（**2418 维**），
  `Arm 2A` 为 `true`（**2421 维**）；两者都用 `clone` 前的同一份 `conf_fullbody.yaml` 语义。
- 参考文件未改动：`verify_reference_loading.py` 全部通过（`BWA6` / `BWA6_knee80` sha256 与 ROM 一致）。
- 峰值显存：Arm 1A 6747 MiB、Arm 2A 6747 MiB（均 < 7.5 GiB）；已删除 `runs/finetune/smoke_obs2421`（冒烟测试产物）。

---
---

# Phase A（2026-12-14 晚）：零训练排雷与物理口径补齐

## A1. `F0` 肌力缩放底层 bug

### A1.1 事实：过去缩放的不是 F0

`scripts/_env_builder.py` 的 `scale_muscle_f0` / `scale_muscle_groups` 一直改
`actuator_gainprm[:, 0]`。用 `scripts/check_f0_groups.py` 直接对**力**做探针（2 个关节姿态 ×
`qvel=0` × `a∈{0.2,0.5,0.8}`，`F_active(a)=F(a)−F(0)`）：

| 改哪个元素（×0.7） | 主动力比 | 被动力变化 |
|---|---|---|
| `gainprm[:, 0]` | 0.9889 | 0 |
| `gainprm[:, 1]` | 0.8568 | 0 |
| **`gainprm[:, 2]`** | **0.7000** | **0** |
| `gainprm[:, 3]` | 1.0000 | 0 |
| `biasprm[:, 2]` | 1.0000 | 16.5 N 变化 |

→ **F0 = `gainprm[:, 2]`**（主动力完全按比例缩放、被动力不动）；**被动力 = `biasprm[:, 2]`**。
`gainprm[:, 0]` 是与长度相关的参数（缩 0.7 后主动力只变 1 %，但它会扰动实际 rollout——
旧“减力”实验之所以看起来有效，是因为它改的是这个参数，不是 F0）。

### A1.2 修正与 Gate

- `scripts/_env_builder.py`：新增常量 `F0_GAINPRM_COL = 2`、`F0_BIASPRM_COL = 2`；
  `scale_muscle_f0` / `scale_muscle_groups` 改为缩放 `gainprm[:, 2]`，`assert np.all(original > 0)`，
  并新增 `scale_passive: bool = False`（True 时同步缩放 `biasprm[:, 2]`，默认不动被动力）。
- `scripts/check_f0_groups.py` 重写：删除硬编码 `0.7000` 打印；在 2 个姿态 × 3 档激活下**实测**力比，
  强制校验 目标肌群 ∈ [0.69, 0.71]、非目标肌群 = 1.000 ± 1e-6、被动力不变。
- **PASS**（`runs/f0_ablation/group_check.json`）：
  `left_upper` 目标比 [0.700000, 0.700000]、`left_lower` [0.700000, 0.700000]，
  非目标最大偏差 **0.00e+00**，被动力位移 **0.00e+00**；分组 354/354 互斥完备。

### A1.3 用正确 F0 复测“冻结策略单侧下肢减力”（`scripts/run_f0_ablation_fixed.sh`）

协议与原实验相同：`checkpoint_12500`，`CMU/120/cmu120_19_straight_h000 --start_step 53`，
10 s，stochastic，seeds 0–19，仅左下肢 40 块肌肉减力。

| 条件 | 存活 ≥9.9 s | 平均时长 | 平均前进速度 |
|---|---|---|---|
| F10（α=1.0） | **18/20** | 9.84 s | 0.418 m/s |
| F085（α=0.85） | **19/20** | 9.98 s | 0.398 m/s |
| F070（α=0.70） | **4/20** | 5.36 s | −0.115 m/s（部分倒退） |

**旧结论（错误参数）**：A（正常）18/20、C（`gainprm[:,0]×0.7`）**0/20**、平均 3.15 s。
**新结论（正确 F0）**：85 % 基本无影响（19/20）；**70 % 是断崖但非全灭（4/20 存活）**。
即旧实验把“改错参数”当成了 30 % 减力，真实 30 % F0 削减后仍有一小部分回合能走完——
这直接影响 Phase C 的课程档位（0.85 是“无痛”档，0.70 是“绝大多数失败”档）。

## A2. 动作噪声缩放（`--noise_scale`）与 32 个未见种子

`scripts/eval_walk.py` 新增 `--noise_scale`（默认 1.0，向后兼容）：
`u_t = μ(s_t) + β σ(s_t) ε_t`（β=0 等价确定性，β=1 走原 `pi.sample`）。脚本 `scripts/analyze_beta_scan.py`。

### β 扫描（seed 0–7，8 s，`BWA6_knee80`）

| 策略 | β=0.00 | 0.25 | 0.50 | 0.75 | 1.00 |
|---|---|---|---|---|---|
| 冻结 `checkpoint_12500` | 0/8 | 0/8 | 2/8 | 2/8 | 2/8 |
| `Phase 2C @200` | 0/8 | 1/8 | 2/8 | 3/8 | **5/8** |
| `Arm 2A @400` | 0/8 | 0/8 | 2/8 | 3/8 | 4/8 |

- 平均跌倒时刻随 β 单调推后（2C：1.69 s @β=0 → 2.16 s @β=1）。
- `mean(clip(u,0,1))` 随 β 单调上升（冻结 0.328 → 0.356），即更大的噪声带来更多**正**激励。
- `ctrl_saturation_fraction` 在所有 β 下都是 0.000（策略输出没有触到 ±1 硬限）。
- **β=0 时 8 个种子完全同一条轨迹**（`capture_p2c_b0.0`：8 个种子都在 1.69 s 结束、
  第一左支撑期横向质心速度全部 = **+43.7 cm/s**），而 β=1 时走完的种子是 −2.8…−9.5 cm/s。
  → **确定性策略是一条必倒的单轨；随机采样起到“随机重启”的作用，偶尔落进可恢复分支**。
  这解释了为什么本轮所有验收都必须用 stochastic，也说明“策略能走完”高度依赖采样噪声。

### 32 个未见种子（`seeds 100..131`，β=1.0）

| 策略 | 完成 | 真实完成率 | Wilson 95% CI | 平均前进 | 平均侧偏 |
|---|---|---|---|---|---|
| `Phase 2C @200` | 8/32 | **25.0 %** | [13.3 %, 42.1 %] | 1.11 m | 1.10 m |
| `Arm 2A @400` | 4/32 | **12.5 %** | [5.0 %, 28.1 %] | 0.94 m | 1.07 m |

**这是本轮最重要的口径修正**：此前所有报告里的 “5/8 = 62.5 %”“4/8 = 50 %” 都是**在反复用于选型的
seed 0–7 上**得到的，严重高估。在这 32 个从未参与任何选型的种子上，两个最佳单病例策略的
真实完成率只有 **25 %** 和 **12.5 %**，置信区间重叠（都离 6/8 的 75 % 很远）。
今后任何“是否走完”的结论都必须用这 32 个种子。

## A3. 右膝最伸直时刻误差分解（`scripts/knee_timing_decomposition.py`）

对每个完整右足支撑周期分解：`Δt_min = (t_HS^sim − t_HS^patient) + [(t_min−t_HS)^sim − (t_min−t_HS)^patient]`。
患者窗口来自 C3D 审计（`samewindow.json`，患者 `t_min−t_HS = 0.48/0.48/0.46/0.47 s`），
回放的着地与最伸直时刻用回放自己的右足接触力事件（>20 N，对齐阈值 0.35 s）。

| 策略 | 可用窗口 | **节奏项** \|t_HS 差\| 均值/中位 | **伸膝过程项** 均值/中位 | \|Δt_min\| 均值/中位 |
|---|---|---|---|---|
| 冻结 `knee80` | 14 | 0.092 / 0.068 s | **0.452 / 0.480 s** | 0.503 / 0.548 s |
| `Phase 2C @200` | 25 | 0.108 / 0.087 s | **0.471 / 0.460 s** | 0.439 / 0.448 s |
| `Arm 2A @400` | 21 | 0.075 / 0.062 s | **0.442 / 0.480 s** | 0.436 / 0.458 s |

**结论**：右膝时序滞后**几乎全部来自着地后的伸膝过程**（0.44–0.47 s），不是步态节奏错位
（0.06–0.11 s）。患者着地后 0.47 s 到最伸直，三个策略都在 0.9 s 左右才到——
即**伸膝速度本身慢**，不是“步子在时间轴上对偏了”。

## Gate A 判定：**通过**

- `check_f0_groups.py` 物理实测全 PASS（`runs/f0_ablation/group_check.json`）✅
- 旧减力结论已用正确 F0 复测更新（18/20 → 19/20 → 4/20，替代旧的 18/20 → 0/20）✅
- β 扫描、32 新种子 Wilson CI、右膝误差分解全部完成并入库 ✅

### Phase A 产物索引
- `scripts/check_f0_groups.py` → `runs/f0_ablation/group_check.json`（gate）
- `scripts/run_f0_ablation_fixed.sh` → `runs/f0_ablation_fixed/{F10,F085,F070}/`（20 种子 × 3 档）
- `scripts/eval_walk.py --noise_scale`、`scripts/analyze_beta_scan.py`、
  `scripts/run_beta_scan.sh` → `runs/beta_scan/`（15 个 β 组合 + 2×32 新种子）
- `scripts/phase1_capture.py --noise_scale` → `runs/beta_scan/capture_p2c_b{0.0,1.0}/`
- `scripts/knee_timing_decomposition.py` → `runs/knee_timing_decomposition.json`
- 摘要副本：`reports/phaseA/{f0_group_check,beta_scan_summary,knee_timing_decomposition}.json`

## Phase B：多患者混合训练（2418 维，不改网络/观测）

### B1. 数据与划分

`scripts/patient_gait_reference.py --screen artifacts/datasets/stroke50/c3d/50_StrokePiG`
（输出 `runs/patient_import/screening.csv`，47 名可评分，患侧/健侧分离度中位 0.165）。

**只有 3 条 StrokePiG 试次已完成 MyoFullBody 重定向**（其余 44 名只有 C3D，重定向需要每人一次
SMPL-H 拟合，本轮无法在预算内完成）：

| 患者 | 试次 | 帧/时长 | 参考速度 | 患侧判定（C3D 相关） | 分离度 |
|---|---|---|---|---|---|
| `TVC03` | `BWA6_knee80` | 676 / 6.75 s | 0.262 m/s | L，0.948 | 0.616 |
| `TVC33` | `BWA04` | 2031 / 20.30 s | 0.214 m/s | L，0.942 | 0.874 |
| `TVC39` | `BWA03` | 1170 / 11.69 s | 0.214 m/s | L，0.986 | 1.158 |

- **划分**：训练 = `TVC03/BWA6_knee80` + `TVC33/BWA04`；**留出 = `TVC39/BWA03`**（分离度最高、最难）。
- **与计划的偏离**：计划要求训练集 3–5 名、留出 1–2 名；实际只有 3 名 → 训练 2 / 留出 1。
- 患侧元数据：数据集自带 Excel `MAT_normalizedData_PostStrokeAdults_v27-02-23.xlsx`
  的 `Pside`/`Nside` 工作表（`patient_gait_reference.py` 用它判定患侧），因此**有**患侧标签来源；
  分类不是按“运动学难度”拍的，而是按 C3D 与 Excel Pside 的相关。

### B2. 两个受控臂（`checkpoint_12500` 起步，2418 维，温和奖励 + 0.6 终止，LR 3e-5 常数，400 updates）

- **E1**：2 条轨迹均匀采样（`adaptive_sampling.enabled=false`）。
  峰值显存 6886 MiB，wall 14:43；验证集 combined sweep metric @200 = 2.5759、@400 = 2.5121。
- **E2**：E1 + `adaptive_sampling.enabled=true`（默认 `beta=0.2, alpha=1.0, floor_mix=0.1`）。
  峰值显存 6808 MiB，wall 14:48。
  **需要一处上游补丁**：`compute_topk_weights(..., k=3)` 在 2 条轨迹时会
  `jax.lax.top_k` 报错（`k=3 > minor dim 2`）。新增
  `patches/0003-adaptive-sampling-topk-clamp.patch`（只改日志用的 k：`min(3, n_traj)`，
  n_traj≥3 时无行为变化）+ `patches/apply_adaptive_topk_clamp.sh`，已做 apply/reverse 往返验证。

### B3. 多患者评估（统一 8 s 电池，8 种子；两个参考片段比 8 s 长，所以"成功"= 8 s 内无跌倒）

| 臂 | TVC03_knee80 | TVC33 | TVC39（留出） | 训练集均值 | 留出 |
|---|---|---|---|---|---|
| E1 @200 | 0/8 | **8/8** | 1/8 | 0.50 | 0.12 |
| E1 @400 | 0/8 | 7/8 | 3/8 | 0.44 | 0.38 |
| E2 @200 | 0/8 | **8/8** | 2/8 | 0.50 | 0.25 |
| E2 @400 | 0/8 | 7/8 | 2/8 | 0.44 | 0.25 |
| **E1 SEED=1 @400** | 0/8 | 7/8 | 1/8 | 0.44 | 0.12 |
| 对照：单病例 `Phase 2C @200` | **5/8** | — | — | — | — |
| 对照：冻结 `checkpoint_12500` | 2/8 | — | — | — | — |

- **多患者混合对最难的 TVC03 是灾难性遗忘**：单病例微调能到 5/8，多患者混合直接掉到 **0/8**
  （两个训练种子都是 0/8）。TV C33（最慢、最长）能到 7–8/8。
- 留出患者 TVC39 只有 1–3/8（12–38 %），两个训练种子都是 1/8（SEED=1）。
- **E2（自适应采样）与 E1 无显著差异**（留出 2/8 vs 1–3/8，训练集同分）——在 2 条轨迹上它几乎
  没有发挥空间（`floor_mix=0.1` 已经接近均匀）。
- 多患者臂的 `mean_lateral` 在 TVC33 上是 0.38–0.45 m（好）而在另两个上是 0.9–1.2 m。

**Gate B 判定 → 路由 2（跳过全网减力，进入 Phase C2）**：
路由 1 要求"非极端病例完成率 ≥75% 且 TVC03 不差于单病例基线"——TVC33 满足，
但 TVC03 是 0/8 vs 单病例 5/8，**明显遗忘**，因此按预设走路由 2。

- 沉淀：`configs/eval_hemiparetic.json`（保留 `configs/eval_walk.json` 不动），固化多患者口径：
  统一 8 s 电池、成功定义（时长 ≥ min(8 s, clip 长) − 0.1）、侧偏 ≤0.80 m、航向 ≤68°、
  零负前进、确认种子 100..131 + Wilson 区间。

## Phase C2：动作级残差 RL（全网微调被弃用后的替代路径）

### C2.1 结构（`scripts/residual_policy.py`）

- 基础策略 π_θ0 **完全冻结**（`checkpoint_12500`）。
- 独立小残差头 π_ψ：256×128 MLP（ReLU）+ 独立 `log_std` + 独立 Adam，**末层零初始化**；
  `u = u_base + β_res · tanh(Δu)`，`β_res = 0.10`（不再在 wrapper 里 clip——环境本身有
  `ctrlrange=[-1,1]`，wrapper 里 clip 会破坏"零残差恒等"）。
- 输入是 19 维可解释特征：6 个下肢关节角 + 6 个关节角速度 + 支撑足相对质心的横向偏移
  `d_y` 与速度 `v_y` + 左右足承重比 `w_L, w_R` + 左右膝相对参考误差 + 当前肌力系数 α。

### C2.2 恒等 Gate（`scripts/check_residual_identity.py`）

零初始化残差下 120 步随机回放与基础策略**逐位一致**：
`max|Δqpos| = max|Δqvel| = max|Δctrl| = max|Δact| = 0.0`，`max|Δresidual| = 0.0`（`runs/phaseC/residual_identity.json`）。✅

### C2.3 训练与评估（`scripts/train_residual_ppo.py` / `scripts/eval_residual.py`）

- 训练：单环境 MuJoCo（CPU）、`n_steps=512`、`60 updates`（≈30 k transitions）、
  `lr=3e-4`、`epochs=2`、`alpha ∈ {1.0, 0.85, 0.70}` 每回合随机，`motion=BWA6_knee80`，
  基础策略用 `checkpoint_12500`。60 updates ≈ 10 分钟（CPU）。
  训练曲线（`runs/phaseC/residual_head.json`）：episode return 219 → 427，loss −0.06 → 2.77
  （后期 advantage 变大，未见发散）。
- 评估（`runs/phaseC/eval_residual.json`，8 种子，`BWA6_knee80`，8 s 电池）：

| | 到达 clip_end（6.75 s） | 时长序列 |
|---|---|---|
| 基础（无残差） | **2/8**（seed 0、5） | 6.75, 2.17, 2.22, 1.95, 2.20, 6.75, 1.89, 2.15 |
| 基础 + 残差头 | **3/8**（seed 0、2、7） | 6.75, 2.11, 6.75, 1.94, 2.11, 2.58, 1.78, 6.75 |

**结论（诚实版）**：残差头的接口、恒等性与"从零学出可用修正"的链路已经打通，
但在 60 次 CPU PPO 更新（30 k transitions，约为上游预算的 1.5e-5）下只把完成数从 2/8 提到 3/8，
**远不足以构成方法学结论**。要判断它是否比全网微调更好，需要在 MJX 上跑 200–400 updates
（≈15 分钟 GPU）并在 32 个未见种子上比较——这一步在本轮时间预算内没有做。

## 阶段结论与下一步

1. **Phase A（通过）**：F0 参数 bug 已修并物理验证；`gainprm[:,2]` 才是 F0，`0.85` 无痛、`0.70`
   断崖但非全灭（4/20）；`--noise_scale` 扫描显示策略高度依赖采样噪声（β=0 时 8 种子同一条必倒轨迹）；
   32 个未见种子的真实完成率只有 25.0 % / 12.5 %（此前 5/8、4/8 是选择偏差）；
   右膝时序滞后来自着地后伸膝过程（0.44–0.47 s），不是步态节奏（0.06–0.11 s）。
2. **Phase B（路由 2）**：多患者混合（2 训练 + 1 留出）对最难的 TVC03 造成灾难性遗忘（5/8 → 0/8），
   留出只有 12–38 %；自适应采样没有帮助。
3. **Phase C2**：残差 RL 骨架已就绪并通过恒等 Gate，训练规模还太小；C1（全网 F0 课程）按路由 2 跳过。
4. **下一步最值得做的一件事**：把 C2 的残差头在 MJX 上跑满 200–400 updates，
   用 `seeds 100..131` 对比"基础 25 %"与"残差 + F0∈[0.7,1]"，再决定是否接 C3 拐杖接口。

## Phase C2 · Step 1：4 个核心 Bug 修复与 Gate 复核（零训练）

基线 commit `048cfda`。本轮**没有**启动 MJX 训练（Step 2）与 32 种子评估（Step 3）。

### Step 1.1 触地特征硬编码（`w_left=w_right=1.0` 假值）→ 真实足底接触力

- `scripts/residual_policy.py` 删除 `features(..., w_left, w_right)` 的假常数参数；
  新增 `foot_forces()` / `load_shares()`：从模型里 4 个 **touch sensor**（`l_foot` adr 320、
  `l_toes` 321、`r_foot` 318、`r_toes` 319，dim 1）读左右足垂直反作用力，
  $w_L = F_{z,L}/(F_{z,L}+F_{z,R}+10^{-6})$、$w_R$ 同理；$F_{z,L}+F_{z,R} < 5$ N 时双足悬空 → `(0, 0)`。
- 支撑足选择：有荷载时取 `argmax(w)`，双足悬空时取更低的一侧（即将触地）。
- 自检 `scripts/check_c2_features.py`（`reports/phaseC2/contact_feature_check.json`，1 条 8 s 轨迹 675 帧）：

| 量 | min | p10 | p50 | p90 | max | mean |
|---|---|---|---|---|---|---|
| `w_L` | 0.000 | 0.000 | 0.715 | 1.000 | 1.000 | **0.614** |
| `w_R` | 0.000 | 0.000 | 0.285 | 1.000 | 1.000 | **0.386** |

  $F_{z,L}$ 峰值 2297 N、$F_{z,R}$ 峰值 1477 N；**主导足交替 43 次**；双足悬空占比 0.0；
  有荷载时 $w_L+w_R = 1.000$。✅ 不再恒为 0.5。

### Step 1.2 独立 Critic + 正确 GAE Bootstrap

- `residual_policy.init_params` 增加独立 Critic MLP（同特征、256×128、末层零初始化，键 `cw1..cb3`），
  由 `critic_value(params, phi)` 输出标量 $V(s)$；与 Actor 共享参数树但**无共享权重**。
- 新模块 `scripts/residual_ppo.py`：`ppo_loss` = PPO clipped surrogate + **clipped value loss**
  （`vf_coef=0.5`，`max((V-R)², (V_clip-R)²)`）+ `approx_kl` / `clip_frac` / `explained_var` / `ratio_mean`。
- `train_residual_ppo.py` 移除 `values = 0.0` 占位：GAE 按 `gae(rewards, values, terminated, truncated_last)` 计算，
  **`terminated`（跌倒终止）bootstrap 置 0**，**`truncated`（rollout 边界）用 $V(s_T)$ bootstrap**；
  advantage 在 `ppo_loss` 内逐 minibatch 标准化；19 维特征经 `RunningNorm`（RunningMeanStd）归一化，
  rollout 与 PPO 更新使用同一份归一化统计；回报不裁剪但由 `vf_loss` 约束。
- **`ppo_step` 单测** `scripts/test_residual_ppo_step.py`（`reports/phaseC2/ppo_step_unit_test.json`）：
  首轮 `ratio_mean = 1.0000`（≤1e-6 误差）✅，actor / critic 均更新（Δ ≈ 3e-4）✅，无 NaN ✅，
  `std` 落在 `[0.01, 0.15]` 内 ✅。

### Step 1.3 统一残差动作映射（rollout / PPO / eval 共用）

- 唯一实现：`residual_mean(params, feat) = BETA_RES · tanh(mlp_out)`（`BETA_RES = 0.10`，
  全部脚本可传 `--beta_res`）；下发动作为
  `u = clip(u_base + clip(δ, -BETA_RES, BETA_RES), -1, 1)`（`apply_residual`）。
- 采样在**无界残差空间** $\delta \sim \mathcal{N}(\mu, \sigma^2)$，`log_prob` 用精确高斯
  （`gaussian_logp`），因此首轮 ratio 恒为 1；训练日志记录 `delta_clip_frac`。
- `residual_ppo.action_from_base` / `train_residual_ppo.py` / `eval_residual.py`
  三处均调用同一函数，不再出现"rollout 无 tanh、eval 另写一份"的偏差。

### Step 1.4 探索噪声尺度与 `base_noise_scale`

- `STD_INIT` 0.35 → **0.04**（`log_std_init = log(0.04)`），`residual_std()` 把 `std` 夹在
  `[0.01, 0.15]`（`STD_MIN/STD_MAX`）。
- `train_residual_ppo.py` 与 `eval_residual.py` 均新增 `--base_noise_scale`
  （训练默认 `0.0` = 确定性基座；`1.0` = 原采样基座，用于对照），经
  `eval_walk.make_policy_fn(..., noise_scale=β_base)` 实现。

### Step 1.5 Step-1 Gate 结果（`reports/phaseC2/identity_and_contact_check.json`）

| Gate | 判据 | 实测 | 结果 |
|---|---|---|---|
| G-1 恒等 | 零初始化残差、确定性、120 步，`max$\vert\Delta\vert$ = 0.0 | `qpos/qvel/ctrl/act/residual` 全部 **0.0**（随机模式下 residual 最大 0.168，非退化） | ✅ |
| G-2 触地特征 | `w_L, w_R` 在 [0,1] 内真实交替 | 均值 0.614 / 0.386，43 次交替，悬空 0.0 | ✅ |
| G-3 `ppo_step` | 首轮 `ratio = 1.0 ± 1e-6`、双头反传无 NaN | ratio 1.0000，actor/critic 均移动，finite | ✅ |

额外端到端烟雾（CPU、2 updates、`n_steps=64`、`--base_noise_scale 0.0`）：
`delta_rms = 0.0403`（≈ `STD_INIT`）、`delta_clip_frac = 0.013`、`std_mean = 0.0400`、
`approx_kl = 0.0146`、`explained_var = 0.0004`（零初始化 Critic 正常）、耗时 3.5 s /
2 updates（不含 JAX 启动）；`eval_residual.py` 同参数 1 种子 1 s 双分支均可跑通。

**结论**：Step 1 的 4 项修复与 3 个 Gate 全部通过；Step 2（MJX 迁移）与 Step 3（32 种子 + Gate C2）
尚未开始。

## Phase C2 · Step 1 补修（5 项审计隐患）+ Step 2（MJX 并行训练）+ Step 3（32 未见种子 + Gate C2）

### S1'. Step 1 之后的 5 项审计补修（全部在 `scripts/`，不动上游）

| # | 隐患 | 修复 |
|---|---|---|
| 1 | `absorbing` 与 `done` 混用 | `gae()` / `_gae()` 改为四参签名 `(rew, val, done, absorbing, v_trunc, v_final)`：`done & absorbing` → bootstrap 0；`done & ~absorbing`（clip_end/截断）→ 用**终止状态**的 `V(s_{t+1})` bootstrap；`done` 才断开递推。CPU 训练器在 reset 前取 `raw_features()` 求 `v_trunc`；MJX 训练器改用 `env.step_with_transition(...)` 取 auto-reset 之前的 `transition_state` |
| 2 | `RunningNorm` 未加固 | 新增 `BOUNDED_DIMS=(14,15,18)`（`w_L,w_R,α` 原样通过）、`NORM_STD_FLOOR=1e-2`（`var` 下限 `1e-4`）、输出 `clip(±10)`；`normalise()` 在 numpy/JAX 两条路径完全一致；`save_head/load_head` 统一写/读 `norm_mean/norm_var/norm_count/beta_res` |
| 3 | 正则罚 `delta` 会压死探索 | `res_penalty` / `res_smooth` 改为罚确定性均值 `mu` 与 `mu - prev_mu`（CPU 与 MJX 一致），`std` 保持自由 |
| 4 | 354 维 PPO 无 KL 早停 | `--kl_stop 0.03`：任一 minibatch 的 `approx_kl > 0.03` 立即结束本 update 的 epoch；`perm` 种子改为 `[seed, update, epoch]` |
| 5 | `com_body` 硬编码 1 / `eval_residual` 缺指标 | `com_body` 改为按 `"pelvis"` 体名查询（numpy + JAX 两处，找不到抛错）；`eval_residual.py` 重写为 `eval_walk.rollout` 的薄驱动（与所有基线同一条代码路径），输出 `v/v_ref`、侧偏、右膝 ROM/伸展延迟、`||Δa||_rms`、饱和率，`--f0_left_lower` 同步传 `scale_muscle_groups` 与 `alpha_f0` |

**Step 1 三个 Gate 复跑（修完 5 项后）全绿**（`reports/phaseC2/identity_and_contact_check.json`）：
恒等 Gate `max|Δqpos|=|Δqvel|=|Δctrl|=|Δact|=|Δresidual| = 0.0`（120 步确定性，随机模式下 residual 最大 0.168）；
触地特征 `w_L` 均值 0.614 / `w_R` 0.386、43 次主导足交替、悬空 0.0；
`ppo_step` 首轮 `ratio = 1.0000`、actor/critic 均反传、`std ∈ [0.01, 0.15]`、无 NaN。

### S2. Step 2：MJX（GPU, warp）并行残差训练

**新增模块**（均在主仓 `scripts/`，上游 `external/MuscleMimic` 未再改动）：
- `scripts/mjx_env.py`：`build_mjx_env()`（`MjxMyoFullBody` + `mujoco_warp`，`VecEnv→LogWrapper→AutoResetWrapper`，多轨迹、`left_lower` F0 桶按 `actuator_gainprm[:, 2]` 缩放写入 `env.sys`）；纯 JAX 19 维特征 `make_features_jax()`（与 CPU `residual_policy.features` 同定义）。
- `scripts/train_residual_mjx.py`：3 个 α 桶（1.0 / 0.85 / 0.70）× 每桶 8 env（共 24）`jax.vmap` + `lax.scan` 64 步；冻结基座策略（`checkpoint_12500`，`run_stats` 视为静态，count=2.048e9 更新量 ~1e-9）；残差 MLP+Critic 独立 Adam；`--anneal_lr` 的调度按 **gradient step** 计（修了一处把 PPO update 数当步数、导致 lr 在 ~19 updates 内退到 1e-5 的错误）。
- `scripts/check_mjx_features.py`：Step 2 前置门（特征一致性 + α 力学校验）。
- `scripts/summarize_c2.py` / `scripts/diagnose_c2_failure.py` / `scripts/run_c2_eval.sh`。

**前置门（`reports/phaseC2/mjx_feature_and_f0_check.json`，全 PASS）**：
- 特征一致性（同一状态）：17 个运动学维 `max|Δ| = 8.9e-8`（float32 级）；`w_L/w_R` 两维 `1.7e-4`
  （float32 vs float64 接触力，~0.5 N / 880 N）；单步 `mj_step` vs `mjx.step` `max|Δ| = 1.8e-4`。
  另发现并记录：`mj_step` 后 `sensordata` 与 `qpos` 相差 1 个子步，两引擎约定一致。
- α=0.70 静态力学校验（MJX 内，2 姿态 × 3 激活度）：`left_lower` 主动力比 **0.700000**（min=max），
  其它肌肉最大相对偏差 `1.1e-6`（float32，容差 1e-5）、被动力位移 0；`build_mjx_env(f0_left_lower=0.7)`
  实际返回的 `sys.actuator_gainprm[:, 2]` 比值 0.69999993–0.70000005 → 管线无坑。

**20-update 烟雾（`runs/residual_c2_mjx/smoke_fixed`）**：`approx_kl` 0.010–0.015、`explained_var` −0.19→0.002、
`reward_mean` 0.76–0.84、`delta_rms` 0.040（≈ `STD_INIT`）、`delta_clip_frac` 0.0125、峰值显存 **6876 MiB**。通过。

**正式训练**（`runs/residual_c2_mjx/run_b1`，`--updates 300 --lr 1e-4 --anneal_lr --base_noise_scale 1.0
--num_envs 24 --rollout_len 64 --save_every 50`）：1271 s（~4.2 s/update），**峰值显存 7024 MiB**（6.86 GiB < 7.5 GiB），
`approx_kl` 0.0002–0.045（首 3 个 update 后稳定 < 0.03 并被 `kl_stop` 限制），`explained_var` 0.001 → **0.93**，
`reward_mean` 0.70–0.90（三桶 a1/a0.85/a0.7 无系统差异），回合终止率 0.000–0.004。
**但 `delta_rms` 全程 = 0.0400**（= 探索 `std`），`||mu||` 几乎不动；训练结束 `w3` rms **0.00423**（absmax 0.021）→
残差均值 `||μ||_rms ≈ 0.005`（控制量程的 0.5%、自身 β=0.10 上限的 5%）。

### S3. Step 3：32 个未见种子（`seeds 100..131`，8 s / 800 步）与 CMU α=0.70

评估矩阵 `reports/phaseC2/eval_32seeds_summary.json`（逐种子 `eval_32seeds_perseed.csv`）：

| 条件 | 完成/总数 | 完成率 | Wilson 95 % | 中位时长 | 平均前进 | 平均侧偏 | 右膝 ROM | 残差 rms |
|---|---|---|---|---|---|---|---|---|
| `knee80` β=1 冻结 | 7/32 | 21.9 % | [11.0, 38.8] | 2.23 s | 1.365 m | 1.068 m | 21.11° | — |
| `knee80` β=1 残差 u300 | **7/32** | **21.9 %** | [11.0, 38.8] | 2.20 s | 1.378 m | 1.067 m | 20.49° | 0.0055 |
| `knee80` β=0 残差 u300 | **0/32** | 0 % | [0, 10.7] | 1.68 s | 1.221 m | 0.870 m | — | 0.0053 |
| `TVC33` β=1 冻结 | 32/32 | 100 % | [89.3, 100] | 8.00 s | 2.429 m | 0.753 m | 23.52° | — |
| `TVC33` β=1 残差 | 32/32 | 100 % | [89.3, 100] | 8.00 s | 2.258 m | 0.529 m | 23.39° | 0.0039 |
| `TVC33` β=0 残差 | 0/32 | 0 % | [0, 10.7] | 5.67 s | 2.80 m | 2.684 m | 32.55° | 0.0051 |
| `TVC39`（留出）β=1 冻结 | 6/32 | 18.8 % | [8.9, 35.3] | 2.18 s | −0.756 m | 0.972 m | 19.12° | — |
| `TVC39` β=1 残差 | 7/32 | 21.9 % | [11.0, 38.8] | 2.10 s | −0.766 m | 0.985 m | 20.19° | 0.0058 |
| CMU α=0.70 冻结（0..19，10 s） | 4/20 | 20.0 % | [8.1, 41.6] | 4.10 s | 0.074 m | 0.917 m | 24.36° | — |
| CMU α=0.70 残差 | **4/20** | 20.0 % | [8.1, 41.6] | 3.79 s | 0.074 m | 0.891 m | 24.46° | 0.0052 |

`reports/phaseC2/failure_diagnostics.json`：跌倒中位时刻（knee80）2.06 s vs 冻结 2.05 s；第一左支撑期横向根速度
`v_y = −0.451` vs 冻结 `−0.447 m/s`；`w_L` 均值 0.647 vs 0.649（p10 0.004 / p90 1.000）——**残差臂与冻结臂在所有诊断量上无法区分**。
CMU α=0.70 的 `v_y = −0.328`、`w_L` 均值 0.475，同样与冻结一致。

### Gate C2 判定：**未通过（FAIL）**

| 判据 | 要求 | 实测 |
|---|---|---|
| `knee80` β_base=1 | ≥ 16/32（50 %） | **7/32（21.9 %）** |
| `knee80` β_base=0 | ≥ 12/32（37.5 %） | **0/32** |
| `TVC33` 不遗忘 | ≥ 75 % | 32/32（100 %）✓（唯一达标） |
| CMU α=0.70 | ≥ 10/20 | **4/20** |

**失败机制（证据链，不是猜测）**：
1. 残差策略**从未真正动起来**：`||μ||_rms` 全程 ≈ 0.005（`w3` rms 0.0042），而 β_res 上限 0.10；
   PPO 机制本身是健康的（`approx_kl` 合规、`explained_var` 升到 0.93、`std` 稳定在 0.04、无 NaN/OOM）。
2. 结构性原因：冻结基座策略的**动作分布饱和**——实测 `|a_mean|` 均值 **1.84**、`std` 均值 **1.23**，而动作在
   `[-1,1]` 被截断，评估中 **70 % 的控制量停在 ±1**。加性残差 `clip(u_base + clip(δ,±0.1))` 对这部分维度是**恒等映射**；
   354 维梯度里只有少数未饱和维有信息，信噪比过低 → Adam 在 4800 个 minibatch 步（300 update × 2 epoch × 8）后只把
   `w3` 推到 0.004。
3. 因此 β_base=0 时残差仍是 1.68 s 的确定性必倒单轨（与 Phase A2 的冻结 β=0 完全一致），β_base=1 时与冻结基线逐指标持平。

**止损**：按任务书规定“若均未达标，不要继续堆训练步数，也不要直接进入 Phase C3”——本轮在此停止，
不启动 Phase C3（拐杖）扫描。下一步若要多给方法一次机会，必须先解决“残差对饱和动作无效”这个结构性因子
（单因子候选：把 `β_res` 提到 0.15 并改用**乘性门控**或对未饱和维单独放权；或把残差移到 `μ_base` 未截断前的空间），
而不是继续加 update 数。

**补充：`v/v_ref`（`reports/phaseC2/speed_ratios.json`，参考速度由重定向轨迹的骨盆位移算出：
knee80 0.2621、TVC33 0.214、TVC39 0.214、CMU 0.4648 m/s）**

| 条件 | 平均 `avg_forward_speed` | `v/v_ref` |
|---|---|---|
| `knee80` β=1 冻结 / 残差 | 0.463 / 0.468 m/s | 1.77 / 1.79 |
| `knee80` β=0 残差 | 0.727 m/s | 2.77 |
| `TVC33` β=1 冻结 / 残差 | 0.304 / 0.282 m/s | 1.42 / 1.32 |
| `TVC39` β=1 冻结 / 残差 | −0.384 / −0.388 m/s | −1.79 / −1.81 |
| CMU α=0.70 冻结 / 残差 | −0.115 / −0.115 m/s | −0.25 / −0.25 |

注意：`avg_forward_speed` 按初始航向投影、且把 1.7–2.2 s 就跌倒的回合也算进去，短回合的数值由起步前倾主导，
不能当作稳定步速读；它在这里只用来确认残差臂与冻结臂逐项一致（且留出患者 TVC39、CMU α=0.70 是**倒退**的）。

## Phase C2 Residual v2：3 项结构修改 + 100-update 破局快测（10 分钟档）→ 红灯止损

基线 commit `0984628`。针对上一轮 C2 的三个结构性死结（基座噪声方差是残差的 945 倍、`|a_mean|=1.84`
在未截断前加 ±0.10 全是死区、354 维里 260+ 维上半身肌肉稀释梯度），本轮只做一次 100-update 快测。

### V2.1 三项结构修改（全部在 `scripts/`，上游未改）

1. **动作空间缩到双下肢**：`residual_policy.active_actuators(model)` 用 `_env_builder.muscle_groups`
   的 `left_lower + right_lower`（**80 个**，索引 274–353，按模型实际索引排序去重）；Actor 输出 80 维，
   其余 274 个动作维残差**严格为 0**（`scatter_residual` 散射回 354 维）；`save_head/load_head`
   同步保存/读取 `active_actuators`（旧 354 维 checkpoint 无此键时默认 `arange(w3.shape[1])`）。
2. **先截断基座再加残差 + 放大残差权限**：
   `apply_residual(u, δ) = clip( clip(u, -1, 1) + clip(δ, ±β_res), -1, 1 )`；
   `STD_MIN/STD_MAX` 放宽为 `[0.02, 0.35]`，新增 CLI `--beta_res 0.50`、`--std_init 0.15`、
   `--std_min/--std_max`；`residual_std(params, lo, hi)` 与 `ppo_loss(..., std_lo, std_hi)` 同步透传。
3. **前置门复跑（全绿，`reports/phaseC2_v2/gate_*.json`）**：
   恒等 Gate `max|Δqpos|=|Δqvel|=|Δctrl|=|Δact|=|Δresidual| = 0.0`（120 步确定性，`n_active=80`，
   `u_clamped+0` 与基座逐位一致，随机模式 residual 最大 0.147）；`ppo_step` 首轮 `ratio = 1.0000`、
   actor/critic 均反传、`std∈[0.02,0.35]`、无 NaN。

### V2.2 100-update MJX 快测（`runs/residual_c2_v2/fast100`）

`--num_envs 24 --rollout_len 64 --updates 100 --base_noise_scale 0.0 --beta_res 0.50 --std_init 0.15
--lr 3e-4 --anneal_lr --kl_stop 0.05 --res_penalty 0.001 --res_smooth 0.001 --save_every 50`

- **465.7 s（4.7 s/update）**，**峰值显存 6960 MiB**（6.79 GiB < 7.5 GiB），`approx_kl` 0.0001–0.052，
  `explained_var` 0.008 → **0.795**，`delta_rms 0.150`（= `std_init`）、`delta_clip_frac 0.1 %`。
- **残差确实开始动了**：`||μ||_rms` 0 → 0.0095(u10) → 0.0179(u50) → 0.0203(u75) → **0.0213(u100)**，
  `w3` rms 0.0072（v1 跑 300 updates 才 0.0042）——三项结构修改确实解开了死区。

### V2.3 快检（8 个未见种子，仅用于放行判断；`reports/phaseC2_v2/quick_eval_summary.json`）

| 条件 | 同一批种子的冻结基线 | Residual v2 u100 | 绿灯线 |
|---|---|---|---|
| `knee80` β=0，seeds 100–107 | 0/8，中位 1.68 s | **0/8，中位 1.70 s** | 中位 ≥3.5 s 或 ≥2/8 ✗ |
| `knee80` β=1，seeds 100–107 | 1/8，中位 2.12 s | **1/8**，中位 2.15 s | ≥4/8 ✗ |
| CMU α=0.70 β=1，seeds 0–7 | 2/8，中位 3.94 s | **3/8**（37.5 %），中位 3.87 s | ≥4/8 ✗ |
| `||μ||_rms` | — | 0.0213（评估时 0.020–0.024） | ≥0.03 ✗ |

诊断（`diagnose_c2_failure.py`，同 8 种子）：knee80 β=1 残差臂跌倒中位 2.13 s vs 冻结 2.03 s；
第一左支撑期横向根速度 −0.381 vs −0.380 m/s；`w_L` 均值 0.639 vs 0.645；β=0 时 `v_y = −0.726 m/s`（比冻结 1.68 s 单轨更差）。
CMU α=0.70：`v_y = −0.318` vs −0.323，`w_L` 均值 0.451 vs 0.471。**下肢残差饱和率 0.0**（`|μ|` 远未触及 β_res=0.5）。

### Gate C2-v2 判定：**红灯 → 立即止损**

三条绿灯判据**均未满足**（`||μ||_rms` 0.021 < 0.03；knee80 β=0 仍卡在 1.70 s；knee80 β=1 1/8；CMU 3/8 < 4/8）。
按任务书**不扩 300 updates**，准备转 **Phase C3（拐杖机器人）**。

**诚实的读法**：v2 修好了"残差动不了"的机械问题（μ 增长率比 v1 快 ~5–8 倍），
但 100 updates × 1536 transitions = 15 万样本仍远不足以让 80 维残差学到能救 1.7 s 跌倒也救不了 1/8 的
knee80 失败；CMU α=0.70 的 2/8 → 3/8 只是 +1 个种子（Wilson 区间大幅重叠），不能算提升。
若将来再回到残差 RL，必须先解决"样本效率"，而不是再调 β_res 或步数。

---

## Stage 0：全量 StrokePiG 盘点、批量重定向质检、慢走过渡集与镜像符号验证（本地零算力阶段）

基线 commit `43fecfc`。本阶段只做数据底座，不启动任何训练；`musclemimic_models==1.0.5`
锁定，`external/MuscleMimic` 未改动，四条受保护参考（`TVC03/BWA6`、`BWA6_knee80`、
`TVC33/BWA04`、`TVC39/BWA03`）与冻结评估配置（`configs/eval_walk.json`、
`configs/eval_hemiparetic.json`）批量前后 SHA256 完全一致。

### 1. 原始 StrokePiG 盘点

- 50 例患者 / 151 条动态试次；**133 条合格**（时长 `>= 3.0 s`），18 条过短，0 条缺失；
  `TVC20`、`TVC52` 无合格试次，因此**合格患者 48 例**。
- 患者患侧 `L=22 / R=28`（置信 high 12 / moderate 11 / low 27，由 C3D 膝角与
  Excel `Pside/Nside` 首周期相关推断，复现 `TVC03/BWA6` Pside 0.948 / Nside 0.332）。
- 合格试次时长 `3.01–22.37 s`（中位 6.15 s），原始 `v_ref` `0.086–1.074 m/s`
  （中位 0.354 m/s）。输出见 `reports/stage0_dataset/strokepig_raw_inventory.csv`、
  `strokepig_patient_metadata.csv`、`raw_inventory_summary.json`。

### 2. 批量重定向与自动质检

- 两个新患者试跑：`TVC04/BWA6`、`TVC35/BWA04`，均 100 Hz、无 NaN、无地面穿模、无 >20° 跳变，
  膝角与原始膝角相关通过，确认既有 `C3D -> SMPL-H -> GMR -> canonicalize` 管线可用。
- 批量按每例 1 条代表试次重定向（含 5 例备用试次重试），**48/48 合格患者均通过质检**；
  51 条 canonical 轨迹中 **49 条 PASS**（3 条既有受保护参考 + 46 条新增），2 条 canonical 候选
  因 `joint_jump>20°` 或患侧膝相关不足被剔除，但同患者备用轨迹 PASS；6 条既有变体中
  `TVC03/BWA6_smplret` 仍为 REJECT。
- 49 条 canonical PASS：时长 `2.94–20.30 s`（中位 6.06 s；允许 30 fps 对齐 0.1 s 舍入），
  NaN 0，最大单帧 hinge 跳变 19.38°，足端 site 最低高度 0.0124 m，患侧膝相关最低 0.6375，
  任一侧膝相关最低 0.1002，速度分位 `0.0864/0.2548/0.3896/0.6759/1.0755 m/s`。
  输出见 `reports/stage0_dataset/strokepig_inventory.csv`、`summary.json`。

### 3. 健康慢走过渡集与镜像安全

- 慢走过滤（0.25–0.90 m/s、>=4.0 s、直行无急转弯）：本地缓存 **21 条文件 / 12 条唯一轨迹**
  （重复项为 head-yaw/rotation/slerp 变体，已标 `duplicate_variant`）；
  额外扫描原始 AMASS 2083 条，得到 **63 条可拉取候选**。
- 镜像验证（`scripts/check_mirror_symmetry.py`，`TVC33/BWA04` 2031 帧逐帧 MuJoCo `mj_forward`）：
  52 对左右关节范围/方向/polycoef 对称关系通过；足端 site 对称误差 `0.15–0.73 mm`，
  `subtree_com` 最大 `1.45 mm`，地面 z 误差 `0.08 mm`，无新增穿地（最大 `-1.02 mm` 在 2 mm 容差内），
  无膝过伸，镜像前后左右膝角精确互换。**结论：PASS**，Stage 1 可在现有容差下启用镜像增广。

### 4. 患者级划分与 Stage 1 入口

- `configs/stage0_dataset_manifest.json` 严格按患者级划分，无重叠：
  - **held_out 5 例**：`TVC39`（L 慢，固定） + `TVC24`（R 慢） + `TVC30`（L 中） +
    `TVC35`（R 中） + `TVC32`（R 快）；
  - **train 43 例**：`easy` 14 / `medium` 17 / `hard` 12（按患者 PASS 轨迹中位 `v_ref`，
    阈值 0.30 / 0.60 m/s）。
- Stage 1 可直接以该 manifest 构建“慢走健康过渡 + 患者步速课程”的混合采样；云端阶段可继续用
  `scripts/retarget_strokepig_batch.py --selection all-eligible` 补齐其余合格原始试次。
