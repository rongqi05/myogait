# 右膝跟踪奖励的单因素 A/B：λ_right = 0 对 0.15

> **状态：已撤回（2026-12-10）。** 由于未通过，对策略的这一处调整已撤销：
> `external/MuscleMimic` 已用 `bash patches/apply_mimic_gate.sh --reverse` 回退到上游
> `47b653d` 的原实现（`MimicReward` 不含 gate，`conf_fullbody.yaml` 不含 gate 配置，
> `train_patient_finetune.sh` 也不再传这三个覆盖项），微调出来的 A/B checkpoint 不再被任何脚本引用。
> 补丁文件、脚本、逐种子数据与本文保留在此，作为"这条路走不通"的记录；
> 要重跑本实验，先 `bash patches/apply_mimic_gate.sh` 再按第九节的命令加回三个覆盖项。

**判定：未通过。** 在相同参考、相同官方 checkpoint、相同训练预算下，把右膝逐帧跟踪项乘进模仿奖励
（λ_right = 0.15）没有把右膝误差降下来：8 个种子的配对 RMSE 只从 26.40° 变到 26.36°（−0.14%），
预先固定的主比较（种子 0–2）反而变差 2.6%。行走保住了 3/3，但种子 6 在 3.00 s 物理跌倒。

| 指标 | A（λ=0） | B（λ=0.15） | 目标 | 结果 |
|---|---|---|---|---|
| 右膝逐帧 RMSE，种子 0–2（**主比较**） | 26.01° | 26.69° | −20% | **+2.6%（变差）** |
| 右膝逐帧 RMSE，种子 3–7（复核） | 27.87° | 26.16° | −20% | −6.1%，其中一半来自跌倒回合 |
| 右膝逐帧 RMSE，8 种子共同有效时段 | 26.40° | 26.36° | −20% | **−0.14%** |
| 右膝逐帧 RMSE，7 个双方都走完的种子 | 27.68° | 28.18° | −20% | +1.8%（变差） |
| 完成率（走完 6.75 s 片段） | 8/8 | 7/8 | 保住 3/3 | 3/3 保住，种子 6 跌倒 |
| 承重期最小屈角（越小=越伸） | 1.06° | 1.12° | 抬高 | **无改善** |

冻结官方策略作描述性基线：RMSE 28.52°，8/8 走完片段。A、B 都比冻结版好约 1–2°，
但那是"微调"本身带来的，与本次奖励改动无关。

---

## A. 运行时链路与配置核对

### 实际加载的模块

| 项 | 值 | 证据 |
|---|---|---|
| 仓库 commit（改动前） | `886d931`，工作区仅 `?? scripts/render_hd.py` | `git log` / `git status` |
| 仓库根 `AGENTS.md` | **不存在**；读过 `external/MuscleMimic/AGENTS.md`（上游开发规范） | `ls` / `find` |
| 上游代码 | `external/MuscleMimic`，commit `47b653d` | 子目录自带 `.git` |
| 训练入口 | `external/MuscleMimic/fullbody/experiment.py` → `musclemimic.runner.engine.run_experiment` | `train_patient_finetune.sh` |
| Hydra 配置 | `external/MuscleMimic/fullbody/conf_fullbody.yaml` | 同上 |
| 奖励类 | `external/MuscleMimic/musclemimic/core/reward/trajectory_based.py:154` `MimicReward` | `.venv-train` 里没有安装版 `musclemimic`（只有 `musclemimic_models 1.0.5`），`PYTHONPATH=external/MuscleMimic` 生效 |
| 版本 | Python 3.11.15 / MuJoCo 3.4.0 / JAX 0.7.2 / `musclemimic_models 1.0.5` | 各 venv 实查 |

因为 `external/` 在 `.gitignore` 里，改动同时导出为可追踪补丁
[`patches/0001-mimic-reward-single-joint-gate.patch`](../patches/0001-mimic-reward-single-joint-gate.patch)，
用 [`patches/apply_mimic_gate.sh`](../patches/apply_mimic_gate.sh) 打到干净的 `external/MuscleMimic` 上。

### 解析后的奖励配置

`conf_fullbody.yaml` → `experiment.env_params.reward_params`：

```
qpos_w_sum 0.1   qvel_w_sum 0.1   root_pos_w_sum 0.1   root_vel_w_sum 0.1
rpos_w_sum 0.6   rquat_w_sum 0.01 rvel_w_sum 0.1
action_out_of_bounds_coeff 0.01（默认，未写在 yaml 里）  action_rate/activation_energy 0.0
use_mean_exp_reward false（→ exp(-β·mean(dist)) 形式）
```

`MimicReward.__call__` 的结构（本次改动的落点）：

```
mimic = 0.1·qpos_reward + qvel_w·qvel_reward + 0.1·root_pos_reward + root_vel_w·root_vel_reward
        + 0.6·rpos_reward + 0.01·rquat_reward + 0.1·rvel_rot + 0.1·rvel_lin      # 全部非负
total = clip(mimic + penalty_total, 0)                                          # penalty ≤ 0
```

其中 `qvel_w`/`root_vel_w` **从 carry 读，不读 reward_params**：

* 训练时 `runner.py:182` 用 `reward_params.get("qvel_w_sum", 0.2)` = **0.1** 覆盖 carry；
* 评估时没人覆盖，`LocoCarry` 的默认值 **0.2** 生效（实测 carry 权重 0.2 / 0.2）。

也就是说**同一份配置在训练和评估里 qvel/root_vel 权重不同**。这是上游既有的不一致，不是本次引入的；
本轮所有指标都是角度而不是奖励值，因此不影响结论，但引用"reward 数值"时必须注明是哪一侧。

### 同一物理时刻的两侧角度从哪里读

* 参考侧：`qpos_traj = traj_data_single.qpos[self._qpos_ind]`，`traj_data_single = env.th.get_current_traj_data(carry)`，
  即 `carry.traj_state.subtraj_step_no` 那帧。
* 仿真侧：`qpos = data.qpos[self._qpos_ind]`，`data` 是本控制步物理推进之后的状态。
* 时间对齐：`_mjx_simulation_post_step` / `_simulation_post_step` 在**建观测之前**把
  `subtraj_step_no += 1`，所以奖励里 `data`（第 k 步之后）与参考第 k+1 帧是同一时刻。
  实测 `traj_dt = control_dt = 0.010 s (100 Hz)`，一控制步对一参考帧。
* 关节地址按名字解析：`knee_angle_r` → qpos 地址 **66**，`knee_angle_l` → **80**，模型 `nq = 89`。
  qpos 是**弧度**，日志里换成度。
* 符号口径：`knee_angle_r` 增大 = 屈膝。用 `femur_r/tibia_r/calcn_r` 三点内夹角核对，
  几何角恒比 `knee_angle_r` 大 ~8°，两者同增同减。

## 三、代码改动（默认关闭）

`MimicReward` 增加三个 `reward_params`：

```yaml
joint_track_gate_joint: null        # 关节名；null = 关闭
joint_track_gate_lambda: 0.0        # λ_right
joint_track_gate_sigma_deg: 10.0    # σ
```

`__call__` 里只乘在已经确认非负的模仿分量上：

```python
mimic_reward_original = total_reward          # 上面那个非负和
if gate_on:
    e = qpos[idx] - qpos_traj[idx]            # 同一时刻、同一关节、弧度
    factor = 1 - λ * (1 - exp(-0.5*(e/σ)^2))
    total_reward = mimic_reward_original * factor
total_reward = total_reward + total_penalities
total_reward = maximum(total_reward, 0)
```

λ=0 时**一次浮点运算都不做**（Python 层 `if`），所以和原实现逐位一致——已实测，见下节。
惩罚项、裁剪、终止条件、观测、网络、肌力、摩擦都没动。

同时把四个量写进 `reward_info` 并接到训练日志（`reward_mimic_original`、`joint_gate_error_deg`、
`joint_gate_factor`，也就是任务里说的 original_mimic_reward / right_knee_error / factor）。
因为 `wandb.mode=disabled` 时引擎原本什么指标都不落盘，加了一行精简 metrics trace
（`engine.py`），否则这类运行无法审计。

## 四、训练前验证（全部通过）

`scripts/gate_selfcheck.py` → `runs/gate_selfcheck/gate_selfcheck.json`，`all_pass = true`。
验证脚本把两条链路都覆盖了：MuJoCo/numpy（真机评估路径）和 JAX 训练路径。

**(1) λ=0 恢复原奖励。** 打补丁前后各跑一次同一确定性回合（`checkpoint_12500`，
`TVC03/BWA6`，seed 0，120 控制步，同一冻结轨迹）：

| 量 | max\|Δ\| |
|---|---|
| `qpos` | **0.000e+00** |
| `qvel` | **0.000e+00** |
| `ctrl` | **0.000e+00** |
| `act` | **0.000e+00** |
| `reward` | **0.000e+00** |

数值精度 float64，全程 120 步逐位相同。

**(2) 可控输入的 factor 表**（λ=0.15，σ=10°，左右符号对称，|e| 增大单调下降）：

| \|e\| | 0° | 1° | 5° | **10°** | 20° | **30°** | 60° |
|---|---|---|---|---|---|---|---|
| factor | 1.0000 | 0.9993 | 0.9824 | **0.9410** | 0.8703 | **0.8517** | 0.8500 |

与任务给的 1.000 / 0.941 / 0.852 一致（0.852 处为 σ 与 exp 的精确值 0.8517）。

**(3) 奖励记账自洽。** 同一条轨迹上 120 步：

* 逐项重建的 `Σ w·term` 与 `reward_mimic_original` 最大差 **8.7e-8**（float32）；
* `clip(mimic·factor + penalty, 0)` 与 `reward_total` 最大差 **3.0e-8**；
* λ=0 时 `factor` 恒为 1、`error` 恒为 0（严格相等）；
* λ=0.15 时 `factor` 与公式逐点残差 **0.0**，最小 0.850，中位 0.856，97.5% 的步 factor < 0.99。

**(4) 离线作用到已有回放。** `TVC03/BWA6 stochastic seed1`（6.74 s，675 步）：
平均 |e| 26.17°，最大 45.41°，平均 factor 0.863（等价于奖励被削 13.7%）。
扣分最大的 5 帧都在 t = 3.07–3.11 s，右足竖直力 308–532 N——即**扣分落在真实承重期**，
不是错帧。图：`runs/gate_selfcheck/gate_offline_replay.png`。

**(5) JAX 训练路径冒烟**（2 次更新，64 环境）：

| 组 | error | factor | mimic_original | total |
|---|---|---|---|---|
| A | 0.00000 | 1.00000 | 0.85508 | 0.82817 |
| B | −13.79896 | 0.92526 | 0.85513 | 0.76564 |

A 的 `0.85508 − 0.02691 = 0.82817` 精确闭合；B 的 factor 明显小于 1，说明开关在 JAX 路径上确实生效。

## 五、等预算 A/B 训练

| | A | B |
|---|---|---|
| 起始 checkpoint | `artifacts/checkpoints/checkpoint_12500` | 同 |
| 参考 | `Stroke50/TVC03/BWA6`（GMR，`offset_to_ground=false`） | 同 |
| λ_right | 0.00 | 0.15 |
| σ | 10° | 10° |
| 环境 / 步数 / 更新 | 64 × 20 × 100 = 128000 步 | 同 |
| lr / minibatches | 5e-5 / 8 | 同 |
| 种子 | 0 | 同 |
| 网络 | 5×1024，gated residual（`gate_init=-2.0`） | 同 |
| 肌力 F0 | 1.0 / 1.0，无拐杖 | 同 |
| 结果 checkpoint | `.../ab_A_64x20_100u/checkpoints/*/checkpoint_12600` | `.../ab_B_64x20_100u/.../checkpoint_12600` |
| 耗时 / 峰值显存 / 峰值 RSS | 3:04 / 6901 MiB / 5.88 GB | 3:07 / 6901 MiB / 5.84 GB |

两组顺序运行，都从 `checkpoint_12500` 起、`auto_resume=false`、`reset_lr_schedule_on_resume=true`。
历史 A 组（`runs/finetune/TVC03_lr5e-5_64x20_100u`）配置一致，但本轮改了源码，
所以按任务要求**重跑 A**，用同一份代码做对照。

训练日志里能看到 gate 的量（`runs/finetune/ab_B_64x20_100u/train.log`）：

```
[metrics step=2048128000 return=218.7109 len=324.5] reward/total=0.69124
  reward/mimic_original=0.82953 reward/joint_gate_error_deg=-27.97578
  reward/joint_gate_factor=0.86423 reward/penalty=-0.02580 err/joint_pos=0.31958
  PPO/early_termination_rate=0.16667
```

B 从头到尾 `joint_gate_error_deg ≈ −28°`、`factor ≈ 0.86`，也就是**整个训练过程都贴着 factor 的地板**。

## 六、评估

协议与历史患者回放完全一致，以便和已有基线直接比：`stochastic`、种子 0–7、
`--seconds 8 --horizon 800`、起始帧 0、`checkpoint_12500` 的终止条件。每个种子是一次独立回合，无中途重置。

### 逐种子

| seed | A RMSE | B RMSE | Δ | 相对 | A 承重 RMSE | B 承重 RMSE | A 结束 | B 结束 |
|---|---|---|---|---|---|---|---|---|
| 0 | 27.47 | 25.69 | +1.79 | +6.5% | 27.94 | 24.84 | clip_end | clip_end |
| 1 | 22.56 | 26.45 | −3.89 | −17.3% | 23.68 | 26.99 | clip_end | clip_end |
| 2 | 28.00 | 27.95 | +0.06 | +0.2% | 28.68 | 28.50 | clip_end | clip_end |
| 3 | 27.35 | 28.27 | −0.91 | −3.3% | 27.94 | 28.26 | clip_end | clip_end |
| 4 | 29.40 | 29.69 | −0.30 | −1.0% | 30.25 | 30.49 | clip_end | clip_end |
| 5 | 29.27 | 29.08 | +0.18 | +0.6% | 29.70 | 29.35 | clip_end | clip_end |
| 6 | 23.62 | **13.60** | +10.02 | +42.4% | 23.82 | 13.17 | clip_end | **physical_fall @3.00 s** |
| 7 | 29.71 | 30.17 | −0.45 | −1.5% | 30.60 | 31.34 | clip_end | clip_end |

种子 6 的 B 回合在 3.00 s、躯干倾角 63.3° 跌倒，只剩 301 步，所以它的 13.60° 是**截断后的 RMSE**，
不能当作改善。按共同有效时段（双方都取前 301 步）重算：A 17.43° / B 13.60°——这一对确实变好，
但代价是跌倒。7 个双方都走完的种子里，B 比 A 差 1.8%。

### 中间 checkpoint 的趋势（顺带看一眼）

把两组的 `checkpoint_12550`（第 50 次更新）也按同协议评一次（种子 0–2）：

| | 50 update | 100 update |
|---|---|---|
| A 右膝 RMSE | 27.83° | 26.01° |
| B 右膝 RMSE | 26.41° | 26.69° |
| B 相对 A | **−5.1%** | **+2.6%** |

**方向在两个 checkpoint 之间翻了号**，而两处的差值（5.1% 与 2.6%）都小于同配置重跑的 ±5% 波动（第七节第 3 条）。
所以这 100 次更新里 A 与 B 的差别始终在噪声水平，不能从趋势里读出"再多训练就会改善"。

### 分期（沿用仓库已审计的判据：力 > 20 N，间隔 < 0.15 s 合并，< 0.10 s 丢弃）

| 量 | A | B | 参考 |
|---|---|---|---|
| 承重期 RMSE | 27.83° | 26.62° | — |
| 摆动期 RMSE | 25.31° | 25.54° | — |
| 承重期平均有符号误差（负=比参考更伸） | −26.91° | −24.90° | — |
| 摆动期平均有符号误差 | −23.65° | −22.50° | — |
| **承重期最小屈角（伸得最直的时刻）** | **1.06°** | **1.12°** | 参考全程 ≥ 38.6° |
| 摆动期峰值屈角 | 40.06° | 42.24° | 参考 ≤ 47.1° |
| 右膝 ROM（仿真） | 39.0° | 43.7° | **8.5°** |
| 右膝相关系数 | 0.169 | 0.252 | — |

**"右脚踩地后伸得过直"没有改善。** 参考把右膝几乎固定在 38.6–47.1°（一个僵直屈膝的姿势），
而两个策略在承重期都会伸到 0–1°；B 承重期最小屈角 1.12°，与 A 的 1.06° 无实质差别。
B 唯一明显变化的是**摆动期幅度变大**（seed 0 峰值冲到 59°，ROM 39→60°），方向正好相反。

### 代偿

| 量 | A | B |
|---|---|---|
| 前进距离 / 平均前向速度 | 2.47 m / 0.367 m/s | 2.15 m / 0.353 m/s |
| 左膝 RMSE / 左膝 ROM | 21.53° / 58.1° | 22.01° / 57.8° |
| 左足趾尖峰值离地高度 | 0.069 m | 0.092 m |
| 左足卸载事件数（每回合） | 3.9 | 3.5 |
| 最大侧偏（仅描述） | 0.728 m | 0.584 m |
| 完成率 | 8/8 | 7/8 |

前进、左腿、抬脚都在同一量级，没有系统性退化，但也没有变好；唯一明确的代价是那一次跌倒
（顺带说明：A 自己也不稳，seed 1 侧偏 1.82 m、seed 6 侧偏 1.06 m）。

### 两个问题分开回答

1. **B 是否更贴近 GMR 参考？** 用同模型逐帧误差：**没有**。8 种子共同时段 −0.14%，主比较 +2.6%。
2. **B 是否更接近患者？** 更远。患者右膝 ROM 19.3°（实验室 `RKneeAngles` 通道），
   参考 ROM 8.5°，A 39.0°，**B 43.7°**。注意口径：仿真/参考都用模型铰链 `knee_angle_r`，
   患者值来自另一套零位，只能比 ROM 与波形，不能比绝对角。
   所以"右膝 ROM 从 40° 降到 9°"这个方向**没有发生**，发生的是 39° 升到 44°。

## 七、为什么几乎没变：两个可量化的原因

**先按任务要求的三分类定性**：整体属于**"奖励改动几乎没有改变行为"**——8 个种子配对后
−0.14%，主比较 +2.6%，承重期最小屈角几乎不动。唯一例外是种子 6：它属于**"右膝改善但行走退化"**
（共同有效时段 17.43°→13.60°，然后在 3.00 s 跌倒）。没有任何一个种子落在"右膝跟踪和行走同时改善"。
下面两条是造成第一种情况的可测原因。

**(1) 右膝在奖励里本来就极轻。** 权重之和 ≈ 1.31，其中 site 相对位置 `rpos` 占 45.8%，
关节角 `qpos` 只占 7.6%；而 `qpos_reward = exp(-10·mean(Δq²))` 是对 **85** 个非四元数分量的平均，
右膝只占其中 1 个。于是右膝对整条模仿奖励的有效权重 ≈ 7.6% / 85 ≈ **0.09%**。
对整条奖励乘一个（见下）几乎恒定的 0.86，改变的是奖励的**水平**，不是动作之间的**相对优劣**。

**(2) gate 全程贴着地板，几乎退化成常数。** 在已记录的回放上实测：平均 |e| = 26.0° = 2.6σ，
factor = 0.865 ± 0.026，**64% 的帧 factor < 0.86**（即已被压到下限附近），只有 8.5% 的帧落在
|e| < 15° 的可分辨区间。PPO 做 advantage 归一化并学习 value，接近常数的乘性缩放会被吸收，
梯度上几乎没有差别。这也解释了为什么"变了但等于没变"：A 与 B 的膝角逐点 RMS 差 1.3–20°，
但聚合量（ROM、承重最小屈角、摆动峰值）在种子 2/4/7 只差 ≤0.2°、种子 3/5 差 1.2–1.5°
（这 5 个种子的逐点 RMS 仍有 1.3–6.8°，即差异是相位与细节，不是朝参考的系统纠正）。
剩下 3 个种子确实变了，方向还各不相同：种子 0 摆动峰值冲到 59.3°（ROM 39.0→60.0）、
种子 1 摆动峰值从 46.1° 掉到 40.5°、种子 6 在 3 s 跌倒。

**(3) 单次训练的可复现带宽比效应还大。** 同一配置（A）历史那次与本次重跑，三个种子的 RMSE 差
+0.67 / −1.26 / −0.53°，相对 2.5% / −5.3% / −1.8%。也就是说**同配置重跑本身就有 ±5% 的波动**，
而 A→B 的效应是 0.1–3%。单训练种子的结果只能按"初步实验"表述。

## 八、下一轮最值得改的一项

**把权重放到真正承载右膝的那一项上，而不是继续调 λ。** 按第 (1) 条的算术，
`right_knee_mimic` 站点在 `rpos`（权重 0.6、17 个站点）里占 ≈ 3.5%，
是右膝 `qpos` 分量（0.09%）的 **~40 倍**；而且站点误差是位置误差，直接对应"膝盖伸得过直"这个几何现象。
建议的单因子实验：保持 λ=0、其余全不动，只把 `rpos` 的加权平均改成对
`right_knee_mimic` 站点加权（例如该站点单独占 0.6 的一半），
判据仍是同一套：8 种子配对右膝 RMSE 降 ≥20% 且完成率不降。

若还想沿用本轮的 gate 形式，则必须先解决 σ：σ=10° 而实际误差 ~26° 时 gate 退化成常数，
σ 至少要与误差同量级（或改成对 `qpos` 里右膝那一项单独加权、而非对总奖励加权）才有梯度意义。
本轮按任务要求**不追加第二个奖励、不继续搜权重**，只把证据留在这里。

## 九、复现

**注意：这一节在默认状态下不能直接跑**——gate 已撤回，必须先打补丁，并在训练命令里加回
三个 `reward_params` 覆盖项（启动脚本已不再传它们）。

```bash
export PYTHONPATH="$PWD/external/MuscleMimic:$PWD/scripts"

# 0) 打补丁（本机 external/ 已被忽略，补丁在仓库里）；跑完用 --reverse 撤回
bash patches/apply_mimic_gate.sh

# 1) 训练前验证（4 项，约 3 min）
.venv/bin/python scripts/gate_selfcheck.py --out_dir runs/gate_selfcheck

# 2) 等预算 A/B（各约 3 min，单进程 64 环境，峰值显存 ~6.9 GB）。
#    两组唯一的差别是 EXTRA_ARGS 里的 lambda（0.0 / 0.15）。
GATE_EXTRA="experiment.env_params.reward_params.joint_track_gate_joint=knee_angle_r \
  experiment.env_params.reward_params.joint_track_gate_sigma_deg=10.0"
MOTION=Stroke50/TVC03/BWA6 NENV=64 STEPS=20 UPDATES=100 MINIBATCHES=8 LR=5e-5 SEED=0 \
  EXTRA_ARGS="$GATE_EXTRA experiment.env_params.reward_params.joint_track_gate_lambda=0.0" \
  RUN=$PWD/runs/finetune/ab_A_64x20_100u bash scripts/train_patient_finetune.sh
MOTION=Stroke50/TVC03/BWA6 NENV=64 STEPS=20 UPDATES=100 MINIBATCHES=8 LR=5e-5 SEED=0 \
  EXTRA_ARGS="$GATE_EXTRA experiment.env_params.reward_params.joint_track_gate_lambda=0.15" \
  RUN=$PWD/runs/finetune/ab_B_64x20_100u bash scripts/train_patient_finetune.sh

# 3) 评估：3 个 arm × 种子 0–7（每个种子一次独立回合）
A_CKPT=$(ls -d runs/finetune/ab_A_64x20_100u/checkpoints/*/checkpoint_12600)
B_CKPT=$(ls -d runs/finetune/ab_B_64x20_100u/checkpoints/*/checkpoint_12600)
for s in 0 1 2 3 4 5 6 7; do
  .venv/bin/python scripts/eval_walk.py --checkpoint artifacts/checkpoints/checkpoint_12500 \
    --motion_path Stroke50/TVC03/BWA6 --mode stochastic --seeds $s --seconds 8 --horizon 800 \
    --out_dir runs/right_knee_ab/frozen
  .venv/bin/python scripts/eval_walk.py --checkpoint "$A_CKPT" \
    --motion_path Stroke50/TVC03/BWA6 --mode stochastic --seeds $s --seconds 8 --horizon 800 \
    --out_dir runs/right_knee_ab/A
  .venv/bin/python scripts/eval_walk.py --checkpoint "$B_CKPT" \
    --motion_path Stroke50/TVC03/BWA6 --mode stochastic --seeds $s --seconds 8 --horizon 800 \
    --out_dir runs/right_knee_ab/B
done

# 3b) 可选：中间 checkpoint 的趋势（第 50 次更新）
for s in 0 1 2; do
  .venv/bin/python scripts/eval_walk.py --checkpoint \
    "$(ls -d runs/finetune/ab_A_64x20_100u/checkpoints/*/checkpoint_12550)" \
    --motion_path Stroke50/TVC03/BWA6 --mode stochastic --seeds $s --seconds 8 --horizon 800 \
    --out_dir runs/right_knee_ab_mid/A_mid
  .venv/bin/python scripts/eval_walk.py --checkpoint \
    "$(ls -d runs/finetune/ab_B_64x20_100u/checkpoints/*/checkpoint_12550)" \
    --motion_path Stroke50/TVC03/BWA6 --mode stochastic --seeds $s --seconds 8 --horizon 800 \
    --out_dir runs/right_knee_ab_mid/B_mid
done

# 4) 指标、汇总、图、视频
.venv/bin/python scripts/analyze_right_knee_ab.py --root runs/right_knee_ab
.venv/bin/python scripts/plot_right_knee_ab.py --root runs/right_knee_ab
.venv/bin/python scripts/render_right_knee_ab_video.py --seed 0 \
  --out reports/video/right_knee_ab_seed0.mp4
```

产物：`runs/right_knee_ab/per_seed.csv`（逐种子）、`summary.csv` / `summary.json`（汇总）、
`joints.json`（关节地址与接触判据常量）；同样的两张表也复制到
[`reports/right_knee_ab_per_seed.csv`](right_knee_ab_per_seed.csv) 与
[`reports/right_knee_ab_summary.csv`](right_knee_ab_summary.csv) 随仓库保存。
图 `reports/figures/right_knee_ab_seed0.png`（主图）、
`right_knee_ab_allseeds.png`（补充图）；视频 `reports/video/right_knee_ab_seed0.mp4`
（2880×720，20 fps，6.75 s，参考 / A / B 同一机位同一时钟，随时间显示右膝角与承重状态）。

## 十、局限与未验证

* **单一训练种子**（seed 0）、100 次更新的短预算。按第 (3) 条，这只能算初步实验。
* 训练侧种子固定 0 是 Hydra 配置默认（`experiment.seeds: null → [0]`）；
  评估种子 0–7 与训练种子无关，是策略采样种子。
* `external/` 被 git 忽略，改动以补丁形式入库；若上游 `47b653d` 之后有变动，补丁需要重做。
* 评估与训练的 `qvel`/`root_vel` 奖励权重不同（0.2 对 0.1，见第二节），本轮未修正，因为它不影响角度指标。
* 侧别仍按"左／右"表述，尚未确认临床患侧。
* 视频只覆盖 seed 0；其他种子没有渲染。
