# 偏瘫患者步态适配：Phase 0–2 总结

冻结 MuscleMimic `mm-10m-2`（`artifacts/checkpoints/checkpoint_12500`）在
`Stroke50/TVC03/BWA6_knee80` 上从第 **1.86–2.26 s（第一次支撑转换）** 跌倒的问题，
本轮用"严格单因子 + 定量证伪"的方式定位并尝试修复。结论：**根因已定位到可复现的物理量与
机制，但三条修复路径全部未通过验收门槛；下一步需要一个观测层面的决策。**

详细过程、命令与逐条证据见 [hemiparetic_adaptation_log.md](hemiparetic_adaptation_log.md)。

---

## 1. 已验证的物理根因（Phase 1，冻结策略，2 ms 分辨率）

1. **第一次左侧支撑期内，质心相对承重足的横向速度是单向的、且没有回落。**
   - `BWA6`（8/8 走完）：−10.4 cm/s 量级，先外移后**减速并反向**，净漂移 −10…−21 cm。
   - `BWA6_knee80`（2/8 走完）：**+20…+31 cm/s 单向**，净漂移 **+43…+70 cm**，从不反向；
     3 s 内质心横向漂移 +0.68…+1.14 m（全部向左）。
2. **参考自身的前额面是干净的**（Gate 1 → 跳过 Phase 2A）：`lat_bending`/`axial_rotation`/
   `hip_adduction` 在 0.5–2.0 s 与 `BWA6` 差 ≤1.14°（相关 ≥0.995），16 个 mimic site 横向差 ≤1.77 cm，
   参考质心横向差 2.6 mm。**不是重定向把前额面带偏了。**
3. **策略侧的髋内收肌被"松掉"**：第一支撑期 `add_l` 激活 0.182 → **0.020（−89 %）**、
   力 113 → **13 N**；`glmed_l` −18 %、`glmed_r` −21 %。即保持骨盆在支撑足上的那组肌肉退出工作。
4. **观测里没有侧向位置**（Q1）：`GoalTrajMimic` 的前瞻根位移是 `ref−ref`（开环），
   `FreeJointPosNoXY` 把模拟根 x,y 移除，策略只能看到侧向**速度**（第 88 维）。
5. **归一化没有压平信号**（Q4，本次实测出 2418 维观测的真实布局）：恰恰相反，
   `BWA6_knee80` 在跌倒前把侧向根速度推到 **+4.7σ**、右膝 site 横向位置/竖直根速度推到 **+11σ**。
   其中"侧向根速度越过 2σ"在 6 个失败回合中全部于跌倒前 **0.42–0.79 s** 出现，
   2 个存活回合与 `BWA6` 全部 8 回合均不触发（**14/14 分离**），可作为免费的前置失效指示。

一句话根因：**参考把右膝改到患者波形后，冻结策略在第一次支撑转换时用单向侧向速度把质心推出了
支撑面，而它既看不到侧向位置、奖励也几乎不惩罚侧向速度（0.15 m/s ≈ 总奖励的 0.28 %）。**

---

## 2. Phase 2B 三个臂的实测（配对 8 种子，8 s / 800 步，stochastic，起始帧 0，F0=1.0，无拐杖）

`v_ref = 0.2621 m/s`（由参考片段自身算出）。

| 臂 | 改动 | 完成 | 走完平均前进 | 最大侧偏（走完） | 承重期右膝活动 | 最伸直时刻 |
|---|---|---|---|---|---|---|
| 冻结 `checkpoint_12500` | — | 2/8 | 2.16 m | 0.57 / 0.32 m | 19.14° | 0.78 s |
| Arm 1 | `STEPS 20→64`、`NENV=32`、**LR 常数 3e-5**（关退火） | 3/8 | 1.98 m | 0.30 / 0.34 / 1.14 m | 21.43° | 0.83 s |
| Arm 2 | Arm 1 + `root_vel_w_sum 0.25`/`exp 50`、`root_pos_w_sum 0.20`/`exp 35`、`qpos_w_sum 0.35`、`rquat_w_sum 0.10`、终止阈值 1.0→0.4 | 2/8 | 2.09 m | 0.55 / 0.36 m | 未测（与冻结同结局） | — |
| Arm 3 @600 | Arm 2 + 预算 ×12（1.23 M transitions） | **5/8** | 1.87 m | 0.28–1.70 m | 20.26° | 0.70 s |
| Arm 3 @1200 | Arm 2 + 预算 ×24（2.46 M transitions） | **0/8** | —（跌倒回合出现**负前进**，掉头） | — | — | — |

逐种子数据：[phase2b_perseed.csv](phase2b_perseed.csv)；
图：[figures/phase2b_arms_overview.png](figures/phase2b_arms_overview.png)。

**三条硬性门槛全部未通过**：≥6/8 走完、走完平均 ≥1.9 m、真实沿参考行走
（最好一臂 5/8 与 1.87 m 都差一点，且走完回合侧偏 1.33–1.70 m、航向 93–106°，比 BWA6 基线更差）；
右膝承重期活动范围始终在 19–21°，没有一臂落进 15–18°（患者 16.6°）。

### 必须一起读的两个校正

- **航向/速度的绝对门槛本身不成立**：冻结策略在**已验收的 `BWA6`** 上是 8/8 走完，
  但 v/v_ref 也有 0.80–1.50、航向误差 28–68°、侧偏 0.21–0.74 m。
  所以"航向 <30°"这类绝对线必须改成相对判据（不比 BWA6 基线差）。
- **过速不是 knee80 特有的触发条件**（BWA6 上本来就有 1.2–1.5×），
  真正把"走完/跌倒"分开的是**前 2 s 的侧偏幅度**：BWA6 全程 ≤0.74 m；
  knee80 上两个走完回合 0.32/0.57 m，六个跌倒回合 0.93–1.34 m。

### 为什么"奖励改了没效果"这句话不能这么说

把两个 100 更新臂的 checkpoint 与 `checkpoint_12500` 逐叶比较（53 个叶节点）：
**‖Δθ‖/‖θ‖ 只有 3.1e-3 / 3.3e-3（0.3 %）**，`residual_gate_init=-2.0`（残差权限 ≈12 %），
而原训练预算是 2.05e9 步（本轮 128 k = 0.006 %）。所以 Arm 1/2 的"行为没变"是**功率不足**，
不能当作"奖励路径被证伪"。Arm 3 把预算放大 12× 后 ‖Δθ‖/‖θ‖ 才到 6.1e-3，行为随即明显变化
（2/8 → 5/8），继续放大到 24× 则崩坏（0/8 + 后退）。**这条奖励形状本身不稳定**，
不是"再多算力就能过"。

---

## 3. 最优配置与产物路径

| 项 | 值 |
|---|---|
| 主仓 HEAD（实验开始） | `61790fa`（`external/MuscleMimic` `47b653d`，未打补丁） |
| 依赖锁 | `configs/constraints.txt`：`musclemimic_models==1.0.5`（不得升级，1.0.6 翻转左膝等式约束符号） |
| 观测 / 动作 | 2418 维 / 354 维，17 个 `sites_for_mimic`（未改） |
| 参考 | `Stroke50/TVC03/BWA6_knee80`，sha256 前缀 `2d9117c598dfab03`，676 帧 @10 ms，ROM 17.61° |
| 目前最好 | `runs/finetune/phase2b_arm3_32x64_1200u/checkpoints/261210T132855-pid50597-fc94df/checkpoint_13100`（5/8 走完，**未达验收**） |
| 冻结基线产物 | `runs/right_knee_fix/knee80/stochastic/`（8 s / 800 步） |
| 资源 | 峰值显存 6520–6524 MiB（< 7.5 GiB），单进程，128 k 预算 wall 4:36，1.23 M 预算 wall 43:55 |

## 4. 复现命令

```bash
# 参考加载核对（路径 / sha256 / 期望 ROM）
PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/verify_reference_loading.py

# Phase 1 高分辨率采集 + 分析（3 s，2 ms 子步重放接触力）
PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/phase1_capture.py
PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/phase1_analyse.py

# Q4 观测归一化（含 2418 维布局的实测证据）
PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/phase1_obs_norm.py

# 冻结 / 微调策略的 8 种子验收
PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/eval_walk.py \
  --checkpoint <ckpt> --motion_path Stroke50/TVC03/BWA6_knee80 --mode stochastic \
  --seeds 0 1 2 3 4 5 6 7 --seconds 8 --horizon 800 --out_dir <out>

# 行走门槛打分 + 右膝承重期指标 + 汇总图
PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/phase2b_gate.py \
  --cand_root <root> --cand_arm <arm> --label <label> --out_dir <out>
PYTHONPATH=external/MuscleMimic:scripts .venv-gmr/bin/python scripts/analyze_knee80_finetune.py \
  --ft_root <root> --ft_arm <arm> --out_dir <out> --table <csv> --figure <png>
PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/phase2b_plot.py \
  --arms frozen:runs/right_knee_fix/knee80 arm1:... --out runs/phase2b/arms_overview.png

# 训练（唯一入口，EXTRA_ARGS 传 Hydra 覆盖）
MOTION=Stroke50/TVC03/BWA6_knee80 NENV=32 STEPS=64 UPDATES=100 MINIBATCHES=8 LR=3e-5 \
  SEED=0 RUN=$PWD/runs/finetune/<name> EXTRA_ARGS="experiment.anneal_lr=false ..." \
  bash scripts/train_patient_finetune.sh
```

## 5. 尚未解决的阻塞项 / 未验证的判断

1. **侧向位置不可观测**（Q1）是唯一没有被任何臂触及的结构性缺陷。按止损规则，本轮不再堆算力。
2. 我**没有**证明"这条参考在动力学上不可行"：`BWA6`（同一模型、同一个人、只差右膝）8/8 走完，
   参考前额面又干净，因此现有证据指向控制/观测，而不是参考本身。
3. `knee80` 参考的右膝承重期活动幅度（13.69°）本身低于患者（16.6°），
   即使完美跟踪也只能复现 13.69°；本轮所有策略实测 19–21°，**问题在策略跟不上，不在参考不足**。
4. 单训练种子的结果只能表述为初步结论；Arm 3 @600 的 5/8 尚未用第二个训练种子复核（按计划应先过门槛再复核）。
5. 未做：Phase 3（多患者筛选、`configs/eval_hemiparetic.json`、F0 课程）；
   观测层改动（选项 A）与残差权限改动（选项 B）都需要你确认后再执行。

## 6. 决策请求（二选一，均为单因子）

- **选项 A（推荐）**：观测追加 2 维"交叉偏移反馈"（`root x,y` 相对参考当前帧的水平差），
  2418 → 2420，首层 kernel 补两列零初始化，其余权重逐位不动（初始行为与冻结策略完全一致）。
  判据：600 次更新后 ≥6/8 走完、侧偏 ≤0.9 m、航向 ≤68°（BWA6 基线水平）。
- **选项 B**：不碰观测，只把 `residual_gate_init` −2.0 → 0.0（残差权限 12 % → 50 %），
  其余同 Arm 3 @600。若仍 <6/8，则"不改观测无法解决"成立，回到选项 A。代价约 30 min。
