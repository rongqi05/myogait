# 偏瘫患者步态适配：Phase 0–2D 总结

冻结 MuscleMimic `mm-10m-2`（`artifacts/checkpoints/checkpoint_12500`）在
`Stroke50/TVC03/BWA6_knee80` 上从第 **1.86–2.26 s（第一次支撑转换）** 跌倒的问题，
本轮用"严格单因子 + 定量证伪"的方式定位并尝试修复。结论：**根因已定位到可复现的物理量与
机制；Phase 2B 的三条路径、Phase 2C 的观测闭环（选项 A）与 Phase 2D 的六条训练臂全部未通过
验收门槛（G1 需 ≥6/8，全程最好 5/8）。** Phase 2D 进一步证明：把 3 维反馈从"死通道（0.45 %）"
改成"活通道（8.6–13.3 %）"也只换来 4/8，因此"给策略侧向闭环"这一假设在本参考上已被证伪，
瓶颈不在观测、不在奖励、也不在预算。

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
| 目前最好（轨迹质量） | `runs/finetune/obs2421_a_32x64_600u/checkpoints/261214T075309-pid23712-184949/checkpoint_199`（5/8 走完、侧偏 ≤0.41 m、航向 ≤61°、奖励 574–616，**完成率与前进距离未达验收**） |
| Arm 3 参考点 | `runs/finetune/phase2b_arm3_32x64_1200u/checkpoints/261210T132855-pid50597-fc94df/checkpoint_13100`（5/8，但侧偏 1.33–1.70 m） |
| 冻结基线产物 | `runs/right_knee_fix/knee80/stochastic/`（8 s / 800 步） |
| Phase 2D 最佳（2418 维） | `runs/finetune/arm1a_2418_400u/checkpoints/261214T085316-pid51548-299edb/checkpoint_12900`（3/8，但**无掉头**、负前进 0、侧偏 ≤0.75 m） |
| Phase 2D 最佳（活 2421 维） | `runs/finetune/arm2a_2421live_400u/checkpoints/261214T092057-pid61165-59332e/checkpoint_399`（4/8，右膝 18.86°、最伸直 0.735 s、敏感性 8.6–13.3 %） |
| 资源 | 峰值显存 6520–7075 MiB（全部 < 7.5 GiB），单进程；128 k 预算 wall 4:36，1.23 M 预算 22:41–43:55 |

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

# ---- Phase 2C（选项 A：观测 2418 -> 2421）----
bash patches/apply_root_xy_yaw_feedback.sh          # 应用（--reverse 反向；幂等）
PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/expand_ckpt_obs.py \
  --src artifacts/checkpoints/checkpoint_12500 --out_dir runs/finetune/ckpt_12500_obs2421
PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/obs2421_gate0.py   # Gate 0，必须全 True
# 训练（RESUME 指向扩维 checkpoint；EXTRA_ARGS 见 reports/hemiparetic_adaptation_log.md 2C.3）
PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/phase2b_weight_delta.py \
  artifacts/checkpoints/checkpoint_12500 <ckpt>     # 新增 3 行权重的 rms 与占比
PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/obs2421_sensitivity.py --checkpoint <ckpt>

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

## 6. Phase 2C（选项 A 已执行）：局部航向系 3 维闭环反馈 —— **未通过，但定位到一个新的、更硬的阻塞**

观测从 2418 扩到 **2421**（末 3 维 `dx_local, dy_local, dyaw`，投影到角色当前 yaw-only 航向系），
Actor+Critic 首层与 `RunningMeanStd` 同步扩维（新列零初始化，新维 `var=[0.0625,0.0625,0.1225]`）。
改动为可逆补丁 `patches/0002-obs-local-root-xy-yaw-feedback.patch` + `apply_root_xy_yaw_feedback.sh`。

**Gate 0（0 步自检，全通过）**：开关关闭 → 120 步回放与打补丁前采集**逐位相同**（`max|Δ|=0.0`，2418 维）；
扩维 checkpoint 未训练 → 与冻结 checkpoint **逐位相同**（qpos/qvel/ctrl/act/reward 全部 `max|Δ|=0.0`），
而新增 3 维逐帧非零；`+0.1 m` 根位移投影后模长 0.1、正交、与 ψ=1.331 rad 一致，`yaw+0.1` → `dyaw=0.1`。

**训练**（seed 0，600 updates，32×64，constant LR 3e-5，温和奖励/终止 0.6）：峰值显存 **7075 MiB**、33:48。

| 检查点 | 走完 | 走完平均前进 | 走完侧偏 | 走完航向 | 右膝承重期活动 | 最伸直时刻 |
|---|---|---|---|---|---|---|
| 冻结 | 2/8 | 2.16 m | 0.32–0.57 m | 46–67° | 19.14° | 0.78 s |
| **@200** | **5/8** | 1.63 m | **0.27–0.41 m** | **37–61°** | 21.03° | 0.78 s |
| @400 | 3/8 | 1.68 m | 0.33–1.19 m | 62–105° | — | — |
| @600 | 0/8（出现后退出走） | — | — | 137–180° | — | — |

- **唯一实质改善是侧偏/航向**：走完回合侧偏 ≤0.41 m（冻结 0.57，Arm 3 @600 为 1.33–1.70），
  机制量也转向健康方向（第一左支撑期横向质心速度 −3…−10 cm/s 且出现反向，冻结为 +19…+30 的那几个种子；
  `addlong_l` 激活 0.113 → 0.252）。
- **但这个改善不是新反馈带来的**：实测策略对新增 3 维的动作敏感性只有旧维中位数的 **0.45 %**
  （`scripts/obs2421_sensitivity.py`），首层新增 3 行的 rms 仅为原有行的 **0.5 %**
  （`scripts/phase2b_weight_delta.py`）。零初始化通道要从 0 长到 ~3.5e-2 约需 200 倍，
  600 次更新只走了 0.5 %。**"新增观测未被利用"，不是"被利用但仍拉不住"。**
- 右膝跟踪没有改善（21.03°，目标 15–18°；最伸直 0.78 s），@400 起再次出现在奖励下"转头倒退"的崩坏。

按预设 情况 3 止损：**不再加预算、不调奖励、不跑 SEED=1**。

### 由此得到的下一步（三选一，需你决策；本轮未执行）

1. **让新通道"不必从零长出"**：把新增 3 列初始化成与其他输入行同分布（缩放 1e-2），
   或扩维后先做只训首层的预热 —— 数学上这是唯一能让 3 维反馈在 ~1 M transitions 内被用起来的改法。
   判据：`dy_local` 敏感性达到旧维中位数的 ≥10 %，且 @200 的完成率 ≥6/8。
2. **先把"倒退"从奖励/终止里排除**（航向与参考夹角硬终止），再延长预算；这是 @400/@600 崩坏的直接原因，
   与观测无关（Arm 3 在 2418 维也照样崩）。
3. **回到参考层**：`BWA6_knee80` 承重期右膝幅度只有 13.69°、最伸直 0.51 s，患者是 16.6°/0.47 s，
   策略层再努力也追不到患者时序。

## 7. 决策请求（已由选项 A 取代，保留备查）

- **选项 A（推荐）**：观测追加 2 维"交叉偏移反馈"（`root x,y` 相对参考当前帧的水平差），
  2418 → 2420，首层 kernel 补两列零初始化，其余权重逐位不动（初始行为与冻结策略完全一致）。
  判据：600 次更新后 ≥6/8 走完、侧偏 ≤0.9 m、航向 ≤68°（BWA6 基线水平）。
- **选项 B**：不碰观测，只把 `residual_gate_init` −2.0 → 0.0（残差权限 12 % → 50 %），
  其余同 Arm 3 @600。若仍 <6/8，则"不改观测无法解决"成立，回到选项 A。代价约 30 min。

## 8. Phase 2D（本轮）：G2 口径修正 + 2418 维止崩 + 2421 维活通道 —— **均未过 6/8，止损**

### 8.1 口径修正（本轮起生效）

- **G2 从 `≥1.9 m` 改为 `≥1.50 m`**：`Stroke50/TVC03/BWA6_knee80` 参考自身净位移只有
  **1.769 m**（0.2621 m/s × 6.75 s），旧门槛比参考还长。`scripts/phase2b_gate.py` 已更新。
- **G3 按 BWA6 包络校准**：走完回合最大侧偏 `≤0.80 m`、最大航向 `≤68°`（BWA6 基线自身 0.21–0.74 m、
  28–68°）。原先的"航向 <30°"连已验收的 BWA6 都过不了，已作废；`v/v_ref` 只作参考指标。
- Phase 2C 的 `@0–@600` 曲线补全：**4/8 → 5/8 → 4/8 → 3/8 → 0/8**（@100/200/300/400/600），
  退化拐点在 **update 300**（首次出现负前进与 81° 航向）。

### 8.2 Arm 1A（2418 维 + 温和奖励 + 防倒退终止 + 余弦退火）

`TH_ORI` 的定义已核实为 **SO(3) 测地距离**（`2·arccos(|q_sim·q_ref|)`，弧度）。用已存档轨迹实测：
已验收 BWA6 8/8 回合最大 16.3–41.6°，`knee80` 上所有走完回合 30.3–41.6°，所有跌倒瞬间 54.0–79.1°
→ 取 **TH_ORI = 0.8727 rad = 50°**（比走完回合最坏值高 8.4°，比跌倒瞬间低 ≥4°）。

结果：**2/8 → 2/8 → 3/8 → 3/8**（@100/200/300/400）。
- **止崩成功**：不再出现掉头（负前进 0、航向 ≤74°；Phase 2C @400 为 105°、@600 有 4 个负前进）。
- **但峰值也被压低**（5/8 → 3/8）。责任归属可由 LR 曲线反推：cosine 在 update 100 处仍为 base 的
  **93 %**、update 200 处 76 %，而 @100 已完成率是 2/8 vs Phase 2C 的 4/8 → 差异基本只能来自
  **TH_ORI 终止**（50° 在合法回合里也会触发，等于掐死了大步幅/大躯干摆动的探索）。

### 8.3 Arm 2A（2421 维"活通道"：Stage 2.1 + 2.2 合并实现）

- PPOJax **不支持按叶节点/参数组的优化器或梯度掩码**（`build_optimizer` 只有全局
  `adamw|muon` + 单一 LR），严格做"只训 3 列 + Adam"必须改 `runner.py::_update_step`。
  改用等价目标、零框架改动的做法：**新增 3 行小而非零初值**（rms 3.5e-3 = 典型行的 10%）。
- **Gate 2.1（训练前敏感性）**：三维合计 **10.4 %–13.0 %** 于旧维中位（零初始化时为 0.45 %）→ 通过。
- 训练 400 updates（沿用 Phase 2C 配置，唯一变量 = 初始化）：**2/8 → 2/8 → 3/8 → 4/8**。
- **训练后敏感性仍为 8.6 %–13.3 %**：通道确实是活的，没有退回 0.45 %。
- 右膝：承重期 **18.86°**（冻结 19.14°，Phase 2C 21.03°，目标 15–18°）、最伸直 **0.735 s**（冻结 0.78）。
- 机制：走完的 4 个种子横向质心速度 **−6.0…−8.3 cm/s**（出现反向），跌倒的 3 个仍 **+21.7…+29.4**；
  `addlong_l` 均值 **0.237**（冻结 0.113）。

### 8.4 统一门槛表

| 臂 | 走完 | G1 ≥6/8 | G2 ≥1.50 m | G3 包络 | G4 奖励 |
|---|---|---|---|---|---|
| Phase 2C `@200`（零初始化 2421） | **5/8** | ✗ | ✓ | ✓ | ✓ |
| Phase 2C `@600` | 0/8 | ✗ | ✗ | ✗ | ✗ |
| Arm 1A 最佳 `@400`（2418） | 3/8 | ✗ | ✓ | ✗ | ✓ |
| Arm 2A 最佳 `@400`（活 2421） | 4/8 | ✗ | ✓ | ✗ | ✓ |

**没有任何臂达到 G1。** 三个种子（**1、3、6**）在**每一个**臂里都跌倒，且集中在 2.0–2.3 s 的
第一次支撑转换；该现象对奖励权重、终止阈值、训练预算、观测闭环（死/活通道）**均不敏感**。

### 8.5 下一步（本轮不执行）

1. **瓶颈已不在策略侧训练旋钮**：奖励、终止、预算、观测闭环（活/死）四类单因子改动都没能让
   seeds 1/3/6 走完第一次支撑转换。要突破，需要改的是**这条参考本身是否动力学可行**
   （`BWA6_knee80` 的承重期右膝只有 13.69°、最伸直 0.51 s，与患者 16.6°/0.47 s 的时序不同），
   或**动作空间/肌力**层面（例如患侧 F0 课程），而不是继续在 PPO 上试参数。
2. **但注意口径**：策略实测右膝 18.86–21.03° 已**超过**患者 16.6°（过冲），所以"参考幅度太小"
   只解释时序偏差（0.74–0.78 s vs 0.47 s），不解释过冲；这两件事要分开写。
3. 若要把本轮工作写进毕设，最有价值的**正面结果**是：温和奖励 + 短微调能把侧偏从 0.57 m 压到
   0.27–0.41 m、把 `addlong_l` 从 0.113 提到 0.24、把第一支撑期横向质心速度从 +20…+30 cm/s 转成
   −6…−8 cm/s（即机制方向正确），但完成率天花板停在 5/8。

---

## 9. Phase A/B/C2（2026-12-14 晚）：F0 参数修正、32 种子真实通过率、多患者遗忘与残差 RL

### 9.1 Phase A 三条硬结论

1. **`F0` 一直缩错了参数。** 力探针（`scripts/check_f0_groups.py`，2 姿态 × 3 激活）显示：
   `gainprm[:, 2]` 缩 0.7 → 主动力正好 ×0.700、被动力不动；`gainprm[:, 0]`（旧代码改的）只让主动力变
   0.9889。已改为 `gainprm[:, 2]`（+ `scale_passive` 控制 `biasprm[:, 2]`）并通过 gate
   （目标比 [0.700000, 0.700000]，非目标偏差 0、被动位移 0）。
   **重测旧减力结论**（冻结策略、左下肢 40 肌、20 种子、10 s）：α=1.0 **18/20**、α=0.85 **19/20**、
   α=0.70 **4/20**（旧错误参数版是 0/20）。→ **0.85 是无痛档，0.70 是断崖档**。
2. **策略高度依赖采样噪声；且此前所有"完成率"都是选择偏差。**
   β 扫描（`--noise_scale`）：β=0 时三个策略都是 **0/8**（8 个种子变成同一条 1.69 s 必倒轨迹，
   第一支撑期横向质心速度 +43.7 cm/s）；β=1 时 2C@200 为 5/8。
   在 **32 个从未参与选型的种子（100..131）** 上：`Phase 2C @200` = **8/32 = 25.0 %**
   （Wilson [13.3, 42.1]），`Arm 2A @400` = **4/32 = 12.5 %**（[5.0, 28.1]）。
   → 之前报告的 5/8、4/8 不可用于对外结论。
3. **右膝时序误差分解**：|节奏项| 0.06–0.11 s vs **|伸膝过程项| 0.44–0.47 s**。
   策略不是"步子在时间轴上对偏"，而是**着地后伸膝太慢**。

### 9.2 Phase B：多患者混合（2418 维，2 训练 + 1 留出）

| 臂 | TVC03_knee80 | TVC33 | TVC39（留出） |
|---|---|---|---|
| E1 @400（均匀） | **0/8** | 7/8 | 3/8 |
| E1 SEED=1 @400 | 0/8 | 7/8 | 1/8 |
| E2 @400（自适应采样） | 0/8 | 7/8 | 2/8 |
| 单病例 `Phase 2C @200`（对照） | **5/8** | — | — |

→ **灾难性遗忘**（TVC03 5/8 → 0/8，两个训练种子一致）；**Gate B 路由 2**：
放弃全网减力课程，转 C2。为跑 E2 新增 `patches/0003`（adaptive sampling 的 `top_k` 在 2 轨迹下崩溃）。
口径固化在 `configs/eval_hemiparetic.json`。

### 9.3 Phase C2：动作级残差 RL（骨架 + 恒等 Gate + 小规模训练）

- 冻结基础策略 + 256×128 残差头（19 维可解释特征，末层零初始化，β=0.10，独立 Adam）。
- **恒等 Gate 通过**：零残差下 120 步回放与基础策略逐位一致（所有 `max|Δ|` = 0.0）。
- 60 次 CPU PPO 更新（30 k transitions，α∈{1.0,0.85,0.7}）：到达 clip_end **3/8**（基础 2/8）——
  链路打通但**规模远不足以判断方法优劣**。

### 9.4 下一步（唯一建议）

把 C2 残差头放到 MJX 上跑 200–400 updates（≈15 min GPU），在 **seeds 100..131** 上对比
"基础 25 %"与"残差 + α∈[0.7,1]"，再决定是否进入 C3 拐杖接口。C1（全网 F0 课程）按路由 2 跳过。

### 9.5 Phase C2 · Step 1：4 个 Bug 修复与 Gate（已完成，未训练）

| Bug | 修复 | 验证 |
|---|---|---|
| 触地特征硬编码 1.0/1.0 | 4 个足底 touch sensor → $F_{z,L},F_{z,R}$ → $w_L,w_R$（悬空 5 N 阈值置 0） | `w_L` 均值 0.614 / `w_R` 0.386，43 次主导足交替，min 0 max 1 |
| 无 Critic、`values=0.0` | 独立 Critic MLP（256×128，零初始化）+ clipped value loss（vf 0.5）+ terminated/truncated 分离的 GAE + RunningNorm 特征归一化 | `ppo_step` 单测：ratio 1.0000、双头反传、无 NaN |
| rollout/eval 残差映射不一致 | 唯一 `residual_mean = β·tanh(mlp)`、`apply_residual = clip(u_b+clip(δ,±β),-1,1)`；无界空间精确高斯 log-prob；日志记 `delta_clip_frac` | 恒等 Gate：零残差 120 步 `max|Δ| = 0.0`（五项全 0） |
| 探索 std 0.35 过大 | `std_init = 0.04`，训练期夹在 `[0.01, 0.15]`；新增 `--base_noise_scale`（训练默认 0.0） | 烟雾 2 updates：`delta_rms` 0.0403、`clip_frac` 0.013、`approx_kl` 0.0146 |

Gate 汇总：`reports/phaseC2/identity_and_contact_check.json`（三项全 PASS）。
下一步（未执行）：Step 2 MJX 并行采样 + 20-update 烟雾 → 正式 300 updates；Step 3 在 seeds 100..131 上对
`TVC03_knee80 / TVC33 / TVC39(留出) / CMU α=0.70` 做 Gate C2 判定。

### 9.6 Phase C2 · Step 2/3：MJX 并行训练与 32 未见种子 Gate（未通过）

| 项 | 结果 |
|---|---|
| Step 1 五项审计补修 | absorbing/done 分离 GAE、RunningNorm 加固（跳过有界维 + std 下限 1e-2 + clip ±10）、正则改罚 μ、KL 早停 0.03 + epoch 索引 perm、`com_body` 按 `"pelvis"` 查询、`eval_residual` 重写为 `eval_walk` 驱动 |
| Step 1 三 Gate 复跑 | 恒等 `max|Δ| = 0.0`（120 步）✓；触地 `w_L` 0.614 / `w_R` 0.386，43 次交替 ✓；`ppo_step` ratio 1.0000 ✓ |
| MJX 前置门 | 特征一致性（17 维 8.9e-8 / 载荷 2 维 1.7e-4）、单步 1.8e-4；α=0.70 主动力比 **0.700000**（MJX 内实测）✓ |
| MJX 吞吐/显存 | 24 env × 64 步 × 300 updates，4.2 s/update（总 1271 s），**峰值显存 7024 MiB**（6.86 GiB < 7.5 GiB） |
| 训练健康度 | `approx_kl` 0.0002–0.045（早停限 0.03 后稳定）、`explained_var` → **0.93**、`reward_mean` 0.70–0.90、无 NaN/OOM |
| 残差幅值 | `delta_rms` 全程 0.0400（= std），`||μ||_rms ≈ 0.005`，`w3` rms **0.0042** → 残差几乎恒等 |

32 未见种子（`seeds 100..131`，8 s / 800 步）+ CMU α=0.70（seeds 0..19，10 s）：

| 条件 | 冻结基线 | 残差 u300 | 判据 |
|---|---|---|---|
| `knee80` β=1 | 7/32 (21.9 %) | **7/32 (21.9 %)** [11.0, 38.8] | ≥16/32 ✗ |
| `knee80` β=0 | 0/32 | **0/32** | ≥12/32 ✗ |
| `TVC33` β=1 | 32/32 (100 %) | **32/32 (100 %)** | ≥75 % ✓ |
| `TVC39`（留出） | 6/32 (18.8 %) | 7/32 (21.9 %) | 记录 |
| CMU α=0.70 | 4/20 (20.0 %) | **4/20 (20.0 %)** | ≥10/20 ✗ |

**Gate C2：未通过**（且残差臂与冻结臂在跌倒时刻 2.06 vs 2.05 s、第一左支撑横向速度 −0.451 vs −0.447 m/s、
`w_L` 0.647 vs 0.649 上完全无法区分）。

**根因**：动作饱和。冻结策略 `|a_mean|` 均值 1.84 / std 1.23，控制被截断到 ±1，评估中 70 % 维度停在 ±1；
加性残差 `clip(u_base + clip(δ,±0.1))` 对这些维度恒等，354 维梯度被大量无效维稀释，`w3` 300 updates 只到 0.004。
**止损**：按任务书不继续堆步数、不进入 Phase C3（拐杖）；下一步必须换结构（乘性门控 / 未截断前的 μ 空间 / β_res 0.15）。

### 9.7 Phase C2 Residual v2（10 分钟快测）→ 红灯止损

三项结构修改（`scripts/` 内）：① 残差只作用于**双下肢 80 个肌肉**（`active_actuators`，其余 274 维严格 0，随
checkpoint 存 `active_actuators`）；② `apply_residual` 改为**先 clip 基座再加残差**
（`clip(clip(u,±1)+clip(δ,±β),±1)`），`β_res=0.50`、`std_init=0.15`、`STD ∈ [0.02,0.35]`；
③ Step 1 两 Gate 复跑全绿（恒等 `max|Δ|=0.0`/120 步、`ppo_step` ratio 1.0000）。

100-update MJX 快测（`base_noise_scale=0.0`、lr 3e-4 退火、kl_stop 0.05）：**465.7 s**、**峰值显存 6960 MiB**、
`explained_var→0.795`、`delta_clip_frac 0.1 %`；**`||μ||_rms` 0 → 0.0213**（v1 跑 300 updates 才让 `w3` 到 0.0042，
v2 的 `w3` rms 0.0072）→ 死区确实解开。

快检（8 未见种子，仅放行判断）：

| 条件 | 冻结（同种子） | Residual v2 | 绿灯线 |
|---|---|---|---|
| `knee80` β=0 (100–107) | 0/8，1.68 s | **0/8，1.70 s** | 中位 ≥3.5 s ✗ |
| `knee80` β=1 (100–107) | 1/8，2.12 s | **1/8** | ≥4/8 ✗ |
| CMU α=0.70 (0–7) | 2/8，3.94 s | **3/8** | ≥4/8 ✗ |
| `||μ||_rms` | — | 0.0213 | ≥0.03 ✗ |

**判定：红灯 → 立即止损**，不扩 300 updates，不启动 32 种子全量评估；按计划转 **Phase C3（拐杖机器人）**。
诊断见 `reports/phaseC2_v2/`（`verdict_quick.json`、`quick_eval_summary.json`、`diagnostics_*.json`、
`train_curve_fast100.csv`、`gate_*.json`）。
