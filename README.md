# myogait

这个仓库记录 MyoFullBody 人体模型的行走回放、肌力干预和验收实验。毕业设计最终要比较拐杖机器人在健侧与患侧辅助时的效果，并观察这种差异是否随患侧上肢恢复程度发生改变。这里先把无拐杖时的正常肌力行走和单侧减力反应做实，供后续辅助实验使用。

目前使用 [MuscleMimic](https://github.com/amathislab/musclemimic) 的 `mm-10m-2` 预训练策略与 MyoFullBody 肌肉骨骼模型。策略读取当前状态和运动参考，输出肌肉控制量；MuJoCo 计算肌肉、接触与人体运动。每个回合只在开始时重置一次，之后不周期性覆盖根节点位置。参考轨迹仍是运动模仿任务的目标，实验结果会受参考的速度、长度和朝向影响。

参考运动有两个来源：公开数据集（CMU / KIT）的 AMASS 轨迹，以及从真实患者 C3D 重定向来的轨迹（StrokePiG）。后者用于回答"患者动作能不能进这个平台"，前者用于在没有患者数据干扰时做肌力和辅助的对照。

## 目前做到哪里

| 实验 | 固定条件 | 结果 |
| --- | --- | --- |
| 连续正常肌力行走 | CMU 136 拼接参考；官方 checkpoint；20 个随机种子 | 10 s 和 20 s 均为 **20/20 走满、无跌倒**；20 s 全部未通过预设直线判据，中位最大侧偏 0.831 m |
| 患侧上肢单独减力 | CMU 120 单段参考；左臂 32 条肌肉的 \(F_0\) 乘 0.7；策略冻结 | 10 s **14/20 走满**（P 报告口径）；随强度扫描，侧向运动与足滑等指标有变化 |
| 患侧下肢单独减力 | 同一 CMU 120 参考；左腿 40 条肌肉的 \(F_0\) 乘 0.7；策略冻结 | **20/20 在约 3.1 s 跌倒** |
| 完整肌力持杖行走基线 | CMU 136 参考；F0 全为 1.0；拐杖机器人接入同一 MuJoCo 场景；3 个配对种子；对称几何变体 | 无拐杖 / 随行不握持 / 左手 / 右手 **5 s 与 10 s 各 12/12 走满**；握点闭合偏差 +0.18 / −1.35 mm，全程 \|Δz\| ≤ 5.2 mm；握持使速度下降 8 %（左）/ 2 %（右），左握侧偏 1.25 m、右握 0.19 m |
| 患者数据接入（短试次） | StrokePiG `Sub01/TVC03/BWA6`（患侧左）；C3D → SMPL-H 拟合 → GMR 重定向 → 朝向/起点规范化；官方 checkpoint 冻结、F0 全 1.0、无拐杖；3 个种子 | 患侧膝屈的时间结构在重定向后保留（周期形状相关 0.92，左右 ROM 比 3.64 vs 3.05）；回放 3/3 走完 6.75 s 参考片段（`clip_end`，无跌倒），速度 0.31–0.39 m/s、侧偏 0.12–0.30 m；但与参考膝角的 RMSE 22°，每周期伸到 0°，走的是策略自己的直腿步态 |
| 患者数据接入（长试次） | StrokePiG `Sub28/TVC33/BWA 04`（患侧左，单条 20.37 s 直线步行）；同上协议；3 个种子 | 回放 **3/3 走满 20.30 s**（`clip_end`，无跌倒），速度 0.255–0.288 m/s、侧偏 0.17–0.66 m、骨盆最低 0.87 m、躯干倾角 ≤ 35°；但该试次 20 s 内检出 15 个步态事件，相位对齐不稳，层 ② 保真度无法判定 |
| 患侧/健侧肌肉输出（100 % 肌力） | 官方 checkpoint 冻结、两侧 F0 = 1.0、无拐杖；健康对称参考作对照；三条偏瘫参考（si 0.24 / 0.55 / 0.93）× 3 种子；6 s 窗口 | 患侧下肢出力只比健侧小 **1–5 %**（10–33 N）；扣掉健康对照自带的 −2.1 % 后，偏瘫参考的额外不对称仅 +0.9 / −1.3 / −2.8 个百分点。上肢 −5 % 与参考无关。原因是模型实际走出的步态仍接近对称（膝 ROM 不对称 +0.578 → +0.173） |
| 患者步态微调（复现左右腿差异） | `TVC03/BWA6`；官方 `checkpoint_12500` 续训 100 update、64 envs；F0 全 1.0；**无“患侧少出力”奖励**；冻结版与微调版同种子同起始帧 | 官方 lr 4e-4 **1/3 完成**（2 例跌倒）；lr 5e-5 **3/3 走完**、前进速度 0.31→0.42 m/s，但左右膝差**分辨不出改善**（23.8° vs 25.0°，种子间 SD 1.8–6.8°）。早先"36.4°→41.6° 明显变差"与"步频快 3 倍"两条均因接触判据切碎支撑期而作废，见参考逐层审计一节 |
| 参考逐层审计与步态事件核对 | `TVC03/BWA6` + 同人静态标定；三层用同一"关节位置膝夹角"度量；事件用足速/标记点高度/测力台三源交叉核对 | 左右 ROM 比 2.22→2.07→2.19、支撑期相位调制 −3.4→−3.1→−2.2，**参考保留了患者的不对称结构**，此前"翻了号"的结论已撤回；变形在回放层（ROM 比 1.82、与参考相关 0.76/0.30、步周期 0.6 s vs 1.75 s）。测力台两次着板 656/660 N 落在左足支撑期内。**患侧标签证据自相矛盾，待临床确认** |
| 逐步距离与姿态对照 | 冻结 seed0/seed1、微调 seed0；接触力定事件；左足前移按**逐帧**竖直力分成承重/低空/摆动三类 | 三段都比参考走得远（2.32–2.96 m 对 1.92 m）。左足前移 **73 % 发生在卸载期间**（低空蹦步 47 %，离地 8–30 mm、力 0 N），**承重滑移仅 27 %**；右足滑移 7 %、92 % 位移在摆动期；右膝误差在**承重期伸膝**（参考 38–47° vs 回放 −1…14°），摆动时机仅差 ≤0.13 s |
| 重定向链路逐段审计 | TVC03/BWA6；同一"关节位置夹角"在 C3D/拟合/参考三段各算一次；低阻尼对照重跑一次 GMR | 膝振幅 62.1→42.9→27.2°（左）、28.0→12.5°（右），而踝的路径 100→153 mm 被保留：**IK 在匹配脚的位置、牺牲膝角**；② 拟合同时把左髋 49.9° 降到 30.6°。`damping` 0.5→0.05 仅 +1.5 %（排除）；纯幅值校准上限 左 RMSE 19.3→10.1°（相关 0.93）、右 10.9→7.6°（相关 0.46） |
| 重定向修复：三次尝试 | ①GMR 后膝角幅值校准（0/50/100 %）②拟合 stage2_iters 80→300 ③换 retargeting_method=smpl；均冻结策略、3 种子 | ①左膝跟踪 0.64→0.85 但回放左足抬升 53→83 mm、侧偏 0.13→0.32 m；②形状不变振幅略降；③右膝形状相关变成 −0.21。**关键修正：左膝本已接近患者（回放 55–59° vs 58.8°），真正矛盾是右膝过屈（参考 8.9°、回放 39–42°、患者 19.3°），属策略跟踪问题** |
| 只换参考的配对回放（旧参考 vs 修好的参考） | `TVC03/BWA6` 与 `BWA6_knee80`（膝 ROM 8.90→17.61°）；官方 `checkpoint_12500` 冻结；种子 0–7、stochastic、8 s/800 步；同一批患者支撑窗口 + 回放自身接触两种口径 | **保真度上去、平衡没了**。走完的两个配对种子里承重期膝变化 23.29→19.14°（患者 16.6，距离 6.68→2.54°），但最伸直 0.766→0.782 s 没改善（患者 0.47）；完成率 **8/8→2/8**，6 个回合约 2 s 侧向跌倒，侧偏 1.52–1.62 s 就越过 0.35 m。**安慰剂对照**（只换上肢、膝回基线）8/8 走完 → 归因于膝。确定性模式下基线也倒（2.86 s），说明裕度本来就薄 |
| 右膝逐层定位（患者 / SMPL-H / GMR / 回放） | `TVC03/BWA6`；四层放到**同一批患者支撑期窗口**；只比与零位无关的量；足底高度另用碰撞几何核查 | **损失在 GMR 逆运动学**。承重期内膝变化 患者 **16.6°** → SMPL-H **14.2°（86 %）** → GMR **5.2°（31 %）** → 回放 22.1°；最伸直时刻 0.47 → 0.50 → **0.79** s。**撤回**上一版"参考右脚不落地"：那是 site 点比足底几何高 29–43 mm 造成的假象，几何量下右脚贴地（中位 0 mm）、整段只需固定 +4.6 mm 抬升。据此 σ=10→25 未启动，下一步改 GMR 的膝相对屈伸约束 |
| 右膝跟踪奖励单因素 A/B（**改动已撤回**） | `TVC03/BWA6`；官方 `checkpoint_12500` 续训 100 update、64 envs、lr 5e-5、seed 0；`MimicReward` 单关节 gate，σ=10°，A: λ=0 / B: λ=0.15；8 个配对种子 | **未通过，已撤回**。右膝 RMSE 8 种子共同有效时段 26.40→26.36°（**−0.14 %**，目标 −20 %），主比较种子 0–2 +2.6 %；完成率 8/8→7/8（seed 6 于 3.00 s 跌倒）；承重期最小屈角 1.06°→1.12°，"伸得过直"无改善。λ=0 与改动前逐位相同；原因算清了：右膝对整条奖励的有效权重仅 ~0.09 %，且 gate 64 % 的帧贴着下限、退化成常数倍 |
| 在修好的参考上短微调 | `TVC03/BWA6_knee80`（膝 ROM 17.61°）；官方 `checkpoint_12500` 续训 100 update、64 envs×20 步、lr 5e-5、minibatch 8、训练 seed 0、官方模仿奖励、无附加项；评估 stochastic 种子 0–7、8 s/800 步，与冻结组配对 | **两项都没达成**。完成率 **2/8 → 2/8**（还是种子 0、5，跌倒仍聚在 1.86–2.26 s；门槛 ≥6/8）；完成回合承重期膝变化 **19.14° → 23.20°**（患者 16.6°，目标 15–18°，更远）；时序按预定判据 **0.313 → 0.323 s** 无改善。第 50 次的 RMSE 已与第 100 次相同（21.34 vs 21.35），后 50 次没有新信号。补充：微调后的种子 0 是带着 98.5° 朝向误差、2.52 m 横向偏离"走完"的，官方奖励总和反而 531→425 |
| 足底滑移诊断（冻结 vs knee80 微调） | `TVC03/BWA6_knee80`；同一批回放；每个 10 ms 控制步按其记录的 `ctrl` 在 MuJoCo 里重放到 **2 ms 物理子步**；接触点速度取材料点 `J_p q̇` 的切平面投影，按法向力加权；种子 0–7 | **脚没有更滑，是身体在侧移**。共同存活窗累计滑移逐种子比值中位：右脚 **1.02**（5/8 上升）、左脚 **1.04**（4/8）；六个跌倒种子里右脚 16.9 → 16.1 cm、滑速 15.4 → 14.1 cm/s。支撑脚原地转动（|Δ航向| 32.5° → 34.2°）、落脚相对骨盆的位置（−0.265 → −0.269 m）都没变。唯一变多的是**走完的两例**（seed 0 右脚 23.1 → 43.9 cm），并伴随承重段数 12 → 35、单段 0.34 → 0.11 s，46% 的滑移来自 >50 cm/s 的着地冲击。顺序也不支持滑移先行：6/8 种子累计滑移差从未超过 5 cm，跌倒照旧发生在 1.86–2.26 s。**结论：不做防滑奖励**，下一步先量参考是否要求了模型做不到的侧向负重转移 |
| 同一种子成功/跌倒的换步对照 | `BWA6`（8/8 走完）vs `BWA6_knee80`（2/8）配同一冻结策略；2 ms 接触力重建；种子 1,2,3,4,6,7 配对，0,5 作对照；落地=5 N 上穿（前 80 ms 低于 5 N），卸载=25 ms 平滑后 <20 N，固定 0.15 s 窗口 | **差异在落地之前，不在接力。** 落地瞬间足相对质心：前后 −0.096 → **−0.187 m**（"落在质心后方"62 % → **91 %**）、外侧 +0.114 → **+0.256 m**（8/8），且 0–0.8 s 两组几乎相同、0.8–1.7 s 才拉开。**否定"新脚没接住"**：旧脚卸载瞬间新脚已承担 820 / 906 N，0.15 s 内最小总支撑力 561 / 587 N；旧脚早于新脚到 300 N 只有 1/62 vs 7/63 次。代价是交接更急（双支撑 0.23 → 0.09 s、50 ms 新脚占比 0.13 → 0.40）。质心相对承重足的漂移率无差别（+0.22 / +0.14 m/s）。走完的 seed 0、5 方向相同但更小（+0.003 / +0.061 m）→ 落点差异是参考带来的系统性改变，单靠它解释不了跌倒。按预设规则下一轮优先处理摆动脚落点 |
| 脚的位置 vs 质心的位置（先偏的是谁） | 同一冻结策略、同一参考 `BWA6_knee80`；种子 1,2,3,4,6,7 配对（旧参考走完/新参考跌倒），0,5 对照；每步对齐自己的着地、窗口 −200…+150 ms；只统计**真实摆动步**（离地 ≥90 ms 且抬升 ≥20 mm）；轴用参考初始朝向；误差按 `ref_step` 索引参考几何 | **先偏的是身体。** 两条参考的右脚轨迹最大差 **11.1 mm**、质心 17.9 mm（改膝保脚，与设计一致）；回放里「脚相对身体」的横向偏移两组都 ≤3.5 cm（`knee80` 着地时仅 −1.6 cm），而 `knee80` 的**质心在着地前 100 ms 已偏 +3.2 cm、着地时 +7.5 cm、+150 ms 到 +15.8 cm**，`BWA6` 全程 ±1.5 cm。**计数更正**：上一条的 62/63 是接触事件，真实摆动步为 20/27。→ 撤回"优先做摆动脚落点"，下一轮查上一支撑步的推进与侧向平衡 |

20 s 的“不跌倒”和“沿直线保持在阈值内”分别统计。当前 0.35 m 侧偏上限是本仓库预设的工程验收线，尚未用临床数据确定。上表的连续行走与减力实验采用不同参考，数值不能作为同一组配对比较。减力后尚未训练适应策略；跌倒结果反映冻结正常策略受到损伤参数扰动后的反应，不能直接称为偏瘫步态。

逐种子原始表与运行时产物保存在本地 `runs/`（不入库，命令见各报告）；写好的报告与图在 `reports/`。验收参数与指标定义见 [`configs/eval_walk.json`](configs/eval_walk.json)。

## 代码和数据

| 路径 | 用途 |
| --- | --- |
| `scripts/_env_builder.py` | 加载上游 checkpoint、建立 MuJoCo 环境，按解剖分组缩放肌力 |
| `scripts/eval_walk.py` | 单回合、单次 reset 回放；记录结束原因、速度、侧偏、足滑及肌肉/状态量 |
| `scripts/check_f0_groups.py` | 检查肌肉分组和 \(F_0\) 缩放对象 |
| `scripts/run_f0_ablation.sh` | 顺序运行上肢、下肢和旧语义减力对照 |
| `scripts/train_straight_bounded.sh` | 8 GB 显存配置的训练试验入口；仓库目前采用的主要结果来自官方 checkpoint |
| `crutch_robot.xml` | 拐杖机器人模型：全向底盘（X/Y slide + yaw hinge，仅阻尼）、1.00 m 支撑杆、Ø64 mm 球形把手（球心即握点，z = 1.30 m）、两条软 connect 握持约束、力/力矩与底盘位姿传感器 |
| `env_step_snippet.py` | 底盘随行控制、辅助模式切换、握点对齐、力传感与最小验收；`python env_step_snippet.py` 可跑自检 |
| `scripts/crutch_env.py` | 把 `crutch_robot.xml` 挂进人体 MuJoCo 场景（`mount` / `layout` / `reach`），并保证策略观测与动作维度不变 |
| `scripts/run_crutch_baseline.py` | 完整肌力持杖基线：标定握点、四组条件（无拐杖 / 随行不握持 / 左握 / 右握）、逐种子指标与三组并排视频 |
| `scripts/patient_gait_reference.py` | 患者 Excel 步态周期表与原始 C3D 对齐，判定患侧并核对 `SubNN ↔ TVCnn` 编号 |
| `scripts/import_patient_c3d.py` | C3D → SMPL-H 拟合 → GMR 重定向 → 规范化为朝向 0、起点在原点的参考，并写入 `eval_walk.py` 读的 AMASS 缓存 |
| `scripts/patient_three_layer.py` | 把 ① 原始 C3D、② 重定向参考、③ 实际回放分开统计，判断偏离最先出现在哪一层 |
| `scripts/analyze_side_force.py` | 按解剖分组统计患侧/健侧的肌肉力与激活，输出不对称指数、逐条肌肉表，以及参考/实际的运动学不对称对照 |
| `scripts/calibrate_reference.py` | 重定向后逐关节幅值/偏置校准，把参考关节角映射到患者同类角度量；支持强度插值 |
| `scripts/retarget_stage_audit.py` | 同一"关节位置夹角"在 C3D / SMPL 拟合 / MyoFullBody 参考三段各算一次，给出幅值损失定位与纯幅值校准上限 |
| `scripts/left_foot_slip_split.py` | 用逐帧原始竖直力把每周期前移分成承重滑移/低空蹦步/正常摆动，并报告各类的高度与力 |
| `scripts/step_alignment.py` | 逐步对照：落脚点间距、承重滑移、骨盆前移，以及右膝承重/摆动相位的参考-回放差 |
| `scripts/render_left_foot_side.py` | 固定机位侧视渲染左足最长承重区间，逐帧叠加 heel/toe x 与竖直力 |
| `scripts/playback_contact_audit.py` | 用回放记录的接触力核对足着地事件（对比速度阈值判据）并检查参考是否按真实时间播放 |
| `scripts/reference_layer_audit.py` | 把 C3D 标记 / SMPL-H 拟合 / MyoFullBody 参考 / 回放四层用同一个"关节位置膝夹角"度量，核对步态事件并输出与零点无关的不对称指标 |
| `scripts/render_layer_compare.py` | 同一时间戳并排渲染 C3D、SMPL-H 拟合、MyoFullBody 参考三视图 |
| `scripts/_smpl_fk.py` | 纯 numpy 的 SMPL-H 前向运动学，用来把拟合结果还原成关节位置 |
| `scripts/knee_phase_alignment.py` | 用真实足着地事件把患者/参考/回放膝角切成支撑期与摆动期，判断不对称发生在哪一段 |
| `scripts/train_patient_finetune.sh` | 从官方 checkpoint 续训患者参考的入口；单卡 64 envs、可调 lr，含残差网与 GMR 缓存配置；`EXTRA_ARGS` 可追加任意 Hydra 覆盖项（唯一的通用出口，主流程不再内建实验性开关） |
| `scripts/right_knee_samewindow.py` | 把患者 / SMPL-H / GMR / 回放放到同一批患者支撑期窗口上，量承重期内膝变化与"着地后到最伸直的时间"，定位损失发生在哪一层 |
| `scripts/publish_reference_variant.py` | 把 C3D 缓存里的重定向变体规范化后发布到 AMASS 缓存的新 key，附 provenance（源/输出 sha256、朝向、原点）；拒绝覆盖没有 provenance 的既有文件 |
| `scripts/verify_reference_loading.py` | 按内容证明评估入口加载的是哪条参考：把环境里的 `traj.data.qpos` 与磁盘候选逐元素比对，打印路径、sha256、帧数、右膝 ROM |
| `scripts/analyze_reference_fix.py` | 配对回放分析：患者窗口与自身接触两种承重期口径、完成率与跌倒时刻、按参考朝向拆分的侧向/前向偏离起点 |
| `scripts/make_placebo_reference.py` | 生成安慰剂参考（基线姿态 + 只借新参考的上肢关节），用于判断 IK 的附带改动是否是跌倒原因 |
| `scripts/retarget_knee_relative.py` | 在 GMR 的 mink IK 任务表里追加一个只作用于 `knee_angle_r` 的 `PostureTask`，目标为"相对着地时的屈伸变化"，写出新的缓存名，不改现有参考 |
| `scripts/compare_reference_variants.py` | 把重定向变体与基线放到同一套判据上打分：承重期膝变化、最伸直时刻、脚贴地比例、穿地、趾端位移、左膝 |
| `scripts/reference_foot_clearance.py` | 用 `mj_geomDistance` 量足底碰撞几何到地面的最小距离；从已知支撑帧估计整段固定竖直偏移并验证"只改根高度不动膝角" |
| `scripts/right_knee_stance_layers.py` | 把患者 C3D / GMR 参考 / 冻结回放按各自的右足着地事件对齐，比较承重期内的膝角变化；输出原始角与去均值两版图、ROM 与"最伸直的时刻"表，并量出各层脚是否真的落地 |
| `scripts/gate_selfcheck.py` | 训练前验证：λ=0 与改动前逐位一致、可控输入的 factor 表、奖励记账自洽、离线作用到已有回放并标出扣分最大帧（**需先打补丁**，否则脚本会直接报错退出） |
| `scripts/analyze_right_knee_ab.py` | A/B 逐种子指标（同时间戳同关节 RMSE、承重/摆动分期、ROM、代偿项）与汇总 CSV/JSON |
| `scripts/plot_right_knee_ab.py` | 主图（参考/A/B 同一时间轴 + A/B 右足竖直力）与全种子补充图 |
| `scripts/render_right_knee_ab_video.py` | 参考 / A / B 三画面同机位同速并排视频，逐帧显示时间、右膝角与承重状态 |
| `scripts/analyze_knee80_finetune.py` | 冻结组与微调组的配对分析：两个承重期膝角口径、完成率与跌倒时刻、只比双方共同覆盖的窗口、趋势行与对照图 |
| `scripts/render_knee80_finetune_video.py` | 参考 / 冻结 / 微调三栏同机位同物理时钟视频，逐帧叠时间、右膝角、支撑状态，结束后标注结束原因 |
| `scripts/render_hd.py` | 用已存 `qpos` 在更大缓冲上重渲高清视频（不是放大原片）；预设复现原有相机与叠加层 |
| `scripts/foot_slip_diagnostic.py` | 把已存回放按记录的 `ctrl` 重放到 2 ms 物理子步，逐子步算力加权切向滑速、承重区间、落脚位置与航向；带静止/已知平移/已知转动/有限差分/安静承重五项自检 |
| `scripts/analyze_foot_slip.py` | 冻结对微调的配对分析：共同窗累计滑移、分窗、航向与落点、冲击/滑行/蠕动分解、两臂分离时刻，并出 seed 0/1 同步曲线 |
| `scripts/render_foot_slip_video.py` | 冻结/微调双栏固定机位视频，逐帧显示时间、承重脚与承重脚滑速，保留真实跌倒 |
| `scripts/analyze_foot_vs_com.py` | 把"脚相对身体"的路径与质心拆开：真实摆动步筛选、按 `ref_step` 索引参考几何、逐次偏移起点（2/3/5 cm）、集合曲线与两条参考的连续轨迹对照 |
| `scripts/analyze_step_transfer.py` | 同一种子两条参考的换步对照：真实落地/卸载事件、固定 0.15 s 窗口的载荷与总支撑力、质心相对承重足的位置与漂移、落点前后/外侧分量；出逐落地表、逐种子表与三量对齐图 |
| `patches/0001-mimic-reward-single-joint-gate.patch` | `MimicReward` 单关节跟踪 gate 的补丁（`external/` 不入库），配 `patches/apply_mimic_gate.sh` 幂等应用/回退 |

拐杖机器人可以通过 `scripts/crutch_env.py` 接入人体场景：拐杖以 `crutch/` 前缀挂到人体 spec 下，删除演示假手并按真实手部重建两条软连接，人体与拐杖共用同一 `MjModel` / `MjData`（合并后 `nq/nv/nu = 92/91/356`，人体仍在 `qpos[0:89]` / `ctrl[0:354]`）。观测与动作维度保持不变，同一参考帧下与纯人体模型的观测和策略动作逐元素相同。握持用 `connect`（球铰），只传力不传力矩。

`crutch_robot.xml` 自身的演示把手在 1.30 m（离地 0.05 + 底盘 0.25 + 杆 1.00），而基线按参考姿态的手高重算杆长（见下节），不沿用这个演示值。`CrutchInterface.validate()` 会报出当前模型的手柄高度与相对手部参考高度之差。

患者数据的接入方式和公开数据集不同：上游把 C3D 拟合与重定向的结果写进 `~/.musclemimic/caches/C3D/`，而 `scripts/eval_walk.py` 通过 `amass_dataset_conf` 从 `~/.musclemimic/caches/AMASS/` 读参考。`scripts/import_patient_c3d.py` 负责把前者规范化后写进后者，所以 `--motion_path Stroke50/TVC03/BWA6` 和 `--motion_path KIT/314/...` 在评估脚本看来是同一种输入。详细步骤与实测结果见下面的"患者数据接入"一节。

上游代码、checkpoint、重定向后的 `.npz`、患者 C3D/Excel 与原始回放日志均未随仓库提交。20 s 实验使用的 CMU 136 连续参考由五段同一受试者的运动拼接而成（28.37 s）；接缝做过姿态插值，尚需检查接缝附近动力学。构建该参考的数据处理脚本已从当前分支移除，可在历史提交 `bc8a8fe` 查阅。若本地没有相应 `.npz`，下面的 20 s 命令无法直接运行。

## 运行环境

记录实验时使用 Python 3.11.15、MuJoCo 3.4.0、`musclemimic_models==1.0.5`、MuscleMimic 源码提交 `47b653db2bce25de834360d2ee6b2dd88142bd78`，以及 Hugging Face 上 `amathislab/mm-10m-2` 的 update 12500 checkpoint。模型版本需要固定：本地对照中 1.0.6 的左膝约束行为与 1.0.5 不同。完整版本和哈希见 [`configs/eval_walk.json`](configs/eval_walk.json)。

在仓库根目录准备 `external/MuscleMimic`、Python 环境 `.venv`、`artifacts/checkpoints/checkpoint_12500` 和重定向后的参考运动；上游仓库与模型包按上述版本检出。评估依赖可按现有上游环境安装，然后以 `python -c 'import jax, mujoco, omegaconf, musclemimic_models'` 检查。模型包安装时固定 1.0.5；不要让依赖解析自动升级到 1.0.6。参考文件位于 `~/.musclemimic/caches/AMASS/MyoFullBody/gmr/`，其路径由 `--motion_path` 指定。

若从空目录开始，先准备上游源码和评估环境（以下命令在 `myogait` 根目录执行）：

```bash
mkdir -p external
git clone https://github.com/amathislab/MuscleMimic.git external/MuscleMimic
git -C external/MuscleMimic checkout 47b653db2bce25de834360d2ee6b2dd88142bd78
git clone https://github.com/amathislab/musclemimic_models.git external/musclemimic_models
git -C external/musclemimic_models checkout v1.0.5
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python \
  numpy==2.2.6 "scipy>=1.14.0" mujoco==3.4.0 mujoco-mjx==3.4.0 \
  warp-lang==1.10.0 jax==0.7.2 jaxlib==0.7.2 flax==0.12.0 \
  "optax>=0.2.4" orbax-checkpoint==0.11.37 distrax==0.1.7 \
  hydra-core pyyaml "ml-collections>=1.1.0" opencv-python gitpython \
  "lxml>=6.0.0" tqdm huggingface_hub "imageio>=2.37.0" \
  "imageio-ffmpeg>=0.6.0" "glfw>=2.9.0" "seaborn>=0.13.2" \
  metrx "wandb>=0.19.10" "viser>=1.0.10" "trimesh>=4.0.0" "Pillow>=10.0.0"
uv pip install --python .venv/bin/python --no-deps ./external/musclemimic_models
```

官方 checkpoint 从 Hugging Face 的 `amathislab/mm-10m-2` 下载到 `artifacts/checkpoints/mm-10m-2`，随后建立指向该目录的绝对路径符号链接：

```bash
mkdir -p artifacts/checkpoints
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("amathislab/mm-10m-2", local_dir="artifacts/checkpoints/mm-10m-2")
PY
ln -sfn "$PWD/artifacts/checkpoints/mm-10m-2" artifacts/checkpoints/checkpoint_12500
```

需要 Hugging Face 镜像的机器可在下载前设置 `HF_ENDPOINT`。上述 checkpoint 和数据文件都需要自行取得；仓库不提供重定向参考的下载链接。

```bash
export PYTHONPATH="$PWD/external/MuscleMimic:$PWD/scripts"

# 已备好 CMU 136 的重定向参考时，回放正常肌力 20 s
.venv/bin/python scripts/eval_walk.py \
  --checkpoint artifacts/checkpoints/checkpoint_12500 \
  --motion_path CMU/136/cmu136_stitched_20s_v2_h000_rot000 \
  --mode stochastic --seeds $(seq 0 19) --protocol 20s \
  --out_dir runs/normal_20s

# 已备好 CMU 120 参考时，只调整左上肢肌力
.venv/bin/python scripts/eval_walk.py \
  --checkpoint artifacts/checkpoints/checkpoint_12500 \
  --motion_path CMU/120/cmu120_19_straight_h000 --start_step 53 \
  --mode stochastic --seeds $(seq 0 19) --protocol 10s \
  --f0_left_upper 0.7 --out_dir runs/upper_070
```

结果写在 `runs/<实验名>/stochastic/` 的逐种子文件与 `summary.csv`。`time_limit_success` 表示回合走到指定时长；`success` 还要求满足预设速度、侧偏、倾角等判据。两个字段应分别报告。

`--f0_left_upper` 和 `--f0_left_lower` 分别对应 32 条左臂和 40 条左腿肌肉。旧参数 `--f0_left` 根据 `_l` 后缀选择 145 条左躯干和左腿肌肉，**不包含左臂**；新实验建议使用分区参数。缩放的是最大等长肌力 \(F_0\)，实际肌肉力还取决于激活和力长等状态，\(F_0\) 比例也不能直接换算为临床肌力等级。

## 持杖行走基线

四组条件共用 CMU 136 参考、官方 `checkpoint_12500`（stochastic，冻结）与配对的种子 0/1/2，
所有肌群 \(F_0\) = 1.0，不训练。

**握持点**：官方 `left_hand_mimic` / `right_hand_mimic` 落在 `lunate`（腕骨），不是掌心。
所以 `scripts/crutch_env.py` 在第三掌骨 `thirdmc_l/r`（腕骨的刚性子刚体）上新增掌心 site
`hand_grip_l/r`，约束用 **site-to-site connect** 直接连 `crutch/grip_point`（球心）与掌心 site，
不再重算任何锚点。约束、标定、距离检查与渲染都用同一个点。

**杆长**：由闭合瞬间的掌心高度决定，\(L = z_{palm} - 0.30\ \mathrm{m}\)（0.30 = 离地 0.05 + 底盘 0.25），
并且是用真实回放协议测的——从 `start_step` reset、走 30 个控制步、再读掌心 site，
不是读起始帧、也不是整段平均。

两个几何变体：

| 变体 | start_step / 起握帧 | 掌心高 L / R | 杆长 | 侧向目标 L / R | 闭合前 Δz |
| --- | --- | --- | --- | --- | --- |
| `paired` | 0 / 0.30 s | 0.8062 / 0.8411 m | 0.5236 m | +0.201 / −0.368 m | −17.4 / +17.5 mm |
| `symmetric` | 220 / 2.50 s | 0.8450 / 0.8438 m | 0.5444 m | +0.287 / −0.272 m | **+0.18 / −1.35 mm** |

`symmetric` 的起始帧在 0–3.0 s 内以 0.2 s 步长逐帧实测选出（比较闭合时刻的两手高度差与侧向镜像误差）。

**协议**：所有条件先走 30 步（0.30 s）不记录的热身，再记录固定 500 / 1000 步；`duration_s` 由记录窗口
步数给出。走满与"走满且握持全程有效"分开统计。

| 变体 | 条件 | 5 s 走满+有效 | 10 s 走满+有效 | 10 s 速度 m/s | 最大侧偏 m | 倾角 ° | 闭合前 Δz mm | 启动峰值 N | 持续 \|Fz\| N |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| symmetric | A 无拐杖 | 3/3 | 3/3 | 0.803 | 0.22 | 31.9 | — | — | — |
| symmetric | B 随行不握持 | 3/3 | 3/3 | 0.803 | 0.22 | 31.9 | — | 0 | 0 |
| symmetric | C 左手（患侧） | 3/3 | 3/3 | 0.740 | 1.25 | 31.8 | −5.5 | 322 | 95 |
| symmetric | D 右手（健侧） | 3/3 | 3/3 | 0.787 | **0.19** | 32.5 | −4.4 | 282 | 73 |
| paired | C 左手 | 3/3 | 3/3 | 0.835 | 0.66 | 32.0 | −14.5 | 340 | 109 |
| paired | D 右手 | 2/3 | **1/3** | 0.377 | 1.38 | 44.7 | +14.2 | 217 | 95 |

读法：

- **几何问题已解决**：对称变体闭合前 Δz 为 +0.18 / −1.35 mm，整段 10 s 的 \|Δz\| 均值 −0.15 mm、
  p05/p95 = −3.5/+3.6 mm、最大 5.2 mm，约束始终把掌心按在球心上，不再出现"手和球分开"；
- `paired` 变体按设计追随参考自身的不对称姿态（两侧掌心差 3.5 cm），用一根公共杆必然一侧 −17 mm、
  另一侧 +17 mm，右手因此丢掉 2 个 10 s 回合——这是几何后果，不能当侧别结论；
- **对称变体下左右都 3/3 走满**，差别只在侧向漂移（C 1.25 m vs D 0.19 m）。上一版报告的
  "左手更好"是握点错位造成的假象，方向已经翻转；
- **残余偏差来自逐种子差异**：公共杆只按 seed 0 标定，seed 1/2 起握时刻差 4–12 mm，闭合时吸收一次
  冲量，启动峰值从 188 N 升到 508 N。要去掉得按种子单独标定，或给约束加软启动；
- 底盘没有竖直自由度、球高锁死，手臂摆动高于球时被向下拉，Fz 在 ±300 N 周期变号，这是模型选择的
  结果而非数值问题。

逐回合数据在本地 `runs/crutch_baseline/results_all.csv`；带三色握点标记的侧视闭合检查在
`reports/video/crutch_closure_seed0.mp4`（视频不进仓库，需要时本地重跑），Δz/Fz 曲线在
[`reports/figures/closure_traces_seed0.png`](reports/figures/closure_traces_seed0.png)；
三格并排与分镜在 `runs/crutch_baseline/`（未提交）。

仓库里只提交 `reports/*.md` 和 `reports/figures/` 中的报告与图；`runs/`、`reports/video/`
以及各类逐种子 JSON/CSV 原始输出都是本地运行产物，不进仓库（需要时按报告里的命令重跑）。

```bash
export PYTHONPATH="$PWD/external/MuscleMimic:$PWD/scripts"

# 标定（真实回放协议 + 网格选帧 + 公共杆长）
.venv/bin/python scripts/run_crutch_baseline.py --mode calibrate --seconds 10

# 两个变体 × 五条件 × 三配对种子
for sec in 5 10; do
  for v in paired symmetric; do
    for c in A B_left B_right C D; do
      .venv/bin/python scripts/run_crutch_baseline.py --mode run --condition $c \
        --seeds 0 1 2 --seconds $sec --variant $v
    done
  done
done

# 带握点标记的侧视闭合检查
.venv/bin/python scripts/run_crutch_baseline.py --mode run --condition C --seeds 0 \
  --seconds 10 --variant symmetric --video --markers --camera side \
  --out_dir runs/crutch_closure --calib runs/crutch_baseline/calibration.json

# 无拐杖 / 左握 / 右握并排
for c in A C D; do
  .venv/bin/python scripts/run_crutch_baseline.py --mode run --condition $c \
    --seeds 0 --seconds 10 --variant symmetric --video
done
.venv/bin/python scripts/run_crutch_baseline.py --mode compose --seeds 0 --compose_dir 10s_symmetric
```

`--mode compose` 默认从 `--out_dir` 下**最新**的、同时含 A/C/D 三个视频的子目录取材；显式给
`--compose_dir`（如上面的 `10s_symmetric`）更稳妥。这里曾有个缺陷：早先按目录名排序取最后一个，
于是 `5s_symmetric` 会排在 `10s_symmetric` 之后，把旧的 5 s 视频拼进去——已改为按修改时间取最新。

`--camera overview` 的机位已收紧到 2.9 m（原 4.4 m），这样双脚、持杖手和底盘能同时看清；`overview`
只影响取景，不影响物理与指标。注意左右持杖用同一机位时，远离镜头那一侧的握持会被躯干挡住——
要核对握点是否真的贴球，用 `--markers` 加 `--camera side`。

## 患者数据接入（StrokePiG）

把 StrokePiG 的临床 C3D 接成策略能跟踪的参考，先解决"患者动作能不能进这个平台"，不涉及减力、拐杖或训练。
第一轮只导入**一位患者的一条无辅助行走试次**，完整肌力、冻结官方 checkpoint、无拐杖。

数据放在已被 `artifacts/` 忽略规则覆盖的目录：

| 项 | 路径 |
| --- | --- |
| Excel（0–100 % 步态周期归一化，`ReadMe` + `Sub01..Sub50`） | `artifacts/datasets/stroke50/excel/` |
| C3D（50 个 `TVCnn` 文件夹，`BWA*.c3d` 为动态行走，`cal` 为静态标定） | `artifacts/datasets/stroke50/c3d/50_StrokePiG/` |
| SMPL-H 授权模型（`SMPLH_{NEUTRAL,MALE,FEMALE}.pkl` 必须直接在目录下） | `~/.musclemimic/smpl` |

`SubNN ↔ TVCnn` 的对应由 `SubjectChar.xlsx` 的列序（`TVC03..TVC60` 按文件夹名排序）给出，`Sub01` 对应 `TVC03`；
对 `TVC03/BWA6` 用 C3D 膝角曲线与 Excel `Pside`/`Nside` 交叉核对，左膝与 `Pside` 相关 0.948、与 `Nside` 0.332，
因此该试次患侧为**左**。`--screen` 对 47 名可评分受试者做了同一核对：分离度中位数 0.165，只有 10 名
超过 0.5，TVC03 排第 7（0.616）——可用，但不唯一也不最好。选人之前先跑这一步。

```bash
uv venv .venv-gmr --python 3.11
uv pip install --python .venv-gmr/bin/python ezc3d openpyxl pandas \
  general_motion_retargeting smplx torch joblib   # 上游 C3D 拟合 + GMR 重定向依赖

# 0) 先排序：哪名患者的标记质量能把患侧/健侧分开（步态周期切分后求相关）
.venv-gmr/bin/python scripts/patient_gait_reference.py \
  --screen artifacts/datasets/stroke50/c3d/50_StrokePiG \
  --screen-csv runs/patient_import/screening.csv

# 1) Excel 对照 + 患侧判定（输出 C3D 单周期曲线与相关系数）
.venv-gmr/bin/python scripts/patient_gait_reference.py --subject 1 \
  --trial artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/BWA6.c3d \
  --out runs/patient_import/TVC03_BWA6_gait_cycle.npz

# 2) C3D → SMPL-H 拟合 → GMR 重定向 → 规范化为朝向 0、起点在原点的参考
.venv-gmr/bin/python scripts/import_patient_c3d.py \
  --c3d artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/BWA6.c3d \
  --key Stroke50/TVC03/BWA6

# 3) 冻结策略回放（每个种子一次独立 rollout）；窗口取 8 s 略长于片段 6.75 s，
#    这样终止原因会是 clip_end 而不是被窗口截断
export PYTHONPATH="$PWD/external/MuscleMimic:$PWD/scripts"
.venv/bin/python scripts/eval_walk.py --checkpoint artifacts/checkpoints/checkpoint_12500 \
  --motion_path Stroke50/TVC03/BWA6 --start_step 0 --mode stochastic --seeds 0 1 2 \
  --seconds 8.0 --horizon 800 --video \
  --out_dir runs/patient_import/Stroke50/TVC03/BWA6

# 4) 三层一致性（① 原始 C3D、② 重定向参考、③ 实际回放）
.venv-gmr/bin/python scripts/patient_three_layer.py \
  --gait_cycle runs/patient_import/TVC03_BWA6_gait_cycle.npz --key Stroke50/TVC03/BWA6 \
  --eval_npz runs/patient_import/Stroke50/TVC03/BWA6/stochastic/stochastic_seed0.npz \
  --out runs/patient_import/Stroke50/TVC03/BWA6/three_layer.png
```

**参考必须规范化。** 原始重定向结果带着受试者自己的实验室朝向与绝对起点（`TVC03/BWA6` 为 +178.7°、朝 −x 走，
起点 `(1.09, 0.32)`），而本仓库 CMU/KIT 参考都是 `*_h000_rot000`。`import_patient_c3d.py` 默认把参考作为
刚体绕 z 轴转到前进方向 +x、并把第 0 帧平移回原点（关节角与速度不变）；`--no-canonicalize` 只做软链接，
`--link-only` 跳过拟合重做这一步。

> **这一处写错过一次，值得记下来。** 早期版本在写回四元数时用了 `quat = qpos[:, 3:7]` 这个**切片视图**，
> 逐列写 `qpos[:, 3]`、`qpos[:, 4]`… 会污染后面还要读的 `qpos[:, 4:7]`，于是根节点的**平移**被转了 178.7°、
> **朝向**只转了一部分：参考变成"面朝 −x 却朝 +x 走、双腿横向交叉"（左脚落在右脚右侧 0.19 m；
> 原始 C3D 是左脚在左 0.27 m）。没有横向平衡控制器的肌骨模型只能按被动倒立摆的速率侧倒，
> 3 个种子在 1.47–1.58 s 全部倒地，而且换参考高度、换节奏都在同一时刻倒。改成整块 copy 再一次性写回后，
> 同一条参考 3/3 走完 6.75 s。**排查时先量横向几何（左右脚相对位置、朝向与前进方向的夹角），
> 不要先怀疑策略。**

结果（`Stroke50/TVC03/BWA6`，6.82 s 原始片段 → 676 帧参考，3 个种子，跑到参考结束）：

| 层 | 患侧（左）膝屈 | 健侧（右）膝屈 | 左右 ROM 比 | 与上一层的形状相关 |
| --- | --- | --- | --- | --- |
| ①a C3D 导出通道 | 3.5–62.3°，ROM 58.8° | −4.7–14.6°，ROM 19.3° | 3.05 | 与 Excel 患侧 0.948 |
| ①b 原始标记点几何 | 21–62°，ROM 41° | 39–46°，ROM 7° | 5.9 | — |
| ② MyoFullBody 参考 | 27.7–60.1°，ROM 32.4° | 38.2–47.1°，ROM 8.9° | 3.64 | 平均步态周期 **0.917** |
| ③ 冻结策略回放 | −0.9–55.2°，ROM 56.1° | — | — | **+0.77**，RMSE 22° |

三个种子都在 `ref_end = 675/676`（即参考最后一步）处因参考片段结束而终止（`clip_end`），全程无跌倒、无数值异常、无隐式 reset：

| seed | 结束原因 | 时长 s | 前进速度 m/s | 最大侧偏 m | 骨盆/躯干倾角 ° | 最小骨盆高 m |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | clip_end | 6.75 | 0.365 | 0.117 | 13.0 / 32.1 | 0.891 |
| 1 | clip_end | 6.75 | 0.311 | 0.295 | 16.2 / 34.4 | 0.890 |
| 2 | clip_end | 6.75 | 0.393 | 0.126 | 13.3 / 32.4 | 0.890 |

参考本身只有 0.262 m/s，策略的 0.31–0.39 m/s 已经跟得上，且比参考略快，所以沿前进方向的交叉误差
0.22–0.56 m 会让 `max_lateral_le_0.35` 在 seed 0/2 上为 False——那是"跑得比参考快"，不是侧向失衡。
三个种子里只有 seed 1 同时满足 `clip_completed_without_failure`。第三层的读法：膝角相关 +0.77（节律跟上了），
但每周期伸到 0°、比参考多 24° 伸展，6.7 s 内 4 次屈伸 vs 参考 2 次——**走的是策略自己的直腿步态，不是患者的屈膝步态**。

**层 ① 本身有两套不一致的口径**：同一份 C3D 的导出通道给出膝屈最小值 3.5°，原始标记点几何（`LTHI-LKNE-LANK`）
给出 21°；健侧分歧更大（−4.7° vs 39°）。因此"② 有多少偏置"没有唯一答案——对导出通道是 +24°/+43°，
对原始标记几何只有约 +7°。可以确定的是：患侧膝屈的**时间结构**在 ①→② 保留了（周期形状相关 0.92，
左右 ROM 比 3.64 vs 3.05）；③ 保持了节律（相关 0.77）但把伸展幅度放大到 0°（直腿），
偏离出在**姿态幅度**而不是相位。`scripts/patient_three_layer.py` 把三层分开输出，
避免把"重定向偏置"和"策略无法适应"混成一件事；判定 ② 是否失真还差一步逐帧标记点残差，本轮没做。

### 想让回放走得更久

**回放时长的上限就是参考片段本身的长度。** 策略不会跑得比参考更长，参考耗完就是 `clip_end`，
所以"走更久"只有"换更长的参考"一条正路。三条路线，实测如下：

| 路线 | 做法 | 本次结果 | 评价 |
| --- | --- | --- | --- |
| 换更长的单条试次 | 找单条 ≥10 s 的 BWA 试次重新导入 | TVC33/BWA 04：20.37 s → 回放 **20.30 s，3/3 无跌倒** | 无接缝，最干净 |
| 同一患者拼接多条 | 同一患者 2–3 条试次首尾相接 | 未做。TVC03 三条合计 21.31 s（6.82+6.67+7.82） | 有接缝，要按步态事件对齐并检查接缝附近动力学 |
| 循环同一片段 | 首尾相接重复播放 | 不做 | 按第一轮约定，循环不能算"连续行走" |

数据集里单条 ≥10 s 的试次共 **24 条**（分布在 12 名患者），但多数是慢速步行（骨盆中位速度 0.11–0.33 m/s），
而且不少试次某一侧足跟从不触发接触事件（说明标记或步态本身有问题）。`TVC33/BWA 04` 是其中单条最长、
双足都有正常触地（L 12 次、R 9 次）、患侧判定 `high` confidence 的一条，路径是沿 −x 的 4.35 m 直线。

长试次的回放（`Stroke50/TVC33/BWA04`，20.31 s → 2030 帧参考，3 个种子）：

| seed | 结束原因 | 时长 s | 前进速度 m/s | 最大侧偏 m | 骨盆/躯干倾角 ° | 最小骨盆高 m |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | clip_end | 20.30 | 0.280 | 0.587 | 11 / 33 | 0.867 |
| 1 | clip_end | 20.30 | 0.288 | 0.662 | 13 / 35 | 0.874 |
| 2 | clip_end | 20.30 | 0.255 | 0.169 | 12 / 33 | 0.866 |

**代价必须一起看：更长 ≠ 保真更好。** TVC33 的层 ② 用当前方法判定不了——它 20 s 内被检出 15 个步态事件
（TVC03 只有 3 个），事件密度使相位对齐不稳定，平均步态周期相关只有 −0.22，不足以说明重定向失真，
也不足以证明它保真。所以现在不能同时拿到"长"和"已验证保真"：

| 试次 | 参考时长 | 层 ② 保真度 | 回放 |
| --- | --- | --- | --- |
| TVC03/BWA6 | 6.76 s | 已验证：周期形状相关 0.92，左右 ROM 比 3.64 vs 3.05 | 6.75 s，3/3 无跌倒 |
| TVC33/BWA04 | 20.31 s | 未判定：事件密度过高，相关 −0.22 | 20.30 s，3/3 无跌倒 |

要同时满足，需要做同一患者的多条拼接（保留 TVC03 的已验证保真），或者把层 ② 的校验换成逐帧标记点残差
而不是平均步态周期——两者都还没做。

长试次的命令与短试次完全相同，只换试次名（片段 20.37 s，窗口取 20.5 s 让终止原因落在 `clip_end`）：

```bash
.venv-gmr/bin/python scripts/import_patient_c3d.py \
  --c3d "artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC33/BWA 04.c3d" \
  --key Stroke50/TVC33/BWA04

export PYTHONPATH="$PWD/external/MuscleMimic:$PWD/scripts"
.venv/bin/python scripts/eval_walk.py --checkpoint artifacts/checkpoints/checkpoint_12500 \
  --motion_path Stroke50/TVC33/BWA04 --start_step 0 --mode stochastic --seeds 0 1 2 \
  --seconds 20.5 --horizon 2050 --video \
  --out_dir runs/patient_import/Stroke50/TVC33/BWA04
```

`import_patient_c3d.py` 在写完参考后会跑一次 `verify_reference`：检查参考第 0 帧在原点、左脚确实在右脚左侧、
身体朝向与前进方向夹角 ≤ 60°。这三项正是之前那次四元数错误破坏的量——用旧代码跑同一条试次会报
`FAILED (check canonicalisation)`（左脚在左 0.0、朝向差 179.3°），修复后是 `ok`（1.0、10.1°）。

`runs/patient_import/` 下的逐种子 JSON/CSV、回放 `.mp4`、三层对照图均未提交。本仓库的 10 s / 0.6 m/s / 0.35 m
成功判据不适用于患者导入（该参考本身只有 0.262 m/s，片段也只有 6.76 s），逐种子应看"结束原因 + 时长 + 侧偏 +
倾角"，而不是 `success`。
本地缺 MoSh++ 的姿态先验与头标记相关文件（许可资产），Stage I 只能用弱 L2 姿态先验，屈膝偏置无法被先验抑制。
已做的单因子实验：`stage1_iters` 4 → 16 时四个退火阶段损失**逐位相同**（阶段 3/4 在第 1 次迭代即停，
Stage II 前 150 帧损失也逐位相同），所以形状求解不是迭代预算不足。SMPL 拟合本身（GMR 的输入）左右膝最小屈曲
就是 54°/45°，到 GMR 之后降到 27.7°/38.2°，即重定向并没有放大屈膝偏置。下一步按性别模板、MoSh++
姿态先验、非 JAX 求解器的顺序逐个试，判据是逐帧标记点残差，而不是单一关节角。

## 患侧/健侧肌肉输出对比（100 % 肌力）

> **前提待确认。** 本节所有"患侧/健侧"标签都来自 `paretic_side_from_c3d`，而
> [参考逐层审计](reports/reference_layer_audit.md) 发现该判定与运动学证据矛盾：站姿右膝屈 43°
> 且右膝 ROM 只有左侧的 45 %，同时左足存在拖趾。**在确认临床侧别之前，本节的不对称数值不应引用。**

问题：让两侧 F0 都等于 1.0 的模型去模仿偏瘫步态时，患侧肌肉出力与健侧差多少；换成更严重的参考又会怎样。
完整推导与表格见 [`reports/side_force_hemiparetic.md`](reports/side_force_hemiparetic.md)，图见
`reports/figures/side_force.png`，脚本 `scripts/analyze_side_force.py`。

```bash
export PYTHONPATH="$PWD/external/MuscleMimic:$PWD/scripts"

# 健康对称参考上的固有偏差（必须先有这条对照，否则"少 4 %"没有意义）
.venv/bin/python scripts/analyze_side_force.py   --eval_npz runs/R_20s_v2/stochastic/stochastic_seed{0,1,2,3,4}.npz   --motion_path CMU/136/cmu136_stitched_20s_v2_h000_rot000 --paretic left --seconds 6   --out runs/side_force/CONTROL_CMU136_summary.json

# 偏瘫参考（较轻 / 较重 / 最不对称），同一 6 s 窗口
.venv/bin/python scripts/analyze_side_force.py   --eval_npz runs/patient_import/Stroke50/TVC33/BWA04/stochastic/stochastic_seed{0,1,2}.npz   --motion_path Stroke50/TVC33/BWA04 --paretic left --seconds 6   --out runs/side_force/TVC33_BWA04.json
```

结果（`AI = (患侧−健侧)/(患侧+健侧)`，负值 = 患侧出力更小；6 s 窗口）：

| 条件 | 运动学不对称 si | 种子 | AI 下肢 | AI 上肢 | 患侧/健侧下肢力比 |
| --- | --- | --- | --- | --- | --- |
| CMU136 健康对照 | 0.00 | 5 | −0.021 ± 0.007 | −0.052 ± 0.002 | 0.960 |
| TVC33/BWA04（较轻） | 0.24 | 3 | −0.013 ± 0.006 | −0.051 ± 0.010 | 0.973 |
| TVC39/BWA03（较重） | 0.55 | 3 | −0.035 ± 0.005 | −0.049 ± 0.006 | 0.933 |
| TVC03/BWA6（最不对称） | 0.93 | 3 | −0.050 ± 0.011 | −0.044 ± 0.003 | 0.908 |

三条要点：

1. **患侧下肢出力只比健侧小 1–5 %**（绝对差 10–33 N）。扣掉健康对照本身的 −2.1 %，
   偏瘫参考带来的额外不对称只有 +0.9 / −1.3 / −2.8 个百分点（较轻 / 较重 / 最不对称）。
   随严重度单调增大，但 4 倍严重度只换来约 3 个百分点的变化。
2. **上肢的 −5 % 与参考无关**：四个条件都在 −0.044 ~ −0.052。模型 F0 左右完全相同（40 条腿肌 L/R = 1.0000），
   所以这是策略自身的左右不均，不是模型解剖差异。分析上肢体必须扣掉这个常数。
3. **原因不是"肌肉不肯出力"，而是模型根本没走出偏瘫步态**：参考的膝 ROM 不对称 +0.578 到实际只剩 +0.173；
   TVC39 的 −0.354 归零到 +0.011；TVC33 与 TVC39 的踝/髋不对称甚至变号。实际步态接近对称，
   肌肉出力自然接近对称。

两个必须知道的限制：

- **单条肌肉的力不可解释。** 在健康对称参考上，`semimem_l` 均值 735 N、`semimem_r` 只有 5.9 N
  （激活 0.375 vs 0.002），`bflh` 则左右相反。已确认肌肉 wrap sites 左右接对、F0 左右相同，
  所以这是策略在冗余协同肌之间的任意选择。只有"每侧合计"可解释。
- **越严重的参考越难模仿**：TVC39 跑 8 个种子只有 3 个撑过 6 s（其余在 1.65–2.81 s 倒地，
  且倒地时前进速度为负）；TVC03、TVC33 都是 3/3 走满。

严重度用运动学不对称指数 `si = |ROM患−ROM健| / (0.5(ROM患+ROM健))`，膝/踝/髋三项均值，不是临床量表。
`--screen` 还揭示一个硬约束：**不对称越小的受试者越无法从 C3D 确认患侧**
（`si < 0.2` 的受试者分离度全部 < 0.2），所以"很轻"的病例在这个数据集里拿不到可验证的样本。
本报告的"较轻"是**可验证范围内最轻**。

## 患者步态微调（第一目标：复现左右腿怎么动）

冻结策略不能复现偏瘫步态的不对称性，所以试了一次**短程、带对照的微调**：给策略一个患者参考，看它能不能
把左右腿的不对称学回来。结论是**不能**，而且瓶颈不在策略容量。[完整报告](reports/finetune_patient.md)

![微调对照](reports/figures/finetune_patient.png)

设定：`TVC03/BWA6`（膝不对称最明显的一例；侧别未定，见下），参考 `Stroke50/TVC03/BWA6`，从官方 `checkpoint_12500`
续训 100 个 update、64 envs、20 steps/env，肌群 F0 全部 1.0，**未加入任何"患侧少出力"奖励**。
因为官方 lr 直接破坏行走，学习率是唯一改动过的因子。

| 指标 | 患者（目标） | 重定向参考 | 冻结策略 | 微调 lr 5e-5 |
| --- | --- | --- | --- | --- |
| 3 种子完成 | — | — | 3/3 | **3/3**（官方 lr 是 1/3） |
| 支撑期 左−右膝角（接触力判） | **+12.55°** | — | +2.35 ± 1.77° | −1.72 ± 1.84° |
| 摆动期 左−右膝角（接触力判） | **+34.14°** | — | +20.54 ± 3.36° | +23.39 ± 6.80° |
| 与患者总偏差 | — | — | 23.8° | 25.0°（差 < 种子 SD） |
| 支撑期占比 左−右（接触力判） | +0.173 | +0.210 | +0.147 ± 0.021 | +0.177 ± 0.057 |
| 步态周期 左 / 右（接触力） | 1.76 / 1.76 s | 1.75 / 1.31 s | 1.62 / **1.72 s** | 3.11 / 1.57 s |

三点可直接引用的结论：

1. **患者的不对称主要在摆动期**（34.1° vs 支撑期 12.6°），支撑期也有但小得多。
2. **~~重定向把不对称弄丢并翻了号~~（已撤回）**。"患者 +12.55° / 参考 −10.08°"这两个数来自两个
   不同基准的量（Vicon 导出通道 vs 模型铰链角），静态标定显示两腿零点相差 37°，不能直接相减。
   换成统一的关节位置量重测后，参考保留了左右 ROM 比（2.22→2.07→2.19）和支撑期相位调制
   （−3.4→−3.1→−2.2），**变形出现在回放层**。详见
   [reports/reference_layer_audit.md](reports/reference_layer_audit.md)。
3. **策略从未跟踪参考的时间尺度**：参考周期 1.75 s，策略一直走 0.5–0.7 s，差约 3 倍。这个失配比不对称更基础。

因此第 3 步（按支撑期/摆动期比较肌群出力）的**前置条件未满足**，按要求没有执行：此时测出的
患侧出力差异无法区分"患者步态自然产生"和"微调把策略推向别的步态"。

困难病例 `TVC39/BWA03` 单独报告：8 个种子只有 3 个撑过 6 s，另外 5 个在 1.65–2.81 s 倒地，
**倒地前一步的水平速度是负的**（−0.88 至 −1.35 m/s）——不是某一步撑不住，而是开局就向后倒着走。
它适合作"什么参考会让冻结策略直接反向"的边界案例，不适合作步态微调目标。

复现：`bash scripts/train_patient_finetune.sh Stroke50/TVC03/BWA6`（`LR=5e-5 NENV=64 UPDATES=100`），
相位对齐用 `scripts/knee_phase_alignment.py`（需要 `ezc3d`，用 `.venv-gmr`）。

## 参考逐层审计：重定向其实是忠实的

上一节把微调失败归因于"参考把不对称翻了号"。这一轮按要求先验证参考本身和步态节奏，
**那个归因是错的，已撤回**。[完整报告](reports/reference_layer_audit.md)

![逐层审计](reports/figures/reference_layers.png)

原因：旧结论把三个不同基准的量放在一起比（Vicon `LKneeAngles` 导出通道、标记点夹角、
MyoFullBody `knee_angle_l`）。同一份 C3D 的静态标定试次里，同一个人站着不动时
**标记点夹角左膝 5.84°、右膝 43.10°**，而导出通道报 −5.38° / +13.47°——两腿零点差 37°。
换成统一的量（髋膝踝三点位置算的膝夹角，三层都这样算）后：

| 层 | 左 ROM | 右 ROM | **L/R 比** | **支撑期相位调制** |
| --- | --- | --- | --- | --- |
| ① 原始 C3D 标记 | 62.1° | 28.0° | **2.22** | **−3.4°** |
| ② SMPL-H 拟合 (FK) | 42.9° | 20.8° | **2.07** | **−3.1°** |
| ③ MyoFullBody 参考 | 27.2° | 12.5° | **2.19** | **−2.2°** |
| ④ 回放 冻结 | 54.3° | 29.8° | **1.82** | **−5.4°** |
| ④ 回放 微调 | 66.1° | 42.8° | **1.54** | **−7.7°** |

**①②③ 都保住了患者的不对称结构**（左右 ROM 比、随相位的形状），振幅整体衰减到约 45 %；
**变形发生在 ④ 回放**：策略走出的 knee ROM 是参考的两倍、L/R 比掉到 1.82，与参考的相关性
左 +0.76 / 右 **+0.30**。所以瓶颈是**策略没跟住参考**，不是参考本身。

节奏这一项也重测过（这是第二轮更正）：原先"策略快 3 倍"来自"足端速度 < 0.15 m/s"的接触判据，
而回放里足端在承载期间仍在转动，一个真实支撑期被切成几段。改用回放记录的**接触力**重数，
冻结策略右足周期 **1.72 s**（患者 1.76、参考 1.75），左足不规则（承载 1.2–6.1 s，拖行）；
微调版同样。**参考也确认按真实时间播放**：`ref_step` 对仿真时间的斜率恰为 **100.0 帧/秒**，
无停顿、无跳帧，播到片段末尾。真正的误差是**步幅**——策略前进速度是参考的 1.36 倍（微调 1.54 倍）。
逐次核对见 `runs/reference_audit/playback_contacts.{json,csv}` 与
[playback_contacts.png](reports/figures/playback_contacts.png)。

步态事件这次用三个独立来源核对过，并**修正了上一轮"这份 C3D 没有 GRF"的错误**：
运动学通道确实是整列 NaN，但 `ANALOG` 组里有 4 块真实测力台（1000 Hz）。台 1、台 2 的两次着板
（峰值 656 / 660 N ≈ 体重）与左足支撑期 `2.80–4.03`、`4.48–5.76 s` 几乎重合，是对事件集最强的校验。
左足趾尖全周期只离地 26.5 mm（拖行），右足 56.4 mm。

**侧别在本地无法确定，因此本仓库的结论统一写"左侧／右侧"。** 随数据集提供的
`SubjectChar.xlsx` 只有人体测量量（体重 66.9 kg，与测力台 656–660 N 吻合），
`MAT_normalizedData` 的 ReadMe 只说明 `Pside`/`Nside` 是按步幅分别平均的患侧／非患侧曲线，
**没有受累侧字段**；现有 `paretic_side_from_c3d` 只问"哪条更像 P 侧"，从不检验"哪条更像 N 侧"。

这条试次支持的中性描述：**左侧膝活动范围大（62.1° vs 28.0°）、左侧趾尖间隙小（26.5 mm vs 56.4 mm）、
左侧支撑时间长（1.23–1.41 s vs 0.87–1.04 s）、右侧站姿膝屈 43.1° 站不直**。
这些是两种不同形式的异常，不能据此判定临床患侧。**在拿到 `Sub01` 的原始侧别记录前，
所有"患侧 vs 健侧"数值（含 1–5 % 的肌肉力不对称）都不应引用。**

三视图同帧回放（C3D / SMPL-H / MyoFullBody）：`reports/video/TVC03_layers.mp4`，
静帧 `reports/figures/reference_layers_keyframes.png`。

### 重定向修复：三次尝试都没解决主要矛盾

按代价从低到高做了三次，每次只改一处，同一套验收（冻结策略、3 种子、6.76 s）。
[完整记录](reports/retarget_fix_attempts.md) · [图](reports/figures/calibration_step_a.png)

| 尝试 | 改动 | 结果 |
| --- | --- | --- |
| 1 | GMR 后把参考膝角改写成患者屈曲通道（三档强度） | 左膝跟踪 0.64→0.73→**0.85**，但回放左足抬升 53→**83 mm**、侧偏 0.13→0.32 m；右膝无改善 |
| 2 | 拟合 `stage2_iters` 80→300 | 形状不变、振幅略降，**否决** |
| 3 | 换 `retargeting_method=smpl`（关节角匹配） | 右膝形状变成**负相关**（−0.21），**否决** |

**三次下来最重要的结论是一个判断修正：左膝本来就不是主要矛盾。**

| | 回放左膝 ROM | 患者 58.8° | 回放右膝 ROM | 患者 19.3° | 回放左足抬升 | 患者 ≈36 mm |
| --- | --- | --- | --- | --- | --- | --- |
| 原始参考 | 55–59° | **接近** | 39–42° | **过屈 2 倍** | 50–56 mm | 接近 |

原始参考虽然只有患者 55 % 的膝振幅，冻结策略自己就走出了 55–59°，已经很接近患者。
**真正的矛盾是右膝过屈**：参考只要 8.9°，回放给 39–42°（4.5 倍过冲），是策略没跟住参考，
不是参考振幅。尝试 1 的 100 % 档把右膝推到 45–53°，方向反了。

同时把目标量统一到实验室自己的膝屈通道后，逐段保留率也变了：**② 拟合对右膝是 108 %（没丢），
两条腿的振幅都是丢在 ③ GMR**（左 0.75×、右 0.43×）。之前"拟合丢了右膝"是拿标记点几何量
（28.0°）当目标得出的，已更正。

下一步建议：**保持参考不动，先查右膝角在策略观测里的动态范围**（是否被归一化压平），
再决定改观测还是改奖励，不要继续在参考振幅上做文章。

### 重定向链路：哪一段该改

膝的振幅只剩患者的一半，而脚的路径反而被保留。逐段量化后定位到具体函数：

![链路三段](reports/figures/retarget_stages.png)

| 段 | 髋 左/右 | 膝 左/右 | 足端竖直幅度 左/右 |
| --- | --- | --- | --- |
| ① C3D 标记 | 49.9 / 16.4° | **62.1 / 28.0°** | 99.7 / 69.0 mm |
| ② SMPL-H 拟合 | 30.6 / 20.7° | 42.9 / 20.8° | 105.1 / 78.7 mm |
| ③ MyoFullBody 参考 | 31.1 / 17.2° | **27.2 / 12.5°** | 153.1 / 84.2 mm |

- **② 拟合**一步丢掉膝的 31 %/26 %，髋也掉（左 49.9→30.6）；右髋 16.4→20.7→17.2 基本保留。
- **③ GMR** 再丢 37 %/40 %，髋基本不变；**脚的位置却是被匹配的**（踝 100 mm → 153 mm）。
- 排除项：`damping` 0.5→0.05 重跑只让膝 +1.5 %（**不是阻尼**）；33 Hz 重采样对 1.75 s 周期最多削峰 1–2°。
- 形态：模型腿长 804 mm（股骨 404/胫骨 400）vs 患者 735 mm（354/377），thigh:shank 1.011 vs 0.94/0.965。
- 纯幅值校准的实测上限：左膝 RMSE **19.3°→10.1°**（形状相关 0.93，只是幅值问题）；
  右膝 **10.9°→7.6°**（相关只有 0.46，形状也已经错了）。

改法按代价排序：**A** 在 `canonicalize` 之后加逐关节幅值/偏置校准（左膝 RMSE ≤10.5°、踝幅度不降）；
**B** 补姿态先验/提高膝踝标记权重修右膝形状（振幅 ≥25°、相关 ≥0.8、左髋保持 ≥40°）；
**C** 必要时换 `retargeting_method=smpl`；**D** `offset_to_ground` 的硬编码地面偏移与 4 帧时序偏移。
细节与判据见 [reports/retargeting_audit.md](reports/retargeting_audit.md)。

### 逐步对照：距离花在哪里，右膝在哪丢

只做一个实验，把每一步的距离和姿态对上（事件用接触力判，同侧相邻着地为一个周期）。
[报告 §6](reports/reference_layer_audit.md) · [距离图](reports/figures/step_alignment.png) ·
[左足分解图](reports/figures/left_slip_split.png) · [侧视视频](reports/video/left_foot_side.mp4)

三段回放都比参考走得远（2.32–2.96 m 对 1.92 m）。把左足每帧的前向增量**按该帧原始竖直力**分类
（承重 >20 N / 卸载但离地 ≤3 cm / 卸载且离地 >3 cm），9 个周期的平均：

| | 承重滑移 | 卸载·低空(≤3 cm) | 卸载·摆动(>3 cm) |
| --- | --- | --- | --- |
| **左足** | **27.5 %**（占 82 % 的帧） | **46.8 %**（13 % 帧） | 23.5 %（4.5 % 帧） |
| 右足（对照） | 7.1 %（71 % 帧） | 53.9 %（16 % 帧） | 38.1 %（13 % 帧） |

三类的高度与力都核对过：承重帧离地中位 2.9 mm、力中位 670 N；"低空"帧离地 8–30 mm、力 0 N。
也就是说**脚已经离地，只是离得很低**。

- **大部分前移（73 %）发生在卸载期间**，其中低空蹦步最多（47 %）。每帧推进速率承重 0.33 vs 低空 3.55，
  **离地那一瞬快一个量级**。左足的真实形态是"小步蹦"：82 % 时间承重但几乎不位移，
  前移集中在 13 % 的离地 1–3 cm 瞬间，一个周期发生 7–12 次。
- **承重滑移存在但只占 27 %**（0.015–0.45 m/周期），集中在冻结 seed1 与微调版（22–26 %）。
- **右足更干净**：滑移仅 7 %，92 % 的位移发生在摆动期，问题只在落脚距离（步幅 0.51–0.86 m 对 0.45）。
- **右膝丢在承重期伸膝**：参考全程 38–47° 不屈伸，回放伸到 −1…14°，差 24–44°；
  摆动峰值偏低 6–26° 但**时机只差 ≤0.13 s**。

> 更正：上一版按"合并后的承重区间"算出"左足整体滑移 0.33–1.39 m"，那个区间里已包含力降到 0 N 的帧。
> 逐帧重分类后真正的承重滑移只有 27 %，主要机制是低空蹦步。§6.1 的里程表仍用于解释总位移，
> 但归因以逐帧分解为准。

**下一轮只动支撑转换/落脚位置一项**，判据三条同时满足：低空蹦步占比 47 %→**<30 %**、
右膝承重期最小角 −1…14°→**≥30°**、3 种子完成率**不低于 3/3**。摩擦/接触参数这轮不动，
除非承重滑移占比回升到 50 % 以上。

### 右膝跟踪奖励的单因素 A/B：加权方式错了，不是 λ 太小（**已撤回**）

先按上一节的判断试最便宜的一招——只在奖励里给右膝逐帧跟踪加权，其他全不动。
**结果未通过，因此这处调整已经撤回**：`external/MuscleMimic` 回退到上游 `47b653d` 的原实现，
启动脚本不再传 gate 覆盖项，微调出的 A/B checkpoint 不再被任何脚本引用；
下面记录的补丁、脚本和数据保留作"这条路走不通"的证据，重跑需先 `bash patches/apply_mimic_gate.sh`。
[报告](reports/right_knee_reward_ab.md) · [主图](reports/figures/right_knee_ab_seed0.png) ·
[补充图](reports/figures/right_knee_ab_allseeds.png) ·
[并排视频](reports/video/right_knee_ab_seed0.mp4)（参考 / A / B，同一时钟）

`MimicReward` 加了一个默认关闭的单关节 gate（补丁
[`patches/0001-mimic-reward-single-joint-gate.patch`](patches/0001-mimic-reward-single-joint-gate.patch)，
用 `bash patches/apply_mimic_gate.sh` 打到 `external/MuscleMimic`）：
`mimic × (1 − λ·(1 − exp(−0.5·(e/σ)²)))`，σ = 10°，只乘在已确认非负的模仿分量上。
λ=0 与改动前**逐位相同**（120 步，`qpos/qvel/ctrl/act/reward` 最大差 0.000e+00）。

同参考、同 `checkpoint_12500`、同预算（64×20×100，lr 5e-5，seed 0），**A：λ=0 对 B：λ=0.15**，
8 个配对种子、stochastic：

| | A | B | 目标 |
| --- | --- | --- | --- |
| 右膝 RMSE，种子 0–2（主比较） | 26.01° | 26.69° | −20 % |
| 右膝 RMSE，8 种子共同有效时段 | 26.40° | 26.36°（**−0.14 %**） | −20 % |
| 7 个走完的种子 | 27.68° | 28.18°（+1.8 %） | −20 % |
| 完成率 | 8/8 | 7/8（seed 6 于 3.00 s 跌倒） | 保住 3/3 |
| 承重期最小屈角 | 1.06° | 1.12° | 抬高 |
| 中间 checkpoint（50 update） | 27.83° | 26.41°（−5.1%，方向与 100 update 相反） | — |

**未通过。** 承重期"伸得过直"没有改善（参考全程 38.6–47.1°，两版都伸到 ~1°）。
8 个种子里有 5 个的聚合量（ROM、承重最小屈角、摆动峰值）与 A 相差 ≤1.5°（其中 3 个 ≤0.2°），
逐点差却仍有 1.3–6.8°——差异在相位与细节，不在误差水平。另外 3 个种子方向各不相同：
种子 0 摆动峰值冲到 59°（ROM 39→60°）、种子 1 峰值 46→40°、种子 6 在 3 s 跌倒。

原因不在 λ 而在加权位置，可以算：权重之和 ≈ 1.31，site 相对位置占 45.8 %，关节角只占 7.6 %；
`qpos_reward` 又是对 85 个非四元数分量取平均，右膝只占 1 份——右膝对整条奖励的有效权重 ≈ **0.09 %**。
再加上实测平均 |e| = 26° = 2.6σ，gate **64 % 的帧贴着下限 0.86**，几乎退化成常数倍，
PPO 的 advantage 归一化会把它吸收掉。

当时的建议是"改 `rpos` 里 `right_knee_mimic` 站点的权重"（3.5 %，是右膝 qpos 分量的 ~40 倍）。
**这个建议已被下一节推翻**：把三层按承重期对齐后，参考本身在承重期只剩 4.7°，
换加权位置同样只能追到患者的 27 %。

### 右膝逐层定位：损失在 GMR 逆运动学，不在拟合、也不在足底高度

不训练，只用已有数据。先把三层各按**自己的**右脚着地/离地事件对齐，再把四层放到**同一批患者
支撑期窗口**上逐层量；最后用**足底碰撞几何**单独核查脚是否真的落地。
[报告](reports/right_knee_layers.md) · [原始角图](reports/figures/right_knee_layers_raw.png) ·
[去均值图](reports/figures/right_knee_layers_detrended.png) ·
[同一窗口四层图](reports/figures/right_knee_samewindow.png) ·
[足底间隙图](reports/figures/reference_foot_clearance.png)

同一批患者窗口（0.25–1.48 / 2.02–3.32 / 3.78–4.77 / 5.49–6.49 s）下：

| 层 | 全程 ROM | **承重期内变化** | 最伸直的时刻 | 保持率 |
| --- | --- | --- | --- | --- |
| 患者 C3D（Vicon 通道） | 19.3° | **16.6 ± 1.7°** | **0.47 ± 0.01 s** | 100% |
| SMPL-H 拟合 | 20.8° | **14.2 ± 3.1°** | 0.50 ± 0.08 s | **86%** |
| GMR 参考 | 8.9° | **5.2 ± 0.9°** | **0.79 ± 0.04 s** | **31%** |
| 冻结回放（3 种子） | 40.2° | 22.1 ± 5.4° | 0.68 ± 0.35 s | 133% |

* **SMPL-H 保留 86% 的幅度、峰值只晚 30 ms** → 拟合和时间对齐没问题，损失发生在
  **SMPL-H → MyoFullBody 的 GMR 逆运动学**：幅度掉到 31%，最伸直时刻从 0.47 s 推到 0.79 s。
* **回放复制了参考的相位、没复制幅度**：峰值 0.68 s 更接近参考的 0.79 s 而不是患者的 0.47 s，
  幅度却是患者的 133%、参考的 4.3 倍。这修正了"回放没跟住参考"的说法。
* **撤回上一版的判断**（"参考右脚不落地、离地 17 mm、骨盆高 55 mm 所以够不到地"）：
  那次量的是 `*_touch` **site 点**，它们比足底碰撞几何高 29–43 mm（且随足部姿态变化 SD 4–9 mm）。
  用几何量重测，参考右脚在患者支撑期就是 0 mm（贴地）、整段穿地只有 4.6 mm；
  整段抬一个固定 **+4.6 mm** 就消除全部穿地，而膝角逐帧不变（0.000e+00）。
  所以"策略为了够地面而伸膝"这个假设不成立。
* 因此 **σ=10°→25° 的奖励实验没有启动**：目标本身只有 5.2°，训得再准也只有患者的 31%。
* **已经按最小单因子改了 GMR 并达标**：在 IK 任务表里只加一个 `knee_angle_r` 的 `PostureTask`，
  目标是"相对着地时的屈伸变化"（`knee_ref(t_HS) + [flex_SMPL(t) − flex_SMPL(t_HS)]`，零位差抵消），
  其余权重、damping、solver、ground offset 全不动：

| 变体 | 右膝承重期变化 | 最伸直时刻 | 右膝 ROM | 右脚 ≤15 mm | 穿地 | 左膝承重期变化 |
| --- | --- | --- | --- | --- | --- | --- |
| 现有参考 | 5.19° | 0.79 s | 8.9° | 79.6% | −4.6 mm | 27.72° |
| `w_knee=30` | 11.86° | 0.57 s | 15.3° | 79.4% | −4.5 mm | 26.82° |
| **`w_knee=80`** | **13.69°** | **0.51 s** | **17.6°** | 79.4% | −4.5 mm | 26.89° |
| 目标 | ≥12° | 0.47–0.55 s | — | ≥75% | 不变差 | 下降 <10% |

  两个变体只写进 C3D 缓存，**没有链接进 AMASS 缓存**，所以现有回放仍在用旧参考；
  要用新参考回放需先链接，再用同一冻结策略重放。

零位说明：患者 0° 是实验室 PiG 模型零位，参考/回放 0 是模型铰链零位，两者周期均值差 39°，
这是零位差与真实屈膝差的混合，**无法分离**；所以只引用 ROM、承重期变化量、着地后到最伸直的时间这类与零位无关的量。

### 只换参考文件的配对回放：保真度上去了，平衡没了（**结论改变了下一步**）

不训练。同一个官方 `checkpoint_12500`、种子 0–7、stochastic、起始帧 0、完整肌力、无拐杖，
**唯一变量是参考文件**。先按内容（不是路径）证明加载的是新文件：两条参考都与环境里持有的
`traj.data.qpos` 逐元素比对，加载器报告的路径一致，环境内右膝 ROM 分别是 **8.90° / 17.61°**。
[报告](reports/reference_fix_replay.md) · [seed 0 图](reports/figures/reference_fix_seed0.png) ·
[逐种子图](reports/figures/reference_fix_perseed.png)

| 臂 | 完成率 | 承重期膝变化 | 最伸直时刻 | 前进 | 最大侧偏 |
| --- | --- | --- | --- | --- | --- |
| 旧参考 `BWA6` | **8/8** | 21.75° | 0.747 s | 2.06 m | 0.74 m |
| 安慰剂（只换上肢） | **8/8** | 21.49° | 0.767 s | 1.82 m | 0.83 m |
| 新参考 `knee30`（15.3°） | 3/8 | — | — | — | — |
| 新参考 `knee80`（17.6°） | **2/8** | 19.14°※ | 0.782 s | 2.15 m | 0.57 m |
| 患者 | — | **16.6°** | **0.47 s** | — | — |

※ 只统计走完的两个种子；基线在同两个种子是 23.29°，与患者的距离 **6.68° → 2.54°**。

* **幅度朝患者动了，时刻没动**：19.14° 接近患者的 16.6°，但最伸直仍是 0.78 s（患者 0.47 s）。
  回放相对自己参考的参考值（13.69°）超调 1.4 倍，比基线相对其参考（5.19°）的 4.2 倍小得多。
* **代价是 6 个种子在 1.88–2.21 s 侧向跌倒**，侧偏 0.76–1.34 m。侧向偏离 **1.52–1.62 s**
  就越过 0.35 m——在跌倒之前、第一个支撑期刚结束，不是最后一步绊倒。
* **不是膝以外的东西**：加膝任务后整个 IK 解都变了（上肢平均 1.1°、最大 7.4°，且与剂量无关），
  所以另做了一条"安慰剂"参考——膝回到基线、只换上肢那 22 个值——它 **8/8 走完**。
  倒的是膝这一项。
* **补充**：确定性模式下基线自己也倒（2.86 s，3/3），说明冻结策略在旧参考上的裕度本来就薄，
  "stochastic 走完 6.75 s"是采样噪声撑着的。以后不能只用 stochastic 完成率衡量稳定性。

**下一步因此改变（已执行，结果见下一节）**：参考端不用再改（降剂量也只 3/8），下一笔算力应花在**一次短微调**上，
在新参考上续训（lr 5e-5、64×20×100，约 3 min），预先固定判据：完成率 **≥6/8**、
承重期膝变化 **15–18°**、最伸直 **≤0.60 s**、前进 **≥1.9 m**、侧向 4 s 内不越过 0.35 m。

### 在修好的参考上做 100 update 短微调：行走没回来，膝也没靠近

上一节把"短微调"定为下一步，所以这一步按事先固定的判据执行：参考 `BWA6_knee80`、
官方 `checkpoint_12500` 续训（lr 5e-5、64 envs×20 步、minibatch 8、训练 seed 0、官方模仿奖励、
`joint_track_gate_lambda=0`、完整肌力、无拐杖），评估用 stochastic 种子 0–7、8 s/800 步，与冻结组配对。
[报告](reports/knee80_finetune.md) · [逐种子 CSV](reports/knee80_finetune_perseed.csv) ·
[右膝对照图](reports/figures/knee80_finetune_knee.png) ·
[seed 0 视频](reports/video/knee80_seed0.mp4) · [seed 1 视频](reports/video/knee80_seed1.mp4)

训练前先在训练解释器里证明加载的是新参考：路径命中 AMASS 缓存的 `BWA6_knee80.npz`、
sha256 `2d9117c598dfab03`、676 帧 / 10 ms、`knee_angle_r` qpos 66、全段 ROM **17.61°**。

| 臂 | 完成 | 承重期膝变化 | 最伸直 | \(\overline{|t_{\min}-0.47|}\) | 右膝 RMSE | 前进 |
| --- | --- | --- | --- | --- | --- | --- |
| 冻结 `checkpoint_12500` | **2/8** | 19.14°※ | 0.782 s | 0.313 s | 22.60° | 2.15 m※ |
| 微调 `checkpoint_12600` | **2/8** | 23.20°※ | 0.623 s | 0.323 s | 21.35° | 2.55 m※ |
| 患者 | — | 16.6° | 0.47 s | — | — | — |

※ 只统计走完的种子 0、5（两组是同一批种子，`rescued`/`lost` 都是空集）。

* **完成率没变**：还是 2/8，6 个跌倒回合在 **1.86–2.26 s**（冻结组 1.88–2.21 s），
  完成率门槛 ≥6/8 **未通过**。走完回合平均前进 2.55 m 满足 ≥1.9 m，但那只代表两个回合。
* **膝更远了**：19.14° → 23.20°，患者 16.6°、工程目标 15–18°，方向是变差。
  时序按预先固定的 |误差| 判据 0.313 → 0.323 s，**没有改善**；0.782 → 0.623 s 的"变早"
  是 seed 0 一个回合把谷值提前到 0.45 s 换来的，而它的窗口变化同时涨到 28.94°，
  属于膝在窗口里大幅摆动，不是复现患者"着地后约 0.47 s 最伸直"。
* **后 50 次没有新东西**：第 50 次的 8 种子平均 RMSE 已是 21.34°，第 100 次 21.35°；
  完成率与跌倒位置三轮完全相同。有符号误差 −15.59 → −14.26°，只挪了 1.3°（回放膝仍比参考更伸直）。
* **走完不等于走对**：微调后的种子 0 前进 3.09 m，但最大朝向误差 **98.5°**、横向偏离 **2.52 m**
  （冻结组 0.57 m），官方奖励总和 531 → 425。前进距离变长不能当步态改善。

按预设口径这属于"**奖励/训练几乎没改变行为**"，不是"膝改善但行走退化"。
结论限定在 `TVC03/BWA6_knee80`、本次训练 seed 0、100 次更新（单一训练种子，属初步实验）。
下一步不追加训练预算，也不加"相对着地时刻的膝角跟踪奖励"——失败仍全部集中在
**第一次支撑转换**（~1.9 s，侧向偏离在 1.5–1.6 s 已越过 0.35 m）。"落脚与负重转移"这一支
随后由足底滑移诊断检验，结果见下一节。

### 足底滑移诊断：脚没滑出去，动的是整个身体

微调后的回放"看起来更滑"，所以先量清楚滑了多少、滑在前还是滑在后。不训练：
每个 10 ms 控制步用其记录的 `ctrl` 在 MuJoCo 里重放到 **2 ms 物理子步**（逐窗重放误差 ≤4e-7），
接触点速度取材料点 `J_p q̇` 在切平面的投影，同脚多接触点按法向力加权。
[报告](reports/foot_slip_diagnosis.md) · [逐种子表](reports/foot_slip_paired.csv) ·
[按速度分解](reports/foot_slip_modes.csv) · [旧参考对照](reports/foot_slip_base.csv) ·
[seed 0 图](reports/figures/foot_slip_seed0.png) · [seed 1 图](reports/figures/foot_slip_seed1.png) ·
[seed 0 视频](reports/video/slip_seed0.mp4) · [seed 1 视频](reports/video/slip_seed1.mp4)

自检：静止承重 0.00 cm/s；已知整体平移 50/30/50 cm/s 全部复现；已知 30 °/s 转动
4.378/4.876 对 4.381/4.871 cm/s（差 0.0045）；与 `mj_integratePos` 有限差分对照 25 个接触点最大差
7.4e-6 m/s；安静承重中位 1.36 cm/s。

| 假设 | 实测（冻结 → 微调） | 能否分开两组 |
| --- | --- | --- |
| 承重脚沿地面滑动 | 共同窗累计中位：右 17.9 → 16.2 cm、左 32.8 → 32.5 cm；逐种子比值中位 1.02 / 1.04 | **否** |
| 支撑脚原地转动 | 承重期 \|Δ航向\| 中位 32.5° → 34.2°（右）、105.9° → 108.6°（左） | **否** |
| 踩稳但落向侧方 | 落脚相对骨盆横向位置 右 −0.265 → −0.269 m、左 +0.063 → +0.068 m | **否** |
| 走完的两例（seed 0、5） | 右脚滑移 22.8 → **36.9** cm（+62%），承重段数 4.0 → 6.0，seed 0 单看 12 → 35 次、单段 0.34 → 0.11 s | 只有这两例 |

* **滑移是后果不是原因**：六个跌倒种子里两组的累计滑移差**从未超过 5 cm**，横向位置曲线在
  1.41–1.50 s 前重合，跌倒时刻差 0.00–0.13 s。只有 seed 0 是滑移先出现（1.30 → 1.50 → 1.96 s），
  seed 4 反过来（航向 1.46 s 先于滑移 2.17 s），其余无差别——顺序不一致。
* **共同前兆是横向位置**：所有跌倒回合在 1.24–1.44 s 越过 0.2 m，其后 0.6–0.8 s 才倒下；脚一直落在
  该落的地方，是身体带着脚往侧面走。
* **seed 0 的"更滑"主要是碎步**：承重段 12 → 35 次、单段 0.34 → 0.11 s，46% 滑移来自 >50 cm/s 的
  着地冲击。正常回合（旧参考 8/8 走完）的中位 2.1–3.9、p90 8.5–19.8 cm/s，所以任何"防滑"阈值都会
  落进正常范围，这不是一个能干净加上的奖励项。

**因此本轮不训练。** 下一步只做一件不用算力的事：用同一套足地接触数据，算
**骨盆/质心相对承重足的内外侧偏移**，对参考 qpos 与两个回放各算一次，判定这条参考是不是要求了
该策略做不到的侧向负重转移——参考自己越线就先改参考，只有回放越线才谈侧向奖励。

### 同一种子成功/跌倒的换步对照：差异在落地之前，不在接力

上一节排除了"脚没踩住"，这一节直接看换步那一瞬间：同一个冻结策略，种子 1、2、3、4、6、7
在 `BWA6` 上走完、在 `BWA6_knee80` 上跌倒，两组共用时钟，所以同一步可以看两遍。
[报告](reports/step_transfer.md) · [每次落地表](reports/step_transfer.csv) ·
[逐种子表](reports/step_transfer_perseed.csv) ·
[seed 1 图](reports/figures/step_transfer_seed1.png) · [seed 2 图](reports/figures/step_transfer_seed2.png) ·
[六种子总览](reports/figures/step_transfer_grid.png)

事件不吃接触力抖动：**落地** = 该足连续 ≥80 ms 低于 5 N 后的首次 5 N 上穿，**卸载** = 25 ms 平滑后
首次低于 20 N，**窗口** 固定 0.15 s（用仓库的 0.15 s 相位合并会把整段并成一两个相位，换步就消失了）。

| 落地时刻 < 1.7 s（跌倒前） | BWA6（走完） | knee80（跌倒） |
| --- | --- | --- |
| 落地次数 | 62 | 63 |
| 落地后 50 ms 本脚占载荷 | 0.13 | **0.40** |
| 落地后 150 ms 本脚占载荷 | 0.12 | **0.73** |
| 旧脚卸载时刻（自落地） | 0.23 s | **0.09 s** |
| 卸载瞬间新脚受力 | 820 N | 906 N |
| 旧脚早于新脚到 300 N | 1/62 | 7/63 |
| 0.15 s 内最小总支撑力 | 561 N | 587 N |
| 落点：外侧 | +0.182 m | **+0.256 m**（8/8 更外） |
| 落点：前后（正=质心前方） | −0.096 m | **−0.187 m**（7/8 更后） |

* **"新脚没接住"被否定**：卸载瞬间新脚已承担 820/906 N，窗口内最小总支撑力 561/587 N，
  没有两只脚同时卸空的时刻。差别是交接**更急**（双支撑 0.23 → 0.09 s），不是更慢。
* **质心相对承重足无系统差别**：漂移率 +0.22 / +0.14 m/s；质心相对两足中点横向峰值
  0.190 / 0.210 m（参考本身只要 0.134 m，运动学量、无受力）。分岔在 1.3 s 之后才出现。
* **落点是唯一在落地前就固定、且 8/8 一致的差异**，且不是常数偏移：0–0.8 s 两组几乎相同
  （前后 −0.007 → −0.038 m），0.8–1.7 s 才拉开（−0.096 → −0.187 m，"落在质心后方"
  18/29 → 30/33）。这段时间正是横向偏离越线的窗口。
* **但走完的 seed 0、5 方向相同、幅度更小**（外侧 +0.003 / +0.061 m），所以落点差异
  解释不了"谁跌倒"，它是这条参考带来的系统性步态改变，跌倒还要横向漂移的累积。
* 参考自己的落点无法可靠判定（无受力、双脚长期在离地 15 mm 内，"较低的脚换边"只找到 8 次），
  所以本轮没有用参考落点下结论，也没加"必须走直线"的验收线。

**当时的下一步**（差异在落地前 → 先动摆动脚落点；**已被下一节按脚/质心分解撤回**）：先用碰撞几何口径在参考上定出真实着地帧，
算同一组落点；参考自己就把脚落在质心后方的话改参考，否则才在摆动期加单因子落点约束，
判据是走完 ≥6/8 且"落在质心后方"的比例回到旧参考的约 60 %。下一节会把脚相对身体的路径和质心分开，说明落点差其实是身体带着脚走的结果。

### 把"脚的位置"和"质心的位置"拆开：先偏的是身体

上一节把差异定位到落点，但那是**世界坐标**里的脚位置——身体带着脚走也会得到同样的落点差。
这一节把"脚相对身体"的路径和质心分开，并只统计**真实摆动步**（足离地 ≥90 ms 且抬升 ≥20 mm），
每步各自对齐自己的着地，窗口 −200…+150 ms，轴用参考的初始朝向。
[报告](reports/foot_vs_com.md) · [逐次偏移表](reports/foot_vs_com_steps.csv) ·
[集合曲线](reports/figures/foot_vs_com_ensemble.png) · [逐种子](reports/figures/foot_vs_com_seeds.png) ·
[两条参考](reports/figures/foot_vs_com_reference.png)

**计数更正**：上一节的 62/63 是**接触事件**，不是独立步——这个模型的脚常常只离地 2–4 mm 又落下。
按真实摆动步重数，0–2.3 s 内是 **BWA6 20 次 / knee80 27 次**（六个种子，另有 199/147 个接触事件）。

| 相对各自参考的偏移（m） | BWA6 −0.10 s | 0.00 s | +0.15 s | knee80 −0.10 s | 0.00 s | +0.15 s |
| --- | --- | --- | --- | --- | --- | --- |
| 脚**相对身体** 横向（摆动腿自己的路径，n=15/21 次可用窗口） | −0.012 | −0.008 | −0.012 | −0.016 | −0.016 | −0.075 |
| **质心** 横向 | −0.006 | −0.013 | −0.015 | **+0.032** | **+0.075** | **+0.158** |

* **两条参考的足端几乎一样**：右脚最大差 **11.1 mm**、质心 17.9 mm——当初修参考时改的是膝、保的是脚，
  所以回放里脚的偏差不是从参考继承的。
* **回放的质心先偏**：`knee80` 在**着地前 100 ms** 质心已偏出 3.2 cm，着地时 7.5 cm，+150 ms 到 15.8 cm；
  `BWA6` 全程 ±1.5 cm。摆动腿自己的横向路径两组都 ≤3.5 cm，`knee80` 反而是**着地后**才明显分开
  （−1.6 → −7.5 cm）——那是身体的位移被带到脚上。
* 逐次判"谁先越过 3 cm"：`BWA6` 摆动腿先 10/15、身体先 1/15；`knee80` 摆动腿先 11/21、身体先 6/21。
  两组都是"摆动腿在摆动中期先偏离参考"，这一项不区分成败；**区分成败的是身体**。

**结论：按预设判读表命中第三行——脚的位置两组接近、`knee80` 的质心先分开。
所以撤回"优先做摆动脚落点"，落点奖励目前没有依据；下一轮查上一支撑步的推进与侧向平衡**
（偏差在着地前就已经带着横向速度，是在前一个支撑相积累的），
判据仍是 8 个种子里 ≥6 个越过 2.5 s，并必须同时保住患者右膝的支撑期特征与走完整段。
旧参考"约 60 % 落点在质心后方"只作工程对照，不作患者步态的验收目标。

## 接下来的实验

两条线现在都能跑通，但都还没到"能回答毕业设计问题"的程度。分开列，避免混在一起推进。

### 患者数据线

冻结策略在旧参考（`BWA6`）上已能稳定走完整个片段（3/3，`clip_end`），接入本身不再是阻塞点；
但换成修好的参考后只剩 2/8（见上一节）。剩下的是"参考可不可信"和"策略怎么过支撑转换"两件事：

1. **参考可信度已初步判定**：用统一度量复核后，重定向保留了左右 ROM 比与相位结构，不是瓶颈（见上一节）。剩下的参考侧问题是振幅衰减到约 45 %，且两侧同比例衰减，要补应同时放大两侧。逐帧标记点残差仍是未做的独立校验项。
2. **姿态先验**：本地缺 MoSh++ 的 `pose_body_prior.pkl`（许可资产），Stage I/II 只有弱 L2 先验；
   SMPL 拟合本身左右膝最小屈曲就有 54°/45°，这部分无法被先验抑制。`stage1_iters` 4 → 16 已试过、
   损失逐位相同，说明不是迭代预算问题。
3. **扩大样本**：本轮只有 1 名患者 1 条试次 2 个患侧周期。用 `--screen` 对 47 名可评分受试者排序后，
   患侧/健侧曲线分离度（`|corr(C3D, Pside) − corr(C3D, Nside)|`）中位数只有 0.165，仅 10 名超过 0.5；
   TVC03 排第 7（0.616），是可用样本之一但不是唯一或最好的。下一名患者应从这 10 名里挑，
   并在导入前重跑相关性核对。TVC03 的健侧膝只屈到 15°（50 例中仅 5 例 < 25°），属非典型病例。
4. **策略适应**：已走完三步——① 重定向端加右膝"相对着地时刻的屈伸变化"跟踪任务（`BWA6_knee80`，膝 ROM 8.90 → 17.61°）；② 核对过参考按真实时间播放、接触力也证实模型在迈步；③ 在新参考上做过一次带对照的 100 update 短微调（见上一节）。结论：参考侧的保真度已经把患者承重期膝变化从 23.29° 拉到 19.14°（患者 16.6°），但策略在修好的参考上 8 个种子只走完 2 个，短微调**完全没有改变**这个结果，膝反而回到 23.20°。滑移诊断排除了"脚没踩住"，换步对照否定了"新脚接力过慢"，脚/质心分解又说明**先偏的是身体**：
`knee80` 的质心在着地前 100 ms 就已偏出 3.2 cm，而"脚相对身体"的路径两组都 ≤3.5 cm；
两条参考的足端本身只差 11 mm。所以下一步不加训练预算、不加防滑奖励、也不加落点奖励，
先量"每个支撑相内质心相对承重足的横向速度与参考差多少"（偏差在着地前就已带着横向速度，
说明它在前一个支撑相积累）；判据是 8 个种子里 ≥6 个越过 2.5 s 且侧向偏离在 4 s 内不越过 0.35 m，
之后再回到"承重期膝变化 15–18°、最伸直 |误差| 下降"。

### 拐杖辅助线

几何与计时已经对齐：握点锚在掌心、杆长按闭合瞬间的掌心高度定、闭合前偏差在毫米级，整段行走的
垂直偏差也保持在 ±5 mm。按预定判据，这排除了"靠加持杖侧手部目标救几何"这一支。仍然存在的问题是：

1. **逐种子闭合偏差**：公共杆只按 seed 0 标定，其余种子在起握时刻差 4–12 mm，闭合瞬间的冲量把
   启动峰值从 188 N 抬到 508 N。要么按种子单独标定杆长，要么给约束加软启动（渐变 `solref`）。
2. **持续侧向漂移**：对称几何下左握 1.25 m、右握 0.19 m、无拐杖 0.22 m。左握的漂移是真实的代价，
   需要判断它是"球高固定 + 左臂摆动"的冲突，还是底盘随行增益的问题，再决定是否进入微调。
3. **训练侧接入**：策略目前不知道拐杖存在（观测与奖励都未改），所有结果都是冻结正常步态策略被动
   承受握持的后果。当前训练环境（MJX/warp）不支持带拐杖的耦合模型，训练侧接入需要改 MJX 的场景
   构建，是独立的一轮工作。

顺序建议：先做 1（代价小，直接减少启动冲量），再用更多种子确认 2 是否稳定，最后才考虑微调。

### 两条线的共同边界

**不是损伤后适应步态，也不是临床偏瘫步态**；F0 缩放不等于临床肌力分级。患者参考目前只用于验证
"动作能进平台"，没有与任何临床量表（FMA、步速）对照。若两侧辅助效果的差值随上肢肌力改变符号，
再估计转换区间及其不确定性，并用临床采集的 IMU、三维力传感器和上肢肌力资料验证。当前仓库已能接入
刚性拐杖与真实患者 C3D、完成完整肌力基线与对称侧别对照，但尚未得到侧别转换点。
