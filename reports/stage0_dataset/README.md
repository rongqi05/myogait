# Stage 0 数据底座：StrokePiG 全量盘点、批量重定向质检与健康慢走过渡集

本阶段在本地完成，不启动训练、不改动上游 `external/MuscleMimic`、锁定
`musclemimic_models==1.0.5`。所有重定向轨迹只写入 `~/.musclemimic/caches/AMASS/MyoFullBody/gmr/`
缓存，不提交大体积 `.npz`。四条受保护参考轨迹（`TVC03/BWA6`、`TVC03/BWA6_knee80`、
`TVC33/BWA04`、`TVC39/BWA03`）与冻结评估配置（`configs/eval_walk.json`、
`configs/eval_hemiparetic.json`）在整个流程前后 SHA256 一致。

## 产物索引

| 文件 | 内容 |
|---|---|
| `reports/stage0_dataset/strokepig_raw_inventory.csv` | 151 条原始 StrokePiG 试次的时长、距离、步速、患侧、缺失/过短状态 |
| `reports/stage0_dataset/strokepig_patient_metadata.csv` | 50 例患者的临床元数据与患侧汇总 |
| `reports/stage0_dataset/raw_inventory_summary.json` | Step 1 汇总统计 |
| `reports/stage0_dataset/strokepig_inventory.csv` | 全部重定向轨迹逐条质检测试结果（PASS/REJECT、原因、膝角相关、速度、地面高度） |
| `reports/stage0_dataset/summary.json` | Step 2 汇总（患者级 PASS 列表、剔除原因、速度分位） |
| `reports/stage0_dataset/slow_healthy_clips.json/.csv` | Step 3 健康慢走过渡集合（本地缓存轨迹 + 可拉取候选） |
| `reports/stage0_dataset/mirror_check.json` | Step 3 左右镜像增广符号与 MuJoCo 对称性验证报告 |
| `configs/stage0_dataset_manifest.json` | Step 4 严格患者级训练/留出划分清单（不改任何旧配置） |

## Step 1：原始 StrokePiG 盘点

数据源：`artifacts/datasets/stroke50/c3d/50_StrokePiG`（50 例患者、151 条动态 `BWA*.c3d` 试次）、
`SubjectChar.xlsx` 与归一化步态表（`Sub01..Sub50` 的 `Pside_*` / `Nside_*` 曲线）。

- **原始试次**：50 例患者 / 151 条试次；**133 条合格**（`>= 3.0 s`），**18 条过短**，**0 条缺失**。
- **合格患者**：48 例至少有一条合格试次；`TVC20` 与 `TVC52` 的全部试次均 `< 3.0 s`。
- **患侧标签**：患者级 `L=22, R=28`（高置信 12 / 中等 11 / 低 27）；合格试次级 `L=56, R=77`。
  患者级患侧由试次级 `LKneeAngles/RKneeAngles` 与 Excel `Pside/Nside` 曲线的首周期相关推断
  （实现对 `TVC03/BWA6` 复现 Pside 相关 0.948 / Nside 0.332，与既有 README 校准一致）。
- **合格试次分布**：原始时长 min/median/max = `3.01 / 6.15 / 22.37 s`；
  原始骨盆净位移步速 `v_ref` min/median/max = `0.086 / 0.354 / 1.074 m/s`。

生成命令：`scripts/inventory_strokepig_raw.py`。

## Step 2：重定向到 MyoFullBody 与自动质检

复用仓库既有管线 `retarget_c3d_to_trajectory`（C3D → SMPL-H 拟合 → GMR → 100 Hz canonicalize），
新增驱动 `scripts/retarget_strokepig_batch.py`（受保护/已存在目标跳过、临时文件校验后原子替换、失败清理）。

- **小样本试跑**（2 个新患者）：`TVC04/BWA6`（Stage II 80 iters）与 `TVC35/BWA04`
  （Stage II 20 iters）均无报错、100 Hz、无 NaN、无穿地，膝角相关 `0.988/0.991` 与
  `0.607/0.978`，通过同一质检标准。后续本地批量采用 `stage1_iters=4, stage2_iters=20`
  以控制本地 CPU 重定向时间；每条轨迹仍经过相同 `canonicalize + verify_reference` 与质检。
- **批量覆盖**：48/48 合格患者均完成重定向并至少有一条 `PASS` 代表轨迹；新增 48 条 canonical
  轨迹（含对 `TVC21`、`TVC42`、`TVC15`、`TVC22`、`TVC23` 的备用试次重试），加上 3 条既有
  受保护 canonical 参考，共 **51 条 canonical 轨迹（49 PASS / 2 REJECT 候选）**，6 条既有变体
  （1 条 REJECT：`TVC03/BWA6_smplret`）。全部 57 条轨迹中 **54 PASS / 3 REJECT**。
  `TVC22/BWA3`（jump >20°）与 `TVC23/BWA6`（患侧 R 膝相关 0.287）被剔除，但两例患者分别由备用
  `TVC22/BWA2`、`TVC23/BWA7` 通过；`TVC15` 的 `BWA4/BWA5` 均通过，manifest 选择 `BWA5`。
- **质检标准**（`scripts/audit_strokepig_batch.py`，输出 `strokepig_inventory.csv` + `summary.json`）：
  - 时长（允许 30 fps 对齐造成的最多 0.10 s 舍入，即有效下限 2.90 s）、帧数、NaN/Inf；
  - 单帧 hinge 关节角跳变 `> 20°` 直接剔除；帧率必须 100 Hz；
  - 骨盆净位移与 `v_ref`；
  - 左右膝 ROM 与原始 C3D `LKnee/RKneeAngles` 的 ±25 帧对齐 Pearson 相关：
    最大侧 `>= 0.50`、已知患侧 `>= 0.50`、任一侧 `>= 0.05`；
  - 膝角范围 `[-5°, 120.1°]`（避免小角度过伸误杀 `TVC39/BWA03`）；
  - `l_foot_touch/r_foot_touch` site 最低高度 `>= -0.010 m`；
  - 关节限位越界与跳变事件作为 warning 记录。
- **通过质量指标**（49 条 canonical PASS）：时长 `2.94–20.30 s`（中位 6.06 s）；
  100 Hz 全部一致；NaN 总数 0；单帧最大 hinge 跳变 19.38°（<20°）；
  足端 site 最低高度 0.0124 m；患侧膝相关最低 0.6375（阈值 0.50），任一侧最低 0.1002（阈值 0.05）；
  `v_ref` 分位数（0/25/50/75/100%）= `0.0864 / 0.2548 / 0.3896 / 0.6759 / 1.0755 m/s`。
  关节限位越界仅作 warning（最多 55 帧，主要位于末端/踝趾限位附近）。
- 说明：Step 0 本地阶段按患者级构建数据集，每个合格患者重定向 1 条代表试次（个别患者有备用/重试轨）；
  其余未重定向的合格原始试次可在 Stage 1 用 `--selection all-eligible` 在云端继续补跑。

## Step 3：健康慢走过渡集与左右镜像符号验证

### 健康慢走过渡集

`scripts/scan_slow_healthy_clips.py` 扫描本地已重定向缓存与原始 AMASS 数据：

- 过滤：步速 `0.25–0.90 m/s`、时长 `>= 4.0 s`、直行比 `>= 0.95`、离弦最大偏移 `<= 0.25 m`、
  2 s 弦向转角 `<= 20°`，排除名称含 `backward/turn/circle`。
- **本地重定向通过 21 条文件**，去重后为 **12 条独立慢走轨迹**（重复项为 head-yaw / rotation /
  slerp 变体；manifest 中 `duplicate_variant` 已标注，唯一代表见 `unique_clip_id`）。
- 扫描原始 AMASS **2083 条**，解析错误 0，筛出 **63 条可拉取候选**（见 `slow_healthy_clips.json`
  与 manifest 的 `slow_healthy_raw_candidates`）。

### 左右镜像增广可行性验证（`scripts/check_mirror_symmetry.py` → `mirror_check.json`）

- 模型结构核查：`MyoFullBody 1.0.5` XML 中 52 对左右关节范围全部相等，`polycoef` 满足
  1.0.5 的 `translation2/rotation3` 取反、其余保持关系；髋内收/外旋轴方向相反且镜像符号一致；
  未配对脊柱/躯干符号已逐项校验。
- 实测：对 `TVC33/BWA04`（2031 帧、100 Hz）生成完整镜像轨迹并逐帧 `mj_forward`：
  - 左右足 `site_xpos` 最大误差 `0.15–0.73 mm`（RMS 0.15–0.46 mm）；
  - 所有成对 site 最大误差 `1.17 mm`；`subtree_com` 最大误差 `1.45 mm`；
  - 地面高度 z 误差最大 `0.08 mm`；镜像前后 foot-floor 最小接触距离 `-1.049 mm` / `-1.017 mm`
    （均无新增穿地、<2 mm 容差）；
  - 镜下无膝过伸，镜像后左右膝角范围精确互换（L 28.3–55.5° ↔ R 33.3–64.7°）；
  - 残差来自模型 XML 中 `euler="1.57 -1.57 0"` 的圆整造成的固有 ~0.1–1.5 mm 不对称。
- **结论：PASS**。镜像增广的符号与几何在现有容差（site 2 mm / COM 5 mm / z 2 mm / 穿地 2 mm）内
  完全安全；Stage 1 可启用，但建议保留上述数值容差作为自动门禁。

## Step 4：患者级划分清单（`configs/stage0_dataset_manifest.json`）

- **严格患者级**：`held_out_subjects` 与 `train_subjects` 无任何患者重叠（脚本内断言）。
- **留出 5 例**：固定 `TVC39`（L 慢速 0.214） + `TVC24`（R 慢速 0.183） +
  `TVC30`（L 中速 0.305） + `TVC35`（R 中速 0.464） + `TVC32`（R 快速 0.761）；
  覆盖左右患侧与慢/中/快速。
- **训练 43 例**（其余全部 PASS 患者），按患者 PASS 轨迹中位 `v_ref` 分档：
  - `easy`（<0.30 m/s）：14 例
  - `medium`（0.30–0.60 m/s）：17 例
  - `hard`（>=0.60 m/s）：12 例
- **慢走过渡集**：manifest 写入 21 条本地文件（12 条唯一轨迹，含去重标记）与 63 条原始候选。
- 全部 48 例患者速度分位（0/25/50/75/100%）= `0.086 / 0.251 / 0.388 / 0.671 / 1.076 m/s`；
  患者患侧 `L=21, R=27`（低/中/高置信 25/11/12）。

## 复现与校验注意

- 受保护参考和冻结配置哈希在批量前后经 `sha256sum` 校验一致；批量脚本对受保护键和任何已存在
  目标文件均显式跳过，绝不覆盖。
- 最终 manifest 生成：`scripts/build_stage0_manifest.py`。
- 质检复跑：`.venv-gmr/bin/python scripts/audit_strokepig_batch.py`。
- 镜像复跑：`.venv-gmr/bin/python scripts/check_mirror_symmetry.py`（镜像测试轨迹写入被 gitignore
  的 `runs/stage0_dataset/`，不提交 `.npz`）。
