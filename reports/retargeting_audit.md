# 重定向链路审计：具体该改哪一段

问题：参考里膝的振幅只剩患者的一半，而脚的运动路径反而被保留甚至放大。这轮只做分析——不改策略、
不改摩擦、不重训，把"哪一段丢的、丢在哪"定位到具体函数与参数，并给出每处的验收判据。

![链路三段](../reports/figures/retarget_stages.png)

## 1. 链路实际走过的四步

`scripts/import_patient_c3d.py` → `retarget_c3d_to_trajectory`
（`external/MuscleMimic/musclemimic/web_viewer/c3d_pipeline.py:202`）：

| 步 | 做什么 | 关键参数（本次运行的实际值） | 代码位置 |
|---|---|---|---|
| ② | C3D 标记 → SMPL-H 拟合 | `stage1_iters=4`（形状）、`stage2_iters=80`（姿态）、**`pose_body_prior_path=None`（许可资产缺失，只剩弱 L2 先验）** | `c3d_pipeline.py:210-218`、`fit_smpl_to_c3d_cached` |
| ③ | SMPL-H → MyoFullBody 的 GMR IK | `damping=0.5`、`target_fps=30`（实测 **33.3 Hz**）、`offset_to_ground=True`、`use_fitted_shape=True`、`shape_fitting_iterations=500` | `loco_mujoco/smpl/retargeting.py:795-802` |
| ③b | 重采样到环境的 100 Hz | 日志实测 `traj_dt=0.030044 (33.3Hz)` → `Interpolated ... 225 -> 676 samples` | `TrajectoryHandler` |
| ④ | 规范化（朝向 0、起点原点） | 只做刚体变换，不改关节角 | `import_patient_c3d.py:canonicalize` |

注意：`import_patient_c3d.py` **没有传 `gmr_config`**，所以上表③用的是全部默认值。

> **2026-12 更新：本节的"目标量"已换成实验室自己的膝屈通道。**
> 下面的表用标记点几何量当 C3D 目标，右膝会显示 28.0°，比 Vicon `RKneeAngles` 通道的 19.3°
> 高 45 %（左膝两法一致：62.1° vs 58.8°）。用通道重算后：拟合对左膝 73 %、右膝 **108 %**，
> 参考对左膝 55 %、右膝 **46 %** —— 即**两条腿都是丢在 GMR**，拟合没有丢右膝。
> 该结论的后果写在 [retarget_fix_attempts.md](retarget_fix_attempts.md) §0。

## 2. 逐段量化：哪一步丢的

同一个量（髋、膝、踝三点位置算的矢状面夹角）在三段上各算一次：

| 段 | 髋 左 / 右 | 膝 左 / 右 | 踝关节竖直幅度 左 / 右 |
|---|---|---|---|
| ① C3D 标记 | 49.9 / 16.4 | **62.1 / 28.0** | 99.7 / 69.0 mm |
| ② SMPL-H 拟合 | 30.6 / 20.7 | 42.9 / 20.8 | 105.1 / 78.7 mm |
| ③ MyoFullBody 参考 | 31.1 / 17.2 | **27.2 / 12.5** | 153.1 / 84.2 mm |

> **更正。** 本节上一版的髋一列用的是 `flex(mid_ASIS, KNE, ANK)`，那是**以膝为中心**的角，
> 不是髋角，于是右髋被读成 9.7°、并得出"拟合把右髋放大 2.1 倍"的结论——**该结论撤回**。
> 现在髋改用 Vicon 导出的 `LHipAngles`/`RHipAngles` 通道（临床口径，左右 49.9°/16.4°），
> 与模型铰链角只比 ROM、不比零点。修正后：左髋 49.9→30.6→31.1（拟合丢 39 %），
> 右髋 16.4→20.7→17.2（基本保留，拟合期略放大后回到原值）。膝与踝两列不受影响。

三段各自的结论：

- **② 拟合一步就丢了膝的 31 % / 26 %**（62.1→42.9，28.0→20.8），髋也掉（左 49.9→30.6），
  右髋则略有放大（16.4→20.7），随后被 ③ 拉回到 17.2。
- **③ GMR 再丢 37 % / 40 %**（42.9→27.2，20.8→12.5），而**髋基本不动**（左 30.6→31.1）。
- **踝的路径没有被压缩**：99.7→105→153 mm。说明 ③ 的 IK 确实在匹配**脚的位置**，
  代价是把膝的旋转换到了髋和踝上。

两条快速排除：

- **不是阻尼**。把 `damping` 从 0.5 降到 0.05 重跑 GMR，膝振幅 27.2→27.6（+1.5 %）、髋 31.1→31.4。
  → **不要再调 damping。**
- **不是重采样**。参考 qpos 的膝角二阶差分平滑（均值 0.018°），没有 33 Hz 分段痕迹；
  33 Hz 对 1.75 s 周期最多削掉峰值 1–2°，不是 40 %。

## 3. 形态证据：模型和患者不是同一个人

| | 股骨 | 胫骨 | 合计 | 大腿:小腿 |
|---|---|---|---|---|
| 患者（拟合后的 SMPL-H） | 354 / 364 mm | 377 mm | 735–741 mm | 0.94 / 0.965 |
| MyoFullBody | 404 mm | 400 mm | **804 mm** | **1.011** |

模型腿长 +9 %，且 thigh:shank 比例相反。GMR 的 IK 目标是**连杆位置**，没有关节角项；
在腿长和比例都不同、脚的位置又被要求匹配的情况下，膝角必然被重新分配。

## 4. 纯幅值校准能补回来多少（实测上限）

用"每条腿自己的最小伸展帧"作零点（不需要静态试次），按 ROM 比例给参考一个增益：

| 侧 | C3D ROM | 参考 ROM | 需要增益 | 对齐后 RMSE | 加增益后 RMSE | 形状相关 |
|---|---|---|---|---|---|---|
| 左 | 62.1° | 27.2° | ×2.28 | 19.3° | **10.1°** | **+0.928** |
| 右 | 28.0° | 12.5° | ×2.25 | 10.9° | **7.6°** | **+0.463** |

- **左膝：一个增益就能把 RMSE 从 19.3° 降到 10.1°，形状相关 0.93** → 左膝只是幅值问题。
- **右膝：增益只把它从 10.9° 降到 7.6°，形状相关只有 0.46** → 右膝除了幅值，**时序/形状也已经错了**，
  光靠增益补不回来。

## 5. 具体改哪里（按代价从低到高）

### A. ③ 之后加逐关节幅值/偏置校准（最小改动，先做这个）

- 位置：`import_patient_c3d.py` 的 `canonicalize()` 之后、写缓存之前，或在 `traj` 对象上逐关节线性映射。
- 依据：每侧膝用"最小伸展帧"对齐 + ROM 比例增益（§4 已验证）。
- 验收：左膝 RMSE 19.3°→**≤10.5°**、形状相关保持 ≥0.90；右膝 RMSE ≤8°；
  **原有正确的东西不能坏**——踝幅度保持 ≥145 mm，步周期保持 1.75 s。

### B. ② 拟合补强（右膝形状只能在这里修）

- 位置：`c3d_pipeline.py:210-218` 的 `pose_body_prior_path` / `stage2_iters`。
- 现状：姿态先验文件缺失（许可资产），只有弱 L2 先验；这是右膝形状相关只有 0.46 的首要嫌疑。
- 改法（按顺序试，一次一项）：① 提供 `pose_body_prior.pkl`；② 把 `stage2_iters` 80→200；
  ③ 给 `LKNE/RKNE/LANK/RANK` 提高标记权重。**不要把 `stage1_iters` 当旋钮**——已试过 4→16，损失逐位相同。
- 验收：右膝振幅 28.0→**≥25°**、与 C3D 的形状相关 **≥0.8**；左髋保持 **≥40°**（拟合后现在 30.6°）。

### C. ③ GMR 的关节角分配（中等改动）

- 现状：IK 只匹配位置，没有关节角项；腿长差 9 %、thigh:shank 比例相反。
- 选项：换 `retargeting_method=smpl`（`fit_smpl_motion`，按关节角匹配）做一次对照；
  或给模型加腿长缩放。
- 验收：与 A 相同，但**A 通过后不必做 C**——先用 A 拿到可用的参考，把策略那条线跑通。

### D. 地面与时间对齐（小改，但必须做）

- `offset_to_ground=True` 用的是 GMR 包内**硬编码**的 ground offset（`retargeting.py`
  的函数注释已指出需改安装包 `motion_retarget.py`）。患者左趾只离地 26.5 mm，
  固定的地面偏移会把这种"拖行"抹平。改成用实测最低点对齐，或设 `offset_to_ground=False` 后自行对齐。
- 参考比 C3D 晚 **4 帧（0.04 s）**。目前这个偏移是评估脚本里搜出来的（`reference_layer_audit.py`
  的 `reference_offset_frames`），应在导入时就确定并写进缓存元数据。

## 6. 不要动的

| 项 | 结论 |
|---|---|
| `damping` 0.5→0.05 | 膝 +1.5 %，无意义（§2 已实测） |
| `target_fps` 30→100 | 33 Hz 对 1.75 s 周期最多削峰 1–2°，不是主因；优先级低于 A/B |
| `stage1_iters` | 4→16 已试过，损失逐位相同 |

## 7. 复现

```bash
# 三段幅度表、纯幅值校准上限、腿长对比
PYTHONPATH=external/MuscleMimic:scripts .venv-gmr/bin/python \
    scripts/retarget_stage_audit.py --out runs/reference_audit/retarget_stages

# 低阻尼对照（§2 的排除项；产物只写 C3D 缓存，不动 AMASS 缓存）
PYTHONPATH=external/MuscleMimic:scripts .venv-gmr/bin/python - <<'PY'
from pathlib import Path
from musclemimic.web_viewer.c3d_pipeline import retarget_c3d_to_trajectory
retarget_c3d_to_trajectory(
    c3d_path="artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/BWA6.c3d",
    model_name="MyoFullBody", retargeting_method="gmr", surface_model_type="smplh",
    gender="neutral", c3d_fit_model_path=str(Path.home() / ".musclemimic/smpl"),
    optimize_toes=True, stage1_iters=4, stage2_iters=80,
    gmr_config={"damping": 0.05},
    converted_c3d_name="Stroke50/TVC03/BWA6_d005")
PY

```

低阻尼产物在 `~/.musclemimic/caches/C3D/MyoFullBody/gmr/Stroke50/TVC03/BWA6_d005.npz`，
**没有**写进 AMASS 缓存，因此不影响现有回放与训练配置。
