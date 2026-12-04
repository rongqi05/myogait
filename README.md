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

20 s 的“不跌倒”和“沿直线保持在阈值内”分别统计。当前 0.35 m 侧偏上限是本仓库预设的工程验收线，尚未用临床数据确定。上表的连续行走与减力实验采用不同参考，数值不能作为同一组配对比较。减力后尚未训练适应策略；跌倒结果反映冻结正常策略受到损伤参数扰动后的反应，不能直接称为偏瘫步态。

实验报告和逐种子表已从仓库移除。运行时产生的轨迹和汇总保存在本地 `runs/`；验收参数与指标定义见 [`configs/eval_walk.json`](configs/eval_walk.json)。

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
`reports/video/crutch_closure_seed0.mp4`，Δz/Fz 曲线在 `reports/figures/closure_traces_seed0.png`；
三格并排与分镜在 `runs/crutch_baseline/`（均未提交）。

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

## 接下来的实验

两条线现在都能跑通，但都还没到"能回答毕业设计问题"的程度。分开列，避免混在一起推进。

### 患者数据线

冻结策略已经能在患者参考上稳定走完整个片段（3/3，`clip_end`），所以接入本身不再是阻塞点。剩下的是
"参考可不可信"和"策略该怎么适应"两件事：

1. **逐帧标记点残差**（①b ↔ ②）：判定重定向是否失真的最直接指标。本轮只比了单一关节角，而层 ① 的
   导出通道与标记几何本身就互相矛盾（膝屈最小值 3.5° vs 21°），所以偏置幅度有 +24° 和 +7° 两个值，未裁决。
2. **姿态先验**：本地缺 MoSh++ 的 `pose_body_prior.pkl`（许可资产），Stage I/II 只有弱 L2 先验；
   SMPL 拟合本身左右膝最小屈曲就有 54°/45°，这部分无法被先验抑制。`stage1_iters` 4 → 16 已试过、
   损失逐位相同，说明不是迭代预算问题。
3. **扩大样本**：本轮只有 1 名患者 1 条试次 2 个患侧周期。用 `--screen` 对 47 名可评分受试者排序后，
   患侧/健侧曲线分离度（`|corr(C3D, Pside) − corr(C3D, Nside)|`）中位数只有 0.165，仅 10 名超过 0.5；
   TVC03 排第 7（0.616），是可用样本之一但不是唯一或最好的。下一名患者应从这 10 名里挑，
   并在导入前重跑相关性核对。TVC03 的健侧膝只屈到 15°（50 例中仅 5 例 < 25°），属非典型病例。
4. **策略适应**：③ 保持节律（膝角相关 0.77）但每周期伸到 0°，走的是自己的直腿步态。要让它跟住患者的
   屈膝步态，需要微调；按前几轮的经验，先确认参考可信再动策略，否则分不清是参考错还是训练错。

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
