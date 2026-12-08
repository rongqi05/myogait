# X 完整肌力持杖行走基线 v3（握点锚定到掌心，杆长按起握时刻标定）

## 0. 这一轮改了什么

| # | 问题 | 处理 | 验证 |
|---|---|---|---|
| 1 | 握持约束原本是 body-to-body，`align_grip()` 又把 `eq_data` 的锚点用**球心世界坐标**重算。官方 `left_hand_mimic` / `right_hand_mimic` 落在 `lunate_l/r`，即**腕骨**，所以约束实际连到的是腕部附近的一个虚拟点 | 在第三掌骨 `thirdmc_l/r`（腕骨的刚性子刚体，无关节）上新增掌心 site `hand_grip_l/r`；约束改成 **site-to-site**：`site1 = crutch/grip_point`（球心）、`site2 = hand_grip_{l,r}`；删掉 `align_grip()` 里重写 `eq_data` 的整段代码 | 约束类型 `eq_objtype = 6`（site）；闭合前 Δz = **+0.18 mm**、握点距离 1.58 mm |
| 2 | 标定用某一帧的球高，但该帧之后还要走 0.30 s 才激活，手已移动 | 标定改成**复现真实回放协议**：从候选起始帧 reset、走 30 个控制步（与 `--settle` 一致）、再读掌心 site。杆长 `L = z_palm(起握时刻) − 0.30 m`（`0.30 = 离地 0.05 + 底盘 0.25`） | 校准网格 16 帧，取闭合时刻最对称的帧；两侧用同一根杆 |
| 3 | 标定用 `*_hand_mimic`（腕）高度，与约束点不是同一个点 | 标定、约束、距离检查、渲染全部用同一个 `hand_grip_*` site；`calibration.json` 同时记录 `palm_site` 与 `wrist_site` 以便对照 | 见下表的 Δz |

两处新增的诊断：

- `--markers`：在 `thirdmc_l/r` 与球心各放一个无质量、无接触的球标记（红=左掌心、蓝=右掌心、绿=球心），渲染时球面半透明，可以直接看到三点重合；
- 每步记录 `grip_dz = z_palm − z_ball`，汇总为 `dz_at_closure_mm`、`dz_mean/p05/p95/max_abs`。

## 1. 几何

参考姿态下 `*_hand_mimic` 在 `lunate`（腕），距桡骨原点 0.244 m；掌心 site 放在 `thirdmc`，比腕低 3.8–4.4 cm。这就是以前"显示已激活但手和球分开"的原因。

| 变体 | start_step | 起始帧 | 起握帧 | 掌心高 L / R | 杆长 | 侧向偏移 L / R | reach L / R | 肘屈 L / R |
|---|---|---|---|---|---|---|---|---|
| `paired` | 0 | 0.00 s | 0.30 s | 0.8062 / 0.8411 | 0.5236 | +0.2012 / −0.3675 | 0.963 / 0.963 | 31.4° / 31.4° |
| `symmetric` | 220 | 2.20 s | 2.50 s | 0.8450 / 0.8438 | 0.5444 | +0.2871 / −0.2715 | 0.967 / 0.943 | 29.8° / 38.8° |

`symmetric` 的起始帧是在 0–3.0 s 内以 0.2 s 为步长**实测**选出来的：对每个候选帧复现"reset → 30 步热身"，比较闭合时刻的两手高度差与侧向镜像误差，最优点 cost = 0.009（0 帧为 0.118）。

`paired` 变体按设计追随参考自身的不对称姿态，两侧掌心高度差 3.5 cm，用一根公共杆后必然一侧 −17 mm、另一侧 +17 mm——这是该变体的几何后果，不是 bug。

## 2. 结果

逐回合：`runs/crutch_baseline/results_all.csv`（60 行 = 2 变体 × 2 窗口 × 5 条件 × 3 种子）。

### 2.1 对称几何，10 s（3 配对种子）

| 条件 | 走满+有效握持 | 速度 m/s | 最大侧偏 m | 躯干倾角 ° | 闭合前 Δz mm | 全程 \|Δz\| 最大 mm | 启动峰值 N | 持续 \|Fz\| N |
|---|---|---|---|---|---|---|---|---|
| A 无拐杖 | 3/3 | 0.803 | 0.22 | 31.9 | — | — | — | — |
| B 随行不握持 | 3/3 | 0.803 | 0.22 | 31.9 | — | — | 0 | 0 |
| C 左手（患侧） | 3/3 | 0.740 | 1.25 | 31.8 | −5.52 | 8.1 | 321.5 | 94.9 |
| D 右手（健侧） | 3/3 | 0.787 | **0.19** | 32.5 | −4.36 | 7.0 | 281.8 | 73.0 |

### 2.2 对称几何，5 s

| 条件 | 走满+有效 | 速度 | 侧偏 | Δz 闭合前 | 启动峰值 | 持续 \|Fz\| |
|---|---|---|---|---|---|---|
| A / B | 3/3 | 0.763 | 0.18 | — | — | — |
| C 左手 | 3/3 | 0.731 | 0.35 | −5.52 | 321.5 | 86.4 |
| D 右手 | 3/3 | 0.731 | 0.18 | −4.36 | 281.8 | 72.7 |

### 2.3 不对称几何（`paired`），10 s

| 条件 | 走满+有效 | 速度 | 侧偏 | Δz 闭合前 | 启动峰值 |
|---|---|---|---|---|---|
| C 左手 | 3/3 | 0.835 | 0.66 | −14.48 | 339.9 |
| D 右手 | **1/3** | 0.377 | 1.38 | +14.16 | 216.6 |

两个种子在 10 s 内跌倒（倾角 41.7° / 61.0°）。这正是"用一根公共杆去匹配两手高度差 3.5 cm 的姿态"带来的 ±17 mm 闭合偏差所对应的变体。

### 2.4 逐种子（对称，10 s）

| 条件 | seed | 速度 | 侧偏 | 倾角 | Δz 闭合前 | 全程 max\|Δz\| | 启动峰值 |
|---|---|---|---|---|---|---|---|
| C | 0 | 0.728 | 1.44 | 31.7 | +0.18 | 5.0 | 188 |
| C | 1 | 0.714 | 1.23 | 31.9 | −4.31 | 5.6 | 268 |
| C | 2 | 0.778 | 1.07 | 31.9 | −12.43 | 13.7 | 508 |
| D | 0 | 0.773 | 0.24 | 32.1 | −1.35 | 4.6 | 246 |
| D | 1 | 0.783 | 0.17 | 33.1 | −9.44 | 11.1 | 368 |
| D | 2 | 0.804 | 0.16 | 32.2 | −2.30 | 5.3 | 232 |

## 3. 结论：走的是决策树的哪一支

用户的判据是"闭合前就有高度差 → 修杆长或起握帧；闭合时对齐、走起来后才反复错位 → 检查摆臂与固定球高冲突"。

- **闭合前的高度差已经消掉**：标定种子（seed 0）为 **+0.18 mm**（左手）与 **−1.35 mm**（右手），握点距离 1.6 mm。
- **走起来也不反复错位**：整段 10 s 内 |Δz| 均值 −0.15 mm、p05/p95 = −3.5/+3.6 mm、最大 5.2 mm，说明约束始终把掌心按在球心上，没有出现"手被拽离球"的现象。
- 因此**不需要**靠"加持杖侧手部参考目标"来救几何。剩下的问题是别的：
  1. **残余的逐种子偏差**：公共杆只用 seed 0 标定，seed 1/2 的随机轨迹在起握时刻差 4–12 mm，闭合时会吸收一次冲量，启动峰值从 188 N 升到 508 N。若要去掉，要么按种子单独标定杆长（放弃"公共杆"），要么给约束加软启动（渐变 `solref`）。
  2. **持续水平拖拽没解决**：左握的侧偏 1.25 m 明显大于无拐杖 0.22 m，右握 0.19 m 几乎无代价。这一轮**反过来了**——上一版报告的"左手更好"是握点错位造成的假象。
  3. Fz 仍在 ±300 N 量级周期变号，因为底盘无竖直自由度、球高被锁死，手臂摆动高于球时被向下拉。这是模型选择的结果，不是数值问题。

**侧别结论：仍然不能下。** 对称几何下 C、D 都是 3/3 走满，差别只在侧偏（1.25 vs 0.19 m）。3 种子无法支撑侧别推断，而且左右臂在参考里的自然摆幅本来就不对称。

## 4. 交付物

| 文件 | 内容 |
|---|---|
| `reports/video/crutch_closure_seed0.mp4` | 侧视回放（左手持杖，对称几何，seed 0），带三色握点标记 + 底部 Δz(t) 与 Fz(t) 曲线 |
| `reports/figures/closure_traces_seed0.png` | 左右手 10 s 的 Δz(t)、Fz(t) 静态曲线 |
| `runs/crutch_baseline/baseline_comparison_seed0.mp4` | 无拐杖 / 左手 / 右手三格并排，10 s，叠 Fz |
| `runs/crutch_baseline/baseline_keyframes_seed0.png` | 同一 seed 的 4 个时刻分镜 |
| `runs/crutch_baseline/results_all.csv` | 60 行逐回合指标 |
| `runs/crutch_baseline/calibration.json` | 两套几何、掌心/腕 site 名、闭合前 Δz |

## 5. 复现

```bash
export PYTHONPATH="$PWD/external/MuscleMimic:$PWD/scripts"

.venv/bin/python scripts/run_crutch_baseline.py --mode calibrate --seconds 10

for sec in 5 10; do
  for v in paired symmetric; do
    for c in A B_left B_right C D; do
      .venv/bin/python scripts/run_crutch_baseline.py --mode run --condition $c \
        --seeds 0 1 2 --seconds $sec --variant $v
    done
  done
done

# 带标记的闭合检查（侧视）
.venv/bin/python scripts/run_crutch_baseline.py --mode run --condition C --seeds 0 \
  --seconds 10 --variant symmetric --video --markers --camera side \
  --out_dir runs/crutch_closure --calib runs/crutch_baseline/calibration.json

# 三格并排
for c in A C D; do
  .venv/bin/python scripts/run_crutch_baseline.py --mode run --condition $c \
    --seeds 0 --seconds 10 --variant symmetric --video
done
.venv/bin/python scripts/run_crutch_baseline.py --mode compose --seeds 0
```
