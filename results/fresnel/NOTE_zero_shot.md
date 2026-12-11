# Fresnel 零样本探针：结论与证据（2026-12-08）

## 探针状态

`code/eval/fresnel_zero_shot.py` 已跑通，BP 实现与训练口径逐位对齐：

- 自检：`bp_raw()` 与 `train_run.BackProjector` 在同一合成样本上复相关系数 1.000，
  p99 分别为 109.53 与 109.53（输入为已标定场 `chi_cal`，再乘 `scale` 后与训练一致）。
- 训练口径确认：`bp_input = BP_raw(es_cal) * scale^2 / ref`，`scale = 11.2808`，
  `ref = 24.674`。原因是 dataset 已乘一次 `scale`，`BackProjector` 内部再乘一次。
- 幻影几何：实测数据的接收环角度参考系相对模型网格转了 90 度。按 BP 与 GT 的
  相关扫描，FoamDielExt 在 −90 度处相关 0.70，FoamDielInt 0.76，故 GT 的
  中心间距建在网格第一轴（模型 x 轴）上，caption 相应写成“center and the right middle”。

## 实测零样本结果（TM，4 GHz，`meas` 标定：Es/|Einc|）

| 幻影 | A（无文本） | B（文本） | 增益 |
|---|---|---|---|
| FoamDielExt | 0.9700 | 0.9842 | −1.5% |
| FoamDielInt | 1.0504 | 1.0661 | −1.5% |
| FoamTwinDiel | 0.9270 | 0.9344 | −0.8% |

NMSE 约等于 1，意味着输出与“预测全零”同级，重建未成立，语义条件也没有正增益。

## 合成对照：问题在几何，不在实测噪声

用同一套 Fresnel 几何（接收环 22.3 波长，8 视角 × 241 接收机）以 Born 正演
生成干净的 Escat，再走同一条 重采样 → BP → 模型 的链路：

| 频率 | BP 与 GT 相关 | A | B |
|---|---|---|---|
| 3 GHz | 0.69 | 0.99 | 0.99 |
| 4 GHz | 0.71 | 0.78 | 0.79 |

BP 已经把目标放到了正确位置，相关 0.7，模型仍然重建失败。因此瓶颈不是测量噪声、
也不是入射场标定，而是训练几何（2 波长环、16 视角 × 32 接收机）与实测几何
（22.3 波长环、8/18 视角 × 241 接收机）之间的域差。解码器对 BP 做了 4 倍池化，
位置信息主要靠测量编码器提供，而测量编码器没有见过这种远场采样。

## 结论

在当前权重上，Fresnel 零样本验证不成立，不能作为论文的第三条提分证据。
若要保留这条路，必要前提是在实测几何下重建训练集并重训，工作量相当于新做一组
主实验，与“不为论文大规模新增实验”的约束冲突。

## 可复现入口

```
python code/eval/fresnel_zero_shot.py --targets FoamDielExt FoamDielInt FoamTwinDiel --freq 4
```

依赖 `FRESNEL_CODE`（默认指向标定项目的 `01_code`）读取 `.exp` 文件。
