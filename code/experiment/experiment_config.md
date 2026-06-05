# 实验配置表：Thompson Sampling for Zero-Inflated Count Outcomes

## 论文实验总览

本论文包含 4 组实验，对应 Figures 2-6：

| 实验 | 论文图号 | 目的 | 数据来源 |
|------|---------|------|---------|
| 合成模拟 | Fig 2, 3 | 在可控环境下比较 5 种 TS 算法的 regret | 人工生成 |
| MCMC 对比 | Fig 4 | 比较 Laplace 近似与 MCMC 的速度和精度 | 人工生成 |
| Real-data 模拟 | Fig 5 | 在真实用户参数下评估算法 regret | Drink Less MRT 数据 |
| Off-policy 评估 | Fig 6 | 直接在真实数据上评估算法的 reward 提升 | Drink Less MRT 数据 |

---

## 参数含义详解

### 通用参数

| 参数 | 含义 | 说明 |
|------|------|------|
| **T** | 时间步数 (time horizon) | 每个 bandit 问题运行的总决策轮数。更多步数→算法有更多学习机会→regret 曲线更完整 |
| **K** | 臂数 (number of arms) | 每步可选择的行动数。K=20（合成）, K=2（real-data，发/不发通知） |
| **d** (num_cov) | 协变量维度 | 上下文特征的维数。d=4（合成）, d=7（real-data） |
| **S** | Monte Carlo 重复次数 | 用不同随机种子独立重复整个实验 S 次，取平均以消除随机噪声。S 越大→置信区间越窄 |
| **T.init** | 探索期 | 前 T.init 步随机选臂（纯探索），之后开始用 TS 策略（探索+利用） |
| **alpha** | 探索参数 | 控制 Thompson Sampling 的探索程度，α=1 为标准 TS |
| **n_samples** | MC 采样数 (仅 ZIP/ZINB) | `apply_ZIP`/`apply_ZINB` 中用于估计选臂概率的 MC 采样次数。原值 10000，降低到 500 可获 47x 加速 |

### 环境参数 (合成模拟)

| 参数 | 含义 | 说明 |
|------|------|------|
| **ω (omega/gam)** | 过度离散参数 | NB 分布的 gamma 混合参数。ω=∞ 退化为 Poisson，ω 越小→过度离散越严重 |
| **零膨胀** | 是否有结构性零 | Settings 1-4 无零膨胀（OP），Settings 5-8 有零膨胀（ZIOP） |
| **β₀, γ₀** | 真实参数 | β₀ 控制 Poisson 均值（count 部分），γ₀ 控制零膨胀概率（zero 部分）。从 N(0,I) 采样后归一化 |

### Real-data 特有参数

| 参数 | 含义 | 说明 |
|------|------|------|
| **N** | 用户数 | Drink Less 研究中的用户数，每个用户有独立的 bandit 问题。N=349 |
| **lambda** | 岭惩罚系数 | Laplace 近似中的正则化参数，λ=1 |
| **p_min, p_max** | 概率裁剪边界 | 限制随机化概率在 [p_min, p_max] 内。标准 regret: [0,1]，clipped: [0.01, 0.99] |
| **prior_type** | 先验类型 | "historical"=从 secondary arms 数据估计先验，"non-informative"=零向量 |

---

## 8 个合成模拟 Settings

| Setting | 名称 | 零膨胀 | 过度离散 | ω 值 | 数据生成分布 | 论文图号 |
|---------|------|--------|---------|------|-------------|---------|
| 1 | Poisson | 无 | 无 | ∞ | Poisson(exp(x'β)) | Fig 2 左上 |
| 2 | OP_low | 无 | 低 | 25 | NB(exp(x'β), ω=25) | Fig 2 右上 |
| 3 | OP_moderate | 无 | 中 | 1 | NB(exp(x'β), ω=1) | Fig 2 左下 |
| 4 | OP_high | 无 | 高 | 0.25 | NB(exp(x'β), ω=0.25) | Fig 2 右下 |
| 5 | ZIP | 有 | 无 | ∞ | ZIP(exp(x'β), σ(x'γ)) | Fig 3 左上 |
| 6 | ZIOP_low | 有 | 低 | 25 | ZINB(exp(x'β), σ(x'γ), ω=25) | Fig 3 右上 |
| 7 | ZIOP_moderate | 有 | 中 | 1 | ZINB(exp(x'β), σ(x'γ), ω=1) | Fig 3 左下 |
| 8 | ZIOP_high | 有 | 高 | 0.25 | ZINB(exp(x'β), σ(x'γ), ω=0.25) | Fig 3 右下 |

---

## 5 种算法

| 算法 | 模型假设 | 更新方式 | 适用场景 |
|------|---------|---------|---------|
| **TS-Poisson** | Poisson GLM | Laplace 近似 | 无过度离散、无零膨胀 |
| **TS-NB** | Negative Binomial GLM | Laplace 近似 | 有过度离散 |
| **TS-ZIP** | Zero-Inflated Poisson | Laplace 近似 (β+γ) | 有零膨胀、无过度离散 |
| **TS-ZINB** | Zero-Inflated NB | Laplace 近似 (β+γ+r) | 有零膨胀+过度离散 |
| **Linear TS (log)** | 线性模型 (log 变换) | 直接后验更新 | 基准方法 |

Figure 4 额外包含上述前 4 种算法的 MCMC 版本（用 brms 替代 Laplace 近似）。
Figure 5-6 额外包含 **Static** (固定 p=0.6 的均匀策略) 作为基准。

---

## 实验配置对比表

### 实验 1：合成模拟 (Figures 2 & 3)

| 参数 | 论文配置 | 我们的配置 | 说明 |
|------|---------|----------|------|
| T (时间步数) | 1000 | **1000** | 与论文一致 |
| K (臂数) | 20 | **20** | 与论文一致 |
| d (协变量维度) | 4 | **4** | 与论文一致 |
| S (重复次数) | 200 | **20** | 缩减 10x，CI 宽约 3.2x |
| T.init (探索期) | 20 | **20** | 与论文一致 |
| alpha | 1 | **1** | 与论文一致 |
| Settings | 1-8 | **1-8** | 与论文一致 |
| 并行 | - | **8 cores** | 8 settings 并行 |
| **预计耗时** | - | **~15 分钟** | |

**脚本**: `code/simulation/run_simulation.R`
**输出**: `output/simulation/`

### 实验 2：MCMC 对比 (Figure 4)

| 参数 | 论文配置 | 我们的配置 | 说明 |
|------|---------|----------|------|
| Setting | 7 (ZIOP_moderate) | **7** | 与论文一致 |
| T | 200 | **200** | 与论文一致 |
| K | 20 | **20** | 与论文一致 |
| d | 4 | **4** | 与论文一致 |
| S | 200 | **20** | 缩减 10x，MCMC 太慢 |
| T.init (Laplace) | 20 | **20** | 与论文一致 |
| brms chains | 4 | **4** | 与论文一致 |
| brms iter | 2000 | **500** | 缩减 4x，1000 有效样本足够抽 1 个后验样本 |
| 算法数量 | 8 (4 Laplace + 4 MCMC) | **8** | 与论文一致 |
| **预计耗时** | - | **~3.3 小时** | 20 reps / 8 cores = 3 轮，每 rep ~1.1h（iter=500） |

**脚本**: `code/simulation/run_mcmc_comparison.R`
**输出**: `output/mcmc_comparison/`

### 实验 3：Real-Data 模拟 (Figure 5)

| 参数 | 论文配置 | 我们的配置 | 说明 |
|------|---------|----------|------|
| N (用户数) | 349 | **100** | 随机采样 100 名用户，缩减 3.5x |
| T (每用户步数) | 200 | **200** | 与论文一致 |
| S (重复次数) | 100 | **20** | 缩减 5x |
| K (臂数) | 2 | **2** | 与论文一致（发/不发通知） |
| d (协变量维度) | 7 | **7** | 与论文一致 |
| n_samples (ZIP/ZINB MC) | 10000 | **500** | 缩减 20x，47x 加速 |
| lambda | 1 | **1** | 与论文一致 |
| p_min, p_max | 0, 1 (standard) | **0, 1** | 与论文一致 |
| prior_type | historical (brms) | **historical** | 与论文一致，从辅助数据拟合先验 |
| 环境参数 | brms MAP 估计 | **brms MAP (iter=500)** | 与论文一致，per-user brms 拟合 |
| 环境类型 | NB + ZINB | **NB + ZINB** | 与论文一致，两种各跑一遍 |
| 算法数量 | 6 (5 TS + Static) | **6** | 与论文一致 |
| **预计耗时** | - | **~6 小时** | 100用户×200步×apply_ZIP/ZINB |
| **前置：环境拟合** | - | **~45 分钟** | 100用户×brms MAP(iter=500)，NB ~22min + ZINB ~22min |
| **前置：先验拟合** | - | **~3 分钟** | 6 个群体模型 |

**脚本**: `code/analysis/real_data_simulation.R`
**输出**: `output/analysis/`

### 实验 4：Off-Policy 评估 (Figure 6)

| 参数 | 论文配置 | 我们的配置 | 说明 |
|------|---------|----------|------|
| N (用户数) | 349 | **100** | 随机采样 100 名用户，缩减 3.5x |
| T (每用户步数) | 30 | **30** | 与论文一致 |
| S (Bootstrap 次数) | 200 | **20** | 缩减 10x |
| K | 2 | **2** | 与论文一致 |
| d | 7 | **7** | 与论文一致 |
| n_samples | 10000 | **500** | 与 real-data 一致 |
| p_min, p_max | 0.01, 0.99 | **0.01, 0.99** | 与论文一致 (clipped) |
| prior_type | historical | **historical** | 与论文一致 |
| 算法数量 | 7 (5 TS + linearTS_nolog + Static) | **7** | 与论文一致 |
| **预计耗时** | - | **~25 分钟** | 100用户×T=30 短很多 |

**脚本**: `code/analysis/off_policy_eval.R`
**输出**: `output/analysis/`

---

## 与论文差异的影响分析

| 差异项 | 对结果的影响 |
|--------|-----------|
| S: 200→20 | CI 宽 3.2x，个别算法排名可能有噪声，但趋势可辨识 |
| n_samples: 10000→500 | ZIP/ZINB 选臂概率估计的方差增大 √(10000/500)=4.5x，但不影响平均表现 |
| brms iter: 2000→500 | 有效样本 4000→1000，每次 fit 仅抽 1 个后验样本，1000 个候选绰绰有余 |
| MCMC S: 200→20 | CI 宽 3.2x，与合成模拟一致 |
| N: 349→100 | 随机采样 100 名用户。每个用户独立的 bandit 问题，减少用户数不影响单用户 regret 趋势，仅减少跨用户平均的统计功效 |

---

## 总耗时估计

| 阶段 | 实验 | 耗时 | 可并行 |
|------|------|------|--------|
| 1 | 合成模拟 (Fig 2-3) | ~15 分钟 | 是 |
| 2a | MCMC 对比 (Fig 4) | ~3.3 小时 | 是 |
| 2b | Off-Policy (Fig 6) | ~25 分钟 | 是 |
| 3 | Real-Data (Fig 5) | ~6 小时 | 是 |

所有阶段之间互不依赖，可以**全部并行启动**。

**总挂钟时间（全部并行）：~6.75 小时**（前置环境拟合 ~45min + Real-Data ~6h）

---

## 输出文件清单

完成后应产生以下文件：

```
output/simulation/
  setting_{01-08}_*_raw.csv          # 8 settings 原始数据
  setting_{01-08}_*_summary.csv      # 8 settings 汇总
  setting_{01-08}_*_regret.png       # 8 settings 单图
  figure2_OP.pdf                     # 论文 Figure 2
  figure3_ZIOP.pdf                   # 论文 Figure 3
  final_regret.csv                   # 所有 settings 最终 regret

output/mcmc_comparison/
  {normalNB,laplacePoisson,ZIP,ZINB}_{1-20}.RData          # Laplace 结果
  {normalNB,laplacePoisson,ZIP,ZINB}_mcmc_{1-20}.RData     # MCMC 结果
  mcmc_consolidated.RData            # 汇总
  figure4_mcmc.pdf                   # 论文 Figure 4

output/analysis/
  real_data_sim_NB_standard_rep{1-20}.RData      # NB 环境结果
  real_data_sim_ZINB_standard_rep{1-20}.RData     # ZINB 环境结果
  consolidated_NB_standard.RData                  # NB 汇总
  consolidated_ZINB_standard.RData                # ZINB 汇总
  off_policy_eval_rep{1-20}.RData                 # off-policy 结果
  est_reward_matrix.rds                           # off-policy 汇总
  figure5_real_data.pdf                           # 论文 Figure 5
  figure6_offpolicy.pdf                           # 论文 Figure 6
```
