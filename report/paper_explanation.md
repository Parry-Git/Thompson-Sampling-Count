# Thompson Sampling for Zero-Inflated Count Outcomes 论文详解

> 论文全称：*Thompson Sampling for Zero-Inflated Count Outcomes with an Application to the Drink Less Mobile Health Study*
> 发表于 The Annals of Applied Statistics, 2025, Vol. 19, No. 2, 1403–1425
> 作者：Xueqing Liu, Nina Deliu, Tanujit Chakraborty, Lauren Bell, Bibhas Chakraborty

---

## 目录

1. [从一个生活场景说起](#1-从一个生活场景说起)
2. [正式的问题定义：什么是上下文老虎机？](#2-正式的问题定义什么是上下文老虎机)
3. [Drink Less 研究：论文的现实背景](#3-drink-less-研究论文的现实背景)
4. [为什么需要新方法？——计数数据的挑战](#4-为什么需要新方法计数数据的挑战)
5. [基础知识回顾：四种计数回归模型](#5-基础知识回顾四种计数回归模型)
6. [Thompson Sampling 原理](#6-thompson-sampling-原理)
7. [TS-Count：本文核心算法](#7-ts-count本文核心算法)
8. [Laplace 近似：让算法跑得更快](#8-laplace-近似让算法跑得更快)
9. [性能指标：怎么衡量算法好不好？](#9-性能指标怎么衡量算法好不好)
10. [理论保障：Regret 上界](#10-理论保障regret-上界)
11. [模拟实验设计与结果](#11-模拟实验设计与结果)
12. [Drink Less 实际应用](#12-drink-less-实际应用)
13. [论文局限性与未来方向](#13-论文局限性与未来方向)
14. [总结：一张图看懂全文](#14-总结一张图看懂全文)

---

## 1. 从一个生活场景说起

想象你是一个手机健康App的开发者。你的App帮助用户减少饮酒。每天晚上8点，你可以选择给用户推送一条提醒通知，也可以选择不推送。你的目标是：**让用户尽可能多地打开App、浏览健康内容**（用"屏幕浏览次数"来衡量用户参与度）。

但问题来了：

- **不同用户的反应不同**：有人看到通知会打开App，有人直接忽略
- **同一个用户在不同情境下的反应也不同**：周末和工作日不一样，情绪好坏也有影响
- **你一开始不知道什么策略最好**，只能边试边学

这就是一个**在线决策问题**：你需要在"利用已知最优策略"和"探索未知可能更好的策略"之间取得平衡。这正是**上下文老虎机（Contextual Bandit）** 问题的经典场景。

而更具挑战性的是，你观测到的结局数据——"屏幕浏览次数"——是一个**计数值**（0次、1次、2次、……），而且：
- **大量用户在8-9pm根本没打开App**（结局=0），形成"零膨胀"
- **少数用户打开了很多次**（结局=20+），分布高度右偏

这篇论文要解决的就是：**在这种零膨胀的计数数据场景下，如何设计高效的在线决策算法？**

---

## 2. 正式的问题定义：什么是上下文老虎机？

### 2.1 老虎机问题的直觉

"老虎机（Bandit）"这个名字来源于赌场的老虎机。想象你面前有 $K$ 台老虎机，每台的中奖概率不同但你不知道具体数值。你有 $T$ 次拉杆的机会，目标是让总奖金最大化。

- 如果你一直拉目前看起来最好的那台（**利用 exploitation**），可能会错过实际更好的机器
- 如果你花太多时间尝试不同的机器（**探索 exploration**），又会浪费很多次机会在差的机器上

这就是经典的**探索-利用困境（exploration-exploitation tradeoff）**。

### 2.2 上下文老虎机

"上下文（Contextual）"的含义是：每次决策时，你还能观察到一些**背景信息（context）**。

回到App的例子：
- **决策时刻** $t = 1, 2, \ldots, T$（每天晚上8点就是一个决策时刻）
- **上下文** $X_t$：当前用户的信息，如年龄、性别、AUDIT评分（酒精依赖程度）、今天是星期几、昨天的浏览次数等
- **可选动作** $A_t \in \{1, 2, \ldots, K\}$：可选择的干预类型。在Drink Less中简化为 $K=2$（推送/不推送）；论文的通用框架支持 $K \geq 2$
- **结局** $Y_t$：执行动作后观测到的结果（屏幕浏览次数），是非负整数

### 2.3 形式化表述

设 $\phi(A_t, X_t) \in \mathbb{R}^d$ 为**特征向量**，它是动作 $A_t$ 和上下文 $X_t$ 的函数。通常包括：
- 上下文本身 $X_t$
- 干预的指示变量
- 上下文与干预的交互项

**目标**：设计一个策略（policy），在每个时刻 $t$ 根据历史数据 $D_t = \{(X_i, A_i, Y_i)\}_{i < t}$ 和当前上下文 $X_t$，选择动作 $A_t$，使得累积的期望结局最大化（等价于使累积 regret 最小化）。

---

## 3. Drink Less 研究：论文的现实背景

### 3.1 Drink Less App

Drink Less 是一款针对英国成人的行为改变App，目标是帮助高风险饮酒者减少酒精摄入。这个App属于**移动健康（mHealth）** 干预的范畴。

### 3.2 微随机试验（MRT）设计

为了科学地评估推送通知的效果，研究者设计了一个**微随机试验（Micro-Randomized Trial, MRT）**：

- **参与者**：349名，AUDIT评分 $\geq 8$（即存在酒精问题风险），年满18岁，居住在英国
- **试验期**：30天
- **每天的随机化**：每天晚上8点，每位参与者被随机分配：
  - 60%的概率 → 收到推送通知
  - 40%的概率 → 不收到推送通知
- **收集的上下文信息**：
  - 基线变量：年龄、AUDIT评分、性别、职业类型
  - 时变变量：星期几、昨天的屏幕浏览次数等
- **近端结局（Proximal Outcome）**：晚8点到9点之间的**屏幕浏览次数**

### 3.3 为什么选择"屏幕浏览次数"作为结局？

在mHealth研究中，最终目标（**远端结局 distal outcome**）是减少饮酒量。但饮酒量难以实时衡量，所以研究者选择了一个可以即时观测的**近端结局**——用户与App的互动深度。逻辑链条是：

```
推送通知 → 用户打开App浏览内容 → 获得健康知识/自我监控 → 长期减少饮酒
         ↑                        ↑
    近端结局（可观测）          远端结局（最终目标）
```

### 3.4 数据的关键特征

从论文 Figure 1 的分布图可以观察到：

```
屏幕浏览次数的分布：

次数:  0    1    2    3    4    5    6    7   8+
频率:  ████████████████████████████████
       ████████
       ████
       ██
       █
       █
       ▪
       ▪
       ▪                                ← 极少数高值

特征：
• 大量的0（很多人根本没打开App）
• 高度右偏
• 方差 >> 均值（过度离散）
• 远离正态分布
```

这三个特征——**零膨胀、过度离散、非正态**——正是论文方法论创新的出发点。

---

## 4. 为什么需要新方法？——计数数据的挑战

### 4.1 现有方法的问题

在论文之前，上下文老虎机领域最常用的算法是**Linear Thompson Sampling**，它假设结局服从正态分布。为了处理计数数据，通常的做法是：

$$Y_t \text{（计数数据）} \longrightarrow \log(Y_t + c) \text{（对数变换后当正态处理）}$$

这个做法有几个明显问题：

**问题1：信息损失**

```
原始数据:  0, 0, 0, 1, 0, 3, 0, 0, 15, 0
log变换后:  -2.3, -2.3, -2.3, 0, -2.3, 1.1, -2.3, -2.3, 2.7, -2.3
                                                     （加了0.1再取log）
```

大量的0被映射到同一个负数，失去了"是结构性零还是随机零"的区分能力。

**问题2：模型假设不匹配**

正态分布是连续的、对称的、支撑在 $(-\infty, +\infty)$ 上。而计数数据是离散的、右偏的、支撑在 $\{0, 1, 2, \ldots\}$ 上。强行用正态模型拟合会导致估计偏差。

**问题3：忽略了数据生成机制**

计数数据中的0可能来自两种不同的机制：
- **结构性零（structural zero）**：用户根本不会在这个时段打开App（比如正在睡觉）
- **抽样零（sampling zero）**：用户可能打开App，但这次碰巧没打开

零膨胀模型可以区分这两种机制，但log变换的Linear TS做不到。

### 4.2 现有理论的空白

- 广义线性Bandit的理论研究主要集中在logistic bandit（二元结局），对count结局的系统研究很少
- 负二项回归、ZIP、ZINB等模型不属于标准的广义线性模型框架，它们的bandit版本没有现成的regret bound
- mHealth领域虽然有一些TS的应用（如Trella et al. 2022），但缺乏理论性质的分析

### 4.3 本文的贡献定位

```
已有工作                          本文贡献
─────────────────────────────────────────────────────
Linear TS（正态假设）   →   TS-Poisson, TS-NB（指数族）
无零膨胀处理            →   TS-ZIP, TS-ZINB（零膨胀模型）
缺乏理论分析            →   Bayesian + Frequentist regret bounds
MCMC采样（慢）          →   Laplace近似（快，适合在线场景）
纯模拟评估              →   模拟 + 真实数据off-policy评估
```

---

## 5. 基础知识回顾：四种计数回归模型

在理解论文的算法之前，先回顾四种离线的计数回归模型。这些是算法的"建模引擎"。

### 5.1 Poisson 回归

**最简单的计数模型**。假设结局 $Y_t$ 服从 Poisson 分布：

$$\Pr(Y_t = y \mid A_t, X_t) = \frac{e^{-\mu_t} \cdot \mu_t^{\,y}}{y!}, \quad y = 0, 1, 2, \ldots$$

其中**条件均值**通过对数链接函数建模：

$$\mu_t = \exp\!\bigl(\phi(A_t, X_t)^\top \beta^*\bigr)$$

**关键性质**：
- 均值 = 方差 = $\mu_t$（等离散性 equidispersion）
- 只有一组参数 $\beta^*$ 需要估计
- 对数似然：$\ln L^{\text{Poisson}}(\beta) = \sum_{i}\bigl[-\exp(\phi_i^\top\beta) + (\phi_i^\top\beta)\,Y_i - \ln(Y_i!)\bigr]$

**局限**：当真实数据方差 > 均值时（过度离散），Poisson模型低估标准误。

### 5.2 负二项回归（Negative Binomial, NB）

**处理过度离散的扩展**。引入一个额外的离散参数 $r > 0$：

$$\Pr(Y_t = y \mid A_t, X_t) = \frac{\Gamma(Y_t + r)}{Y_t!\;\Gamma(r)} \left(\frac{\mu_t}{\mu_t + r}\right)^{Y_t} \left(1 + \frac{\mu_t}{r}\right)^{-r}$$

**关键性质**：
- 均值 = $\mu_t = \exp(\phi^\top\beta^*)$，和Poisson一样
- 方差 = $\mu_t + \mu_t^2 / r > \mu_t$（方差比均值大，能处理过度离散）
- 当 $r \to \infty$ 时，退化为 Poisson 分布
- 需要估计两组参数：回归系数 $\beta^*$ 和离散参数 $r$

**直觉理解**：可以把NB看成"每个观测的Poisson参数本身也是随机的"：

$$\lambda_t \sim \text{Gamma}(r,\; r/\mu_t), \qquad Y_t \mid \lambda_t \sim \text{Poisson}(\lambda_t)$$

这就是论文模拟实验中"过度离散Poisson（OP）"设置的生成方式（公式(5)）。

### 5.3 零膨胀 Poisson 回归（ZIP）

**处理过多零值的扩展**。假设数据来自两个组成部分的混合：

$$\Pr(Y_t = y) = \begin{cases} p_t + (1 - p_t)\,e^{-\mu_t}, & y = 0 \\[4pt] (1 - p_t)\,\dfrac{e^{-\mu_t}\,\mu_t^{\,y}}{y!}, & y = 1, 2, \ldots \end{cases}$$

其中：
- $p_t = \text{sigmoid}\!\bigl(\phi(A_t, X_t)^\top \gamma^*\bigr)$：来自"零状态"的概率（结构性零）
- $\mu_t = \exp\!\bigl(\phi(A_t, X_t)^\top \beta^*\bigr)$：Poisson部分的均值

```
Y_t 的生成过程：

Step 1: 掷硬币，以概率 p_t 进入"零状态"
        ↓                    ↓
    零状态（概率 p_t）   Poisson状态（概率 1-p_t）
        ↓                    ↓
      Y_t = 0          Y_t ~ Poisson(μ_t)
                        （可能是0，也可能>0）
```

**关键性质**：
- **期望**：$E[Y_t] = (1 - p_t) \cdot \mu_t$
- 需要估计两组参数：$\beta^*$（Poisson部分）和 $\gamma^*$（零膨胀部分）
- 使用 **EM 算法**估计：E步推断每个零来自哪个组成部分，M步更新参数

**为什么需要区分两种零？**

在Drink Less的例子中：
- **结构性零**：用户在8-9pm不可能使用App（可能在开车、在外吃饭）→ 推不推送都不会打开App
- **抽样零**：用户在8-9pm有可能用App，但碰巧这次没用 → 推送可能有用

如果算法能区分这两种情况，就能更精准地决定何时推送。

### 5.4 零膨胀负二项回归（ZINB）

**同时处理零膨胀和过度离散**。结构与ZIP类似，但Poisson部分替换为负二项：

$$\Pr(Y_t = y) = \begin{cases} p_t + (1 - p_t)\left(\dfrac{r}{\mu_t + r}\right)^r, & y = 0 \\[6pt] (1 - p_t)\,\dfrac{\Gamma(r+y)}{\Gamma(y+1)\,\Gamma(r)}\left(\dfrac{\mu_t}{\mu_t+r}\right)^y\left(\dfrac{r}{\mu_t+r}\right)^r, & y \geq 1 \end{cases}$$

**需要估计三组参数**：$\beta^*$（NB均值）、$\gamma^*$（零膨胀概率）、$r$（离散参数）

### 5.5 四种模型的总览

```
                    无零膨胀              有零膨胀
                ┌──────────────┬──────────────┐
  无过度离散    │   Poisson    │    ZIP       │
  （方差=均值） │   参数: β*   │  参数: β*, γ* │
                ├──────────────┼──────────────┤
  有过度离散    │     NB       │    ZINB      │
  （方差>均值） │  参数: β*, r │参数: β*, γ*, r│
                └──────────────┴──────────────┘
```

### 5.6 零膨胀 vs 非零膨胀：本质区别是什么？

理解四种模型之间的关系，最关键的是区分**零膨胀**和**非零膨胀**。

**非零膨胀（Poisson / NB）**：所有的零都来自**同一个**生成过程。

$$Y_t \sim \text{Poisson}(\mu_t) \quad \Rightarrow \quad \Pr(Y_t=0) = e^{-\mu_t}$$

只有一种零——"碰巧没打开App"。

**零膨胀（ZIP / ZINB）**：零来自**两个不同的**生成过程，通过一个**隐变量** $Z_t$ 区分：

$$Z_t \sim \text{Bernoulli}(p_t)$$

- $Z_t = 1$（概率 $p_t$）→ **结构性零**：这个人今晚不可能打开App，直接 $Y_t = 0$
- $Z_t = 0$（概率 $1-p_t$）→ 进入正常的计数过程，$Y_t$ 可能是0也可能 $> 0$

用一个具体场景来理解：

```
用户A，周五晚8点，正在酒吧喝酒：
  → Z_t = 1（结构性零），不管推不推送，Y_t = 0
  → 推送毫无意义

用户B，周五晚8点，在家沙发上：
  → Z_t = 0（进入Poisson过程）
  → 不推送：Y_t ~ Poisson(1.2)，可能0，可能1、2、3...
  → 推送后：Y_t ~ Poisson(3.5)，期望浏览次数更高
  → 推送有价值！
```

零膨胀模型**多了一个建模维度**：不仅估计"推送后浏览多少次"，还估计"这个人此刻是否有可能响应"。

### 5.7 四种模型各做了哪些特殊处理？

**Poisson**——最简单的baseline，没有任何特殊处理：
- 参数：只有 $\beta^*$（通过 $\mu_t = \exp(\phi^\top \beta^*)$）
- 估计方法：直接最大化Poisson对数似然，Newton-Raphson求解
- 期望奖励：$h = \exp(\phi^\top \beta^*)$

**NB**——在Poisson基础上增加离散参数 $r$ 来吸收过度离散：
- 参数：$\beta^*$ + $r$
- **特殊处理**：MLE需要**交替优化**——固定 $r$ 优化 $\beta$，固定 $\beta$ 优化 $r$（类似coordinate descent）；Fisher信息矩阵的权重矩阵变为 $W = \text{diag}\!\bigl(\mu_t / (\mu_t + r)\bigr)$
- 期望奖励：$h = \exp(\phi^\top \beta^*)$（和Poisson一样！差别仅在方差建模）

**ZIP**——在Poisson基础上增加零膨胀层，引入第二组参数 $\gamma^*$：
- 参数：$\beta^*$ + $\gamma^*$
- **特殊处理**：需要**EM算法**，因为隐变量 $Z_t$ 不可观测。E步对每个 $Y_t=0$ 的观测估计它来自结构性零的后验概率 $\hat{z}_t$；M步用 $\hat{z}_t$ 作为权重分别更新 $\gamma$（logistic回归）和 $\beta$（加权Poisson回归）。两组参数各有**独立的Fisher信息矩阵**
- 期望奖励：$h = \bigl[1 - \text{sigmoid}(\phi^\top\gamma^*)\bigr] \cdot \exp(\phi^\top\beta^*)$　← **和Poisson完全不同！**

**ZINB**——同时加上零膨胀层 + 过度离散参数，最复杂：
- 参数：$\beta^*$ + $\gamma^*$ + $r$（三组）
- **特殊处理**：EM算法 + 交替优化三组参数，计算量最大
- 期望奖励：$h = \bigl[1 - \text{sigmoid}(\phi^\top\gamma^*)\bigr] \cdot \exp(\phi^\top\beta^*)$（和ZIP一样）

完整对比：

| | Poisson | NB | ZIP | ZINB |
|---|---|---|---|---|
| **参数** | $\beta^*$ | $\beta^*,\; r$ | $\beta^*,\; \gamma^*$ | $\beta^*,\; \gamma^*,\; r$ |
| **处理零膨胀** | 否 | 否 | **是** | **是** |
| **处理过度离散** | 否 | **是** | 否 | **是** |
| **期望奖励** $h$ | $e^{\phi^\top\beta}$ | $e^{\phi^\top\beta}$ | $(1\!-\!p)\,e^{\phi^\top\beta}$ | $(1\!-\!p)\,e^{\phi^\top\beta}$ |
| **估计方法** | Newton-Raphson | 交替优化 $\beta, r$ | **EM算法** | **EM + 交替优化** |
| **复杂度** | 最低 | 中 | 中 | 最高 |

核心区别就两个维度：**零膨胀层改变了期望奖励的函数形式**（从 $e^{\phi^\top\beta}$ 变成 $(1-p)\,e^{\phi^\top\beta}$），**过度离散参数改变了方差结构**（从而影响Fisher信息矩阵和采样幅度）。论文的实验结论表明：期望奖励的函数形式是否正确（即是否建模零膨胀）比方差结构是否准确更重要——**选错零膨胀会导致线性regret，而忽略过度离散通常只带来较小的性能损失**。

---

## 6. Thompson Sampling 原理

### 6.1 基本思想

Thompson Sampling（TS）是一种贝叶斯策略，最早由Thompson在1933年提出。核心思想极其简洁：

> **按照每个动作"是最优的"的后验概率，来随机选择动作。**

具体步骤：

```
对于每个决策时刻 t:
1. 根据历史数据，计算参数的后验分布 Q_t(β)
2. 从后验分布中采样一个参数估计 β̃_t ~ Q_t(β)
3. 用 β̃_t 计算每个动作的期望奖励，选最好的
4. 执行选中的动作，观察结局，更新后验
```

### 6.2 为什么 TS 能平衡探索与利用？

关键在于**采样的随机性**：

- 当数据很少时，后验分布很**宽/分散** → 采样结果波动大 → 算法倾向于**探索**不同动作
- 当数据积累后，后验分布**集中/收窄**在真实参数附近 → 采样结果接近MLE → 算法倾向于**利用**已知最优动作

```
后验分布随数据积累的变化：

t=10（数据少）:
    ────────╱──╲──────────    很宽，采样不确定 → 多探索
           ╱    ╲
    ──────╱      ╲─────── 
         ╱        ╲
    ────╱          ╲──────

t=100（数据多）:
                ╱╲
    ───────────╱  ╲──────    很窄，采样接近真值 → 多利用
              ╱    ╲
    ─────────╱      ╲────
```

### 6.3 TS 相比其他策略的优势

相比另一种常见策略——**UCB（上置信界, Upper Confidence Bound）**：

| 特性 | Thompson Sampling | UCB |
|------|-------------------|-----|
| 经验性能 | 通常更好 | 稍差 |
| 理论保障 | 有（本文证明） | 有 |
| 随机化策略 | 是（自然随机） | 否（确定性） |
| 适合MRT | 适合post-study分析 | 不适合 |

**随机化性质对MRT很重要**：因为MRT不仅用于在线优化，试验结束后还需要做因果推断。TS的随机化保证了每个动作都有非零概率被选中，使得后续的因果效应估计更可靠。

---

## 7. TS-Count：本文核心算法

论文将上述四种计数模型与Thompson Sampling结合，产生四种算法：**TS-Poisson、TS-NB、TS-ZIP、TS-ZINB**，统称**TS-Count**。

### 7.0 统一的算法框架

TS-Count 的核心思想是：**四种算法共享同一个算法骨架，只是中间插入的"建模引擎"不同**。选择哪种分布假设，就决定了似然函数的形式、MLE怎么算、Fisher信息矩阵长什么样、期望奖励怎么计算——然后就自然产生了不同的TS变体。

不管选哪种分布，算法流程完全一样：

> **for** $t = 1, 2, \ldots, T$ **do**
> 1. 用历史数据 $D_t$ 计算MLE　← **似然函数因分布而异**
> 2. 用Fisher信息矩阵做Laplace近似
> 3. 从近似后验中采样参数　← **ZIP/ZINB多采一组 $\gamma$**
> 4. 用采样参数算每个动作的期望奖励，选最大的　← **期望奖励函数因分布而异**
> 5. 执行动作，观察结局

四种变体的差异**仅在于**以下三处：

| 步骤 | Poisson / NB | ZIP / ZINB |
|------|-------------|------------|
| 第1步：优化什么似然 | $\ln L^{\text{Poisson}}$ 或 $\ln L^{\text{NB}}$ | $\ln L_c^{\text{ZIP}}$ 或 $\ln L_c^{\text{ZINB}}$（EM算法） |
| 第3步：采样几组参数 | 只采 $\tilde{\beta}_t$ | 采 $\tilde{\beta}_t$ 和 $\tilde{\gamma}_t$ |
| 第4步：期望奖励函数 | $\exp(\phi^\top\tilde{\beta})$ | $[1-\text{sigmoid}(\phi^\top\tilde{\gamma})] \cdot \exp(\phi^\top\tilde{\beta})$ |

因此，实际使用时就是一个**选择题**：你认为数据有没有零膨胀、有没有过度离散，就选对应的模型。论文的模拟实验也给出了实用的选择指南——**如果不确定，优先判断是否有零膨胀**（选错代价大，会导致线性regret），过度离散反而不那么关键（Poisson即使在有过度离散的数据上表现也还行）。

下面分别展开两组算法的具体流程。

### 7.1 Algorithm 1：TS-Poisson / TS-NB

这两种算法流程相同，区别仅在于内部使用的回归模型：

> **输入**：先验分布 $Q_0(\beta)$
>
> **for** $t = 1, 2, \ldots, T$ **do**
> 1. 用历史数据 $D_t$ 更新后验分布 $Q_t(\beta)$
> 2. 观察当前上下文 $X_t$
> 3. 从后验 $Q_t(\beta)$ 中采样 $\tilde{\beta}_t$
> 4. 选择动作：$A_t = \arg\max_{a \in \mathcal{A}} \exp\!\bigl(\phi(a, X_t)^\top \tilde{\beta}_t\bigr)$
> 5. 执行 $A_t$，观察结局 $Y_t$

**决策规则的含义**：对于Poisson/NB，期望奖励 $E[Y \mid a] = \exp(\phi(a,X)^\top\beta^*)$，所以选择使 $\exp(\phi^\top\tilde{\beta})$ 最大的动作，等价于选择使 $\phi^\top\tilde{\beta}$ 最大的动作。

### 7.2 Algorithm 2：TS-ZIP / TS-ZINB

相比Algorithm 1，多了一组零膨胀参数 $\gamma$ 需要采样：

> **输入**：先验分布 $Q_0(\gamma)$ 和 $Q_0(\beta)$
>
> **for** $t = 1, 2, \ldots, T$ **do**
> 1. 用数据 $D_t$ 更新后验 $Q_t(\gamma)$ 和 $Q_t(\beta)$
> 2. 观察上下文 $X_t$
> 3. 从 $Q_t(\gamma)$ 采样 $\tilde{\gamma}_t$　　← 新增：采样零膨胀参数
> 4. 从 $Q_t(\beta)$ 采样 $\tilde{\beta}_t$
> 5. 选择动作：$A_t = \arg\max_{a \in \mathcal{A}} \bigl[1 - \text{sigmoid}(\phi(a,X_t)^\top \tilde{\gamma}_t)\bigr] \cdot \exp\!\bigl(\phi(a,X_t)^\top \tilde{\beta}_t\bigr)$
> 6. 执行 $A_t$，观察 $Y_t$

**决策规则的含义**：

$$\text{期望奖励} = \underbrace{\bigl[1 - \text{sigmoid}(\phi^\top\tilde{\gamma})\bigr]}_{\text{用户"会打开App"的概率}} \times \underbrace{\exp(\phi^\top\tilde{\beta})}_{\text{打开后的平均浏览次数}}$$

选择使上式最大的动作，即：既要考虑用户打开App的可能性，也要考虑打开后的互动深度。

### 7.3 一个具体的计算例子

假设有 $K=3$ 个干预选项：{不推送, 标准通知, 个性化通知}

当前用户上下文 $X_t = (\text{年龄}=35,\; \text{AUDIT}=12,\; \text{星期六},\; \text{昨天浏览3次})$

采样得到 $\tilde{\beta}_t$ 和 $\tilde{\gamma}_t$ 后，计算每个动作的期望奖励：

**动作1（不推送）**：
- $\phi_1 = (1,\; 0.35,\; 0.12,\; 1,\; 0.3,\; 0,\; 0,\; 0)^\top$　（无交互项）
- 零的概率：$\text{sigmoid}(\phi_1^\top \tilde{\gamma}) = 0.72$
- Poisson均值：$\exp(\phi_1^\top \tilde{\beta}) = 1.8$
- 期望奖励：$(1-0.72) \times 1.8 = 0.50$

**动作2（标准通知）**：
- $\phi_2 = (1,\; 0.35,\; 0.12,\; 1,\; 0.3,\; 1,\; 0.35,\; 0.12)^\top$　（含交互项）
- 零的概率：$\text{sigmoid}(\phi_2^\top \tilde{\gamma}) = 0.45$
- Poisson均值：$\exp(\phi_2^\top \tilde{\beta}) = 2.5$
- 期望奖励：$(1-0.45) \times 2.5 = 1.38$　← **最大！**

**动作3（个性化通知）**：
- $\phi_3 = (1,\; 0.35,\; 0.12,\; 1,\; 0.3,\; 1,\; 0.70,\; 0.24)^\top$
- 零的概率：$\text{sigmoid}(\phi_3^\top \tilde{\gamma}) = 0.55$
- Poisson均值：$\exp(\phi_3^\top \tilde{\beta}) = 2.1$
- 期望奖励：$(1-0.55) \times 2.1 = 0.95$

→ **选择动作2（标准通知）**，因为期望奖励1.38最高。

注意：因为 $\tilde{\beta}$ 和 $\tilde{\gamma}$ 是随机采样的，下次运行可能选不同的动作——这就是TS的探索机制。

---

## 8. Laplace 近似：让算法跑得更快

### 8.1 问题：后验分布难以直接计算

理想情况下，TS需要从真实的后验分布 $Q_t(\beta)$ 中采样。但对于Poisson/NB/ZIP/ZINB模型，先验是正态分布，似然是非正态的，**后验没有解析形式**（即不是"共轭"的）。

传统做法是用**MCMC（马尔可夫链蒙特卡洛）** 方法近似后验。但MCMC：
- 每次采样需要跑很多步迭代
- 在在线场景中，每个决策时刻都要做一次 → 计算量巨大
- 例如：$T=1000$ 步 $\times$ 每步MCMC跑5000次迭代 = 500万次迭代

### 8.2 Laplace 近似的思想

Laplace近似的核心思想非常直观：**用正态分布来近似后验分布**。

后验分布的峰值（mode）就是最大后验估计（MAP），在flat先验下等同于MLE。在MLE附近对对数后验做二阶Taylor展开，得到：

$$Q_t(\beta) \;\approx\; \mathcal{N}\!\bigl(\hat{\beta}_t,\; \mathcal{I}_t^{-1}(\hat{\beta}_t)\bigr)$$

其中：
- $\hat{\beta}_t$ = MLE（最大似然估计）= 后验的峰值位置
- $\mathcal{I}_t(\hat{\beta}_t)$ = Fisher 信息矩阵 = 对数似然的负Hessian矩阵在MLE处的值
- $\mathcal{I}_t^{-1}(\hat{\beta}_t)$ = MLE的渐近协方差矩阵

**直觉**：当数据量足够大时，后验分布趋向正态（Bernstein-von Mises定理），所以Laplace近似越来越准确。

### 8.3 Algorithm 3 & 4：带 Laplace 近似的 TS-Count

以 **Algorithm 3（TS-Poisson/TS-NB with Laplace）** 为例：

> **输入**：调参 $\alpha_\beta$，初始探索时间 $\tau$
>
> **初始化**：对 $t \leq \tau$，随机选择动作，收集数据 $D_{\tau+1}$
>
> **for** $t = \tau+1,\; \tau+2,\; \ldots,\; T$ **do**
> 1. 用数据 $D_t$ 计算 MLE $\hat{\beta}_t$（最大化对数似然）
>    - TS-Poisson：最大化 $\ln L^{\text{Poisson}}(\beta)$　[公式(1)]
>    - TS-NB：最大化 $\ln L^{\text{NB}}(\beta, r)$　[公式(2)]
> 2. 获取 Fisher 信息矩阵 $\mathcal{I}_t(\hat{\beta}_t)$（MLE计算的副产品，就是Hessian矩阵）
> 3. 采样：$\tilde{\beta}_t \sim \mathcal{N}\!\bigl(\hat{\beta}_t,\; \alpha_\beta^2 \cdot \mathcal{I}_t^{-1}(\hat{\beta}_t)\bigr)$
> 4. 观察 $X_t$，选择 $A_t = \arg\max_a \exp\!\bigl(\phi(a, X_t)^\top \tilde{\beta}_t\bigr)$
> 5. 执行 $A_t$，观察 $Y_t$

**Algorithm 4（TS-ZIP/TS-ZINB with Laplace）** 类似，但多了 $\gamma$ 的采样：

> 3\. 采样 $\tilde{\gamma}_t \sim \mathcal{N}\!\bigl(\hat{\gamma}_t,\; \alpha_\gamma^2 \cdot \mathcal{I}_t^{-1}(\hat{\gamma}_t)\bigr)$
>
> 4\. 采样 $\tilde{\beta}_t \sim \mathcal{N}\!\bigl(\hat{\beta}_t,\; \alpha_\beta^2 \cdot \mathcal{I}_t^{-1}(\hat{\beta}_t)\bigr)$
>
> 5\. $A_t = \arg\max_a \bigl[1 - \text{sigmoid}(\phi(a,X_t)^\top \tilde{\gamma}_t)\bigr] \cdot \exp\!\bigl(\phi(a,X_t)^\top \tilde{\beta}_t\bigr)$

### 8.4 关键的调参

**$\alpha_\beta$ 和 $\alpha_\gamma$ 的作用**：

- $\alpha$ 大 → 采样方差大 → 采样结果离MLE远 → **更多探索**
- $\alpha$ 小 → 采样方差小 → 采样结果接近MLE → **更多利用**
- $\alpha = 1$ → 标准的Laplace近似（论文模拟中使用此设置）

这个参数在理论分析中也起关键作用——regret bound的推导需要 $\alpha$ 满足特定条件（concentration和anti-concentration性质）。

### 8.5 初始探索期 $\tau$ 的作用

为什么需要前 $\tau$ 步随机探索？

- $t=1$：数据只有1个点 → MLE不存在（方程组欠定）→ 算法崩溃
- $t=5$：数据5个点 → MLE可能存在但Fisher信息矩阵可能奇异 → 不稳定
- $t=\tau$：累积了足够数据 → MLE稳定存在，Fisher信息矩阵可逆 → 算法可靠运行

**Proposition 4.1** 给出了 $\tau$ 的理论下界：需要 $\tau$ 大到使 $G_\tau = \sum \phi\phi^\top$ 的最小特征值 $\geq 1$。

**实践替代方案**（Remark 4.1）：添加 **Ridge penalty** $\lambda\|\beta\|^2$（等价于使用正态先验），这样：
- $G_t$ 变成 $G_t + 2\lambda I_d$，只要 $\lambda \geq 1/2$，就保证最小特征值 $\geq 1$
- 不需要显式的初始探索期
- Drink Less应用中采用了这种方法（因为可以利用历史数据作为先验）

### 8.6 Laplace 近似 vs MCMC 的对比

论文 Figure 4 展示了对比结果（Setting 7：ZIOP + moderate overdispersion, $T=200$）：

| 算法 | 时间 |
|------|------|
| TS-NB | ~5 min |
| TS-Poisson | ~5 min |
| TS-ZIP | ~8 min |
| TS-ZINB | ~10 min |
| TS-NB-MCMC | ~200 min (40x) |
| TS-Poisson-MCMC | ~200 min |
| TS-ZIP-MCMC | ~250 min |
| TS-ZINB-MCMC | ~300 min |

Regret表现：Laplace近似 $\approx$ MCMC（几乎相同！）

**结论**：Laplace近似以极小的精度代价换来了10-40倍的速度提升，使得算法适用于在线实时决策。

---

## 9. 性能指标：怎么衡量算法好不好？

### 9.1 Regret 的直觉

**Regret（遗憾值）** 衡量的是：算法累积获得的奖励，与一个"全知全能的先知（oracle）"相比，差了多少。

```
先知：每次都知道最优动作，总是选最好的
算法：边学边选，一开始可能选错

                    先知的累积奖励
                    ╱
                  ╱  ← 差距就是 Regret
                ╱
              ╱
算法的累积奖励

时间 →
```

- 好的算法：Regret增长缓慢（亚线性，如 $\sqrt{T}$），意味着算法逐渐学会了选择最优动作
- 差的算法：Regret线性增长（$O(T)$），意味着算法始终在犯错

### 9.2 频率 Regret（Frequentist Regret）

假设真实参数 $\eta^*$ 是固定但未知的：

$$\mathcal{R}(T, \eta^*) = \sum_{t=1}^{T} \mathbb{E}\bigl[\Delta_{A_t} \mid \eta^*\bigr]$$

其中：

$$\Delta_{A_t} = \max_{a} h\!\bigl(\phi(a, X_t)^\top;\; \eta^*\bigr) - h\!\bigl(\phi(A_t, X_t)^\top;\; \eta^*\bigr) = \text{最优期望奖励} - \text{算法选择的期望奖励}$$

对于不同模型，$h$ 函数不同：
- Poisson/NB：$h(\phi^\top;\; \beta^*) = \exp(\phi^\top\beta^*)$
- ZIP/ZINB：$h(\phi^\top;\; \eta^*) = \bigl[1 - \text{sigmoid}(\phi^\top\gamma^*)\bigr] \cdot \exp(\phi^\top\beta^*)$

**频率Regret衡量最坏情况**：不管真实参数是什么，算法的表现都不会太差。

### 9.3 贝叶斯 Regret（Bayesian Regret）

在贝叶斯框架下，真实参数 $\eta^*$ 被看作随机变量，对参数取期望：

$$\mathcal{R}_{\text{Bayes}}(T) = \mathbb{E}_{\eta^*}\!\bigl[\mathcal{R}(T, \eta^*)\bigr]$$

**贝叶斯Regret是平均意义上的表现**：大多数参数配置下算法表现良好。

### 9.4 两种Regret的关系

- 贝叶斯 Regret 上界 → **不能**直接推出频率 Regret 上界（因为 $E[X]$ 小不代表 $X$ 一定小）
- 频率 Regret 上界 → **可以**推出贝叶斯 Regret 上界（因为 $X \leq C$ 蕴含 $E[X] \leq C$）

论文两种都证了：先证贝叶斯（更容易），再证频率（更强，但需要额外条件）。

---

## 10. 理论保障：Regret 上界

### 10.1 需要的假设

**Assumption 1**：特征向量有界 $\|\phi(a, X_t)\| \leq 1$，参数有界 $\|\gamma^*\| \leq 1$，$\|\beta^*\| \leq 1$
- 实践中可以通过数据标准化来满足

**Assumption 2**：结局有界 $0 \leq Y_t \leq Y_{\max}$（几乎处处成立）
- 保证噪声的sub-Gaussian性质

**Assumption 3**（仅NB/ZINB需要）：离散参数有界 $0 < r_{\min} \leq r \leq r_{\max}$

### 10.2 主要定理一览

| 定理 | 算法 | Regret 类型 | 上界 | 含义 |
|------|------|------------|------|------|
| Thm 5.1 | TS-NB | 贝叶斯 | $\tilde{O}(d\sqrt{T})$ | 亚线性增长 |
| Thm 5.2 | TS-ZIP | 贝叶斯 | $\tilde{O}(d\sqrt{T})$ | 亚线性增长 |
| Thm 5.3 | TS-NB | 频率 | $\tilde{O}(d\sqrt{T \log K})$ | 多了 $\sqrt{\log K}$ |
| Thm 5.4 | TS-ZIP | 频率 | $\tilde{O}(d\sqrt{T \log K})$ | 多了 $\sqrt{\log K}$ |

$\tilde{O}$ 符号：忽略对数因子的大 $O$ 记号。

### 10.3 结果的意义

**与现有工作的比较**：

广义线性bandit（如logistic bandit）的已知最优频率regret bound也是 $\tilde{O}(d\sqrt{T})$。本文的结果与之一致（差一个 $\sqrt{\log K}$ 因子），说明：

> 处理计数数据（包括过度离散和零膨胀）并不会在理论上增加regret的阶数。

也就是说，使用更复杂的模型（NB/ZIP/ZINB）来适应数据特点，不仅在实践中效果更好，在理论上也不会付出额外的代价。

### 10.4 证明的核心难点

为什么这些bound不是trivial的？

- **Poisson模型**可以直接纳入广义线性bandit框架（Filippi et al. 2010），regret bound可以直接继承
- **NB模型**有额外的离散参数 $r$ 需要估计，而且 $r$ 的估计方式不属于标准GLM框架
- **ZIP/ZINB模型**有两组参数 $(\beta, \gamma)$ 需要联合估计，期望奖励函数 $h(\cdot)$ 是两组参数的非线性函数

论文的理论贡献在于：为这些非标准模型分别验证了regret分析所需的concentration和anti-concentration性质，从而将结果推广到更广泛的模型族。

---

## 11. 模拟实验设计与结果

### 11.1 实验设置

**通用参数**：
- $K = 20$ 个干预选项
- $T = 1000$ 个决策时刻
- $d = 4$ 维特征向量
- $\tau = 20$ 步初始探索
- $\alpha_\beta = \alpha_\gamma = 1$
- 200 次重复取平均

**真实参数生成**：
- $\beta^* \sim \mathcal{N}(0, I_4)$，然后归一化到 $\|\beta^*\| = 1$
- $\gamma^* \sim \mathcal{N}(0, I_4)$，然后归一化到 $\|\gamma^*\| = 1$

**特征向量**：
- $\phi(a, X_t) \sim \mathcal{N}(0, I_4)$，然后归一化到 $\|\phi\| = 1$

**8种数据生成设置：**

**Settings 1–4：Poisson / 过度离散Poisson (OP)**

$$Y_t \sim \text{Poisson}(\lambda_t \cdot \mu_t), \qquad \lambda_t \sim \text{Gamma}(\omega,\; 1/\omega), \qquad \mu_t = \exp(\phi^\top \beta^*)$$

- Setting 1：$\omega = \infty$ → $\lambda_t = 1$（纯Poisson，无过度离散）
- Setting 2：$\omega = 25$ → 低过度离散
- Setting 3：$\omega = 1$ → 中过度离散
- Setting 4：$\omega = 0.25$ → 高过度离散

**Settings 5–8：零膨胀 + 过度离散 Poisson (ZIOP)**

$$Z_t \sim \text{Bernoulli}(1 - p_t), \quad C_t \sim \text{Poisson}(\lambda_t \cdot \mu_t), \quad Y_t = Z_t \cdot C_t$$

$$p_t = \text{sigmoid}(\phi^\top \gamma^*), \qquad \mu_t = \exp(\phi^\top \beta^*), \qquad \lambda_t \sim \text{Gamma}(\omega,\; 1/\omega)$$

- Setting 5：$\omega = \infty$ → 纯ZIP（无过度离散）
- Setting 6：$\omega = 25$ → ZIP + 低过度离散
- Setting 7：$\omega = 1$ → ZIP + 中过度离散
- Setting 8：$\omega = 0.25$ → ZIP + 高过度离散

### 11.2 对比的算法

5种算法参与对比：
1. **Linear TS (log)**：传统方法，对结局做log变换后用线性TS
2. **TS-Poisson**：本文提出
3. **TS-NB**：本文提出
4. **TS-ZIP**：本文提出
5. **TS-ZINB**：本文提出

### 11.3 Settings 1–4 的结果（无零膨胀，Figure 2）

**关键发现**：

- **Linear TS (log)** 在所有设置中都呈线性regret（最差）→ 对数变换后的正态假设严重不匹配计数数据

- **TS-Poisson** 在所有设置中表现最好或接近最好 → 即使数据有过度离散，Poisson的条件均值模型仍然正确指定 → MLE的一致性只需要条件均值正确，不需要整个分布正确

- **TS-NB** 表现居中，有时不如TS-Poisson → 额外的离散参数 $r$ 在在线场景中难以准确估计 → 参数过多 + 数据有限 = 估计不稳定

- **TS-ZIP/TS-ZINB** 在这些设置中不如TS-Poisson → 数据无零膨胀时，建模零膨胀是多余的，增加了不必要的参数

### 11.4 Settings 5–8 的结果（有零膨胀，Figure 3）

**关键发现**：

- **Linear TS (log)** 仍然最差（线性regret）

- **TS-Poisson 和 TS-NB 也呈线性regret！** → 因为它们忽略了零膨胀结构 → 条件均值模型 $E[Y] = \exp(\phi^\top\beta)$ 不等于真实的 $(1-p)\cdot\exp(\phi^\top\beta)$ → 模型误设导致MLE不一致

- **TS-ZIP 表现最好**，无论有无过度离散 → 正确建模了零膨胀结构 → 即使过度离散参数被忽略，条件均值仍然正确

- **TS-ZINB** 表现接近TS-ZIP但不总是更好 → 同样的道理：多估计一个 $r$ 参数未必带来收益

**总结**：
- 有零膨胀 → 必须用ZIP/ZINB
- 无零膨胀 → Poisson最好
- 过度离散 → NB/ZINB不一定比Poisson/ZIP更好（在线场景数据有限）

### 11.5 Figure 4：Laplace 近似 vs MCMC

在 Setting 7 下（ZIOP + moderate overdispersion），$T=200$：
- Regret：Laplace $\approx$ MCMC（差异可忽略）
- 计算时间：Laplace 快 10–40 倍
- 结论：Laplace近似是一个极具性价比的选择

---

## 12. Drink Less 实际应用

### 12.1 从模拟到真实数据

论文第7节将算法应用于 Drink Less MRT 数据，分两部分：

### 12.2 基于 Drink Less 数据的模拟（Section 7.3）

**Step 1：用真实数据构建模拟环境**

从MRT数据中为每个用户 $n$ 拟合参数：
- OP模型：用公式(5)拟合 $\beta_n^*$ 和 $\omega$
- ZIOP模型：用公式(6)拟合 $\beta_n^*$、$\gamma_n^*$ 和 $\omega$

使用MAP（最大后验）估计，先验为 $\beta_n^* \sim \mathcal{N}(0, I)$，$\gamma_n^* \sim \mathcal{N}(0, I)$。

**Step 2：模拟设置**

- $N = 349$ 用户（与真实研究一致）
- $T = 200$ 天
- 100 次独立重复
- $p_{\min} = 0.01$，$p_{\max} = 0.99$（概率裁剪）
- $\lambda = 1$（Ridge penalty 替代初始探索期）
- 特征向量 $\phi(A_{n,t}, X_{n,t}) = (X_{n,t}^\top,\; A_{n,t} \cdot S_{n,t}^\top)^\top$
  - $X_{n,t}$：基线 + 时变上下文
  - $S_{n,t}$：$X_{n,t}$ 的子集（可能调节干预效果的变量）

**Step 3：Clipped Regret**

因为引入了概率裁剪，传统regret不再适用。改用 **clipped regret**——将oracle也限制在 $[p_{\min},\; p_{\max}]$ 范围内选择概率。

**Step 4：结果（Figure 5）**

对比6种策略（OP环境和ZIOP环境）：

1. **Static**（固定60%推送）→ 线性regret，作为基准
2. **Linear TS (log)** → 初始较好但长期不如TS-Count
3. **TS-NB** → 表现中等
4. **TS-Poisson** → **表现最好！**
5. **TS-ZIP** → 接近TS-Poisson
6. **TS-ZINB** → 接近TS-Poisson

关键观察：
- 早期（$T < 40$）：Linear TS 可能优于 TS-Count → TS-Count 需要更多数据来估计更复杂的模型
- 长期（$T > 80$）：TS-Count 开始超越，优势越来越大 → 模型优势在数据积累后显现

### 12.3 Off-Policy 评估（Section 7.4）

**思想**：不进行新的模拟，直接用真实MRT数据来估计"如果用了某算法，效果会怎样？"

**方法**：Self-Normalized Inverse Probability Weighting (SNIPW)

$$\hat{R} = \sum_{t=1}^{T} \frac{\frac{\pi_t(a_t \mid X_t)}{p_t(a_t \mid X_t)} \cdot Y_t}{\sum_{t=1}^{T} \frac{\pi_t(a_t \mid X_t)}{p_t(a_t \mid X_t)}}$$

其中：
- $\pi_t(a \mid X) = 0.6$ 是Drink Less的实际随机化概率
- $p_t(a \mid X)$ 是算法产生的概率
- $Y_t$ 是观测到的结局

核心思想：当算法也会选择与实际数据相同的动作时，这个数据点的信息可以复用；通过逆概率加权来修正选择偏差。

**结果（Figure 6）**：

每试验期望奖励改善（相对Static策略）的箱线图：

$$\text{TS-Poisson} > \text{TS-NB} > \text{TS-ZINB} \approx \text{TS-ZIP} > \text{Linear TS (log)}$$

- TS-Poisson 的中位数改善最高（约0.02–0.03）
- 但所有算法的改善幅度都不大 → 可能因为 $T=30$ 太短，算法还没学够

### 12.4 实际应用的关键细节

**概率裁剪（Probability Clipping）**：

$$\tilde{p}_t(X_{n,t}) = \max\!\bigl(p_{\min},\; \min(p_{\max},\; p_t(X_{n,t}))\bigr)$$

- $p_{\min} = 0.01$：保证不推送也有1%的概率被选择
- $p_{\max} = 0.99$：保证推送也有1%的概率不被选择
- 目的：保证后续causal inference的有效性

**Ridge Penalty 替代初始探索**：

在对数似然中添加：

$$-\lambda\|\beta_n - \beta_0\|^2 - \lambda\|\gamma_n - \gamma_0\|^2$$

其中 $\beta_0$、$\gamma_0$ 来自Drink Less的平行臂（secondary arms）数据
→ 利用历史数据作为先验信息
→ 不需要浪费时间做纯随机探索

---

## 13. 论文局限性与未来方向

### 13.1 局限性

**1. 模型正确指定假设**

算法假设 $\phi(A_t, X_t)$ 正确地建模了结局。如果遗漏了重要的上下文变量或调节变量，模型会误设，影响算法性能。

例如：如果用户的"当前情绪"是重要调节因素，但App没有收集 → 遗漏变量 → 特征向量与噪声产生依赖 → MLE不一致 → 算法决策偏差

**2. 独立学习假设**

当前框架为每个用户独立运行一个bandit算法。349个用户 = 349个独立的学习问题。但用户之间可能存在相似性，完全独立学习浪费了信息。

**3. Laplace近似在小样本下的精度**

当数据很少时，Laplace近似（正态近似后验）可能不够准确，特别是对于零膨胀模型中 $\gamma$ 的后验。

### 13.2 未来方向

**方向1：稳健的变量选择**

- 使用 Lasso 估计来自动选择重要的上下文变量
- 使用 spike-and-slab 先验实现贝叶斯变量选择
- 使用工具变量方法（2SLS）处理遗漏变量

**方向2：跨用户信息共享**

- "信息借用（information borrowing）"：相似用户之间共享参数信息
- 分层贝叶斯模型：所有用户的参数来自同一个总体分布
- 可以加速学习，特别是在试验初期

**方向3：更高效的后验采样**

- 随机梯度下降（SGD）近似
- Langevin Monte Carlo 方法
- 这些方法可能在大规模场景下更高效

---

## 14. 总结：一张图看懂全文

```
┌─────────────────────────────────────────────────────────────────┐
│                       论文全景图                                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  问题: mHealth中的在线干预优化                                     │
│    └─ 结局是计数数据（零膨胀 + 过度离散）                           │
│    └─ 需要在线学习（探索-利用权衡）                                │
│                                                                 │
│  方法: TS-Count = 计数回归模型 + Thompson Sampling + Laplace近似   │
│    ├─ TS-Poisson: 最简单，适合"正常"计数数据                       │
│    ├─ TS-NB: 处理过度离散                                        │
│    ├─ TS-ZIP: 处理零膨胀（最重要的贡献）                           │
│    └─ TS-ZINB: 处理零膨胀+过度离散                                │
│                                                                 │
│  理论: Bayesian + Frequentist Regret Bounds                      │
│    └─ 全部达到 Õ(d√T) 或 Õ(d√(T log K))，与已知最优一致           │
│                                                                 │
│  实验:                                                           │
│    ├─ 模拟（8个设置）: TS-Count 全面优于 Linear TS (log)           │
│    ├─ Drink Less模拟: TS-Poisson 表现最好                        │
│    └─ Off-policy评估: TS-Poisson > TS-NB > others               │
│                                                                 │
│  核心发现:                                                       │
│    • 有零膨胀时，必须用ZIP/ZINB模型                                │
│    • 无零膨胀时，Poisson通常最好（更简单=更稳定）                    │
│    • 更复杂的模型（NB/ZINB）在在线场景中未必更好                     │
│    • Laplace近似 ≈ MCMC精度，但快10-40倍                         │
│                                                                 │
│  实践意义:                                                       │
│    • 为mHealth研究提供了处理计数结局的标准工具（countts R包）         │
│    • 算法支持概率裁剪 + Ridge先验，适合真实MRT部署                  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 一句话总结

> 这篇论文将四种经典的计数数据回归模型（Poisson, NB, ZIP, ZINB）与 Thompson Sampling 策略结合，通过 Laplace 近似实现高效的在线计算，为移动健康干预中常见的零膨胀计数结局提供了理论有保障、实践可部署的上下文老虎机算法。
