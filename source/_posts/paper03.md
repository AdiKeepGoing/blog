---
title: paper03
categories:
  - 文章阅读
tags:
  - 生成模型归因
  - 增量学习
  - 开集识别
description: "📌IncreFA: Breaking the Static Wall of Generative Model Attribution"
mathjax: true
date: 2026-11-04 16:48:17
---

# 背景

IncreFA 想解决的问题是：当新的图像生成模型不断出现时，归因系统不仅要学会识别这些新模型，还不能忘掉以前的模型，同时还要能判断“这张图来自一个我从没见过的新生成器”。

实际使用中，候选模型在变。一个新版本刚发布时，归因系统应该能将其标为“未知来源”。等拿到带标签的新版本样本后，系统又要学会认出它，同时保留识别旧版本的能力。这把**开集识别**和**增量学习**放进了同一个问题。

归因+增量

# 贡献

1. **把归因改成逐步学习的任务**：系统在每个阶段都要识别真实图像、区分已经学过的生成器，并拒绝尚未学过的来源。
2. **提出 IncreFA**：它用“家族—具体模型”两层约束区分相近生成器，再用同一个特征记忆库既回放旧样本以减轻遗忘，也混合不同类的特征以练习拒识。
3. **构建 IABench 基准**：它覆盖 2022 至 2025 年发布的 28 个生成器，包括 4 个 GAN、22 个扩散模型和 2 个自回归模型，也纳入了同一家族的相邻版本。

# 方法

IncreFA 的核心思想：**层级约束 + 潜在特征记忆库**（$\boxed{\text{Hierarchical Constraints} + \text{Latent Memory Bank}}$）

## 图解

**DataStream**：$T_0,T_1,\ldots$ 表示数据分批到达，Fake 0、Fake 1 等表示不同生成器。

**Visual Encoder**：实际使用的是$ \text{ViT-B/16} $并且由 CLIP 初始化,且该视觉编码器始终冻结，不参与参数更新。$x$ → $f(x)$，这里 \(f(x)\) 可以理解为：CLIP 提取出来的比较稳定的高维图像表示。

**Latent Memory Bank**：主要完成两个任务：$\boxed{\text{Replay} + \text{Unseen Simulation}}$

* Rehearsal / Replay：保存以前任务的 latent feature，当前新数据 + 历史 feature 一起参与训练，解决灾难性遗忘。

* Mixing：把两个不同类别的 latent feature 混起来，从而形成 $\boxed{\text{Pseudo-Unseen Sample}}$，也就是伪造出来的未知类别样本。论文认为：

  这些混合特征通常会落到：已知类别之间的低密度区域，或者决策边界附近，因此-->如果某个样本不像任何已知类别，就不要强行把它分进某一个已知类别:这种混合可以帮助识别未知模型

**Mixing Latent Space**：一个存放和操作这些特征向量的空间（视觉编码器提取出来的特征表示）

**Projection**：投影/映射，将整个 Projection Head 记作 $G(\cdot)$，且定义为 $\boxed{z = G(f(x))}$。整个作用是：$\text{CLIP 视觉特征空间} \rightarrow \text{IncreFA 专门设计的归因特征空间}$。

* LayerNorm：（层归一化）把一条特征向量的数值分布调整得更稳定
* Linear：全连接线性层，把原来的特征重新映射到一个新的特征空间

**Prior Subspace**：每个生成模型、每个生成模型家族，在 latent space 里应该大概朝哪个方向分布：同家族内部相关，不同家族之间分离。

* 第一层：模型级别 Fine-Grained Anchor
* 第二层：Family-Level Anchor

**Hierarchical Constraint** 里的 $L_1$ 和 $L_2$ 是两个约束：

* $L_1$:Fine-Grained：让具体生成模型彼此可分。
* $L_2$:Coarse-Grained：保证生成模型家族之间有清晰结构。

**Threshold-Based Classifier**：pipeline 最后的输出，通过判断阈值大小，分为 Seen 和 Unseen。

## 公式

~~~
1-4：问题定义
5-9：层级特征空间
10-13：回访与开集识别
14-15：分类损失

公式（1）
定义生成模型归因
      ↓
公式（2）
建立层级潜在空间
      ↓
公式（3）
定义增量任务序列
      ↓
公式（4）
定义增量学习目标
      ↓
公式（5）
CLIP 特征 → Projection → latent z
      ↓
公式（6）
计算具体模型 Prototype
      ↓
公式（7）
模型级 Fine-Grained Constraint
      ↓
公式（8）
计算 Family Prototype
      ↓
公式（9）
家族级 Coarse Constraint
      ↓
公式（10）
Replay 历史 latent
      ↓
公式（11）
Random Mixing 制造 pseudo-unseen
      ↓
公式（12）
训练模型对 pseudo-unseen 低置信度
      ↓
公式（13）
测试时通过阈值判断 Unseen
      ↓
公式（14）
当前任务正常分类
      ↓
公式（15）
所有 Loss 加权得到总训练目标
~~~

（1）生成模型归因的基本任务
$$
\hat{y}
=
\arg\max_i F(x),
\qquad
M_i \in \mathcal{M}
$$

* 给定一张输入图片 \(x\)，模型要判断它最可能来自哪个生成模型
* \(x\)：输入图像
* $\mathcal M=\{M_1,M_2,\dots,M_n\}：候选生成模型集合$
* $F：归因模型$
* $\hat y：最终预测出的生成模型类别$

（2）构建层级潜在空间
$$
\mathcal{Z}
=
\bigoplus_{k=1}^{K}\mathcal{P}_k,
\qquad
\mathcal{P}_i \perp \mathcal{P}_j,
\quad i\neq j
$$

* GAN、Diffusion、AR 这些生成模型家族不应该混在同一个无结构空间里，而应该各自占据不同子空间
* $\mathcal Z：整个 latent space$
* $K：生成模型家族数量$
* $\mathcal P_k：第 k 个生成模型家族对应的子空间$
* $\bigoplus：直和$
* $\perp：正交$

（3）增量任务序列
$$
T_0,T_1,\ldots,T_t,
\qquad
T_i=\{(x,y)\mid y\in Y_i\}
$$


* 定义了增量学习过程
* $T_i：第 i个增量任务$
* $Y_i：第 i个任务新增的生成模型类别集合$
* 不同任务类别互不重叠：

$$
Y_i\cap Y_j=\varnothing,
\qquad i\neq j
$$

$$
Y^t
=
\bigcup_{i=0}^{t}Y_i
$$

（4）增量归因的总体目标
$$
\min_F
\sum_{i=0}^{t}
\mathbb{E}_{(x,y)\sim T_i}
\left[
\ell(F(x),y)
\right]
$$

* 学习当前任务时，理想情况下希望模型在所有历史任务上的分类损失都尽可能小。
* $F：归因模型$
* $\ell：分类损失$
* $T_0,\dots,T_t：历史所有任务$

（5）Projection Head
$$
z
=
G(f(x)),
\qquad
z\in\mathcal{Z}
$$

* $x：输入图像$
* $f(x)：冻结视觉编码器提取的特征$
* $G(\cdot)：可训练 Projection Head$
* $z：投影后的 latent feature$
* $\mathcal Z：论文设计的层级潜在空间$
* 不是直接在 CLIP 原始特征空间里做归因，而是把特征重新映射到一个更适合生成模型归因的空间

（6）模型级 Prototype
$$
\hat{\mu}_{k,j}
=
\operatorname{Normalize}
\left(
\mathbb{E}_{x\sim M_{k,j}}
\left[
G(f(x))
\right]
\right)
$$

* 某一个具体生成模型的平均特征中心
* $k：生成模型家族$
* $j：家族中的具体模型$
* $M_{k,j}：第 k 个家族中的第 j个模型$
* $\hat\mu_{k,j}：这个模型的 Prototype$

（7）细粒度正交约束
$$
\mathcal{L}_1
=
\sum_{k=1}^{K}
\sum_{j=1}^{N_k}
\left(
1-\left\langle
\hat{\mu}_{k,j},
\hat{p}_{k,j}
\right\rangle
\right)
+
\left\|
Q^{\top}Q-I
\right\|_F^2
$$
其中：
$$
Q
=
[
\hat{p}_{1,1},
\ldots,
\hat{p}_{K,N_K}
]
$$

* 同模型聚拢，不同模型分开
* $ 1-\langle\hat\mu_{k,j},\hat p_{k,j}\rangle $:让某个生成模型真实的 Prototype 靠近它自己的 learnable anchor
* $ \|Q^\top Q-I\|_F^2 $:它希望$ Q^\top Q\approx I $:不同模型的 anchor 尽量正交

（8）家族级 Prototype
$$
\hat{\mu}_k
=
\frac{1}{N_k}
\sum_{j=1}^{N_k}
\hat{\mu}_{k,j}
$$

* 前面公式（6）得到的是：$ \hat\mu_{k,j} $,也就是具体生成模型的 Prototype.
* 现在作者把同一个家族里的所有模型 Prototype 再平均：$ \hat\mu_k $

（9）粗粒度家族约束
$$
\mathcal{L}_2
=
\sum_{k=1}^{K}
\left(
1-\left\langle
\hat{\mu}_k,
\hat{P}_k
\right\rangle
\right)
+
\left\|
C^{\top}C-I
\right\|_F^2
$$
其中：
$$
C
=
[
\hat{P}_1,
\ldots,
\hat{P}_K
]
$$

* $ \hat P_k $:表示第 \(k\) 个家族的 learnable anchor
* 原理同公式（7）

（10）Latent Replay
$$
\mathcal{L}_{\mathrm{replay}}
=
\mathbb{E}_{(f,y)\sim B_{t-1}}
\left[
\ell(F(G(f)),y)
\right]
$$

* 用于缓解灾难性遗忘
* $B_{t-1}：之前任务保存的 Latent Memory Bank$
* $f：旧样本的 encoder feature$
* $G(f)：重新通过当前 Projection Head$
* $F：分类器$
* $y：旧类别标签$

（11）Random Mixing
$$
z_u
=
\beta z_1
+
(1-\beta)z_2,
\qquad
\beta\sim U(0,1)
$$

* $z_1,z_2：来自不同已知类别的 latent feature$
* $\beta：随机混合比例$
* $z_u：混合出来的 pseudo-unseen feature$
* 结果处于已知类别之间的低密度区域

（12）Unseen Loss
$$
\mathcal{L}_u
=
\max
\left(
0,
\max
\left(
\operatorname{softmax}(\hat{y}_u)
\right)
-
\tau
\right)
$$
其中：
$$
\hat{y}_u
=
F(z_u)
$$

* 论文中，希望模型对 pseudo-unseen，不要对任何一个已知类别非常有信心
* $如果： \max(\operatorname{softmax}(\hat y_u)) > \tau 就产生损失$
* 如果低于阈值，就不惩罚

（13）测试时判断 Unseen
$$
\max
\left(
\operatorname{softmax}
\left(
F(G(f(x)))
\right)
\right)
<
\tau
$$

* 如果一张图片，对所有已知生成模型的最大预测概率都低于阈值，就判断为UnSeen,反之则认为是 Seen，并归因为 FLUX

（14）当前任务分类损失
$$
\mathcal{L}_{\mathrm{cls}}
=
\mathbb{E}_{(x,y)\sim D_t}
\left[
\ell
\left(
F(G(f(x))),
y
\right)
\right]
$$

* 最标准的监督分类损失,学会当前新出现的生成模型
* $D_t：当前任务数据$
* $f(x)：Visual Encoder 特征$
* $G：Projection Head$
* $F：Classifier$
* $y：真实标签$
* $流程： x \rightarrow f(x) \rightarrow G(f(x)) \rightarrow F(\cdot) \rightarrow \text{prediction} ，再和真实标签y做交叉熵$

（15）最终总损失
$$
\mathcal{L}
=
\mathcal{L}_{\mathrm{cls}}
+
\alpha_1\mathcal{L}_1
+
\alpha_2\mathcal{L}_2
+
\alpha_3\mathcal{L}_u
+
\alpha_4\mathcal{L}_{\mathrm{replay}}
$$

* 学新知识+保持层级结构+识别未知+复习旧知识
* $ L_{\text{cls}} $:当前生成模型分类。
* $ L_1 $:模型级细粒度区分。
* $ L_2 $:家族级层级结构。
* $ L_u $:未知生成器识别。
* $ L_{\text{replay}} $:防止灾难性遗忘。

# 实验

实验部分主要围绕四件事展开：**增量归因能力、静态归因能力、各模块是否有效、以及可视化是否支持作者的设计假设。**

作者构建了 **IABench**，包含 28 个生成模型，覆盖 GAN、Diffusion 和自回归模型，并设计了两种实验协议：EP1 用于模拟新模型不断出现的增量归因场景，EP2 用于普通静态归因。

在 EP1 中，IncreFA 在最终任务 \(T_7\) 上仍取得 **78.80%** 的归因准确率，Unseen Accuracy 达到 **98.93%**，说明它既能持续学习新生成模型，也能较好保留旧知识并识别未知生成器。

在 EP2 静态实验中，IncreFA 的平均归因准确率达到 **95.93%**，Authenticity Accuracy 为 **99.97%**，Unseen Accuracy 为 **98.78%**，说明其层级特征表示在普通归因任务中也有效。

消融实验表明，**Latent Replay、细粒度层级约束、家族级约束和 Open-Set Loss 都能带来性能提升**。可视化结果也显示，IncreFA 的特征空间在增量过程中更加稳定，不同生成模型家族之间分离得更清楚。

**IncreFA 在“持续学习新生成模型、不遗忘旧模型、识别未知生成器”这三个方面都表现出了较强性能。**

IncreFA 的主要局限包括：固定的生成模型家族划分、伪未知样本构造较简单、开集识别依赖阈值，以及目前只支持单图像归因。
