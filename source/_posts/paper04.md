---
title: paper04
categories:
  - 文章阅读
tags:
  - AIGC图像检测
  - 跨生成器泛化
  - 图像篡改检测
  - 数据集
description: "📌DailyBench: A Unified Benchmark for AI-Generated and Manipulated Images from Modern Generative Models"
mathjax: true
date: 2026-11-14 20:32:00
---

# 背景

DailyBench 想解决的问题是：**以前的数据集越来越难反映现代 AI 图像生成与编辑的真实难度，导致检测模型在旧数据上表现很好，遇到新生成器和局部篡改却容易失效。**

现有基准主要有三个不足：真实图像来源相对单一、生成模型更新不及时、过于关注整图生成而忽略局部编辑。比如只把照片中的一个人物替换掉，其余部分仍是真实的，检测难度就明显增加。

**核心问题：检测器能否同时识别“整张 AI 生成”和“局部 AI 修改”的图片？**

# 贡献

1. **提出 DailyBench**：约 27 万张真实与伪造图像样本，其中约 14 万张为 AI 生成或编辑图像，覆盖现代开源与商业生成器。
2. **构建两个子集**：FakeBench 测试整图生成检测，ManipulationBench 测试局部修补、物体删除与替换。
3. **提出 FPD（Fake-Preference Detector）**：通过双路径特征（DPF）、级联压缩分类器（CCC）和假图像偏好采样器（FPS），改进真假图像二分类。
4. **揭示泛化问题**：许多模型在旧基准上表现很好，但在新生成器和局部编辑场景中显著退化。

# 方法

核心思路：**构建更接近真实场景的基准 DailyBench + 提供针对假图像识别偏差的检测器 FPD。**

~~~
CLIP（Contrastive Language-Image Pre-training，对比式语言-图像预训练） 是 OpenAI 在 2021 年提出的一种视觉语言预训练模型，其核心思想是：通过对比学习，将图像和文本映射到同一个特征空间，使模型能够理解图像与文本之间的语义关系。
CLIP 主要由两个编码器组成：
- Image Encoder（图像编码器）：将图像转换成特征向量，可以采用 ResNet 或 ViT。
- Text Encoder（文本编码器）：将文本转换成特征向量，采用 Transformer。
CLIP 的核心：对比学习（Contrastive Learning）：让相互匹配的样本在特征空间中相互靠近，让不匹配的样本相互远离。
建议学习路线：Transformer(理解注意力机制)-->ViT(理解图像如何转换为 Token)-->CLIP(理解图文对比学习与预训练)-->DINOv2 / DINOv3（理解自监督视觉特征学习）
~~~

---

~~~
CLS 是 Classification Token（分类标记）
在 ViT 架构中，输入图像首先被划分成多个图像块（Patch），然后将这些图像块转换为特征向量。除此之外，模型还会在序列中添加一个特殊的、可学习的 CLS Token。
CLS Token 本身不对应图像中的任何一个具体区域，而是在经过多层 Transformer 的自注意力机制后，不断与其他 Patch Token 进行信息交互，从而形成整张图像的全局特征表示。
可以将 CLS Token 理解为一个负责汇总整张图像信息的特殊 Token。
~~~

---

~~~
DINOv3（2025）是 Meta AI 发布的一系列自监督视觉基础模型（Self-Supervised Vision Foundation Models）。
它的核心能力不是直接分类图像，而是将图像转换成具有丰富语义和空间信息的特征表示，供下游的分类、检测、分割等任务使用。


~~~



## 图解

**图 2：DailyBench 的构建流程（原论文第 4 页）**

~~~text
真实图像（LAION-Aesthetics V2）
          ↓
质量筛选（美学分数≥6、短边≥512）
          ↓
Qwen3-VL 生成图片描述 T
          ├──→ 文生图模型生成完整假图 → 质量筛选 → FakeBench
          └──→ 提取物体名称 + GroundingDINO 定位
                            ↓
                    遮挡修补 / 删除 / 替换
                            ↓
                         质量筛选 → ManipulationBench
~~~

- **FakeBench**：用相同图片描述生成新的整张 AI 图片，包含 SD3.5、FLUX 系列、Qwen-Image、Z-Image、Nano Banana 2 和 GPT-Image 2 等模型。
- **ManipulationBench**：在真实图片上进行局部修改，使用 FLUX-Fill、Qwen-Image-Edit、Step1X-Edit 等模型。物体定位使用 GroundingDINO，主要保留目标框占图像 **2%～30%** 的对象。

**图 5：FPD 的检测流程（原论文第 16 页）**

~~~text
图片 I
  ↓
DINOv3-Large 图像编码器（主干冻结，LoRA 微调）
  ├──→ Semantic Pathway(语义路径)：提取 [CLS]，看全局
  └──→ Latent Pathway(潜在特征路径)：Patch Token 平均池化，补充局部信息
                         ↓
                     Concatenate（拼接）
                         ↓
            CCC：三层逐级压缩特征维度
                         ↓
                   真 / 假二分类

训练阶段：FPS 调整每批样本比例（假:真 = 5:3）
~~~

**DPF（Dual-Pathway Feature）**：并非两个独立的视觉网络，而是从同一个 DINOv3 提取两种特征。`[CLS]` 概括整图信息；Patch Token 的平均值补充各个图像块的信息。**Semantic Pathway（语义路径）和 Latent Pathway（潜在特征路径）共同组成了 Dual-Pathway Feature（双路径特征提取模块）**。

**CCC（Cascaded Compression Classifier）**：像逐层筛选信息一样，连续压缩高维特征，最后得到真假概率。

**FPS（Fake-Preference Sampler）**：训练时适当增加假图数量，缓解检测器“总把图片判成真”的倾向；测试数据比例不变。

## 公式

~~~text
公式（1）      文本生成整张假图
公式（2）      遮挡区域修补 / 物体删除与替换
公式（3）      文本指令编辑真实图片

公式（4）      DINOv3 提取图像 Token
公式（5）      全局特征 + Patch 平均特征
公式（6）      CCC 逐级压缩
公式（7）      输出假图概率
公式（8）      FPS 增加假图采样比例
~~~

（1）整图生成

$$
(1)F = G(T)
$$

- $T$：真实图片对应的文字描述；$G$：文生图模型；$F$：生成的假图。

（2）基于遮罩的局部修改（基于图像修补的篡改：Inpainting，人为指定修改位置）

$$
F_R = \operatorname{FLUX\!\text{-}\!Fill}(T,I,M_R)
$$

$$
F_{M/S}=\operatorname{FLUX\!\text{-}\!Fill}(T_{M/S},I,M_O)
$$

- $I$：真实图片；$M_R$：随机遮罩；$M_O$：物体遮罩；$F_R$：区域重绘结果；$F_M/F_S$：物体删除 / 替换结果。

（3）根据指令编辑图片（基于图像编辑的篡改：Editing，由模型理解编辑指令）

$$
F_{M/S}=I_G(P_{M/S},I)
$$

- $I_G$：图像编辑生成模型；$P_{M/S}$：删除 / 替换物体的文本指令。

（4）DINOv3 提取 Token

$$
E=\mathcal{E}(I)=[e_{\mathrm{cls}};e_1;\ldots;e_L]\in\mathbb{R}^{(L+1)\times C}
$$

- $e_{\mathrm{cls}}$：整图的 `[CLS]` 特征；$e_i$：第 $i$ 个图像块的特征；$L$：图像块数量；$C$：特征维度。

（5）双路径特征融合

$$
E_c=e_{\mathrm{cls}},\qquad E_l=\frac{1}{L}\sum_{i=1}^{L}e_i
$$

$$
E_f=[E_c;E_l]\in\mathbb{R}^{2C}
$$

- $E_c$ 看整体，$E_l$ 汇总各个图像块；$[\ ;\ ]$ 表示**拼接**，所以特征维度从 $C$ 变成 $2C$。

（6）级联压缩分类器 CCC（将公式（5）得到的高维特征逐步压缩、融合，最终得到更加适合真假分类的特征表示。）

$$
h_0=E_f,\qquad h_k=\phi_k(W_kh_{k-1}+b_k)
$$

$$
K=3,\qquad d_k=\frac{1}{2}d_{k-1}
$$

- $W_k,b_k$：可训练参数；$\phi_k$：非线性变换。每层把特征维度减半，共压缩三次。
- 特征压缩原因：
- 特征冗余（Feature Redundancy）： 两条路径都来自 DINOv3，拼接后的特征可能包含部分重复或与真假检测无关的信息。
- 非线性特征交互（Nonlinear Interactions）： 两条路径虽然已经拼接在一起，但还需要进一步学习两种特征之间复杂的关联。

（7）输出假图概率（将（6）中的特征向量转换为一个概率，用于判断输入图像是否为 AI 生成或篡改的图像）

$$
z=w_o^{\top}h_K+b_o,\qquad p(y=\mathrm{fake}\mid I)=\sigma(z)
$$

- $\sigma$ 是 Sigmoid 函数，把分类分数转成 $0\sim 1$ 的假图概率；论文以 **0.5** 为分类阈值。
- 线性变换，计算预测值（Logit）：z:原始预测值（Logit）
- 通过 Sigmoid 函数，将预测值转换为概率。p(y=fake|I)给定图像 \(I\)，模型预测其为假图的概率

（8）假图像偏好采样 FPS

$$
N=N_r+N_f,\qquad N_f>N_r
$$

- $N_r$：每批真实图像数量；$N_f$：每批假图像数量。论文消融实验中，**假图:真图 = 5:3** 效果较均衡。

# 实验

主要验证：**现代生成图像是否更难检测、FPD 是否有效，以及换用新生成器训练能否提升泛化。**

1. **旧模型训练 → 新模型测试**：FPD 在 FakeBench 上平均准确率 **79.79%**，优于 DINO-Det 的 **76.50%**；但在 ManipulationBench 上仅 **58.77%**（平衡准确率 **63.41%**），并非所有方法中最优。
2. **改用 Qwen-Image-Train**：FPD 的 FakeBench 平均准确率提升到 **95.99%**，但 ManipulationBench 仍只有 **56.89%**（平衡准确率 **63.21%**）。说明学会识别现代整图生成，**不等于**学会识别局部篡改。
3. **跨域泛化与鲁棒性**：使用 Qwen-Image-Train 后，FPD 在四类野外基准上的平均平衡准确率达到 **85.00%**；JPEG 压缩和高斯模糊测试中也表现较稳健。
4. **消融实验**：在 Chameleon 上，DINOv3 基线平均准确率为 **89.61%**；加入 CCC、DPF、FPS 后达到 **93.96%**。其中假图准确率由 **78.73%** 提高到 **93.46%**。

**总结**：DailyBench 的最大价值是证明了 **现代整图生成检测与局部篡改检测存在明显差距**。FPD 提供了一种有效的二分类基线，但它并不负责定位篡改区域，也没有彻底解决局部编辑检测问题。

**局限**：商业生成器样本较少、真实图片仍主要来自 LAION，编辑操作主要覆盖修补 / 删除 / 替换；随着新生成器不断出现，基准也需要持续更新。
