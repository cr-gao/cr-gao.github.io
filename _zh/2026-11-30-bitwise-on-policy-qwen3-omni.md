---
layout: post
title: "训推 log-prob 零差异：verl-omni 与 vLLM-Omni 上 Qwen3-Omni 的逐比特 on-policy RL"
description: 让训练侧和采样侧算出逐比特相同的 log-prob，覆盖全参数训练、LoRA 训练和张量并行的 rollout。
date: 2026-11-30
categories: deep-dive
tags: rl-post-training verl vllm numerics
og_image: https://cr-gao.github.io/assets/img/zero_diff/og.png
toc:
  sidebar: left
---

{% include lang_switch.liquid %}

> **TL;DR**
>
> - **问题。** 48 层的 Qwen3-Omni thinker，两侧权重相同、token 相同，连 attention kernel 都已统一，训练侧和采样侧算出的 log-prob 每步仍有 2345–2902 个 response token 对不上，最大相差 0.79 nat。
> - **结果。** 打开 `true_on_policy=true`，对不上的数量降为 0：原始 log-prob 逐元素比较，不设任何容差；每一步如此，经过真实的优化器更新和权重同步之后依然如此。
> - **覆盖范围。** 全参数训练与 LoRA 训练，rollout 张量并行度 1、2、4。
> - **代价。** 变慢的只有采样侧，慢 1.8 到 2.0 倍，所以总代价要看生成在一步里占多大比重。实测整步时间，轻则看不出变化，在 rollout 占比高的负载上最多变长 20%。详见[代价](#cost)一节。

同一份权重，分别加载进训练侧和采样侧；同一串 token，分别喂给两边；再让它们各自算下一个 token 的对数概率。两边算出来的，是同一个数吗？

凭直觉，应该是。可在 Qwen3-Omni thinker 上，答案是否定的。这个模型在 [verl-omni](https://github.com/verl-project/verl-omni) 里用 Hugging Face Transformers 加 FSDP2 训练，用 [vLLM-Omni](https://github.com/vllm-project/vllm-omni) 采样。把模型裁到只剩 4 层，参与比较的 8192 个 token 没有一个相同。换回完整的 48 层，即便我已经给两侧换上了同一个 attention kernel，每步大约 3.2k 到 4.0k 个 token 里仍有 2345 到 2902 个对不上；差得最远的那个 token，两个引擎给出的 log-prob 相差 0.79 nat，换算成概率是 2.2 倍。

这要紧吗？PPO 一类的方法，需要每个采样 token 在“旧策略”下的 log-prob。这个数有两种取法。直接用采样侧报上来的，损失里的 ratio 从一开始就不等于 1；像 verl 默认那样由训练侧重算一遍，这些 token 又并非采自你所说的那个旧策略。无论走哪条路，算法都以为自己是 on-policy，数值上却不是。

那么，两侧究竟能对齐到什么地步？本文要讲的，就是把答案做到“分毫不差”：在真实的训练循环里，每一个比特都相同。下面依次讲两个引擎在哪里分道扬镳，每处差异如何抹平，梯度为何照常工作，以及同样的思路怎样推广到 LoRA 和张量并行的 rollout。

## 什么才算一致 {#what-has-to-match}

“0-diff” 说来容易，也最容易在不知不觉间打折扣，所以先把我给每一次实验定的标准写下来。对每个训练步，只看有效的 response token：

- 采样侧与训练侧用的是同一版权重、同一段 token 历史、同一个采样分布；
- 两边的原始 log-prob dtype 相同，全部为有限值，且不相等的元素个数为 **0**。

不仅如此，经过一次真实的优化器更新和权重同步，以上各条还得再成立一遍。只在刚加载的权重上通过的检查，说明不了什么。

为什么一定要比原始 log-prob？verl 原先报告的是概率之差，也就是先取 `exp` 再比。这样一来，log-prob 上 1 ULP 的差别就被抹掉了，而这项工作要捉的恰恰是这种差别。所以该盯的指标是 `training/rollout_logprobs_mismatch_count`：有几个元素不相等，它就报几个。

这个模式还有一套使用前提：temperature 为 1，不用 top-p 和 top-k，不开 prefix caching，使用同步 trainer，等等。训练侧在启动时逐条检查，把所有不满足的条目放进一条报错里一次列全。道理很简单：与其让某个设置悄悄毁掉逐比特一致，不如干脆拒绝启动。

## 差异出在哪里 {#where-the-two-sides-diverge}

动手修之前，我先把同样的输入逐个喂给两侧的每个算子，对比输出。

| 算子                                                             | HF actor 对比 vLLM-Omni rollout                                                                       |
| ---------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| 同步后的权重、embedding、q/k/v/o 和 gate 的 GEMM、`lm_head`      | 逐比特相同                                                                                            |
| 由同一个 hidden state 算 log-prob（fp32 `log_softmax` + gather） | 逐比特相同                                                                                            |
| RMSNorm、q/k norm                                                | 74% 的元素相同：HF 在乘权重之前先转成 bf16                                                            |
| 残差 + norm                                                      | vLLM 用一个融合 kernel 直接对未舍入的 `x + residual` 做归一化                                         |
| rope                                                             | 73% 相同                                                                                              |
| attention                                                        | HF 默认用 FlashAttention-2，vLLM 在 Hopper 上选 FlashAttention-3：端到端 304 个 token 里有 240 个不同 |
| MoE                                                              | 选中的 expert 完全相同；路由权重的舍入位置不同，expert 的 GEMM 也不同                                 |

有两点格外醒目。其一，最先被怀疑的大矩阵乘法，其实本来就一致。其二，剩下的差异算不上哪一侧的 bug，只是两边各自做了不同的选择：在哪一步舍入，调哪个 kernel，要不要把两个操作融合成一个。

此外还有一个更隐蔽的问题：训练侧自己和自己一致吗？并不一致。同一条序列，只因 pack 时排在不同的序列后面，log-prob 就会变动 3.3e-2。反观 vLLM，在 `VLLM_BATCH_INVARIANT=1` 下是自洽的：decode 与 prefill 一致，单条推理与 32 条组成的 batch 也一致。这说明 rollout 可以作为对齐的目标，也说明训练侧同样需要 batch-invariant 的算子。

## 两侧分头对齐 {#aligning-both-sides}

一种思路是指定一个引擎当基准：所有数值都由推理 kernel 说了算，训练侧只是给它们套一层壳。这项工作换了一种分法：**差异归哪一侧，就在哪一侧修；Transformers 的各层仍保留自己的 `forward`。**

<figure class="zd-fig">
{% include zero_diff/zh/ownership.svg %}
<figcaption>图 1. 每个部件由哪一侧改动。箭头从改动的一侧指向它所对齐的一侧。</figcaption>
</figure>

采样侧的 kernel 不宜改动的地方，由训练侧向采样侧看齐：

- **Attention。** 向 Transformers 的 `AttentionInterface` 注册一个 attention 函数，让它调用 FlashAttention-3 的 varlen kernel，也就是 vLLM 在 Hopper 上用的那一个。序列边界由 pack 之后的 position ids 推出。
- **MoE experts。** 向 `ExpertsInterface` 注册一个 experts 实现，返回 vLLM `fused_experts` kernel 的输出。梯度怎么办，下一节再说。
- **Rope 频率。** 换用一个新的 rotary embedding，和 rollout 一样在 fp32 下把位置与逆频率逐元素相乘。
- **Log-prob 公式。** 先在整个词表上做 fp32 的 `log_softmax`，再 gather，这正是 vLLM sampler 用的公式。verl 原有的两条分支与它都不逐比特相等：4096 个 token 里，一条有 4096 个不同，另一条有 559 个。

差异只在运算顺序的地方，由采样侧向训练侧看齐：

- **RMSNorm、残差相加、rope、MoE 路由。** vLLM-Omni 的 thinker 阶段有一个 `hf_numerics` 选项，打开后这几个算子按 Hugging Face 的顺序和舍入方式执行。每个算子都实现成 torch custom op：torch.compile 把它当作黑盒，没法再把它融合成另一套算术，而它照样能被捕获进 CUDA graph。

为什么要这样分，而不是把改动都压到一侧？若让训练侧的 norm 和路由去模仿推理侧的融合 kernel，就等于多维护一份模型代码。反过来，只让采样侧在四个轻量算子上换一种舍入顺序，改动要小得多，attention 和 experts 这两个真正吃算力的 kernel 也得以保持 vLLM 的原样。

rope 这一项最能说明，病根可以小到什么程度。把模型转成 bf16 时，Hugging Face 的逆频率 buffer 也跟着被舍入成了 bf16，而 rollout 那边一直用 fp32 保存。就这一个 buffer 之差，在一个很小的模型上，1728 个 token 里就有 1724 个对不上。新的实现把频率按 int32 的比特位存放，dtype 转换便动不了它。

## 前向用一个 kernel，梯度走另一个 {#forward-and-gradient}

问题随之而来：训练侧的前向跑的既然是推理 kernel，还怎么训练？

破局的关键在于，0-diff 约束的只是**前向的数值**。反向传播不与任何东西比较，自然也无须与任何东西逐比特相等。于是每个部件怎么正确、怎么省事，就怎么拿梯度：

| 部件                | 前向数值                              | 反向                                           |
| ------------------- | ------------------------------------- | ---------------------------------------------- |
| attention           | hub 上的 FlashAttention-3 kernel      | kernel 自带的 backward                         |
| MoE experts         | vLLM `fused_experts`，在 `no_grad` 下 | Transformers 的 `grouped_mm` experts，输入相同 |
| RMSNorm、残差、路由 | 原生 Transformers 模块                | 普通 autograd                                  |
| rope                | 逐元素 fp32，在 `no_grad` 下          | 不需要，没有参数                               |
| log-prob            | fp32 `log_softmax` + gather           | 普通 autograd                                  |

其中最有意思的是 experts。`fused_experts` 压根没有 backward，所以前向要跑两遍：一遍走融合 kernel，取它的数值；一遍走 `grouped_mm`，建出计算图。再由一个很小的 autograd function 把两者接起来，对外返回前者的值，梯度则交给后者。

```python
class _ValueWithGradientOf(torch.autograd.Function):
    """Returns ``value`` and sends its gradient to ``reference``."""

    @staticmethod
    def forward(ctx, reference, value):
        return value.view_as(value)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None
```

这样的梯度“对”吗？它是 `grouped_mm` 在同一输入上的精确梯度，而两个前向之间只差舍入。同样的做法用在 attention 上时，我做过一次核对：用注册的 kernel 算出的梯度，与 Hugging Face 的 sdpa 路径相比，相对 L2 误差在 1.4e-3 到 2.0e-2 之间，和 Hugging Face 自家的 eager 路径与 sdpa 之间的差距落在同一区间。代价也明摆着：只要需要梯度，每个 MoE 层的 experts 都得跑两遍。

## LoRA

对一个 31.7B 参数的模型做全参数训练，毕竟不是多数人的用法。换成 LoRA，同样的保证还在吗？

不会自动成立。用合并式 LoRA 时，采样侧拿到的是普通权重 `W + B @ A * scaling`，根本没有 LoRA 算子；训练侧 PEFT 的前向算的却是另一个式子：`base(x) + B(A(x)) * scaling`。数学上等价，舍入却不同。

办法是让训练侧的 LoRA linear 直接用合并后的权重做前向，这样两侧都是“一份权重、一次 linear”。合并这一步本身在 autograd 图里，梯度照样能传到 `A` 和 `B`。

计划如此，小模型上也确实跑通了。可一上 48 层模型就失败了，每步有几千个 token 对不上。问题出在哪？我先后排查了三个假设。前两个被离线实验否定：matmul 按行分片来算，与整块算逐比特相等；分片张量相乘也是如此。第三个成立：

**同一个 bf16 matmul，在 CPU 上算和在 GPU 上算，结果不一样。** 取一个真实 projection 大小、rank 为 32 的 `B @ A`，8,388,608 个元素中有 179 个不同；换成 fp32，则一个也没有。

开启 parameter offload 后，导出权重时 adapter 的分片停在 CPU 上，采样侧拿到的便是 CPU 上算出的合并结果，训练侧的前向却是在 GPU 上合并的。每个 projection 大约两百个元素，各差一个 bf16 的最小步长，这就够了。

规矩由此定下：**合并只能有一种定义，导出与前向共用**。用完整张量而非分片，用前向的 dtype，在训练所在的设备上算。照此改完，48 层的实验全部归零。

## 张量并行的 rollout {#tensor-parallel-rollouts}

recipe 里的 rollout 都开着张量并行，一个只在 TP=1 下成立的模式不过是个演示。到了 TP=2，哪里变了？

开了 TP，vLLM 的 row-parallel 层（attention 的输出投影和 MoE experts）会在每个 rank 上各算出一份 bf16 的部分结果。在 batch invariance 下，all-reduce 按 rank 的顺序在 fp32 里把它们加起来，最后只舍入一次。训练侧则是对全部特征做一次 matmul，舍入的方式不一样。

所以训练侧要把采样侧的求和原样重演一遍：把这两类层按 rank 拆开，再用同样的方式把部分结果加起来。

```python
def _tensor_parallel_sum(partials: list[torch.Tensor]) -> torch.Tensor:
    total = partials[0].float()
    for partial in partials[1:]:
        total = total + partial.float()
    return total.to(partials[0].dtype)
```

column-parallel 的层，即 q/k/v、embedding 和 `lm_head`，无须改动。对照实验也符合预期：rollout 用 TP=4，训练侧却按 2 个 rank 求和，每步就有 2524 到 2625 个 token 对不上。

还有一个硬件条件需要留意：超过两个 rank 时，GPU 之间必须两两互联，否则 vLLM 不会启用固定顺序的 all-reduce。

## 结果 {#results}

<figure class="zd-fig">
{% include zero_diff/zh/mismatch.svg %}
<figcaption>图 2. 每个训练步中，rollout 与 actor 的 log-prob 不相同的 response token 占比，rollout 为 TP=2。“模式关”一组里，actor 仍保留 FlashAttention-3 kernel，其余对齐全部关闭。</figcaption>
</figure>

表中每一行都是 48 层的 thinker（31.72B 参数，其中 28.99B 属于 experts），跑在 H20 GPU 上，rollout 开着 CUDA graph。

| 训练方式                                                           | Rollout TP | 步数            | 不一致的 token 数，模式开 | 模式关           |
| ------------------------------------------------------------------ | ---------- | --------------- | ------------------------- | ---------------- |
| 全参数，experts 冻结                                               | 1          | 5 × 32768 token | 0                         | 每步 2345–2902   |
| 全参数，experts 可训练                                             | 1 和 2     | 9               | 0                         |                  |
| 全参数，experts 可训练，recipe 的内存布局                          | 2          | 5               | 0                         | 每步 2070–2655   |
| LoRA                                                               | 1 和 2     | 每次运行 3–4 步 | 0                         | 每步 2259–2724   |
| LoRA，全参数（experts 冻结、可训练）                               | 4          | 10              | 0                         |                  |
| LoRA，全参数（experts 冻结、可训练），每条 response 1,024 个 token | 2          | 每次运行 7 步   | 0                         | 每步 29259–30438 |

小学习率下的实验，会不会只是个不痛不痒的测试？这个担心不无道理。在 recipe 的学习率 3e-6 和 bf16 权重下，每次同步只有 1.38% 到 3.92% 的 expert 元素发生变化，且各自只动一个 bf16 步长。为此我又用 1e-4 跑了一遍，这时发生变化的元素占 38.8% 到 79.0%，计数依然是零。

TP=4 的结果是在单台 4×H20 的机器上测的，任意两块 GPU 之间都有 NVLink 直连。

## 代价 {#cost}

打开这个模式，一个训练步要多花多少时间？这里只报整步时间，并在每个数字旁注明负载：单拿一个 rollout benchmark 出来，说明不了一次训练的快慢。

<figure class="zd-fig">
{% include zero_diff/zh/step_time.svg %}
<figcaption>图 3. 按阶段拆分的整步时间。48 层 thinker，TP=2 rollout，每步 16 个 prompt × 2 个采样，每组配置各跑一次。前三组跑在两块 H20 上，rollout 引擎常驻显存；最后一组采用 recipe 的内存布局，跑在四块 GPU 上，训练与生成轮流使用显存，纵轴刻度单独设置。</figcaption>
</figure>

下表是同一批数字，单位为秒。“自然长度”指每步约 3,300 个 response token；“1,024 token”指把每条 response 都强制生成到长度上限，每步共 32,768 个 response token。

| 负载                                                   | 配置               | 整步  | 生成  | 旧 log-prob | Actor 更新 | 权重同步 |
| ------------------------------------------------------ | ------------------ | ----- | ----- | ----------- | ---------- | -------- |
| LoRA，自然长度                                         | 模式关             | 12.57 | 1.81  | 1.36        | 2.70       | 6.40     |
|                                                        | 模式开             | 11.20 | 3.32  | 1.24        | 2.37       | 3.96     |
|                                                        | 开 + `bypass_mode` | 10.06 | 3.50  | 0.05        | 2.42       | 3.80     |
| LoRA，1,024 token                                      | 模式关             | 29.37 | 10.99 | 2.52        | 8.56       | 7.02     |
|                                                        | 模式开             | 34.18 | 21.41 | 1.84        | 6.62       | 4.03     |
|                                                        | 开 + `bypass_mode` | 32.54 | 21.59 | 0.05        | 6.73       | 3.89     |
| 全参数，experts 冻结，1,024 token                      | 模式关             | 28.32 | 11.10 | 2.54        | 9.62       | 4.78     |
|                                                        | 模式开             | 34.05 | 20.82 | 1.80        | 7.53       | 3.62     |
| 全参数，experts 可训练，1,024 token，recipe 的内存布局 | 模式关             | 78.24 | 9.90  | 19.76       | 26.09      | 22.22    |
|                                                        | 模式开             | 82.41 | 19.84 | 17.69       | 23.45      | 21.14    |

“模式关”指同一个 recipe 设 `true_on_policy=False`，且两侧都关闭 batch invariance。actor 仍保留 FlashAttention-3 kernel，所以对照组与开启模式之间，差的只是对齐工作本身，而不是 attention kernel。

时间花到哪儿去了？**花在生成上，而且只花在生成上。** 模式打开后，rollout 慢了 1.8 到 2.0 倍。TP=2 下单独的 rollout benchmark 显示，这笔开销的大头来自 vLLM 的 batch-invariant 模式，而不是那几个按 Hugging Face 顺序执行的算子：默认 3243 tokens/s，只开 batch invariance 降到 1749，两者都开是 1497。

训练侧呢？experts 跑两遍，按理该多花些时间，实测却看不出来：每一组对比里，旧 log-prob 的重算和 actor 更新在模式打开后反倒都略快一点。

那么一整步算下来是多少？这取决于生成在一步里的占比。

- **rollout 占比高的步**（每条 response 强制到 1,024 个 token）：LoRA 变长 16%；全参数、experts 冻结时变长 20%；experts 可训练并采用 recipe 内存布局时变长 5%。这种布局会在阶段之间把参数和优化器状态卸到 CPU，约 80 s 的一步里，训练侧的三个阶段就占去 62 到 68 s，同样多出来的生成时间也就不那么显眼了。
- **配合 `bypass_mode`**（LoRA）：变长 11%，而不是 16%。两侧既然已经逐比特相等，训练侧重算旧 log-prob 得到的就是采样侧早已报告的数，这一遍可以直接省掉。这里每步能省 1.1 到 1.6 s。
- **短 response，LoRA**：模式打开后，一步反而短了 1.4 s。难道逐比特一致还能提速？并非如此。我把权重同步拆开逐段计时，发现差距全在一处：把 adapter 合并进基座权重，模式关时每次同步要 2.6 s，模式开时只要 0.4 s。原因是这个模式在 GPU 上以 bf16 合并完整张量，而默认的导出是在每个 rank 的分片上走 PEFT 的合并；接收侧的耗时两种情况下相同。所以这笔节省该记在合并路径头上，与 on-policy 训练无关。它同样藏在上面 LoRA 的数字里：两组都刨去权重同步，rollout 占比高的 LoRA 步是变长 35%，而不是 16%。
- **短 response，全参数**：没有合并可省，模式打开后一步长 1.4 s，11.93 s 对 10.53 s。

这里有个测量上的坑，值得一提。trainer 默认每 2 s 才查看一次 rollout 是否完成，它报告的生成时间于是被向上取整到 2 s 的整数倍。我第一批实验在短负载上测得 2.03 s 对 4.03 s，背后的真实差距几乎可以是任何值。上面的数字都是把轮询间隔调到 0.05 s 后测的；除一组以外，每步都比默认设置下短 0.6 到 1.6 s。

还有两组较早的测量，覆盖了表里没有的情形，都是 2 s 轮询、短 response、各跑一次。experts 可训练、recipe 内存布局、TP=2 时，短 response 的一步在模式关时为 56.29 s，模式开时为 55.61 s，单步耗时在 54.0 到 57.4 s 之间。rollout 为 TP=1 时，LoRA 开与不开都是 12.89 s；全参数、experts 冻结则是模式关 10.70 s，模式开 14.48 s。

## 怎样守住这个零 {#keeping-it-at-zero}

逐比特一致天生脆弱：依赖里换掉一个 kernel，它就没了，而且不会有任何报错。靠什么守住？

- **启动时的前提检查**，把会破坏一致性的设置挡在门外。
- **一道 gate**：在两块 GPU 上训练一个随机初始化的小 thinker，检查第 1 步和第 2 步的计数都为零，且两步之间的梯度范数不为零。它的第三个阶段用合并式 LoRA 再走一遍。
- **一个 CPU 测试**：每次 CI 都把 vLLM-Omni 的 norm、残差、rope 和路由算子与 Transformers 的对应模块逐比特比较。它看不到 kernel 层面的差异，所以 vLLM、CUDA 或 cuBLAS 升级之后，gate 必须重跑。

那些“本来就相等”的 GEMM 也不能掉以轻心。在锁定的版本上，它们每一次都逐比特相等；但这只是测量结果，并不是 kernel 给出的承诺。

## 尚未验证的 {#not-tested}

- 真实数据集，以及逐比特一致对收敛有没有影响。上面所有实验用的都是 dummy 文本数据，只跑了寥寥数步。
- 多模态输入。这个模式目前只覆盖纯文本 prompt；batch 里一旦带有图像、视频或音频特征，actor 会直接报错。
- Hopper 以外的 GPU。
- 重复实验。多数配置只跑了一次。

## 现状与致谢 {#status-and-thanks}

全参数模式已合入 verl-omni（[#898](https://github.com/verl-project/verl-omni/pull/898)），用法见[文档](https://github.com/verl-project/verl-omni/blob/main/docs/algo/true_on_policy.md)。张量并行 rollout 在 vLLM-Omni 一侧的改动也已合入（[vllm-omni #11051](https://github.com/vllm-project/vllm-omni/pull/11051)）。LoRA 以及张量并行在训练侧的部分，还在一个尚未合入的 PR 里（[verl-omni #952](https://github.com/verl-project/verl-omni/pull/952)）。

这项工作站在前人的肩膀上：verl 中 DeepSeek-V4 的 true on-policy recipe（[#7688](https://github.com/verl-project/verl/pull/7688)）、vLLM 的 [batch invariance](https://docs.vllm.ai/en/stable/features/batch_invariance/)，以及 Thinking Machines 那篇[讲 batch-invariant kernel 的文章](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)。verl-omni 之外的配套改动有 [verl #8025](https://github.com/verl-project/verl/pull/8025)、[verl #8026](https://github.com/verl-project/verl/pull/8026) 和 [vllm-omni #8186](https://github.com/vllm-project/vllm-omni/pull/8186)。
