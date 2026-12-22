---
layout: post
title: "在 verl-omni 里对齐 Qwen3-Omni 的训推 log-prob"
description: 同一个 token 在采样、重算和更新时各有一份 log-prob。以 Qwen3-Omni 为例，分析三次计算产生差异的原因，以及逐位对齐对训练耗时的影响。
date: 2026-11-30
categories: deep-dive
tags: rl-post-training verl vllm numerics
og_image: https://cr-gao.github.io/assets/img/zero_diff/og.png
toc:
  sidebar: left
---

{% include lang_switch.liquid %}

在 on-policy 强化学习中，计算损失时用到的旧策略，就是采样这批数据的策略。实际训练时，同一个策略往往有两套实现。

以 [verl-omni](https://github.com/verl-project/verl-omni) 为例。生成回复（rollout）时，[vLLM-Omni](https://github.com/vllm-project/vllm-omni) 根据已有的上下文逐个采样 token。训练时，策略模型（actor）用 Hugging Face Transformers 和 FSDP2 对整条回复重新计算概率。

两个引擎加载了相同的权重，给定相同的上下文，它们为同一个 token 算出的概率也相同吗？

下面是 Qwen3-Omni thinker 一次 LoRA 训练的第一步日志。此时模型参数还没有更新。

```text
actor/old_logprobs_mismatch_count
    0
training/rollout_logprobs_mismatch_count
    29259
```

这一批有 32,768 个回复 token。按第一个指标看，所有 token 的对数概率（log-prob）都相同。按第二个指标看，有 29,259 个不同。这两个指标各自在比较什么？

## 同一个 token 的三份 log-prob {#what-has-to-match}

在 verl 默认的训练流程中，同一个 token 的 log-prob 会计算三次。

1. **采样时**，vLLM-Omni 记录采样到的 token 的 log-prob，存入 `rollout_log_probs`。
2. **重算时**，actor 一次读入整条序列，将各个回复 token 的 log-prob 存入 `old_log_probs`。
3. **更新时**，actor 再做一次前向计算，用这次的 log-prob 计算策略损失，并通过反向传播求出参数梯度。

第一个指标比较重算和更新，衡量的是 actor 两次前向的结果是否一致。第二个指标比较采样和重算，衡量的是 rollout 和 actor 的结果是否一致。

上面的实验在两张 H20 上运行，rollout 使用两路张量并行（TP=2），每步生成 32 条长度为 1,024 个 token 的回复。启用 `true_on_policy` 后，连续 7 步共 229,376 个 token 的三份 log-prob 逐位相同。[平均每步耗时](#cost)从 29.37 秒增加到 34.18 秒。

为什么要区分采样和重算？以 PPO 为例，单个 token 的概率比为 `exp(log_prob - old_log_prob)`。假设采样时某个 token 的概率为 0.1，actor 在更新前的两次前向都得到 0.2。用重算结果作分母，概率比为 0.2 / 0.2 = 1。用采样时记录的概率作分母，概率比为 0.2 / 0.1 = 2。两种情况下模型参数都还没有更新。

另一组实验冻结了 48 层模型中混合专家（MoE）层的所有 expert 权重。rollout 使用 TP=1，遇到结束符就停止生成。两个引擎都使用 FlashAttention-3。连续 5 步中，每步约 3,200 到 4,000 个回复 token，有 2,345 到 2,902 个 log-prob 不同。最大的 log-prob 差值为 0.79 nat，对应的概率之比约为 2.2。

差异出现得频繁，并不意味着每次的差异都大。在[一个 4 层模型的实验](https://github.com/verl-project/verl-omni/issues/637)中，两组概率的相关系数为 0.998，但 8,192 个 token 的 log-prob 无一相同。

本文比较的是有效回复 token 的 log-prob。固定权重版本、token 历史和采样设置后，如果两组 log-prob 的 dtype 相同、所有值都有限，且逐元素用 `!=` 比较得到的差异数为 0，就称两组结果逐位一致。直接比较概率可能漏掉一部分差异，因为取指数时也会发生舍入。例如，`-0.10000000149` 和 `-0.10000000894` 是两个不同的 fp32 数，取 `exp` 后都得到 `0.90483743`。

## 同一条序列在不同 batch 中的结果 {#where-the-two-sides-diverge}

rollout 每次生成一个 token，actor 则把多条完整的序列拼在一起计算。即使使用同一个引擎，这两种组织输入的方式也可能影响结果。

例如，将序列 A 分别放在 B 和 C 后面，得到 `[B, A]` 和 `[C, A]`。由于 attention 不跨越序列边界，A 中每个 token 能看到的上下文在两次计算中都相同。在 actor 上，A 中同一个 token 的 log-prob 最多相差 0.033。

这种差异可以来自矩阵形状的变化。同一个矩阵乘法，kernel 可能根据输入形状选择不同的分块方式，从而改变浮点数的累加顺序。如果一条序列的计算结果与同一批次中的其他序列无关，就称这个计算具有 [batch invariance](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)。

在 vLLM 中启用 `VLLM_BATCH_INVARIANT=1` 后，将 decode 生成的序列重新作为 prefill 输入，256 个 token 的 log-prob 全部相同。同一条序列单独计算和放在 32 条序列的 batch 中计算，结果也相同。verl-omni 的 `fsdp_config.batch_invariant=true` 会给 actor 启用相应的 kernel，同时为 rollout 设置这个环境变量。

## 两个引擎的算子实现 {#aligning-both-sides}

比较两个引擎时，可以把同一个算子的输入固定下来。例如，将同一份 hidden state 分别输入 Transformers 和 vLLM 的 RMSNorm，就可以单独考察 RMSNorm 的影响。如果直接比较两次完整前向中这一层的输出，差异还包含了前面各层累积的误差。

| 比较对象                                                        | 相同输入下的结果                                                  |
| --------------------------------------------------------------- | ----------------------------------------------------------------- |
| 同步后的权重、embedding、Q/K/V/O 投影、gate 的矩阵乘、`lm_head` | 逐位相同                                                          |
| RMSNorm、Q/K norm                                               | 74% 的元素相同。Transformers 在乘权重前将归一化结果转回 bf16      |
| 残差相加和归一化                                                | vLLM 的融合 kernel 在 `x + residual` 舍入到 bf16 前计算归一化结果 |
| 旋转位置编码（RoPE）                                            | 73% 的元素相同                                                    |
| MoE                                                             | 选中的 expert 相同。路由权重的舍入时机和 expert 的矩阵乘实现不同  |

图 1 总结了两边对齐这些算子的方式。启用 `hf_numerics` 后，vLLM-Omni 的 thinker 按照 Transformers 的顺序计算 RMSNorm、残差相加、RoPE 旋转和 MoE 路由，并在相同的位置舍入。attention 和 MoE experts 则由 actor 直接调用 vLLM 的 kernel。

<figure class="zd-fig">
{% include zero_diff/zh/ownership.svg %}
<figcaption>图 1. 箭头指向作为参照的实现。例如，actor 采用 vLLM 的 attention kernel，rollout 采用 Transformers 的 RMSNorm 运算顺序。</figcaption>
</figure>

**RoPE 的频率和旋转。** RoPE 先根据位置和逆频率计算旋转角度，再用这个角度旋转 Q 和 K。图中这两步分别涉及 actor 和 rollout。

Transformers 将逆频率 `inv_freq` 保存在浮点 buffer 中。调用 `model.to(torch.bfloat16)` 时，这个 buffer 会随模型权重一起转成 bf16。之后即使在 fp32 下计算角度，输入的逆频率也已经舍入过一次。rollout 则始终保留 fp32 的逆频率。

在一个 4 层模型上，固定其他算子的实现，只改变模型加载时的精度，就可以观察到这一差异。使用 Transformers 5.19.0 自带的 rotary embedding，以 fp32 加载模型时，两步的差异数都是 0。改用训练脚本中的 bf16 加载方式后，第一步的 1,728 个 token 中有 1,724 个 log-prob 不同，第二步的 1,410 个全部不同。

actor 可以用一个整数 buffer 保存 fp32 逆频率的原始比特。

```python
inv_freq_bits = inv_freq.float().view(torch.int32)
# 计算旋转角度时
freqs = position_ids[..., None].float() * inv_freq_bits.view(torch.float32)
```

`view` 改变的是同一段内存的读取方式。模型转换浮点精度时会跳过整数 buffer，计算角度时再将它视为 fp32。旋转 Q 和 K 时，rollout 使用 `hf_numerics` 中的实现。这里和其他几个需要保留运算顺序的算子都使用 PyTorch 自定义算子，因而 `torch.compile` 不会重新融合内部运算，CUDA graph 仍可捕获它们。

**Attention。** 实验环境中，Transformers 默认使用 FlashAttention-2，vLLM 在 Hopper 上使用 FlashAttention-3。比较 304 个 token 的最终 log-prob，两边使用各自的默认实现时有 240 个不同，都使用 FlashAttention-2 时有 189 个不同，都使用 FlashAttention-3 时差异数为 0。

actor 通过 `AttentionInterface` 注册 vLLM 使用的 FlashAttention-3 变长序列 kernel。拼接后的 position ID 每次从 0 开始，标记一条新序列的起点。

**从 logits 到 log-prob。** vLLM 0.33.0 的 V1 sampler 在整个词表上用 fp32 计算 `log_softmax`，再用 `gather` 取出采样 token 对应的值。给定相同的 logits，在 4,096 个 token 上，verl 原有的两种实现与 sampler 分别有 4,096 和 559 个结果不同。actor 采用相同的计算顺序后，差异数为 0。

## MoE 的前向和反向传播 {#forward-and-gradient}

actor 重算旧策略的 log-prob 时，只需要做前向计算。更新模型时，还需要计算损失对参数的梯度。FlashAttention-3 提供了对应的反向实现。vLLM 的 `fused_experts` 只实现了前向计算。

因此，actor 在重算时直接返回 `fused_experts` 的结果。在更新时，注册到 `ExpertsInterface` 的实现会将相同的 hidden state、expert 编号和路由权重再输入 Transformers 的 `grouped_mm`，由后者建立计算图。

在下面的函数中，`value` 是 `fused_experts` 在 `no_grad` 下的输出，`reference` 是 `grouped_mm` 的输出。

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

下一层接收 `value`。反向传播时，函数将上游梯度 `grad_output` 传给 `reference`，autograd 沿 `grouped_mm` 的计算图求导。这里对齐的是前向计算的结果。需要梯度时，每个 MoE 层都会计算两次 expert 的输出。

attention 的梯度可以单独比较。固定输入和损失函数，以 Transformers 的 SDPA 实现为参照，在 12 个梯度张量上，FlashAttention-3 的相对 L2 误差为 1.4e-3 到 2.0e-2，Transformers 的 eager 实现为 2.2e-3 到 3.1e-2。

## LoRA 的权重合并 {#lora}

全参训练时，actor 将权重同步给 rollout，两边使用同一份权重矩阵。使用 LoRA 时，还需要考虑 adapter 在哪一步合并。

例如，设线性层的基座权重为 `W`，LoRA 的两个矩阵为 `A` 和 `B`。PEFT 默认分别计算基座和 adapter 的输出，得到 `base(x) + B(A(x)) * scaling`。使用合并式 LoRA 的 rollout 接收的是 `W + (B @ A) * scaling`，只执行一次线性变换。两种写法在实数运算下等价，bf16 运算中间结果的舍入位置不同。

actor 也可以先合并权重，再执行线性变换。合并操作在计算图中，梯度可以传回 `A` 和 `B`。这个改动在小模型上使 log-prob 逐位相同。在 48 层模型上，第一次更新后仍有数千个 token 的结果不同。

两组实验的一个区别是参数卸载（parameter offload）。48 层模型导出权重时，adapter 的分片在 CPU 上，而 actor 前向时在 GPU 上合并权重。分片方式和计算设备对结果的影响可以分开考察。

按行把 `B @ A` 拆成两次矩阵乘法再拼接，结果与整块计算逐位相同。用两个沿第 0 维分片的 DTensor 做同样的实验，结果也相同。固定矩阵形状，改变计算设备，结果如下表所示。这里的 LoRA rank 为 32，矩阵乘法的形状是 `(4096, 32) @ (32, 2048)`。

| `B @ A` 的精度 | CPU 和 GPU 结果中不同的元素数（共 8,388,608 个） |
| -------------- | -----------------------------------------------: |
| fp32           |                                                0 |
| bf16           |                                              179 |

这组对照说明，即使矩阵形状相同，CPU 和 GPU 上的 bf16 矩阵乘法也可能给出不同的结果。不过，在训练中将分片移回 GPU 再合并，第 2 到第 5 步仍分别有 1,917、2,292、2,103 和 2,013 个 token 的 log-prob 不同。这组实验没有保存合并后的权重，离线测试也未复现参数卸载时的分片布局，剩余差异的来源尚未确定。

现在，权重导出和 actor 前向共用同一个合并函数。它先收集完整的 `W`、`A` 和 `B`，在训练设备上转成前向使用的 dtype，再合并。对第 0 层 `q_proj` 和第 1 层 `o_proj` 的检查显示，两个 rank 上每次前向使用的合并权重都与最近一次导出的权重逐位相同。移除检查代码后，学习率分别为 3e-6 和 1e-4 的两组实验在第 2 到第 4 步的差异数均为 0。

## 张量并行中的求和顺序 {#tensor-parallel-rollouts}

除了权重合并，张量并行也会改变舍入的位置。以 attention 的输出投影 `o_proj` 为例，TP=4 时，每个 rank 负责四分之一的输入特征以及对应的权重，计算出一份 bf16 的部分和。启用 batch invariance 后，vLLM 的 all-reduce 按 rank 顺序用 fp32 累加这四份部分和，再把结果转回 bf16。

如果 actor 对全部输入特征做一次矩阵乘法，就不会对这四份部分和分别舍入。为了复现 rollout 的计算，actor 按 rollout 的 TP 切分 `o_proj` 和 MoE experts，在本地按相同顺序累加各部分的结果。

```python
def _tensor_parallel_sum(partials: list[torch.Tensor]) -> torch.Tensor:
    total = partials[0].float()
    for partial in partials[1:]:
        total = total + partial.float()
    return total.to(partials[0].dtype)
```

Q/K/V 投影、embedding 和 `lm_head` 沿用原有实现。固定 rollout 为 TP=4，actor 按两份计算时，两步分别有 2,625 和 2,524 个 token 的 log-prob 不同。改为四份后，LoRA 训练 4 步，冻结和训练 experts 各 3 步，10 步的差异数均为 0。

实验在单机 4 张 H20 上运行，任意两张卡都有 NVLink 直连。在这个版本的 vLLM 中，TP 大于 2 时，固定顺序的 all-reduce 要求 GPU 两两互联。

## 权重更新后的训推一致性 {#results}

参数同步后，rollout 用新权重生成下一批回复，actor 再用这一版参数计算 log-prob。因此，每一步都可以重复前面的比较。

图 2 展示了三组实验的结果。以中间的 LoRA 实验为例，rollout 使用 TP=2，每步生成 32 条回复，每条 1,024 个 token。对照组每步有 29,259 到 30,302 个 token 的 log-prob 不同。启用 `true_on_policy` 后，7 步中两个计数始终为 0。

<figure class="zd-fig">
{% include zero_diff/zh/mismatch.svg %}
<figcaption>图 2. 每步 log-prob 不同的回复 token 占比。折线下方标出对应的 token 数。对照组关闭了 actor 和 rollout 的 batch invariance，两组都使用 FlashAttention-3。</figcaption>
</figure>

Qwen3-Omni thinker 的 31.72B 参数中，28.99B 属于 experts。冻结 experts 可以减少显存占用，但也使这部分权重在同步时保持不变。为了验证这些权重更新后的结果，另一组实验允许训练 experts，并统计了第 0 层和第 47 层在三次同步中发生变化的权重比例。

在默认学习率 3e-6 下，发生变化的 expert 权重占 1.38% 到 3.92%。学习率提高到 1e-4 后，这个比例升至 38.8% 到 79.0%。两组的训推 log-prob 均逐位相同。

在学习率为 1e-4、TP=2 的实验中，前三步的平均回复长度分别为 110、922 和 1 个 token，第三步的梯度范数为 0。训推一致性描述的是两个引擎对同一个 token 的打分，在模型输出退化时也可以成立。

{% details 各组实验的步数和差异计数 %}

以下各组均使用 48 层 thinker 和 H20，rollout 启用了 CUDA graph。最后两列分别为开启和关闭 `true_on_policy` 时，每步 log-prob 不同的回复 token 数。横线表示没有对应的对照数据。

| 训练方式                             | Rollout TP | 测量步数（开启） | 开启 |          关闭 |
| ------------------------------------ | ---------- | ---------------- | ---: | ------------: |
| 全参，冻结 experts，自然长度         | 1          | 5                |    0 |   2,345–2,902 |
| 全参，冻结 experts，每条 1,024 token | 1          | 5                |    0 |             — |
| 全参，训练 experts                   | 1、2       | 共 9             |    0 |             — |
| 全参，训练 experts，阶段间卸载到 CPU | 2          | 5                |    0 |   2,070–2,655 |
| LoRA，自然长度                       | 1、2       | 各 7             |    0 |   2,259–2,724 |
| LoRA、冻结 experts、训练 experts     | 4          | 共 10            |    0 |             — |
| 上述三种，每条 1,024 token           | 2          | 各 7             |    0 | 29,259–30,438 |

{% enddetails %}

## 生成时间和训练步耗时 {#cost}

一个训练步包括生成回复、重算旧策略的 log-prob、更新 actor 和同步权重。启用 `true_on_policy` 会同时改变生成时使用的 kernel 和 LoRA 权重的合并方式。这两项在一个训练步里各占多少时间，取决于回复长度。

图 3 中，每步有 16 个 prompt，每个 prompt 采样两次。允许模型自然结束生成时，每步约有 3,300 个回复 token。固定每条回复为 1,024 个 token 时，每步有 32,768 个。

<figure class="zd-fig">
{% include zero_diff/zh/step_time.svg %}
<figcaption>图 3. 各阶段的平均耗时。rollout 使用 TP=2，每种配置运行一次，取第 2 到第 7 步的平均值。前三组使用两张 H20，rollout 常驻显存。最后一组使用四张 H20，训练和生成交替占用显存，这一组使用单独的时间刻度。</figcaption>
</figure>

**回复自然结束时**，LoRA 的生成时间从 1.81 秒增加到 3.32 秒，权重同步时间从 6.40 秒降至 3.96 秒。生成多用的 1.51 秒，小于同步节省的 2.44 秒。计入重算和更新后，每步从 12.57 秒降至 11.20 秒，缩短了 1.37 秒。

另一组实验单独测量了权重同步的各个环节。其中，合并 LoRA 权重的耗时减少了 2.20 秒。PEFT 在各个 rank 的分片上合并 adapter，平均耗时 2.62 秒。在 GPU 上以 bf16 合并完整权重，平均耗时 0.42 秒。没有 adapter 的全参训练中，冻结 experts，使用相同的短回复设置，每步从 10.53 秒增加到 11.93 秒。

**每条回复固定为 1,024 个 token 时**，LoRA 的生成时间增加了 10.42 秒，整步增加了 4.81 秒，增幅为 16%。如果从两组中都扣除权重同步时间，增幅为 35%。

在相同的回复长度下，冻结 experts 的全参训练每步耗时增加了 20%。训练 experts 的四卡实验在阶段之间把参数和优化器状态卸载到 CPU，重算、更新和同步合计占用 62 到 68 秒。生成时间从 9.90 秒增至 19.84 秒，整步从 78.24 秒增至 82.41 秒，增幅为 5%。

{% details 各阶段耗时和计时方法 %}

下表单位为秒。trainer 默认每 2 秒检查一次 rollout 是否完成。假设两次生成分别需要 1.99 秒和 2.01 秒，trainer 可能分别在第 2 秒和第 4 秒才收到结果。早期实验中记录的 2.03 秒和 4.03 秒包含了这段等待时间。图 3 和下表将轮询间隔缩短到了 0.05 秒。

| 负载                                   | 配置               |  整步 |  生成 |  重算 |  更新 |  同步 |
| -------------------------------------- | ------------------ | ----: | ----: | ----: | ----: | ----: |
| LoRA，自然长度                         | 关                 | 12.57 |  1.81 |  1.36 |  2.70 |  6.40 |
|                                        | 开                 | 11.20 |  3.32 |  1.24 |  2.37 |  3.96 |
|                                        | 开 + `bypass_mode` | 10.06 |  3.50 |  0.05 |  2.42 |  3.80 |
| LoRA，1,024 token                      | 关                 | 29.37 | 10.99 |  2.52 |  8.56 |  7.02 |
|                                        | 开                 | 34.18 | 21.41 |  1.84 |  6.62 |  4.03 |
|                                        | 开 + `bypass_mode` | 32.54 | 21.59 |  0.05 |  6.73 |  3.89 |
| 冻结 experts，1,024 token              | 关                 | 28.32 | 11.10 |  2.54 |  9.62 |  4.78 |
|                                        | 开                 | 34.05 | 20.82 |  1.80 |  7.53 |  3.62 |
| 训练 experts，1,024 token，CPU offload | 关                 | 78.24 |  9.90 | 19.76 | 26.09 | 22.22 |
|                                        | 开                 | 82.41 | 19.84 | 17.69 | 23.45 | 21.14 |

另外几组使用默认的 2 秒轮询间隔，均允许回复自然结束。TP=1 时，LoRA 两组每步都是 12.89 秒，冻结 experts 的全参训练从 10.70 秒增至 14.48 秒。TP=2 时，训练 experts 并在阶段间卸载到 CPU，每步平均耗时从 56.29 秒变为 55.61 秒，单步耗时在 54.0 到 57.4 秒之间。

{% enddetails %}

单独测试 rollout 可以进一步区分 batch invariance 和 `hf_numerics` 的影响。TP=2，32 个请求各生成 512 个 token，预热后取 4 次平均。默认吞吐为 3,243 tokens/s。启用 batch invariance 后降至 1,749 tokens/s，在此基础上再启用 `hf_numerics` 后为 1,497 tokens/s。

四组实验中，actor 更新阶段的平均耗时均有所下降。这个阶段包含整个模型的前向和反向传播，无法从总时间中单独估计 MoE experts 额外一次前向的开销。

## vLLM 版本与 log-prob 计算 {#keeping-it-at-zero}

**2026 年 12 月补记**

前面的实验使用 vLLM 0.33.0。这个版本的 V1 sampler 和 0.35.0 中的 V2 sampler 使用不同的 kernel 计算 log-prob。即使模型输出的 logits 完全相同，这一步也可能产生差异。

回归测试在两张 GPU 上用一个随机初始化的小模型训练两步，检查中间的梯度范数非零，并执行参数更新和权重同步。TP=2 时，0.33.0 上两步的差异数均为 0。换成 0.35.0 后，actor 的两次前向仍然一致，rollout 和 actor 在两步中分别有 120 和 136 个 token 的结果不同，最大差值为 4.77e-7。

V2 sampler 用 Triton 分块计算 log-prob。给定同一组随机生成的 bf16 logits，词表大小为 151,936，每行采样一个 token。比较 V2 的计算结果和原来的 fp32 `log_softmax` 加 `gather`，2,048 行中有 334 行结果不同。

让 [actor 使用 V2 sampler 的 kernel](https://github.com/verl-project/verl/pull/9208) 后，在 vLLM 0.35.0 和 TP=2 下重新测试 48 层模型。LoRA 训练 4 步，冻结 experts 的全参训练 3 步，差异数均为 0。CPU 测试比较的是 RMSNorm、残差、RoPE 和路由，无法覆盖这个 GPU kernel 的变化。

## 实验范围 {#not-tested}

逐位比较覆盖的是实际采到的 token。一个 token 的 log-prob 相同，并不意味着整个词表中每个 token 的概率都经过了验证。

这些实验使用 Hopper GPU 和模拟的纯文本数据，覆盖 Qwen3-Omni thinker 的文本路径。输入包含图像、音频或视频特征时，当前实现会报错。大多数组合只运行一次，每次训练数步，未评估逐位一致对真实任务收敛的影响。

## 代码和配置 {#status-and-thanks}

[verl-omni #898](https://github.com/verl-project/verl-omni/pull/898) 提供了 TP=1 的全参训练实现，开关为 `actor_rollout_ref.model.true_on_policy=true`。实验使用同步 trainer，设置 `temperature=1`、`top_p=1`、`top_k=-1`，关闭 prefix caching。其余设置见[配置文档](https://github.com/verl-project/verl-omni/blob/main/docs/algo/true_on_policy.md)。

验证新配置时，保留旧策略重算（`bypass_mode=false`），就可以同时观察开头的两个指标。当采样和重算的结果一致时，可以直接将 `rollout_log_probs` 作为 `old_log_probs`。启用 `bypass_mode` 会省去一次 actor 前向，采样和重算之间的差异计数也随之消失。

图 3 的两组 LoRA 实验中，跳过重算后，每步耗时分别缩短了 1.14 秒和 1.64 秒。每条回复为 1,024 个 token 时，相对于对照组的额外开销从 16% 降至 11%。

rollout 的 TP 支持已合入 [vLLM-Omni #11051](https://github.com/vllm-project/vllm-omni/pull/11051)。截至本文更新时，包含 LoRA 和 actor 侧 TP 实现的 [verl-omni #952](https://github.com/verl-project/verl-omni/pull/952) 仍在评审中。

相关实现包括 verl 的 [DeepSeek-V4 true on-policy 训练脚本](https://github.com/verl-project/verl/pull/7688)和 vLLM 的 [batch invariance](https://docs.vllm.ai/en/stable/features/batch_invariance/)。[verl #8025](https://github.com/verl-project/verl/pull/8025) 比较 rollout 和 actor 的 log-prob，[verl #8026](https://github.com/verl-project/verl/pull/8026) 比较 actor 两次前向的结果并支持 batch invariance。[vLLM-Omni #8186](https://github.com/vllm-project/vllm-omni/pull/8186) 提供了 `hf_numerics`。
