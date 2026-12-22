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

为什么要区分采样和重算？以 PPO 为例，单个 token 的概率比为 `exp(log_prob - old_log_prob)`。假设采样时某个 token 的概率为 0.1，actor 在更新前的两次前向都得到 0.2。

- 用 actor 重算的概率作分母，概率比是 0.2 / 0.2 = 1。
- 用采样时记录的概率作分母，概率比是 0.2 / 0.1 = 2。

所以，更新前的概率比等于 1，可能只是因为分子和分母都来自 actor。要知道它们和采样时的概率是否相同，还要看第二个计数。

参考 [verl 的 DeepSeek-V4 训练方案](https://github.com/verl-project/verl/pull/7688)，[verl-omni](https://github.com/verl-project/verl-omni/issues/637) 通过 `true_on_policy` 让这三次计算得到逐位相同的 log-prob。固定权重、token 历史和采样设置之后，两个引擎从哪一步开始给出不同的结果？对齐这一步又会怎样影响[训练耗时](#cost)？

## 同一条序列在不同 batch 中的结果 {#where-the-two-sides-diverge}

rollout 每次生成一个 token，actor 则把多条完整的序列拼在一起计算。即使使用同一个引擎，这两种组织输入的方式也可能影响结果。

例如，将序列 A 分别放在 B 和 C 后面，得到 `[B, A]` 和 `[C, A]`。由于 attention 不跨越序列边界，A 中每个 token 能看到的上下文在两次计算中都相同。在 actor 上，A 中同一个 token 的 log-prob 最多相差 0.033。

这种差异可以来自矩阵形状的变化。同一个矩阵乘法，kernel 可能根据输入形状选择不同的分块方式，从而改变浮点数的累加顺序。如果一条序列的计算结果与同一批次中的其他序列无关，就称这个计算具有 [batch invariance](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)。

在 verl-omni 中，`fsdp_config.batch_invariant=true` 会为 actor 启用相应的 kernel，并在 [vLLM](https://docs.vllm.ai/en/stable/features/batch_invariance/) 侧设置 `VLLM_BATCH_INVARIANT=1`。这样，同一条序列在逐个 token 解码和整条序列重算时，就可以使用相同的累加顺序。

## 两个引擎的算子实现 {#aligning-both-sides}

接下来比较两个引擎对同一个算子的实现。以 RMSNorm 为例，两次完整前向中，传入 RMSNorm 的 hidden state 可能已经不同。给两边的 RMSNorm 输入同一份 hidden state，就能单独看出归一化这一步带来的差异。

Transformers 先把归一化结果转回 bf16，再乘以权重。vLLM 还会把残差相加和归一化融合到一个 kernel 里，直接用舍入前的 `x + residual` 做归一化。两边计算的是同一个公式，舍入却发生在不同的位置。

对齐时，可以选择其中一边的实现作为参照。对于 RMSNorm、残差相加、旋转位置编码（RoPE）和混合专家（MoE）的路由，vLLM-Omni 通过 [`hf_numerics`](https://github.com/vllm-project/vllm-omni/pull/8186) 复现 Transformers 的运算顺序。对于 attention 和 MoE 中的 experts，actor 直接使用 vLLM 的 kernel。

<figure class="zd-fig">
{% include zero_diff/zh/ownership.svg %}
<figcaption>图 1. 箭头指向作为参照的实现。图中的 log-prob 计算采用 vLLM 0.33.0 的 V1 sampler。</figcaption>
</figure>

**RoPE 的频率和旋转。** RoPE 先根据位置和逆频率计算角度，再按这个角度旋转 Q 和 K。两边要得到相同的角度，首先要用相同的逆频率。

Transformers 将逆频率 `inv_freq` 保存在浮点 buffer 中。调用 `model.to(torch.bfloat16)` 时，这个 buffer 会随模型权重一起转成 bf16。之后即使在 fp32 下计算角度，输入的逆频率也已经舍入过一次。rollout 则始终保留 fp32 的逆频率。

actor 可以用一个整数 buffer 保存 fp32 逆频率的原始比特。

```python
inv_freq_bits = inv_freq.float().view(torch.int32)
# 计算旋转角度时
freqs = position_ids[..., None].float() * inv_freq_bits.view(torch.float32)
```

`view` 改变的是同一段内存的读取方式。模型转换浮点精度时会跳过整数 buffer，计算角度时再把它视为 fp32。至于旋转 Q 和 K 这一步，rollout 通过 `hf_numerics` 使用和 Transformers 相同的运算顺序。

**Attention。** rollout 在 Hopper 上用 FlashAttention-3 逐个 token 解码。actor 通过 `AttentionInterface` 注册 vLLM 使用的 FlashAttention-3 变长序列 kernel。它根据 position ID 何时回到 0 找出每条序列的起点，这样就能在一次前向中分别计算多条回复的 attention。

## MoE 的前向和反向传播 {#forward-and-gradient}

actor 重算旧策略时，只需要得到前向的结果。更新模型时，还需要通过同一层反向传播。FlashAttention-3 提供了反向实现，而 vLLM 的 `fused_experts` 只实现了前向计算。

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

下一层接收 `value`。反向传播时，函数把上游梯度 `grad_output` 传给 `reference`，autograd 沿 `grouped_mm` 的计算图求导。这样，重算和更新都使用 `fused_experts` 的前向值，更新时多做一次 `grouped_mm` 来计算梯度。

## LoRA 的权重合并 {#lora}

全参训练时，actor 将权重同步给 rollout，两边使用同一份权重矩阵。使用 LoRA 时，还需要考虑 adapter 在哪一步合并。

设线性层的基座权重为 `W`，LoRA 的两个矩阵为 `A` 和 `B`。PEFT 默认分别计算基座和 adapter 的输出，得到 `base(x) + B(A(x)) * scaling`。rollout 收到的则是合并后的权重 `W + (B @ A) * scaling`，只做一次线性变换。

两种写法在实数运算下等价。在 bf16 下，前者会对 adapter 的中间输出舍入，后者会对合并后的权重舍入。

因此，actor 在前向计算和向 rollout 导出权重时共用同一个合并函数。它先收集完整的 `W`、`A` 和 `B`，在训练设备上转换成前向使用的 dtype，再合并权重。这样，两个引擎用的是逐位相同的合并权重。actor 前向时还会保留合并操作的计算图，让梯度传回 `A` 和 `B`。

## 张量并行中的求和顺序 {#tensor-parallel-rollouts}

权重相同之后，还要考虑一次矩阵乘法被拆成了几份。以 attention 的输出投影 `o_proj` 为例，rollout 使用四路张量并行（TP=4）时，每个 rank 负责四分之一的输入特征和对应的权重，先算出一份 bf16 的部分和。启用 batch invariance 后，vLLM 的 all-reduce 按 rank 顺序用 fp32 累加这四份部分和，再把结果转回 bf16。

如果 actor 对所有输入特征做一次矩阵乘法，就少了对每份部分和的舍入。因此，actor 按 rollout 的 TP 切分 `o_proj` 和 MoE experts，在本地按相同顺序累加。

```python
def _tensor_parallel_sum(partials: list[torch.Tensor]) -> torch.Tensor:
    total = partials[0].float()
    for partial in partials[1:]:
        total = total + partial.float()
    return total.to(partials[0].dtype)
```

## 从 logits 到 log-prob {#keeping-it-at-zero}

模型输出 logits 后，还要算出采样 token 的 log-prob。这里同样涉及求和顺序，因为归一化需要对整个词表求和。

vLLM 0.33.0 的 V1 sampler 先用 fp32 计算整个词表的 `log_softmax`，再用 `gather` 取出采样 token 对应的值。0.35.0 的 V2 sampler 则用 Triton kernel 分块计算。分块改变了浮点数的累加顺序，所以即使输入相同的 logits，两种算法也可能得到不同的 log-prob。

因此，actor 会根据 sampler 的实现选择计算方式。使用 V1 时，actor 按相同顺序做 `log_softmax` 和 `gather`。使用 V2 时，actor [直接调用 sampler 的 kernel](https://github.com/verl-project/verl/pull/9208)。

## 权重更新后的训推一致性 {#results}

现在回到开头的两个计数。每次更新后，actor 把新权重同步给 rollout。下一批回复由这版策略生成，actor 再用同一版参数给每个采样到的 token 打分。

图 2 中间一栏对应开头的 LoRA 训练。每步生成 32 条回复，每条 1,024 个 token。对照组每步有 29,259 到 30,302 个 token 的 log-prob 不同。启用 `true_on_policy` 后，连续 7 步共 229,376 个回复 token 的三份 log-prob 都逐位相同。

<figure class="zd-fig">
{% include zero_diff/zh/mismatch.svg %}
<figcaption>图 2. 每步 log-prob 不同的回复 token 占比。48 层 Qwen3-Omni thinker，rollout TP=2，两组均使用 FlashAttention-3，对照组关闭两侧的 batch invariance。</figcaption>
</figure>

## 生成时间和训练步耗时 {#cost}

图 3 中，启用逐位对齐后，四组训练的生成时间都增加了，第一组的整步耗时却缩短了。

rollout 每生成一个 token 都要执行一次解码，而 LoRA 权重每次同步只需合并一次。回复越长，解码时间在整步耗时中占的比例就越高。

<figure class="zd-fig">
{% include zero_diff/zh/step_time.svg %}
<figcaption>图 3. 每步 16 个 prompt，每个采样两次，取第 2 到第 7 步的平均耗时。rollout TP=2，vLLM 0.33.0。前三组使用两张 H20，最后一组使用四张 H20，时间刻度单独标出。</figcaption>
</figure>

**短回复。** 在图 3 的第一组 LoRA 训练中，模型遇到结束符就停止生成，每步约有 3,300 个回复 token。生成多用了 1.51 秒，权重同步却节省了 2.44 秒。节省的时间主要来自前面提到的合并函数。在 GPU 上用 bf16 合并完整权重耗时 0.42 秒，原先在各个 rank 的分片上合并需要 2.62 秒。计入重算和更新后，每步耗时从 12.57 秒降至 11.20 秒。

**长回复。** 每条回复固定为 1,024 个 token 时，生成耗时从 10.99 秒升至 21.41 秒。此时同步节省的时间只能抵消部分生成开销，整步从 29.37 秒增加到 34.18 秒，增幅为 16%。

采样和重算的 log-prob 逐位相同时，训练可以直接把 `rollout_log_probs` 用作 `old_log_probs`，省去一次 actor 前向。开启 `bypass_mode` 后，长回复这组的每步耗时降至 32.54 秒，相对开销从 16% 降至 11%。

## 在 verl-omni 中启用逐位对齐 {#status-and-thanks}

<a id="not-tested"></a>
在 Qwen3-Omni thinker 的纯文本训练中，可以通过 `actor_rollout_ref.model.true_on_policy=true` 开启逐位对齐。本文使用同步 trainer，设置 `temperature=1`、`top_p=1`、`top_k=-1`，关闭 prefix caching。完整设置见[配置文档](https://github.com/verl-project/verl-omni/blob/main/docs/algo/true_on_policy.md)。

[verl-omni #898](https://github.com/verl-project/verl-omni/pull/898) 支持 TP=1 的全参训练。[vLLM-Omni #11051](https://github.com/vllm-project/vllm-omni/pull/11051) 支持 rollout 侧的 TP。LoRA 和 actor 侧的 TP 实现见正在评审的 [verl-omni #952](https://github.com/verl-project/verl-omni/pull/952)。

换用新的模型配置时，先保留重算（`bypass_mode=false`）。如果 [actor 两次前向](https://github.com/verl-project/verl/pull/8026)的差异数为 0，而[采样和重算](https://github.com/verl-project/verl/pull/8025)的差异数大于 0，就可以从同一条回复入手，先看换一个 batch 是否改变结果，再给两边的算子传入相同的输入，找到第一个出现差异的位置。
