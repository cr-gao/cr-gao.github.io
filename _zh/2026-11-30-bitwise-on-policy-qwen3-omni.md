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

这里有两处舍入。第一处是 RMSNorm 的权重乘法。Transformers 先把归一化结果转成 bf16，再乘以权重。vLLM 的默认 kernel 在 fp32 下做完乘法，最后才舍入。第二处是残差相加。Transformers 先把 `x + residual` 舍入到 bf16，再做归一化。vLLM 的融合 kernel 直接对舍入前的和做归一化。

对齐时，可以选择其中一边的实现作为参照。对于 RMSNorm、残差相加、旋转位置编码（RoPE）和混合专家（MoE）的路由，vLLM-Omni 通过 [`hf_numerics`](https://github.com/vllm-project/vllm-omni/pull/8186) 复现 Transformers 的运算顺序。对于 attention 和 MoE 中的 experts，actor 直接使用 vLLM 的 kernel。

<figure class="zd-fig">
{% include zero_diff/zh/ownership.svg %}
<figcaption>图 1. 箭头指向作为参照的实现。图中的 log-prob 计算采用 vLLM 0.33.0 的 V1 sampler。</figcaption>
</figure>

**RoPE 的频率和旋转。** RoPE 先根据位置和逆频率计算角度，再按这个角度旋转 Q 和 K。两边要得到相同的角度，首先要用相同的逆频率。

Transformers 将逆频率 `inv_freq` 保存在浮点 buffer 中。调用 `model.to(torch.bfloat16)` 时，这个 buffer 会随模型权重一起转成 bf16。之后即使在 fp32 下计算角度，输入的逆频率也已经舍入过一次。

actor 可以用一个整数 buffer 保存 fp32 逆频率的原始比特。

```python
inv_freq_bits = inv_freq.float().view(torch.int32)
# 计算旋转角度时
freqs = position_ids[..., None].float() * inv_freq_bits.view(torch.float32)
```

`view` 改变的是同一段内存的读取方式。模型转换浮点精度时会跳过整数 buffer，计算角度时再把它视为 fp32。

rollout 侧也换了实现。启用 `hf_numerics` 后，`HFNumericsRotaryEmbedding` 和 Transformers 一样，在 CPU 上用 fp32 计算 `inv_freq`。每次前向时，`hf_mrope` 将位置和逆频率按元素相乘，再旋转 Q 和 K。两边都用 fp32 做逐元素乘法，因为在 vLLM 的 batch invariance 模式下，批量矩阵乘法会按 TF32 精度计算。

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

权重相同之后，还要考虑一次矩阵乘法被拆成了几份。以 attention 的输出投影 `o_proj` 为例，rollout 使用四路张量并行（TP=4）时，每个 rank 负责四分之一的输入特征和对应的权重，先算出一份 bf16 的部分和。启用 batch invariance 后，vLLM 的 all-reduce 按 rank 顺序用 fp32 累加这四份部分和，再把结果转回 bf16。TP 大于 2 时，这种固定顺序的 all-reduce 要求 GPU 两两直连。

如果 actor 对所有输入特征做一次矩阵乘法，就少了对每份部分和的舍入。因此，actor 按 rollout 的 TP 切分 `o_proj` 和 MoE experts，在本地按相同顺序累加。

```python
def _tensor_parallel_sum(partials: list[torch.Tensor]) -> torch.Tensor:
    total = partials[0].float()
    for partial in partials[1:]:
        total = total + partial.float()
    return total.to(partials[0].dtype)
```

## 从 logits 到 log-prob {#keeping-it-at-zero}

最后一步是从 logits 算出采样 token 的 log-prob。图 2 和图 3 的训练使用 vLLM 0.33.0，其中的 V1 sampler 先把 logits 转成 fp32，对整个词表做 `log_softmax`，再用 `gather` 取出采样 token 对应的值。[verl #8026](https://github.com/verl-project/verl/pull/8026) 在 actor 上复现了这一计算顺序。

vLLM 从 0.34.0 起移除了 V1。当整个 batch 的温度都是 `T = 1` 时，V2 sampler 直接把模型输出的 bf16 logits 传给 `compute_token_logprobs`。[verl #9208](https://github.com/verl-project/verl/pull/9208) 用同一组数值做了对照。输入 fp32 时，V2 kernel 和启用 batch invariance 的 fp32 `log_softmax` 在 4,096 行上的结果逐位相同。换成 bf16 输入后，其中 103 行的结果在最后一位出现了差异。

温度缩放还会引入另一处舍入。以 `T = 0.7` 为例，V1 计算 `x / T`，V2 则在 logits 的 fp32 副本上计算 `x * (1 / T)`。更新后的 verl 在 GPU 上启用 batch invariance 时，直接使用 V2 的 kernel。需要缩放时先调用 `apply_temperature`，再用 `compute_token_logprobs` 计算采样 token 的 log-prob。

## 权重更新后的训推一致性 {#results}

现在回到开头的两个计数。每次更新后，actor 把新权重同步给 rollout。下一批回复由这版策略生成，actor 再用同一版参数给每个采样到的 token 打分。

图 2 中间一栏对应开头的 LoRA 训练。每步生成 32 条回复，每条 1,024 个 token。对照组每步有 29,259 到 30,302 个 token 的 log-prob 不同。启用 `true_on_policy` 后，连续 7 步共 229,376 个回复 token 的三份 log-prob 都逐位相同。

<figure class="zd-fig">
{% include zero_diff/zh/mismatch.svg %}
<figcaption>图 2. 每步 log-prob 不同的回复 token 占比。48 层 Qwen3-Omni thinker，rollout TP=2。右图冻结了 experts，对应图 3 的第三组。两组均使用 FlashAttention-3，对照组关闭两侧的 batch invariance。</figcaption>
</figure>

## 生成时间和训练步耗时 {#cost}

图 3 中，启用逐位对齐后，四组训练的生成时间都增加了，第一组的整步耗时却缩短了。四组的显存峰值都低于对照组。

rollout 每生成一个 token 都要执行一次解码，而 LoRA 权重每次同步只需合并一次。回复越长，解码时间在整步耗时中占的比例就越高。

<figure class="zd-fig">
{% include zero_diff/zh/step_time.svg %}
<figcaption>图 3. 每步 16 个 prompt，每个采样两次，取第 2 到第 7 步的平均耗时。rollout TP=2，vLLM 0.33.0。前三组使用两张 H20，最后一组使用四张 H20，时间刻度单独标出。对照组关闭 true_on_policy 和 batch invariance。</figcaption>
</figure>

**短回复。** 在图 3 的第一组 LoRA 训练中，模型遇到结束符就停止生成，每步约有 3,300 个回复 token。生成多用了 1.51 秒，权重同步却节省了 2.44 秒。节省的时间主要来自前面提到的合并函数。在 GPU 上用 bf16 合并完整权重耗时 0.42 秒，原先在各个 rank 的分片上合并需要 2.62 秒。计入重算和更新后，每步耗时从 12.57 秒降至 11.20 秒。

**长回复。** 每条回复固定为 1,024 个 token 时，生成耗时从 10.99 秒升至 21.41 秒。此时同步节省的时间只能抵消部分生成开销，整步从 29.37 秒增加到 34.18 秒，增幅为 16%。

采样和重算的 log-prob 逐位相同时，训练可以直接把 `rollout_log_probs` 用作 `old_log_probs`，省去一次 actor 前向。开启 `bypass_mode` 后，长回复这组的每步耗时降至 32.54 秒，相对开销从 16% 降至 11%。

**训练 experts 的开销。** 第三组冻结 experts，只更新模型的其他参数。第四组也训练 experts。为容纳这些参数和对应的优化器状态，训练用了四张 H20，并在训练和生成之间将它们卸载到主机内存。开启 `true_on_policy` 后，第三组的重算、更新和同步共用 13.0 秒，第四组这三项合计用时 62.3 秒。

**多算一次 experts，为什么 actor 的更新用时更短？** 以长回复的 LoRA 训练为例，重算从 2.52 秒缩短到 1.84 秒，更新从 8.56 秒缩短到 6.62 秒。这两个阶段都要计算 log-prob。另一组训练的 profiler 记录里，对照组逐行计算 log-prob，一次更新调用了 4,198 次 `log_softmax`。对齐 V1 sampler 后，actor 每次调用都能处理多行，重算和更新都减少了逐行调用的开销。

**显存。** 每张卡上同时有一个 rollout rank 和一个 actor rank。训练期间每 5 秒用 `nvidia-smi` 读一次显存，峰值取各卡读数的最大值。H20 单卡共 95.6 GiB。开启 `true_on_policy` 后，短回复的 LoRA 训练峰值为 62.2 GiB，对照组是 63.1 GiB。长回复是 72.6 GiB 对 78.0 GiB，冻结 experts 的那组是 73.5 GiB 对 79.7 GiB。在四张 H20 上训练 experts 的那组是 78.6 GiB 对 85.4 GiB。长回复再开启 `bypass_mode`，峰值仍是 72.6 GiB。

## 不改变结果的 rollout kernel {#rollout-kernels}

图 3 中多出来的生成时间花在哪里？rollout 的 profile 指向 batch-invariant 模式换上的两个 kernel。

第一个是稠密矩阵乘。设置 `VLLM_BATCH_INVARIANT=1` 后，vLLM 让所有未量化的线性层走 Triton kernel，不再调用 cuBLAS。解码 batch 为 32 个 token 时，attention 输出投影的一次调用在 Triton kernel 上耗时 77 微秒，在 cuBLAS 上是 10 微秒。

第二个是 fused MoE kernel。batch-invariant 模式固定了它的 tile 大小，把分到每个 expert 的行数补齐到 64 的倍数。32 个 token、每个 token 选 8 个 expert，一共 256 行分给 128 个 expert，平均每个 expert 只有两行。

rollout 要和 actor 逐位一致，需要这两个选择吗？actor 的 `nn.Linear` 本来就调用 `F.linear`，走的是 cuBLAS。在 Hopper 上，batch-invariant 模式会关闭 cuBLAS 的 split-K。在这个设置下，用 thinker 各个投影的形状测试，batch 大小从 1 到 20,000 取 26 个值，`F.linear` 对同一行给出的结果每一位都相同，也和 Triton kernel 的结果逐位一致。rollout 因此可以和 actor 调用同一个函数。

experts 这边，12 组 tile 配置在 1 到 4,096 之间的 15 个 batch 大小上给出的结果完全相同。不超过 256 个 token 时，16 行的 tile 比默认的 64 行快，256 个 token 时每次调用是 503 微秒对 631 微秒，再大就更慢。rollout 只在 batch 不超过 256 个 token 时使用它。

[verl-omni #1203](https://github.com/verl-project/verl-omni/pull/1203) 实现了这两处改动，vLLM 和 vLLM-Omni 都不用修改。它继承 vLLM-Omni 的 thinker 类，替换 attention 投影和 LM head 的线性方法，以及 MoE block 的前向。vLLM 通过插件入口加载这个类，开启 `true_on_policy` 后由 rollout adapter 选用。

按 batch 大小做的判断写在 custom op 内部。写在模块的 `forward` 里时，TP=1 的 rollout 停在每秒 1,199 个 token，和只改线性层时一样。把判断移进 op 后，吞吐升到每秒 1,567 个 token。

<figure class="zd-fig">
{% include zero_diff/zh/step_time_kernels.svg %}
<figcaption>图 4. 两张 H20 上，每步 16 个 prompt，每个采样两次，取第 2 到第 7 步的平均耗时。rollout TP=2，vLLM 0.35.0。B 使用 vLLM-Omni 的 thinker 类，C 使用继承它的新类。每根柱子对应一次训练。对照组关闭 true_on_policy 和 batch invariance。</figcaption>
</figure>

**长回复。** 在回复固定为 1,024 个 token 的 LoRA 训练中，生成耗时从 21.03 秒降到 15.85 秒，对照组是 10.80 秒。整步耗时从 33.77 秒降到 28.64 秒，对照组是 29.74 秒。再开启 `bypass_mode`，每步用时 26.76 秒。冻结 experts 的那组，整步耗时从 34.01 秒降到 29.19 秒，对照组是 28.12 秒。

**短回复。** 回复为自然长度时，生成耗时从 3.26 秒降到 2.83 秒，整步耗时从 10.92 秒降到 10.49 秒。

生成仍比对照组慢。RMSNorm、RoPE 和路由按 Transformers 的运算顺序实现，各自是独立的 custom op。在 TP=1 的 rollout profile 里，这些小 kernel 启动了 323,011 次，共耗时 616 毫秒，对照组是 66,790 次、162 毫秒。

**显存。** 换用新类没有抬高显存峰值。长回复的 LoRA 训练中，B 和 C 的单卡峰值都是 70.6 GiB，对照组是 77.0 GiB。冻结 experts 的那组，两者都是 71.4 GiB，对照组是 78.6 GiB。自然长度下，B 为 60.2 GiB，C 为 60.1 GiB，对照组为 62.7 GiB。

## 在 verl-omni 中启用逐位对齐 {#status-and-thanks}

Qwen3-Omni thinker 的[配置文档](https://github.com/verl-project/verl-omni/blob/main/docs/algo/true_on_policy.md)介绍了 [TP=1 的全参训练](https://github.com/verl-project/verl-omni/pull/898)。本文的 LoRA 和 actor 侧 TP 使用了仍在评审中的 [verl-omni #952](https://github.com/verl-project/verl-omni/pull/952)。rollout 的 TP 大于 1 时，还需要 [vLLM-Omni #11051](https://github.com/vllm-project/vllm-omni/pull/11051) 的支持。图 4 中的 rollout kernel 来自 [verl-omni #1203](https://github.com/verl-project/verl-omni/pull/1203)，只对 thinker-only 的 rollout 生效。

在 Hopper GPU 上训练纯文本时，使用未量化的 Triton MoE 后端（`--moe-backend triton`），同时设置 `actor_rollout_ref.model.true_on_policy=true` 和 `actor_rollout_ref.actor.fsdp_config.batch_invariant=true`。LoRA 训练还需要使用 FSDP2，并设置 `actor_rollout_ref.model.lora.merge=true`。

同步 trainer 需要 rollout 返回采样时的 log-prob（`actor_rollout_ref.rollout.calculate_log_probs=true`）。采样时设置 `temperature=1`、`top_p=1`、`top_k=-1`，关闭 prefix caching。

换用新的模型配置时，先保留重算（`bypass_mode=false`）。如果 [actor 两次前向](https://github.com/verl-project/verl/pull/8026)的差异数为 0，而[采样和重算](https://github.com/verl-project/verl/pull/8025)的差异数大于 0，就可以从同一条回复入手，先看换一个 batch 是否改变结果，再给两边的算子传入相同的输入，找到第一个出现差异的位置。
