---
layout: post
title: "在 verl-omni 里对齐 Qwen3-Omni 的训推 log-prob"
description: 用同一批 token 排查 Transformers 和 vLLM-Omni 的数值差异，实测全参训练、LoRA 和张量并行 rollout 下的误差与耗时。
date: 2026-11-30
categories: deep-dive
tags: rl-post-training verl vllm numerics
og_image: https://cr-gao.github.io/assets/img/zero_diff/og.png
toc:
  sidebar: left
---

{% include lang_switch.liquid %}

用 [verl-omni](https://github.com/verl-project/verl-omni) 给 Qwen3-Omni thinker 做 LoRA 训练时，我在第一步的日志里看到了这两个数。

```text
actor/old_logprobs_mismatch_count
    0
training/rollout_logprobs_mismatch_count
    29259
```

同一批 32,768 个 response token，按第一个指标看，log-prob 全对上了。按第二个看，将近九成都没对上。

这一步里，同一个 token 的 log-prob 一共算了三次。先是 [vLLM-Omni](https://github.com/vllm-project/vllm-omni) 采到这个 token，记下它的 log-prob。整条 response 生成完，训练端的 actor 用 Hugging Face Transformers 和 FSDP2 重算一遍，存进 `old_log_probs`。等到算 loss，actor 还要再做一次带梯度的前向。

第一个计数比的是 actor 自己的两次前向。第二个才把 rollout 也算进来，拿采样时记下的数跟 `old_log_probs` 比。这 29,259 处差异，全都出现在第一次参数更新之前。

这组实验用的是 48 层模型，rollout 用两张卡做张量并行（TP=2）。打开我在 verl-omni 里加的 `true_on_policy` 再跑，连续 7 步两个计数都是 0，平均每步从 29.37 秒增至 34.18 秒。短回复那组反而快了 1.37 秒，省下的时间跟 [LoRA 怎么合并](#cost)有关。

## 旧策略的 log-prob {#what-has-to-match}

以 PPO 为例，单个 token 的概率比是 `exp(log_prob - old_log_prob)`。第一次更新前，新旧策略权重相同，按说这个比值应该是 1。

假设 rollout 给某个 token 的概率是 0.1，actor 算出来是 0.2。按 verl 默认的做法，由 actor 重算旧策略，ratio 是 0.2 / 0.2 = 1。可数据是按 0.1 采的。改用 rollout 记录的概率做分母，ratio 又成了 0.2 / 0.1 = 2，权重明明还没动。

我在另一组实验里见过比这更大的差距。那次冻结了 MoE 的 experts，rollout 用 TP=1，两边都用 FlashAttention-3，让模型自己决定何时结束生成。连续 5 步，每步约 3,200 到 4,000 个 response token，有 2,345 到 2,902 个对不上。差得最多的那个 token，log-prob 相差 0.79 nat，两个概率的比值约为 2.2。

做 on-policy 训练，我希望 actor 眼里的旧策略就是采样用的那个策略。早期用 [4 层小模型](https://github.com/verl-project/verl-omni/issues/637)做实验时，两边概率的相关系数已经有 0.998 了。拿 log-prob 逐个比，8,192 个里一个都没对上。

排查时我干脆把标准定成逐位相同。固定权重版本、token 历史和采样设置，只看有效的 response token。两边的 log-prob 要有相同的 dtype，都是有限值，直接用 `!=` 比，差异数必须为 0。如果像 verl 原来那样先取 `exp` 再比较，`-0.10000000149` 和 `-0.10000000894` 这两个不同的 fp32 数就都会变成 `0.90483743`。

## 只换掉前面那条序列 {#where-the-two-sides-diverge}

先把 vLLM 放到一边。假设要算序列 A 的 log-prob，训练时把它和另一条序列 B 拼成一行，记作 `[B, A]`。下次把它排在 C 后面，变成 `[C, A]`。两次的 attention 都不跨序列，A 能看到的 token 完全一样。

我把这两组输入都交给 actor 算，A 的 log-prob 最多差了 0.033。

rollout 逐个 token 做 decode，actor 拿到整条 response 再跟别的样本一起算。两边很难凑出相同的 batch。这里需要的是 batch invariance，也就是一条序列和谁一起算都得到同样的结果。[Thinking Machines 的文章](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)讲了矩阵形状改变时，kernel 怎么会连加法顺序也一起换掉。

我在 vLLM 上打开 `VLLM_BATCH_INVARIANT=1`，把 decode 过的序列再做一次 prefill，256 个 token 全对上了。单独跑一条和放进 32 条的 batch 里跑，结果也一样。verl-omni 里设 `fsdp_config.batch_invariant=true`，actor 就会用上同一套 kernel，rollout 也会收到这个环境变量。

接下来才好逐个算子比。比如要查 RMSNorm，就拿同一份 hidden state 分别喂给两边。直接从两个模型里各抓一份 RMSNorm 的输出，连上一层的误差也会一起算进来。

| 同一份输入                                                      | 实测结果                                                                 |
| --------------------------------------------------------------- | ------------------------------------------------------------------------ |
| 同步后的权重、embedding、Q/K/V/O 投影、gate 的矩阵乘、`lm_head` | 逐位相同                                                                 |
| RMSNorm、Q/K norm                                               | 74% 的元素相同。Transformers 在乘权重前就转回了 bf16                     |
| 残差相加后做 norm                                               | vLLM 的融合 kernel 直接拿还没舍入的 `x + residual` 做归一化              |
| RoPE                                                            | 73% 的元素相同                                                           |
| MoE                                                             | 选中的 expert 完全相同。路由权重的舍入时机和 expert 的矩阵乘实现都有差别 |

## RoPE 频率丢了几位 {#aligning-both-sides}

我一度以为自己写的 rotary embedding 可以删了。把其他算子都对齐后，单独换回 Transformers 5.19.0 的原版，4 层小模型连跑两步，差异还是 0。

当时测试脚本用 fp32 加载模型，训练脚本用的是 bf16。把测试也改成 bf16，第一步 1,728 个 token 里有 1,724 个对不上，第二步 1,410 个全没对上。

问题出在 `model.to(torch.bfloat16)`。RoPE 的逆频率 `inv_freq` 是个浮点 buffer，跟着权重一起转成了 bf16。等到算旋转角度时再转回 fp32，丢掉的低位也回不来了。rollout 一直保留着原来的 fp32 值。

后来我在注册 buffer 时把它存成了 `int32`。

```python
inv_freq_bits = inv_freq.float().view(torch.int32)
# 计算旋转角度时
freqs = position_ids[..., None].float() * inv_freq_bits.view(torch.float32)
```

`view` 只改变对这 32 个比特的解释。模型转 dtype 时会跳过整数 buffer，算角度时再按 fp32 读出来，逐元素乘上位置就行。现在小模型测试也用 bf16 加载。

RoPE 还有一步是拿算好的角度去旋转 Q 和 K。这一步我改在了 vLLM-Omni 里，跟 RMSNorm、残差相加和 MoE 路由一起，按 Transformers 的顺序运算和舍入。这几个算子由 thinker 的 `hf_numerics` 选项控制。把它们写成 PyTorch 自定义算子，`torch.compile` 就不会把拆开的运算重新融合，CUDA graph 仍然能捕获它们。

<figure class="zd-fig">
{% include zero_diff/zh/ownership.svg %}
<figcaption>图 1. 箭头从改动的一侧指向参照的一侧。RoPE 出现了两次，算频率改在 actor，旋转 Q 和 K 改在 rollout。</figcaption>
</figure>

attention 和 experts 则沿用 vLLM 的 kernel。Transformers 默认用 FlashAttention-2，vLLM 在 Hopper 上选 FlashAttention-3。各用各的，304 个 token 里有 240 个不同。强制 vLLM 也用 FlashAttention-2，还是差了 189 个。我通过 `AttentionInterface` 给 actor 注册了同一个 FlashAttention-3 varlen kernel。打包后每遇到一个从 0 重新开始的 position id，就知道下一条序列从哪里开始。

最后还得核对从 logits 到 log-prob 的这一步。实验用的 vLLM 0.33.0 V1 sampler 先在整个词表上做 fp32 的 `log_softmax`，再用 `gather` 取出采到的 token 对应的那一项。拿 4,096 个 token 测 verl 原来的两种算法，一种全部对不上，另一种有 559 个对不上。actor 也按 sampler 的顺序算，就全对上了。

## 没有 backward 的 MoE kernel {#forward-and-gradient}

FlashAttention-3 自带 backward，vLLM 的 `fused_experts` 没有。这正好是开头那两次 actor 前向需要区别处理的地方。

重算 `old_log_probs` 时不需要梯度，直接返回 `fused_experts` 的结果就行。算 loss 时，注册到 `ExpertsInterface` 的实现还会把同一份 hidden state、expert 编号和路由权重交给 Transformers 的 `grouped_mm` 再算一次。

下面这个函数把两次计算接起来。调用时，`reference` 是 `grouped_mm` 的输出，`value` 是在 `no_grad` 下算出来的 `fused_experts` 输出。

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

下一层拿到的是 `value`。反向传回来的 `grad_output` 交给第一个参数，于是 autograd 沿 `grouped_mm` 的计算图求导。每个需要梯度的 MoE 层都多算了一遍 experts。

逐位一致只要求前向的值相同。梯度我单独测过 attention，固定输入和 loss，取 12 个张量跟 Transformers 的 SDPA 实现比较。FlashAttention-3 的相对 L2 误差为 1.4e-3 到 2.0e-2，Transformers 自带的 eager 实现为 2.2e-3 到 3.1e-2。

## 在哪儿合并 LoRA {#lora}

全参训练时，我核对过同步后的权重，两边逐位相同。换成 LoRA，光核对基座权重就不够了。

我用的是合并式 LoRA。导出时先算出 `W + (B @ A) * scaling`，rollout 拿这份权重做一次 linear。训练时 PEFT 默认算的是 `base(x) + B(A(x)) * scaling`。把括号展开，两边的式子一样，转成 bf16 的地方却不一样。

于是我让 actor 也先合并权重，再做一次 linear。合并留在计算图里，梯度照样能传到 `A` 和 `B`。小模型跑通了。换回 48 层，第一次权重更新后，又有几千个 token 对不上。

我起初怀疑是 FSDP 分片。把 `B @ A` 拆成两份按行算，再拼起来，跟整块算的结果一模一样。换成两个按第 0 维分片的 DTensor，乘积仍然按行分片，也跟整块的结果一样。

跟小模型相比，48 层的训练还开了 parameter offload，导出时 adapter 分片在 CPU 上，前向时却在 GPU 上。我单独拿一个 rank 为 32 的 LoRA，按实际投影的大小算了一次 `(4096, 32) @ (32, 2048)`。

| `B @ A` 的精度 | CPU 和 GPU 算出的 8,388,608 个元素中，有几个不同 |
| -------------- | -----------------------------------------------: |
| fp32           |                                                0 |
| bf16           |                                              179 |

我以为把分片搬回 GPU 就行了，改完又跑了一次。第 2 到第 5 步，分别还有 **1,917、2,292、2,103、2,013** 个 token 对不上。那一版我没把权重存下来比，离线实验也没能复现 offload 时的分片布局，原因至今没查清。

最后我让导出和前向共用同一段合并代码。先收齐 `W`、`A`、`B`，在训练用的 GPU 上转成前向的 dtype，再合并。这次我把第 0 层的 `q_proj` 和第 1 层的 `o_proj` 存了下来。两个 rank 上，每次前向用的合并权重都跟最近一次导出的逐位相同。去掉调试代码，用 3e-6 和 1e-4 两个学习率各跑一遍，第 2 到第 4 步的计数都是 0。

## TP=4 的部分和 {#tensor-parallel-rollouts}

我做过一个故意配错的对照。rollout 开 TP=4，告诉 actor 对面用的是 TP=2。两步下来，分别有 2,625 和 2,524 个 token 对不上。

拿 attention 的输出投影 `o_proj` 来说，TP=4 时每个 rank 只算输入特征的四分之一，得到一份已经舍入到 bf16 的部分和。vLLM 在 batch invariance 下做 all-reduce，按 rank 顺序把这四份结果转成 fp32 累加，最后再转回 bf16。

如果 actor 把整个输入一次乘完，中途就少了那次 bf16 舍入。分成两份算，舍入的位置也跟分四份不同。所以 actor 按 rollout 的 TP 切分 `o_proj` 和 MoE experts，在本地模拟同样的求和。

```python
def _tensor_parallel_sum(partials: list[torch.Tensor]) -> torch.Tensor:
    total = partials[0].float()
    for partial in partials[1:]:
        total = total + partial.float()
    return total.to(partials[0].dtype)
```

Q/K/V 投影、embedding 和 `lm_head` 都不用改。把 actor 的切分数也设成 4，LoRA 跑了 4 步，冻结和训练 experts 各跑了 3 步，10 步全都对上了。机器上 4 张 H20 两两有 NVLink 直连。这个版本的 vLLM 在 TP 大于 2 时需要卡间全互联，才会走固定顺序的 all-reduce。

## 逐步核对 48 层模型 {#results}

回到开头那组实验。关掉 `true_on_policy` 时，7 步里每步有 29,259 到 30,302 个 token 不同。开了以后，7 步合计 229,376 个 token，逐个都相同。图 2 中间一栏就是这组数据。

<figure class="zd-fig">
{% include zero_diff/zh/mismatch.svg %}
<figcaption>图 2. rollout TP=2。纵轴是每步 log-prob 不一致的 response token 占比，折线下方标了个数。对照组关掉了两边的 batch invariance，actor 仍用 FlashAttention-3。</figcaption>
</figure>

thinker 共 31.72B 参数，光 experts 就占了 28.99B。早期为了在两张 H20 上跑起来，我冻结了 experts。后来能训练这部分参数了，我又在第 0 层和第 47 层数了一下每次同步有多少个权重变了。

学习率用训练脚本默认的 3e-6，三次同步里，发生变化的 expert 权重只占 1.38% 到 3.92%。把学习率调到 1e-4，这个比例升到 38.8% 到 79.0%，训推 log-prob 仍然相同。再看 TP=2 那次的输出，第一步平均生成 110 个 token，第二步涨到 922 个，第三步每条回复只剩 1 个 token，梯度范数也变成了 0。

{% details 各组实验的步数和差异计数 %}

以下各组均使用 48 层 thinker、H20 和 CUDA graph。表里统计每步有多少个有效 response token 的 log-prob 不同。横线表示这组没有对应的对照数据。

| 训练方式                             | Rollout TP | 开启后测了几步 | 开启 |          关闭 |
| ------------------------------------ | ---------- | -------------- | ---: | ------------: |
| 全参，冻结 experts，自然长度         | 1          | 5              |    0 |   2,345–2,902 |
| 全参，冻结 experts，每条 1,024 token | 1          | 5              |    0 |             — |
| 全参，训练 experts                   | 1、2       | 共 9           |    0 |             — |
| 全参，训练 experts，阶段间卸载到 CPU | 2          | 5              |    0 |   2,070–2,655 |
| LoRA，自然长度                       | 1、2       | 各 7           |    0 |   2,259–2,724 |
| LoRA、冻结 experts、训练 experts     | 4          | 共 10          |    0 |             — |
| 上述三种，每条 1,024 token           | 2          | 各 7           |    0 | 29,259–30,438 |

{% enddetails %}

## 短回复省下的 1.37 秒 {#cost}

最初测短回复，日志里的生成时间总是 2.03 秒、4.03 秒。原来 trainer 默认每 2 秒才查一次 rollout 有没有完成。举例来说，即使两次生成实际只用了 1.99 秒和 2.01 秒，trainer 也可能在第 2 秒和第 4 秒才分别收到结果。

我把轮询间隔改成 0.05 秒，重跑了下面几组。每步 16 个 prompt，每个采样两次。自然结束时每步约 3,300 个 response token，强制每条生成 1,024 个时每步正好 32,768 个。

<figure class="zd-fig">
{% include zero_diff/zh/step_time.svg %}
<figcaption>图 3. 整步耗时按阶段拆分。rollout TP=2，每种配置跑一次，取第 2 到第 7 步的平均。前三组用两张 H20，rollout 常驻显存。最后一组用四张 H20，训练和生成轮流占用显存，用右侧刻度。</figcaption>
</figure>

看最左边的 LoRA。开了 `true_on_policy`，生成从 1.81 秒增加到 3.32 秒，整步却从 12.57 秒降到了 11.20 秒。缩短最多的是权重同步，从 6.40 秒降到了 3.96 秒。

我另跑了一次，把同步拆开计时。默认导出时，PEFT 在各个 rank 的分片上合并 adapter，平均花 2.62 秒。换成前面为了对齐数值写的那段代码，在 GPU 上用 bf16 合并完整权重，只花了 0.42 秒。光合并就省了 2.20 秒，够抵掉生成多花的时间。换成没有 adapter 要合并的全参训练，冻结 experts，同样是短回复，整步从 10.53 秒增加到 11.93 秒。

再看每条生成 1,024 个 token 的 LoRA。生成多花了 10.42 秒，整步多花了 4.81 秒，增幅 16%。如果把两边的权重同步时间都扣掉，增幅就是 35%。同样的长度，冻结 experts 的全参训练每步多花 20%。四张卡上训练 experts 的那组，参数和优化器状态要在阶段之间卸载到 CPU，光重算、更新和同步就占了 62 到 68 秒，整步增幅只有 5%。

{% details 各阶段耗时，单位为秒 %}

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

还有几组短回复只测过默认的 2 秒轮询。TP=1 时，LoRA 开关都是 12.89 秒，冻结 experts 的全参训练从 10.70 秒变为 14.48 秒。TP=2、训练 experts 且阶段间卸载到 CPU 时，从 56.29 秒变为 55.61 秒，单步耗时在 54.0 到 57.4 秒之间。

{% enddetails %}

我还单独测了 TP=2 的 rollout。32 个请求各生成 512 个 token，预热后取 4 次平均。默认吞吐是 3,243 tokens/s，只开 batch invariance 就降到了 1,749 tokens/s，再开 `hf_numerics` 是 1,497 tokens/s。大部分吞吐损失在只开 batch invariance 时就已经出现了。

至于 experts 多算一遍的开销，表里看不出来。四组里 actor 更新的平均耗时反而都短了一些。我没有单独测出这次额外前向花了多久。

## 升级 vLLM 后的回归 {#keeping-it-at-zero}

**12 月补记。** 升级 vLLM 后，开头的两个计数又分开了。

我用来做回归测试的是一个随机初始化的小 thinker，在两张 GPU 上跑两步，中间检查梯度范数非零，做一次参数更新和权重同步。前面测整步耗时用的是 vLLM 0.33.0，在这个版本上用 TP=2 跑测试，两步都是 0。换到 0.35.0，分别有 120 和 136 个 token 不同，最大差只有 4.77e-7。actor 自己那两遍依然完全相同。

这次可以直接从 logits 开始复现。新版 V2 sampler 用 Triton 分块算 log-prob。我随机生成了 2,048 行 bf16 logits，词表大小 151,936。每行采一个 token，把新 kernel 算出来的 log-prob 跟原来的 fp32 `log_softmax` 加 `gather` 一比，有 334 行不同。让 actor [也调用 V2 sampler 的 kernel](https://github.com/verl-project/verl/pull/9208)，在 0.35.0 上重跑，48 层 TP=2 的 LoRA 4 步、冻结 experts 的全参训练 3 步，计数又都是 0。

CI 里的 CPU 测试只比 RMSNorm、残差、RoPE 和路由，测不到这种 GPU kernel 的变化。

现在换环境，我会先关掉 `bypass_mode` 跑两步，确认开头两项都是 0，再打开它。这样可以直接拿 rollout 的结果当 `old_log_probs`，省掉一次 actor 前向。图 3 的两组 LoRA 每步分别省了 1.14 秒和 1.64 秒，长回复那组相对基线的额外开销从 16% 降到了 11%。跳过重算后，第二个计数也就没法算了，日志里少这一项和它等于 0 是两回事。

## 实验范围 {#not-tested}

逐位比较只覆盖实际采到的 token，没有逐项检查整个词表的概率。实验用的是模拟的纯文本数据，多数组合只跑了一次，最长也只有几步。逐位一致对真实任务的收敛有没有帮助，我还没有数据。

这些测试都在 Hopper 上跑。用的虽然是 Qwen3-Omni，走的只有 thinker 的文本路径。batch 带图像、音频或视频特征时，当前实现会报错。

## 代码和配置 {#status-and-thanks}

全参训练、TP=1 的实现已合入 [verl-omni #898](https://github.com/verl-project/verl-omni/pull/898)。设置 `actor_rollout_ref.model.true_on_policy=true` 即可选用这套实现。实验用同步 trainer，设 `temperature=1`、`top_p=1`、`top_k=-1`，关闭 prefix caching。其余参数见[配置文档](https://github.com/verl-project/verl-omni/blob/main/docs/algo/true_on_policy.md)，启动时会一次列出不符合要求的配置。

rollout 的 TP 支持已合入 [vLLM-Omni #11051](https://github.com/vllm-project/vllm-omni/pull/11051)。本文用到的 LoRA 和 actor 侧 TP 实现在 [verl-omni #952](https://github.com/verl-project/verl-omni/pull/952)，还没合入主分支。

实现时我参考了 verl 的 [DeepSeek-V4 true on-policy 训练脚本](https://github.com/verl-project/verl/pull/7688)和 vLLM 的 [batch invariance](https://docs.vllm.ai/en/stable/features/batch_invariance/)。rollout 和 actor 的对比见 [verl #8025](https://github.com/verl-project/verl/pull/8025)，actor 两次前向的对比和 batch invariance 见 [verl #8026](https://github.com/verl-project/verl/pull/8026)，`hf_numerics` 见 [vLLM-Omni #8186](https://github.com/vllm-project/vllm-omni/pull/8186)。
