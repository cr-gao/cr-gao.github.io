---
layout: post
title: "Zero mismatched log-probs: bitwise on-policy RL for Qwen3-Omni across HF + FSDP and vLLM-Omni"
description: How the trainer and the sampler were made to compute the same log-probs bit for bit, for full-parameter and LoRA training and for tensor-parallel rollouts.
date: 2026-11-30
categories: deep-dive
tags: rl-post-training verl vllm numerics
toc:
  sidebar: left
sitemap: false # preview: drop this line when the post is final
---

{% comment %}
PREVIEW. Title is a placeholder. The Cost section and the cost line of the TL;DR wait for the rollout-heavy
and bypass_mode runs. Figures 1-3 are not drawn yet.
Liquid comments like "E12" name the entry of the experiment log (0diff_verl_omni_pr_log.md in the verl-omni
checkout) a number comes from; "RFC" is verl-omni issue 637. They are not rendered.
Sentences about what I expected or felt are placeholders for the author to make true.
{% endcomment %}

_Preview draft: the step-time numbers in the Cost section are being rerun and the figures are not in yet._

> **TL;DR**
>
> - **The problem.** On the 48-layer Qwen3-Omni thinker, with the same weights, the same tokens and already the same attention kernel on both sides, the trainer and the sampler disagreed on the log-prob of 2345–2902 response tokens per step, by up to 0.79 nats.
> - **The result.** With `true_on_policy=true` the count is 0: raw log-probs compared element by element, no tolerance, at every step, after real optimizer updates and weight syncs.
> - **The coverage.** Full-parameter and LoRA training, rollout tensor parallelism 1, 2 and 4.
> - **The cost.** Step-time numbers are being rerun on a heavier workload; what is measured so far is in [Cost](#cost).

Load the same weights into a trainer and a sampler. Feed both the same tokens. Ask each one for the log-probability of the next token. Do you get the same number?

I would have guessed yes. For the Qwen3-Omni thinker, trained with Hugging Face Transformers under FSDP2 in [verl-omni](https://github.com/verl-project/verl-omni) and sampled with [vLLM-Omni](https://github.com/vllm-project/vllm-omni), the answer was no. On a 4-layer cut of the model every one of 8192 compared tokens came back different.{% comment %} RFC {% endcomment %} On the full 48 layers, after I had already put the same attention kernel on both sides, it was still 2345 to 2902 tokens per step out of roughly 3.2k to 4.0k, and for the worst token the two engines were 0.79 nats apart.{% comment %} E12 {% endcomment %} That is a factor of 2.2 in probability.

Why does that matter? PPO-style methods need the log-prob of each sampled token under the "old" policy. You can take the number the sampler reported, and then the ratio in the loss does not start at one. Or you can recompute it with the trainer, as verl does by default, and then the tokens were not drawn from the distribution you call the old policy. Either way the method is told it is on-policy while the arithmetic says otherwise.

So how close can the two sides get? This post is about making the answer "exactly": the same bits, in the real training loop. It covers where the two engines diverge, how each difference was removed, how the gradient still works, and how the same idea extends to LoRA and to tensor-parallel rollouts.

One thing this post does not claim: that bitwise equality makes training converge better. I have not run that experiment, and I say so again in [Not tested](#not-tested).

## What has to match

"0-diff" is easy to say and easy to water down, so here is the definition I held every run to. For each training step, over the valid response tokens only:

- the sampler and the trainer use the same weight version, the same token history and the same sampling distribution;
- the raw log-probs have the same dtype, are all finite, and differ in **zero** elements.

And then it has to hold again after a real optimizer update and a weight sync, because a check that only passes on freshly loaded weights proves little.

Why insist on raw log-probs? verl already reported a difference between probabilities, taken after `exp`. That comparison hides a 1-ULP difference in the log-prob, which is exactly the kind of difference this work is about. The metric to watch is `training/rollout_logprobs_mismatch_count`, a plain count of elements that are not equal.

The mode also comes with a contract. Temperature 1, no top-p or top-k, no prefix caching, the synchronous trainer, and a few more. The trainer checks all of them at startup and lists every violation in one error, because a setting that silently breaks bitwise equality is worse than a run that refuses to start.

## Where the two sides diverge

Before fixing anything I fed the same input to each operator on both sides and compared the outputs.{% comment %} RFC {% endcomment %}

| Operator                                                          | HF actor vs vLLM-Omni rollout                                                                                        |
| ----------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| synced weights, embedding, q/k/v/o and gate GEMMs, `lm_head`      | bitwise equal                                                                                                        |
| log-prob from the same hidden state (fp32 `log_softmax` + gather) | bitwise equal                                                                                                        |
| RMSNorm, q/k norm                                                 | 74% of elements equal: HF casts to bf16 before the weight multiply                                                   |
| residual + norm                                                   | vLLM normalises the unrounded `x + residual` in one fused kernel                                                     |
| rope                                                              | 73% equal                                                                                                            |
| attention                                                         | HF defaults to FlashAttention-2, vLLM picks FlashAttention-3 on Hopper: 240 of 304 tokens differ end to end          |
| MoE                                                               | the selected experts are identical; the routing weights are rounded at a different point and the expert GEMM differs |

Two things stood out. The big matrix multiplies, which I expected to be the problem, were already equal. And the differences that remained were not bugs on either side. They were choices: where to round, which kernel to call, whether to fuse two operations.

There was a second, less obvious problem. Is the trainer even consistent with itself? It was not: packing the same sequence after a different one moved its log-probs by 3.3e-2.{% comment %} RFC {% endcomment %} vLLM under `VLLM_BATCH_INVARIANT=1` was self-consistent, decode against prefill and alone against a batch of 32. That made the rollout a valid target to aim at, and it meant the trainer needed batch-invariant operators too.

## Aligning both sides

The designs I had read pick one engine as the reference: the inference kernels define every value, and the trainer wraps them. I ended up somewhere else. **Each difference is fixed on the side that owns it, and the Transformers layers keep their own `forward`.**

{% comment %} Figure 1: two columns (actor, rollout), one row per piece, an arrow showing which side moved. {% endcomment %}

The trainer moves toward the sampler where the sampler runs a kernel that cannot reasonably change:

- **Attention.** An attention function registered with Transformers' `AttentionInterface` calls the FlashAttention-3 varlen kernel, the one vLLM runs on Hopper. It derives the sequence boundaries from the packed position ids.
- **MoE experts.** An experts implementation registered with `ExpertsInterface` returns the output of vLLM's `fused_experts` kernel. More on its gradient below.
- **Rope frequencies.** A replacement rotary embedding multiplies positions and inverse frequencies elementwise in fp32, as the rollout does.
- **Log-prob formula.** fp32 `log_softmax` over the full vocabulary, then gather: the formula the vLLM sampler uses. verl's two existing branches were not bitwise equal to it; 4096 of 4096 and 559 of 4096 tokens differed.{% comment %} RFC {% endcomment %}

The sampler moves toward the trainer where the difference is only operation order:

- **RMSNorm, residual add, rope, MoE routing.** A thinker-stage option in vLLM-Omni, `hf_numerics`, runs these with Hugging Face's order and rounding. Each one is a torch custom op, so torch.compile treats it as opaque and cannot fuse it back into different arithmetic, and it is still captured into CUDA graphs.

Why split it this way instead of moving everything to one side? Rewriting the trainer's norm and routing to mimic fused inference kernels would have meant a second copy of the model code to maintain. Asking the sampler to follow a different rounding order for four cheap operators was the smaller change, and it left the expensive kernels, attention and the experts, exactly as vLLM ships them.

The rope piece taught me how small a cause can be. Casting the model to bf16 also rounds Hugging Face's inverse-frequency buffer to bf16, while the rollout keeps it in fp32. With that one buffer wrong, 1724 of 1728 tokens mismatched on a tiny model.{% comment %} E7 {% endcomment %} The replacement stores the frequencies as int32 bits so the cast cannot touch them.

## Forward from one kernel, gradient from another

Here is the question I get asked first: if the trainer's forward now runs inference kernels, how does it train?

The observation that makes this tractable is that 0-diff constrains the **forward values only**. The backward pass is not compared with anything, so it does not have to be bitwise equal to anything. Each piece gets its gradient in whatever way is correct and cheap:

| Piece                      | Forward value                         | Backward                                              |
| -------------------------- | ------------------------------------- | ----------------------------------------------------- |
| attention                  | hub FlashAttention-3 kernel           | the kernel's own backward                             |
| MoE experts                | vLLM `fused_experts`, under `no_grad` | Transformers' `grouped_mm` experts on the same inputs |
| RMSNorm, residual, routing | native Transformers modules           | ordinary autograd                                     |
| rope                       | elementwise fp32, under `no_grad`     | none needed, no parameters                            |
| log-prob                   | fp32 `log_softmax` + gather           | ordinary autograd                                     |

The experts are the interesting case. `fused_experts` has no backward at all. So the forward runs twice: once through the fused kernel for the value, once through `grouped_mm` to build a graph, and a small autograd function returns the first while sending the gradient to the second.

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

Is that gradient "right"? It is the exact gradient of `grouped_mm` at the same inputs, and the two forwards differ only by rounding. As a sanity check on the same idea for attention, gradients with the registered kernel were within 1.4e-3 to 2.0e-2 relative L2 of Hugging Face's sdpa path, the same range as Hugging Face's own eager path against sdpa.{% comment %} RFC {% endcomment %} The price is that the experts run twice per MoE layer whenever gradients are needed.

## LoRA

Full-parameter training of a 31.7B-parameter model is not what most people run. Does the same guarantee survive LoRA?

Not for free. With merged LoRA the sampler receives plain weights `W + B @ A * scaling` and has no LoRA operators at all. PEFT's forward on the trainer computes something else: `base(x) + B(A(x)) * scaling`. Same mathematics, different rounding.

The fix is to make the trainer's LoRA linears forward with the merged weight, so both sides run one linear on one weight. The gradient still reaches `A` and `B`, because the merge is part of the autograd graph.

That was the plan, and on a tiny model it worked. On the 48-layer model it failed with thousands of mismatches per step.{% comment %} E24 {% endcomment %} What was different? I went through three hypotheses. Two were wrong, and offline experiments ruled them out: a matmul computed in row shards is bitwise equal to the whole one, and so is a product of sharded tensors. The third held:

**The same bf16 matmul gives different results on CPU and on GPU.** For a rank-32 `B @ A` of the size of a real projection, 179 of 8,388,608 elements differed. In fp32, none did.{% comment %} E24 {% endcomment %}

With parameter offload, the adapter shards sit on the CPU when weights are exported, so the sampler was getting a merge computed on CPU while the trainer's forward merged on GPU. About two hundred elements per projection, each off by one bf16 step, were enough.

So the rule became: **one definition of the merge, shared by export and forward**: whole tensors rather than shards, in the forward dtype, on the training device. With that, the 48-layer runs went to zero. I should also say what I did not find out: an intermediate version that merged on the shards and then moved the result to the GPU still failed, and I never pinned down why.

## Tensor-parallel rollouts

The recipes run the rollout with tensor parallelism, so a mode that only works at TP=1 is a demo. What changes at TP=2?

With TP, vLLM's row-parallel layers, the attention output projection and the MoE experts, compute one bf16 partial result per rank. Under batch invariance the all-reduce then adds the partials in fp32, in rank order, and rounds once. A single matmul over all the features, which is what the trainer does, rounds differently.

So the trainer replays the sampler's sum. It splits the same two layers by rank and adds the partial results the same way:

```python
def _tensor_parallel_sum(partials: list[torch.Tensor]) -> torch.Tensor:
    total = partials[0].float()
    for partial in partials[1:]:
        total = total + partial.float()
    return total.to(partials[0].dtype)
```

The column-parallel layers, q/k/v, the embedding and `lm_head`, needed no change. And the control behaves as it should: with a TP=4 rollout and a trainer that sums over 2 ranks, 2524 to 2625 tokens per step mismatch.{% comment %} E32 {% endcomment %}

One hardware condition is worth knowing. Above two ranks the GPUs have to be fully connected, otherwise vLLM does not use its fixed-order all-reduce.

## Results

{% comment %} Figure 2: mismatched tokens per step, mode on vs off, one panel per configuration. {% endcomment %}

Every row is the 48-layer thinker (31.72B parameters, 28.99B of them in the experts) on H20 GPUs, with CUDA graphs on the rollout.

| Training                                                | Rollout TP | Steps            | Mismatched tokens, mode on | Mode off           |
| ------------------------------------------------------- | ---------- | ---------------- | -------------------------- | ------------------ |
| full-parameter, experts frozen                          | 1          | 5 × 32768 tokens | 0                          | 2345–2902 per step |
| full-parameter, experts trainable                       | 1 and 2    | 9                | 0                          |                    |
| full-parameter, experts trainable, recipe memory layout | 2          | 5                | 0                          | 2070–2655 per step |
| LoRA                                                    | 1 and 2    | 3–4 per run      | 0                          | 2259–2724 per step |
| LoRA, full-parameter frozen and trainable               | 4          | 10               | 0                          |                    |

{% comment %} rows: E12; E32 A; E33; E24/E31 with the mode-off LoRA arms of E32 C; E32 B. {% endcomment %}

Is a run at a small learning rate a trivial test, though? It is a fair worry. At the recipe's learning rate of 3e-6 with bf16 weights, only 1.38% to 3.92% of the expert elements change at each sync, each by one bf16 step.{% comment %} E32 {% endcomment %} So I also ran at 1e-4, where 38.8% to 79.0% change, and the count stayed at zero.

TP=4 was measured on a single 4×H20 machine with every pair of GPUs connected by NVLink.

## Cost

{% comment %} Figure 3: stacked bars per configuration, off vs on (vs on + bypass_mode): gen / old_log_prob / update_actor / update_weights. {% endcomment %}

What does a training step cost with the mode on? I only report whole-step time here, with the workload next to every number, because a rollout benchmark on its own says little about a training run. Measured so far, at about 3300 response tokens per step and one run per arm:

| Training                                                | Rollout TP | Step, mode off | Step, mode on |
| ------------------------------------------------------- | ---------- | -------------- | ------------- |
| full-parameter, experts trainable, recipe memory layout | 2          | 56.29 s        | 55.61 s       |
| LoRA                                                    | 1          | 12.89 s        | 12.89 s       |
| LoRA                                                    | 2          | 12.23 s        | 11.73 s       |
| full-parameter, experts frozen                          | 1          | 10.70 s        | 14.48 s       |
| full-parameter, experts frozen                          | 2          | 11.03 s        | 12.32 s       |

{% comment %} E33; E32 C {% endcomment %}

In the first row the steps range from 54.0 to 57.4 s, so the difference is inside the noise. Where the mode does cost time, all of it is in generation. With LoRA that is offset by a shorter weight sync, 2.2 to 2.5 s less with the mode on.

These steps are light on generation, so they flatter the mode. Matched runs on a rollout-heavy workload, with every response forced to 1024 tokens, are running now, together with `bypass_mode`, which skips the old log-prob recompute once the two sides are bitwise equal. This section will be rewritten around them.

## Keeping it at zero

Bitwise equality is brittle by nature. One kernel swap in a dependency and it is gone, and nothing crashes. How do you keep it?

- **The startup contract** rejects the settings that break it.
- **A gate** trains a tiny random thinker on two GPUs and checks that the count is zero at steps 1 and 2, with a nonzero gradient norm in between. A third stage does the same with merged LoRA.
- **A CPU test** compares the vLLM-Omni norm, residual, rope and routing ops with the Transformers modules bit for bit on every CI run. It cannot see kernel-level differences, so the gate has to be rerun after a vLLM, CUDA or cuBLAS upgrade.

The equal GEMMs deserve the same caution. They came out bitwise equal in every run at the pinned versions. That is a measurement, not something the kernels promise.

## Not tested

- A real dataset, and whether bitwise equality changes convergence. Every run above used dummy text data for a handful of steps.
- Multimodal inputs. The mode covers text-only prompts, and the actor raises on a batch with image, video or audio features.
- GPUs other than Hopper.
- Repeated runs. Most arms ran once.
- TP values other than 1, 2 and 4.

## Status and thanks

The full-parameter mode is merged in verl-omni ([#898](https://github.com/verl-project/verl-omni/pull/898)); the usage is in the [docs](https://github.com/verl-project/verl-omni/blob/main/docs/algo/true_on_policy.md). LoRA and tensor parallelism are in review ([verl-omni #952](https://github.com/verl-project/verl-omni/pull/952), [vllm-omni #11051](https://github.com/vllm-project/vllm-omni/pull/11051)), and TP above 1 needs that vLLM-Omni change.

This builds directly on other people's work: the DeepSeek-V4 true on-policy recipe in verl ([#7688](https://github.com/verl-project/verl/pull/7688)), vLLM's [batch invariance](https://docs.vllm.ai/en/stable/features/batch_invariance/), and Thinking Machines' [post on batch-invariant kernels](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/). The pieces of this work outside verl-omni are [verl #8025](https://github.com/verl-project/verl/pull/8025), [verl #8026](https://github.com/verl-project/verl/pull/8026) and [vllm-omni #8186](https://github.com/vllm-project/vllm-omni/pull/8186).

AI assistance was used for the implementation and the experiments.
