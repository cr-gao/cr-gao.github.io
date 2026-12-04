---
layout: about
title: about
permalink: /
subtitle: RL post-training and inference systems for LLMs and diffusion models.

profile:
  align: right
  image: prof_pic.png
  image_circular: false # crops the image to make it circular
  more_info: >
    <p>MSCS, UT Austin (2026–)</p>
    <p>BSE CE, Michigan (2026)</p>
    <p>BE ME, SJTU (2026)</p>

selected_papers: false # includes a list of papers marked as "selected={true}"
social: true # includes social icons at the bottom of the page

announcements:
  enabled: true # includes a list of news items
  scrollable: true # adds a vertical scroll bar if there are more than 3 news items
  limit: 5 # leave blank to include all the news in the `_news` folder

latest_posts:
  enabled: true
  scrollable: true # adds a vertical scroll bar if there are more than 3 new posts items
  limit: 3 # leave blank to include all the blog posts
---

I'm Chenrui, an M.S. student in Computer Science at [UT Austin](https://www.cs.utexas.edu/), previously at the [University of Michigan](https://www.eecs.umich.edu/) and Shanghai Jiao Tong University.

I work on **RL post-training and inference systems** for LLMs and diffusion models. Most of my recent work sits at the boundary between the engine that samples and the engine that trains: making the two agree, correcting the update when they don't, and keeping the loop fast. Almost all of it is upstream. I am a committer of [verl-omni](https://github.com/verl-project/verl-omni) and contribute to [verl](https://github.com/verl-project/verl), [vllm-omni](https://github.com/vllm-project/vllm-omni) and [sglang-omni](https://github.com/sgl-project/sglang-omni).

## Current focus: when the sampler and the trainer disagree

In RL post-training the tokens come from an inference engine and the gradient from a training framework. With the same weights, the two still assign different probabilities to the same token, and a policy-gradient update assumes they don't.

- **Removing the difference** · verl-omni, vllm-omni<br>
  [Bitwise on-policy RL](https://github.com/verl-project/verl-omni/pull/898) for Qwen3-Omni: the trainer and the sampler compute the same log-probs bit for bit, **zero** mismatched tokens where the default setup has thousands per step. Full-parameter training is merged; LoRA and tensor-parallel rollouts are in open PRs. Earlier, a [mapping fix](https://github.com/verl-project/verl-omni/pull/279) cut BAGEL's log-prob drift **157×**. Write-up: [how it works and what it costs]({{ "/blog/2026/bitwise-on-policy-qwen3-omni/" | relative_url }}).
- **Training through the difference** · verl<br>
  [Score centering](https://github.com/verl-project/verl/pull/8010), an additive correction for the mismatch, kept training stable with an fp8 sampler where plain policy gradient collapsed.

## Selected upstream work

- **On-policy distillation for diffusion RL** · verl-omni<br>
  Built end to end: [distillation losses](https://github.com/verl-project/verl-omni/pull/300), a [frozen-teacher runtime](https://github.com/verl-project/verl-omni/pull/325) and [multi-teacher routing](https://github.com/verl-project/verl-omni/pull/427). The student matches its RL teacher about **5×** faster than training with GRPO.
- **Trainer throughput** · verl-omni<br>
  [Hybrid rollout switching](https://github.com/verl-project/verl-omni/pull/575) raised Wan2.2 video throughput by **22%** on the same GPUs, and [async teacher scheduling](https://github.com/verl-project/verl-omni/pull/495) cut the teacher wait from 3.6 s to 0.02 s.
- **Video diffusion acceleration** · vllm-omni<br>
  [Sequence parallelism for linear attention](https://github.com/vllm-project/vllm-omni/pull/5940) in SANA-Video: **1.80×** on two GPUs and **3.57×** with [CFG parallelism](https://github.com/vllm-project/vllm-omni/pull/5861) on four.
- **Engine reliability** · vllm-omni<br>
  A [keep-mode pause](https://github.com/vllm-project/vllm-omni/pull/7685) that quiets a busy diffusion replica without discarding finished work, plus fixes for [silent sleep and wake-up failures](https://github.com/vllm-project/vllm-omni/pull/7811), an [orchestrator hang](https://github.com/vllm-project/vllm-omni/pull/7812) and a [batch-mixing attention bug](https://github.com/vllm-project/vllm-omni/pull/5866).
- **Multimodal prefill** · sglang-omni<br>
  A [batched embedding merge](https://github.com/sgl-project/sglang-omni/pull/1161) for Qwen3-Omni: host syncs fell from 96 to 0 per batch and the merge ran **2.1–4.1×** faster.

Before this I did robotics research at CMU's [ARCS Lab](https://arcs-lab.github.io/) ([VAMP-MR]({{ "/publications/" | relative_url }}), IROS 2026) and at UC Irvine. The full list, with numbers, is on the [cv](/cv/) page.
