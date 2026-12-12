---
layout: post
title: "On-policy distillation as variational inference"
description: Reverse-KL on-policy distillation is variational inference with the teacher as the posterior. The objective depends on which prefixes the student reaches and on what it says there, and token-level OPD differentiates only the second.
date: 2026-12-11
categories: paper-notes
tags: rl-post-training on-policy-distillation variational-inference policy-gradient
toc:
  sidebar: left
---

On-policy distillation (OPD) trains a student on its own samples, scored by a teacher. This post reads reverse-KL OPD as variational inference: the teacher is the posterior and the student is its approximation.

**The student decides how often it reaches a prefix and what it says once it gets there.** The variational objective depends on both. The token-level update, which trains each token with a discount factor of zero, holds the prefix fixed and differentiates the next-token distribution.

## The teacher as a posterior

Fix a prompt $$x$$. A student writes a response $$y$$, and a teacher scores what the student wrote. For reverse-KL OPD, the loss on this prompt is

$$
\begin{aligned}
\mathcal L_{\mathrm{seq}}(\theta)
&=D_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid x)\,\Vert\,\pi_T(\cdot\mid x)\big)\\
&=\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}
\left[\log\frac{\pi_\theta(y\mid x)}{\pi_T(y\mid x)}\right].
\end{aligned}
$$

Here $$y$$ is the **whole response**. The student supplies both the samples and the distribution we're fitting. The teacher supplies the target.

This is the same optimization we do in [variational inference](https://arxiv.org/abs/1601.00670). Given an observation $$x$$, we pick a tractable distribution $$q_\theta(z\mid x)$$ to approximate a posterior $$p(z\mid x)$$ by minimizing $$D_{\mathrm{KL}}(q_\theta\,\Vert\,p)$$. In OPD the unknown $$z$$ is the response, the student is $$q_\theta$$, and the teacher plays the role of the posterior. A single set of student weights does this for many prompts, which makes the approximation amortized.

We can make the correspondence exact. Pick any fixed distribution $$\mu$$ over prompts with $$\mu(x)>0$$ and define a joint model $$p_T(x,y)=\mu(x)\pi_T(y\mid x)$$. Its evidence lower bound (ELBO) is

$$
\begin{aligned}
\mathcal E(\theta)
&=\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}
\left[\log\frac{p_T(x,y)}{\pi_\theta(y\mid x)}\right]\\
&=\log\mu(x)-\mathcal L_{\mathrm{seq}}(\theta).
\end{aligned}
$$

The prompt distribution drops out of the gradient. We don't need a reward model or any assumption about how the teacher was trained. In a typical inference problem the posterior is expensive to normalize. Here we can already ask the teacher for normalized probabilities. What we want is a student that can generate from a similar distribution on its own.

Figure 1 puts this next to ordinary variational inference, and next to the KL-regularized RL problem that comes up at the end.

<figure class="zd-fig">
{% include opd/regions.svg %}
<figcaption>Figure 1. A region stands for where a distribution puts its probability. In variational inference and in KL-regularized RL the posterior lies inside a prior and has to be inferred. In on-policy distillation the posterior is the teacher, which we can evaluate directly. In each case a simpler distribution is fitted to it.</figcaption>
</figure>

## Differentiate the distribution over responses

I'll leave the prompt implicit. Take a fixed teacher and a student with the same vocabulary and positive probabilities on the same finite response space. The student samples from the policy we differentiate. I sum through the stop token or a fixed length cap, without dividing by response length. All contributions after termination are zero.

Written out, the expectation is a sum over every possible response $$y\in\mathcal Y$$,

$$
D_\theta(y)=\log\frac{\pi_\theta(y)}{\pi_T(y)},
\qquad
\mathcal L_{\mathrm{seq}}(\theta)=\sum_{y\in\mathcal Y}\pi_\theta(y)D_\theta(y).
$$

The student appears twice, in the sampling distribution and in the log ratio. Let $$s(y)=\nabla_\theta\log\pi_\theta(y)$$ be the score of a response. Since $$\nabla_\theta\pi_\theta(y)=\pi_\theta(y)s(y)$$ and the teacher is fixed,

$$
\begin{aligned}
\nabla_\theta\mathcal L_{\mathrm{seq}}
&=\sum_y \nabla_\theta\pi_\theta(y)\,D_\theta(y)
+\sum_y\pi_\theta(y)\,\nabla_\theta D_\theta(y)\\
&=\mathbb E_{\pi_\theta}\big[D_\theta(y)\,s(y)\big]
+\mathbb E_{\pi_\theta}[s(y)].
\end{aligned}
$$

The second term is $$\nabla_\theta\sum_y\pi_\theta(y)=0$$. If I sample a response, hold its tokens fixed and backpropagate through the log ratio alone, I get precisely the term whose expectation vanishes.

The remaining term weights the score of a response by its log ratio. Its negative is the ELBO gradient in score-function form, the one [black-box variational inference](https://arxiv.org/abs/1401.0118) estimates from samples that cannot be reparameterized, as with discrete tokens. Write $$h_t=(x,y_{<t})$$ for the prefix before token $$t$$, and let

$$
d_t=\log\frac{\pi_\theta(y_t\mid h_t)}{\pi_T(y_t\mid h_t)},
\qquad
s_t=\nabla_\theta\log\pi_\theta(y_t\mid h_t).
$$

By the autoregressive factorization, $$D_\theta(y)=\sum_k d_k$$ and $$s(y)=\sum_t s_t$$. Multiplying the sums gives

$$
\nabla_\theta\mathcal L_{\mathrm{seq}}
=\mathbb E\left[\left(\sum_t s_t\right)\left(\sum_k d_k\right)\right]
=\mathbb E\left[\sum_t s_t\sum_{k\ge t}d_k\right].
$$

The last equality uses causality. By the time we sample $$y_t$$, every earlier log ratio is known. Conditional on that prefix, the score of the next draw has mean zero.

{% details Derivation %}

At any fixed prefix,

$$
\mathbb E[s_t\mid h_t]
=\sum_v\pi_\theta(v\mid h_t)\nabla_\theta\log\pi_\theta(v\mid h_t)
=\nabla_\theta\sum_v\pi_\theta(v\mid h_t)=0.
$$

For $$k<t$$, conditioning on the prefix lets us pull $$d_k$$ outside the inner expectation,

$$
\mathbb E[s_t d_k]
=\mathbb E\big[d_k\,\mathbb E[s_t\mid h_t]\big]=0.
$$

On an individual rollout the product can be quite large. It cancels when we average over the choice at position $$t$$. A later log ratio depends on that choice through its prefix, so the same argument stops working.

{% enddetails %}

<figure class="zd-fig">
{% include opd/matrix.svg %}
<figcaption>Figure 2. Each cell pairs a token's score with one log ratio in a four-token response. Reading down the third column, for example, the third log ratio weights the first three scores in the sequence gradient. In the local update it weights only the third.</figcaption>
</figure>

## Hold the prefix fixed

We can derive the diagonal directly. At a given prefix $$h$$, compute the reverse KL over the vocabulary,

$$
K_\theta(h)=\sum_{v\in\mathcal V}\pi_\theta(v\mid h)
\log\frac{\pi_\theta(v\mid h)}{\pi_T(v\mid h)}.
$$

An individual $$d_t$$ can be negative. Averaged over the next token it gives $$K_\theta(h_t)$$, which is nonnegative. Taking that average at every position is the chain rule for KL, and it is an exact equality,

$$
\begin{aligned}
\mathcal L_{\mathrm{seq}}(\theta)
&=\mathbb E_{y\sim\pi_\theta}\left[\sum_t d_t\right]\\
&=\mathbb E_{y\sim\pi_\theta}\left[\sum_t K_\theta(h_t)\right].
\end{aligned}
$$

The sum inside each $$K_\theta(h_t)$$ runs over the entire vocabulary $$\mathcal V$$. The outer expectation still ranges over prefixes the student might generate. A rollout samples the outer expectation. At each visited prefix we can sum over the vocabulary exactly, or use the one token we drew to estimate that sum.

The chain rule holds for any posterior. What OPD adds is that every term can be evaluated: the posterior's next-token distribution at a prefix is the teacher's next-token distribution, and a forward pass returns it. In a typical inference problem that conditional hides a sum over every way the response could continue, and we could only score a complete sample. The local objective below is available because the teacher has already done that sum.

To write the local objective explicitly, freeze a copy of the student at $$\bar\theta$$ for sampling. Then

$$
\mathcal L_{\mathrm{tok}}(\theta;\bar\theta)
=\mathbb E_{y\sim\pi_{\bar\theta}}\left[\sum_t K_\theta(h_t)\right].
$$

At $$\theta=\bar\theta$$ the two losses have exactly the same value. For the local update we differentiate only the first argument. At a given prefix this gives

$$
\begin{aligned}
\nabla_\theta K_\theta(h)
&=\sum_v \nabla_\theta\pi_\theta(v\mid h)
\left(\log\frac{\pi_\theta(v\mid h)}{\pi_T(v\mid h)}+1\right)\\
&=\mathbb E[s_t d_t\mid h_t=h].
\end{aligned}
$$

The $$+1$$ drops out because the probabilities sum to one. Average these local gradients over student rollouts and we get the token-level update,

$$
\begin{aligned}
G_{\mathrm{tok}}(\theta)
&=\left.\nabla_\theta\mathcal L_{\mathrm{tok}}(\theta;\bar\theta)\right|_{\bar\theta=\theta}\\
&=\mathbb E_{\pi_\theta}\left[\sum_t\nabla_\theta K_\theta(h_t)\right]
=\mathbb E_{\pi_\theta}\left[\sum_t s_t d_t\right].
\end{aligned}
$$

This also gives a way to implement the update with just the sampled tokens. On a fresh student rollout, backpropagate through

$$
\widehat{\mathcal L}_{\mathrm{tok}}
=\sum_t \operatorname{stopgrad}(d_t)\,\log\pi_\theta(y_t\mid h_t).
$$

Its gradient is $$\sum_t d_t s_t$$. The log ratio supplies the weight, and the second factor supplies the score. In policy gradient language, gradient descent on this surrogate uses reward $$-d_t=\log\pi_T(y_t\mid h_t)-\log\pi_\theta(y_t\mid h_t)$$ with discount zero. The [Thinking Machines post](https://thinkingmachines.ai/blog/on-policy-distillation/) trains with this update.

## How the student got to the prefix

To recover the upper triangle, write $$\rho_{\theta,t}(h)$$ for the probability of reaching prefix $$h$$ at position $$t$$. Applying the product rule to the chain rule above gives

$$
\nabla_\theta\mathcal L_{\mathrm{seq}}
=
\underbrace{\sum_{t,h}\rho_{\theta,t}(h)\nabla_\theta K_\theta(h)}_{G_{\mathrm{tok}}}
+
\underbrace{\sum_{t,h}K_\theta(h)\nabla_\theta\rho_{\theta,t}(h)}_{\text{change in which prefixes we visit}}.
$$

A prefix is made of all the earlier tokens. Its score is $$\sum_{j<t}s_j$$, so the second term can also be written as

$$
\mathbb E\left[\sum_t K_\theta(h_t)\sum_{j<t}s_j\right]
=\mathbb E\left[\sum_t d_t\sum_{j<t}s_j\right].
$$

The earlier scores are known given $$h_t$$, so replacing the conditional mean $$K_\theta(h_t)$$ with the sampled $$d_t$$ leaves the expectation unchanged. These are exactly the terms above the diagonal in Figure 2. Collecting them by score gives

$$
\nabla_\theta\mathcal L_{\mathrm{seq}}-G_{\mathrm{tok}}
=\mathbb E\left[\sum_t s_t\sum_{k>t}d_k\right].
$$

So a sampled token can give an unbiased estimate of the local gradient, and a full-vocabulary calculation can still miss part of the sequence gradient. The vocabulary sum averages over what comes next. The missing term comes from how we got here.

One consequence is that the sequence loss can supply a gradient at a prefix where the two next-token distributions already agree. If one continuation is harder to match than another, putting less mass on it lowers the expected future KL, with the continuation distributions held fixed. [Strauss, Fowl and Razin](https://arxiv.org/abs/2611.23397) call this _future agreement bias_.

A two-token response is enough to see it. On the first token the student and the teacher both choose A or B with probability $$1/2$$. After A they agree on the second token. After B the student is uniform over two tokens and the teacher puts $$0.9$$ on one of them, so $$K_\theta(\mathrm B)=\tfrac12\log\tfrac{0.5}{0.9}+\tfrac12\log\tfrac{0.5}{0.1}\approx0.511$$ while $$K_\theta(\mathrm A)=0$$.

<figure class="zd-fig">
{% include opd/two_token.svg %}
<figcaption>Figure 3. A two-token example. Bars are next-token probabilities. The student matches the teacher on the first token and after A, and not after B. The local update has no gradient on the first token. The sequence update moves probability from B to A.</figcaption>
</figure>

The first-token distributions agree, so the local update leaves the first token's logits alone. The sequence loss also contains the KL the student expects to pay on the second token, $$\tfrac12K_\theta(\mathrm A)+\tfrac12K_\theta(\mathrm B)$$, and its derivative with respect to the logit of A is

$$
\pi_\theta(\mathrm A)\Big(K_\theta(\mathrm A)-\tfrac12K_\theta(\mathrm A)-\tfrac12K_\theta(\mathrm B)\Big)
=\tfrac12\,(0-0.255)\approx-0.128.
$$

Gradient descent raises the logit of A. The student starts choosing A more often than the teacher does, because responses that begin with B are the ones it matches poorly. Both updates also train the second token after B, where the disagreement is. Only the sequence update reacts to it one token earlier.

For me the distinction is easiest to see by following one disagreement back through a response. In the sequence gradient, $$d_t$$ weights the scores of all the choices up to and including token $$t$$. In the local update it weights just $$s_t$$. Both updates train on the student's own prefixes. They differ in how far back they assign the cost of a disagreement.

## A connection to KL-regularized RL

The joint model at the start works for any teacher. If we also have a reference policy $$\pi_0$$ and a reward $$R$$, we can give the posterior a more specific interpretation. This is the [control as inference](https://arxiv.org/abs/1805.00909) construction, the right panel of Figure 1.

Keep the prompt fixed. Draw $$y\sim\pi_0$$ and accept it with probability $$p(O=1\mid y)=e^{(R(y)-M)/\beta}$$, where $$\beta>0$$ and $$M$$ bounds the reward from above. We learn that a response was accepted, but we don't see which one. The evidence and posterior are

$$
\begin{aligned}
p(O=1)&=\sum_y\pi_0(y)e^{(R(y)-M)/\beta}
=e^{-M/\beta}Z,\\
\pi^*(y)&=p(y\mid O=1)
=\frac{\pi_0(y)e^{R(y)/\beta}}{Z},
\qquad Z=\mathbb E_{\pi_0}[e^{R(y)/\beta}].
\end{aligned}
$$

The observation here is the acceptance event, and its ELBO can be expanded in two ways. Equating them gives

$$
\mathbb E_{\pi_\theta}[R]-\beta D_{\mathrm{KL}}(\pi_\theta\,\Vert\,\pi_0)
=\beta\log Z-\beta D_{\mathrm{KL}}(\pi_\theta\,\Vert\,\pi^*).
$$

{% details Derivation %}

Expanding the joint as prior times likelihood gives one expression for the ELBO,

$$
\begin{aligned}
\mathcal E_O
&=\mathbb E_{\pi_\theta}\left[\log\frac{\pi_0(y)p(O=1\mid y)}{\pi_\theta(y)}\right]\\
&=\frac{\mathbb E_{\pi_\theta}[R]-M}{\beta}-D_{\mathrm{KL}}(\pi_\theta\,\Vert\,\pi_0).
\end{aligned}
$$

Factor the very same joint as evidence times posterior, $$p(y,O=1)=p(O=1)\pi^*(y)$$, and we get

$$
\begin{aligned}
\mathcal E_O
&=\mathbb E_{\pi_\theta}\left[\log\frac{p(O=1)\pi^*(y)}{\pi_\theta(y)}\right]\\
&=\log p(O=1)-D_{\mathrm{KL}}(\pi_\theta\,\Vert\,\pi^*)\\
&=\log Z-\frac{M}{\beta}-D_{\mathrm{KL}}(\pi_\theta\,\Vert\,\pi^*).
\end{aligned}
$$

Equating the two expressions, multiplying by $$\beta$$ and adding $$M$$ cancels the shift.

{% enddetails %}

If the teacher equals $$\pi^*$$, minimizing the sequence KL to the teacher maximizes the KL-regularized return on the left.

We can also work backwards from a fixed teacher. Insert a reference into the log ratio,

$$
\log\frac{\pi_T(y)}{\pi_\theta(y)}
=\log\frac{\pi_T(y)}{\pi_0(y)}
-\log\frac{\pi_\theta(y)}{\pi_0(y)}.
$$

Taking the student expectation gives the starting point of [generalized OPD](https://arxiv.org/abs/2602.12125). The first term acts as an implicit reward and the second gives the KL penalty. In the units above, set $$R_T(y)=\beta\log(\pi_T(y)/\pi_0(y))$$. Then $$\pi_0(y)e^{R_T(y)/\beta}=\pi_T(y)$$ and $$Z=1$$.

In ordinary reverse-KL distillation the reference cancels. Generalized OPD scales the reward term by $$\lambda$$ while keeping the penalty fixed. The unrestricted sequence optimum becomes $$\pi_\lambda^*(y)\propto\pi_0(y)(\pi_T(y)/\pi_0(y))^\lambda$$. At $$\lambda=1$$ we recover the teacher for any reference. At other values the choice of reference matters.

Changing the reference changes the reward we infer from the same teacher. The construction gives us a reward that makes the teacher optimal. It cannot tell us which reward, if any, the teacher was trained on.

## The teacher's log ratio is a soft advantage

So far the reward has been attached to whole responses. Take a reference and a reward that make the teacher the posterior, such as $$R_T$$ above, and write

$$
V(h)=\beta\log\mathbb E_{y\sim\pi_0}\big[e^{R(y)/\beta}\mid h\big]
$$

for the soft value of a prefix, where the expectation is over responses that begin with $$h$$. The value of a complete response is its reward. Writing $$hv$$ for the prefix $$h$$ extended by a token $$v$$, the posterior's next-token distribution is

$$
\pi_T(v\mid h)=\pi_0(v\mid h)\,e^{(V(hv)-V(h))/\beta},
$$

so at each token of a response

$$
\beta\log\frac{\pi_T(y_t\mid h_t)}{\pi_0(y_t\mid h_t)}=V(h_{t+1})-V(h_t).
$$

Scaled by $$\beta$$, the teacher's log ratio to the reference at one token is a soft advantage. This is the sum over continuations from earlier, in RL terms. An RL algorithm has to estimate $$V$$ from sampled returns. A teacher reports the difference at every token of every prefix the student visits.

Minimizing $$K_\theta(h)$$ is then a one-step problem: maximize this advantage at $$h$$ under a KL penalty to the reference. Its solution is the teacher's next-token distribution, so both updates are zero when the student equals the teacher. They differ on the way there, by the upper triangle of Figure 2.

## References

- David M. Blei, Alp Kucukelbir and Jon D. McAuliffe, [Variational Inference: A Review for Statisticians](https://arxiv.org/abs/1601.00670), 2017.
- Rajesh Ranganath, Sean Gerrish and David M. Blei, [Black Box Variational Inference](https://arxiv.org/abs/1401.0118), 2014.
- Sergey Levine, [Reinforcement Learning and Control as Probabilistic Inference: Tutorial and Review](https://arxiv.org/abs/1805.00909), 2018.
- Kevin Lu and collaborators at Thinking Machines, [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/), 2025.
- Wenkai Yang et al., [Learning beyond Teacher: Generalized On-Policy Distillation with Reward Extrapolation](https://arxiv.org/abs/2602.12125), 2026.
- Hubert Strauss, Liam Fowl and Noam Razin, [Which Tokens, in What Order, and How Fast? A Theoretical Analysis of On-Policy Distillation Objectives](https://arxiv.org/abs/2611.23397), 2026.
