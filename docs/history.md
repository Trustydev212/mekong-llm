# The story of Mê: from 10M to 91M parameters

This is how Mekong's model, **Mê**, was built: what we tried, what moved the numbers, what did
not, and how we decided. Every number below comes from a result file in this repository; links
point to the details. Failures are included on purpose, because they shaped the model as much as
the wins did.

## The one number we chased: bits per byte

During pretraining, the score we watched was **validation bits per byte (bpb)**. It answers one
question: on Vietnamese text the model has never seen, how many bits does it need, on average, to
predict each byte? Lower means the model has learned more about the language.

Why bpb and not "loss":
- It does not depend on the tokenizer, so a change of vocabulary cannot fake a gain.
- It is cheap enough to measure on every run, even at 10M parameters.

bpb is not intelligence. A model can get better at predicting web text and worse at reasoning.
So every bpb claim was also checked with benchmarks, grammar tests and by reading samples.

## How we worked

These rules were written down before the first experiment and kept to the end:

1. **Write the prediction before the run.** Each experiment has a pre-registered hypothesis, a
   predicted number and a pass bar. A result that misses the bar is reported as a failure, even
   when it looks good another way.
2. **Measure the noise first.** The same model is trained with 3 seeds. The spread between seeds
   is the *noise floor*. A change smaller than the floor is not a result, however tempting.
3. **Compare against our own baseline**, trained on the same data with the same compute. Beating
   a famous model that used 10,000× more compute says little about our recipe.
4. **Small first, then scale what works.** A method is tried at 10M, where a run costs 15 minutes
   on a home GPU. Only methods that beat the noise floor there are tested at 91M.
5. **Convert gains into compute.** A gain of −0.01 bpb means little on its own. We convert it into
   "how much more compute the baseline would need to match this". That makes tricks comparable.

## Stage 0: 10M, the foundations

Before any model, two things had to be right: the text and the tokenizer.

**Data** ([report](results/data-stage-0.md)): FineWeb2-HQ (Vietnamese web) and Vietnamese
Wikipedia, cleaned by our own pipeline. Reading the rejected samples by hand changed the rules:
- About 92% of Vietnamese Wikipedia articles are bot-made stubs ("X là một loài…"). They are
  short, so dropping them removed only a quarter of Wikipedia's text.
- Some web pages still used the old VNI encoding, so we added a rule just for that.

**Tokenizer** ([report](results/tokenizer-stage-0.md)): a byte-level BPE trained from scratch on
Vietnamese. With only 8,192 tokens it covers 96% of syllables as a single token. It compresses
Vietnamese better than GPT-4o's 200k multilingual vocabulary (4.73 vs 4.37 bytes per token).

**First model** ([result](results/stage-0.md)): 10M parameters, 200M tokens, about 15 minutes on
an RTX 4070 SUPER.

| Model | Val bpb |
|---|---|
| Unigram counts | 2.200 |
| Bigram counts | 1.488 |
| **Mekong 10M (3 seeds)** | **1.0057 ± 0.0043** |

The model wrote fluent Vietnamese but got facts wrong ("Hà Nội là một trong những tỉnh…").
That was expected at this size, and the gate of stage 0 (beat the bigram, write readable text)
was passed.

## Stage 1: what makes the curve go down?

Stage 1 moved to a larger, cleaner corpus and a new validation set. **Its numbers are not
comparable with stage 0's.** From here on, every Δ is measured against the stage-1 10M baseline.

### Round 1: eight architecture and optimizer ideas at 10M

Each idea came from a recent paper and was trained with 3 seeds. We wrote down the expected gain
for each one first ([predictions](../plans/261208-2040-stage-1-100m/predictions-before-results.md)).
The noise floor was 0.009 bpb.

| Idea | Predicted Δ | Measured Δ | As compute | Verdict |
|---|---|---|---|---|
| NorMuon optimizer | −0.017 | **−0.0133** | 1.24× | beats floor |
| Attention output gate | −0.005 | **−0.0119** | 1.22× | beats floor, under-predicted |
| Muon optimizer | −0.015 | −0.0096 | 1.17× | just beats floor |
| N-gram memory (hash buckets) | −0.020 | −0.0070 | 1.12× | inside floor, over-predicted |
| ReLU² MLP | +0.003 | −0.0051 | 1.09× | inside floor |
| Canon layers | −0.010 | −0.0044 | 1.07× | inside floor |
| Value residual | −0.007 | −0.0041 | 1.07× | inside floor |
| QK-norm | 0.000 | −0.0036 | 1.06× | inside floor |

![Prediction vs result for each idea](images/history-predicted-vs-measured.svg)

What we learned:
- **Only two ideas passed: NorMuon and the attention output gate.** Six other published tricks
  were real but too small to tell from noise at this size.
- **Our predictions were off by 0.006 bpb on average.** The biggest misses taught the most. We
  expected n-gram memory to be the big win; it was small. We expected the gate to be noise; it was
  the second best.
- **The noise floor limits what can be seen.** With 3 seeds at 10M, the smallest gain we can
  detect is worth about 1.16× compute. Many published tricks are worth 1.05–1.2×, so most are
  invisible here. That is a limit of the setup, not proof that the tricks do nothing.

### Round 2: data ideas that did not work

Better data is usually the biggest lever, so we tested two ideas we expected to help.

**Keep only "educational" text** (like FineWeb-Edu). A judge model scored documents and we
trained on the top-scored 400M tokens.
- Result: **+0.074 bpb, much worse.** Even the Wikipedia score got worse.
- Reading the kept documents explained why. The filter did not pick encyclopedic text; it picked
  an explainer genre: health advice and SEO articles ("Bài viết này sẽ giúp bạn…"). The model
  learned that voice.
- A grammar test that does not depend on genre (minimal pairs) also got worse. So this was not
  only a shift in style: the model got worse at basic Vietnamese.
- In compute terms, the filter threw away two thirds of the training compute.

**Add film subtitles**, to teach spoken Vietnamese.
- Result: native speech (dialect transcripts from North, Central and South) got slightly
  **worse**, and more subtitles made it worse still.
- Subtitles only helped on translated speech (TED talks, other subtitles). They teach the voice
  of dubbed film dialogue, not how Vietnamese people actually talk. We had written this risk
  down before the run; it is what happened.

**Use the "educational" data only at the end of training** (annealing), a softer version of the
filter: +0.013 bpb, still worse, though far less than hard filtering.

Decision: keep the plain cleaned corpus. Three data ideas, three failures, each one reported.

### Round 3: does size help as expected?

Before spending real compute, we trained the same recipe at three sizes, about 20 tokens per
parameter each:

| Size | Val bpb |
|---|---|
| 10M | 0.987 |
| 30M | 0.869 |
| 91M | 0.774 |

- The 91M model beat our own prediction (0.783). The fitted curve had ignored the last low
  learning-rate stretch, which dropped more than expected. Lesson: model the learning-rate
  schedule, not just the number of steps.
- **Benchmarks only woke up at 91M.** On four Vietnamese benchmarks (Belebele, HellaSwag-vi,
  INCLUDE-vi, XCOPA-vi) the 10M variants stayed close to chance and within noise of each other,
  so benchmarks could not judge 10M experiments. Only the 91M model was clearly above chance,
  3 to 5 standard errors on each.
- The 91M model gained most on word order and noun classifiers in the grammar test: the edits
  that need context, not spelling.

## Stage 2: the 91M long run

### The transfer check: do the two winners still win at 91M?

Many tricks shrink as models grow. So before the long run, the two winners were combined and
tested at 91M against a 91M baseline, 2 seeds each, 300M tokens.

| Arm | Seed 0 | Seed 1 | Mean |
|---|---|---|---|
| Baseline | 0.8694 | 0.8703 | 0.8698 |
| Gate + NorMuon | 0.8348 | 0.8350 | **0.8349** |

- Δ = **−0.035 bpb**, almost three times the pass bar (−0.0126), with a seed spread of 0.001.
- In compute terms: **2.1–2.3×** at 91M, against 1.24× at 10M. Here the gain *grew* with size.
- The cost: NorMuon processes 24% fewer tokens per second, so the real wall-clock gain is about
  1.7×.

The long-run recipe had been fixed by a rule before this result: use gate + NorMuon if the check
passed, otherwise plain AdamW. It passed.

Every idea so far, on one scale: how much extra compute the baseline would need to match it.

![Every idea as a compute multiplier](images/history-ideas-as-compute.svg)

### The long run

91M parameters, 8 billion tokens (about 88 tokens per parameter, roughly 4 passes over 1.95B
unique tokens), on a rented A100. The virtual machine was reclaimed twice during the night; the
run resumed from a checkpoint saved every 30 minutes.

| Step | Tokens seen | Val bpb |
|---|---|---|
| 10,000 | 0.66B | 0.833 |
| 30,000 | 2.0B | 0.793 |
| 60,000 | 3.9B | 0.765 |
| **122,070** | **8.0B** | **0.718** |

![Validation bits per byte vs training compute](images/history-bpb-vs-compute.svg)

- Prediction: 0.73 (range 0.71–0.75). Result: 0.718, inside the range.
- The curve was still falling at the end. 91M is not saturated on this data.

### The headline that failed

We had pre-registered a bold claim: the 91M model beats Qwen2.5-0.5B on at least 3 of the 4
Vietnamese benchmarks. It won 2 of 4 (INCLUDE, XCOPA) and lost clearly on reading comprehension
(Belebele). **Recorded as a failure**, even though its average score was higher.

The fairer reading:
- Against the model of its own size class (gpt2-vietnamese, 124M), Mê leads by about 2 points
  on the average, beyond noise.
- Qwen used about 12,000× more training compute. Beating it would not prove our recipe is
  better, and losing on reading comprehension shows the real weak spot of a small model trained
  on little data.

## Is 0.718 the limit?

No. The curve was still falling when the run ended. What changed is the price of each further
step. Three things make the next drop in bpb more expensive at a fixed 91M, and each one also
points to a way past it.

**1. Data: we have read our text about four times.** The long run saw 8B tokens drawn from
1.95B unique ones. Published work finds that up to about 4 passes are nearly as good as fresh
text, and that further passes help less and less. This is a limit of the corpus we prepared, not
of Vietnamese text in the world: open Vietnamese corpora are several times larger.
*Way past it:* more unique, clean text (CPU work, no extra GPU), and text rewritten by a larger
teacher model.

**2. Measurement: small gains hide in the noise.** With 3 seeds at 10M, the smallest gain we can
see is worth about 1.16× compute, and most published tricks are worth less. Two facts say this
can be improved:
- The seed spread we actually measured (0.0037) is well under the floor we set in advance
  (0.009), so more seeds and paired runs can justify a tighter floor.
- 10M can hide gains that grow with size: gate + NorMuon was worth 1.24× at 10M and 2.1× at 91M.

*Way past it:* screen ideas at 30M as well as 10M, with more seeds.

**3. Capacity: 91M parameters can hold only so much.** A rough fit through 10M, 30M and 91M puts
the floor for an infinitely large model on this data near 0.43–0.49 bpb. At a fixed size there is
a higher floor of its own, and we do not yet know where it is for 91M.
*Way past it, without adding parameters:*
- Keep knowledge outside the weights: look it up instead of memorising it (the Wikipedia lookup
  below).
- Spend more compute per parameter, for example by running the same layers more than once.
- Learn from a larger teacher model instead of from raw text alone.

Meanwhile, we moved the main target. **Lower bpb does not mean fewer invented facts.** For a chat
model, what users feel is whether it makes things up. That became the headline target, measured
directly:

| Step | What it measures | Result |
|---|---|---|
| Grounded fine-tuning (SFT) | Answers from a given passage, judged 0–3 | 0.18 → **0.94** |
| Preference tuning (DPO) | Same judge, pass bar +0.20 | +0.03, **failed**, not deployed |
| Grounded decoding | Only copy numbers and names that are in the source | being measured |
| Wikipedia lookup for open questions | Answer from a retrieved article instead of memory | being measured |

The aim of this stage is the same one that drove the bpb work: **the most capability per
parameter and per unit of compute.** At a fixed size, the model should know when it does not
know, and say where its answer comes from.

## What we would tell someone starting the same journey

- Measure the noise before you measure anything else. Most "improvements" live inside it.
- Write your prediction down first. Being wrong in writing is how you learn what your intuition
  is worth (ours was off by 0.006 bpb on average).
- Read the data. Every filter and every surprise in this story was explained by reading samples,
  not by the metric.
- Small models are a microscope, not a toy. A 15-minute run at 10M ruled out ideas that would
  have cost days at 91M.
- Publish failures as plainly as wins. Three data ideas, the DPO step and the headline claim all
  failed, and each one changed what we did next.

## Sources in this repository

- [Stage 0 result](results/stage-0.md), [data](results/data-stage-0.md),
  [tokenizer](results/tokenizer-stage-0.md)
- [Stage 1 results](results/stage-1.md): ablations, data experiments, size curve, benchmarks
- [Transfer check at 91M](../plans/261208-2040-stage-1-100m/phase-07-anneal-scale-transfer.md)
- [Long run and the Qwen claim](../plans/261208-2040-stage-1-100m/phase-09-91m-beats-qwen.md)
- [Papers the ideas came from](references.md)
