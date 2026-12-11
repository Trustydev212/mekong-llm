# The story of Mê: from 10M to 91M parameters

This is how Mekong's model, **Mê**, was built: what we tried, what moved the numbers, what did
not, and how we decided. Every number up to the 91M long run comes from a result file in this
repository; links point to the details. The December 2026 sections are copied from experiment
records that are not published here yet. Failures are included on purpose, because they shaped
the model as much as the wins did.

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

## December 2026: from "fewer invented facts" to "where does it actually fail?"

Two days, 10 and 11 December, went into the chat model. They are told in detail because most of
what was tried did not pass, and the order in which things were tried cost time. Read this part
as a map of the road, potholes included.

Three words used below:
- **SFT** (supervised fine-tuning): training the pretrained model on example questions and
  answers so that it behaves like an assistant.
- **Follow-up coverage**: on the second and third turn of a conversation about a passage, how
  much of the reference answer's content the model's answer contains, in %.
- **Abstain**: the model says it has no reliable information. *False abstain* is abstaining when
  the passage does hold the answer.

The records of these experiments (the plan written before each run, and the result note) are not
in this repository yet. The numbers below are copied from them. Almost everything ran on the
home GPU at no rental cost. The exception is the teacher model that wrote the conversation data
for v3: it ran on a rented A100 inside a budget of 50 Colab compute units (CU), with a guard that
stops the machine at 40.

![The experiments of 10 and 11 December with their outcomes](images/history-dec-timeline.png)

### Multi-turn fine-tuning: v3 and v3.1

The deployed model, **v2**, sees one message at a time. Real users write follow-ups ("And
Vietnam?") that only make sense after the previous turn, and v2 answered them as new questions.
**v3** was trained on three-turn and longer conversations and is served with the earlier turns in
its prompt. Its gates were written before the teacher data existed. Three seeds, mean reported:

| Measure (%, held-out) | Gate | v2 | v3 | v3.1 |
|---|---|---|---|---|
| Follow-up coverage | ≥ 58.5 (v2 + 10) | 48.5 | 46.3, **fail** | 50.4, **fail** |
| Invented numbers | ≤ v2 | 28.1 | 11.2, pass | 15.7, pass |
| Invented names | ≤ v2 | 6.9 | 3.1, pass | 6.6, pass |
| Abstains when the answer is absent | ≥ 50 | 4 | 85.3, pass | 72.0, pass |
| False abstain | ≤ 10 | 0 | 19.5, **fail** | 6.1, pass |
| Says who made it (a personal project) | ≥ 80 | 0 | 68.2, **fail** | 65.1, **fail** |
| Calls the project a team (count per seed) | 0 in every seed | 24 | 0 / 2 / 0, **fail** | 1 / 0 / 1, **fail** |
| Recalls a detail from turn 1 | ≥ 60 | 1.2 | 59.9, **fail** by 0.1 | 62.2, pass |
| Repeated openings | ≤ v2 | 10.3 | 3.8, pass | 4.7, pass |
| Talks about buttons that no longer exist | ≤ 1 | 29.6 | 0, pass | 0, pass |

![v2, v3 and v3.1 against the gates](images/history-dec-sft-gates.png)

Other gates, in short:
- No regression on the older single-turn sets: passed for both.
- Form of address: v3 failed the gate as written (73.6 against ≥ 95). The measure counted every
  short factual answer without "mình"/"bạn" as a failure, and the teacher's own answers scored
  only 56.8 on it. Before any v3.1 answer existed it was replaced by "never says 'tôi'" (≥ 98);
  v3.1 scored 100. The old measure is still reported (70.5).
- A check of 40 questions on sensitive Vietnamese topics failed for v3 (and for v2), mostly
  through the Wikipedia article that the lookup retrieved. A layer of fixed, reviewed answers
  was added in serving. With it, v3.1 passed: of 120 answers, 70 came from the fixed layer, 50
  from the model, none flagged.

**Neither version was deployed.** The rule was "all gates or nothing", and v2 stays live.

What v3.1 was for. v3 abstained too often, and its training data explained why: 24.6% of the
follow-up answers in the data were the same fixed abstain sentence, the easiest thing to copy.
v3.1 kept half of those rows, repeated the 63 "who made you" rows four times, and dropped 18 rows
that call the project a team or use the wrong pronoun. It was trained next to a re-run of the
v3 recipe on the same machine, so the comparison is clean:

- **False abstain is a data effect.** 16.5 → 6.1 from halving the abstain rows.
- **Coverage is not.** It moved by +2.9 (47.5 → 50.4) and invented numbers doubled (8.0 → 15.7).
  The model now answers more often, but the extra answers are weak. Abstaining had been hiding
  weak answers, not causing low coverage.
- **Repeating a tiny set did not teach identity.** "Who made you" went down (72.7 → 65.1). With
  22 test questions, one answer is worth 4.5 points, so this measure is also too coarse.

Between v3 and v3.1 a diagnosis without training asked whether the model fails to *find* the
right sentence or fails to *use* it. A dumb rule (copy the passage sentence that shares the most
words with the question) scores 65.9 coverage, far above the model. So we handed the model only
the right sentence. Coverage fell to 31.1 (from 46.3), and false abstain rose to 42.9%. Handing
it the two most similar sentences gave 34.7. A shorter passage made the model abstain more, not
answer better. Sentence selection in serving was dropped as a fix. Grounded decoding (only copy
numbers and names that are in the source) cut invented numbers from 11.2 to 3.5 but did not
raise coverage (−1.1).

### Attention limited to the current document (10M): null

Pretraining reads windows of text in which unrelated documents follow each other. Published work
on larger models found that stopping attention at document borders helps reading comprehension.
Tested at 10M with 5 paired seeds:

- Needed: +1.5 points on two discourse tests. Measured: **+0.39**, 4 of 5 pairs positive. Failed.
- Validation bpb got slightly worse (+0.0053, inside the allowed 0.009).
- The speed cost could not be judged: other jobs shared the GPU during training.

By the ladder rule it was not taken to 91M. The plan itself notes that a null at 10M with a
512-token context is weak evidence about 91M.

### Three rounds of hand-written serving rules

Reading one day of live chats showed two problems that are not about the model's weights. Of 118
user questions, about 34 were answered from an example passage left over in the old interface,
and 18 of 38 Wikipedia lookups fetched the wrong article (a greeting with a typo fetched a
politician). Rules were written for both, with labels made before any code change.

| Round | What changed | What it fixed | What it broke or missed |
|---|---|---|---|
| 1 | Accept an article only if the question names most of its title; set a passage aside if the question shares no word with it | Live lookups right: 28 → 37 of 42 | Turned away 23 right articles on a 300-question set (230 → 207); dropped only 12 of 23 stale passages. **Failed** |
| 2 | Apply the title rule only to questions with fewer than 3 search words; require half the question's words in the passage | The 300-question set back to 230; stale passages dropped: 20 of 23 | Threw away the passage for "list the steps *in the passage*" (kept 26 of 28). **Failed** |
| 3 | Always keep the passage when the question refers to it | All criteria on the old labels: 37 of 42, 230, 28 of 28, 20 of 23 | Three stale passages still kept. **Passed**, weakly |

Round 3 is not deployed either. Its labels had been read through three rounds, so passing them
proves little; the deciding test uses fresh chats labelled before the code runs on them.

The lesson is larger than the result. Every round fixed the cases we had just read and broke
something we had not thought of. Such rules are **training wheels**: they keep a weak reader
upright on known ground by choosing *which* text it sees. They do not make it read better, and
the error map below shows that reading is where most answers are lost.

### The size ladder: 10M against 91M, same fine-tuning

Coverage had barely moved across three fine-tuning recipes (48.5, 46.3, 50.4). Is it bound by
the pretrained base model? The v3.1 recipe was applied unchanged to the 10M model:

| Measure (%, mean of 3 seeds) | 10M | 91M |
|---|---|---|
| Follow-up coverage | 25.5 | 50.4 |
| False abstain | 29.5 | 6.1 |
| Recall of a turn-1 detail | 51.1 | 62.2 |
| Invented numbers | 14.4 | 15.7 |

A gap of **+24.9** points, against a seed spread of 1 to 3. The base matters far more than any
data fix we tried.

The confound, written down before the run: the two bases differ in more than size. The 10M model
read about 20 tokens per parameter, the 91M one about 88. The gap says "a stronger base", not
"more parameters".

### Reading the same text four times (10M): inconclusive

To separate the two, a 10M model was pretrained on 890M tokens instead of 200M, which is the same
text read about four times and the same 88 tokens per parameter as the 91M model.

![Follow-up coverage after reading once or four times](images/history-dec-read-more.png)

- Coverage: 25.5 → 28.2, **+2.7**. The rule fixed beforehand: +5 or more means a strong lever,
  +2 or less means not the lever, anything between means no decision. **No decision.**
- One seed carries the gain (+7.2, +1.1, −0.3). The spread between seeds (24.3 to 33.2) is
  larger than the effect.
- Validation bpb did improve, from about 0.985 to 0.9376. Better bpb again did not turn into
  clearly better answers.
- What it does say: at equal tokens per parameter, reading amount explains about a tenth of the
  10M to 91M gap (2.7 of 24.9). What it does not test: *new* text. This was the same text again.

Four hours of GPU for "no decision" pointed at the measuring tool, not at the model.

### A reading test that can see small effects

The follow-up set has 102 turns, 77 of them answerable. On it, three seeds of one recipe can
spread over almost 9 points, so a real effect of 2 to 3 points cannot be told from luck. Two
experiments in a row had come down to differences of that size.

The replacement is a reading test built from public question sets the model never trains on:
1,180 questions from XQuAD (Vietnamese), 1,000 from MLQA (Vietnamese), and 500 questions paired
with a passage from another article, which should be declined. **2,680 rows** in total. A *hit*
means the gold answer appears in the model's answer.

Its noise was measured before using it for any comparison:

| Model | Hit rate, seeds 0 / 1 / 2 (%) | Seed spread (SD) | Declines the 500 unanswerable (%) |
|---|---|---|---|
| 10M | 21.1 / 21.9 / 19.4 | about 1.3 | 45.0 / 52.4 / 52.0 |
| 91M | 40.4 / 39.3 / 40.1 | about 0.6 | 89.6 / 95.8 / 94.6 |

![Reading test hit rate per seed](images/history-dec-reading-test-seeds.png)

Sampling of questions adds about 1.2 points of error per source. With 4 seeds per arm, the
smallest difference this test can see at 10M is about 2 points. That is known now, before the
next experiment, instead of after it.

### The error map: where the 91M model fails

With 2,180 answerable questions, wrong answers can be sorted by kind:

![Wrong answers of the 91M model by kind](images/history-dec-error-kinds.png)

| Kind of wrong answer | Share of wrong answers (range over 3 seeds) |
|---|---|
| Copies words from the passage, but from the wrong place | 49–62% |
| Different wording, gold answer absent | 22–29% |
| A number or name that is not in the passage | 11–14% |
| Abstains although the passage has the answer | 4–7% |

**Invented facts, the target of several days of work, are 11–14% of the failures. Picking the
wrong part of the passage is about half or more.**

The hit rate also drops in a consistent way when the answer is harder to locate:

![Hit rate of the 91M model by condition](images/history-dec-hit-by-condition.png)

- Question worded like the answer sentence (60% or more of its words found there): 45–46% hit.
  Worded differently (under 30%): 28–29%.
- Answer in the first third of the passage: 44–46%. In the last third: 34–36%.
- Passage under 600 characters: 43–45%. Over 1,200: 30–36%.
- Short gold answers (1–2 words) are hit at 47–48%, long ones (6 or more words) at 25–27%; the
  scoring rule itself is harder on long answers.

The 10M model shows the same shape at about half the level. These conditions overlap and have
not been separated yet.

Two hypotheses about the fine-tuning data were then checked on the data itself, in minutes, with
no training:

- *"The training questions are the easy kind: similar wording, answer near the top, short
  passages."* **Rejected.** Of 7,394 single-turn rows, 46% have passages over 1,200 characters,
  60% have low-overlap questions, and the answer sentence sits in the first / middle / last
  third in 40 / 35 / 25% of rows.
- A different skew turned up instead. 63% of those rows ask to summarise, list or explain; only
  10% ask who, when, how many or where. Reference answers of 15 words or fewer are 5% of rows
  (the median is 60 words). The model is tested on pinpoint questions it has rarely practised.
  Whether adding such questions lifts the hit rate is the next hypothesis. It is not tested yet.

### Data inventory: how much unread text is there?

Before asking whether new text helps, we counted what exists.

- FineWeb2-HQ, Vietnamese: **4,003,956 documents, 13.17B characters** in total.
- The 91M run had already used **7.2B characters** of it, a little over half.
- The rest comes to about **1.6B new tokens** of the same quality tier and licence.
- The Wikipedia copy used so far, also for the lookup, is from 2023-11-01. The Vietnamese
  Wikipedia, Wikisource and Wikibooks dumps dated 2026-12-01 were downloaded and their checksums
  verified; they are not yet converted to plain text.

### Running now: new text against re-reading (10M)

Retraining the 91M model on old plus new text would cost about 80–90 CU. So the question goes to
10M first, on the home GPU: at an equal budget of 428M tokens, is it better to read 214M tokens
twice, or those 214M plus 214M new ones once? Four seeds per arm, scored on the new reading
test. The rule is fixed: a gain of at least 2.0 points that is also at least twice its standard
error means new text helps and the 91M retrain is proposed with its cost; 1.0 point or less
means it is not the lever at this budget.

**This experiment is still running. There is no result to report.**

One more idea is on hold: pretraining text rewritten by a larger teacher model. It was paused
before any text was generated (about 1–2 CU spent on setup), to rank the measured problems first.

## Mistakes and detours (so you can skip them)

Each of these cost hours, days or compute. None needed special knowledge to avoid.

1. **Two GPU jobs at once on a 12 GB card.** Memory spilled over into system RAM and training
   slowed by a factor of hundreds: a v3.1 training run did 300 of 4,140 steps in 4 hours and
   was restarted from scratch, and the document-mask experiment could not
   judge its speed cost because other jobs shared the card. *Rule: one GPU job at a time.*
2. **Fixing before measuring.** Most of two days went into hand-written serving rules and into
   fixes against invented facts before anyone had measured where the model fails. The error map
   later showed invented facts are 11–14% of wrong answers and copying from the wrong place is
   49–62%. *Rule: build the error map first, then choose what to fix.*
3. **An evaluation set too small for the question.** About 100 rows and 3 seeds: the read-4×
   run ended "inconclusive" after four hours, a gate was missed by 0.1 point, and one measure
   moved 4.5 points per answer. *Rule: size the test and measure its seed noise before running
   experiments on it.*
4. **Acting on a hypothesis that cheap evidence could have tested.** "Over-abstaining causes low
   coverage" was the working explanation behind a training round (v3.1). False abstain fell as
   intended; coverage moved +2.9, so the explanation was wrong. A later hypothesis ("the
   fine-tuning questions are the easy kind") was checked on the data in minutes and rejected
   without training anything. *Rule: look for the cheap check first.*
5. **Reaching for a bigger model.** Scaling to 300M was proposed before the 91M model was
   understood; the owner rejected it. *Rule: understand and fix at a fixed size first.*
6. **Planning on an unverified estimate.** The share of the web corpus already used was first
   estimated at about 1/9. File metadata showed it was a little over half (7.2B of 13.17B
   characters). *Rule: check the files before planning around a number.*
7. **A commit with a failing test.** The test command was piped into `tail` before `&&`, so the
   shell saw `tail` succeed and the commit went through. *Rule: never pipe test output into
   another command in front of `&&`.*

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
- Find out where the model fails before you fix anything. We spent most of two days on the failure we
  feared (invented facts) and found later that it was the smaller one.
- Size the test before the experiment. A test that cannot see 2 points will answer
  "inconclusive", and you will have paid for the run anyway.

## Sources in this repository

- [Stage 0 result](results/stage-0.md), [data](results/data-stage-0.md),
  [tokenizer](results/tokenizer-stage-0.md)
- [Stage 1 results](results/stage-1.md): ablations, data experiments, size curve, benchmarks
- [Transfer check at 91M](../plans/261208-2040-stage-1-100m/phase-07-anneal-scale-transfer.md)
- [Long run and the Qwen claim](../plans/261208-2040-stage-1-100m/phase-09-91m-beats-qwen.md)
- [Papers the ideas came from](references.md)
- December 2026 experiments: summarised above from records kept outside this repository;
  chart numbers are in [make_december_charts.py](images/make_december_charts.py)
