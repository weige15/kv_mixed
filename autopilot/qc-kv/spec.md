# Spec: question-conditioned dynamic mixed-precision KV cache (headroom verification)
Written 2026-12-14, before any result of this experiment.

## Goal (question-type: a negative answer counts as done)
Q1 input dependence of KV precision; Q2 dynamic vs strongest static at equal KV capacity; Q3 does the same article need
different allocations for different questions; Q4 gap between attention and gold evidence.

## Constraints
Llama-3.1-8B-Instruct; weights = static trellis build ~/LM/headroom/builds/Bfull (unchanged); activations bf16; KV fake quant
2/4 bit (same scheme as ~/LM/headroom: randomised Hadamard, 16-bit RMS scale per token x KV head, Lloyd-Max, position 0 exact);
15% of prompt tokens at 4 bit (question included); generated tokens 4 bit; chunk 32; no selector/router training, no CUDA
kernel, no speed claims. At most 4 GPUs, only GPUs with zero compute processes (CLAUDE.md).

## Past experiment (verified from files in ~/LM/headroom/token_kv)
uniform4 88.01, ev_q (gold+question, POST HOC) 86.99, KL oracle 84.18, attention(last256) 82.60, sink+recent 80.09,
uniform2 71.55. Metric = teacher-forced gold top-1, 64 retrieval samples of 16 questions each, ~3.8K tokens; attention
variant chosen on the evaluation data. They are not Exact Match and are not comparable with the numbers of this run.

## Design decisions (self-chosen; the pasted spec did not fix them)
1. Compression timing (PRIMARY): the article is prefilled with exact KV; when the question arrives the article KV is
   compressed (per arm); question and answer are then computed on the compressed cache.  Question and generated tokens are
   4 bit in every quantised arm.  A question-conditioned choice cannot exist earlier.  The full-precision article cache lives
   until then (cost reported).  SECONDARY (sensitivity, subset): the previous run's timing, i.e. the article is re-prefilled
   with quantised KV.
2. Data: SQuAD train.  Article = distinct paragraphs up to ~3600 tokens.  4 questions per article: 2 from paragraph A, 2 from
   paragraph B (distinct answers).  Wikipedia titles are split between calibration and test; no paragraph is used twice.
   Calibration 64 articles (= the preliminary validation), test 512 articles.
3. Budget: per article, B = round(0.15 x (article tokens + Lmax)) - Lmax article tokens at 4 bit, Lmax = longest question
   block of its 4 questions.  Every mixed arm of every question of that article has exactly B article 4-bit tokens plus its
   own question block.  The total share is therefore <= 15% (within rounding).
4. Arms: A uniform4, B uniform2, C first 4 + last B-4 article tokens, D best position-only rule among {front, back, split,
   even}, E random chunks (5 seeds, averaged), F attention, G attention mask of another question of the same article,
   H evidence paragraph chunks (answer chunks first) + D rule for the rest, I static per-layer (same token-layer count:
   B x 32 article token-layers, whole layers in a fixed order, the last one partial with its last tokens).
5. F candidates (chosen on calibration only): query = {whole question block, question text only, last prompt token} x
   layers {all, upper half} x unit {token, chunk}.  All use queries from the current question only.  The previous run's best
   rule (queries = the last 256 prompt positions, token top-k) is run on the test set as a diagnostic arm "Fprev".
6. I candidates (chosen on calibration only, each run as a full configuration): greedy forward selection on KL, ranking of
   single-layer demotion KL, first layers, last layers, evenly spaced layers.
7. Selection rule for D, F, I and for the static comparator S in {C, D, I}: highest calibration EM; ties by F1, then KL.
8. G primary = donors whose evidence is in the OTHER paragraph (mean of the 2 donors).  Same-paragraph donor reported apart.
9. Answers: greedy, at most 24 new tokens, cut at the first newline or end of turn; SQuAD EM and F1.  Gold top-1 / KL are
   teacher-forced on the gold answer tokens (teacher = exact KV).

## Acceptance (fixed; EM, percentage points, test set only)
Gate A: H - D >= 5.  Gate B: F - S >= 2.  Gate C: F - G >= 2.  Gate D: H - F >= 2.
95% CI: paired bootstrap over articles (question mean per article), 10,000 resamples.
PASS: difference >= threshold AND CI lower bound > 0.  FAIL: CI upper bound < threshold.  Otherwise INCONCLUSIVE.

## Budget (self-set; none was given)
6 h wall clock, at most 4 GPUs.  Test set is run once with the locked configuration.

## Consistency check
Consistent.  The only friction: "question counts in the 15%" and "same article budget for different questions" conflict when
question lengths differ; resolved by decision 3 (shorter questions use slightly less than 15%).  Gate A needs A - D >= 5;
whether that holds is an empirical result, not a contradiction.  Goal is verification on own setup, so prior literature does
not stop it (novelty was not checked).
