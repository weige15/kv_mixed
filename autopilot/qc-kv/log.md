# Log
- 2026-12-14 16:30 start.  Past experiment found and checked against its files.  Harness sanity on calib article 0: hand-built
  cache vs full forward KL 0.003 (bf16 rounding of rotated keys; HF's own cache gives the same), identical masks -> identical
  outputs, first answer token affected by quantisation.
- Evaluator self-test failed twice on wrongly constructed synthetic cases (noise level too high / too low for the expected
  verdict).  Fixed the test cases; the gate rule itself did not change.  A lock.txt written while the self-test still failed
  was overwritten.  No result existed at that time.
- 16:5x calib, first launch: CUDA OOM in worker.evaluate (a second cache copy was held during generation).  Own run stopped;
  cache is now rebuilt per pass, batch 8 -> 6.  No result file had been written.
- calib done (64 articles).  Exact KV EM 46.9, U4 46.1, U2 40.2, D:back 44.9 (i.e. A - D about 1 point: Gate A looks out of
  reach on the primary timing).  Nothing about data, prompt, thresholds or evaluator is changed because of this.
- Decided now, before any test result: the secondary re-prefill timing runs on all 512 test articles (was: 128 "subset"),
  so that it has the same power as the primary.  Sweep stays at 128.
- 17:3x calib_layer shard 0: another user's job (13.5 GiB) appeared on GPU 0 while my weights were loading; my shard OOMed and
  exited.  Workers now create a CUDA context at start and re-check, so a claimed card does not look idle during loading.
- 17:59 configuration frozen from calibration only: D=back, F=text-all-chunk, I=even layers, S=SR (EM tie with D:back, F1
  0.6659 vs 0.6641).  sha256 of work/config.json appended to lock.txt before the first test article.  Calibration (not test):
  F-S = +2.4, H - D = -2.0 [corrected, see CORRECTION below; first written as +1.6 using H:split].  Method count: one experiment design; the alternatives are the pre-listed candidates.
- 17:55 test run started on GPUs 0-3 via launcher.py (lock-file claims, resumable).
- CORRECTION (raised by the user during the test run): the calibration H - D was first reported with H:split.  By spec
  decision 4, H fills the rest of its budget with the D rule = back.  Official version: H:back, on calibration and test.
  Calibration, same run, 64 articles / 256 questions (all four variants kept for later analysis, raw values in
  results/calib_H_variants.csv):

  | variant | EM % | correct | F1 % | gold top-1 % | KL |
  |---|---|---|---|---|---|
  | H:front | 42.97 | 110 | 65.59 | 80.75 | 0.0493 |
  | H:back (official) | 42.97 | 110 | 68.18 | 82.85 | 0.0651 |
  | H:split | 46.48 | 119 | 69.12 | 82.16 | 0.0397 |
  | H:even | 45.31 | 116 | 69.75 | 82.69 | 0.0650 |

  Official calibration H - D = -1.95 [-7.0, +3.1].  H:split - H:back = +3.52 [-0.4, +7.4].
- User decision: keep H:back and the locked spec and gates, no rerun.  In the results H is named "Gold Evidence Heuristic"
  and is not treated as an upper bound of the best precision allocation.
- Not hashed in lock.txt: worker.py, masks.py, engine.py (modification times only as evidence).
- 19:00 user instruction: keep the budget sweep and finish it first; stop the re-prefill stage if it is not near completion.
  Re-prefill stopped at 57/512 articles (contiguous 0-56, claim order, not selected by result).  It will be reported as a
  partial, descriptive secondary result.  Gates A-D unchanged.  Sweep started.  No further new experiments.
- 19:11 sweep complete (128 articles).  RESULT.md and report.md written.  Hashes in lock.txt verified after the export.
