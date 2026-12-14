# Stage 1.5：Single-Pass Prefill 可行性 — PLAN

寫於 2026-12-15，早於本目錄任何 GPU 工作。分支 `single-pass-check`（由 `early-attention-check` e317bcb 建立；
e317bcb 是本輪開始時原樣提交的 Stage 1 成果，提交前核對過 `early_attention/results/prerun_sha256.txt`）。
**全部為探索性結果。** 不修改任何舊目錄、Gate、判定或 `src/`。**不讀取** `independent_confirmation/work/confirm.pt`。
不進入 Stage 2。

## 1. 問題
若文章與問題同時到達，全精度 prefill 後才壓縮文章 KV，且直接用 prefill 的 logits 開始 decode（不重跑問題），
Static／Dynamic／Uniform 的品質差距還剩多少？主要比較是 Layer-local − Static。

## 2. 固定設定（沿用，不調參）
模型、Bfull 權重、Hadamard rotation（seeds 4242、777）、Lloyd-Max 量化器、512 篇探索資料與 prompt、
`B = round(0.05·(Na+Lmax)) − Lmax`、BOS 精確、batch 6 不足補滿、greedy decoding、MAX_NEW=24、EOS／換行停止、EM／F1。
Static = `headkv:fisher` 配 `dynamic_refinement/work/tables.pt`（fold "all"）；Dynamic D、Layer-local 直接呼叫 Stage 1 的
`eaworker.masks_of`。

| ID | CSV 名稱 | 文章 KV | 問題 KV | 生成 token KV |
|---|---|---|---|---|
| A Exact | `exact` | 全精度 | 全精度 | 全精度 |
| B Uniform 2-bit | `u2` | 2 bit | 4 bit | 4 bit |
| C Uniform 4-bit | `u4` | 4 bit | 4 bit | 4 bit |
| D Static HeadKV Fisher | `static` | 2/4 bit | 4 bit | 4 bit |
| E Dynamic D | `dynamic` | 2/4 bit | 4 bit | 4 bit |
| F Layer-local D | `local` | 2/4 bit | 4 bit | 4 bit |

D、E 的 4-bit cell 數相同（B·512）；F 沿用 Stage 1 扣掉 33–35 個 cell 抵 metadata，總 code+metadata 不多於 E。

## 3. Single-Pass 模擬
每篇、每題：
1. 全精度文章 prefill，接著全精度問題 forward（分兩次呼叫的 chunked prefill；因果模型下與一次 forward 同義，
   probe 會核對）。問題 forward 時擷取問題 token 的原始 k_proj／v_proj 輸出。
2. 第一個回答 token 的 logits 取自這次 forward；六組共用同一個 tensor。
3. Attention 與 mask 照 Stage 1（本來就是在全精度 cache 上算的），故三組 mixed 的 mask 應與 Stage 1 逐格相同。
4. 量化組：文章 KV 依 mask 做 fake quantization；問題 K/V 由步驟 1 的原始輸出量化成 4 bit 後放入 cache
   （**只改 cache，不回頭影響 hidden state 或第一個 logits**）。Exact 組沿用步驟 1 的 cache。
5. 從第 2 個回答 token 起用各自的 cache decode。不重跑問題。
6. 模擬中完整 KV 一直留在 GPU 上；**沒有任何記憶體或延遲的實測意義**。

與舊流程的定義差異（刻意，即本實驗的處理變因）：舊流程的問題 forward 使用壓縮後文章 KV，且問題 token 的 K/V 在
forward 中就量化成 4 bit；新流程兩者皆為全精度，只有存入 cache 的問題 K/V 是 4 bit。因此「新−舊」同時包含
(a) 第一個 token 全精度、(b) 問題 hidden state 與問題 K/V 由全精度狀態產生，兩者本實驗只能部分拆開。

## 4. 指標
每方法每 seed：EM、F1、KL、gold token top-1、與 Exact 預測一致率、平均生成 token 數、估算 KV bytes、平均 bits、
第一個 token 一致性。
- KL／top-1 以 gold prefix teacher forcing，teacher = Exact；第 1 個位置用共用的 prefill logits（KL 恆為 0）。
- **主要 KL 排除第 1 個位置**：每題取位置 2…n 的平均；gold 只有 1 token 的題目沒有值，該篇以其餘題目平均。
  含第 1 位置的版本一併回報。不另加 EOS 位置（維持原定義）。
- KV bytes 沿用 `export.kv_bytes` 公式加 metadata（mixed 組）。Exact 用 bf16 公式。

## 5. 舊流程對照
舊流程 EM／F1／預測／KL 取既有逐題結果（static、dynamic、local：`early_attention/work/test`；u2、u4：`work/test`
seed 4242、`explore_budget/work/xtest` seed 777；exact：`work/test` 的 teacher）。舊資料沒有逐位置 KL，所以同一個
worker 另做一次便宜的 teacher-forced pass（五個量化組，不生成）取得舊流程的逐位置 KL、top-1 與第 1 token argmax；
它的全位置 KL 同時用來核對重現 Stage 1 存檔。

## 6. 比較與統計
比較：u2−exact、u4−exact、static−u2、static−u4、dynamic−static、local−static、local−dynamic、local−u4、local−u2。
EM、F1、KL 絕對差與相對變化（`KL_p/KL_q − 1`，對 exact 無定義），seed 4242、777、平均分列。
以**文章**為重抽樣單位的配對 bootstrap 10,000 次、95% CI（`default_rng(0)`），同篇的題目與兩個 seed 一起保留。
CI 不涵蓋 rotation seed 之間的不確定性。不做多重比較校正。
長度分組（gold token 數 1／2／3–5／6–10／11+）與短答案分析只作解釋，不改主要子集。

## 7. 樣本與預算
- 樣本：Stage 1 事前抽出的 `early_attention/dev128.json`，依序處理。不用校準集。
- Pilot：前 8 篇（1 張卡），只檢查正確性與速度，**pilot 不印任何品質數字**；通過後這 8 篇照算在結果內。
- 樣本數由 pilot 速度自動決定：若 128 篇預估時間 ≤ 剩餘時間的 80% → N=128，否則 N=64（dev128 前 64 篇）。
  不擴大到 128 以上，不因品質結果改變 N。
- GPU：最多 4 張、連續 60 秒零程序才用；卡上出現他人程序即退出（exit 75）；只停自己啟動的程序。
- Wall-clock 上限 **20 分鐘**，自第一個 GPU 程序起算（含 pilot 與中間空檔）。到時停止，分析依順序完成的文章前綴。
- 以文章為單位存檔、可續跑。

## 8. 正確性檢查（pilot；任一失敗即停止，不跑主實驗）
1. 由原始輸出重建的全精度問題 K/V 與 HF cache 一致。
2. 恆等檢查：經重建路徑、全部不量化時，預測與 Exact 相同、第 2 位置起 KL ≈ 0。
3. 一次 forward（文章＋問題）與分段 forward 的第一個 token argmax 相同、log-prob 最大差 < 0.05。
4. 三組 mixed 的逐層 chunk 分數與 Stage 1 存檔相同。
5. 舊流程參考 pass 中 static／dynamic／local 的全位置 KL 與 Stage 1 存檔差 < 1e-5。
6. 因果性（沿用 `eaworker.causality`）。
7. 每題 cell 數 assert；每題每組第一個 token 相同、第 1 位置 KL = 0（全程記錄）。

## 9. 事前決策規則（探索性篩選，不是正式驗收）
差值皆為兩 seed 平均、百分點；KL 指排除第 1 位置者。先查 STOP，任一成立即 STOP；否則全部 GO 條件成立才 GO；
其餘 INCONCLUSIVE。

**STOP**
- S1：`u2 − exact` 的 EM 與 F1 95% CI 下界都 > −1（低精度幾乎沒有損失，且 CI 夠窄）。
- S2：`static − u4` 的 EM、F1 點估計都 ≥ −1（Static 已接近 4-bit），且 `local − static` 的 EM、F1 CI 上界都 < 1，
  且 `local` 對 `static` 的 KL 降低 < 20%。
- S3：`local − dynamic` 的 EM 或 F1 CI 上界 < −1，且兩個 seed 的該指標點估計都 < −1。

**GO**（全部）
- G1：`local − static` 的 EM 或 F1 ≥ +1。
- G2：另一項指標 ≥ −0.5（「沒有明顯退步」在此定義）。
- G3：KL 相對 static 降低 ≥ 20%。
- G4：G1 中 ≥ +1 的那項指標在兩個 seed 都 > 0，且兩個 seed 的 KL 都降低。
- G5：`local − dynamic` 的 EM、F1 ≥ −1。

不因未達統計顯著就判定沒有 headroom。

## 10. 修訂 A1（2026-12-15 約 06:31，主實驗前；此時沒有任何品質數字被輸出或讀過）
Pilot 第 8 節檢查 3 的 log-prob 子條件未過：一次 forward 與分段 forward 的 top-5 最大差 0.242 > 0.05
（argmax 相同；其他檢查全過）。`results/probe.json` 保留原樣（`passed: false`）。
診斷 `spdiag.py`（8 篇、32 題）→ `results/diag_prefill.json`：改用 HF 原生 cache 分段跑，差異同樣大
（top-5 最大 0.236，evaluator cache 0.242），joint‖split KL 平均 0.0012、最大 0.0056，argmax 32/32 相同。
我原先猜是 evaluator 的 RoPE 捨入所致，**猜錯了**：這是 bf16 下分段 prefill 本身的數值雜訊，0.05 是沒有依據的門檻。
處置：檢查 3 改為「argmax 相同，且差異不超過原生模型自身分段 prefill 的量級」，視為通過；teacher 與所有組共用同一條
分段路徑。其他設定、樣本、決策規則與 20 分鐘時鐘不變。
