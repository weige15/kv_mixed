# Stage A：Long-Context Headroom Check — PLAN

寫於 2026-12-15，早於本目錄任何 GPU 工作與任何品質數字。分支 `long-context-headroom`（由 `single-pass-check` 7e88a1e
建立）。**全部是探索性結果。** 不修改任何舊目錄、Gate、判定、`src/`、量化器或 Layer-local D。不讀取
`independent_confirmation/work/confirm.pt` 與其 manifest。只做 Stage A。

## 1. 問題
Context 從約 4K 增到 16K 後，Uniform 2-bit 是否出現明顯品質損失、Layer-local D 能否在相同 bytes 下恢復它並勝過
Static HeadKV。不預設長 context 對 Dynamic 有利。

## 2. 固定設定
Llama-3.1-8B-Instruct、Bfull 權重、Random Hadamard（seeds 4242、777）、Lloyd-Max、Single-Pass（文章全精度 prefill →
問題全精度 forward → 第 1 個回答 token 用精確 logits，各組共用；之後用各自 cache decode）、BOS 精確、問題與生成 token
4 bit、`B = round(0.05·(Na+Lmax)) − Lmax`、greedy、MAX_NEW 24、EOS／換行停止、EM／F1（第一個標準答案）。

| ID | CSV 名稱 | 文章 KV | 實作（直接 import） |
|---|---|---|---|
| A Exact | `exact` | 全精度（問題／生成也全精度） | |
| B Uniform 2-bit | `u2` | 2 bit | `engine.quant` |
| C Uniform 4-bit | `u4` | 4 bit | `engine.quant` |
| D Static HeadKV Fisher | `static` | 2/4 | `sslib.mask("headkv:fisher")` + `dynamic_refinement/work/tables.pt` fold "all" |
| E Layer-local D | `local` | 2/4 | `drlib.head_attention` → `ealib.chunk_scores` → `ealib.layer_local_mask` |

Static：敏感度表是 4K 校準文章上「每 token、每相對位置桶」的值，規則對任意長度有定義，**不重新校準**。但桶大小隨 Na
改變，整個 head 的排名會跟著變（CPU 檢查：Na=3,800 與 16,000 選到的 slot 有 20–21 個相同，各選 23／25 個）。表沒有在
16K 上校準，這可能讓 16K 的 Static 弱於它能做到的最好水準（偏向 Dynamic），列為限制。

Static 與 Layer-local 的 per-request KV bytes 相同：兩者 4-bit cell 名額 `B·512`，Layer-local 扣掉抵 64 份遮罩 metadata
的 cell（沿用 Stage 1 規則，程式內 assert）。

## 3. 資料（`lcbuild.py`，已完成、CPU；`results/data_check.json`、`data_manifest.csv`）
**controlled long-context retrieval experiment**（人工拼接）。
- 文章：`early_attention/dev128.json` 的前 64 篇（事前固定的隨機順序）；N=32 時取前 32 篇。這批資料在 Stage 1 用來篩選
  過 Layer-local，**不是獨立樣本**。
- 4K：原文章（Na 3,623–3,937）。16K：同樣的問題、答案、答案段落與原有其他段落，加入平均 77 個無關段落，
  Na 16,005–16,459。
- Distractor 來源：其餘 384 篇探索測試文章的段落（不含校準 title、不含封存資料）。排除：與兩個答案段落同 title 者、
  含任一標準答案（四題全部）字串者。同一篇內不重複段落。
- 答案段落位置：依事前排定的四分位組合插入，32 篇與 64 篇的答案在四個四分位都各占 1/4（實際值記於 manifest）。
  其他段落（含原有的）隨機排列。seed = 20261215 + 文章編號。
- 重建的舊測試集與 `work/test.pt` 逐位元相同；答案 token 與答案段落 token 與 4K 相同（只有 "Document i:" 編號不同）。
- 原 4K 文章裡本來就有 5 題的答案字串出現在非證據段落，兩個長度皆同，未處理。
- **限制**：增加 distractor 與增加長度同時發生，任務難度與 context 長度的效果分不開；段落相對位置與原始順序也改變。

## 4. 執行
- **16K：batch 1、不 padding（與 4K 的 batch 6 不同，偏離）。** batch 6 的 16K cache 需約 12.6 GiB，加模型超過 24 GiB。
  所有組一致用 batch 1。完整 KV 存在 CPU RAM，逐組搬到 GPU。
- **4K 主要結果重用 Stage 1.5**（`single_pass_check/work/run`，batch 6）。
- **4K 配對敏感度分析**：同樣的 N 篇用本次程式（batch 1）重跑五組，排在 16K 之後。只用來檢查「4K vs 16K」的比較是否
  受 batch 大小影響；不改主要數字與判定（判定只看 16K）。兩者都回報。
- Pilot：前 4 篇（1 張卡），只檢查正確性、速度、記憶體，**不印任何品質數字**。通過後這 4 篇照算。
- N：`N=64` 若 `64·(sec16+sec4)/GPU 數 + 90 s ≤ 0.8 × 剩餘時間`，否則 32。只由速度決定。
- GPU：最多 4 張、連續 60 秒零程序才用；出現他人程序即退出；只停自己啟動的程序。
- Wall-clock 上限 **45 分鐘**（自第一個 GPU 程序起，含 pilot 與空檔）。到時停止，分析依順序完成的文章前綴，不加預算。
- 逐篇存檔、可續跑。

## 5. Pilot 檢查（任一失敗即停止）
1. 16K：由原始投影輸出重建的全精度問題 K/V 與 HF cache 一致（相對差 < 1e-2）。
2. 16K：全精度 arm（CPU 搬回的文章 cache＋問題 K/V）生成與直接用 HF cache 生成相同。
3. 4K 重現（本次程式 batch 1 對 Stage 1.5 存檔）：逐層 chunk 分數逐位元相同；各組 4-bit cell 數相同；Exact 預測 100%
   相同；量化組預測一致 ≥ 90%（batch 大小不同，不要求逐位元）。
4. 每題 cell 數 assert；Peak GPU 記憶體在 24 GiB 內。

## 6. 指標
每長度、方法、seed：EM、F1、KL（teacher = 同長度的 Exact，gold prefix，**排除第 1 位置**）、與 Exact 預測一致率、
Exact 答對者的保留率、Exact 對→量化錯與錯→對占全部題目的比例、平均生成 token。
KV：code、scale、metadata（其中 index）、BOS、padding、總 bytes（`export.kv_bytes` 公式）、每 KV 元素有效 bits、
相對 4-bit 節省、相對 2-bit 多出。分開列理論儲存量、理論 KV 峰值（逐層串流壓縮：31 層壓縮＋1 層全精度）、
fake-quant 實際 GPU 記憶體。**不宣稱任何推論加速。**
Attention（由存下的逐層 chunk 分數在 CPU 算，不存 attention matrix）：集中度、4-bit chunk 配置、答案覆蓋率、
跨層與跨問題的配置重疊、答案相對位置。

## 7. 比較與統計
每個長度：u2−u4、u2−exact、static−u2、local−u2、local−static、local−u4、local−exact。EM、F1、KL 絕對差與相對變化，
seed 4242、777、平均分列。以**原始文章**為單位的 paired bootstrap 10,000 次、95% CI（`default_rng(0)`），同篇的題目、
seeds、兩個長度一起保留。另算 `(16K local−static) − (4K local−static)` 與 `(16K local−u2) − (4K local−u2)`。
只有兩個 rotation seed，CI 不含跨 seed 不確定性。不做多重比較校正。
**問題 B（headroom 是否增加）**：上述差中差的 CI 下界 > 0 記「增加」，上界 < 0 記「減少」，否則「無法判定」。
**Recovery** = (local − u2)/(u4 − u2)，EM、F1 分開；`u4 − u2` 點估計 < 1 或 CI 下界 ≤ 0 時標「不適合解讀」
（判定規則中仍只在 `u4 − u2 ≥ 3` 時使用）。
問題 H（只作描述）：分 seed、答案四分位、attention 集中度中位數兩側、逐題勝負、去掉影響最大的一篇。

## 8. 事前判定（只看 16K、兩 seed 平均；探索性篩選，不是驗收）
對 m ∈ {EM, F1} 分別檢查，同一條恢復鏈只用同一個 m：
- C1(m) 有損失：`u4 − u2 ≥ 3` 分。
- C2(m) 有恢復：Recovery ≥ 50%。
- C3(m) 勝過 Static：`local − static ≥ 1.5`。
- C6(m) seed 一致：兩個 seed 的 `local − u2`、`local − static` 都 > 0。
- C4 接近 4-bit：`local − u4` 的 EM **與** F1 點估計都 ≥ −1。
- C5 容量：local 的 KV bytes 相對 u4 節省 ≥ 40%。

先查 STOP，任一成立即 STOP：
- **S1（2-bit 已足夠）**：EM、F1 都是 `u4 − u2` 點估計 < 3 且 CI 上界 < 3。
- **S2（Static 已足夠）**：EM、F1 都是 `static − u4 ≥ −1` 且 `local − static` CI 上界 < 1.5。
- **S3（Local 恢復不了）**：至少一個 m 成立 C1，且每個成立 C1 的 m，`(local − u2) − 0.5·(u4 − u2)` 的 CI 上界 < 0。

**GO**：存在某個 m 使 C1、C2、C3、C6 全成立，且該 m 的 `u4 − u2`、`local − u2`、`local − static` 的 CI 下界都 > 0；
另外 C4、C5 成立，且另一指標沒有明顯矛盾（`local − u2` 與 `local − static` 都 > −1）。

其餘 **INCONCLUSIVE**（含點估計有潛力但 CI 過寬）。小樣本不顯著本身不導致 STOP。KL、一致率、保留率只作輔助，
不能單靠 KL 判 GO。
