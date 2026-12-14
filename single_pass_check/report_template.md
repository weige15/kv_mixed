# Stage 1.5：Single-Pass Prefill 可行性 — 結果

日期 2026-12-15。分支 `single-pass-check`。事前設計與規則見 `PLAN.md`。**全部是探索性結果。**
**fake quantization 模擬：完整 KV 一直留在 GPU 上，沒有任何記憶體或延遲的實測意義。** 封存的 247 篇確認資料沒有讀取。

## 結論

**事前規則判定：GO（值得進一步確認，不是正式通過）。但 EM／F1 的證據很薄，我不建議現在就做線上實作。**

- Single-Pass 下所有壓縮方法離 Exact 都很近。Uniform 2-bit 只差 EM −1.17 [−3.12, +0.68]（舊流程是 −9.86）。
- Layer-local − Static：EM +1.76 [+0.10, +3.52]、F1 +0.80 [−0.16, +1.83]、KL（排除第 1 位）−74%。
- **但 Static 離 Exact 本身只有 −1.27 EM [−3.32, +0.68]**，Layer-local 的 +1.76 比整個可恢復空間還大，它的 EM 甚至高於
  Exact（+0.49 [−0.98, +1.95]，事後檢查）。超出的部分只能是雜訊。G1 的「≥ 1 分」門檻在這個樣本數下接近雜訊大小。
- 逐題看：Layer-local 對 Static 在 1,024 個題×seed 上贏 37、輸 19。
- KL 的改善很穩定（兩個 seed 都是 −69% 到 −79%），但絕對值很小：0.025 → 0.006。

## 回答

**A. Single-Pass 下 Uniform 2-bit 還有多少損失？** 512 題、2 seeds：EM −1.17 [−3.12, +0.68]、F1 −0.64 [−1.93, +0.59]、
KL（排除第 1 位）0.039、與 Exact 預測一致率 72.6%。點估計很小，但 CI 下界是 −3.1，不足以說「沒有損失」（S1 未成立）。

**B. Strong Static 是否已足夠接近 Uniform 4-bit？** EM −0.88 [−2.73, +0.88]、F1 −0.33 [−1.49, +0.77]，點估計在 1 分內。
但 KL 是 4-bit 的約 8 倍（0.025 對 0.003），預測一致率 75.0% 對 88.2%。以 EM／F1 看是接近的，以分布看不是。

**C. Dynamic D 是否仍優於 Strong Static？** KL 是（−72% [−81, −60]）；EM／F1 看不出來：+0.68 [−0.98, +2.44]、
+0.54 [−0.45, +1.61]。

**D. Layer-local 是否仍優於 Strong Static？** KL 是（−74%）；EM 是但勉強（+1.76，CI 下界 +0.10，兩個 seed 各自的 CI
都含 0）；F1 不能確定（+0.80 [−0.16, +1.83]）。

**E. Layer-local 能否保留 Dynamic D 的品質？** 能，這批資料上沒有看到任何損失：EM +1.07 [+0.20, +1.95]、F1 +0.26、
KL −10% [−29, +11]。EM 的正差不解讀為 Layer-local 更好（沒有機制上的理由，9 組比較未做多重校正，F1、KL 都分不出）。

**F. 第一個 token 用全精度，對 Dynamic headroom 影響多大？** 很大。同樣 128 篇、同樣 mask：

- Dynamic − Static：EM +2.54 → +0.68、F1 +3.12 → +0.54（變化 −2.58 [−4.35, −0.82]）。F1 的優勢少了約八成。
  EM 的變化 −1.86 [−4.59, +0.88] 不顯著。
- Uniform 2-bit − Exact：EM −9.86 → −1.17。舊流程的主要傷害幾乎都消失。
- Layer-local − Static 的 EM 點估計幾乎沒變（+1.86 → +1.76），但 F1 從 +2.91 降到 +0.80（變化 −2.11 [−4.08, −0.11]）。
- 舊流程的第 1 個 token 本身就常和 Exact 不同：2-bit 38.8%、Static 30.3%、Dynamic／Layer-local 20.9%、4-bit 14.4%。
- 「舊 − 新」同時包含第 1 個 token 全精度，以及問題 hidden state／問題 K/V 改由全精度狀態產生，本實驗分不開兩者。

**G. Dynamic 的優勢和答案長度有關嗎？** 沒有看到。各長度組的 Dynamic／Layer-local − Static 的 EM、F1 CI 幾乎都含 0、
沒有單調趨勢；KL 的改善在 2 token 以上的各組都有。另外，「第一個 token 就決定答案」的擔心不成立：模型平均生成約 9 個 token，
只有 1.4% 的題目在第 1 個 token 後就結束，48% 的題目其最終 EM 和「只取第 1 個 token」不同。

**H. GO、STOP 還是 INCONCLUSIVE？** 照 `PLAN.md` 第 9 節是 **GO**（三個 STOP 都不成立、五個 GO 全成立）。
GO 在本次定義裡只代表「值得進一步確認」。

{{decision}}

**I. 值得投入真正的 Layer-local Single-Pass 線上壓縮實作嗎？** **現在還不值得。** 這是我的判斷，不是事前規則。

- 在 Single-Pass 下，真正的對手是不需要任何 attention 打分、不需要混合精度的 Uniform 2-bit：它只比 Layer-local 低
  EM 1.66 [0.00, 3.42]、F1 0.62 [−0.51, +1.74]，KV 大小相近（62.8 對 65.4 MiB）。
- 「一層算完就壓」的逐層交錯前向，Uniform 2-bit／4-bit 也需要；Layer-local 在上面多加打分與混合精度 kernel，換到的
  主要是 KL，以及 EM 約 1.7 分、F1 約 0.6 分。
- 建議的下一步（需要你同意，我沒有執行）：同一套程式在其餘 384 篇探索資料上重跑，估計 4 張卡約 20 分鐘。若
  Layer-local − Static 的 EM／F1 CI 下界仍 > 0，且相對 Uniform 2-bit 的差距站得住，再做實作。

**J. 如果 Single-Pass 缺乏 headroom，原本重跑 Question 的 Stage 2A 還有多少價值？** 重跑流程確實保有較大的差距
（Dynamic − Static EM +2.5、2-bit − Exact −9.9），但這個差距在單一問題情境沒有用處：既然全精度 prefill 時問題已經在場，
**不重跑比重跑好**。Single-Pass 的 Uniform 2-bit（EM 47.85、F1 71.66）和舊流程的 Dynamic D（48.24、70.70）相當。
Stage 2A 只在「壓縮後還要在壓縮的 cache 上處理問題」時有意義（同一份文件的後續問題、多輪對話），但那時新問題的
attention 在壓縮當下還不存在，本資料沒有驗證過那個情境（換問題的遮罩效果不能從本實驗推得）。所以我認為 Stage 2A
照原設計的研究價值低；若要繼續，應先定義清楚 cache 重用情境。

## 1. 執行摘要與偏離

- 樣本：`early_attention/dev128.json` 的 128 篇（512 題）× seeds 4242、777，六組全部完成。N 由 pilot 速度決定。
  這 128 篇是 Stage 1 已用來篩選候選的資料，**不是獨立樣本**。
- **偏離（`PLAN.md` 修訂 A1）**：pilot 檢查 3 的 log-prob 子條件未過（一次 forward 與分段 forward 的 top-5 最大差
  0.242 > 0.05）。launcher 停下；我做了 `spdiag.py` 診斷，HF 原生 cache 分段跑差異一樣大（0.236），argmax 32/32 相同，
  KL 平均 0.0012。我原先假設是 evaluator 的捨入造成，猜錯了。0.05 是沒有依據的門檻，改寫條件後繼續。修訂時沒有任何
  品質數字被輸出過。`results/probe.json` 保留 `passed: false`。
  0.0012 的雜訊相對於這裡量的 KL（0.003–0.04）不算零；teacher 與所有組共用同一條分段路徑。
- 全程檢查（1,024 個題×seed）：六組第一個回答 token 全部相同、第 1 位置 KL = 0；mixed 三組的逐層 chunk 分數與
  Stage 1 逐位元相同；舊流程參考 pass 重現 Stage 1 的 KL（最大差 1.2e-7）；Exact 預測與舊 teacher 0 筆不同。
  因果性檢查（第 N 層以後換成雜訊，前面逐位元不變）通過。
- 診斷第一次啟動時，那張卡剛好被別人占用，程序 3 秒即依規則退出（未記入 `gpu_usage.json`）。
- batch 6 中第 6 格是 Layer-local 的重複，預測逐題相同。
- 本目錄程式沒有經過獨立 code review。

## 2. 品質（兩 seed 平均）

「KL」「top-1」以 gold prefix teacher forcing；第 1 位置各組相同（共用 logits），故主要看排除第 1 位。
KV bytes 是公式估算。

{{methods_mean}}

### seed 4242
{{methods_4242}}

### seed 777
{{methods_777}}

## 3. 配對比較

以文章為單位的 paired bootstrap 10,000 次、95% CI；未做多重比較校正；CI 不涵蓋 seed 之間的不確定性。
對 Exact 的 KL 相對變化無定義。

### 兩 seed 平均
{{paired_mean}}

### seed 4242
{{paired_4242}}

### seed 777
{{paired_777}}

## 4. 答案長度與短答案

分組依 gold answer 的 token 數。每格 EM / F1 / KL（排除第 1 位）。只作解釋，沒有用來改主要子集。

{{bucket_values}}

### 各組內的差距（95% CI）
{{bucket_diffs}}

- 排除第 1 位後的有效 gold token：2,068 / 2,580；43 題（8.4%，即 1-token 題）沒有任何有效位置。
- 六組 EM 不全相同的題×seed：10.4%；預測文字不全相同：37.1%。即使 gold 只有 1 token，仍有 10.5% 因後續輸出而
  EM 不同。

{{short_buckets}}

{{short_methods}}

## 5. 與舊流程（重跑 Question）比較

同樣 128 篇、同樣問題與 seed。舊流程 EM／F1 取既有逐題結果；逐位置 KL 由本次 worker 的參考 pass 取得。
沒有缺漏的方法。

{{old_new}}

{{old_first}}

### 方法間差距的變化
{{gaps}}

1. **是否所有方法都提高？** 五個壓縮組的點估計都提高；EM 上只有 Uniform 2-bit 明確（+8.69），Static、Dynamic、4-bit、
   Layer-local 的 EM CI 含 0。KL 全部下降。
2. **Dynamic 相對 Static 的優勢**：EM +2.54 → +0.68，F1 +3.12 → +0.54，KL（排除第 1 位）差距 −0.025 → −0.018。
3. **2-bit 對 Exact 的損失**：EM −9.86 → −1.17，F1 −10.97 → −0.64。
4. **Layer-local 仍接近 Dynamic D**：是。
5. **原本的 Dynamic headroom 有多少來自問題 forward 階段？** 以點估計，EM 約七成（1.86 / 2.54，CI 很寬）、F1 約八成
   （2.58 / 3.12）。KL 排除第 1 位的差距只縮小約三成：後面位置的分布差異仍在，只是越來越少反映到 EM／F1。

## 6. GPU 使用

- RTX 3090，同時最多 4 張、只用閒置滿 60 秒的卡。**Wall-clock 16.2 分**（上限 20，含 pilot、診斷與中間空檔）。
  程序合計 36.4 GPU 分（pilot 2.7、診斷 1.6、主實驗 32.1），逐篇計時 26.2 分。峰值 GPU 記憶體約 19.8 GiB（含模型與
  完整 KV，不代表部署峰值）。明細在 `results/gpu_usage.json`。

## 7. 限制

- 128 篇、已用過的探索資料；2 個 rotation seed（獨立確認顯示 D − A 隨 seed 從 +1.0 到 +7.1）。
- EM 解析度約 ±1.7 分（CI 半寬），和要偵測的效果同大。
- 單一模型、單一資料集、約 4K token；單一問題、問題與文章同時到達。
- 模型傾向生成完整句子，EM 絕對值受答案格式影響（Exact 也只有 49）。
- 沒有做線上壓縮；逐層交錯前向能否重現這裡的數值沒有驗證。

## 8. 檔案與重現

`PLAN.md`、`spworker.py`、`splaunch.py`、`spanalyze.py`、`spdiag.py`、`report_template.md`；
`results/{per_question,methods,paired,buckets,old_new}.csv`、`results/{summary,probe,diag_prefill,posthoc,gpu_usage}.json`、
`results/tables.md`、`results/prerun_sha256.txt`。`per_question.csv` 同時含兩種流程（`flow` 欄）；逐位置的 KL 原值在
`work/run/*.pt`（未入版控）。
本機輸入（未入版控）：`../work/`、`../early_attention/work/`、`../explore_budget/work/`、`../dynamic_refinement/work/`、
`~/LM/headroom`。

```bash
cd single_pass_check
export PYTHONDONTWRITEBYTECODE=1; PY=~/LM/.venv/bin/python
$PY spanalyze.py selftest
$PY splaunch.py               # pilot -> 檢查 -> 主實驗，20 分鐘上限，可續跑
# 若 pilot 只有 joint_max_dlogp 未過：MY_UUID=<閒置卡> CUDA_VISIBLE_DEVICES=<同一張> $PY spdiag.py，再執行 splaunch.py
$PY spanalyze.py && $PY spanalyze.py report
```

從頭重跑前先清掉 `work/{run,clock.json,n.json}` 與 `results/probe.json`。`results/posthoc.json` 是看到結果後另算的
（對 Exact 的差與逐題勝負）。
