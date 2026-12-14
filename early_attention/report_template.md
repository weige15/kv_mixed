# Early / Layer-local Attention for Dynamic KV Precision — Stage 1 結果

日期 2026-12-15。分支 `early-attention-check`。事前設計與門檻見 `PLAN.md`。**全部是探索性結果。**
只改 attention 來源與精度 mask；evaluator 與壓縮時機（精確 prefill 後壓縮）不變。**沒有做線上壓縮，所有記憶體數字都是
理論估算，沒有實測到任何峰值記憶體或延遲的降低。** 封存的 247 篇確認資料沒有讀取。

## 結論

| 候選 | 對 B（Dynamic D）512 篇 EM / F1 / KL 相對變化 | 事前標籤 | 理論 KV 峰值 |
|---|---|---|---|
| C Layer-local | −0.20 [−1.00, +0.61] / +0.04 [−0.55, +0.62] / −5.8% | **INCONCLUSIVE**（點估計全過） | 約 78 MiB |
| D Early-4 | −6.30 / −6.57 / +234% | FAIL | 約 78 MiB |
| E Early-8 | −4.18 / −4.17 / +161% | FAIL | 約 116 MiB |
| F Early-16 | −0.17 [−0.81, +0.46] / −0.05 [−0.52, +0.42] / +1.5% | **PASS** | 約 232 MiB |

參考：B 約 465 MiB；Uniform 4-bit 邊 prefill 邊壓縮約 132 MiB。

- **C 只差一點沒過**：EM 的 CI 下界是 −1.001，門檻是 > −1。照事前規則就是 INCONCLUSIVE，不改判。這麼小的差距換一次
  重抽樣就可能翻面，所以也不能讀成 C 比 F 差。
- **事前規則選出的 Stage 2 候選是 F Early-16**（唯一 PASS）。
- **我的事後判斷不同：建議 Stage 2 先做 C。** F 的理論峰值（232 MiB）高於直接用 Uniform 4-bit（132 MiB），做成線上
  流程後在峰值上沒有優勢；C（78 MiB）有。這個理由是看到結果後提出的，不是事前規則，由你決定。

## 1. 執行摘要與偏離

- 資料：64 篇校準、固定抽出的 128 篇開發樣本（`dev128.json`），以及依事前規則擴大的其餘 384 篇。每篇 4 題、
  seeds 4242 與 777。**主要判定用 512 篇。**
- 擴大的原因：dev-128 上 C、Early-16 通過全部點估計門檻（`work/expand.json`）。擴大是看過 128 篇結果後決定的
  （optional stopping）。四個候選在同一個 batch，所以一起跑完。
- 執行前檢查（`results/probe.json`）全部通過：
  - 第 N 層以後的精確 K/V 換成雜訊，前 N 層的逐層 attention、Early-N mask、Layer-local 前 N 層 mask 逐位元不變
    （N = 4、8、16）。
  - C 的每層 mask 等於只用該層 attention 的構造；32 層中有 31 種不同的 mask。
- 全程檢查（4,608 個題×seed）：Early-32 與 B 的 mask 差異 **0 cell**；A、B 的預測與 KL 與舊存檔**逐筆相同**。
- 重現旁證：本次 512 篇的 B − A 是 EM +2.08 [0.95, 3.25]，與 `dynamic_refinement` 的既有數字相同。
- Bytes：各組 4-bit cell 數相同；C 扣掉 33–35 個 cell 抵 metadata，逐請求的「code + metadata」比 B 少 2–6 bytes。
  A 沒有隨請求傳送的 metadata，少 34–38 bytes。表中 KV MiB 的微小差異來自生成長度不同。
- 程式、計畫與抽樣清單的 sha256 在推論前記錄於 `results/prerun_sha256.txt`。本輪沒有 commit。
- 任務書的 D／E／F 組在程式與 CSV 中記為 `E4`／`E8`／`E16`；CSV 的 `B` 是 Dynamic D。

## 2. 品質

每格 EM / F1 / KL。Uniform 為既有結果，僅作品質參考（校準集沒有）。

### 512 篇（主要）
{{M512}}

### 開發樣本 128 篇
{{M128}}

### 校準 64 篇（A 用 2-fold 表）
{{MCAL}}

## 3. 配對比較

以文章為單位的 paired bootstrap 10,000 次，95% CI；4 題與 2 seeds 先在文章內平均。未做多重比較校正。
「KL 相對變化」正值代表左邊的方法 KL 較高。

### 主要：對 Dynamic D，512 篇
{{B512}}

### 次要：對 Static HeadKV Fisher，512 篇
{{A512}}

### 128 篇開發樣本
{{B128}}

{{A128}}

### 64 篇校準
{{BCAL}}

{{ACAL}}

三組資料方向一致：Early-4、Early-8 明顯較差；Early-16 與 C 貼近 B。所有 seed 上 C、Early-16 對 A 的 EM、F1 點估計
都是正的，沒有 seed 翻轉；Early-4 兩個 seed 都輸給 A，Early-8 在 seed 777 明顯輸給 A。

## 4. 配置分析（512 篇）

{{ALLOC}}

\* 最後兩欄來自 CPU 逐層分析（校準＋開發共 192 篇）；C 是 32 層各自與 All-32 比較後的平均，和共用 mask 的定義不同，
不宜直接比較。「答案覆蓋」= 答案 token 落在該 mask 高精度位置的比例。

### C 的逐層覆蓋率與重疊（192 篇，實際跑的 mask）
{{PERLAYER}}

C 和 B 只有約 70% 的 cell 重疊，品質卻幾乎一樣，可見 B 的配置不是唯一能達到這個品質的配置。第 0、1、3、12 層自己的
attention 很少選到答案，整體品質仍沒有下降；本實驗無法分辨是這些層的配置本來就不重要，還是其他層彌補了。

## 5. Attention 資訊何時足夠？（CPU 分析，只作線索）

192 篇、768 題。比較對象是 All-32 的 chunk 排名與 mask。隨機選位置的期望覆蓋率：K 6.6%、V 2.2%。

### 累積前 N 層
{{CUM}}

### 單一層
{{SINGLE}}

- **第 0、1、3 層幾乎不隨問題改變**（不同段落的問題之間排名相關約 0.98–1.00），答案覆蓋也在隨機水準附近。
- **最早出現問題相關訊號的是第 2 層**（單獨覆蓋 K 66%），第 4–7 層約 48–79%。
- **第 8–11 層單獨就很有用**（覆蓋 K 91–98%）。之後多數層在 92% 以上；例外是第 12 層（21%）和第 31 層（53%）。
- **累積排名在第 8 到 16 層之間成形**：覆蓋 K 從 49%（8 層）到 93%（12 層）、98%（16 層），Spearman 0.68 → 0.89 → 0.95。
- 累積 4 層（16%）遠不如單獨的第 2 層（66%）。原聚合直接相加、不逐層正規化，推測是第 0、1、3 層的位置型 attention
  蓋過了第 2 層；這沒有另外驗證。
- Early-12 只有這裡的排名分析，**沒有做生成評估**，不能說它會過門檻。

## 6. 記憶體成本（理論估算，未實作、未量測）

文章平均 3,717 token；一層全精度 K+V（bf16）14.5 MiB。假設：文章與問題**逐層交錯前向**，某層的決策一做出就壓縮，
之後各層邊產生邊壓縮。峰值 = max(需保留的全精度層，31 層已壓縮 + 1 層全精度)。不含權重、activation、問題與生成 token。

{{MEM}}

- 目前的程式是「整篇 prefill 完才做問題 probe」，做不到上表；需要改成逐層交錯。
- C 雖然只要保留一層，仍要在全部 32 層算問題 attention（在交錯前向中順便取得，但問題文字 token 需要顯式的
  attention 權重）。metadata 約 1.1 KB／請求，已用扣 cell 抵銷。
- 要維持本次 evaluator 的語意，壓縮後問題必須在壓縮過的 cache 上重跑一次（目前的做法也是如此）。
- Stage 1 的 attention 是在全精度 cache 上算的。線上版本必須讓第 l 層的問題 hidden state 同樣來自較低層的精確 KV，
  否則 mask 會和本次不同。

## 7. 限制

- 同一批資料：Dynamic D 的 K/V 比例是在包含這 512 篇的既有資料上看中的，對 B − A 有利；候選之間沒有在新資料上驗證。
- 只有 rotation seeds 4242、777。獨立確認顯示 D − A 的 EM 隨 seed 從 +1.0 到 +7.1 變化，本輪沒有測新 seed。
- 本資料上 B − A 只有 2.1 分 EM，非劣性門檻 1 分約是它的一半。
- 單一模型、單一資料集、約 4K token；fake quantization，KV bytes 是公式估算。
- KL 仍約為 Uniform 4-bit 的 2.7–2.9 倍，不能稱為品質相同。
- 新程式沒有經過獨立 code review。

## 8. 回答

**A. 每一層自己的 Attention 是否足夠？** 很可能足夠，但沒有達到事前的 PASS。512 篇上 EM −0.20 [−1.00, +0.61]、
F1 +0.04 [−0.55, +0.62]、KL −5.8%；CI 下界超出門檻 0.001，標 INCONCLUSIVE。

**B. 前 4、8、16 層是否足夠？** 4 層、8 層不夠（對 B 的 EM −6.3、−4.2，也輸給 Static A）。16 層足夠（PASS）。

**C. 最早可以在哪一層決定精度配置？** 共用一份 mask 時，有生成證據的最小值是 **16 層**（8 層失敗，中間沒有測）。
逐層分析顯示 12 層左右排名已大致成形，只是線索。逐層各自決定（C）則每層算完自己的 attention 就能決定。

**D. 是否仍能維持相對 Strong Static 的優勢？** C 與 Early-16 可以：對 A 分別是 EM +1.88 [0.66, 3.12]、
+1.90 [0.71, 3.12]，F1 +2.43、+2.35，KL 降低 56%、52%，兩個 seed 同向。Early-4、Early-8 不行。

**E. 理論上可以減少多少全精度 KV 暫存？** 相對 All-32 的約 465 MiB：C 只需一層約 14.5 MiB（少約 450 MiB；含已壓縮
部分的峰值約 78 MiB）；Early-16 需 232 MiB（少一半）。

**F. 哪個方法最值得進入 Stage 2？** 事前規則：Early-16。我的事後建議：Layer-local，理由是只有它（在品質貼近 B 的
兩者中）理論峰值低於 Uniform 4-bit。

**G. 是否值得實作真正的線上壓縮？** 對 Layer-local：值得做一個小型 Stage 2，前提是使用情境在壓縮當下已經知道問題。
它要驗證的是逐層交錯前向能否重現本次的 mask 與品質，以及實測的峰值記憶體和延遲。如果只打算做 Early-16，我認為
不值得，因為峰值比 Uniform 4-bit 高。本輪到此停止，沒有啟動 Stage 2。

## 9. GPU 使用與重現

- RTX 3090，同時最多 4 張（只用連續 60 秒無程序的卡）。wall-clock **44.6 分**（含 67 秒 probe，上限 60）；逐篇計時
  合計 154 GPU 分（事前估 110–120）。峰值 GPU 記憶體 19.9 GiB（含模型，不代表部署峰值）。沒有 worker 失敗。
- 檔案：`PLAN.md`、`ealib.py`、`eaworker.py`、`ealaunch.py`、`eaanalyze.py`、`eareport.py`、`dev128.json`；
  `results/{per_question,methods,paired,layers}.csv`、`{summary,memory,probe}.json`。
- 未入版控的本機輸入：`../work/`、`../dynamic_refinement/work/`（mask 表與重現比對）、`../explore_budget/work/`
  （Uniform 參考）、`~/LM/headroom`。逐題原始輸出（含逐層 chunk attention）在 `work/`。

```bash
cd early_attention
export PYTHONDONTWRITEBYTECODE=1; PY=~/LM/.venv/bin/python
$PY eaanalyze.py selftest
$PY ealaunch.py probe          # 1 張閒置 GPU，約 1–2 分
$PY ealaunch.py run            # 最多 4 張，從 probe 起 60 分硬上限，可續跑
$PY eaanalyze.py && $PY eareport.py
```

從頭重跑前要先清掉 `work/{calib,test,expand.json,clock.json}`，否則會沿用已完成的結果。
