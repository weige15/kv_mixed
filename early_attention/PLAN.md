# Early / Layer-local Attention for Dynamic KV Precision — Stage 1 PLAN

寫於 2026-12-15，早於本目錄任何 GPU 工作。分支 `early-attention-check`（由 `independent-confirmation` b30e620 建立）。
**全部為探索性結果。** 不修改任何舊目錄、Gate、驗收結果或 `src/`。**不讀取** `independent_confirmation/work/confirm.pt`
及其 247 篇的任何資料。

## 0. Stage 0 讀碼結論
1. Dynamic D 的 Attention：`Engine.attention(art, qids)`，全部用精確 KV（文章與問題）。
2. 聚合：每層每個 query head 在「文章＋因果範圍內的問題位置」上做 softmax，取問題**文字** token 的文章部分，跨 32 層、
   32 個 query head、所有文字 token **直接相加**（不做逐層或逐 head 正規化）；32-token chunk 取平均（含位置 0），
   chunk 由高到低排序，最後去掉位置 0。K 取前 `round(1.5B)` 個位置、V 取前 `2B − round(1.5B)` 個，所有層、head 相同。
3. 現有資料**沒有**保存逐層 Attention（只有全層加總，或前後 16 層兩份）→ 需重跑 question attention probe。
4. 可直接重用（固定 batch 6，數值與同批其他組無關，前一輪已驗證）：A、D 在 64 篇校準（`dynamic_refinement/work/calib`，
   A 用 2-fold 表）與 512 篇探索測試（`.../work/test`，A 用 64 篇全表）的逐題結果，seeds 4242/777；
   U4、U2（測試集：`work/test` seed 4242、`explore_budget/work/xtest` 的 `res2` seed 777）。
5. 相同 bytes：所有組 4-bit cell 數 = `B·512`；Layer-local 另扣掉 metadata 多用的部分（見第 2 節）。
6. GPU 成本：新增只有 C、E4、E8、E16 四個 mask。每題每 seed 一個 batch 6（另兩格放 D、A 作重現檢查），每篇約 11–13 秒。
   64+128 篇約 40 GPU 分；擴大到 512 篇再約 70–80 GPU 分。

## 1. 固定設定
模型、Bfull 權重、量化器、資料、prompt、壓縮時機（精確 prefill 後壓縮）、BOS 精確、問題與生成 4 bit、batch 6 補滿、
decoding／EM／F1／KL（teacher = 精確 KV）全部沿用。B = `round(0.05·(Na+Lmax)) − Lmax`。Rotation seeds 4242、777。

## 2. 組別
| 組 | 方法 | Mask |
|---|---|---|
| A | Static HeadKV Fisher | `sslib.mask("headkv:fisher")`，沿用 `dynamic_refinement/work/tables.pt`，不重新搜尋 |
| B | Dynamic D, All-32 | `drworker.build("D")`，原樣 |
| C | Layer-local | 第 l 層只用第 l 層的 Attention（8 個 KV head、題目文字 token 加總），同一套 chunk 排序；該層 K `round(1.5B)`、V 其餘，8 個 head 相同 |
| D4/D8/D16 → 記為 E4、E8、E16 | Early-N | 第 0…N−1 層 Attention 加總，同一套排序與 K/V；一份 mask 套用到 32 層 |

（任務書的 D/E/F 組在程式與表格中記為 E4/E8/E16，避免和 B = Dynamic D 混淆。C = Layer-local。）

**Metadata 與 bytes**：每個 mask = `ceil(nc/8)` bytes 的 chunk bitmap + 2 bytes 的邊界 chunk 編號。B、E-N 有 2 個 mask
（K、V），C 有 64 個。C 多出的 bytes 以扣掉 4-bit cell 補償（每個 cell 32 bytes）：扣 `ceil(多出bytes/32)` 個，
依第 31、30、…、0 層輪流扣（每輪每層 1 個，第一輪 head 0、第二輪 head 1；
該層、該 head 的 V 排序最後一個已升級位置；約 33–35 個，佔 4-bit cell 約 0.04%）。故 C 的總 KV bytes ≤ B 組，差距 < 32 bytes。
A 的固定表不隨請求傳送，metadata 記 0（同前一輪）。

## 3. 資料與順序
1. **Probe**（1 張卡）：校準集第 0、1 篇。通過第 4 節全部檢查才繼續。
2. **calib**：64 篇校準文章（A 用 2-fold 表）。
3. **dev**：512 篇探索資料中固定的 128 篇（`dev128.json`，`default_rng(20261215)` 抽樣，事前固定）。
4. **rest**：僅當有候選在 dev-128 上「點估計通過第 6 節全部門檻」，才跑其餘 384 篇；否則停止。
   一個 batch 固定 6 格，跑哪些組不影響成本，所以擴大時四組一起跑。
沒有任何參數在 calib 上挑選；calib 只作實作檢查與一致性參考。**主要判定用 dev-128**；若擴大，另以 512 篇為最終判定，
兩者都回報（擴大是看了 128 篇結果後決定的，屬 optional stopping，照實標示）。

## 4. 執行前檢查（任一失敗即停止）
- A、B 在新 worker 的預測與 KL 與舊存檔逐筆相同（probe；之後每一題也持續記錄差異數）。
- Early-32（逐層 attention 加總 32 層）的 mask 與 B 的 mask 逐 cell 相同（每一題 assert 或記錄差異）。
- C 的第 l 層 mask = 只用第 l 層 attention 建出的 mask；各層 mask 並非全部相同。
- 因果性：把第 N 層以後的精確 K/V 換成雜訊後重跑 attention，前 N 層的逐層 attention 與 Early-N mask 逐位元不變，
  第 N 層以後改變（N = 4、8、16）。
- 各組 cell 數與 bytes 符合第 2 節（每一題 assert）。

## 5. 指標與統計
每方法每 seed：EM、F1、KL、KV bytes、答案覆蓋率（答案 token 中在 K-high／V-high 位置的比例；C 另列逐層）、
與 B 的 mask 重疊（4-bit cell 交集 ÷ B 的 cell 數；C 另列逐層）、chunk 分數對 All-32 的 Spearman、K-high chunk 集合重疊、
需要的 attention 層數。
主要比較 X−B、次要 X−A（X ∈ {C, E4, E8, E16}）。以**文章**為單位的配對 bootstrap 10,000 次、95% CI；4 題與 2 seeds
先在文章內平均。各 seed 另列。不做多重比較校正。

## 6. 事前判定（探索性篩選）
**點估計通過** =
- 對 B：EM、F1 平均差 ≥ −1；`KL_X / KL_B − 1 ≤ 25%`。
- 對 A：EM、F1 平均差 > 0；KL 降低 ≥ 20%。
- Seed 翻轉檢查：任一 seed 的 X−A EM 或 F1 ≤ −1 → 標記「seed 翻轉」，視為不通過。

**標籤**：
- **PASS**：點估計通過，且 X−B 的 EM、F1 CI 下界 > −1、KL 相對增加 CI 上界 < 25%，X−A 的 EM、F1 CI 下界 > 0。
- **FAIL**：X−B 的 EM 或 F1 CI 上界 < −1，或 KL 相對增加 CI 下界 > 25%，或 X−A 的 EM 或 F1 CI 上界 ≤ 0。
- **INCONCLUSIVE**：其餘（另註明點估計是否通過）。不宣稱品質相同，也不宣稱方法失敗。

**Stage 2 建議**：在 PASS（其次：點估計通過的 INCONCLUSIVE）之中，選理論全精度 KV 暫存最少者。全部 FAIL 或點估計
不通過 → 停止，不開發 Router 或 Kernel。

## 7. 逐層分析（不增加模型推論）
用 calib＋dev 存下的逐層 chunk attention（CPU）：累積前 1、2、4、8、12、16、20、24、28、32 層，以及每一層單獨，
對 All-32 的 cell 重疊、K-high chunk 重疊、Spearman、答案覆蓋率；另列答案覆蓋的隨機期望值，以及同一文章中不同段落
問題之間的 chunk 排名相關（越高表示該層越不隨問題改變）。只作線索，不據此追加 GPU 實驗。

## 8. GPU 預算與停止
- 最多 4 張、連續 60 秒零程序才用；卡上出現他人程序即退出（exit 75）；只停自己啟動的程序。
- 從第一個 GPU 程序（probe）起合計 **60 分鐘 wall-clock** 上限。到時停止，分析已完成文章（依序號前綴）。
- 以文章為單位存檔、可續跑。
- 不做：線上壓縮、Router、訓練、CUDA kernel、動態 budget、budget sweep、新 seed、其他候選方法。
