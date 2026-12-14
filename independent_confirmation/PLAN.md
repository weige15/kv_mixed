# Dynamic KV Mixed Precision 獨立確認實驗 — PLAN

寫於 2026-12-15，早於本目錄任何 GPU 工作。分支 `independent-confirmation`（由 `dynamic-refinement` 212fed4 建立）。
不修改 `main`、任何舊目錄、任何 Gate。

**狀態：使用者於 2026-12-15 選定方案 2（validation + train 未用段落）並追加九項規則；本版在任何確認集推論前提交。**
**本實驗是「部分 title 隔離」的確認實驗，不能宣稱全部資料完全獨立。**

## 1. 資料稽核（`data_audit.py` → `results/data_audit.json`，僅 CPU）

- SQuAD train 共 442 個 title，kv_mixed 舊資料（calib 64 + 追加 64 + test 512）用掉 14,665 個段落，**442 個 title 全部
  用過**。依「title 隔離」，train 的可用量是 0 篇。
- SQuAD validation（同一資料集 `rajpurkar/squad` plain_text）：48 個 title、2,067 段，與 train 的 title、段落皆不重複
  （有 6 個問題字串重複，建構時排除）。最多約 **94 篇**不重疊、原長度的文章。
  - KV 研究線（kv_mixed、headroom/token_kv、kv_sensitivity）沒有用過它。
  - 你的其他專案用過：`headroom/moe_router`（抽了 1,336 段，48 個 title 全碰到）、`kvhack`（dev-v1.1 作診斷文字）。
- train 中「段落沒用過、且不在校準 title 池」的部分：4,011 段、約 174 篇。**title 看過**，只有段落層級隔離（也尚未扣除
  token_kv、kv_sensitivity 抽過的段落）。
- validation 與 train 的分布：平均段落 167 對 161 tokens、問題 10.2 對 10.1 words、答案 3.0 對 3.2 words。validation 每題
  有多個標準答案（平均 1.7 個相異），本次沿用原評分，只用第一個。

### 預期精度（由 dynamic-refinement 逐題結果推估，3 seeds，配對，以文章為單位）

| 篇數 | D−A EM 95% CI 半寬 | 偵測 2 分 EM 的 power | D−A F1 半寬 | D−U4 EM 半寬 |
|---|---|---|---|---|
| 94 | ±2.34 | 39% | ±1.80 | ±2.30 |
| 174 | ±1.72 | 63% | ±1.32 | ±1.69 |
| 268 | ±1.39 | 80% | ±1.07 | ±1.36 |
| 512 | ±1.00 | 97% | ±0.77 | ±0.99 |

偵測 2 分 EM（80% power）約需 264 篇。94 篇時，第 5 節的 1 分非劣性幾乎無法下結論。
推估假設 seed×文章的雜訊可由兩個舊 seed 外推；不含 seed 層級的共同效應。

## 2. 確認集（`build_data.py` → `manifest.csv`、`work/confirm.pt`）

| 來源 | 隔離層級 | 篇數 | 問題段落的 title 數 |
|---|---|---|---|
| validation（SQuAD validation） | title 隔離（相對 KV 研究線） | 93 | 45 |
| train_unused（SQuAD train） | 只有段落隔離 | 154 | 200 |
| 合併 | — | **247**（988 題） | 245 |

- 比先前估的 268 篇少：另外扣掉了 kv_sensitivity／token_kv 用過、kv_mixed 沒用過的 441 段。train 池 3,595 段，不含校準 title。
- 建構是 `src/data.py` 的 `build()`（複製，因原函式在 `main()` 內）；重建舊 test 512 篇**逐位元相同**。seed：validation 13、
  train_unused 14。建到段落用盡；不依模型答案篩選。兩來源依比例交錯排序。
- 檢查通過：新集內沒有重複段落；與舊資料、kv_sensitivity、token_kv 的段落無重疊；問題字串無重複；validation 的 title
  沒出現在舊 KV 資料。validation 中與 train 重複的問題字串已排除。
- `confirm.pt` sha256 `9b92a3ae…45f7`；`manifest.csv` sha256 `c461289f…0d5d`（檔案 `results/data_sha256.txt`）。

### 其他專案的使用紀錄
- **validation**：`headroom/moe_router`（MoE routing 研究）抽了 1,336/2,067 段、48 個 title 全碰到；`kvhack`（學習式 KV codec
  研究）把 dev-v1.1 當診斷文字。兩者**沒有**產生本實驗用到的任何配置、K/V 比例、敏感度、量化器或方法選擇：D 來自
  dynamic-refinement 在 SQuAD train 校準集上的 Fisher 分析，並在 train 測試集上被看中；kv_mixed 從 headroom 只 import
  `joint_gt`、`common` 與 Bfull 權重。Bfull 權重的 LookAtMyQuant 程式中找不到 SQuAD 引用（未逐一查校準資料）。
- **train**：已扣掉 KV 研究線（kv_mixed、kv_sensitivity、token_kv）。**未扣**其他研究的使用：`LayerMixed`（權重量化，讀
  train parquet）、`kv_oracle`、`kvhack`。它們同樣沒有參與本實驗的方法設計。

### 統計力（`power.py` → `results/power.json`，舊資料推估 title 相關）
title ICC：D−A EM 0.000、F1 0.049。合併 247 篇：D−A EM 95% CI 半寬 ±1.42（偵測 2 分的 power 79%）、F1 ±1.16（92%）、
D−U4 EM ±1.40、F1 ±0.96。validation 單獨：EM ±2.32（39%）、F1 ±1.98。

## 3. 固定設定

Llama-3.1-8B-Instruct、Bfull 權重、KV 2/4 bit、Random Hadamard、Lloyd-Max、精確 prefill 後壓縮、問題與生成 4 bit、BOS
精確、B = `round(0.05·(Na+Lmax)) − Lmax`、batch 6 補滿、decoding／EM／F1／KL reference（精確 KV teacher）全部沿用。

| 組 | 方法 | 實作（直接 import，不改） |
|---|---|---|
| A | headkv:fisher | `sslib.mask("headkv:fisher")`；表 = 原 64 篇校準文章、每個新 seed 用 `ssworker.sensitivity` 重估 |
| B | 原 Dynamic | `masks.attention(..., "block-all-chunk")`（`drworker.build("Dyn")`） |
| C | K-only | `drlib.kv_split(order, B, na, 2B)` |
| D | K/V 75/25 | `drlib.kv_split(order, B, na, round(1.5B))` |
| U | Uniform 4-bit | 全 1 mask |

每個 batch = A、B、C、D、U，第 6 格重複最後一個。A–D 每個請求恰好 B×512 個 4-bit cell（assert）。B 可能在位置 0 花掉
名額（原行為），回報實際值。回報實際 B/Na、取整誤差、scale 與 metadata bytes（`export.kv_bytes`；metadata：A 0、B、C 1
份 chunk 遮罩、D 2 份；A 的固定表另列）。

**Rotation seeds：13007、27183、59359。** 產生方式同舊的 777：`manual_seed(seed)` 的正負號乘上基底旋轉。與 4242、777
及彼此的相異比例 0.495–0.511；程式中沒有用過。舊 seed 不併入。

A 的敏感度只用原校準集；確認集不做任何 calibration 或選擇。高精度位置只看問題文字的 attention，不看答案。

## 4. 比較與統計

主要：**D−A**（不因結果更換）。次要：C−A、D−B、B−A、D−U、C−U。全部回報。不追加方法或配置搜尋。
**validation、train_unused、合併三組**分別回報 EM、F1、KL、配對差值、95% CI 與逐 seed 結果。
指標另含 KL 相對降低 %、KV code bits、KV bytes（含 scale、metadata）、壓縮後容量、全精度暫存、推論額外成本與峰值記憶體。

**主要 CI：依來源分層、以問題段落的原始 title 為單位的 grouped bootstrap**（10,000 次，seed 0）。基本值 = 每個
（文章, 問題段落）兩題平均（三 seed 平均或單 seed）。各來源內抽 title，來源平均 = 抽到的值總和／個數；合併 = 兩來源依
固定文章比例（93:154）加權。KL 降低 = 1 − 兩個加權平均的比。
敏感度分析（不影響判定）：分層的文章 bootstrap；title × 文章的 two-way（pigeonhole）bootstrap。
只有三個 seed，不能推論到 rotation 的母體分布。

**Validation 補充分析（不需 GPU）**：以全部標準答案取最大值重算 EM、F1。主要結果只用第一個答案（原評分方式）。
train 每題只有一個答案。

## 5. 事前判定（D−A；**以合併資料、主要 CI 判定**）

原問題 A（出處：上一輪任務書；`dynamic_refinement/dr_analyze.py:verdict_a` 一致）：
- 條件一：EM ≥ +3、EM 95% CI 下界 > 0、各 seed EM > 0。
- 條件二：F1 ≥ +2、F1 CI 下界 > 0、KL 降低 ≥ 20%、EM ≥ 0、各 seed 的 F1 > 0 且 KL 降低 > 0。
- 原 GO = 條件一或二；原 STOP = EM CI 上界 < 2 且條件二不成立；其餘 INCONCLUSIVE。

本次（門檻一律不降）：
- **GO** = 原 GO，且三 seed 平均 EM > 0、至少兩個 seed EM > 0、每個 seed 的 EM 差 ≥ −1。
- **STOP** = 原 STOP，且 seed 間沒有「明顯相反」。
- **INCONCLUSIVE** = 其餘。

逐項列出每個子條件是否通過；未通過者標類別：點估計未達門檻 = **效果不足**；逐 seed 同向未成立 = **seed 不一致**；
CI 未過（下界 ≤ 0，或 STOP 的上界 ≥ 2）= **統計證據不足**。

### 來源一致性
- 「明顯相反」：validation 與 train_unused 的 D−A EM 或 F1 點估計異號，且負的那個 ≤ −1。此時標記**結果不一致**，另附
  來源間差值的 CI、逐來源逐 seed、逐 title 分布；即使合併資料 GO，也不宣稱對新 title 有穩定改善。
- 宣稱「對新 title 有改善」另需 validation 單獨在支撐 GO 的指標上 CI 下界 > 0；否則寫「validation 未獨立證實」。

### 衝突與固定的處理
1. 原條件寫兩個 seed「方向一致」，現在三個 seed：要求**三個全部**同向（較嚴）；新的跨 seed 條件是額外的 AND。
2. 原 GO 成立但新增條件不成立 → INCONCLUSIVE。
3. 「明顯相反」定義為：有兩個 seed 的 D−A EM 95% CI 分別完全在 0 的兩側。此時即使原 STOP 成立，也判 INCONCLUSIVE
   （同時列出原規則的結果）。
4. 「區間過寬」不另設數值門檻，已由「不符合 GO 也不符合 STOP」涵蓋。

### D 對 Uniform 4-bit（次要，不影響主要判定）
合併資料的 D−U 95% CI（主要 CI）：EM、F1 下界各自 > −1 才算「在容許範圍內」；上界 < −1 為「超出」；其餘
**INCONCLUSIVE**。不以不顯著宣稱相同。回報實際 KV bytes 節省比例。

## 6. GPU 成本與停止

- 最多 4 張、連續 60 秒零程序才用；卡上出現他人程序即退出；不動他人程序。
- 第一個 worker 啟動起 60 分鐘 wall-clock 硬上限。以文章為單位存檔（三個 seed 一起完成）、可續跑；不看中途結果增減樣本。
  超時則分析已完成的完整文章（依序號前綴）。
- 舊 throughput：6 arms × 2 seeds 每篇 12.6 秒、敏感度每篇 4.0 秒。247 篇 × 3 seeds 加檢查、敏感度、載入，推估約
  100 GPU 分（4 張約 30 分 wall）。60 分鐘上限含執行前檢查的時間。樣本固定 247 篇。

## 7. 執行前檢查

1. manifest 與舊資料的段落、title、問題比對（第 2 節，已完成）。
2. 三個新 rotation 兩兩不同（在引擎內實際的 R 上再驗一次）。
3. 舊 test 前 8 篇、seeds 4242/777：新 worker 的 A、B、C、D 預測與 KL 必須與 dynamic-refinement 逐筆相同，U 與舊結果
   相同（固定 batch 6 下與組內順序無關，同時驗證 padding）。
4. 新的敏感度流程在 seeds 4242/777 重現舊 Fisher 表的數值。
5. 四個 mixed arm 的 cell 數相等；遮罩函式不接收答案欄位。
6. 分析程式用人工資料驗證文章×seed 配對，並在舊資料上重現 D−A = +2.08 [0.95, 3.25]。

## 8. 執行紀錄（正式推論前追加）

- 第一次執行前檢查（約 282 GPU 秒，含敏感度診斷 `diag_sens.py`）後，使用者在任何敏感度或確認集推論前停止，之後要求
  直接執行。在目前主機（`basic-1`）重跑第 7 節檢查（235 秒）：五組預測與 KL 仍逐筆相同、padding 無差異、分析自測通過。
- 兩次檢查共 517 秒都計入 60 分鐘上限。配置、資料、種子、比較與判定規則沒有任何改動。
- Fisher 敏感度重算與舊存檔有約 1% 的相對差異（`results/diag_sens.json`、`results/check.json`）；A 的遮罩重疊
  ≥ 0.96。A 的新 seed 表照原規則重估，不另做修正。
