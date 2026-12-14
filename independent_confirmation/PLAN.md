# Dynamic KV Mixed Precision 獨立確認實驗 — PLAN

寫於 2026-12-15，早於本目錄任何 GPU 工作。分支 `independent-confirmation`（由 `dynamic-refinement` 212fed4 建立）。
不修改 `main`、任何舊目錄、任何 Gate。

**狀態：第 2 節（確認集來源與規模）等使用者決定；在定案並提交前，不執行任何確認集推論。** 其餘各節已固定。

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

## 2. 確認集（待決定）

原任務要求 512 篇、title 隔離；做不到。選項：
1. validation 94 篇（符合 title 隔離；精度低）。
2. validation 94 + train 未用段落約 174 篇 ≈ 268 篇（後者只有段落隔離；兩部分分開回報）。
3. 不執行。

定案後：建構沿用 `src/data.py`（約 3,600 tokens、每篇 4 題、兩段各 2 題；不依模型答案篩選），建完存
`manifest.csv`（文章、段落雜湊、title、問題 id、split 來源）後才推論。先以舊 test 集逐位元重建驗證建構程式。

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

主要：**D−A**。次要：C−A、D−B、B−A、D−U、C−U。全部回報。
指標：EM、F1、KL（含相對降低 %）、KV code bits、KV bytes（含 scale、metadata）、壓縮後容量、全精度暫存、推論額外成本與
峰值記憶體。配對 bootstrap 10,000 次（seed 0），以文章為單位，三個 seed 先在文章內平均；另逐 seed 回報與 seed 間
全距／標準差。只有三個 seed，不能推論到 rotation 的母體分布。

## 5. 事前判定（D−A）

原問題 A（出處：上一輪任務書；`dynamic_refinement/dr_analyze.py:verdict_a` 一致）：
- 條件一：EM ≥ +3、EM 95% CI 下界 > 0、各 seed EM > 0。
- 條件二：F1 ≥ +2、F1 CI 下界 > 0、KL 降低 ≥ 20%、EM ≥ 0、各 seed 的 F1 > 0 且 KL 降低 > 0。
- 原 GO = 條件一或二；原 STOP = EM CI 上界 < 2 且條件二不成立；其餘 INCONCLUSIVE。

本次：
- **GO** = 原 GO，且三 seed 平均 EM > 0、至少兩個 seed EM > 0、每個 seed 的 EM 差 ≥ −1。
- **STOP** = 原 STOP，且 seed 間沒有「明顯相反」。
- **INCONCLUSIVE** = 其餘。

### 衝突與固定的處理
1. 原條件寫兩個 seed「方向一致」，現在三個 seed：要求**三個全部**同向（較嚴）；新的跨 seed 條件是額外的 AND。
2. 原 GO 成立但新增條件不成立 → INCONCLUSIVE。
3. 「明顯相反」定義為：有兩個 seed 的 D−A EM 95% CI 分別完全在 0 的兩側。此時即使原 STOP 成立，也判 INCONCLUSIVE
   （同時列出原規則的結果）。
4. 「區間過寬」不另設數值門檻，已由「不符合 GO 也不符合 STOP」涵蓋。

### D 對 Uniform 4-bit（次要，不影響主要判定）
EM、F1 的 D−U 95% CI 下界各自 > −1 才算「在容許範圍內」；否則是「證據不足」（CI 上界 < −1 則為「超出」）。不以不顯著
宣稱相同。回報實際 KV bytes 節省比例。

## 6. GPU 成本與停止

- 最多 4 張、連續 60 秒零程序才用；卡上出現他人程序即退出；不動他人程序。
- 第一個 worker 啟動起 60 分鐘 wall-clock 硬上限。以文章為單位存檔（三個 seed 一起完成）、可續跑；不看中途結果增減樣本。
  超時則分析已完成的完整文章（依序號前綴）。
- 舊 throughput：6 arms × 2 seeds 每篇 12.6 秒、敏感度每篇 4.0 秒。推估（3 seeds）GPU 分：94 篇約 45（4 張約 15 分
  wall）、268 篇約 100（約 30 分）、512 篇約 175（約 50 分），皆含敏感度與載入。

## 7. 執行前檢查

1. manifest 與舊資料的段落、title、問題比對（依第 2 節的選項）。
2. 三個新 rotation 兩兩不同（在引擎內實際的 R 上再驗一次）。
3. 舊 test 前 8 篇、seeds 4242/777：新 worker 的 A、B、C、D 預測與 KL 必須與 dynamic-refinement 逐筆相同，U 與舊結果
   相同（固定 batch 6 下與組內順序無關，同時驗證 padding）。
4. 新的敏感度流程在 seeds 4242/777 重現舊 Fisher 表的數值。
5. 四個 mixed arm 的 cell 數相等；遮罩函式不接收答案欄位。
6. 分析程式用人工資料驗證文章×seed 配對，並在舊資料上重現 D−A = +2.08 [0.95, 3.25]。
