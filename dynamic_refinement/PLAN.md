# 探索性研究：Strong Static 最終驗證與 Dynamic Allocation 第一輪改良（5% 預算）

寫於 2026-12-15，早於本目錄任何 GPU 結果。全部結果為**探索性**；不修改任何正式 Gate、`src/`、`results/`、
`explore_budget/`、`strong_static/`。分支 `dynamic-refinement`（由 `strong-static-check` b569e5a 建立）。

## 0. Stage 0（CPU，`stage0.py` → `results/stage0.json`）
1. joint:full 偏 K：K 佔全部正的 Fisher 效益 91–92%，同一 head 的 K/V 效益比中位數約 6；前 52 個 slot 有 47–48 個是 K。
2. Head 敏感度跨 seed 穩定：slot Spearman 0.98；前 52 名重疊 42 個；校準文章對半切 0.97–0.98。
3. 兩個 seed、兩半都在前 52 名的 slot 清單在 `stage0.json`（以 L14 K h3、L16 K h0、L17 K h6 最大，合計約 27%）。
4. Dynamic 與 joint:full 的 4-bit cell 只重疊約 7.5%（校準集）。
5. 既有資料可直接重用：U4、U2、Sink+Recent、joint:full、Dynamic Attention 的測試逐題結果。
6. A–F 的遮罩都是新的（A 只在校準集生成過），**全部需要 GPU inference**。

## 1. 固定設定
模型、Bfull 權重、量化器、資料、prompt、壓縮時機、seed 4242/777、BOS 精確、問題與生成 4-bit、batch 6 補滿：全部沿用。
B = `round(0.05·(Na+Lmax)) − Lmax`。cell = (layer, K/V, head, token)，每個方法每個請求 **B×512 個 cell** 為 4-bit
（程式內 assert）。新方法不把名額花在位置 0（BOS 本來就精確）；原 Dynamic 與 Sink+Recent 維持原行為（BOS 可能佔
1 個位置，<1%）。metadata 另外列出。

## 2. 方法
敏感度 S(l,h,m)：`strong_static` 的 Fisher `(g·Δ2)² − (g·Δ4)²`，每個 seed 各自估。
- **A** headkv:fisher（沿用 `sslib`）。
- **B** joint128：joint:full，敏感度表改用 128 篇（原 64 篇 + 64 篇新校準文章）。新文章由 `data.py` 的同一建構流程
  接續產生（calibration 題目池中未用過的段落；與測試集不同 title）。前 64 篇與測試集必須與原檔逐位元相同。
- **C** K-only：原 Attention 的 chunk 排名，K 升 2B 個位置（所有 layer/head），V 不升。
- **D** K/V 75/25：同一排名，K 升 round(1.5B) 個位置，V 升 2B − round(1.5B)。
- **E** Score(l,h,c,m) = A(l,h,c) × S(l,h,m)。A = 4 個 query head 對所屬 KV head（GQA）、題目文字 token 加總後的
  attention，對 chunk 取平均（位置 0 不計）。以 score 由大到小填滿。S 用原 64 篇表（不含位置維度）。
  Fisher 的梯度本身已含「校準題目平均下的 attention 量」，可能重複加權，故在校準集比較三個變體，只選一個：
  - E-raw：A 原值；
  - E-norm：A 在每個 (l,h) 的文章位置內正規化成和為 1（去掉 head 對文章的總 attention 量）；
  - E-chunk：原本的全 head chunk attention × S（不分 head 的位置分數；只作對照）。
- **F** Hybrid：B×256 個 cell 依 joint:full（64 篇表）greedy，其餘 B×256 個依原 Attention chunk 排名、逐位置補
  尚未升級的 cell（重疊不重複計算）。
- 既有對照（測試集直接重用逐題結果）：U2、U4、Sink+Recent、joint:full、Dynamic Attention（皆 5%，U 除外）。

## 3. 校準階段（64 篇，之後凍結）
11 個 arm（joint:full、A、B、Dyn、C、D、E×3、F、SR），兩個 seed，teacher-forced 與生成。需要敏感度的方法用
2-fold：在一半文章上估、另一半評分（B 的 fold 表再加上 64 篇新文章）。測試集用全部文章估的表。
**選擇指標一律是兩 seed 平均 KL（越低越好，沿用上一輪）**；EM/F1 一併回報但不用於選擇。
- E 變體 = E-raw/E-norm/E-chunk 中 KL 最低者。
- 主要 Static = {joint:full, A, B} 中最低。
- 主要新 Dynamic（問題 B）= {C, D, E, F} 中最低。
- 主要 Dynamic（問題 A）= {Dyn, C, D, E, F} 中最低。
不挑 rotation seed：一律分 seed 回報並取平均。

## 4. 測試階段（512 篇，**之前看過的資料** → 探索性）
每題每 seed 一個 batch 6 = A、E、D、C、F、B。全部在同一 batch，時間到時所有方法停在相同的文章前綴（依序號）。
前 8 篇另跑一個 batch（Dyn、joint:full、SR）作重現檢查：預測與 KL 必須與舊結果一致，否則停止重用並查原因。

## 5. 統計與判定
以文章為單位配對 bootstrap 10,000 次，95% CI；兩 seed 先在文章內平均，不當獨立樣本。
主要比較：(1) Dyn − {joint:full, A, B}；(2) {C,D,E,F} − Dyn；(3) 主要 Dynamic − 主要 Static，另列全部成對結果；
(4) 各 Dynamic − U4。判定門檻照任務書問題 A / B，不修改。問題 A 另對三個 Static 各算一次作敏感度分析。

## 6. 成本與停止
- 估計 GPU 分：敏感度 5、校準 22、測試 100、載入約 8，合計約 135（上限 180）；4 張約 35 分鐘。
- 只用連續 60 秒零程序的 GPU，最多 4 張；卡上出現他人程序即退出。
- 第一個 worker 啟動起 45 分鐘停止所有自己啟動的 GPU 程序，用已完成部分分析。不追加實驗。
- 正式啟動前以 1 張卡做 2 篇校準文章的 probe（檢查遮罩 cell 數、逐 head attention 加總等於原 attention、
  throughput），時間另行記錄並計入 GPU 分。
- 不做：Router、CUDA kernel、動態 budget、完整 sweep、第三個 seed。
