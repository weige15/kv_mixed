# 探索性研究：Strong Static vs. Question-Conditioned Dynamic（5% 預算）

寫於 2026-12-15，早於本目錄任何 GPU 結果。全部結果為**探索性**，不修改任何正式 Gate、`src/`、`results/`、
`explore_budget/`。分支 `strong-static-check`（由 `explore-budget` 7e5b585 建立）。

## 1. 已有資料能回答什麼（不重跑）
- `explore_budget/work/xtest`：512 篇、兩個 seed（4242、777）、固定 batch 6 的 Attention（text-all-chunk）、Sink+Recent、
  Layer-wise、U4、U2 於 5%；另有 Attention 2.5% 等其他預算。直接重用。
- `explore_budget/work/xcalib`：只有 seed 4242，未補滿 batch。seed 777 的校準資料不存在，本次補跑。
- `~/LM/headroom/MEMO.md`：權重端的經驗是「校準良好的 Static 已取得大部分 headroom」，且 proxy 排名要用真實 KL 驗證。
- `kv_sensitivity`：逐層 KV 敏感度跨任務幾乎相同；逐輸入的逐層配置沒測過。
- `token_kv`：15% 預算下 Attention 顯著勝 Sink+Recent（retrieval）。沒有測 head / K·V 維度的靜態配置。
- `layer_router_oracle`：逐輸入的逐層精度沒有可達到的 headroom。
- **沒有任何現有實驗**回答「head-wise / K·V / joint 靜態配置在 5% 能做到多好」，這是本次要跑的部分。

## 2. 固定設定
模型、權重、量化器、資料、prompt、壓縮時機、BOS 精確、問題與生成 token 4-bit、batch 6 補滿：全部沿用。
預算 B = `worker.budget(article, 0.05)` 個文章 token。一個「cell」= (token, layer, head, K 或 V)，每個靜態配置**恰好**
B×512 個 cell 為 4-bit，與 Attention 的 B×32×8×2 相同，所以 codes 與 scale 的 bytes 完全相同。靜態配置只依賴文章長度
與 B（外加一份與請求無關的固定表）；Attention 每個請求另有約 15 bytes 的 chunk 遮罩（小於一個 cell，不另扣名額）。
新的靜態配置不把名額花在位置 0（BOS 本來就精確）。Attention 與 Sink+Recent 維持原行為（BOS 可能佔 1 個名額，<1%）。

## 3. 候選（共 19 個靜態 + 5 個參照）
敏感度：校準集上對精確 cache 做 backward，`(g·Δ2)² − (g·Δ4)²`（Fisher，teacher 抽樣標籤，每題 2 次）；另一個便宜
proxy 為重建誤差 `‖Δ2‖² − ‖Δ4‖²`。位置分 20 個桶（頭 5、中段 8、尾 7）。每個 seed 各自用自己的 Δ 估計。
- Position（7）：sink {0,3,15,31,63} + recent；校準集平均 attention 位置曲線；Fisher 位置曲線。
- Head-wise（3）：整個 head（K+V）依 Fisher；依重建誤差；(head, K/V) 依 Fisher。
- K/V 非對稱（4）：以 sink3+recent 為底，額外名額 K 佔 100/75/25/0%（50% 就是底本身）。
- Joint（5）：完整表 (l,h,kv,桶) greedy；slot×位置 分解式；(l,kv,桶)；完整表與分解式的幾何平均（收縮）；重建誤差完整表。
- 參照：Sink+Recent、Layer-wise（原鎖定 even）、Attention（原鎖定）、U4、U2。

## 4. 切分與選擇（只用校準 64 篇）
- 2-fold 以文章分組：敏感度表在一半文章上估、在另一半評分。最後給測試集的表用全部 64 篇。
- Screen：24 組、2 seeds，只做 teacher-forced（KL、gold top-1）。靜態候選依兩 seed 平均的 out-of-fold KL 排名，取前 4。
- Gen：前 4 名 + Attention + Sink+Recent 做生成（EM、F1），2 seeds。
- **S1（Best Static）= KL 最低者**；S2 = 前 4 名其餘中 F1 最高者；SPos = KL 最低的 Position 候選（若與 S1/S2 重複取下一名）。
- Rotation 選擇：每個方法在 {4242, 777} 中取校準 KL 較低者。兩個方法的候選 seed 與校準題目完全相同。
  同時分別回報固定 seed 4242、固定 777。

## 5. 驗證階段（測試集 512 篇，已被看過 → 探索性）
每題每 seed 一個 batch：S1、S2、SPos 於 5%，S1 於 10%、25%（只為回答「相同品質的容量」，不是完整 sweep），
以及 Sink+Recent 5% 作為重現檢查（必須與 `xtest` 逐筆相同，否則停下查原因）。依文章序號處理，時間到就停在前綴。

## 6. 統計
以文章為單位配對 bootstrap 10,000 次，95% CI；seed 分開報再報平均。主要差值：Dyn−SR、Dyn−S1、S1−SR、Dyn−U4。
決策規則照任務書的 GO / CONDITIONAL / STOP，不因不顯著就宣稱沒有 headroom。

## 7. GPU 預算與停止條件
- 只用 `nvidia-smi` 上零程序的 GPU，最多 4 張；卡上出現別人的程序就自行退出。
- 從第一個 worker 啟動起 **60 分鐘** wall-clock 後停止所有 GPU 工作（只終止自己啟動的程序），用已完成的部分分析。
- 優先序：敏感度 → screen → gen → 測試。每篇文章完成即存檔，可續跑。
- 不做：Router、神經網路、CUDA kernel、動態 head-wise / budget、channel-wise、新模型或資料、完整 sweep。
