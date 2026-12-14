# 探索性分析：精度預算（不影響正式 Gate 判定）

寫於 2026-12-14，早於本目錄任何結果。模型、資料、量化器、prompt、壓縮時機與主實驗相同；不修改 src/、work/、results/、
autopilot/qc-kv/。所有結果一律標記為「探索性」。

## 前提檢查
等原實驗（sweep:128、RESULT.md）完成，確認 Gate A–D 仍是 Inconclusive / Inconclusive / PASS / Inconclusive。
若不一致，停下回報。新程式在 15% 的鎖定配置必須重現主實驗的輸出；sweep 的 5/10/25/40% 也要重現。重現不了就停下回報。

## 預算
0、2.5、5、10、15、20、25、30、40、50、100%。25、40 是原本鎖定的掃描點，沿用。預算定義沿用主實驗：
「4-bit 的 prompt token 比例，含問題區塊」，問題與生成 token 一律 4 bit。0% = uniform 2-bit（文章），100% = uniform 4-bit。

## 方法
- Attention：鎖定變體 text-all-chunk（主要）；另報「每個預算在校準集重選變體」版本。
- Sink+Recent。
- Static Position：鎖定 back（主要）；另報每預算校準集選出的 {front, back, split, even}。
- Static Layer-wise：鎖定 even（主要）；另報每預算校準集選出的層順序。
- Random chunks（E0）：內容無關對照。
- 「最強靜態」= 每個預算在校準集上 EM（平手看 F1、再看 KL）最高的靜態配置。
校準 = 原 64 篇；測試 = 全部 512 篇。CI = 以文章為單位的配對 bootstrap，10,000 次。

## 偶然翻轉的控制
第二個量化雜訊實現（rep2）：同一量化器、同一配置，只換 Hadamard 旋轉的正負號種子。
- 天真 Oracle：在 rep1 上挑每題預算、在 rep1 上評分（含運氣，只當上界參考）。
- 交叉 Oracle：在 rep1 挑、rep2 評分（反向再做一次取平均）。只有這個算「可重現的逐題差異」。
- 隨機配置 Oracle：同樣程序用在 random chunks 上。
- 同一預算兩個 rep 之間「答對↔答錯」翻轉率，作為雜訊基準。

## 固定平均預算的 headroom
目標平均 5、10、15、20、30%。逐題從上面的預算格點挑，限制平均 KV bytes 不超過「全部用同一預算」的平均 bytes。

## 可預測性
推論當下可得的特徵：attention 的 chunk 熵、top-1 / top-5% / top-15% chunk 質量、文章長度、問題長度。
ridge 回歸預測「提高預算的收益」（KL 下降；另做 EM），只在校準集訓練，測試集評估；依預測值分配預算，
與同平均預算的固定分配比較。另附測試集以文章分組的 5-fold 版本（僅作樂觀估計）。

## 事前定的結論門檻（D 題）
「足夠且可預測」需同時成立（平均 15% 預算）：
1. 交叉 Oracle 相對固定分配 EM ≥ +2 分且 CI 下界 > 0；
2. 校準集訓練的預測分配在測試集 EM 增益 CI 下界 > 0。
只成立 1 = 有空間但目前特徵預測不到。1 不成立 = 不值得。

## KV bytes
fake quantization，沒有實際打包。bytes 以 src/export.py 的公式估算（codes、per-token scale、BOS、選擇 metadata），
用實際生成長度。一律寫「估算」。

## 修訂 1（20:2x，xtest 只跑了 7 篇時）
同一遮罩在批次大小 1、2、5 與 6 之下 KL 與預測會不同（prefill、teacher、遮罩都相同）。固定批次大小 6 時，結果與順序、
同批內容無關（4 題實測）。舊程式的最後一批可能不足 6 筆（相同遮罩去重後）。改為每批補滿 6 筆；先前 7 篇移到
work/xtest_unpadded 不用。另加 15% 的 swapped 遮罩（Gchk）作 Gate C 的描述性核對，不改判定。
校準（xcalib）未重跑：只有每題最後一個不足 6 筆的批次受影響。
