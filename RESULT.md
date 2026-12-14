# Question-conditioned Dynamic Mixed Precision KV Cache：Headroom 驗證結果

```
狀態：未通過（Gate C 通過；Gate A、B、D 為 Inconclusive）
限制一致性：一致（依據：autopilot/qc-kv/spec.md 的一致性檢查；「15% 含問題」與「同篇文章預算相同」的小衝突已用固定文章預算解決）
結論：高精度位置確實取決於問題，但在 15% 預算、prefill 後壓縮的主要設定下，無法證明 attention 動態配置的 Exact Match 勝過最強靜態方法。
```

日期 2026-12-14。以下數字沒有另外註明時，都是測試集（512 篇文章、2,048 題）、EM 百分比或百分點、以文章為單位的 paired bootstrap 10,000 次 95% CI。

## 0. 規格中自行補上的設定
正式全文在 `autopilot/qc-kv/spec.md`（測試前寫定並記雜湊）。重要的幾項：

- **壓縮時機（主要）**：文章先用精確 KV prefill，問題到達後才把文章 KV 壓成 2/4 bit；問題與生成 token 固定 4 bit。
- **次要時機**：沿用舊實驗，量化後重新 prefill 文章。
- **資料**：SQuAD train，多段落組成約 3.6–4.1K token 的文章；每篇 4 題（兩個段落各 2 題）；校準與測試依 Wikipedia 標題切開。
- **預算**：文章的 4-bit token 數每篇固定，最長問題加上它等於 prompt 的 15%。
- **G（主要）**：借用「證據在另一段落」的兩個問題的遮罩；同段落的另外報告。
- **PASS 定義**：差值 ≥ 門檻且 CI 下界 > 0；CI 上界 < 門檻為 FAIL；其餘 Inconclusive。
- **時間與算力**：自訂 6 小時、最多 4 張 GPU。

## 1. 過去實驗核對
找到原始實驗：`~/LM/headroom/token_kv/`（`PLAN.md`、`worker.py`、`posthoc.py`、`RESULT.md`、逐樣本輸出）。六個數字都能在它的輸出裡對上：

| 組 | gold top-1 % |
|---|---|
| Uniform 4-bit | 88.01 |
| Gold Evidence + Question | 86.99 |
| KL Oracle | 84.18 |
| Attention | 82.60 |
| Sink+Recent | 80.09 |
| Uniform 2-bit | 71.55 |

引用時要注意：

- 指標是 teacher forcing 的 **gold top-1**，不是 Exact Match；只有 64 篇、每篇 16 題一起問。
- Attention 變體（最後 256 個 prompt 位置的 query、逐 token top-k、全部層與 head 加總）是在**評估資料上挑的**。
- 87.0 是**事後檢查**，不在原 PLAN 內。
- 設定：Llama-3.1-8B-Instruct；權重是 trellis build `Bfull`（約 3.67 bpw）；KV fake quant（隨機 Hadamard、每 token×KV head 一個 16-bit RMS scale、Lloyd-Max、BOS 精確）；prompt 15% 為 4 bit、生成 token 4 bit；約 3.8K token；時機是量化後整段重跑。

本次沿用模型、權重和量化器。Layer-wise KV（`kv_sensitivity`）、weight、activation、LM head 精度和 MoE routing 是別的實驗，沒有用它們的結論。

## 2. 所有組別結果（主要設定）
| 組 | EM [95% CI] | F1 | gold top-1 | KL | 相對 2-bit 掉分救回（EM） | 答案 chunk 召回 |
|---|---|---|---|---|---|---|
| 精確 KV（參考） | 46.29 [44.04, 48.49] | 69.00 | – | – | – | – |
| A Uniform 4-bit | 45.21 [42.92, 47.46] | 67.71 | 80.82 | 0.027 | 100% | – |
| B Uniform 2-bit | 39.99 [37.74, 42.14] | 62.92 | 77.61 | 0.264 | 0% | – |
| C Sink+Recent（最強靜態 S） | 43.07 [40.77, 45.26] | 64.97 | 78.62 | 0.227 | 59% | 14.6% |
| D Question+Static（back） | 41.85 [39.60, 44.04] | 64.48 | 78.68 | 0.227 | 36% | 14.9% |
| E Question+Random（5 seeds） | 41.46 [39.38, 43.45] | 63.87 | 78.07 | 0.229 | 28% | 15.4%（seed 0） |
| F Question+Attention | 43.70 [41.41, 45.90] | 66.78 | 80.17 | 0.048 | 71% | 99.6% |
| G Swapped（他段落） | 39.23 [37.04, 41.38] | 62.48 | 77.20 | 0.222 | −15% | 11.2% |
| G 同段落交換 | 43.90 [41.55, 46.14] | 66.52 | 80.37 | 0.058 | 75% | 92.4% |
| H Gold Evidence Heuristic | 45.12 [42.77, 47.41] | 68.09 | 81.27 | 0.081 | 98% | 100% |
| I Static Layer-wise（even） | 43.26 [40.97, 45.51] | 65.12 | 78.69 | 0.217 | 63% | 14.5% |
| 舊實驗 attention 規則（診斷） | 44.09 [41.70, 46.34] | 67.42 | 79.93 | 0.079 | 79% | 75.3% |

![各組 EM](results/fig1_arms.png)

量化確實影響第一個回答 token：A、B 兩組在 100% 的題目上，第一個 token 的 log-prob 都和精確 KV 不同。

## 3. Gate 判定（主要，事先鎖定）
| Gate | 配對差 | 門檻 | EM 差 [95% CI] | 判定 |
|---|---|---|---|---|
| A 有沒有空間 | H − D | 5 | +3.27 [+1.56, +5.03] | **Inconclusive** |
| B 動態是否有效 | F − S（C） | 2 | +0.63 [−1.12, +2.49] | **Inconclusive** |
| C 是否需要依問題分配 | F − G | 2 | +4.47 [+2.86, +6.15] | **PASS** |
| D 還有沒有改良空間 | H − F | 2 | +1.42 [+0.05, +2.73] | **Inconclusive** |

![Gate](results/fig2_gates.png)

- **Gate A 的門檻在這個設定下幾乎碰不到**：整個 4-bit 與 2-bit 的差距只有 5.22 分，D 到 A 只有 3.36 分。這是門檻與壓縮時機的關係，門檻沒有改。
- **F 對其他對照**：F − D = +1.86 [+0.10, +3.66]；F − E = +2.25 [+0.80, +3.71]；F − I = +0.44 [−1.22, +2.15]。
- **次要指標**：F − S 在 F1 是 +1.81 [+0.46, +3.17]、gold top-1 +1.55 [+0.79, +2.28]、KL −0.18。這些較好，但事先指定的主要指標是 EM，不能用它們改判。

## 4. Question Swap
| 借來遮罩的問題 | 自己的遮罩 EM | 交換後 EM | 差 [95% CI] | KL 自己 → 交換 | 遮罩 Jaccard | 交換後答案召回 |
|---|---|---|---|---|---|---|
| 證據在另一段落 | 43.70 | 39.23 | +4.47 [+2.86, +6.15] | 0.048 → 0.222 | 0.318 | 11.4% |
| 證據在同一段落 | 43.70 | 43.90 | −0.20 [−1.32, +0.93] | 0.048 → 0.058 | 0.677 | 92.4% |

逐題看（另一段落）：只有自己的遮罩答對 11.1%，只有交換的答對 6.6%。所有有序配對都納入，沒有挑樣本。

![交換](results/fig3_swap.png)
![熱力圖](results/fig5_heatmap.png)

熱力圖是測試集前三篇（按編號，不按結果挑）。**F 在全部 2,048 題都保留開頭兩個 chunk 和最後一個 chunk**，另有一些和問題無關的固定位置。所以 F 實際上是「固定位置保護 + 依問題挑證據段落」。

## 5. 高精度預算與品質（前 128 篇，探索性）
| 4-bit 預算 | 5% | 10% | 15% | 25% | 40% |
|---|---|---|---|---|---|
| C Sink+Recent EM | 42.58 | 42.77 | 44.34 | 45.31 | 46.68 |
| D Static EM | 41.02 | 42.38 | 43.36 | 44.92 | 45.90 |
| E Random EM | 41.21 | 40.43 | 42.38 | 44.34 | 44.92 |
| F Attention EM | 47.27 | 46.68 | 44.53 | 45.70 | 46.09 |
| H Heuristic EM | 45.12 | 46.48 | 45.51 | 48.24 | 48.44 |
| I Layer-wise EM | 41.02 | 45.51 | 45.31 | 43.75 | 43.75 |
| F − C [95% CI] | +4.7 [+0.8, +8.6] | +3.9 [0.0, +7.8] | +0.2 [−3.5, +3.9] | +0.4 [−3.1, +3.9] | −0.6 [−3.9, +2.7] |
| C KL / F KL | 0.256 / 0.084 | 0.239 / 0.057 | 0.229 / 0.051 | 0.204 / 0.048 | 0.165 / 0.043 |
| 估算 KV MiB | 65.4 | 68.4 | 71.3 | 77.2 | 85.9 |

同一批文章的參考值：Uniform 4-bit EM 46.88（121.0 MiB），Uniform 2-bit 40.82（62.9 MiB）。

![預算](results/fig4_budget.png)

- 動態的優勢看起來集中在低預算（5%），預算越高靜態越追上。這只有 128 篇、多重比較未校正、各預算沿用 15% 選出的規則，**是下一步的假設，不是結論**。
- EM 曲線有 ±2–3 分的雜訊（F 在 5% 高於 15%）；KL 曲線是單調的。
- 逐樣本逐預算的 EM、F1、KL、4-bit token 數與估算 bytes：`results/raw_sweep.csv`。

## 6. 次要：舊實驗的壓縮時機（部分，只作描述）
依指示在 57/512 篇停止（編號 0–56，按處理順序，不按結果挑）。G 只用一個他段落 donor，E 只用一個 seed。

| 組 | re-prefill EM | 同 57 篇、主要時機 EM |
|---|---|---|
| A 4-bit | 48.7 | 48.2 |
| B 2-bit | 12.3 | 40.4 |
| C Sink+Recent | 22.8 | 43.9 |
| D Static | 16.2 | 44.3 |
| E Random | 21.1 | 39.5 |
| F Attention | 47.4 | 43.9 |
| G Swapped | 37.7 | 39.9 |
| H Heuristic | 26.3 | 45.6 |
| I Layer-wise | 25.0 | 48.2 |

同一套 Gate 規則的描述值：A +10.1 [+4.8, +15.8]、B +24.6 [+17.5, +31.6]、C +9.6 [+3.9, +15.4]、D −21.1 [−27.2, −14.9]。**不取代主要判定。**

- 這個時機下 2-bit 的傷害大得多，F 幾乎回到 4-bit 水準。結論對壓縮時機非常敏感。
- F 遠勝 H，直接說明 H 不是理想配置的上限。可能原因是 F 固定保護了開頭的 attention sink，而 H 沒有；這**沒有驗證**。
- 這個時機需要在看到問題後重新 prefill 整篇文章，部署上很貴。

## 7. 與 Gold Evidence Heuristic 的差距
H 的定義（正式版 H:back）：問題、答案 chunk、證據段落保留 4 bit，剩餘預算用 D 的規則（文章後段）。它是參考組，**不是最佳精度配置的理論上限**。

- 主要設定：H − F = +1.42 [+0.05, +2.73]；H 和 Uniform 4-bit 幾乎相同（45.12 與 45.21）。
- H − D = +3.27；H − C = +2.05 [+0.20, +3.91]。
- 校準集上四種填法的 H 相差到 3.5 分（43.0–46.5），見 `results/calib_H_variants.csv`。

## 8. 記憶體（測試集每題平均，估算）
| 項目 | MiB |
|---|---|
| 混合 15%：KV code | 67.4 |
| scale（每 token×head 16-bit；沒有 zero-point） | 3.66 |
| 額外保留的高精度 KV（BOS，bf16） | 0.11 |
| 遮罩 metadata | < 0.001 |
| **混合 15% 合計** | **71.2** |
| Uniform 4-bit 合計 | 120.9 |
| Uniform 2-bit 合計 | 62.8 |
| 精確 bf16 | 468.6 |
| 暫存：問題到達前的全精度文章 KV（F、G 需要） | 464.7 |
| 暫存：問題列的 attention 分數 | 9.4 |

- prompt 的 4-bit 比例平均 14.9%（最大 15.0%）。含生成 token 的平均 code bits 是 2.30，加上 scale、BOS、metadata 是 2.43。
- **F 的部署代價**：要把 464.7 MiB 的全精度文章 KV 保留到問題出現，再把問題跑兩次。靜態方法（C、D、I、uniform）可以邊 prefill 邊壓縮。F 省到的只有之後的儲存量。
- 這些是公式估算，不是實際配置的記憶體；fake quantization 不代表任何加速。

## 9. 四個研究問題
- **Q1 有沒有可利用的輸入相依性？有。** 換成他段落問題的遮罩，EM 掉 4.47 分、KL 從 0.048 升到 0.222；同段落交換幾乎沒差。
- **Q2 同容量下動態是否贏過最強靜態？沒有證明。** F − C = +0.63 [−1.12, +2.49]。樣本不足以排除有 2 分的差距，也不能說沒有。
- **Q3 同一篇文章、不同問題，改配置能否提升品質？相對於用錯問題的配置，能**（Gate C PASS）。這不等於動態勝過靜態（見 Q2）。用錯的配置（39.2）比任何靜態混合方法差。
- **Q4 Attention 離 Gold Evidence 還有多少？主要設定下很小。** H − F = +1.42，Uniform 4-bit − F = 1.5 分左右；F 的答案 chunk 召回已達 99.6%。次要時機下 H 反而遠低於 F，所以 H 不能當上限。

**建議**：以 EM 和 15% 預算的主要設定，不足以支持直接訓練 selector。若要繼續，先把低預算（≤10%）和壓縮時機當成事先登記的新假設做確認實驗。

## 10. 限制與未驗證的假設
- 主要壓縮時機是我選的；它和舊實驗不同，結果對此很敏感（第 6 節只有部分資料）。
- 單一模型、單一合成資料集（SQuAD 多段落）、約 4K token、英文短答。
- 精確 KV 的 EM 只有 46%（F1 69%）：回答常比標準答案長，EM 偏嚴、雜訊大。prompt 沒有為此調整。
- D 和 S 在 64 篇校準集上用很吵的 EM 選出；C 與 D 打平，靠 F1 決定 S = C。
- 舊實驗的 KL oracle 沒有在本次重做。
- 雜湊鎖定了 spec、evaluator、資料、資料程式、config；**`worker.py`、`masks.py`、`engine.py` 沒有鎖定**。
- 監看進度時看過幾行測試文章輸出，之後沒有依此改任何方法或門檻。
- 曾把校準的 H − D 誤報為 +1.6（用了 H:split），正確是 −2.0，紀錄已更正。
- 程式沒有經過獨立 code review（Codex 審查因沙箱錯誤沒有讀到任何檔案）。

## 11. 重現
依賴 `~/LM/headroom/`（`joint_gt.py`、`builds/Bfull/dense.pt`）和 `~/LM/.venv`；畫圖另需 matplotlib。

```
cd src
python data.py
./launch.sh calib 3 && ./launch.sh greedy 1
python choose.py candidates && ./launch.sh calib_layer 4 && python choose.py final
python3 launcher.py test:512 reprefill:512 sweep:128   # re-prefill 本次停在 57
python evaluate.py && python export.py && python figures.py
```

原始數據：`results/raw_test.csv`、`raw_sweep.csv`、`calib_H_variants.csv`、`summary.json`、`extra.json`、`config.json`、`calib_table.json`。過程紀錄：`autopilot/qc-kv/log.md`。
