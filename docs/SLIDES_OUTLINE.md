# 簡報大綱 | Presentation Outline

根據作業要求的五個簡報章節，以下是建議的內容大綱和截圖/數據來源。

---

## 1. 系統架構 (System Architecture)

### Agent 架構

**重點說明：**
- ReAct (Reasoning + Acting) 風格的 Agent
- 明確的思考 → 行動 → 觀察循環
- 自主決策：工具選擇、查詢改寫、答案驗證

**截圖來源：**
- README.md 中的 Mermaid 架構圖
- 執行 `--trace` 模式的截圖

**程式碼參考：**
```
src/agent/planner.py  # AgentPlanner 類別
```

### 決策機制

**重點說明：**
- LLM 分析問題 → 決定工具
- 複合問題自動分解（如 Q4：班機延誤 + 行李未送達）
- 模糊問題請求澄清（如 Q5：班機取消）
- Groundedness 自我檢查

**流程圖建議：**
```
用戶問題 → 分析 → [單一/複合/模糊] → 工具選擇 → 檢索 → 驗證 → 回答
```

### 工具設計

| 工具名稱 | 用途 | 範例情境 |
|---------|------|---------|
| `search_clauses` | 語意搜尋條款 | 一般性問題 |
| `lookup_article` | 查詢特定條號 | 「第30條是什麼？」 |
| `list_exclusions` | 列出不保事項 | 「什麼不理賠？」 |
| `get_claim_documents` | 查詢理賠文件 | 「需要什麼文件？」 |
| `clarify_question` | 請求澄清 | 問題模糊時 |

**程式碼參考：**
```
src/agent/tools.py  # AgentTools 類別
```

### 執行流程

**以 Q4 為例展示多步驟執行：**
1. 分析：複合問題，需要查詢班機延誤 + 行李延誤
2. 工具1：search_clauses("班機延誤")
3. 工具2：search_clauses("行李延誤")
4. 工具3：get_claim_documents()
5. 整合回答並標註來源

---

## 2. 資料與檢索設計 (Data & Retrieval Design)

### Chunking 策略

**重點說明：**
- 以「條」為分塊單位，保留法律文件結構
- 保留完整的條款內容，不切割語意

**Metadata 設計：**
```python
{
    "chunk_id": "article_30",
    "article_number": 30,
    "article_title": "班機延誤保險承保範圍",
    "chapter": "個人海外旅行不便保險",
    "chapter_number": 3,
    "coverage_type": "班機延誤",  # 用於過濾
    "pages": [9],
    "is_exclusion": False,         # 不保事項標記
    "is_claim_doc": False          # 理賠文件標記
}
```

**程式碼參考：**
```
src/ingestion/chunker.py  # InsuranceDocumentChunker
```

### 檢索策略

**混合檢索 (Hybrid Search)：**

| 方法 | 優勢 | 權重 |
|-----|------|------|
| BM25 | 精確詞彙匹配（條號、專有名詞） | 0.4 |
| Vector | 語意相似（同義詞、相關概念） | 0.6 |

**Reciprocal Rank Fusion (RRF)：**
```
score = w_bm25 × (1/(k + rank_bm25)) + w_vec × (1/(k + rank_vec))
```

**Metadata 過濾：**
- coverage_type：針對特定保障項目
- is_exclusion：不保事項查詢
- is_claim_doc：理賠文件查詢

**程式碼參考：**
```
src/retrieval/hybrid.py   # HybridRetriever
src/retrieval/bm25.py     # BM25Retriever (jieba 分詞)
```

### Prompt 設計

**System Prompt 結構：**
```
1. 角色設定：專業保險條款助理
2. 規則：只根據檢索內容回答、必須引用來源
3. 工具說明：可用工具列表
4. 回答格式：簡要回答 + 詳細內容 + 引用來源
5. 對話上下文：已討論的主題
```

**Tool Selection Prompt：**
- JSON 格式輸出
- 包含思考過程（thought）
- 支援問題分解（decomposed_queries）

---

## 3. 範例 QA (Example Q&A)

### 系統回答展示

**建議格式（每個問題）：**

```
📝 問題：什麼情況下可以申請旅遊延誤賠償？

💭 Agent 執行過程：
1. [Think] 這是關於班機延誤理賠條件的問題
2. [Tool] search_clauses(query="班機延誤 申請 理賠條件")
3. [Observe] 找到 3 個相關條款：第30條、第31條、第32條
4. [Answer] 生成回答

✅ 回答：
根據第三十條規定，以下情況可以申請班機延誤理賠：
- 以乘客身分搭乘定期航班
- 班機較預定出發時間延誤四小時以上
- 保險期間內最多給付二次事故

📄 來源：第30條 班機延誤保險承保範圍 (p.9)
```

### 範例問題截圖來源

執行以下指令取得截圖：
```bash
# CLI 模式（含 trace）
python -m src.interfaces.cli chat --trace

# 或使用 Streamlit UI
streamlit run src/interfaces/streamlit_app.py
```

### 多輪對話展示

**展示追問能力：**
```
用戶：班機延誤可以理賠嗎？
助理：[回答並引用第30條]

用戶：需要什麼文件？（追問）
助理：[回答並引用第32條]
↑ 注意：Agent 知道用戶在問班機延誤的理賠文件
```

---

## 4. 測試與評估 (Testing & Evaluation)

### 測試數據來源

執行評估：
```bash
# 完整評估
python -m eval.run --output eval/results/report.json

# 使用 Mock（無 API）
python -m eval.run --mock --output eval/results/mock_report.json
```

### 評估指標

| 指標 | 說明 | 目標 |
|-----|------|------|
| Retrieval Hit Rate | 檢索到預期條款的比例 | > 0.8 |
| Citation Correctness | 正確引用條款的比例 | > 0.8 |
| Tool Choice Correct | 選擇正確工具的比例 | > 0.7 |
| Groundedness | 答案有根據的程度 | > 0.8 |
| Latency | 回應時間（秒） | < 10s |

### 測試案例分類

| 類別 | 數量 | 說明 |
|-----|------|------|
| 給定問題 (Q1-Q5) | 5 | 作業指定的測試問題 |
| 追加情境 | 8 | 展示 Agent 能力 |
| 多輪對話 | 2 | 追問能力測試 |
| 邊界案例 | 2 | 超出範圍、不保事項 |

**程式碼參考：**
```
eval/dataset.py   # 測試案例定義
eval/metrics.py   # 評估指標計算
eval/run.py       # 評估執行
```

### 單元測試

```bash
# 執行所有測試
pytest

# 執行特定測試
pytest tests/test_chunker.py -v
pytest tests/test_retriever.py -v
pytest tests/test_agent.py -v
```

---

## 5. 目前限制與改進方向 (Limitations & Improvements)

### 目前限制

1. **檢索精度**
   - 長問題可能檢索到不相關內容
   - 改進：加入 Cross-encoder Reranking

2. **答案品質**
   - 複雜問題可能遺漏部分資訊
   - 改進：增強 Groundedness 檢查

3. **效能**
   - 首次查詢需要載入索引
   - 改進：預熱機制、快取策略

4. **多文件**
   - 目前僅支援單一文件
   - 改進：支援多份條款比較

### 改進方向

| 優先序 | 改進項目 | 預期效果 |
|-------|---------|---------|
| 高 | Cross-encoder Reranking | 提升檢索精度 10%+ |
| 高 | Streaming Response | 改善使用體驗 |
| 中 | Query Caching | 減少重複計算 |
| 中 | 多文件支援 | 支援跨產品比較 |
| 低 | Fine-tuned Embedding | 領域最佳化 |

### 技術債

- [ ] 加入更完整的錯誤處理
- [ ] 增加日誌記錄細節
- [ ] 加入 rate limiting 保護
- [ ] 建立 CI/CD pipeline

---

## 附錄：簡報製作建議

### 建議結構

1. **封面** (1 頁)
2. **系統架構** (3-4 頁)
3. **資料與檢索設計** (3-4 頁)
4. **範例 QA** (3-5 頁)
5. **測試與評估** (2-3 頁)
6. **限制與改進** (1-2 頁)
7. **Q&A** (1 頁)

### 截圖清單

- [ ] 系統架構圖（README Mermaid）
- [ ] CLI 執行畫面（含 trace）
- [ ] Streamlit UI 畫面
- [ ] 評估報告輸出
- [ ] pytest 測試結果

### Demo 準備

1. 確保 `.env` 設定正確
2. 預先執行 `ingest` 建立索引
3. 準備 5 個作業問題的回答截圖
4. 準備 1-2 個額外情境展示 Agent 能力
5. 準備多輪對話展示
