# 旅遊不便險條款問答系統 | Travel Insurance Policy Q&A System

<div align="center">

**Agentic RAG Chatbot for Travel Inconvenience Insurance Policy**

[English](#english) | [繁體中文](#繁體中文)

</div>

---

## English

An intelligent chatbot that answers questions about travel inconvenience insurance policies using Agentic RAG (Retrieval-Augmented Generation) techniques. The system autonomously selects tools, adjusts retrieval strategies, and generates answers with source citations.

### Architecture

\`\`\`mermaid
graph TB
    subgraph User Interface
        CLI[CLI Interface]
        UI[Streamlit Web UI]
    end
    
    subgraph Agent Layer
        Planner[Agent Planner<br/>ReAct Loop]
        Memory[Conversation<br/>Memory]
        Tools[Agent Tools]
    end
    
    subgraph Retrieval Layer
        Hybrid[Hybrid Retriever]
        BM25[BM25<br/>Chinese Tokenization]
        Vector[Vector Store<br/>NumPy cosine index]
    end
    
    subgraph Data Layer
        Chunker[Structure-aware<br/>Chunker]
        PDF[PDF Parser]
        Doc[(Insurance<br/>Policy PDF)]
    end
    
    CLI --> Planner
    UI --> Planner
    Planner --> Memory
    Planner --> Tools
    Tools --> Hybrid
    Hybrid --> BM25
    Hybrid --> Vector
    BM25 --> Chunker
    Vector --> Chunker
    Chunker --> PDF
    PDF --> Doc
    
    subgraph LLM Provider
        Azure[Azure OpenAI]
        OpenAI[OpenAI-compatible]
    end
    
    Planner --> Azure
    Planner --> OpenAI
    Vector --> Azure
    Vector --> OpenAI
\`\`\`

### Features

- **Agentic RAG**: Autonomous tool selection and multi-step reasoning
- **Hybrid Retrieval**: BM25 (with jieba Chinese tokenization) + Vector search
- **Structure-aware Chunking**: Preserves insurance policy structure (章/條)
- **Multi-turn Dialogue**: Conversation memory for follow-up questions
- **Citation Tracking**: Every answer cites specific articles and pages
- **Execution Trace**: Full transparency into agent decision-making

### Quick Start

\`\`\`bash
# 1. Clone and setup
git clone <repo-url>
cd agentic-rag-chatbot

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API keys
cp .env.example .env
# Edit .env with your Azure OpenAI or OpenAI credentials

# 5. Index the document (first time only)
python -m src.interfaces.cli ingest

# 6. Start chatting!
python -m src.interfaces.cli chat

# Or launch web UI
streamlit run src/interfaces/streamlit_app.py
\`\`\`

### Commands

| Command | Description |
|---------|-------------|
| \`python -m src.interfaces.cli ingest\` | Index the PDF document |
| \`python -m src.interfaces.cli ingest --force\` | Delete and rebuild the index |
| \`python -m src.interfaces.cli ingest --mock\` | Build the index with mock embeddings (no API, no model download) |
| \`python -m src.interfaces.cli chat\` | Start interactive CLI chat |
| \`python -m src.interfaces.cli chat --trace\` | Chat with execution trace |
| \`python -m src.interfaces.cli chat --mock\` | Chat with mock LLM (no API) |
| \`python -m src.interfaces.cli ask "question"\` | Ask a single question |
| \`streamlit run src/interfaces/streamlit_app.py\` | Launch web UI |
| \`python -m eval.run\` | Run evaluation |
| \`python -m eval.run --mock\` | Run evaluation with mock LLM |
| \`pytest\` | Run tests |

### Project Structure

\`\`\`
├── data/                     # Data directory
│   └── 海外旅行不便險條款-2.pdf  # Insurance policy document
├── src/
│   ├── config.py            # Configuration management
│   ├── llm/                 # LLM provider abstraction
│   │   ├── provider.py      # Azure/OpenAI providers
│   │   └── mock.py          # Mock provider for testing
│   ├── ingestion/           # Document processing
│   │   ├── pdf_parser.py    # PDF text extraction
│   │   └── chunker.py       # Structure-aware chunking
│   ├── retrieval/           # Retrieval system
│   │   ├── bm25.py          # BM25 with Chinese tokenization
│   │   ├── vector_store.py  # NumPy vector index (local bge embeddings)
│   │   └── hybrid.py        # Hybrid retrieval (RRF)
│   ├── agent/               # Agent system
│   │   ├── planner.py       # ReAct agent loop
│   │   ├── tools.py         # Agent tools
│   │   └── memory.py        # Conversation memory
│   └── interfaces/          # User interfaces
│       ├── cli.py           # Command-line interface
│       └── streamlit_app.py # Web UI
├── eval/                    # Evaluation framework
│   ├── dataset.py           # Test cases
│   ├── metrics.py           # Evaluation metrics
│   └── run.py               # Evaluation runner
├── tests/                   # Test suite
├── docs/
│   └── SLIDES_OUTLINE.md    # Presentation outline
└── requirements.txt
\`\`\`

### Design Decisions

1. **Chunking Strategy**: Articles (條) as primary units to preserve legal structure
2. **Hybrid Retrieval**: BM25 for exact matches + vector for semantic similarity
3. **Agent Architecture**: ReAct-style with explicit reasoning steps
4. **Tools Design**: Domain-specific tools for insurance queries
5. **LLM Provider**: Azure OpenAI primary with OpenAI fallback

### Agent Flow

1. **Follow-up rewriting**: from the second turn on, the latest question is rewritten with the conversation history into a standalone query before any retrieval (e.g. 「那需要準備哪些文件？」 after a flight-delay question becomes 「班機延誤需要準備哪些文件？」). Retrieval and tool choice are redone on the rewritten query, so a follow-up never just reuses the previous turn's clauses. The rewrite shows up as a \`rewrite\` step in the execution trace.
2. **Ambiguity check**: questions that can map to several coverages (e.g. 「班機取消」 → 班機延誤 第30條, 旅程取消 第27條, 旅程更改 第33條) get a clarification that lists the candidate coverages with citations, instead of a guess. The clarification is asked once; the user's next answer is resolved with the history.
3. **Tool selection and decomposition**: compound questions are split into standalone sub-questions and each sub-question gets its own tool call (e.g. coverage search plus \`get_claim_documents\`).
4. **Coverage and document guarantees**: every coverage named in the question gets coverage-filtered retrieval, and when the question asks about documents or how to claim, \`get_claim_documents\` is called for each coverage so the claim-document article (e.g. 第32條, 第38條, 第43條) is always in the context. Claim-document and exclusion articles are matched to their coverage by article number.
5. **Evidence merge**: results of all tool calls are merged round-robin, de-duplicated and capped, then the answer is generated and checked for groundedness.

### Retrieval Settings

| Variable | Default | Meaning |
|----------|---------|---------|
| \`RETRIEVAL_TOP_K\` | 8 | Chunks returned by each retrieval tool call |
| \`RETRIEVAL_CANDIDATE_K\` | 20 | Candidates fetched from BM25 and from vector search before RRF fusion |
| \`RETRIEVAL_FINAL_K\` | 10 | Maximum unique chunks passed to the answer prompt |

### Chunking Notes

- An article heading is only recognised at the start of a line, and article numbers must increase. In-text cross-references such as 「因第三十九條第一項第一款所列事故…」 stay inside their article, so the policy yields exactly 82 chunks (第1條–第82條) with unique ids.
- Printed page numbers at the bottom of each page are removed before chunking.

### Mock Mode

\`--mock\` runs the full pipeline offline: parsing, chunking, BM25, the agent loop, follow-up rewriting, tool routing and the trace are the real code paths. The mock LLM is rule-based and deterministic: it routes tools with keyword rules on the extracted question, rewrites follow-ups with the coverage from the previous user turn, and builds its answer only from the retrieved evidence. Mock embeddings are hashed character bigrams (lexical, not semantic). Mock answers and mock eval scores are for demos and tests only, not quality results.

### Rebuilding the Index

The vector index records which embedding model built it. If you switch between \`--mock\`, local bge and Azure embeddings, the old index is detected and rebuilt automatically. After pulling chunker changes, rebuild once: \`python -m src.interfaces.cli ingest --force\` (or delete \`data/vectorstore/\` and \`data/bm25_index.pkl\`).

### Limitations & Future Improvements

- [ ] Add cross-encoder reranking for better precision
- [ ] Implement streaming responses for better UX
- [ ] Add query caching for repeated questions
- [ ] Support multi-document comparison
- [ ] Add structured output validation

---

## 繁體中文

一個使用 Agentic RAG（檢索增強生成）技術的智能聊天機器人，專門回答旅遊不便險條款相關問題。系統能自主選擇工具、調整檢索策略，並生成具有來源依據的回答。

### 系統架構

參見上方 Mermaid 圖表。

### 特色功能

- **Agentic RAG**：自主選擇工具與多步驟推理
- **混合檢索**：BM25（使用 jieba 中文分詞）+ 向量搜尋
- **結構感知分塊**：保留保險條款結構（章/條）
- **多輪對話**：對話記憶支援追問
- **引用追蹤**：每個回答都引用具體條款與頁碼
- **執行軌跡**：完整呈現 Agent 決策過程

### 快速開始

\`\`\`bash
# 1. 複製專案並進入目錄
git clone <repo-url>
cd agentic-rag-chatbot

# 2. 建立虛擬環境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. 安裝相依套件
pip install -r requirements.txt

# 4. 設定 API 金鑰
cp .env.example .env
# 編輯 .env，填入您的 Azure OpenAI 或 OpenAI 金鑰

# 5. 建立索引（首次執行）
python -m src.interfaces.cli ingest

# 6. 開始對話！
python -m src.interfaces.cli chat

# 或啟動網頁介面
streamlit run src/interfaces/streamlit_app.py
\`\`\`

### 指令說明

| 指令 | 說明 |
|------|------|
| \`python -m src.interfaces.cli ingest\` | 索引 PDF 文件 |
| \`python -m src.interfaces.cli ingest --force\` | 刪除並重建索引 |
| \`python -m src.interfaces.cli ingest --mock\` | 使用模擬向量建立索引（無需 API、無需下載模型） |
| \`python -m src.interfaces.cli chat\` | 啟動互動式 CLI 對話 |
| \`python -m src.interfaces.cli chat --trace\` | 對話並顯示執行軌跡 |
| \`python -m src.interfaces.cli chat --mock\` | 使用模擬 LLM（無需 API） |
| \`python -m src.interfaces.cli ask "問題"\` | 詢問單一問題 |
| \`streamlit run src/interfaces/streamlit_app.py\` | 啟動網頁介面 |
| \`python -m eval.run\` | 執行評估 |
| \`python -m eval.run --mock\` | 使用模擬 LLM 執行評估 |
| \`pytest\` | 執行測試 |

### 設計決策

1. **分塊策略**：以「條」為主要單位，保留法律文件結構
2. **混合檢索**：BM25 負責精確匹配，向量搜尋負責語意相似
3. **Agent 架構**：採用 ReAct 風格，包含明確的推理步驟
4. **工具設計**：針對保險查詢設計的領域專用工具
5. **LLM 提供者**：以 Azure OpenAI 為主，OpenAI 為備援

### Agent 流程

1. **追問改寫**：從第二輪開始，系統會先根據對話紀錄把最新問題改寫成可單獨檢索的完整問題（例如延誤問題之後的「那需要準備哪些文件？」會改寫為「班機延誤需要準備哪些文件？」），再重新選擇工具與檢索，不會沿用上一輪的條款。執行軌跡中會顯示 \`rewrite\` 步驟。
2. **模糊問題澄清**：可能對應多個保障項目的問題（例如「班機取消」可能是班機延誤第30條、旅程取消第27條或旅程更改第33條）會列出相關保障與條款並請用戶澄清，同一個問題只會詢問一次。
3. **工具選擇與問題分解**：複合問題會分解成可單獨檢索的子問題，每個子問題各自呼叫工具（例如保障條款搜尋加上 \`get_claim_documents\`）。
4. **保障與文件保證**：問題中提到的每個保障項目都會做限定保障類型的檢索；若問題詢問文件或如何申請理賠，會針對每個保障項目呼叫 \`get_claim_documents\`，確保理賠文件條款（例如第32條、第38條、第43條）一定出現在上下文中。理賠文件與不保事項條款依條號對應到所屬保障項目。
5. **證據合併**：各工具結果以輪流方式合併、去重並限制數量後生成回答，再做依據檢查。

### 檢索參數

| 變數 | 預設值 | 說明 |
|------|--------|------|
| \`RETRIEVAL_TOP_K\` | 8 | 每次工具呼叫回傳的條款數 |
| \`RETRIEVAL_CANDIDATE_K\` | 20 | RRF 融合前 BM25 與向量搜尋各自取回的候選數 |
| \`RETRIEVAL_FINAL_K\` | 10 | 傳給回答 prompt 的最多條款數 |

### 分塊說明

- 只有出現在行首、且條號遞增的「第X條」才會被視為條文標題；條文中的交互引用（例如「因第三十九條第一項第一款所列事故…」）會留在原條文內，因此整份條款恰好切成 82 個 chunk（第1條至第82條），id 不重複。
- 每頁底部的頁碼會在分塊前移除。

### 模擬模式

\`--mock\` 可在離線狀態下執行完整流程：PDF 解析、分塊、BM25、Agent 迴圈、追問改寫、工具路由與執行軌跡都是正式程式碼。模擬 LLM 以規則運作且結果固定：依問題關鍵字選擇工具、用上一輪用戶問題中的保障項目改寫追問，並只根據檢索到的條款組成回答。模擬向量為字元雙字組雜湊（字面相似，非語意）。模擬回答與模擬評估分數僅供展示與測試，不代表實際品質。

### 重建索引

向量索引會記錄建立時使用的 embedding 模型；在 \`--mock\`、本地 bge 與 Azure embedding 之間切換時，系統會偵測並自動重建。更新分塊程式後請重建一次：\`python -m src.interfaces.cli ingest --force\`（或刪除 \`data/vectorstore/\` 與 \`data/bm25_index.pkl\`）。

### 限制與改進方向

- [ ] 加入交叉編碼器重排序以提升精確度
- [ ] 實作串流回應改善使用體驗
- [ ] 加入查詢快取處理重複問題
- [ ] 支援多文件比較
- [ ] 加入結構化輸出驗證

---

## License

MIT

## TODO for Candidate

以下是建議的個人化項目，請在面試前完成：

- [ ] 實際測試所有範例問題並記錄結果
- [ ] 調整 prompts 以改善回答品質
- [ ] 加入您自己的測試情境
- [ ] 製作簡報（參考 \`docs/SLIDES_OUTLINE.md\`）
- [ ] 準備 demo 展示
