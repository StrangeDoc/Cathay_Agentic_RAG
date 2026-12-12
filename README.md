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
        Vector[Vector Store<br/>ChromaDB]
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
│   │   ├── vector_store.py  # ChromaDB vector store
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
