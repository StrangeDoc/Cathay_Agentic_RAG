# 旅遊不便險條款問答系統 | Travel Insurance Policy Q&A

Agentic RAG chatbot that answers questions about the 海外旅行不便險條款 PDF.

[English](#english) | [繁體中文](#繁體中文)

---

## English

This is my take-home for Cathay. You ask a question about the travel inconvenience policy, and the agent decides which tool to use, pulls the matching articles and answers with the 條號 and page it used.

### How it works

```mermaid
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
```

I split the PDF by article (條), so each chunk is one 條. Retrieval is BM25 with jieba plus a NumPy vector index, merged with RRF. By default the vectors come from the local `BAAI/bge-small-zh-v1.5` model. The agent runs a ReAct-style loop over a few tools (`search_clauses`, `lookup_article`, `list_exclusions`, `get_claim_documents`, `clarify_question`) and keeps the conversation in memory. From the second turn on, follow-up questions are rewritten into a standalone query before searching. The LLM is any OpenAI-compatible endpoint, or Azure OpenAI if you'd rather use that.

### Setup

You need Python 3.11 or newer.

```bash
git clone https://github.com/StrangeDoc/Cathay_Agentic_RAG.git
cd Cathay_Agentic_RAG
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The policy PDF is already in `data/`, so there's nothing to download for that.

### Try it without API keys

The easiest way to see it run is mock mode. No keys needed, and no model download:

```bash
python -m src.interfaces.cli ingest --mock
python -m src.interfaces.cli ask --mock "班機延誤需要準備哪些文件？"
python -m src.interfaces.cli chat --mock
python -m eval.run --mock
```

If there's no `.env` and no keys set, it falls back to the mock LLM by itself, so plain `ask` or `chat` also works. Mock answers come from a rule-based mock, not a real model, so they're only good for checking that the pipeline runs.

### Using a real LLM

```bash
cp .env.example .env
```

Then open `.env` and fill in `LLM_API_KEY`, and set `LLM_BASE_URL` and `LLM_MODEL` for your provider (OpenAI, or any OpenAI-compatible API). The key fields in `.env.example` are empty on purpose. If you copy it and leave them empty, it just uses the mock LLM, same as having no `.env`. If you're on Azure OpenAI, set `LLM_PROVIDER=azure` and fill in the `AZURE_OPENAI_*` values instead. After that:

```bash
python -m src.interfaces.cli ingest
python -m src.interfaces.cli chat
```

When real keys are set, the first `ingest` without `--mock` downloads `BAAI/bge-small-zh-v1.5` from HuggingFace, so you need internet for that once. With no keys it uses the mock embeddings instead, so nothing is downloaded. Use `chat --trace` to see the agent's steps, or `streamlit run src/interfaces/streamlit_app.py` for the web UI. If you switch between mock, local bge and Azure embeddings, the index notices and rebuilds itself. You can also force it with `ingest --force`.

Retrieval is set in `.env`: `RETRIEVAL_TOP_K=8`, `RETRIEVAL_CANDIDATE_K=20`, `RETRIEVAL_FINAL_K=10`.

### Tests and eval

```bash
pytest
python -m eval.run
```

The eval set is in `eval/dataset.py`, with single questions, multi-turn cases and a couple of edge cases. It scores retrieval hit rate, citation correctness, tool choice and groundedness, and prints a table. `--output` saves the report as JSON. Mock eval scores only tell you the pipeline works, not how good the answers are.

---

## 繁體中文

這是我做的國泰 take-home。針對海外旅行不便險條款的 PDF 提問，agent 會自己決定要用哪個工具，找出相關條文，回答時附上條號和頁碼。

### 架構

架構圖在上面的 mermaid。

我把 PDF 依「條」切開，一個 chunk 就是一條。檢索用 jieba 斷詞的 BM25 加上 NumPy 向量索引，再用 RRF 合併。向量預設用本地的 `BAAI/bge-small-zh-v1.5`。agent 是 ReAct 風格的迴圈，工具有 `search_clauses`、`lookup_article`、`list_exclusions`、`get_claim_documents`、`clarify_question`，對話會記在 memory 裡。從第二輪開始，追問會先改寫成可以單獨查的問題再去檢索。LLM 用任何 OpenAI 相容的 endpoint，想用 Azure OpenAI 也可以。

### 安裝

需要 Python 3.11 以上。

```bash
git clone https://github.com/StrangeDoc/Cathay_Agentic_RAG.git
cd Cathay_Agentic_RAG
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

條款 PDF 已經放在 `data/` 了。

### 不用 API 金鑰先跑跑看

最簡單是用 mock 模式，不用金鑰，也不用下載模型：

```bash
python -m src.interfaces.cli ingest --mock
python -m src.interfaces.cli ask --mock "班機延誤需要準備哪些文件？"
python -m src.interfaces.cli chat --mock
python -m eval.run --mock
```

如果沒有 `.env`、也沒設金鑰，程式會自己退回用 mock LLM，所以直接下 `ask` 或 `chat` 也可以。mock 的回答是規則式的 mock 產生的，不是真的模型，只適合確認整個流程能跑。

### 接真正的 LLM

```bash
cp .env.example .env
```

接著打開 `.env`，填入 `LLM_API_KEY`，並依你用的服務設定 `LLM_BASE_URL` 和 `LLM_MODEL`（OpenAI 或任何 OpenAI 相容的 API 都可以）。`.env.example` 裡的金鑰欄位故意留空，複製後沒填的話會跟沒有 `.env` 一樣用 mock LLM。如果要用 Azure OpenAI，就把 `LLM_PROVIDER=azure`，再填 `AZURE_OPENAI_*` 那幾個值。設好之後：

```bash
python -m src.interfaces.cli ingest
python -m src.interfaces.cli chat
```

有設真正的金鑰時，第一次不加 `--mock` 跑 `ingest` 會從 HuggingFace 下載 `BAAI/bge-small-zh-v1.5`，那一次需要網路。沒有金鑰的話會改用 mock 向量，就不會下載。想看 agent 的步驟可以加 `chat --trace`，要用網頁介面就跑 `streamlit run src/interfaces/streamlit_app.py`。在 mock、本地 bge 和 Azure embedding 之間切換時，索引會自己偵測並重建，也可以用 `ingest --force` 強制重建。

檢索參數在 `.env` 裡：`RETRIEVAL_TOP_K=8`、`RETRIEVAL_CANDIDATE_K=20`、`RETRIEVAL_FINAL_K=10`。

### 測試與評估

```bash
pytest
python -m eval.run
```

評估題組在 `eval/dataset.py`，有單輪、多輪和幾個邊界案例。會算檢索命中率、引用正確性、工具選擇和 groundedness，並印出表格；加 `--output` 可以把報告存成 JSON。mock 的評估分數只能說明流程有跑通，不代表回答品質。

---

## License

MIT
