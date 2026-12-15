import json
import sys
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
import streamlit as st
from src.agent import AgentPlanner, AgentTools, ConversationMemory
from src.config import get_settings
from src.ingestion import InsuranceDocumentChunker
from src.llm import MockLLMProvider, get_llm_provider
from src.retrieval import HybridRetriever
from src.utils import setup_logging

def init_session_state():
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'agent' not in st.session_state:
        st.session_state.agent = None
        st.session_state.retriever = None
        st.session_state.initialized = False
    if 'show_trace' not in st.session_state:
        st.session_state.show_trace = True
    if 'pdf_path' not in st.session_state:
        st.session_state.pdf_path = ''
    if 'chunk_count' not in st.session_state:
        st.session_state.chunk_count = 0
    if 'index_source' not in st.session_state:
        st.session_state.index_source = ''

def initialize_agent():
    if st.session_state.initialized:
        return True
    settings = get_settings()
    pdf_path = settings.pdf_path.resolve()
    st.session_state.pdf_path = str(pdf_path)
    status = st.status('正在初始化系統...', expanded=True)
    try:
        llm = get_llm_provider(settings)
        if isinstance(llm, MockLLMProvider) and not settings.use_mock_llm:
            status.write('未設定 API 金鑰，使用模擬 LLM（可離線執行，回答為示範內容）')
        vector_dir = settings.vector_store_dir
        retriever = None
        if vector_dir.exists() and any(vector_dir.iterdir()):
            status.write('檢查現有索引：`data/vectorstore/numpy_index.pkl`')
            retriever = HybridRetriever(llm_provider=llm, settings=settings)
            if settings.bm25_index_path.exists():
                retriever.load_bm25_index()
        if retriever is None or not retriever.is_ready:
            if not pdf_path.exists():
                status.update(label='找不到 PDF', state='error')
                st.error(f'找不到 PDF：{pdf_path}')
                return False
            status.write(f'正在從 PDF 建立索引：`{pdf_path}`')
            chunker = InsuranceDocumentChunker(settings.pdf_path)
            chunks = chunker.chunk_from_pdf()
            status.write(f'已切出 {len(chunks)} 個條款，正在寫入 BM25 + 向量索引（首次載入嵌入模型會較久）...')
            retriever = HybridRetriever(llm_provider=llm, chunks=chunks, settings=settings)
            retriever.save_bm25_index()
            st.session_state.index_source = 'rebuilt'
        else:
            st.session_state.index_source = 'loaded'
        chunk_count = len(retriever.bm25.chunks) or len(retriever.vector.chunks)
        tools = AgentTools(retriever)
        memory = ConversationMemory()
        agent = AgentPlanner(llm, tools, memory, settings)
        st.session_state.retriever = retriever
        st.session_state.agent = agent
        st.session_state.chunk_count = chunk_count
        st.session_state.initialized = True
        status.update(label=f'索引就緒（{chunk_count} 個條款）', state='complete')
        st.rerun()
        return True
    except ValueError as e:
        status.update(label='初始化失敗', state='error')
        st.error(f'初始化失敗: {e}')
        st.warning('請確認 .env 檔案中已設定 API 金鑰')
        return False
    except Exception as e:
        status.update(label='初始化失敗', state='error')
        st.error(f'錯誤: {e}')
        return False

def display_trace(trace):
    with st.expander('🔍 執行軌跡', expanded=False):
        for i, step in enumerate(trace.steps, 1):
            step_icons = {'rewrite': '✏️', 'think': '🤔', 'tool_call': '🔧', 'observe': '👀', 'answer': '💬'}
            icon = step_icons.get(step.step_type, '•')
            col1, col2 = st.columns([1, 5])
            with col1:
                st.markdown(f'**{icon} {step.step_type}**')
            with col2:
                content = step.content
                if step.tool_name:
                    st.markdown(f'`{step.tool_name}`')
                    if step.tool_input:
                        st.code(json.dumps(step.tool_input, ensure_ascii=False, indent=2))
                st.markdown(content[:500] + '...' if len(content) > 500 else content)
        st.markdown(f'**迭代次數:** {trace.iterations}')
        st.markdown(f'**檢索條款數:** {len(trace.retrieved_chunks)}')
        if trace.retrieved_chunks:
            st.markdown('**檢索到的條款:**')
            for citation in list(dict.fromkeys((c.citation for c in trace.retrieved_chunks)))[:10]:
                st.markdown(f'- {citation}')

def main():
    setup_logging('WARNING')
    st.set_page_config(page_title='旅遊不便險問答助理', page_icon='✈️', layout='wide')
    st.title('✈️ 旅遊不便險條款問答助理')
    st.markdown('根據「海外旅行不便險條款」回答您的問題。每個回答都會引用具體條款作為依據。')
    init_session_state()
    with st.sidebar:
        st.header('設定')
        st.caption(f"PDF：{st.session_state.pdf_path or get_settings().pdf_path.resolve()}")
        if st.session_state.initialized:
            source = '已載入現有索引' if st.session_state.index_source == 'loaded' else '已重新建立索引'
            st.success(f'{source} · {st.session_state.chunk_count} 個條款')
        st.session_state.show_trace = st.checkbox('顯示執行軌跡', value=st.session_state.show_trace, help='顯示 Agent 的思考過程和工具調用')
        if st.button('清除對話'):
            st.session_state.messages = []
            if st.session_state.agent:
                st.session_state.agent.reset_memory()
            st.rerun()
        st.divider()
        st.header('範例問題')
        example_questions = ['什麼情況下可以申請旅遊延誤賠償？', '行李遺失後應該如何申請理賠？', '哪些原因屬於不可理賠範圍？', '如果班機延誤且行李未送達，可以申請哪些理賠？', '我的班機取消了，可以申請理賠嗎？']
        for q in example_questions:
            if st.button(q, key=f'ex_{hash(q)}', use_container_width=True):
                st.session_state.pending_question = q
        st.divider()
        st.markdown('\n            ### 關於\n            這是一個使用 Agentic RAG 技術的保險條款問答系統。\n\n            **特色:**\n            - 🔍 混合檢索 (BM25 + 向量)\n            - 🤖 智能工具選擇\n            - 📄 條款引用\n            - 💬 多輪對話\n            ')
    if not initialize_agent():
        st.stop()
    for message in st.session_state.messages:
        with st.chat_message(message['role']):
            st.markdown(message['content'])
            if message['role'] == 'assistant' and 'trace' in message:
                if st.session_state.show_trace:
                    display_trace(message['trace'])
                if message.get('citations'):
                    st.caption(f"📄 來源: {', '.join(message['citations'])}")
    question = st.chat_input('請輸入您的問題...')
    pending = st.session_state.pop('pending_question', None)
    if pending:
        question = pending
    if question:
        st.session_state.messages.append({'role': 'user', 'content': question})
        with st.chat_message('user'):
            st.markdown(question)
        with st.chat_message('assistant'):
            with st.spinner('思考中...'):
                response = st.session_state.agent.run(question)
            st.markdown(response.answer)
            if st.session_state.show_trace:
                display_trace(response.trace)
            if response.citations:
                st.caption(f"📄 來源: {', '.join(response.citations)}")
        st.session_state.messages.append({'role': 'assistant', 'content': response.answer, 'trace': response.trace, 'citations': response.citations})
if __name__ == '__main__':
    main()
