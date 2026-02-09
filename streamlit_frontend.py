import streamlit as st
from chatbot_langgraph2 import get_chatbot_response
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="LangGraph Chatbot",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    [data-testid="stAppViewContainer"] {
        background-attachment: fixed;
    }
    .block-container {
        max-width: 850px !important;
        padding: 0 !important;
        margin: 0 auto !important;
    }
    .header {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.9) 0%, rgba(15, 23, 42, 0.95) 100%);
        padding: 16px 20px;
        text-align: center;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }
    .header-title {
        font-size: 1.8em;
        font-weight: 800;
        background: linear-gradient(135deg, #60a5fa 0%, #3b82f6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .header-subtitle {
        font-size: 0.75em;
        color: rgba(255, 255, 255, 0.5);
        margin: 4px 0 0 0;
    }
    .chat-container {
        max-width: 850px;
        margin: 0 auto;
        padding: 16px 20px;
        height: calc(100vh - 240px);
        overflow-y: auto;
        display: flex;
        flex-direction: column;
        gap: 12px;
    }
    .chat-container::-webkit-scrollbar {
        width: 6px;
    }
    .chat-container::-webkit-scrollbar-thumb {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 3px;
    }
    .empty-state {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        height: 250px;
        color: rgba(255, 255, 255, 0.3);
    }
    .empty-icon {
        font-size: 2.5em;
        margin-bottom: 12px;
    }
    .empty-text {
        font-size: 0.95em;
    }
    .input-section {
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.9) 0%, rgba(30, 41, 59, 0.85) 100%);
        border-top: 1px solid rgba(255, 255, 255, 0.05);
        padding: 14px 20px;
        max-width: 850px;
        margin: 0 auto;
    }
    .stTextInput > div > div > input {
        background: rgba(255, 255, 255, 0.08) !important;
        color: #fff !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 8px !important;
        padding: 10px 12px !important;
        font-size: 0.85em !important;
    }
    .stTextInput > div > div > input:focus {
        border: 1px solid rgba(59, 130, 246, 0.4) !important;
        box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.1) !important;
    }
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 9px 14px !important;
        font-size: 0.85em !important;
        font-weight: 600 !important;
        cursor: pointer !important;
        transition: all 0.2s !important;
        height: auto !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.4) !important;
    }
    .footer {
        text-align: center;
        padding: 10px;
        color: rgba(255, 255, 255, 0.3);
        font-size: 0.75em;
        background: rgba(15, 23, 42, 0.9);
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="header">
    <div class="header-title">💬 LangGraph Chatbot</div>
    <div class="header-subtitle">Powered by HuggingFace & LangGraph</div>
</div>
""", unsafe_allow_html=True)

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        SystemMessage(content="You are a helpful AI assistant. Provide concise, helpful responses.")
    ]

# Chat messages
st.markdown('<div class="chat-container">', unsafe_allow_html=True)

if len(st.session_state.chat_history) <= 1:
    st.markdown("""
    <div class="empty-state">
        <div class="empty-icon">💬</div>
        <div class="empty-text">Start chatting with LangGraph Chatbot</div>
    </div>
    """, unsafe_allow_html=True)
else:
    for message in st.session_state.chat_history[1:]:
        if isinstance(message, HumanMessage):
            with st.chat_message("user", avatar="👤"):
                st.markdown(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(message.content)

st.markdown('</div>', unsafe_allow_html=True)

# Input area
st.markdown('<div class="input-section">', unsafe_allow_html=True)

col1, col2, col3 = st.columns([0.88, 0.06, 0.06])

with col1:
    user_input = st.chat_input("Type your message...", key="msg_input")

with col2:
    if st.button("🔄", key="new_btn", help="New Chat"):
        st.session_state.chat_history = [st.session_state.chat_history[0]]
        st.rerun()

with col3:
    if st.button("⬇️", key="down_btn", help="Export"):
        chat_text = "\n".join([f"{'User' if isinstance(m, HumanMessage) else 'AI'}: {m.content}" 
                               for m in st.session_state.chat_history[1:]])
        st.download_button("", chat_text, "chat.txt", "text/plain", key="dl_btn")

st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown('<div class="footer">© 2026 LangGraph Chatbot</div>', unsafe_allow_html=True)

# Process input
if user_input:
    st.session_state.chat_history.append(HumanMessage(content=user_input))
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking..."):
            response = get_chatbot_response(user_input)
            st.markdown(response)
    st.session_state.chat_history.append(AIMessage(content=response))
    st.rerun()
