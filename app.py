"""Main Streamlit application for PDF RAG."""
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.rag import RAGPipeline

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="PDF RAG Chat",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stChatMessage {
        background-color: #f0f2f6;
        border-radius: 8px;
        padding: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# Session state initialization
if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = RAGPipeline()
    st.session_state.pdfs_loaded = False
    st.session_state.chat_history = []

def main():
    """Main application function."""
    st.title("📄 PDF RAG Chat")
    st.markdown("Chat with your PDF documents using OpenAI and LangChain")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Check API key
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            st.error("❌ OpenAI API key not found. Please set OPENAI_API_KEY in .env file")
            st.info("Create a .env file with: OPENAI_API_KEY=your_key_here")
            return
        
        st.success("✅ OpenAI API key loaded")
        
        # PDF Upload
        st.subheader("📤 Upload PDFs")
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type="pdf",
            accept_multiple_files=True
        )
        
        if uploaded_files:
            if st.button("📥 Load PDFs", use_container_width=True):
                with st.spinner("Processing PDFs..."):
                    temp_dir = tempfile.mkdtemp()
                    pdf_paths = []
                    
                    for uploaded_file in uploaded_files:
                        file_path = os.path.join(temp_dir, uploaded_file.name)
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        pdf_paths.append(file_path)
                    
                    try:
                        st.session_state.rag_pipeline.load_pdfs(pdf_paths)
                        st.session_state.pdfs_loaded = True
                        st.success(f"✅ Loaded {len(uploaded_files)} PDF(s)")
                    except Exception as e:
                        st.error(f"Error loading PDFs: {str(e)}")
        
        # Display loaded files
        if st.session_state.pdfs_loaded:
            st.subheader("📑 Loaded Documents")
            if st.session_state.rag_pipeline.vector_store.documents:
                num_docs = len(st.session_state.rag_pipeline.vector_store.documents)
                st.info(f"📊 {num_docs} chunks loaded from PDFs")
        
        # Settings
        st.subheader("🔧 Settings")
        retrieval_k = st.slider(
            "Number of context chunks to retrieve",
            min_value=3,
            max_value=10,
            value=5
        )
        
        # Clear history button
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.rag_pipeline.clear_history()
            st.success("Chat history cleared!")
        
        st.divider()
        st.markdown("**About**")
        st.markdown("""
        This is a RAG (Retrieval-Augmented Generation) application that:
        - 📄 Loads and processes PDF documents
        - 🔍 Uses embeddings for semantic search
        - 💬 Provides context-aware responses
        - 🤖 Powered by OpenAI and LangChain
        """)
    
    # Main chat interface
    if not st.session_state.pdfs_loaded:
        st.info("👈 Please upload and load PDF files from the sidebar to start chatting!")
        st.markdown("""
        ## How to use:
        1. **Upload PDFs**: Use the sidebar to upload your PDF files
        2. **Load Documents**: Click "Load PDFs" to process them
        3. **Ask Questions**: Type your questions in the chat
        4. **Get Answers**: The system will search the PDFs and provide answers
        """)
    else:
        # Display chat history
        st.subheader("💬 Chat")
        
        chat_container = st.container()
        
        with chat_container:
            for i, message in enumerate(st.session_state.chat_history):
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if "sources" in message and message["sources"]:
                        with st.expander("📚 Sources"):
                            for source in message["sources"]:
                                st.markdown(f"- {source}")
        
        # Chat input
        user_input = st.chat_input("Ask a question about your PDFs...")
        
        if user_input:
            # Add user message to history
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_input
            })
            
            with st.chat_message("user"):
                st.markdown(user_input)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        contexts, sources = st.session_state.rag_pipeline.retrieve_context(
                            user_input,
                            k=retrieval_k
                        )
                        
                        if contexts:
                            response = st.session_state.rag_pipeline.generate_response(
                                user_input,
                                contexts
                            )
                        else:
                            response = "I couldn't find relevant information in the loaded documents."
                            sources = []
                        
                        st.markdown(response)
                        
                        if sources:
                            with st.expander("📚 Sources"):
                                for source in sources:
                                    st.markdown(f"- {source}")
                        
                        # Add assistant message to history
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": response,
                            "sources": sources
                        })
                        
                        st.rerun()
                    
                    except Exception as e:
                        st.error(f"Error generating response: {str(e)}")


if __name__ == "__main__":
    main()
