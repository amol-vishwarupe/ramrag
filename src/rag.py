"""RAG (Retrieval-Augmented Generation) pipeline."""
import os
from typing import List, Tuple
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from .embeddings import FAISSVectorStore
from .pdf_loader import load_and_process_pdfs


class RAGPipeline:
    """RAG pipeline for PDF-based Q&A."""
    
    def __init__(self, model: str = None, embedding_model: str = None):
        """
        Initialize the RAG pipeline.
        
        Args:
            model: OpenAI model to use
            embedding_model: Embedding model to use
        """
        if model is None:
            model = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
        
        self.model = ChatOpenAI(model=model, temperature=0.7)
        self.vector_store = FAISSVectorStore(embedding_model=embedding_model)
        self.conversation_history = []
    
    def load_pdfs(self, pdf_paths: List[str]):
        """
        Load and index PDFs.
        
        Args:
            pdf_paths: List of PDF file paths
        """
        documents = load_and_process_pdfs(pdf_paths)
        self.vector_store.add_documents(documents)
    
    def add_document(self, document_path: str):
        """
        Add a single document to the vector store.
        
        Args:
            document_path: Path to the PDF file
        """
        from .pdf_loader import load_pdf, chunk_text
        
        if document_path.endswith('.pdf'):
            text = load_pdf(document_path)
            documents = chunk_text(text)
            
            for doc in documents:
                doc.metadata['source'] = document_path
            
            self.vector_store.add_documents(documents)
    
    def retrieve_context(self, query: str, k: int = 5) -> Tuple[List[str], List[str]]:
        """
        Retrieve relevant context for a query.
        
        Args:
            query: User query
            k: Number of documents to retrieve
            
        Returns:
            Tuple of (documents, sources)
        """
        documents = self.vector_store.search(query, k=k)
        
        contexts = [doc.page_content for doc in documents]
        sources = list(set([doc.metadata.get('source', 'Unknown') for doc in documents if 'source' in doc.metadata]))
        
        return contexts, sources
    
    def generate_response(self, query: str, contexts: List[str]) -> str:
        """
        Generate response using LLM with context.
        
        Args:
            query: User query
            contexts: List of context documents
            
        Returns:
            Generated response
        """
        context_text = "\n\n".join(contexts)
        
        system_prompt = """You are a helpful assistant that answers questions based on provided documents.
        Use the provided context to answer the question. If the answer is not in the context, say you don't have enough information.
        Be concise and clear in your responses."""
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Context:\n{context_text}\n\nQuestion: {query}")
        ]
        
        response = self.model.invoke(messages)
        return response.content
    
    def chat(self, user_input: str, use_context: bool = True) -> str:
        """
        Chat with the RAG system.
        
        Args:
            user_input: User message
            use_context: Whether to use retrieved context
            
        Returns:
            Assistant response
        """
        if use_context:
            contexts, sources = self.retrieve_context(user_input)
            
            if not contexts:
                response = "I don't have any documents loaded. Please upload PDF files first."
            else:
                response = self.generate_response(user_input, contexts)
        else:
            # Simple chat without context
            messages = [HumanMessage(content=user_input)]
            response = self.model.invoke(messages).content
        
        # Store in conversation history
        self.conversation_history.append({
            "role": "user",
            "content": user_input
        })
        self.conversation_history.append({
            "role": "assistant",
            "content": response
        })
        
        return response
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
    
    def save_index(self, path: str):
        """
        Save the vector store index.
        
        Args:
            path: Path to save the index
        """
        self.vector_store.save(path)
    
    def load_index(self, path: str):
        """
        Load a saved vector store index.
        
        Args:
            path: Path to load the index from
        """
        self.vector_store.load(path)
