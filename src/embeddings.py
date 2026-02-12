"""Embeddings and vector store management."""
import os
from typing import List
import faiss
import pickle
import numpy as np
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings


class FAISSVectorStore:
    """FAISS-based vector store for document retrieval."""
    
    def __init__(self, embedding_model: str = None):
        """
        Initialize the vector store.
        
        Args:
            embedding_model: OpenAI embedding model to use
        """
        if embedding_model is None:
            embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self.index = None
        self.documents = []
        self.embeddings_data = None
    
    def add_documents(self, documents: List[Document]):
        """
        Add documents to the vector store.
        
        Args:
            documents: List of Document objects to add
        """
        if not documents:
            return
        
        # Generate embeddings
        texts = [doc.page_content for doc in documents]
        embeddings = self.embeddings.embed_documents(texts)
        embeddings_array = np.array(embeddings).astype('float32')
        
        # Create or update FAISS index
        if self.index is None:
            dimension = len(embeddings[0])
            self.index = faiss.IndexFlatL2(dimension)
        
        self.index.add(embeddings_array)
        self.documents.extend(documents)
        
        if self.embeddings_data is None:
            self.embeddings_data = embeddings_array
        else:
            self.embeddings_data = np.vstack([self.embeddings_data, embeddings_array])
    
    def search(self, query: str, k: int = 5) -> List[Document]:
        """
        Search for relevant documents.
        
        Args:
            query: Query text
            k: Number of results to return
            
        Returns:
            List of relevant Document objects
        """
        if self.index is None or len(self.documents) == 0:
            return []
        
        query_embedding = self.embeddings.embed_query(query)
        query_embedding_array = np.array([query_embedding]).astype('float32')
        
        distances, indices = self.index.search(query_embedding_array, min(k, len(self.documents)))
        
        results = []
        for idx in indices[0]:
            if idx < len(self.documents):
                results.append(self.documents[idx])
        
        return results
    
    def save(self, path: str):
        """
        Save the vector store to disk.
        
        Args:
            path: Path to save the vector store
        """
        if self.index is None:
            return
        
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        
        with open(os.path.join(path, "documents.pkl"), "wb") as f:
            pickle.dump(self.documents, f)
    
    def load(self, path: str):
        """
        Load the vector store from disk.
        
        Args:
            path: Path to load the vector store from
        """
        if os.path.exists(path):
            index_path = os.path.join(path, "index.faiss")
            docs_path = os.path.join(path, "documents.pkl")
            
            if os.path.exists(index_path) and os.path.exists(docs_path):
                self.index = faiss.read_index(index_path)
                with open(docs_path, "rb") as f:
                    self.documents = pickle.load(f)
