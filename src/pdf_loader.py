"""PDF loading and processing module."""
import os
from typing import List
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def load_pdf(file_path: str) -> str:
    """
    Load text from a PDF file.
    
    Args:
        file_path: Path to the PDF file
        
    Returns:
        Extracted text from the PDF
    """
    pdf_reader = PdfReader(file_path)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() + "\n"
    return text


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> List[Document]:
    """
    Split text into chunks.
    
    Args:
        text: Text to split
        chunk_size: Size of each chunk
        chunk_overlap: Overlap between chunks
        
    Returns:
        List of Document objects
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_text(text)
    return [Document(page_content=chunk) for chunk in chunks]


def load_and_process_pdfs(pdf_files: List[str]) -> List[Document]:
    """
    Load and process multiple PDFs.
    
    Args:
        pdf_files: List of PDF file paths
        
    Returns:
        List of Document objects from all PDFs
    """
    all_documents = []
    
    for pdf_file in pdf_files:
        if pdf_file.endswith('.pdf'):
            text = load_pdf(pdf_file)
            documents = chunk_text(text)
            
            # Add source metadata
            for doc in documents:
                doc.metadata['source'] = pdf_file
            
            all_documents.extend(documents)
    
    return all_documents
