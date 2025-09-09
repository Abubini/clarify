import os
from typing import List
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, UnstructuredFileLoader,
    UnstructuredWordDocumentLoader, UnstructuredPowerPointLoader,
    UnstructuredExcelLoader, UnstructuredMarkdownLoader
)
from langchain_core.documents import Document
import warnings
warnings.filterwarnings('ignore')

def load_document(file_path: str) -> List[Document]:
    """Load document with fallback mechanisms"""
    try:
        file_ext = os.path.splitext(file_path)[1].lower()
        
        # Select loader based on file extension
        if file_ext == '.pdf':
            loader = PyPDFLoader(file_path)
        elif file_ext == '.txt':
            loader = TextLoader(file_path, encoding='utf-8')
        elif file_ext in ['.docx', '.doc']:
            try:
                from langchain_community.document_loaders import Docx2txtLoader
                loader = Docx2txtLoader(file_path)
            except ImportError:
                from langchain_community.document_loaders import UnstructuredWordDocumentLoader
                loader = UnstructuredWordDocumentLoader(file_path)
        elif file_ext in ['.pptx', '.ppt']:
                from langchain_community.document_loaders import UnstructuredPowerPointLoader
                loader = UnstructuredPowerPointLoader(file_path)
        elif file_ext in ['.xlsx', '.xls', '.csv']:
            from langchain_community.document_loaders import UnstructuredExcelLoader
            loader = UnstructuredExcelLoader(file_path)
        elif file_ext == '.md':
            from langchain_community.document_loaders import UnstructuredMarkdownLoader
            loader = UnstructuredMarkdownLoader(file_path)
        else:
            from langchain_community.document_loaders import UnstructuredFileLoader
            loader = UnstructuredFileLoader(file_path)
        
        # Load the documents here, consistently for all types
        docs = loader.load()
        
        # Optional: clean NUL characters to avoid PostgreSQL issues
        for doc in docs:
            doc.page_content = doc.page_content.replace("\x00", "")
        
        return docs
        
    except Exception as e:
        # Ultimate fallback: read as text
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            return [Document(page_content=content, metadata={"source": file_path})]
        except:
            raise Exception(f"Failed to load {file_path}: {str(e)}")


def get_supported_formats() -> List[str]:
    """Return list of supported file formats"""
    return ['.pdf', '.txt', '.docx', '.doc', '.pptx', '.ppt', '.xlsx', '.xls', '.csv', '.md']