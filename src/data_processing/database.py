import json
import psycopg2
from psycopg2.extras import execute_values
from typing import List
from langchain_core.documents import Document
from src.config import config
import numpy as np
from sentence_transformers import SentenceTransformer  # Changed from OpenAI
import langsmith
from langsmith import traceable

class VectorDatabase:
    def __init__(self):
        self.conn = psycopg2.connect(config.DATABASE_URL)
        # Use free sentence-transformers instead of OpenAI
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL, device='cpu')
        self._init_database()
    
    def _init_database(self):
        """Initialize database tables and extensions"""
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            
            # Update the vector dimension to match our new model
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    content TEXT NOT NULL,
                    embedding VECTOR({config.EMBEDDING_DIMENSION}),
                    metadata JSONB,
                    domain VARCHAR(100),
                    source_file VARCHAR(255),
                    chunk_id INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS documents_embedding_idx 
                ON documents USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100);
            """)
            
            self.conn.commit()
    
    @traceable(name="generate_embeddings")
    def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for text using sentence-transformers"""
        # The model returns a numpy array, convert to list
        return self.embedder.encode(text).tolist()
    
    @traceable(name="store_documents")
    def store_documents(self, documents: List[Document], domain: str, source_file: str):
        """Store documents with embeddings in database"""
        records = []
        
        for doc in documents:
            clean_text = doc.page_content.replace("\x00", "")
            embedding = self._generate_embedding(doc.page_content)
            records.append((
                clean_text,
                embedding,
                json.dumps(doc.metadata),
                domain,
                source_file,
                doc.metadata.get('chunk_id', 0)
            ))
        
        with self.conn.cursor() as cur:
            execute_values(
                cur,
                f"""INSERT INTO documents 
                (content, embedding, metadata, domain, source_file, chunk_id) 
                VALUES %s""",
                records
            )
            self.conn.commit()
    def clear_database(self):
        """Truncate all data from the documents table"""
        with self.conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE documents RESTART IDENTITY;")
            self.conn.commit()
        print("✅ Database cleared successfully!")
    
    def get_document_count(self) -> int:
        """Get the total number of documents in the database"""
        with self.conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents;")
            count = cur.fetchone()[0]
        return count
    
    def has_documents(self) -> bool:
        """Check if database has any documents"""
        with self.conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents;")
            count = cur.fetchone()[0]
        return count > 0

    def close(self):
        """Close database connection"""
        self.conn.close()