from typing import List, Dict, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.config import config
from src.data_processing.database import VectorDatabase
import langsmith
from langsmith import traceable
import psycopg2
from psycopg2.extras import DictCursor

class DocumentRetriever:
    def __init__(self):
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL, device='cpu')
        self.db = VectorDatabase()
        self.llm = ChatGroq(
            api_key=config.GROQ_API_KEY,
            model_name=config.GROQ_MODEL
        )
    
    @traceable(name="retrieve_documents_for_question")
    def retrieve_for_question(self, question: str, top_k: int = 4) -> List[Dict]:
        """Retrieve top documents for a single question"""
        question_embedding = self.embedder.encode(question).tolist()
        
        with self.db.conn.cursor(cursor_factory=DictCursor) as cur:
            cur.execute("""
                SELECT id, content, metadata, domain, source_file, 
                       embedding <=> %s::vector AS similarity
                FROM documents 
                ORDER BY similarity ASC 
                LIMIT %s
            """, (question_embedding, top_k))
            
            results = cur.fetchall()
            
            documents = []
            for row in results:
                doc = {
                    'id': row['id'],
                    'content': row['content'],
                    'metadata': row['metadata'],
                    'domain': row['domain'],
                    'source_file': row['source_file'],
                    'similarity': float(row['similarity'])
                }
                documents.append(doc)
            
            return documents
    
    @traceable(name="retrieve_documents_for_multiple_questions")
    def retrieve_for_multiple_questions(self, questions: List[str], top_k_per_question: int = 4) -> List[Dict]:
        """Retrieve documents for multiple questions and combine results"""
        all_documents = []
        
        for i, question in enumerate(questions):
            documents = self.retrieve_for_question(question, top_k_per_question)
            
            for doc in documents:
                doc['source_question'] = question
                doc['question_index'] = i
            
            all_documents.extend(documents)
        
        return all_documents
    
    @traceable(name="rerank_documents")
    def rerank_documents(self, documents: List[Dict], top_n: int = 6) -> List[Dict]:
        """Rerank documents based on similarity score and diversity"""
        if not documents:
            return []
        
        sorted_docs = sorted(documents, key=lambda x: x['similarity'])
        
        seen_content = set()
        unique_docs = []
        
        for doc in sorted_docs:
            content_key = doc['content'][:100].lower().strip()
            
            if content_key not in seen_content:
                seen_content.add(content_key)
                unique_docs.append(doc)
            
            if len(unique_docs) >= top_n * 2:
                break
        
        final_docs = []
        seen_sources = set()
        seen_domains = set()
        
        for doc in unique_docs:
            source_score = 0 if doc['source_file'] in seen_sources else 1
            domain_score = 0 if doc['domain'] in seen_domains else 1
            diversity_score = source_score + domain_score
            
            combined_score = diversity_score * 0.5 + (1 - doc['similarity']) * 0.5
            
            final_docs.append((combined_score, doc))
            
            seen_sources.add(doc['source_file'])
            seen_domains.add(doc['domain'])
        
        final_docs.sort(key=lambda x: x[0], reverse=True)
        selected_docs = [doc for score, doc in final_docs[:top_n]]
        
        return selected_docs
    
    @traceable(name="validate_documents")
    def validate_documents(self, documents: List[Dict], questions: List[str]) -> bool:
        """Validate if documents are good enough to answer the questions"""
        if not documents:
            return False
        
        # Prepare document content for validation
        doc_content = "\n\n".join([
            f"Document {i+1} (Domain: {doc['domain']}, Source: {doc['source_file']}):\n"
            f"{doc['content'][:500]}..."  # First 500 chars for context
            for i, doc in enumerate(documents)
        ])
        
        # Prepare questions for validation
        questions_text = "\n".join([f"{i+1}. {q}" for i, q in enumerate(questions)])
        
        prompt_template = ChatPromptTemplate.from_messages([
            "system", """You are a document quality validator. Determine if the provided documents are sufficient to answer the user's questions.

            Evaluation Criteria:
            1. Relevance: Do the documents directly address the main topics of the questions?
            2. Completeness: Is there enough information to provide comprehensive answers?
            3. Accuracy: Do the documents come from credible sources (based on domain and file type)?
            4. Coverage: Do the documents cover all the different aspects asked in the questions?

            Return ONLY "YES" if the documents are sufficient, or "NO" if they are not.
            Be strict but reasonable. If in doubt, return "NO".""",
            "human", """QUESTIONS:
            {questions}

            DOCUMENTS:
            {documents}

            Validation result (YES/NO):"""
        ])
        
        chain = prompt_template | self.llm | StrOutputParser()
        
        try:
            response = chain.invoke({
                "questions": questions_text,
                "documents": doc_content
            })
            
            is_valid = "YES" in response.strip().upper()
            return is_valid
            
        except Exception as e:
            print(f"Document validation failed: {e}")
            return False
    
    @traceable(name="retrieve_validate_rerank")
    def retrieve_validate_rerank(self, questions: List[str], 
                               top_k_per_question: int = 4,
                               final_top_n: int = 6,
                               max_attempts: int = 3) -> Tuple[List[Dict], bool]:
        """Complete retrieval, validation, and reranking pipeline with 3-attempt validation"""
        print(f"🔍 Retrieving documents for {len(questions)} questions...")
        
        for attempt in range(max_attempts):
            print(f"   Attempt {attempt + 1}/{max_attempts}")
            
            # Retrieve documents for all questions (fresh retrieval each attempt)
            all_documents = self.retrieve_for_multiple_questions(questions, top_k_per_question)
            
            if not all_documents:
                print("❌ No documents found in database!")
                return [], False
            
            print(f"   Retrieved {len(all_documents)} total documents")
            
            # Rerank to get the most relevant set
            print("📊 Reranking documents...")
            final_documents = self.rerank_documents(all_documents, final_top_n)
            
            if not final_documents:
                print("❌ No documents after reranking!")
                continue
            
            # Validate the documents
            print("✅ Validating document relevance...")
            is_valid = self.validate_documents(final_documents, questions)
            
            if is_valid:
                print(f"🎯 Validation successful on attempt {attempt + 1}! Selected {len(final_documents)} relevant documents")
                return final_documents, True
            else:
                print(f"⚠️  Validation failed on attempt {attempt + 1}. Documents not sufficient.")
                
                if attempt < max_attempts - 1:
                    print("🔄 Retrieving different documents for next attempt...")
                    # We'll do a fresh retrieval in the next loop iteration
                else:
                    print("❌ Maximum validation attempts reached. Documents are not sufficient.")
                    return [], False
        
        return [], False
    
    def close(self):
        """Close database connection"""
        self.db.close()