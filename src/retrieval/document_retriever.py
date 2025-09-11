from typing import List, Dict, Tuple, Set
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
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")
        self.db = VectorDatabase()
        self.llm = ChatGroq(
            api_key=config.GROQ_API_KEY,
            model_name=config.GROQ_MODEL
        )
    
    @traceable(name="retrieve_documents_for_question")
    def retrieve_for_question(self, question: str, top_k: int = 4, exclude_ids: Set[int] = None) -> List[Dict]:
        """Retrieve top documents for a single question, excluding specific IDs"""
        if exclude_ids is None:
            exclude_ids = set()
        
        question_embedding = self.embedder.encode(question).tolist()
        
        with self.db.conn.cursor(cursor_factory=DictCursor) as cur:
            if exclude_ids:
                exclude_tuple = tuple(exclude_ids)
                cur.execute("""
                    SELECT id, content, metadata, domain, source_file, 
                           embedding <=> %s::vector AS similarity
                    FROM documents 
                    WHERE id NOT IN %s
                    ORDER BY similarity ASC 
                    LIMIT %s
                """, (question_embedding, exclude_tuple, top_k))
            else:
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
    def retrieve_for_multiple_questions(self, questions: List[str], top_k_per_question: int = 4, exclude_ids: Set[int] = None) -> List[Dict]:
        """Retrieve documents for multiple questions and combine results, excluding specific IDs"""
        if exclude_ids is None:
            exclude_ids = set()
        
        all_documents = []
        
        for i, question in enumerate(questions):
            documents = self.retrieve_for_question(question, top_k_per_question, exclude_ids)
            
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
        
        sorted_docs = sorted(documents, key=lambda x: x['similarity'], reverse=True)
        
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
            
            combined_score = doc['similarity'] * 0.7 + diversity_score * 0.3
            
            final_docs.append((combined_score, doc))
            
            seen_sources.add(doc['source_file'])
            seen_domains.add(doc['domain'])
        
        final_docs.sort(key=lambda x: x[0], reverse=True)
        selected_docs = [doc for score, doc in final_docs[:top_n]]
        
        return selected_docs
    
    @traceable(name="validate_documents")
    def validate_documents(self, documents: List[Dict], original_question: str) -> bool:
        """Validate if documents are good enough to answer the original question"""
        if not documents:
            return False
        
        # Prepare document content for validation
        doc_content = "\n\n".join([
            f"Document {i+1} (Domain: {doc['domain']}, Source: {doc['source_file']}):\n"
            f"{doc['content'][:500]}..."  # First 500 chars for context
            for i, doc in enumerate(documents)
        ])
        
        prompt_template = ChatPromptTemplate.from_messages([
            "system", """You are a document quality validator. Determine if the provided documents are sufficient to answer the user's ORIGINAL question.

            Evaluation Criteria:
            1. Relevance: Do the documents directly address the main topics of the ORIGINAL question?
            2. Completeness: Is there enough information to provide comprehensive answers to the ORIGINAL question?
            3. Accuracy: Do the documents come from credible sources (based on domain and file type)?
            4. Coverage: Do the documents cover the specific aspects asked in the ORIGINAL question?

            Return ONLY "YES" if the documents are sufficient for the ORIGINAL question, or "NO" if they are not.
            Be strict but reasonable. If in doubt, return "NO".""",
            "human", """ORIGINAL QUESTION:
            {question}

            DOCUMENTS:
            {documents}

            Validation result (YES/NO):"""
        ])
        
        chain = prompt_template | self.llm | StrOutputParser()
        
        try:
            response = chain.invoke({
                "question": original_question,
                "documents": doc_content
            })
            
            is_valid = "YES" in response.strip().upper()
            return is_valid
            
        except Exception as e:
            print(f"Document validation failed: {e}")
            return False
    
    @traceable(name="retrieve_validate_rerank")
    def retrieve_validate_rerank(self, questions: List[str], original_question: str,
                               top_k_per_question: int = 4,
                               final_top_n: int = 6,
                               max_attempts: int = 3) -> Tuple[List[Dict], bool]:
        """Complete retrieval, validation, and reranking pipeline with 3-attempt validation"""
        print(f"🔍 Retrieving documents for {len(questions)} questions...")
        
        # Track document IDs that have been validated and failed
        excluded_document_ids = set()
        
        for attempt in range(max_attempts):
            print(f"   Attempt {attempt + 1}/{max_attempts}")
            
            if excluded_document_ids:
                print(f"   Excluding {len(excluded_document_ids)} previously invalidated documents")
            
            # Retrieve documents for all questions, excluding previously invalidated ones
            all_documents = self.retrieve_for_multiple_questions(
                questions, top_k_per_question, excluded_document_ids
            )
            
            if not all_documents:
                print("❌ No documents found in database (after exclusions)!")
                return [], False
            
            print(f"   Retrieved {len(all_documents)} total documents")
            
            # Rerank to get the most relevant set
            print("📊 Reranking documents...")
            final_documents = self.rerank_documents(all_documents, final_top_n)
            
            if not final_documents:
                print("❌ No documents after reranking!")
                # Add all retrieved document IDs to exclusion list to avoid retrying them
                for doc in all_documents:
                    excluded_document_ids.add(doc['id'])
                continue
            
            # Validate the documents against the ORIGINAL question only
            print("✅ Validating document relevance for original question...")
            is_valid = self.validate_documents(final_documents, original_question)
            
            if is_valid:
                print(f"🎯 Validation successful on attempt {attempt + 1}! Selected {len(final_documents)} relevant documents")
                return final_documents, True
            else:
                print(f"⚠️  Validation failed on attempt {attempt + 1}. Documents not sufficient for original question.")
                
                # Add the validated document IDs to exclusion list for next attempt
                for doc in final_documents:
                    excluded_document_ids.add(doc['id'])
                
                if attempt < max_attempts - 1:
                    print("🔄 Retrieving different documents for next attempt...")
                    # Continue to next iteration with updated exclusion list
                else:
                    print("❌ Maximum validation attempts reached. Documents are not sufficient.")
                    return [], False
        
        return [], False
    
    def close(self):
        """Close database connection"""
        self.db.close()