from typing import List, Dict, Optional
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.config import config
import langsmith
from langsmith import traceable

class AnswerGenerator:
    def __init__(self):
        self.llm = ChatGroq(
            api_key=config.GROQ_API_KEY,
            model_name=config.GROQ_MODEL
        )
    
    def _construct_context(self, documents: List[Dict]) -> str:
        """Construct context string from retrieved documents"""
        context_parts = []
        
        for i, doc in enumerate(documents, 1):
            context_parts.append(
                f"[Document {i} - Domain: {doc['domain']}, Source: {doc['source_file']}]\n"
                f"{doc['content']}\n"
                f"{'-' * 50}"
            )
        
        return "\n\n".join(context_parts)
    
    @traceable(name="generate_answer")
    def generate_answer(self, question: str, documents: List[Dict], 
                       domain: str, style: str) -> Optional[str]:
        """Generate answer using domain-specific and style-specific prompts"""
        if not documents:
            return None
        
        # Get domain-specific role prompt
        domain_prompt = config.DOMAIN_PROMPTS.get(domain, "You are a helpful assistant.")
        
        # Get style-specific instruction prompt
        style_instruction = config.QUESTION_STYLES.get(style, "Provide a clear and comprehensive answer.")
        
        # Construct context from documents
        context = self._construct_context(documents)
        
        # Build the comprehensive prompt
        prompt_template = ChatPromptTemplate.from_messages([
            """{domain_prompt} {style_instruction}
            If the context does not provide enough information to answer the question, respond professionally with: 
            "I’m sorry, but I don’t have enough information in the provided context to answer that."    

            Context:
            {context}

            Question:
            {question}"""
            
        ])
        
        chain = prompt_template | self.llm | StrOutputParser()
        
        try:
            answer = chain.invoke({
                "domain_prompt": domain_prompt,
                "style_instruction": style_instruction,
                "context": context,
                "question": question
            })
            
            return answer.strip()
            
        except Exception as e:
            print(f"Answer generation failed: {e}")
            return None
    
    @traceable(name="generate_answer_pipeline")
    def generate_answer_pipeline(self, original_question: str, documents: List[Dict], 
                               domain: str, style: str) -> str:
        """Complete answer generation pipeline with validation"""
        if not documents:
            return "❌ Not enough context. Please try a different question or add more relevant documents to the database."
        
        print("🧠 Generating answer based on retrieved documents...")
        answer = self.generate_answer(original_question, documents, domain, style)
        
        if answer:
            return answer
        else:
            return "❌ Failed to generate answer. Please try again."