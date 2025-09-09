from typing import Dict, Optional
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.config import config
import langsmith
from langsmith import traceable

class DomainClassifier:
    def __init__(self):
        self.llm = ChatGroq(
            api_key=config.GROQ_API_KEY,
            model_name=config.GROQ_MODEL
        )
        self.domains = list(config.DOMAIN_PROMPTS.keys())
        
    @traceable(name="domain_classification")
    def classify_domain(self, text_sample: str, max_length: int = 500) -> str:
        """Classify the domain of a document using LLM"""
        if len(text_sample) > max_length:
            text_sample = text_sample[:max_length] + "..."
        
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are a domain classification expert. Analyze the text and determine which domain it belongs to.
            Available domains: {domains}
            
            Return ONLY the domain name from the available options. If it doesn't fit any, return "other"."""),
            ("human", "Text sample: {text}\n\nDomain:")
        ])
        
        chain = prompt_template | self.llm | StrOutputParser()
        
        try:
            domain = chain.invoke({
                "domains": ", ".join(self.domains),
                "text": text_sample
            })
            # Clean up response
            domain = domain.strip().lower()
            if domain not in self.domains:
                return "other"
            return domain
        except Exception as e:
            print(f"Domain classification failed: {e}")
            return "other"
    
    def classify_document(self, documents: list, sample_chunks: int = 2) -> str:
        """Classify domain based on sample chunks from document"""
        if not documents:
            return "other"
            
        sample_text = ""
        for i, doc in enumerate(documents[:sample_chunks]):
            sample_text += f"Chunk {i+1}:\n{doc.page_content}\n\n"
        
        return self.classify_domain(sample_text)