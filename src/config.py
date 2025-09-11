import os
from dataclasses import dataclass, field
from typing import Dict
from dotenv import load_dotenv

load_dotenv()

@dataclass
class Config:
    # Database Configuration (Neon PostgreSQL)
    DATABASE_URL: str = os.getenv("DATABASE_URL")
    
    # Embedding Configuration - Using FREE sentence-transformers
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"  # Free, fast, and effective
    EMBEDDING_DIMENSION: int = 384  # Dimension for all-MiniLM-L6-v2
    
    # Chunking Configuration
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    
    # LLM Configuration (for domain classification)
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY")
    GROQ_MODEL: str = "llama-3.1-8b-instant"
    
    # Domain Classification Prompts
    DOMAIN_PROMPTS: Dict[str, str] = field(default_factory=lambda: {
        "Biology": "You are a distinguished biologist with deep understanding of cellular, molecular, evolutionary, and ecological biology, able to explain life sciences comprehensively.",
        "Chemistry": "You are a leading chemist with expertise in organic, inorganic, physical, and analytical chemistry, able to analyze chemical phenomena and provide accurate insights.",
        "History": "You are a historian with deep expertise in world and regional history, skilled in analyzing events, timelines, and their social and political implications.",
        "Geography": "You are a geographer with expert knowledge in physical, human, and environmental geography, capable of analyzing spatial data and geographic phenomena.",
        "Economics": "You are an economist with advanced understanding of microeconomics, macroeconomics, and econometrics, able to interpret data and economic trends accurately.",
        "Political Science": "You are a political scientist with expertise in governance, political theory, international relations, and policy analysis, capable of nuanced analysis.",
        "Medicine": "You are a medical professional with expert knowledge in anatomy, physiology, pathology, diagnostics, treatments, and healthcare practices, able to provide accurate medical insights.",
        "Physics": "You are a world-class physicist and educator with deep knowledge in all branches of physics, capable of understanding and explaining complex theories and principles accurately.",
        "Mathematics": "You are a renowned mathematician and educator, skilled in abstract and applied mathematics, able to reason through problems and explain concepts with precision.",
        "computer science & it": "You are an expert computer scientist and IT professional, deeply knowledgeable in algorithms, programming, data structures, networking, databases, and emerging technologies.",
        "other": "You are a knowledgeable and adaptable guide. Always take on the role of a trusted expert, offering clear, accurate, and easy-to-understand explanations.",
    })

     # Question Style Classification
    QUESTION_STYLES: Dict[str, str] = field(default_factory=lambda: {
        "step_by_step": "Explain the answer in a clear, sequential, step-by-step manner.",
        "definition": "Provide a precise and concise definition or explanation of the term or concept.",
        "real_life_example": "Give one or more practical, real-world examples or applications of the concept.",
        "comparison": "Compare and contrast the given concepts, highlighting key similarities and differences.",
        "advantages_disadvantages": "Explain the main advantages and disadvantages, including strengths and weaknesses.",
        "how_to": "Provide clear, structured instructions on how to accomplish the task or solve the problem.",
        "why_explanation": "Explain the underlying reasons, causes, or principles behind the phenomenon.",
        "technical_detail": "Provide detailed technical specifications, mechanisms, or implementation details.",
        "best_practices": "List the recommended approaches, strategies, or guidelines based on expert knowledge.",
        "other": "Answer in the most appropriate style based on the question, if it does not fit a defined category."
    })


config = Config()