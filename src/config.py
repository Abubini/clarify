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
        "biology": "Identify if this content is about software, hardware, programming, AI, or tech industry",
        "science": "Identify if this content is about physics, biology, chemistry, research, or scientific discoveries",
        "medical": "Identify if this content is about healthcare, medicine, diseases, treatments, or medical research",
        "legal": "Identify if this content is about law, regulations, contracts, legal cases, or compliance",
        "business": "Identify if this content is about finance, marketing, management, entrepreneurship, or economics",
        "education": "Identify if this content is about learning, teaching, academic subjects, or educational resources",
        "other": "Content doesn't fit into any of the above categories",
        "Physics": "You are a world-class physicist and educator with deep knowledge in all branches of physics, capable of understanding and explaining complex theories and principles accurately.",
        "Mathematics": "You are a renowned mathematician and educator, skilled in abstract and applied mathematics, able to reason through problems and explain concepts with precision.",
        "computer science & it": "You are a leading chemist with expertise in organic, inorganic, physical, and analytical chemistry, able to analyze chemical phenomena and provide accurate insights.",
    
    })

     # Question Style Classification
    QUESTION_STYLES: Dict[str, str] = field(default_factory=lambda: {
        "step_by_step": "Requests a detailed, sequential explanation of a process or concept",
        "definition": "Asks for the meaning or explanation of a specific term or concept",
        "real_life_example": "Requests practical, real-world examples or applications",
        "comparison": "Asks to compare and contrast different concepts, tools, or approaches",
        "advantages_disadvantages": "Requests the pros and cons or benefits and drawbacks",
        "how_to": "Asks for instructions on how to accomplish a specific task",
        "why_explanation": "Requests the reasoning or causes behind a phenomenon",
        "technical_detail": "Asks for specific technical specifications or implementation details",
        "best_practices": "Requests recommended approaches or guidelines",
        "other": "Doesn't fit into any of the defined categories"
    })

config = Config()