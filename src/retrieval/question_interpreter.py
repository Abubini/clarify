from typing import Dict, List, Tuple
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.config import config
import langsmith
from langsmith import traceable

class QuestionInterpreter:
    def __init__(self):
        self.llm = ChatGroq(
            api_key=config.GROQ_API_KEY,
            model_name=config.GROQ_MODEL
        )
        self.styles = list(config.QUESTION_STYLES.keys())
    
    @traceable(name="identify_question_style")
    def identify_style(self, question: str) -> str:
        """Identify the style of the question using LLM"""
        prompt_template = ChatPromptTemplate.from_messages([
            "system", """You are a question analysis expert. Analyze the user's question and determine which style it belongs to.
            
            Available styles:
            {styles}
            
            Return ONLY the style name from the available options. If it doesn't fit any, return "other".""",
            ("human", "Question: {question}\n\nStyle:")
        ])
        
        chain = prompt_template | self.llm | StrOutputParser()
        
        try:
            style = chain.invoke({
                "styles": "\n".join([f"- {s}: {config.QUESTION_STYLES[s]}" for s in self.styles]),
                "question": question
            })
            # Clean up response
            style = style.strip().lower()
            if style not in self.styles:
                return "other"
            return style
        except Exception as e:
            print(f"Style identification failed: {e}")
            return "other"
    
    @traceable(name="generate_similar_questions")
    def generate_similar_questions(self, question: str, style: str, num_questions: int = 4) -> List[str]:
        """Generate similar but more contextual and formal questions"""
        prompt_template = ChatPromptTemplate.from_messages([
            "system", """You are an expert at rephrasing and refining questions. Generate similar questions that are:
            - More contextual and formal
            - Maintain the same intent as the original question
            - Are suitable for academic 
            
            Original question style: {style}
            Number of questions to generate: {num_questions}
            
            Return each question on a new line without numbering.""",
            ("human", "Original question: {question}\n\nSimilar questions:")
        ])
        
        chain = prompt_template | self.llm | StrOutputParser()
        
        try:
            response = chain.invoke({
                "style": style,
                "num_questions": num_questions,
                "question": question
            })
            
            # Parse the response into a list of questions
            questions = [q.strip() for q in response.split('\n') if q.strip()]
            # Ensure we have exactly the requested number
            questions = questions[:num_questions]
            
            # If we got fewer questions than requested, pad with variations
            if len(questions) < num_questions:
                remaining = num_questions - len(questions)
                additional_prompt = f"Generate {remaining} more similar questions for: {question}"
                additional_response = self.llm.invoke(additional_prompt)
                additional_questions = [q.strip() for q in additional_response.content.split('\n') if q.strip()]
                questions.extend(additional_questions[:remaining])
            
            return questions
        except Exception as e:
            print(f"Question generation failed: {e}")
            # Fallback: return the original question multiple times
            return [question] * num_questions
    
    @traceable(name="interpret_question")
    def interpret_question(self, question: str) -> Tuple[str, List[str]]:
        """Interpret the question by identifying style and generating similar questions"""
        print("🔍 Analyzing question style...")
        style = self.identify_style(question)
        print(f"   Style identified: {style}")
        
        print("🧠 Generating similar questions...")
        similar_questions = self.generate_similar_questions(question, style)
        
        return style, similar_questions