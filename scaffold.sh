#!/bin/bash

# Create the main directory structure
mkdir -p src/{api,services,models,utils,tests}
mkdir -p data

# Create main application file
touch src/main.py

# Create API files
touch src/api/routes.py

# Create services files
touch src/services/file_processor.py
touch src/services/chunker.py
touch src/services/embeddings.py
touch src/services/retriever.py
touch src/services/domain_detector.py
touch src/services/style_detector.py
touch src/services/answer_generator.py
touch src/services/validator.py
touch src/services/pipeline.py

# Create models files
touch src/models/llm_client.py
touch src/models/vector_store.py
touch src/models/schemas.py

# Create utils files
touch src/utils/logger.py
touch src/utils/config.py
touch src/utils/helpers.py

# Create test files
touch src/tests/test_file_processor.py
touch src/tests/test_retriever.py
touch src/tests/test_pipeline.py

# Create configuration and documentation files
touch requirements.txt
touch README.md
touch .env
touch .gitignore

# Add basic content to key files
cat > src/main.py << 'EOL'
# FastAPI/Flask application entry point
from fastapi import FastAPI
from api.routes import router

app = FastAPI(title="RAG Application")
app.include_router(router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
EOL

cat > src/api/routes.py << 'EOL'
from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
from models.schemas import QuestionRequest, AnswerResponse

router = APIRouter()

@router.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    """Upload and process documents"""
    try:
        # Process files logic here
        return {"message": "Files uploaded successfully", "filenames": [f.filename for f in files]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/ask", response_model=AnswerResponse)
async def ask_question(question: QuestionRequest):
    """Ask a question based on uploaded documents"""
    try:
        # Question answering logic here
        return AnswerResponse(answer="Sample answer", context="Sample context")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
EOL

cat > src/models/schemas.py << 'EOL'
from pydantic import BaseModel
from typing import List, Optional

class QuestionRequest(BaseModel):
    question: str
    domain: Optional[str] = None
    style: Optional[str] = None

class AnswerResponse(BaseModel):
    answer: str
    context: Optional[str] = None
    confidence: Optional[float] = None
EOL

cat > requirements.txt << 'EOL'
fastapi==0.104.1
uvicorn[standard]==0.24.0
python-multipart==0.0.6
pydantic==2.5.0
openai==1.3.0
langchain==0.0.349
chromadb==0.4.15
python-dotenv==1.0.0
pytest==7.4.3
EOL

cat > .gitignore << 'EOL'
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg
MANIFEST

# Environment variables
.env
.env.local
.env.production

# Data and storage
data/
*.db
*.sqlite
*.chroma

# Logs
*.log
logs/

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db
EOL

cat > README.md << 'EOL'
# RAG Application

A Retrieval-Augmented Generation (RAG) application built with FastAPI.

## Features

- Document upload and processing (PDF, DOCX, etc.)
- Text chunking and embedding
- Vector database storage
- Question answering with context retrieval
- Domain and style detection
- Answer validation

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
