import streamlit as st
import os
import base64
from datetime import datetime
from typing import List, Dict, Any
import mimetypes
import time
import tempfile
import shutil
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

# Import your RAG project components
from src.data_processing.loader import get_supported_formats
from src.data_processing import (
    load_document, chunk_documents, 
    DomainClassifier, VectorDatabase
)
from src.retrieval.question_interpreter import QuestionInterpreter
from src.retrieval.document_retriever import DocumentRetriever
from src.generation.answer_generator import AnswerGenerator

# Set page config with dark theme
st.set_page_config(
    page_title="CLARIFY",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark theme and styling (unchanged from your sample)
st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stButton>button {
        background-color: #262730;
        color: #ffffff;
        border: 1px solid #4a4a4a;
        border-radius: 5px;
        padding: 8px 16px;
        margin: 5px 0;
    }
    .stButton>button:hover {
        background-color: #3a3b45;
        border-color: #6a6a6a;
    }
    .stButton>button.primary {
        background-color: #4CAF50;
        border-color: #4CAF50;
    }
    .stButton>button.primary:hover {
        background-color: #45a049;
    }
    .stFileUploader {
        background-color: #262730;
        padding: 20px;
        border-radius: 10px;
        border: 1px dashed #4a4a4a;
    }
    .chat-container {
        max-width: 1000px;
        margin: 0 auto;
        padding: 20px 0;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        display: flex;
        align-items: flex-start;
        animation: fadeIn 0.3s ease-in;
        max-width: 100%;
        margin-left: auto;
        margin-right: auto;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .user-message {
        background-color: #262730;
        border-left: 5px solid #4CAF50;
        margin-right: 20%;
    }
    .bot-message {
        background-color: #262730;
        border-left: 5px solid #2196F3;
        margin-left: 20%;
    }
    .message-avatar {
        width: 40px;
        height: 40px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-right: 1rem;
        font-weight: bold;
    }
    .user-avatar {
        background-color: #4CAF50;
        color: white;
    }
    .bot-avatar {
        background-color: #2196F3;
        color: white;
    }
    .message-content {
        flex: 1;
        line-height: 1.5;
    }
    .file-info {
        background-color: #1a1c23;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
        border: 1px solid #3a3b45;
    }
    .file-tag {
        display: inline-block;
        background-color: #2a2c35;
        padding: 5px 10px;
        border-radius: 15px;
        margin: 5px;
        font-size: 0.8em;
        border: 1px solid #4a4a4a;
    }
    .stTextInput>div>div>input {
        background-color: #262730;
        color: white;
        border: 1px solid #4a4a4a;
        max-width: 700px;
        margin: 0 auto;
    }
    .processing-status {
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
        text-align: center;
        font-weight: bold;
        max-width: 700px;
        margin-left: auto;
        margin-right: auto;
    }
    .status-processing {
        background-color: #3a3015;
        color: #FFC107;
        border: 1px solid #FFC107;
    }
    .status-success {
        background-color: #153a22;
        color: #4CAF50;
        border: 1px solid #4CAF50;
    }
    .status-error {
        background-color: #3a1515;
        color: #F44336;
        border: 1px solid #F44336;
    }
    .file-list {
        max-height: 300px;
        overflow-y: auto;
        padding: 10px;
        border: 1px solid #3a3b45;
        border-radius: 5px;
        background-color: #1a1c23;
        max-width: 700px;
        margin: 10px auto;
    }
    .streaming-response {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        display: flex;
        align-items: flex-start;
        background-color: #262730;
        border-left: 5px solid #2196F3;
        max-width: 100%;
        margin-left: 20%;
        margin-right: auto;
    }
    /* Directory mode toggle */
    .mode-toggle {
        display: flex;
        justify-content: flex-end;
        margin-bottom: 10px;
    }
    .mode-button {
        background-color: #262730;
        color: #ffffff;
        border: 1px solid #4a4a4a;
        border-radius: 5px;
        padding: 5px 10px;
        cursor: pointer;
        font-size: 0.9em;
    }
    .mode-button:hover {
        background-color: #3a3b45;
    }
    .mode-button.active {
        background-color: #2196F3;
        border-color: #2196F3;
    }
    .directory-input {
        background-color: #262730;
        padding: 20px;
        border-radius: 10px;
        border: 1px dashed #4a4a4a;
        margin-top: 10px;
    }
    .directory-path {
        background-color: #1a1c23;
        padding: 10px;
        border-radius: 5px;
        border: 1px solid #3a3b45;
        word-break: break-all;
        margin-top: 10px;
    }
    /* Center the main content */
    .main .block-container {
        max-width: 1000px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    /* Center the chat input */
    .stChatInput {
        max-width: 700px;
        margin: 0 auto;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

if "files_processed" not in st.session_state:
    st.session_state.files_processed = False

if "processing_status" not in st.session_state:
    st.session_state.processing_status = None

if "upload_mode" not in st.session_state:
    st.session_state.upload_mode = "files"  # files or directory

if "directory_path" not in st.session_state:
    st.session_state.directory_path = ""

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "rag_components" not in st.session_state:
    st.session_state.rag_components = None

if "show_clear_confirmation" not in st.session_state:
    st.session_state.show_clear_confirmation = False

# Function to process documents using your RAG system
def process_documents(files: List[Any]) -> Dict[str, Any]:
    """Process documents using the RAG system"""
    processed_files = []
    total_size = 0
    file_types = []
    
    # Initialize database if not already done
    if st.session_state.vector_db is None:
        st.session_state.vector_db = VectorDatabase()
    
    db = st.session_state.vector_db
    
    for file in files:
        # Save uploaded file to a temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.name)[1]) as tmp_file:
            tmp_file.write(file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            # Load document using your RAG system
            documents = load_document(tmp_path)
            
            # Chunk documents
            chunks = chunk_documents(documents)
            
            # Classify domain
            classifier = DomainClassifier()
            domain = classifier.classify_document(documents)
            
            # Store in database
            db.store_documents(chunks, domain, os.path.basename(file.name))
            
            file_info = {
                "name": file.name,
                "type": file.type,
                "size": file.size,
                "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "page_count": len(documents),
                "chunk_count": len(chunks),
                "domain": domain
            }
            processed_files.append(file_info)
            total_size += file.size
            file_types.append(file.type.split('/')[-1] if '/' in file.type else file.type)
            
        except Exception as e:
            st.error(f"Error processing {file.name}: {str(e)}")
        finally:
            # Clean up temporary file
            os.unlink(tmp_path)
    
    return {
        "success": True,
        "files": processed_files,
        "total_files": len(files),
        "total_size": total_size,
        "file_types": list(set(file_types)),
        "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

# Function to process a directory using your RAG system
def process_directory(directory_path: str) -> Dict[str, Any]:
    """Process all supported files in a directory using the RAG system"""
    # Initialize database if not already done
    if st.session_state.vector_db is None:
        st.session_state.vector_db = VectorDatabase()
    
    db = st.session_state.vector_db
    supported_extensions = get_supported_formats()
    processed_files = []
    total_size = 0
    file_types = []
    
    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)
        if os.path.isfile(file_path):
            file_ext = os.path.splitext(filename)[1].lower()
            if file_ext in supported_extensions:
                try:
                    # Load document using your RAG system
                    documents = load_document(file_path)
                    
                    # Chunk documents
                    chunks = chunk_documents(documents)
                    
                    # Classify domain
                    classifier = DomainClassifier()
                    domain = classifier.classify_document(documents)
                    
                    # Store in database
                    db.store_documents(chunks, domain, os.path.basename(filename))
                    
                    # Get file size
                    file_size = os.path.getsize(file_path)
                    
                    file_info = {
                        "name": filename,
                        "type": mimetypes.guess_type(filename)[0] or "unknown",
                        "size": file_size,
                        "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "page_count": len(documents),
                        "chunk_count": len(chunks),
                        "domain": domain
                    }
                    processed_files.append(file_info)
                    total_size += file_size
                    file_types.append(file_ext[1:] if file_ext.startswith('.') else file_ext)
                    
                except Exception as e:
                    st.error(f"Error processing {filename}: {str(e)}")
    
    return {
        "success": True,
        "files": processed_files,
        "total_files": len(processed_files),
        "total_size": total_size,
        "file_types": list(set(file_types)),
        "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

# Function to simulate streaming response
def generate_response_stream(response_text: str, delay: float = 0.02) -> str:
    """Generator that yields response text character by character with delay"""
    for char in response_text:
        yield char
        time.sleep(delay)

# Function to get response using your RAG system
def get_rag_response(prompt: str) -> str:
    """Generate response using the RAG system"""
    # Initialize RAG components if not already done
    if st.session_state.rag_components is None:
        st.session_state.rag_components = {
            "interpreter": QuestionInterpreter(),
            "retriever": DocumentRetriever(),
            "generator": AnswerGenerator()
        }
    
    interpreter = st.session_state.rag_components["interpreter"]
    retriever = st.session_state.rag_components["retriever"]
    generator = st.session_state.rag_components["generator"]
    
    try:
        # Step 1: Interpret the question
        style, similar_questions = interpreter.interpret_question(prompt)
        
        # Include the original question in the retrieval
        all_questions = [prompt] + similar_questions
        
        # Step 2: Retrieve, validate and rerank documents
        retrieved_docs, is_valid = retriever.retrieve_validate_rerank(
            all_questions, prompt  # Added original_question parameter
        )
        
        if not is_valid:
            return "❌ Not enough context for this question. Please try a different question or add more relevant documents to the database."
        
        # Determine the most common domain from retrieved documents
        domain_count = {}
        for doc in retrieved_docs:
            domain_count[doc['domain']] = domain_count.get(doc['domain'], 0) + 1
        
        primary_domain = max(domain_count.items(), key=lambda x: x[1])[0] if domain_count else "other"
        
        # Step 3: Generate answer
        answer = generator.generate_answer_pipeline(prompt, retrieved_docs, primary_domain, style)
        
        return answer
        
    except Exception as e:
        return f"❌ Error during processing: {e}"
def clear_database(show_confirmation=False):
    """Clear all data from the database with popup confirmation in sidebar"""
    if not show_confirmation:
        return
    
    # Create a popup confirmation in the sidebar
    st.sidebar.warning("⚠️ Are you sure you want to clear ALL data from the database?")
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        if st.sidebar.button("Yes, clear all", type="primary", use_container_width=True):
            try:
                db = VectorDatabase()
                initial_count = db.get_document_count()
                
                if initial_count == 0:
                    st.sidebar.success("✅ Database is already empty!")
                    db.close()
                    # Reset the confirmation flag
                    st.session_state.show_clear_confirmation = False
                    st.rerun()
                    return
                
                db.clear_database()
                final_count = db.get_document_count()
                
                if final_count == 0:
                    st.sidebar.success(f"✅ Successfully cleared {initial_count} documents!")
                else:
                    st.sidebar.error(f"❌ Failed to clear database. Still has {final_count} documents.")
                
                db.close()
                
                # Reset all session state
                st.session_state.messages = []
                st.session_state.uploaded_files = []
                st.session_state.files_processed = False
                st.session_state.processing_status = None
                st.session_state.upload_mode = "files"
                st.session_state.directory_path = ""
                if st.session_state.vector_db:
                    st.session_state.vector_db.close()
                st.session_state.vector_db = None
                st.session_state.rag_components = None
                st.session_state.show_clear_confirmation = False
                
                st.rerun()
            except Exception as e:
                st.sidebar.error(f"Error clearing database: {str(e)}")
    
    with col2:
        if st.sidebar.button("Cancel", use_container_width=True):
            st.session_state.show_clear_confirmation = False
            st.rerun()
    
    # Don't use st.stop() here so the main chat area still renders
    return

# Sidebar
with st.sidebar:
    clear_database(show_confirmation=st.session_state.show_clear_confirmation)
    if not st.session_state.show_clear_confirmation:
        st.title("📁 CLARIFY document assistant")
        st.markdown("---")
        
        # Mode toggle button (Files vs Directory)
        st.markdown("### Upload Mode")
        col1, col2 = st.columns([3, 1])
        with col2:
            if st.button("dir", key="mode_toggle"):
                st.session_state.upload_mode = "directory" if st.session_state.upload_mode == "files" else "files"
                st.rerun()
        
        with col1:
            mode_display = "📁 Directory Mode" if st.session_state.upload_mode == "directory" else "📄 Files Mode"
            st.markdown(f"**{mode_display}**")
        
        st.markdown("---")
        
        # Files mode
        if st.session_state.upload_mode == "files":
            uploaded_files = st.file_uploader(
                "Upload one or more files", 
                type=get_supported_formats(),
                accept_multiple_files=True
            )
            
            # Show uploaded files only if not processed yet
            if uploaded_files and not st.session_state.files_processed:
                st.markdown("### 📄 Uploaded Files")
                with st.container():
                    st.markdown('<div class="file-list">', unsafe_allow_html=True)
                    for i, file in enumerate(uploaded_files):
                        file_ext = file.name.split('.')[-1].upper() if '.' in file.name else 'FILE'
                        file_size = f"{file.size / 1024:.1f} KB" if file.size < 1024*1024 else f"{file.size / (1024*1024):.1f} MB"
                        
                        st.markdown(f"""
                        <div class="file-info">
                            <strong>📄 {file.name}</strong><br>
                            <span class="file-tag">{file_ext}</span>
                            <span class="file-tag">{file_size}</span>
                            <span class="file-tag">{file.type}</span>
                        </div>
                        """, unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Process Document button
                if st.button("⚙️ Process Documents", type="primary", use_container_width=True):
                    if len(uploaded_files) == 0:
                        st.error("No files to process. Please upload at least one file.")
                    else:
                        # Show processing status
                        status_placeholder = st.empty()
                        status_placeholder.markdown(
                            '<div class="processing-status status-processing">🔄 Processing documents...</div>', 
                            unsafe_allow_html=True
                        )
                        
                        try:
                            # Process the documents
                            result = process_documents(uploaded_files)
                            
                            if result["success"]:
                                # Update session state
                                st.session_state.uploaded_files = result["files"]
                                st.session_state.files_processed = True
                                
                                # Update status to success
                                status_placeholder.markdown(
                                    f'<div class="processing-status status-success">✅ Successfully processed {result["total_files"]} files!</div>', 
                                    unsafe_allow_html=True
                                )
                                
                                # Add system message about file processing
                                file_names = ", ".join([f["name"] for f in result["files"]])
                                st.session_state.messages = [{
                                    "role": "assistant", 
                                    "content": f"✅ I've successfully processed your files: {file_names}. You can now ask me questions about any of them!"
                                }]
                                
                                st.success(f"Processed {result['total_files']} files successfully!")
                            else:
                                status_placeholder.markdown(
                                    '<div class="processing-status status-error">❌ Error processing documents</div>', 
                                    unsafe_allow_html=True
                                )
                                st.error("Failed to process documents")
                                
                        except Exception as e:
                            status_placeholder.markdown(
                                '<div class="processing-status status-error">❌ Error processing documents</div>', 
                                unsafe_allow_html=True
                            )
                            st.error(f"Error: {str(e)}")
        
        # Directory mode
        else:
            st.markdown("### 📁 Select Directory")
            st.markdown("Enter directory path containing your documents")
            
            # Text input for directory path
            directory_path = st.text_input(
                "Directory Path", 
                value=st.session_state.directory_path,
                placeholder="/path/to/your/documents"
            )
            
            # Update session state
            st.session_state.directory_path = directory_path
            
            # Show selected directory
            if st.session_state.directory_path:
                st.markdown("### Selected Directory")
                st.markdown(f"""
                <div class="directory-path">
                    {st.session_state.directory_path}
                </div>
                """, unsafe_allow_html=True)
                
                # Process Directory button
                if st.button("⚙️ Process Directory", type="primary", use_container_width=True):
                    if not st.session_state.directory_path:
                        st.error("Please enter a directory path first.")
                    elif not os.path.exists(st.session_state.directory_path):
                        st.error("The specified directory does not exist.")
                    elif not os.path.isdir(st.session_state.directory_path):
                        st.error("The specified path is not a directory.")
                    else:
                        # Show processing status
                        status_placeholder = st.empty()
                        status_placeholder.markdown(
                            '<div class="processing-status status-processing">🔄 Scanning directory and processing files...</div>', 
                            unsafe_allow_html=True
                        )
                        
                        try:
                            # Process the directory
                            result = process_directory(st.session_state.directory_path)
                            
                            if result["success"] and result["total_files"] > 0:
                                # Update session state
                                st.session_state.uploaded_files = result["files"]
                                st.session_state.files_processed = True
                                
                                # Update status to success
                                status_placeholder.markdown(
                                    f'<div class="processing-status status-success">✅ Successfully processed {result["total_files"]} files from directory!</div>', 
                                    unsafe_allow_html=True
                                )
                                
                                # Add system message about file processing
                                file_names = ", ".join([f["name"] for f in result["files"]])
                                st.session_state.messages = [{
                                    "role": "assistant", 
                                    "content": f"✅ I've successfully processed {result['total_files']} files from '{st.session_state.directory_path}'. You can now ask me questions about them!"
                                }]
                                
                                st.success(f"Processed {result['total_files']} files from directory successfully!")
                            elif result["total_files"] == 0:
                                status_placeholder.markdown(
                                    '<div class="processing-status status-error">❌ No supported files found in directory</div>', 
                                    unsafe_allow_html=True
                                )
                                st.error("No supported files found in the specified directory")
                            else:
                                status_placeholder.markdown(
                                    '<div class="processing-status status-error">❌ Error processing directory</div>', 
                                    unsafe_allow_html=True
                                )
                                st.error("Failed to process directory")
                                
                        except Exception as e:
                            status_placeholder.markdown(
                                '<div class="processing-status status-error">❌ Error processing directory</div>', 
                                unsafe_allow_html=True
                            )
                            st.error(f"Error: {str(e)}")
        
        # Display processed files info if available (only show after processing)
        if st.session_state.files_processed and st.session_state.uploaded_files:
            st.markdown("### 📊 Processed Files")
            with st.container():
                total_files = len(st.session_state.uploaded_files)
                total_size = sum(f["size"] for f in st.session_state.uploaded_files)
                size_str = f"{total_size / 1024:.1f} KB" if total_size < 1024*1024 else f"{total_size / (1024*1024):.1f} MB"
                
                st.markdown(f"""
                <div class="file-info">
                    <strong>Files Processed:</strong> {total_files}<br>
                    <strong>Total Size:</strong> {size_str}<br>
                    <strong>Processed At:</strong> {st.session_state.uploaded_files[0]['processed_at']}
                </div>
                """, unsafe_allow_html=True)
                
                with st.expander("📄 View Individual Files"):
                    for i, file in enumerate(st.session_state.uploaded_files):
                        with st.container():
                            st.markdown(f"""
                            <div class="file-info">
                                <strong>{file['name']}</strong><br>
                                <span class="file-tag">{file['type'].split('/')[-1] if '/' in file['type'] else file['type']}</span>
                                <span class="file-tag">{file['size'] / 1024:.1f} KB</span>
                                <span class="file-tag">{file['domain']}</span>
                                <span class="file-tag">{file['page_count']} pages</span>
                                <span class="file-tag">{file['chunk_count']} chunks</span>
                            </div>
                            """, unsafe_allow_html=True)
        
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                # Keep processed files but clear chat history
                if st.session_state.files_processed and st.session_state.uploaded_files:
                    file_names = ", ".join([f["name"] for f in st.session_state.uploaded_files])
                    st.session_state.messages = [{
                        "role": "assistant", 
                        "content": f"✅ I've reset our conversation. I'm still ready to answer questions about your files: {file_names}"
                    }]
                else:
                    st.session_state.messages = []
                st.success("Chat history cleared!")
        
        with col2:
            if st.button("🔄 Reset All", use_container_width=True):
                st.session_state.show_clear_confirmation = True
                st.rerun()
        
        st.markdown("""
        ### 💡 Tips
        - Toggle between file upload and directory mode using the "dir" button
        - In directory mode, you can process all files from a folder at once
        - Click "Process Documents" or "Process Directory" to analyze your files
        - Ask specific questions about any of the processed files
        - Use "Clear Chat" to start a new conversation while keeping your files
        - Use "Reset All" to start completely fresh
        """)


# Main chat interface
st.title("CLARIFY: chat with your document")

# Wrap chat in a centered container
st.markdown('<div class="chat-container">', unsafe_allow_html=True)

# Display chat messages
for message in st.session_state.messages:
    with st.container():
        role = message["role"]
        content = message["content"]
        
        if role == "user":
            avatar_class = "user-avatar"
            message_class = "user-message"
            avatar_text = "You"
        else:
            avatar_class = "bot-avatar"
            message_class = "bot-message"
            avatar_text = "Bot"
        
        st.markdown(f"""
        <div class="chat-message {message_class}">
            <div class="message-avatar {avatar_class}">{avatar_text[0]}</div>
            <div class="message-content">{content}</div>
        </div>
        """, unsafe_allow_html=True)

# Chat input
if prompt := st.chat_input("Ask me about your files..."):
    if not st.session_state.files_processed or len(st.session_state.uploaded_files) == 0:
        st.error("Please upload and process files first before asking questions.")
    else:
        # Add user message to chat immediately
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Rerun to display user message immediately
        st.rerun()

# Check if the last message is from user (meaning we need to generate a response)
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user" and st.session_state.files_processed:
    # Get the user's prompt
    user_prompt = st.session_state.messages[-1]["content"]
    
    # Generate response using RAG system
    response_content = get_rag_response(user_prompt)
    
    # Create a placeholder for the streaming response
    response_placeholder = st.empty()
    
    # Initialize empty response
    full_response = ""
    
    # Stream the response character by character (without typing dots)
    for char in generate_response_stream(response_content):
        full_response += char
        with response_placeholder.container():
            st.markdown(f"""
            <div class="streaming-response">
                <div class="message-avatar bot-avatar">B</div>
                <div class="message-content">{full_response}▌</div>
            </div>
            """, unsafe_allow_html=True)
    
    # Remove the cursor after completion
    with response_placeholder.container():
        st.markdown(f"""
        <div class="chat-message bot-message">
            <div class="message-avatar bot-avatar">B</div>
            <div class="message-content">{full_response}</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Add the complete response to session state
    st.session_state.messages.append({"role": "assistant", "content": full_response})
    
    # Rerun to ensure proper display
    st.rerun()

# Show welcome message if no messages yet
if len(st.session_state.messages) == 0:
    st.markdown("""
    <div class="chat-message bot-message">
        <div class="message-avatar bot-avatar">B</div>
        <div class="message-content">
            👋 Welcome to clarify! Upload files or select a directory using the sidebar, process them, and then ask me questions about them using Retrieval Augmented Generation.
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)  # Close chat-container

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #6a6a6a; font-size: 0.8em;'>"
    "clarify • Upload, process, and chat about your documents using RAG"
    "</div>",
    unsafe_allow_html=True
)