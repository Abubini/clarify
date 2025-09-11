import argparse
import os
import sys
from typing import List
from langchain_core.documents import Document
from src.generation.answer_generator import AnswerGenerator
from src.retrieval.document_retriever import DocumentRetriever
from src.retrieval.question_interpreter import QuestionInterpreter
from src.data_processing.loader import get_supported_formats
from src.data_processing import (
    load_document, chunk_documents, 
    DomainClassifier, VectorDatabase
)
from src.config import config
import langsmith

# Initialize LangSmith
langsmith_client = langsmith.Client()

def process_single_file(file_path: str, db: VectorDatabase):
    """Process a single file and store in database"""
    print(f"📄 Processing: {file_path}")
    
    # Load document
    documents = load_document(file_path)
    print(f"   Loaded {len(documents)} pages")
    
    # Chunk documents
    chunks = chunk_documents(documents)
    print(f"   Created {len(chunks)} chunks")
    
    # Classify domain
    classifier = DomainClassifier()
    domain = classifier.classify_document(documents)
    print(f"   Domain classified as: {domain}")
    
    # Store in database
    db.store_documents(chunks, domain, os.path.basename(file_path))
    print(f"   ✅ Stored {len(chunks)} chunks in database")

def process_directory(directory_path: str):
    """Process all supported files in a directory"""
    db = VectorDatabase()
    supported_extensions = get_supported_formats()
    
    print(f"📁 Processing directory: {directory_path}")
    print(f"   Found {db.get_document_count()} existing documents in database")
    
    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)
        if os.path.isfile(file_path):
            file_ext = os.path.splitext(filename)[1].lower()
            if file_ext in supported_extensions:
                try:
                    process_single_file(file_path, db)
                except Exception as e:
                    print(f"❌ Error processing {filename}: {str(e)}")
    
    total_count = db.get_document_count()
    print(f"\n🎉 Processing complete! Total documents in database: {total_count}")
    db.close()

def clear_database():
    """Clear all data from the database"""
    confirm = input("⚠️  Are you sure you want to clear ALL data from the database? (y/N): ")
    if confirm.lower() not in ['y', 'yes']:
        print("Operation cancelled.")
        return
    
    db = VectorDatabase()
    initial_count = db.get_document_count()
    
    if initial_count == 0:
        print("✅ Database is already empty!")
        db.close()
        return
    
    db.clear_database()
    final_count = db.get_document_count()
    
    if final_count == 0:
        print(f"✅ Successfully cleared {initial_count} documents!")
    else:
        print(f"❌ Failed to clear database. Still has {final_count} documents.")
    
    db.close()

def show_database_stats():
    """Show current database statistics"""
    db = VectorDatabase()
    count = db.get_document_count()
    
    print("\n📊 Database Statistics:")
    print(f"   Total documents: {count}")
    
    if count > 0:
        # Get domain distribution
        with db.conn.cursor() as cur:
            cur.execute("""
                SELECT domain, COUNT(*) as count 
                FROM documents 
                GROUP BY domain 
                ORDER BY count DESC
            """)
            domains = cur.fetchall()
            print("   Domain distribution:")
            for domain, domain_count in domains:
                print(f"     - {domain}: {domain_count} documents")
    
    db.close()

def chat_mode():
    """Interactive chat mode for complete RAG pipeline"""
    interpreter = QuestionInterpreter()
    retriever = DocumentRetriever()
    generator = AnswerGenerator()
    
    print("\n💬 Chat Mode - Complete RAG Pipeline")
    print("   Type your question and press Enter to get answers")
    print("   Type 'quit', 'exit', or 'q' to return to main menu")
    print("   " + "="*60)
    
    while True:
        try:
            question = input("\n🤔 Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Exiting chat mode...")
                break
            
            if not question:
                continue
            
            # Step 1: Interpret the question
            print("🔍 Analyzing question...")
            style, similar_questions = interpreter.interpret_question(question)
            
            # Include the original question in the retrieval
            all_questions = [question] + similar_questions
            
            # Display interpretation results
            print(f"   📋 Style: {style}")
            print(f"   🔄 Generated {len(similar_questions)} similar questions")
            
            # Step 2: Retrieve, validate and rerank documents
            # Pass both all_questions (for retrieval) and the original question (for validation)
            retrieved_docs, is_valid = retriever.retrieve_validate_rerank(
                all_questions, question  # Added original_question parameter
            )
            
            if not is_valid:
                print("\n❌ Not enough context for this question.")
                print("   Please try a different question or add more relevant documents to the database.")
                continue
            
            # Determine the most common domain from retrieved documents
            domain_count = {}
            for doc in retrieved_docs:
                domain_count[doc['domain']] = domain_count.get(doc['domain'], 0) + 1
            
            primary_domain = max(domain_count.items(), key=lambda x: x[1])[0] if domain_count else "other"
            print(f"   🏷️  Primary domain: {primary_domain}")
            
            # Step 3: Generate answer
            answer = generator.generate_answer_pipeline(question, retrieved_docs, primary_domain, style)
            
            # Display the answer
            print(f"\n🤖 Answer:")
            print("   " + "="*50)
            print(answer)
            print("   " + "="*50)
                
        except KeyboardInterrupt:
            print("\n👋 Exiting chat mode...")
            retriever.close()
            break
        except Exception as e:
            print(f"❌ Error during processing: {e}")
        # finally:
        #     retriever.close()

def main():
    parser = argparse.ArgumentParser(
        description="CLI RAG AI - Document Processing, Question Interpretation & Retrieval",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/main.py process document.pdf          # Process a single file
  python src/main.py process ./documents/          # Process a directory
  python src/main.py clear                         # Clear all data
  python src/main.py stats                         # Show database statistics
  python src/main.py chat                          # Enter question interpretation & retrieval mode
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')
    
    # Process command
    process_parser = subparsers.add_parser('process', help='Process files or directories')
    process_parser.add_argument("path", help="File or directory path to process")
    process_parser.add_argument("--type", choices=["file", "dir"], default="file",
                               help="Type of input (file or directory)")
    
    # Clear command
    subparsers.add_parser('clear', help='Clear all data from the database')
    
    # Stats command
    subparsers.add_parser('stats', help='Show database statistics')
    
    # Chat command
    subparsers.add_parser('chat', help='Enter question interpretation & retrieval mode')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    if args.command == 'process':
        if args.type == "file":
            db = VectorDatabase()
            process_single_file(args.path, db)
            db.close()
        else:
            process_directory(args.path)
    
    elif args.command == 'clear':
        clear_database()
    
    elif args.command == 'stats':
        show_database_stats()
    
    elif args.command == 'chat':
        chat_mode()

if __name__ == "__main__":
    main()