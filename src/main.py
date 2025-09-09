import argparse
import os
import sys
from typing import List
from langchain_core.documents import Document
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

def main():
    parser = argparse.ArgumentParser(
        description="CLI RAG AI - Document Processing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/main.py process document.pdf          # Process a single file
  python src/main.py process ./documents/          # Process a directory
  python src/main.py clear                         # Clear all data
  python src/main.py stats                         # Show database statistics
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

if __name__ == "__main__":
    main()