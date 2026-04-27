#!/usr/bin/env python3
"""
Build index with real PDF to verify page information fix.
使用真实PDF构建索引以验证页面信息修复。
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.data_ingestion.document_parser import parse_document
from src.data_ingestion.chunking import chunk_document
from src.data_ingestion.index_builder import build_index_from_chunks
from src.utils.config import settings

def build_real_index():
    """Build index with real PDF document."""
    print("\n" + "="*70)
    print("Building index with real PDF document")
    print("使用真实PDF文档构建索引")
    print("="*70)

    pdf_path = settings.documents_dir / "AnMCNPPrimer.pdf"
    if not pdf_path.exists():
        print(f"[ERROR] PDF file not found: {pdf_path}")
        return False

    print(f"\nPDF file: {pdf_path}")
    print(f"File size: {pdf_path.stat().st_size:,} bytes")

    # Parse document with PyPDF (no API key required)
    print("\nParsing PDF with PyPDF...")
    try:
        result = parse_document(
            pdf_path,
            use_llama_cloud=False,
            use_llama_parse=False,  # Use PyPDF
        )
        text = result["text"]
        metadata = result["metadata"]

        print(f"Parsed successfully:")
        print(f"  - Text length: {len(text):,} characters")
        print(f"  - Pages: {metadata.get('pages', 'N/A')}")
        print(f"  - Parser: {metadata.get('parser', 'N/A')}")

        # Check if page_details is available
        if "page_details" in metadata:
            page_details = metadata["page_details"]
            print(f"  - Page details: {len(page_details)} pages")
            for i, page in enumerate(page_details[:3]):  # Show first 3 pages
                page_num = page.get("page_num", i+1)
                text_preview = page.get("text", "")[:50].replace("\n", " ")
                print(f"    Page {page_num}: {text_preview}...")
        else:
            print(f"  - Page details: NOT available (using PyPDF)")
            # PyPDF doesn't return page_details in our current implementation
            # But we added it, so it should be there

    except Exception as e:
        print(f"[ERROR] Failed to parse PDF: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Chunk document
    print("\nChunking document...")
    try:
        chunks = chunk_document(
            text=text,
            metadata=metadata,
            source_type="manual",
            filename=pdf_path.name,
            mcnp_version="5",
            topic="primer",
        )
        print(f"Generated {len(chunks)} chunks")

        # Check page information in first few chunks
        print("\nChecking page information in chunks:")
        for i, chunk in enumerate(chunks[:5]):  # Show first 5 chunks
            pages_info = chunk.metadata.get("pages", "N/A")
            start_page = chunk.start_page
            end_page = chunk.end_page
            print(f"  Chunk {i+1} ({chunk.chunk_type}): pages={pages_info}, start={start_page}, end={end_page}")
            if pages_info != "N/A" and pages_info != "46":
                print(f"    [OK] Page range is NOT 46 (fixed!)")

    except Exception as e:
        print(f"[ERROR] Failed to chunk document: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Build index
    print("\nBuilding index...")
    try:
        # Reset existing index
        builder = build_index_from_chunks(chunks, reset=True, build_bm25=True)

        stats = builder.get_stats()
        print(f"\nIndex built successfully:")
        print(f"  - Chroma documents: {stats['chroma_documents']}")
        print(f"  - BM25 documents: {stats['bm25_documents']}")
        print(f"  - Embedding model: {stats['embedding_model']}")

        # Check saved metadata
        metadata_path = settings.vector_db_dir / "chunk_metadata.json"
        if metadata_path.exists():
            import json
            with open(metadata_path, "r", encoding="utf-8") as f:
                saved_metadata = json.load(f)

            print(f"\nSaved metadata for {len(saved_metadata)} chunks")
            # Check if any chunk has pages=46 (old bug)
            pages_46_count = 0
            for item in saved_metadata:
                meta = item["metadata"]
                pages = meta.get("pages", "")
                if pages == "46":
                    pages_46_count += 1

            if pages_46_count > 0:
                print(f"  [WARNING] Found {pages_46_count} chunks with pages=46 (old bug)")
            else:
                print(f"  [OK] No chunks with pages=46 (bug fixed!)")

            # Show some examples
            print(f"\nExample chunk metadata:")
            for i, item in enumerate(saved_metadata[:3]):
                meta = item["metadata"]
                pages = meta.get("pages", "N/A")
                start_page = meta.get("start_page", "N/A")
                end_page = meta.get("end_page", "N/A")
                chunk_type = meta.get("chunk_type", "N/A")
                print(f"  Chunk {i+1} ({chunk_type}): pages={pages}, start={start_page}, end={end_page}")

        print("\n" + "="*70)
        print("Index build completed successfully!")
        print("="*70)
        return True

    except Exception as e:
        print(f"[ERROR] Failed to build index: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    try:
        success = build_real_index()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n[ERROR] Script failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)