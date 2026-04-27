#!/usr/bin/env python3
"""
Test page information fix.
测试页面信息修复。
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

def test_page_info():
    """Test that page information is preserved."""
    print("\n" + "="*70)
    print("Testing page information preservation")
    print("测试页面信息保留")
    print("="*70)

    # Create a simple multi-page text
    pages = [
        {"page_num": 1, "text": "Page 1 content. This is the first page."},
        {"page_num": 2, "text": "Page 2 content. This is the second page."},
        {"page_num": 3, "text": "Page 3 content. This is the third page."},
    ]

    # Combine text
    combined_text = "\n".join([page["text"] for page in pages])

    # Create metadata with page details
    metadata = {
        "source": "test.pdf",
        "parser": "test",
        "pages": len(pages),
        "page_details": pages,
    }

    print(f"\nTest document: {len(pages)} pages, {len(combined_text)} characters")

    # Chunk the document
    print("\nChunking document...")
    chunks = chunk_document(
        text=combined_text,
        metadata=metadata,
        source_type="manual",
        filename="test.pdf",
        mcnp_version="5",
        topic="test",
    )

    print(f"Generated {len(chunks)} chunks")

    # Check page information in chunks
    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i+1} ({chunk.chunk_type}):")
        print(f"  Text preview: {chunk.text[:50]}...")
        print(f"  Start page: {chunk.start_page}")
        print(f"  End page: {chunk.end_page}")
        print(f"  Chunk ID: {chunk.chunk_id}")

        # Check if page info is in metadata
        if "start_page" in chunk.metadata:
            print(f"  Metadata start_page: {chunk.metadata['start_page']}")
        if "end_page" in chunk.metadata:
            print(f"  Metadata end_page: {chunk.metadata['end_page']}")
        if "pages" in chunk.metadata:
            print(f"  Metadata pages: {chunk.metadata['pages']}")

    # Build index
    print("\nBuilding index...")
    builder = build_index_from_chunks(chunks, reset=True, build_bm25=True)

    # Get stats
    stats = builder.get_stats()
    print(f"\nIndex stats: {stats}")

    # Save metadata
    builder.save_metadata()

    # Check saved metadata
    metadata_path = settings.vector_db_dir / "chunk_metadata.json"
    if metadata_path.exists():
        import json
        with open(metadata_path, "r", encoding="utf-8") as f:
            saved_metadata = json.load(f)

        print(f"\nSaved metadata for {len(saved_metadata)} chunks")
        for i, item in enumerate(saved_metadata[:3]):  # Show first 3
            meta = item["metadata"]
            pages_info = meta.get("pages", "N/A")
            start_page = meta.get("start_page", "N/A")
            end_page = meta.get("end_page", "N/A")
            print(f"  Chunk {i+1}: pages={pages_info}, start={start_page}, end={end_page}")

    print("\n" + "="*70)
    print("Test completed!")
    print("="*70)
    return True

if __name__ == "__main__":
    try:
        success = test_page_info()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n[ERROR] Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)