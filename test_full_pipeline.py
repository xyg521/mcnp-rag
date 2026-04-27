#!/usr/bin/env python3
"""
Test the full pipeline: parsing, chunking, and index building.
测试完整流程：解析、分块和索引构建。
"""

import sys
import json
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.data_ingestion.chunking import chunk_document
from src.data_ingestion.index_builder import build_index_from_chunks
from src.utils.config import settings

def test_full_pipeline():
    """Test the full pipeline from cache to index."""
    print("\n" + "="*70)
    print("Testing full pipeline: cache -> chunking -> index building")
    print("测试完整流程：缓存 -> 分块 -> 索引构建")
    print("="*70)

    # 1. Load from cache file
    cache_file = "knowledge_base/parsed/AnMCNPPrimer_PyPDF_20260423_130137.json"
    cache_path = Path(cache_file)

    if not cache_path.exists():
        print(f"[ERROR] Cache file not found: {cache_file}")
        return False

    print(f"\n1. Loading from cache: {cache_file}")
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            result = json.load(f)

        text = result.get("text", "")
        metadata = result.get("metadata", {})

        print(f"   Text length: {len(text):,} characters")
        print(f"   Pages: {metadata.get('pages', 'N/A')}")
        print(f"   Parser: {metadata.get('parser', 'N/A')}")

        # Extract filename from cache path
        filename = cache_path.stem
        if "_PyPDF_" in filename:
            filename = filename.split("_PyPDF_")[0]

    except Exception as e:
        print(f"[ERROR] Failed to load cache: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 2. Chunk the document
    print(f"\n2. Chunking document...")
    try:
        chunks = chunk_document(
            text=text,
            metadata=metadata,
            source_type="manual",
            filename=filename,
            mcnp_version="5",
            topic="primer",
        )

        print(f"   Generated {len(chunks)} chunks")

        # Show chunk statistics
        parent_chunks = [c for c in chunks if c.chunk_type == "parent"]
        child_chunks = [c for c in chunks if c.chunk_type == "child"]
        print(f"   - Parent chunks: {len(parent_chunks)}")
        print(f"   - Child chunks: {len(child_chunks)}")

        # Check page information
        chunks_with_pages = [c for c in chunks if c.start_page is not None]
        print(f"   - Chunks with page info: {len(chunks_with_pages)}/{len(chunks)}")

        # Show page ranges
        if chunks_with_pages:
            page_ranges = {}
            for chunk in chunks_with_pages[:5]:  # Show first 5
                if chunk.start_page and chunk.end_page:
                    range_str = f"{chunk.start_page}-{chunk.end_page}"
                elif chunk.start_page:
                    range_str = str(chunk.start_page)
                else:
                    range_str = "N/A"

                if range_str not in page_ranges:
                    page_ranges[range_str] = 0
                page_ranges[range_str] += 1

            print(f"   - Page ranges (first 5):")
            for range_str, count in sorted(page_ranges.items()):
                print(f"     {range_str}: {count} chunks")

    except Exception as e:
        print(f"[ERROR] Failed to chunk document: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 3. Build index
    print(f"\n3. Building index...")
    try:
        # Reset existing index
        builder = build_index_from_chunks(chunks, reset=True, build_bm25=True)

        stats = builder.get_stats()
        print(f"   Index built successfully:")
        print(f"   - Chroma documents: {stats['chroma_documents']}")
        print(f"   - BM25 documents: {stats['bm25_documents']}")
        print(f"   - Embedding model: {stats['embedding_model']}")

        # Check saved files
        vector_db_dir = settings.vector_db_dir
        print(f"\n4. Checking saved files in {vector_db_dir}:")

        # Check Chroma directory
        chroma_dir = Path(settings.chroma_persist_directory)
        if chroma_dir.exists():
            chroma_files = list(chroma_dir.rglob("*"))
            print(f"   - Chroma files: {len(chroma_files)} files")
            for file in chroma_files[:3]:  # Show first 3
                print(f"     {file.relative_to(chroma_dir)}")
        else:
            print(f"   - Chroma directory not found: {chroma_dir}")

        # Check BM25 index
        bm25_file = vector_db_dir / "bm25_index.pkl"
        if bm25_file.exists():
            print(f"   - BM25 index: {bm25_file.stat().st_size:,} bytes")
        else:
            print(f"   - BM25 index not found: {bm25_file}")

        # Check metadata
        metadata_file = vector_db_dir / "chunk_metadata.json"
        if metadata_file.exists():
            print(f"   - Metadata: {metadata_file.stat().st_size:,} bytes")

            # Load and check metadata
            with open(metadata_file, "r", encoding="utf-8") as f:
                saved_metadata = json.load(f)

            print(f"   - Saved metadata for {len(saved_metadata)} chunks")

            # Check for old bug (pages=46)
            pages_46_count = 0
            for item in saved_metadata:
                meta = item["metadata"]
                pages = meta.get("pages", "")
                if pages == "46":
                    pages_46_count += 1

            if pages_46_count > 0:
                print(f"   [WARNING] Found {pages_46_count} chunks with pages=46 (old bug)")
            else:
                print(f"   [OK] No chunks with pages=46 (bug fixed!)")

            # Show some examples
            print(f"\n   Example chunk metadata:")
            for i, item in enumerate(saved_metadata[:3]):
                meta = item["metadata"]
                pages = meta.get("pages", "N/A")
                start_page = meta.get("start_page", "N/A")
                end_page = meta.get("end_page", "N/A")
                chunk_type = meta.get("chunk_type", "N/A")
                print(f"     Chunk {i+1} ({chunk_type}): pages={pages}, start={start_page}, end={end_page}")
        else:
            print(f"   - Metadata file not found: {metadata_file}")

        print(f"\n" + "="*70)
        print("Full pipeline test completed successfully!")
        print("="*70)
        return True

    except Exception as e:
        print(f"[ERROR] Failed to build index: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    try:
        success = test_full_pipeline()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n[ERROR] Script failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)