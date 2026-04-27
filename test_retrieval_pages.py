#!/usr/bin/env python3
"""
Test retrieval with page information.
测试检索功能，检查页面信息。
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.retrieval.retriever import HybridRetriever

def test_retrieval():
    """Test retrieval with page information."""
    print("\n" + "="*70)
    print("Testing retrieval with page information")
    print("测试检索功能，检查页面信息")
    print("="*70)

    # Initialize retriever
    print("\nInitializing retriever...")
    retriever = HybridRetriever()
    stats = retriever.get_collection_stats()
    print(f"Retriever stats: {stats}")

    # Test queries
    test_queries = [
        "Monte Carlo radiation transport",
        "MCNP input file format",
        "neutron cross sections",
        "geometry specification",
    ]

    for query in test_queries:
        print(f"\n{'='*50}")
        print(f"Query: {query}")
        print(f"{'='*50}")

        results = retriever.hybrid_search(query, top_k=3)

        if not results:
            print("No results found.")
            continue

        print(f"Found {len(results)} results:")
        for i, result in enumerate(results):
            print(f"\n--- Result {i+1} (Score: {result.score:.4f}, Method: {result.retrieval_method}) ---")
            print(f"Chunk ID: {result.chunk_id}")
            print(f"Chunk Type: {result.chunk_type}")
            print(f"Source: {result.metadata.get('filename', 'Unknown')}")

            # Check page information
            pages = result.metadata.get('pages', 'N/A')
            start_page = result.metadata.get('start_page', 'N/A')
            end_page = result.metadata.get('end_page', 'N/A')

            print(f"Pages: {pages}")
            print(f"Start page: {start_page}")
            print(f"End page: {end_page}")

            # Show if pages is a range (not just "46")
            if pages != 'N/A' and pages != '46' and '-' in str(pages):
                print(f"  [OK] Page range is specific: {pages}")
            elif pages == '46':
                print(f"  [WARNING] Pages is still 46 (old bug may persist)")

            # Text preview
            text_preview = result.text[:200].replace('\n', ' ')
            if len(result.text) > 200:
                text_preview += "..."
            try:
                print(f"\nText preview:\n{text_preview}")
            except UnicodeEncodeError:
                # Fallback for Windows console encoding issues
                safe_text = text_preview.encode('gbk', errors='ignore').decode('gbk', errors='ignore')
                print(f"\nText preview:\n{safe_text}")

    print("\n" + "="*70)
    print("Retrieval test completed!")
    print("="*70)
    return True

if __name__ == "__main__":
    try:
        success = test_retrieval()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n[ERROR] Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)