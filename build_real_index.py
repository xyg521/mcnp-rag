#!/usr/bin/env python3
"""
Full Pipeline: Parse → Clean → Chunk → Index
Runs the entire data ingestion pipeline end-to-end.
"""
import json
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.data_ingestion import (
    parse_document,
    DocumentCleaner,
    chunk_markdown_files,
    build_index_from_chunks,
)
from src.utils.config import settings


def step1_parse(pdf_path: Path, use_llamaparse: bool = True) -> dict:
    """Step 1: Parse PDF → raw text + JSON cache."""
    print("\n" + "=" * 60)
    print("STEP 1: Parse PDF")
    print("=" * 60)

    if not pdf_path.exists():
        print(f"[ERROR] PDF not found: {pdf_path}")
        sys.exit(1)

    print(f"  PDF:     {pdf_path}")
    print(f"  Parser:  {'LlamaParse' if use_llamaparse else 'PyPDF'}")
    print(f"  Size:    {pdf_path.stat().st_size:,} bytes")

    result = parse_document(
        pdf_path,
        use_llama_cloud=False,
        use_llama_parse=use_llamaparse,
    )
    text = result["text"]
    metadata = result["metadata"]

    print(f"\n  Result:")
    print(f"    Text length:  {len(text):,} chars")
    print(f"    Pages:        {metadata.get('pages', 'N/A')}")
    print(f"    Parser:       {metadata.get('parser', 'N/A')}")
    print(f"    Cached to:    {settings.data_dir / 'parsed' / '*.json|*.txt'}")

    return result


def step2_clean(result: dict, source_name: str) -> dict:
    """Step 2: Clean parsed text → Markdown files."""
    print("\n" + "=" * 60)
    print("STEP 2: Clean & Convert to Markdown")
    print("=" * 60)

    cleaner = DocumentCleaner()
    paths = cleaner.process_parsed_text(
        raw_text=result["text"],
        source_name=source_name,
        metadata=result.get("metadata"),
    )

    print(f"\n  Output files:")
    for key, path in paths.items():
        size = Path(path).stat().st_size if Path(path).is_file() else 0
        unit = "KB" if size < 10_000 else "MB"
        display = size / 1024 if unit == "KB" else size / (1024 * 1024)
        if Path(path).is_file():
            print(f"    {key:20s} → {path} ({display:.1f} {unit})")
        else:
            print(f"    {key:20s} → {path}/")

    return paths


def step3_chunk(md_dir: Path) -> list:
    """Step 3: Chunk markdown files → parent/child chunks."""
    print("\n" + "=" * 60)
    print("STEP 3: Markdown-Aware Chunking")
    print("=" * 60)

    chunks = chunk_markdown_files(
        md_dir=md_dir,
        mcnp_version="5",
        topic="primer",
    )

    parents = [c for c in chunks if c.chunk_type == "parent"]
    children = [c for c in chunks if c.chunk_type == "child"]

    print(f"\n  Results:")
    print(f"    Total chunks: {len(chunks)}")
    print(f"    Parent:       {len(parents)}")
    print(f"    Child:        {len(children)}")

    if parents:
        avg_p = sum(len(c.text) for c in parents) / len(parents)
        print(f"    Avg parent:   {avg_p:.0f} chars")
    if children:
        avg_c = sum(len(c.text) for c in children) / len(children)
        print(f"    Avg child:    {avg_c:.0f} chars")

    # Show sample chunk structure
    print(f"\n  Chunk samples (first 3):")
    for i, chunk in enumerate(chunks[:3]):
        heading = chunk.metadata.get("section_heading", "")
        n_chars = len(chunk.text)
        print(f"    [{chunk.chunk_type:6s}] #{i + 1} heading='{heading[:50]}' ({n_chars} chars)")

    # Save chunk summary for user inspection
    chunks_dir = settings.data_dir / "vector_db"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    summary_path = chunks_dir / "chunk_summary.json"
    summary = []
    for c in chunks:
        summary.append({
            "chunk_id": c.chunk_id,
            "type": c.chunk_type,
            "parent_id": c.parent_id,
            "section": c.metadata.get("section_heading", ""),
            "chapter": c.metadata.get("chapter", ""),
            "n_chars": len(c.text),
            "filename": c.metadata.get("filename", ""),
            "text_preview": c.text[:200],
        })
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n  Chunk summary saved: {summary_path}")

    return chunks


def step4_index(chunks: list) -> None:
    """Step 4: Build ChromaDB + BM25 index."""
    print("\n" + "=" * 60)
    print("STEP 4: Build Vector Index")
    print("=" * 60)

    builder = build_index_from_chunks(chunks, reset=True, build_bm25=True)
    stats = builder.get_stats()

    print(f"\n  Results:")
    print(f"    Chroma docs:  {stats.get('chroma_documents', 0)}")
    print(f"    BM25 docs:    {stats.get('bm25_documents', 0)}")
    print(f"    Embedding:    {stats.get('embedding_model', 'N/A')}")
    print(f"    DB location:  {settings.chroma_persist_directory}")

    # Show indexed content sample
    print(f"\n  Indexed chunks (first 3 metadata):")
    meta_path = settings.vector_db_dir / "chunk_metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta_list = json.load(f)
        for i, item in enumerate(meta_list[:3]):
            m = item["metadata"]
            print(f"    #{i + 1}: type={m.get('chunk_type','?')}, "
                  f"section='{m.get('section_heading','')[:40]}', "
                  f"file={m.get('filename','')}")


def main():
    """Run the full pipeline."""
    pdf_path = settings.documents_dir / "AnMCNPPrimer.pdf"

    print("=" * 70)
    print("MCNP5 RAG — Full Data Ingestion Pipeline")
    print("=" * 70)

    # Step 1: Parse
    result = step1_parse(pdf_path, use_llamaparse=True)

    # Derive source name from the cached JSON filename (e.g. "AnMCNPPrimer")
    source_name = Path(result["metadata"].get("source", "AnMCNPPrimer")).stem

    # Step 2: Clean
    paths = step2_clean(result, source_name)
    report = json.loads(Path(paths["report"]).read_text(encoding="utf-8"))

    # Step 3: Chunk
    md_dir = paths.get("chapters")
    if md_dir is None:
        # Fallback: look for chapters directory
        md_dir = settings.data_dir / "markdown" / f"chapters_{source_name}"
    chunks = step3_chunk(Path(md_dir))

    # Step 4: Index
    step4_index(chunks)

    # Final summary
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Raw parsed:      {result['metadata'].get('parser', 'N/A')}")
    print(f"  Headers stripped:{report['headers_stripped']}")
    print(f"  Subscripts fixed: {report['subscripts_fixed']}")
    print(f"  Chapters found:  {report['chapters_found']}")
    print(f"  Chunks created:  {len(chunks)}")
    print(f"  Index built:     OK")
    print(f"\n  Output locations:")
    print(f"    Raw:         {settings.data_dir / 'parsed/'}")
    print(f"    Cleaned/MD:  {settings.data_dir / 'markdown/'}")
    print(f"    Index:       {settings.vector_db_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
