"""
Vector index builder for MCNP5 documents.
"""
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Union

from loguru import logger
from rank_bm25 import BM25Okapi

from llama_index.core import (
    Document as LlamaDocument,
    Settings,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

import chromadb
import chromadb.errors
from chromadb.config import Settings as ChromaSettings

from .chunking import DocumentChunk
from src.utils.config import settings


class IndexBuilder:
    """Build and manage vector indices for MCNP5 documents."""

    def __init__(self, reset: bool = False):
        """
        Initialize the index builder.

        Args:
            reset: Whether to reset the existing vector database
        """
        self.embed_model = HuggingFaceEmbedding(
            model_name=settings.embedding_model,
            device="cpu",  # Use "cuda" if available
        )
        Settings.embed_model = self.embed_model

        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(
            path=settings.chroma_persist_directory,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        if reset:
            try:
                self.chroma_client.delete_collection(settings.chroma_collection_name)
                logger.info(f"Deleted existing collection: {settings.chroma_collection_name}")
            except Exception as e:
                logger.debug(f"Collection does not exist or could not be deleted: {e}")

        # Get or create collection with no embedding function (we provide our own)
        self.collection = self.chroma_client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"description": "MCNP5 document chunks"},
            embedding_function=None,  # We provide embeddings via LlamaIndex
        )

        # Initialize vector store and index
        self.vector_store = ChromaVectorStore(
            chroma_collection=self.collection,
            persist_dir=settings.chroma_persist_directory,
        )
        self.storage_context = StorageContext.from_defaults(
            vector_store=self.vector_store,
        )

        # Initialize BM25
        self.bm25_index: Optional[BM25Okapi] = None
        self.bm25_documents: List[str] = []
        self.bm25_metadata: List[Dict[str, any]] = []

    def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        """
        Add document chunks to the vector index.

        Args:
            chunks: List of document chunks
        """
        if not chunks:
            logger.warning("No chunks to add")
            return

        logger.info(f"Adding {len(chunks)} chunks to vector index")

        # Convert chunks to LlamaIndex documents
        llama_documents = []
        for chunk in chunks:
            # Create metadata with chunk_id and chunk_type included
            enhanced_metadata = chunk.metadata.copy()
            # Remove non-flat metadata that ChromaDB doesn't support
            if "page_details" in enhanced_metadata:
                del enhanced_metadata["page_details"]
            # Remove old "pages" field (total pages) to avoid confusion
            if "pages" in enhanced_metadata:
                del enhanced_metadata["pages"]
            enhanced_metadata["chunk_id"] = chunk.chunk_id
            enhanced_metadata["chunk_type"] = chunk.chunk_type
            # Add page range information if available
            if chunk.start_page is not None:
                enhanced_metadata["start_page"] = chunk.start_page
            if chunk.end_page is not None:
                enhanced_metadata["end_page"] = chunk.end_page
            # Calculate pages field as range string
            if chunk.start_page is not None and chunk.end_page is not None:
                if chunk.start_page == chunk.end_page:
                    enhanced_metadata["pages"] = str(chunk.start_page)
                else:
                    enhanced_metadata["pages"] = f"{chunk.start_page}-{chunk.end_page}"
            elif chunk.start_page is not None:
                enhanced_metadata["pages"] = str(chunk.start_page)
            elif chunk.end_page is not None:
                enhanced_metadata["pages"] = str(chunk.end_page)

            # Create a TextNode instead of Document for better control
            node = TextNode(
                text=chunk.text,
                metadata=enhanced_metadata,
                id_=chunk.chunk_id,
            )
            llama_documents.append(node)

            # Also add to BM25 index
            self.bm25_documents.append(chunk.text)
            self.bm25_metadata.append(enhanced_metadata)

        # Create or extend the index
        if hasattr(self, "index"):
            # Add to existing index
            self.index.insert_nodes(llama_documents)
        else:
            # Create new index
            self.index = VectorStoreIndex(
                nodes=llama_documents,
                storage_context=self.storage_context,
                embed_model=self.embed_model,
                show_progress=True,
            )

        logger.info(f"Successfully added {len(chunks)} chunks")

    def build_bm25_index(self) -> None:
        """Build BM25 keyword search index."""
        if not self.bm25_documents:
            logger.warning("No documents for BM25 index")
            return

        # Tokenize documents for BM25
        tokenized_docs = [doc.lower().split() for doc in self.bm25_documents]
        self.bm25_index = BM25Okapi(tokenized_docs)
        logger.info(f"Built BM25 index with {len(self.bm25_documents)} documents")

    def save_bm25_index(self, file_path: Optional[Path] = None) -> None:
        """Save BM25 index to disk."""
        if file_path is None:
            file_path = settings.vector_db_dir / "bm25_index.pkl"

        bm25_data = {
            "index": self.bm25_index,
            "documents": self.bm25_documents,
            "metadata": self.bm25_metadata,
        }

        with open(file_path, "wb") as f:
            pickle.dump(bm25_data, f)

        logger.info(f"BM25 index saved to {file_path}")

    def load_bm25_index(self, file_path: Optional[Path] = None) -> None:
        """Load BM25 index from disk."""
        if file_path is None:
            file_path = settings.vector_db_dir / "bm25_index.pkl"

        if not file_path.exists():
            logger.warning(f"BM25 index file not found: {file_path}")
            return

        with open(file_path, "rb") as f:
            bm25_data = pickle.load(f)

        self.bm25_index = bm25_data["index"]
        self.bm25_documents = bm25_data["documents"]
        self.bm25_metadata = bm25_data["metadata"]

        logger.info(f"BM25 index loaded from {file_path}")

    def save_metadata(self, file_path: Optional[Path] = None) -> None:
        """Save chunk metadata to JSON file."""
        if file_path is None:
            file_path = settings.vector_db_dir / "chunk_metadata.json"

        metadata_list = []
        for doc, meta in zip(self.bm25_documents, self.bm25_metadata):
            metadata_list.append({
                "text": doc[:500],  # Store first 500 chars for reference
                "metadata": meta,
            })

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(metadata_list, f, indent=2, ensure_ascii=False)

        logger.info(f"Metadata saved to {file_path}")

    def get_stats(self) -> Dict[str, any]:
        """Get statistics about the index."""
        if not hasattr(self, "index"):
            return {"status": "No index built"}

        collection_count = self.collection.count()
        return {
            "chroma_collection": settings.chroma_collection_name,
            "chroma_documents": collection_count,
            "bm25_documents": len(self.bm25_documents),
            "embedding_model": settings.embedding_model,
            "vector_db_path": settings.chroma_persist_directory,
        }

    def persist(self) -> None:
        """Persist the index to disk."""
        if hasattr(self, "index"):
            self.index.storage_context.persist(persist_dir=settings.chroma_persist_directory)
            logger.info("Vector index persisted to disk")

        if self.bm25_index:
            self.save_bm25_index()
            self.save_metadata()


def build_index_from_chunks(
    chunks: List[DocumentChunk],
    reset: bool = False,
    build_bm25: bool = True,
) -> IndexBuilder:
    """
    Convenience function to build index from chunks.

    Args:
        chunks: List of document chunks
        reset: Whether to reset existing index
        build_bm25: Whether to build BM25 index

    Returns:
        IndexBuilder instance
    """
    builder = IndexBuilder(reset=reset)
    builder.add_chunks(chunks)

    if build_bm25:
        builder.build_bm25_index()

    builder.persist()
    return builder


if __name__ == "__main__":
    # Test the index builder
    from .chunking import chunk_document

    test_text = "MCNP5 is a Monte Carlo radiation transport code. It simulates neutron transport."
    chunks = chunk_document(
        test_text,
        metadata={"source": "test"},
        source_type="manual",
        filename="test.txt",
    )

    builder = build_index_from_chunks(chunks, reset=True)
    stats = builder.get_stats()
    print(f"Index stats: {stats}")