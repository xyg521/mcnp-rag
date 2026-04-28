"""
Hybrid retriever for MCNP5 documents.
Combines vector search (ChromaDB) and keyword search (BM25).
"""
import pickle
import math
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import chromadb
import chromadb.errors
from chromadb.config import Settings as ChromaSettings
from loguru import logger
from rank_bm25 import BM25Okapi
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from src.utils.config import settings


class RetrievalResult:
    """A single retrieval result."""

    def __init__(
        self,
        text: str,
        metadata: Dict[str, any],
        score: float,
        retrieval_method: str = "vector",
    ):
        self.text = text
        self.metadata = metadata
        self.score = score
        self.retrieval_method = retrieval_method

        # Extract chunk_id and chunk_type from metadata if available
        # If not available, construct from other metadata fields
        self.chunk_id = metadata.get("chunk_id", "")
        self.chunk_type = metadata.get("chunk_type", "")

        # If chunk_id is not in metadata, try to construct it
        if not self.chunk_id:
            self.chunk_id = self._construct_chunk_id(metadata)

        # If chunk_type is not in metadata, infer from chunk_level
        if not self.chunk_type:
            self.chunk_type = metadata.get("chunk_level", "")

    def _construct_chunk_id(self, metadata: Dict[str, any]) -> str:
        """Construct a chunk_id from metadata fields if not available."""
        # Try to construct from available fields
        chunk_level = metadata.get("chunk_level", "")
        section_index = metadata.get("section_index", "")
        paragraph_index = metadata.get("paragraph_index", "")
        sentence_chunk_index = metadata.get("sentence_chunk_index", "")

        if chunk_level == "parent" and section_index is not None:
            return f"parent_{section_index}"
        elif chunk_level == "child":
            if paragraph_index is not None:
                if sentence_chunk_index is not None and sentence_chunk_index != 0:
                    return f"child_{section_index}_{paragraph_index}_{sentence_chunk_index}"
                else:
                    return f"child_{section_index}_{paragraph_index}"
        elif chunk_level == "semantic":
            chunk_index = metadata.get("chunk_index", "")
            if chunk_index is not None:
                return f"semantic_{chunk_index}"

        # Fallback: generate from text hash
        import hashlib
        text_hash = hashlib.md5(self.text.encode()).hexdigest()[:8]
        return f"auto_{text_hash}"

    def to_dict(self) -> Dict[str, any]:
        return {
            "text": self.text,
            "metadata": self.metadata,
            "score": self.score,
            "retrieval_method": self.retrieval_method,
        }


class HybridRetriever:
    """Hybrid retriever combining vector and keyword search."""

    def __init__(self):
        """Initialize the retriever."""
        # Initialize ChromaDB client
        self.chroma_client = chromadb.PersistentClient(
            path=settings.chroma_persist_directory,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # Get or create collection with no embedding function (we provide our own)
        try:
            self.collection = self.chroma_client.get_or_create_collection(
                name=settings.chroma_collection_name,
                metadata={"description": "MCNP5 document chunks"},
                embedding_function=None,  # We provide embeddings
            )
        except Exception as e:
            logger.error(f"Failed to get or create collection: {e}")
            self.collection = None

        # Initialize embedding model
        self.embed_model = HuggingFaceEmbedding(
            model_name=settings.embedding_model,
            device="cpu",
        )

        # Load chunk metadata for parent-child resolution
        self.chunk_metadata: Dict[str, Dict[str, any]] = {}
        self._load_chunk_metadata()

        # Initialize BM25 index
        self.bm25_index: Optional[BM25Okapi] = None
        self.bm25_documents: List[str] = []
        self.bm25_metadata: List[Dict[str, any]] = []
        self._load_bm25_index()

    def _load_bm25_index(self) -> None:
        """Load BM25 index from disk."""
        bm25_path = settings.vector_db_dir / "bm25_index.pkl"
        if not bm25_path.exists():
            logger.warning(f"BM25 index not found at {bm25_path}")
            return

        try:
            with open(bm25_path, "rb") as f:
                bm25_data = pickle.load(f)

            self.bm25_index = bm25_data["index"]
            self.bm25_documents = bm25_data["documents"]
            self.bm25_metadata = bm25_data["metadata"]
            logger.info(f"Loaded BM25 index with {len(self.bm25_documents)} documents")
        except Exception as e:
            logger.error(f"Failed to load BM25 index: {e}")

    def _load_chunk_metadata(self) -> None:
        """Load chunk metadata for parent-child resolution."""
        metadata_path = settings.vector_db_dir / "chunk_metadata.json"
        if not metadata_path.exists():
            return

        try:
            import json
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata_list = json.load(f)

            for item in metadata_list:
                meta = item["metadata"]
                chunk_id = meta.get("chunk_id")
                if chunk_id:
                    self.chunk_metadata[chunk_id] = meta

            logger.info(f"Loaded metadata for {len(self.chunk_metadata)} chunks")
        except Exception as e:
            logger.error(f"Failed to load chunk metadata: {e}")

    def vector_search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[Dict[str, any]] = None,
    ) -> List[RetrievalResult]:
        """
        Perform vector similarity search.

        Args:
            query: Search query
            top_k: Number of results to return (default from settings)
            filter_metadata: Metadata filters

        Returns:
            List of retrieval results
        """
        if self.collection is None:
            logger.error("ChromaDB collection not available")
            return []

        if top_k is None:
            top_k = settings.top_k

        # Prepare where filter
        where_filter = None
        if filter_metadata:
            where_filter = {}
            for key, value in filter_metadata.items():
                where_filter[key] = value

        try:
            # Compute query embedding
            query_embedding = self.embed_model.get_query_embedding(query)

            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_filter,
                include=["metadatas", "distances", "documents"],
            )

            if not results["documents"]:
                return []

            # Convert to RetrievalResult objects
            retrieval_results = []
            for i, (doc, metadata, distance) in enumerate(zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )):
                # Convert distance to similarity score using exponential decay
                similarity = math.exp(-distance) if distance >= 0 else 1.0
                result = RetrievalResult(
                    text=doc,
                    metadata=metadata,
                    score=similarity,
                    retrieval_method="vector",
                )
                retrieval_results.append(result)

            return retrieval_results

        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return []

    def bm25_search(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """
        Perform BM25 keyword search.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of retrieval results
        """
        if self.bm25_index is None or not self.bm25_documents:
            logger.error("BM25 index not available")
            return []

        if top_k is None:
            top_k = settings.top_k

        # Tokenize query
        query_tokens = query.lower().split()

        # Get BM25 scores
        scores = self.bm25_index.get_scores(query_tokens)

        # Get top-k indices
        if len(scores) > top_k:
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        else:
            top_indices = np.argsort(scores)[::-1]

        # Convert to RetrievalResult objects
        retrieval_results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue

            result = RetrievalResult(
                text=self.bm25_documents[idx],
                metadata=self.bm25_metadata[idx],
                score=float(scores[idx]),
                retrieval_method="bm25",
            )
            retrieval_results.append(result)

        return retrieval_results

    def _normalize_score_list(self, values: List[float]) -> Dict[int, float]:
        """Min-max normalize a list of scores to [0, 1]."""
        if not values:
            return {}

        v_min = min(values)
        v_max = max(values)
        if math.isclose(v_max, v_min):
            baseline = 1.0 if v_max > 0 else 0.0
            return {idx: baseline for idx in range(len(values))}

        return {idx: (value - v_min) / (v_max - v_min) for idx, value in enumerate(values)}

    def _result_key(self, result: RetrievalResult) -> str:
        """Build a stable identity key for cross-method fusion."""
        chunk_id = result.metadata.get("chunk_id")
        if chunk_id:
            return f"chunk:{chunk_id}"
        return f"text:{hash(result.text)}"

    def _rrf_fusion(
        self,
        vector_results: List[RetrievalResult],
        bm25_results: List[RetrievalResult],
        vector_weight: float,
        bm25_weight: float,
        k: int = 60,
    ) -> List[RetrievalResult]:
        """
        Reciprocal Rank Fusion for combining multiple ranked lists.

        Args:
            vector_results: Results from vector search
            bm25_results: Results from BM25 search
            k: Constant to control rank weighting (default 60)

        Returns:
            Combined results sorted by RRF score
        """
        # Create mapping from chunk to rank and score
        result_map = {}
        vector_norm = self._normalize_score_list([result.score for result in vector_results])
        bm25_norm = self._normalize_score_list([result.score for result in bm25_results])

        # Process vector results
        for rank, result in enumerate(vector_results):
            key = self._result_key(result)
            if key not in result_map:
                result_map[key] = {
                    "text": result.text,
                    "metadata": result.metadata,
                    "vector_rank": rank + 1,
                    "bm25_rank": None,
                    "vector_score": vector_norm.get(rank, 0.0),
                    "bm25_score": 0.0,
                }
            else:
                result_map[key]["vector_rank"] = rank + 1
                result_map[key]["vector_score"] = vector_norm.get(rank, 0.0)

        # Process BM25 results
        for rank, result in enumerate(bm25_results):
            key = self._result_key(result)
            if key not in result_map:
                result_map[key] = {
                    "text": result.text,
                    "metadata": result.metadata,
                    "vector_rank": None,
                    "bm25_rank": rank + 1,
                    "vector_score": 0.0,
                    "bm25_score": bm25_norm.get(rank, 0.0),
                }
            else:
                result_map[key]["bm25_rank"] = rank + 1
                result_map[key]["bm25_score"] = bm25_norm.get(rank, 0.0)

        # Calculate RRF scores
        fused_results = []
        max_rrf = 2.0 / (k + 1.0)
        for data in result_map.values():
            rrf_score = 0.0

            # Add vector contribution if available
            if data["vector_rank"] is not None:
                rrf_score += 1.0 / (k + data["vector_rank"])

            # Add BM25 contribution if available
            if data["bm25_rank"] is not None:
                rrf_score += 1.0 / (k + data["bm25_rank"])

            # Normalize rank-based prior and combine with weighted channel scores.
            normalized_rrf = rrf_score / max_rrf if max_rrf > 0 else 0.0
            weighted_similarity = (
                vector_weight * data["vector_score"] + bm25_weight * data["bm25_score"]
            )
            combined_score = 0.9 * weighted_similarity + 0.1 * normalized_rrf

            method = "vector" if data["vector_score"] >= data["bm25_score"] else "bm25"

            result = RetrievalResult(
                text=data["text"],
                metadata=data["metadata"],
                score=combined_score,
                retrieval_method=f"hybrid_{method}",
            )
            fused_results.append(result)

        # Sort by combined score
        fused_results.sort(key=lambda x: x.score, reverse=True)

        # Calibrate display score to [0, 1] for better interpretability.
        if fused_results:
            calibrated = self._normalize_score_list([result.score for result in fused_results])
            for idx, result in enumerate(fused_results):
                result.score = calibrated.get(idx, result.score)
        return fused_results

    MCNP_CARD_SYNONYMS = {
        # Tally cards
        "f1": ["F1", "surface current tally", "F1:N", "F1:P", "F1:E"],
        "f2": ["F2", "surface flux tally", "F2:N", "F2:P", "F2:E"],
        "f4": ["F4", "cell flux tally", "F4:N", "F4:P", "F4:E",
               "track length estimate", "average cell flux"],
        "f5": ["F5", "point detector tally", "detector tally"],
        "f6": ["F6", "energy deposition tally", "F6:N", "F6:P", "F6:E"],
        "f7": ["F7", "fission energy deposition tally"],
        "f8": ["F8", "pulse height tally", "F8:N", "F8:P", "F8:E"],
        # Tally modifier cards
        "e4": ["E4", "F4 energy bins", "F4 energy card"],
        "sd": ["SD", "segment divider", "tally segment"],
        "fm": ["FM", "tally multiplier", "response function"],
        # Source cards
        "sdef": ["SDEF", "source definition", "general source card"],
        "si": ["SI", "source information card"],
        "sp": ["SP", "source probability card"],
        # Other important cards
        "imp": ["IMP", "importance", "cell importance"],
        "mode": ["MODE", "particle type", "N P E"],
        "nps": ["NPS", "history count", "number of particles"],
        "cut": ["CUT", "cutoff", "time cutoff", "energy cutoff"],
        "phys": ["PHYS", "physics model", "physics card"],
        "print": ["PRINT", "output control"],
        "m": ["M", "material card", "material definition"],
        "cell": ["cell", "cell card", "cell definition", "block 1"],
        "surface": ["surface", "surface card", "surface definition",
                     "block 2"],
        "tally": ["tally", "tally card", "detector", "score",
                   "F1", "F2", "F4", "F5", "F6", "F7", "F8",
                   "F4:N", "F4:P", "F4:E"],
        "card": ["card", "input card", "block 3", "data card"],
    }

    @staticmethod
    def _has_cjk(text: str) -> bool:
        """Check if text contains CJK (Chinese/Japanese/Korean) characters."""
        return any('CJK' in unicodedata.name(c, '') for c in text)

    def _preprocess_query(self, query: str) -> str:
        """
        Preprocess a query to make it suitable for English-based retrieval.

        For CJK (Chinese) queries:
        1. Extract ASCII words (MCNP card names like f4, sdef, etc.)
        2. Map common Chinese MCNP terms to English equivalents
        3. Combine with the original ASCII parts to form an English query

        For English queries:
        1. Return as-is
        """
        if not self._has_cjk(query):
            return query

        # Step 1: Extract ASCII terms (MCNP card names, numbers, etc.)
        # Use ASCII-only \w equivalent so CJK chars stop the match
        ascii_terms = re.findall(r'[a-zA-Z][a-zA-Z0-9]*', query)
        num_terms = re.findall(r'\d+', query)

        # Step 2: Map common Chinese technical terms to English
        cn_to_en = {
            '卡': 'card',
            '定义': 'define specification',
            '设置': 'define setup specification',
            '栅元': 'cell',
            '曲面': 'surface',
            '计数': 'tally detector',
            '源': 'source',
            '材料': 'material',
            '截面': 'cross section',
            '粒子': 'particle',
            '中子': 'neutron',
            '光子': 'photon',
            '电子': 'electron',
            '能量': 'energy',
            '权重': 'weight',
            '方差': 'variance',
            '误差': 'error',
            '输入': 'input',
            '输出': 'output',
            '文件': 'file',
        }
        cn_terms = []
        for cn_char, en_term in cn_to_en.items():
            if cn_char in query:
                cn_terms.append(en_term)

        # Step 3: Combine all terms
        all_terms = ascii_terms + num_terms + cn_terms
        if not all_terms:
            return query  # fallback: return original

        preprocessed = ' '.join(all_terms)
        logger.info(f"CJK query preprocessed: '{query}' -> '{preprocessed}'")
        return preprocessed

    def _expand_query(self, query: str) -> str:
        """
        Expand short queries with synonyms for MCNP5 terms.

        Steps:
        1. Preprocess CJK queries (extract English terms)
        2. Expand MCNP-specific terms with synonyms
        3. Always expand queries containing MCNP card names
        """
        # Step 1: Preprocess (handles CJK → English extraction)
        query = self._preprocess_query(query)

        # Step 2: Expand known MCNP terms
        words = query.strip().split()
        if not words:
            return query

        expanded_terms: List[str] = []

        for word in words:
            word_lower = word.lower()
            expanded_terms.append(word)

            # Expand known MCNP terms
            if word_lower in self.MCNP_CARD_SYNONYMS:
                expanded_terms.append(self.MCNP_CARD_SYNONYMS[word_lower][0])

        # Step 3: If the query is still short, add general MCNP context
        if len(expanded_terms) < 3:
            expanded_terms.extend(["MCNP", "Monte Carlo", "radiation transport"])

        result = " ".join(expanded_terms)
        if result != query:
            logger.info(f"Query expanded: '{query[:50]}' -> '{result[:100]}'")
        return result

    def hybrid_search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_metadata: Optional[Dict[str, any]] = None,
        vector_weight: Optional[float] = None,
        bm25_weight: Optional[float] = None,
    ) -> List[RetrievalResult]:
        """
        Perform hybrid vector + BM25 search using RRF fusion.

        Args:
            query: Search query
            top_k: Number of results to return
            filter_metadata: Metadata filters for vector search
            vector_weight: Weight for vector scores (kept for compatibility)
            bm25_weight: Weight for BM25 scores (kept for compatibility)

        Returns:
            List of retrieval results sorted by combined score
        """
        if top_k is None:
            top_k = settings.top_k

        # Expand query if it's short
        original_query = query
        expanded_query = self._expand_query(query)
        if expanded_query != original_query:
            logger.info(f"Query expanded: '{original_query}' -> '{expanded_query}'")
            query = expanded_query

        # Get results from both methods
        vector_results = self.vector_search(query, top_k * 2, filter_metadata)
        bm25_results = self.bm25_search(query, top_k * 2)

        logger.info(f"Vector results: {len(vector_results)}, BM25 results: {len(bm25_results)}")

        if not vector_results and not bm25_results:
            return []

        # Use configured weights by default.
        effective_vector_weight = (
            settings.vector_weight if vector_weight is None else vector_weight
        )
        effective_bm25_weight = (
            settings.bm25_weight if bm25_weight is None else bm25_weight
        )

        total_weight = effective_vector_weight + effective_bm25_weight
        if total_weight <= 0:
            effective_vector_weight = 0.5
            effective_bm25_weight = 0.5
        else:
            effective_vector_weight = effective_vector_weight / total_weight
            effective_bm25_weight = effective_bm25_weight / total_weight

        # Use RRF fusion to combine results
        fused_results = self._rrf_fusion(
            vector_results,
            bm25_results,
            vector_weight=effective_vector_weight,
            bm25_weight=effective_bm25_weight,
        )

        # Return top-k results
        return fused_results[:top_k]

    def get_parent_chunk(self, child_chunk_id: str) -> Optional[RetrievalResult]:
        """
        Get the parent chunk for a child chunk.

        Args:
            child_chunk_id: ID of the child chunk

        Returns:
            Parent chunk as RetrievalResult, or None if not found
        """
        # Find child metadata
        child_metadata = None
        for meta in self.bm25_metadata:
            if meta.get("chunk_id") == child_chunk_id:
                child_metadata = meta
                break

        if not child_metadata:
            return None

        parent_id = child_metadata.get("parent_id")
        if not parent_id:
            return None

        # Find parent chunk
        for i, meta in enumerate(self.bm25_metadata):
            if meta.get("chunk_id") == parent_id:
                return RetrievalResult(
                    text=self.bm25_documents[i],
                    metadata=meta,
                    score=1.0,
                    retrieval_method="parent",
                )

        return None

    def retrieve_with_context(
        self,
        query: str,
        top_k: int = 3,
        include_parents: bool = True,
    ) -> List[Dict[str, any]]:
        """
        Retrieve documents with parent context if available.

        Args:
            query: Search query
            top_k: Number of results to return
            include_parents: Whether to include parent chunks

        Returns:
            List of results with context
        """
        results = self.hybrid_search(query, top_k=top_k)

        enriched_results = []
        for result in results:
            enriched = result.to_dict()

            # Add parent context if requested and available
            if include_parents:
                chunk_id = result.metadata.get("chunk_id")
                if chunk_id and result.metadata.get("chunk_level") == "child":
                    parent = self.get_parent_chunk(chunk_id)
                    if parent:
                        enriched["parent_context"] = parent.to_dict()

            enriched_results.append(enriched)

        return enriched_results

    def get_collection_stats(self) -> Dict[str, any]:
        """Get statistics about the collection."""
        if self.collection is None:
            return {"status": "Collection not available"}

        count = self.collection.count()
        return {
            "collection_name": settings.chroma_collection_name,
            "document_count": count,
            "bm25_document_count": len(self.bm25_documents),
        }


def create_retriever() -> HybridRetriever:
    """Convenience function to create a retriever."""
    return HybridRetriever()


if __name__ == "__main__":
    # Test the retriever
    retriever = create_retriever()
    stats = retriever.get_collection_stats()
    print(f"Retriever stats: {stats}")

    # Test search
    query = "Monte Carlo radiation transport"
    results = retriever.hybrid_search(query, top_k=3)

    print(f"\nSearch results for '{query}':")
    for i, result in enumerate(results):
        print(f"{i+1}. Score: {result.score:.3f}, Method: {result.retrieval_method}")
        print(f"   Text: {result.text[:100]}...")
        print()