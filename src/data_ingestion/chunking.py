"""
Document chunking with parent-child block structure.
"""
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import tiktoken
from loguru import logger

from src.utils.config import settings


@dataclass
class DocumentChunk:
    """A document chunk with metadata."""
    text: str
    metadata: Dict[str, any]
    chunk_id: str
    parent_id: Optional[str] = None
    chunk_type: str = "child"  # "parent" or "child"
    start_page: Optional[int] = None
    end_page: Optional[int] = None


class DocumentChunker:
    """Chunk documents using parent-child structure."""

    def __init__(self):
        """Initialize the chunker."""
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.tokenizer.encode(text))

    def _calculate_page_offsets(self, pages: List[Dict[str, any]]) -> List[Dict[str, any]]:
        """Calculate character offsets for each page in the combined text."""
        offsets = []
        current_pos = 0
        for page in pages:
            page_text = page.get("text", "")
            page_length = len(page_text)
            offsets.append({
                "page_num": page.get("page_num"),
                "start": current_pos,
                "end": current_pos + page_length,
                "text": page_text,
            })
            current_pos += page_length + 1  # +1 for newline separator
        return offsets

    def _find_page_range(self, chunk_text: str, full_text: str, page_offsets: List[Dict[str, any]]) -> Tuple[Optional[int], Optional[int]]:
        """Find the page range for a chunk of text."""
        if not page_offsets or not chunk_text:
            return None, None

        # Find the position of chunk in full text
        chunk_start = full_text.find(chunk_text)
        if chunk_start == -1:
            return None, None

        chunk_end = chunk_start + len(chunk_text)

        # Find which pages this chunk spans
        start_page = None
        end_page = None

        for offset in page_offsets:
            if chunk_start >= offset["start"] and chunk_start < offset["end"]:
                start_page = offset["page_num"]
            if chunk_end > offset["start"] and chunk_end <= offset["end"]:
                end_page = offset["page_num"]
            elif chunk_end > offset["end"] and start_page is not None:
                # Chunk spans multiple pages
                end_page = offset["page_num"]

        return start_page, end_page

    def _get_adjusted_chunk_size(self, text: str, base_chunk_size: int) -> int:
        """
        Adjust chunk size based on document length.
        For short documents, use smaller chunks.
        """
        total_tokens = self.count_tokens(text)
        # If document is less than 2x base chunk size, use half the size
        if total_tokens < base_chunk_size * 2:
            return max(base_chunk_size // 2, 64)  # Minimum 64 tokens
        return base_chunk_size

    def _split_text_by_token_budget(self, text: str, max_tokens: int) -> List[str]:
        """
        Split text into balanced chunks under a token budget.
        This is used as a safety net when chapter detection produces oversized sections.
        """
        paragraphs = self._split_into_paragraphs(text)
        if not paragraphs:
            return [text] if text.strip() else []

        chunks: List[str] = []
        current_paragraphs: List[str] = []
        current_tokens = 0

        for para in paragraphs:
            para_tokens = self.count_tokens(para)

            # If a single paragraph is too long, split it by sentences.
            if para_tokens > max_tokens:
                if current_paragraphs:
                    chunks.append("\n\n".join(current_paragraphs))
                    current_paragraphs = []
                    current_tokens = 0

                sentence_buffer: List[str] = []
                sentence_tokens = 0
                for sentence in self._split_into_sentences(para):
                    sent_tokens = self.count_tokens(sentence)
                    if sent_tokens > max_tokens:
                        if sentence_buffer:
                            chunks.append(" ".join(sentence_buffer))
                            sentence_buffer = []
                            sentence_tokens = 0
                        chunks.extend(self._force_split_by_tokens(sentence, max_tokens))
                        continue

                    if sentence_buffer and sentence_tokens + sent_tokens > max_tokens:
                        chunks.append(" ".join(sentence_buffer))
                        sentence_buffer = [sentence]
                        sentence_tokens = sent_tokens
                    else:
                        sentence_buffer.append(sentence)
                        sentence_tokens += sent_tokens

                if sentence_buffer:
                    chunks.append(" ".join(sentence_buffer))
                continue

            # Normal paragraph packing
            if current_paragraphs and current_tokens + para_tokens > max_tokens:
                chunks.append("\n\n".join(current_paragraphs))
                current_paragraphs = [para]
                current_tokens = para_tokens
            else:
                current_paragraphs.append(para)
                current_tokens += para_tokens

        if current_paragraphs:
            chunks.append("\n\n".join(current_paragraphs))

        return [chunk for chunk in chunks if chunk.strip()]

    def _force_split_by_tokens(self, text: str, max_tokens: int) -> List[str]:
        """Force split a long span by token windows when sentence logic is not enough."""
        token_ids = self.tokenizer.encode(text)
        if len(token_ids) <= max_tokens:
            return [text]

        slices: List[str] = []
        for start in range(0, len(token_ids), max_tokens):
            sub_ids = token_ids[start:start + max_tokens]
            decoded = self.tokenizer.decode(sub_ids).strip()
            if decoded:
                slices.append(decoded)
        return slices

    def _merge_small_sections(
        self,
        sections: List[str],
        max_tokens: int,
        min_tokens: int,
    ) -> List[str]:
        """Merge adjacent small sections to avoid overly fragmented parent chunks."""
        if not sections:
            return []

        merged: List[str] = []
        buffer: List[str] = []
        buffer_tokens = 0

        for section in sections:
            section_tokens = self.count_tokens(section)
            if section_tokens >= min_tokens:
                if buffer:
                    merged.append("\n\n".join(buffer))
                    buffer = []
                    buffer_tokens = 0
                merged.append(section)
                continue

            if buffer and buffer_tokens + section_tokens > max_tokens:
                merged.append("\n\n".join(buffer))
                buffer = [section]
                buffer_tokens = section_tokens
            else:
                buffer.append(section)
                buffer_tokens += section_tokens

            if buffer_tokens >= min_tokens:
                merged.append("\n\n".join(buffer))
                buffer = []
                buffer_tokens = 0

        if buffer:
            if merged:
                tail = merged.pop()
                merged.append(f"{tail}\n\n" + "\n\n".join(buffer))
            else:
                merged.append("\n\n".join(buffer))

        return merged

    def chunk_document(
        self,
        text: str,
        metadata: Dict[str, any],
        source_type: str = "manual",
        filename: str = "",
        mcnp_version: Optional[str] = None,
        topic: Optional[str] = None,
    ) -> List[DocumentChunk]:
        """
        Chunk a document using manual (parent-child) structure.
        All documents now use the same chunking strategy optimized for technical manuals.

        Args:
            text: Document text
            metadata: Original document metadata
            source_type: Type of document (kept for backward compatibility, always uses manual)
            filename: Original filename
            mcnp_version: MCNP version (5 or 6)
            topic: Document topic (geometry, source, material, etc.)

        Returns:
            List of document chunks
        """
        logger.info(f"Chunking document: {filename} (source_type: {source_type}, using unified manual chunking)")
        total_tokens = self.count_tokens(text)
        logger.info(f"Document length: {total_tokens} tokens, {len(text)} characters")

        # Extract page information from metadata if available
        page_details = metadata.get("page_details")
        page_offsets = None
        if page_details:
            page_offsets = self._calculate_page_offsets(page_details)
            logger.info(f"Page information available: {len(page_details)} pages")

        base_metadata = {
            "source_type": "manual",  # Always manual for unified chunking
            "filename": filename,
            "mcnp_version": mcnp_version or "5",
            "topic": topic or "general",
            **metadata,
        }

        # Always use manual chunking for all document types
        return self._chunk_manual(text, base_metadata, page_offsets)

    def _chunk_manual(self, text: str, base_metadata: Dict[str, any], page_offsets: Optional[List[Dict[str, any]]] = None) -> List[DocumentChunk]:
        """
        Chunk manual document with parent-child structure.

        Parent chunks: by chapter/section (2000-3000 tokens)
        Child chunks: by paragraph within parent (512-1024 tokens)
        """
        chunks = []

        # Adjust chunk sizes based on document length
        adjusted_parent_size = self._get_adjusted_chunk_size(text, settings.parent_chunk_size)
        # For child size, use default but will be adjusted per parent section
        adjusted_child_size = settings.child_chunk_size

        # First split by headings, then enforce parent token budget to avoid giant parent chunks.
        rough_sections = self._split_into_chapters(text)
        parent_sections: List[str] = []
        for section in rough_sections:
            section_tokens = self.count_tokens(section)
            if section_tokens > adjusted_parent_size:
                parent_sections.extend(
                    self._split_text_by_token_budget(section, adjusted_parent_size)
                )
            else:
                parent_sections.append(section)
        parent_sections = self._merge_small_sections(
            parent_sections,
            max_tokens=adjusted_parent_size,
            min_tokens=max(256, int(adjusted_parent_size * 0.35)),
        )

        for parent_idx, parent_text in enumerate(parent_sections):
            parent_id = self._generate_chunk_id(parent_text, f"parent_{parent_idx}")
            parent_metadata = base_metadata.copy()
            parent_metadata.update({
                "chunk_level": "parent",
                "section_index": parent_idx,
            })

            # Calculate page range for parent chunk
            start_page, end_page = self._find_page_range(parent_text, text, page_offsets) if page_offsets else (None, None)

            # Create parent chunk
            parent_metadata.update({
                "chunk_id": parent_id,
                "chunk_type": "parent"
            })
            parent_chunk = DocumentChunk(
                text=parent_text,
                metadata=parent_metadata,
                chunk_id=parent_id,
                parent_id=None,
                chunk_type="parent",
                start_page=start_page,
                end_page=end_page,
            )
            chunks.append(parent_chunk)

            # Split parent into child chunks (paragraphs)
            child_texts = self._split_into_paragraphs(parent_text)
            # Adjust child chunk size based on parent length
            adjusted_child_size = self._get_adjusted_chunk_size(parent_text, settings.child_chunk_size)

            for child_idx, child_text in enumerate(child_texts):
                child_metadata = parent_metadata.copy()
                child_metadata.update({
                    "chunk_level": "child",
                    "parent_id": parent_id,
                    "paragraph_index": child_idx,
                })

                # If paragraph is too long, split into sentences
                if self.count_tokens(child_text) > adjusted_child_size:
                    sentences = self._split_into_sentences(child_text)
                    sentence_chunks = []
                    current_sentences = []
                    current_tokens = 0
                    for sent in sentences:
                        sent_tokens = self.count_tokens(sent)
                        if sent_tokens > adjusted_child_size:
                            if current_sentences:
                                chunk_text = " ".join(current_sentences)
                                chunk_id = self._generate_chunk_id(chunk_text, f"child_{parent_idx}_{child_idx}_{len(sentence_chunks)}")
                                chunk_metadata = child_metadata.copy()
                                chunk_metadata.update({
                                    "sentence_chunk_index": len(sentence_chunks),
                                    "chunk_id": chunk_id,
                                    "chunk_type": "child"
                                })
                                sent_start_page, sent_end_page = self._find_page_range(chunk_text, text, page_offsets) if page_offsets else (None, None)
                                sentence_chunks.append(DocumentChunk(
                                    text=chunk_text,
                                    metadata=chunk_metadata,
                                    chunk_id=chunk_id,
                                    parent_id=parent_id,
                                    chunk_type="child",
                                    start_page=sent_start_page,
                                    end_page=sent_end_page,
                                ))
                                current_sentences = []
                                current_tokens = 0

                            forced_splits = self._force_split_by_tokens(sent, adjusted_child_size)
                            for forced_text in forced_splits:
                                forced_chunk_id = self._generate_chunk_id(
                                    forced_text,
                                    f"child_{parent_idx}_{child_idx}_{len(sentence_chunks)}",
                                )
                                forced_metadata = child_metadata.copy()
                                forced_metadata.update({
                                    "sentence_chunk_index": len(sentence_chunks),
                                    "chunk_id": forced_chunk_id,
                                    "chunk_type": "child"
                                })
                                forced_start_page, forced_end_page = self._find_page_range(forced_text, text, page_offsets) if page_offsets else (None, None)
                                sentence_chunks.append(DocumentChunk(
                                    text=forced_text,
                                    metadata=forced_metadata,
                                    chunk_id=forced_chunk_id,
                                    parent_id=parent_id,
                                    chunk_type="child",
                                    start_page=forced_start_page,
                                    end_page=forced_end_page,
                                ))
                            continue

                        if current_tokens + sent_tokens > adjusted_child_size and current_sentences:
                            # Create a chunk from accumulated sentences
                            chunk_text = " ".join(current_sentences)
                            chunk_id = self._generate_chunk_id(chunk_text, f"child_{parent_idx}_{child_idx}_{len(sentence_chunks)}")
                            chunk_metadata = child_metadata.copy()
                            chunk_metadata.update({
                                "sentence_chunk_index": len(sentence_chunks),
                                "chunk_id": chunk_id,
                                "chunk_type": "child"
                            })
                            # Calculate page range for sentence chunk
                            sent_start_page, sent_end_page = self._find_page_range(chunk_text, text, page_offsets) if page_offsets else (None, None)
                            sentence_chunks.append(DocumentChunk(
                                text=chunk_text,
                                metadata=chunk_metadata,
                                chunk_id=chunk_id,
                                parent_id=parent_id,
                                chunk_type="child",
                                start_page=sent_start_page,
                                end_page=sent_end_page,
                            ))
                            current_sentences = [sent]
                            current_tokens = sent_tokens
                        else:
                            current_sentences.append(sent)
                            current_tokens += sent_tokens
                    # Add remaining sentences as a chunk
                    if current_sentences:
                        chunk_text = " ".join(current_sentences)
                        chunk_id = self._generate_chunk_id(chunk_text, f"child_{parent_idx}_{child_idx}_{len(sentence_chunks)}")
                        chunk_metadata = child_metadata.copy()
                        chunk_metadata.update({"sentence_chunk_index": len(sentence_chunks)})
                        # Calculate page range for sentence chunk
                        sent_start_page, sent_end_page = self._find_page_range(chunk_text, text, page_offsets) if page_offsets else (None, None)
                        sentence_chunks.append(DocumentChunk(
                            text=chunk_text,
                            metadata=chunk_metadata,
                            chunk_id=chunk_id,
                            parent_id=parent_id,
                            chunk_type="child",
                            start_page=sent_start_page,
                            end_page=sent_end_page,
                        ))
                    # Add all sentence chunks
                    chunks.extend(sentence_chunks)
                else:
                    # Skip child chunk if text is identical to parent (PDF with no paragraph breaks)
                    if child_text.strip() == parent_text.strip():
                        logger.debug(f"Skipping redundant child chunk for parent {parent_id}")
                        continue

                    # Normal paragraph chunk
                    child_id = self._generate_chunk_id(child_text, f"child_{parent_idx}_{child_idx}")
                    child_metadata.update({
                        "sentence_chunk_index": 0,
                        "chunk_id": child_id,
                        "chunk_type": "child"
                    })
                    # Calculate page range for child chunk
                    start_page, end_page = self._find_page_range(child_text, text, page_offsets) if page_offsets else (None, None)
                    child_chunk = DocumentChunk(
                        text=child_text,
                        metadata=child_metadata,
                        chunk_id=child_id,
                        parent_id=parent_id,
                        chunk_type="child",
                        start_page=start_page,
                        end_page=end_page,
                    )
                    chunks.append(child_chunk)

        # Log chunk statistics
        parent_chunks = [c for c in chunks if c.chunk_type == "parent"]
        child_chunks = [c for c in chunks if c.chunk_type == "child"]
        logger.info(f"Generated {len(parent_chunks)} parent chunks, {len(child_chunks)} child chunks")
        if parent_chunks:
            avg_parent_tokens = sum(self.count_tokens(c.text) for c in parent_chunks) / len(parent_chunks)
            logger.info(f"Average parent chunk size: {avg_parent_tokens:.1f} tokens")
        if child_chunks:
            avg_child_tokens = sum(self.count_tokens(c.text) for c in child_chunks) / len(child_chunks)
            logger.info(f"Average child chunk size: {avg_child_tokens:.1f} tokens")

        return chunks

    def _chunk_tutorial(self, text: str, base_metadata: Dict[str, any], page_offsets: Optional[List[Dict[str, any]]] = None) -> List[DocumentChunk]:
        """
        Chunk tutorial document by semantic paragraphs.
        """
        chunks = []

        # Adjust chunk size based on document length
        adjusted_chunk_size = self._get_adjusted_chunk_size(text, settings.tutorial_chunk_size)
        adjusted_overlap = min(settings.tutorial_chunk_overlap, adjusted_chunk_size // 2)
        logger.info(f"Tutorial chunking: adjusted size={adjusted_chunk_size}, overlap={adjusted_overlap}, "
                   f"total_tokens={self.count_tokens(text)}")

        # Split into paragraphs first
        paragraphs = self._split_into_paragraphs(text)

        current_chunk = []
        current_tokens = 0
        chunk_index = 0

        for para in paragraphs:
            para_tokens = self.count_tokens(para)

            if current_tokens + para_tokens > adjusted_chunk_size and current_chunk:
                # Create chunk
                chunk_text = "\n".join(current_chunk)
                chunk_id = self._generate_chunk_id(chunk_text, f"tutorial_{chunk_index}")
                chunk_metadata = base_metadata.copy()
                chunk_metadata.update({
                    "chunk_level": "semantic",
                    "chunk_index": chunk_index,
                    "chunk_id": chunk_id,
                    "chunk_type": "semantic"
                })

                # Calculate page range for tutorial chunk
                start_page, end_page = self._find_page_range(chunk_text, text, page_offsets) if page_offsets else (None, None)
                chunks.append(DocumentChunk(
                    text=chunk_text,
                    metadata=chunk_metadata,
                    chunk_id=chunk_id,
                    chunk_type="semantic",
                    start_page=start_page,
                    end_page=end_page,
                ))

                # Start new chunk with overlap
                chunk_index += 1
                if adjusted_overlap > 0:
                    # Keep last few paragraphs for overlap
                    overlap_tokens = 0
                    overlap_paras = []
                    for overlap_para in reversed(current_chunk):
                        overlap_para_tokens = self.count_tokens(overlap_para)
                        if overlap_tokens + overlap_para_tokens > adjusted_overlap:
                            break
                        overlap_paras.insert(0, overlap_para)
                        overlap_tokens += overlap_para_tokens

                    current_chunk = overlap_paras
                    current_tokens = overlap_tokens
                else:
                    current_chunk = []
                    current_tokens = 0

            current_chunk.append(para)
            current_tokens += para_tokens

        # Add final chunk
        if current_chunk:
            chunk_text = "\n".join(current_chunk)
            chunk_id = self._generate_chunk_id(chunk_text, f"tutorial_{chunk_index}")
            chunk_metadata = base_metadata.copy()
            chunk_metadata.update({
                "chunk_level": "semantic",
                "chunk_index": chunk_index,
                "chunk_id": chunk_id,
                "chunk_type": "semantic"
            })

            # Calculate page range for final tutorial chunk
            start_page, end_page = self._find_page_range(chunk_text, text, page_offsets) if page_offsets else (None, None)
            chunks.append(DocumentChunk(
                text=chunk_text,
                metadata=chunk_metadata,
                chunk_id=chunk_id,
                chunk_type="semantic",
                start_page=start_page,
                end_page=end_page,
            ))

        # Log chunk statistics
        total_chunks = len(chunks)
        avg_tokens = sum(self.count_tokens(chunk.text) for chunk in chunks) / total_chunks if total_chunks > 0 else 0
        logger.info(f"Generated {total_chunks} tutorial chunks, average {avg_tokens:.1f} tokens per chunk")

        return chunks

    def _chunk_example(self, text: str, base_metadata: Dict[str, any], page_offsets: Optional[List[Dict[str, any]]] = None) -> List[DocumentChunk]:
        """
        Keep example files as single chunks.
        """
        chunk_id = self._generate_chunk_id(text, "example_0")
        chunk_metadata = base_metadata.copy()
        chunk_metadata.update({
            "chunk_level": "full",
        })

        # Calculate page range for example chunk
        start_page, end_page = self._find_page_range(text, text, page_offsets) if page_offsets else (None, None)
        return [DocumentChunk(
            text=text,
            metadata=chunk_metadata,
            chunk_id=chunk_id,
            chunk_type="full",
            start_page=start_page,
            end_page=end_page,
        )]

    def _split_into_chapters(self, text: str) -> List[str]:
        """Split manual text into chapter-like sections using heading boundaries."""
        heading_pattern = re.compile(
            r"(?im)^(chapter\s+\d+.*|section\s+\d+.*|\d+(?:\.\d+)+\s+.+)$"
        )
        matches = list(heading_pattern.finditer(text))

        if not matches:
            sections = re.split(r"\n\s*\n\s*\n", text)
            return [s.strip() for s in sections if s.strip()]

        sections: List[str] = []
        for idx, match in enumerate(matches):
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            section_text = text[start:end].strip()
            if section_text:
                sections.append(section_text)

        return sections if sections else [text]

    def _split_into_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs."""
        paragraphs = re.split(r'\n\s*\n', text)
        return [para.strip() for para in paragraphs if para.strip()]

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using simple regex."""
        # Basic sentence splitting by punctuation followed by space
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [sent.strip() for sent in sentences if sent.strip()]

    def _generate_chunk_id(self, text: str, prefix: str = "") -> str:
        """Generate a unique chunk ID."""
        # Create hash from text
        text_hash = hashlib.md5(text.encode()).hexdigest()[:8]
        if prefix:
            return f"{prefix}_{text_hash}"
        return text_hash

    # ── Markdown-aware chunking ────────────────────────────────────────────

    def _parse_md_sections(self, md_text: str) -> List[Dict]:
        """
        Parse markdown text into heading-delimited sections.

        Returns list of dicts with keys: level, heading, content, heading_line
        """
        sections: List[Dict] = []
        current: Optional[Dict] = None
        current_lines: List[str] = []

        for line in md_text.split('\n'):
            hm = re.match(r'^(#{2,4})\s+(.+)$', line)
            if hm:
                if current:
                    current['content'] = '\n'.join(current_lines).strip()
                    sections.append(current)
                current = {
                    'level': len(hm.group(1)),
                    'heading': hm.group(2).strip(),
                    'content': '',
                }
                current_lines = []
            elif current is not None:
                current_lines.append(line)

        if current:
            current['content'] = '\n'.join(current_lines).strip()
            sections.append(current)

        return sections

    def _split_md_paragraphs(self, content: str) -> List[str]:
        """
        Split markdown content into child-friendly segments.

        - Code blocks (``` fences) → kept as single unit
        - Consecutive table lines (| ... |) → kept as single unit
        - Regular paragraphs → split by blank-line boundaries
        """
        if not content.strip():
            return []

        parts: List[str] = []
        lines = content.split('\n')
        i = 0

        while i < len(lines):
            line = lines[i]

            # Code block
            if line.strip().startswith('```'):
                block = [line]
                i += 1
                while i < len(lines) and '```' not in lines[i]:
                    block.append(lines[i])
                    i += 1
                if i < len(lines):
                    block.append(lines[i])
                    i += 1
                parts.append('\n'.join(block))
                continue

            # Table row (starts and ends with |)
            if line.strip().startswith('|') and line.strip().endswith('|'):
                table_lines = [line]
                i += 1
                while (i < len(lines) and lines[i].strip().startswith('|')
                       and lines[i].strip().endswith('|')):
                    table_lines.append(lines[i])
                    i += 1
                parts.append('\n'.join(table_lines))
                continue

            # Blank → skip
            if not line.strip():
                i += 1
                continue

            # Regular paragraph — gather until blank line or code fence
            para = [line]
            i += 1
            while (i < len(lines)
                   and lines[i].strip()
                   and not lines[i].strip().startswith('```')
                   and not (lines[i].strip().startswith('|')
                            and lines[i].strip().endswith('|'))):
                para.append(lines[i])
                i += 1
            parts.append('\n'.join(para))

        return parts

    def chunk_markdown_file(
        self,
        md_path: Path,
        filename: str = "",
        mcnp_version: Optional[str] = None,
        topic: Optional[str] = None,
    ) -> List[DocumentChunk]:
        """
        Chunk a single markdown file using heading structure.

        - ``##`` chapter heading → metadata (not a chunk itself)
        - ``###`` section heading → **parent** chunk
        - Within a ``###`` section, paragraphs / code blocks → **child** chunks
        - If no ``###`` exists, ``##`` becomes the parent chunk level

        Code fences (```````) and markdown tables are never split.
        """
        text = md_path.read_text(encoding='utf-8')

        # Extract chapter title from first ## heading
        chapter_title = ""
        for line in text.split('\n'):
            m = re.match(r'^#{2,4}\s+(.+)$', line)
            if m:
                chapter_title = m.group(1).strip()
                break

        base_metadata = {
            "source_type": "manual",
            "filename": filename or md_path.name,
            "mcnp_version": mcnp_version or "5",
            "topic": topic or "general",
            "chapter": chapter_title,
            "format": "markdown",
        }

        sections = self._parse_md_sections(text)
        if not sections:
            return []

        # Determine parent level: use ### if present, else ##
        parent_level = 3 if any(s['level'] == 3 for s in sections) else 2

        chunks: List[DocumentChunk] = []

        # Derive a file-unique key for chunk ID generation
        file_key = Path(md_path).stem.replace(' ', '_')

        for sec in sections:
            # Skip chapter-level (too broad to be a useful chunk)
            if sec['level'] < parent_level:
                continue

            if sec['level'] == parent_level:
                # → parent chunk
                parent_text = (
                    f"{'#' * parent_level} {sec['heading']}\n\n{sec['content']}"
                )
                parent_id = self._generate_chunk_id(
                    parent_text, f"{file_key}_p"
                )

                parent_meta = base_metadata.copy()
                parent_meta.update({
                    "chunk_level": "parent",
                    "chunk_type": "parent",
                    "chunk_id": parent_id,
                    "section_heading": sec['heading'],
                })

                parent_chunk = DocumentChunk(
                    text=parent_text,
                    metadata=parent_meta,
                    chunk_id=parent_id,
                    chunk_type="parent",
                )
                chunks.append(parent_chunk)

                # Split content into child chunks
                child_texts = self._split_md_paragraphs(sec['content'])

                # ── Merge tiny child chunks ─────────────────────────────────
                # Children under 200 chars are too short for reliable
                # semantic retrieval (embedding signal too weak).  Merge
                # them with adjacent children so that every child chunk
                # has enough context for the embedding model.
                MIN_CHILD_CHARS = 200
                merged_children: List[str] = []
                for ct in child_texts:
                    if not ct.strip():
                        continue
                    if not merged_children:
                        merged_children.append(ct)
                    elif (len(merged_children[-1]) < MIN_CHILD_CHARS
                          or len(ct) < MIN_CHILD_CHARS):
                        merged_children[-1] += '\n\n' + ct
                    else:
                        merged_children.append(ct)
                child_texts = merged_children

                for ci, ct in enumerate(child_texts):
                    if not ct.strip():
                        continue
                    child_id = self._generate_chunk_id(
                        ct, f"{file_key}_c"
                    )
                    child_meta = base_metadata.copy()
                    child_meta.update({
                        "chunk_level": "child",
                        "chunk_type": "child",
                        "chunk_id": child_id,
                        "parent_id": parent_id,
                        "section_heading": sec['heading'],
                        "paragraph_index": ci,
                    })
                    chunks.append(DocumentChunk(
                        text=ct,
                        metadata=child_meta,
                        chunk_id=child_id,
                        parent_id=parent_id,
                        chunk_type="child",
                    ))

        # Log stats
        parent_chunks = [c for c in chunks if c.chunk_type == "parent"]
        child_chunks = [c for c in chunks if c.chunk_type == "child"]
        logger.info(
            f"Markdown file {md_path.name}: "
            f"{len(parent_chunks)} parent, {len(child_chunks)} child chunks"
        )
        return chunks

    def chunk_markdown_files(
        self,
        md_dir: Path,
        mcnp_version: Optional[str] = None,
        topic: Optional[str] = None,
        filename_filter: Optional[str] = None,
    ) -> List[DocumentChunk]:
        """
        Chunk all markdown files in a directory.

        Args:
            md_dir: Directory containing ``.md`` files
            mcnp_version: MCNP version string
            topic: Document topic
            filename_filter: Optional glob filter (e.g. ``"ch02_*.md"``)

        Returns:
            List of all chunks across all markdown files
        """
        pattern = filename_filter or "*.md"
        files = sorted(Path(md_dir).glob(pattern))
        if not files:
            logger.warning(f"No markdown files found in {md_dir}/{pattern}")
            return []

        all_chunks: List[DocumentChunk] = []
        for md_path in files:
            chunks = self.chunk_markdown_file(
                md_path=md_path,
                filename=md_path.name,
                mcnp_version=mcnp_version,
                topic=topic,
            )
            all_chunks.extend(chunks)

        # Grand total
        parents = sum(1 for c in all_chunks if c.chunk_type == "parent")
        children = sum(1 for c in all_chunks if c.chunk_type == "child")
        logger.info(
            f"Total from {len(files)} markdown files: "
            f"{parents} parent, {children} child chunks"
        )
        return all_chunks

    # ── End of class ───────────────────────────────────────────────────────

    def validate_chunks(self, chunks: List[DocumentChunk]) -> bool:
        for chunk in chunks:
            tokens = self.count_tokens(chunk.text)
            if chunk.chunk_type == "parent":
                if tokens > settings.parent_chunk_size * 1.2:  # Allow 20% overflow
                    logger.warning(f"Parent chunk too large: {tokens} tokens")
                    return False
            elif chunk.chunk_type == "child":
                if tokens > settings.child_chunk_size * 1.2:
                    logger.warning(f"Child chunk too large: {tokens} tokens")
                    return False
            elif chunk.chunk_type == "semantic":
                if tokens > settings.tutorial_chunk_size * 1.2:
                    logger.warning(f"Tutorial chunk too large: {tokens} tokens")
                    return False
        return True


def chunk_document(
    text: str,
    metadata: Dict[str, any],
    source_type: str = "manual",
    **kwargs
) -> List[DocumentChunk]:
    """
    Convenience function to chunk a document.

    Args:
        text: Document text
        metadata: Document metadata
        source_type: Type of document
        **kwargs: Additional arguments for DocumentChunker

    Returns:
        List of document chunks
    """
    chunker = DocumentChunker()
    return chunker.chunk_document(text, metadata, source_type, **kwargs)


def chunk_markdown_file(
    md_path: Path,
    filename: str = "",
    mcnp_version: Optional[str] = None,
    topic: Optional[str] = None,
) -> List[DocumentChunk]:
    """
    Convenience function to chunk a single markdown file by heading structure.

    Args:
        md_path: Path to the markdown (.md) file
        filename: Override filename in metadata
        mcnp_version: MCNP version string
        topic: Document topic

    Returns:
        List of parent/child document chunks
    """
    chunker = DocumentChunker()
    return chunker.chunk_markdown_file(
        md_path=md_path,
        filename=filename,
        mcnp_version=mcnp_version,
        topic=topic,
    )


def chunk_markdown_files(
    md_dir: Path,
    mcnp_version: Optional[str] = None,
    topic: Optional[str] = None,
    filename_filter: Optional[str] = None,
) -> List[DocumentChunk]:
    """
    Convenience function to chunk all markdown files in a directory.

    Args:
        md_dir: Directory containing ``.md`` files
        mcnp_version: MCNP version string
        topic: Document topic
        filename_filter: Optional glob filter

    Returns:
        List of all chunks across all files
    """
    chunker = DocumentChunker()
    return chunker.chunk_markdown_files(
        md_dir=md_dir,
        mcnp_version=mcnp_version,
        topic=topic,
        filename_filter=filename_filter,
    )


if __name__ == "__main__":
    """
    命令行入口：直接运行此脚本时，可以测试文档分块功能
    使用方法: python chunking.py [--file <file_path>] [--text <text>] [--no-llama]
    """
    import sys
    import argparse

    parser = argparse.ArgumentParser(description="Test document chunking functionality")
    parser.add_argument("--file", help="Path to document file (PDF, TXT, etc.)")
    parser.add_argument("--text", help="Direct text input for testing")
    parser.add_argument("--parser", choices=["pypdf", "llamaparse", "auto"], default="auto",
                        help="Parser to use: pypdf (default test), llamaparse (requires API key), auto (from .env)")
    parser.add_argument("--no-llama", action="store_true", help="Disable LlamaParse, use PyPDF instead (deprecated, use --parser pypdf)")
    parser.add_argument("--cache", help="Load from parsed JSON cache file")
    parser.add_argument("--show-all", action="store_true", help="Show all chunk details")

    args = parser.parse_args()

    # Create chunker instance for token counting
    chunker = DocumentChunker()

    if args.cache:
        # Load from parsed JSON cache file
        try:
            import json
            from pathlib import Path

            print(f"\n{'='*70}")
            print(f"Loading from cache file: {args.cache}")
            print(f"{'='*70}")

            cache_path = Path(args.cache)
            if not cache_path.exists():
                print(f"[ERROR] Cache file not found: {args.cache}")
                sys.exit(1)

            with open(cache_path, "r", encoding="utf-8") as f:
                result = json.load(f)

            text = result.get("text", "")
            metadata = result.get("metadata", {})

            print(f"Text length: {len(text):,} characters")
            print(f"Pages: {metadata.get('pages', 'N/A')}")
            print(f"Parser: {metadata.get('parser', 'N/A')}")

            # Extract filename from cache path
            filename = cache_path.stem
            # Remove timestamp and parser type suffix
            if "_PyPDF_" in filename:
                filename = filename.split("_PyPDF_")[0]
            elif "_LlamaParse_" in filename:
                filename = filename.split("_LlamaParse_")[0]

            # Chunk the document
            print(f"\n{'='*70}")
            print("Chunking document from cache...")
            print(f"{'='*70}")

            chunks = chunk_document(
                text=text,
                metadata=metadata,
                source_type="manual",
                filename=filename,
                mcnp_version="5",
                topic="test"
            )

            print(f"Generated {len(chunks)} chunks")

            # Show chunk statistics
            parent_chunks = [c for c in chunks if c.chunk_type == "parent"]
            child_chunks = [c for c in chunks if c.chunk_type == "child"]
            print(f"  - Parent chunks: {len(parent_chunks)}")
            print(f"  - Child chunks: {len(child_chunks)}")

            if parent_chunks:
                avg_parent_tokens = sum(chunker.count_tokens(c.text) for c in parent_chunks) / len(parent_chunks)
                print(f"  - Average parent chunk size: {avg_parent_tokens:.1f} tokens")

            if child_chunks:
                avg_child_tokens = sum(chunker.count_tokens(c.text) for c in child_chunks) / len(child_chunks)
                print(f"  - Average child chunk size: {avg_child_tokens:.1f} tokens")

            # Show page information
            chunks_with_pages = [c for c in chunks if c.start_page is not None]
            print(f"\nChunks with page information: {len(chunks_with_pages)}/{len(chunks)}")

            if chunks_with_pages:
                print("Page ranges in chunks:")
                page_ranges = {}
                for chunk in chunks_with_pages[:10]:  # Show first 10
                    if chunk.start_page and chunk.end_page:
                        range_str = f"{chunk.start_page}-{chunk.end_page}"
                    elif chunk.start_page:
                        range_str = str(chunk.start_page)
                    else:
                        range_str = "N/A"

                    if range_str not in page_ranges:
                        page_ranges[range_str] = 0
                    page_ranges[range_str] += 1

                for range_str, count in sorted(page_ranges.items()):
                    print(f"  {range_str}: {count} chunks")

            # Show detailed chunk information if requested
            if args.show_all:
                print(f"\n{'='*70}")
                print("Detailed chunk information:")
                print(f"{'='*70}")

                for i, chunk in enumerate(chunks[:20]):  # Limit to first 20 chunks
                    print(f"\n--- Chunk {i+1} ({chunk.chunk_type}) ---")
                    print(f"ID: {chunk.chunk_id}")
                    if chunk.parent_id:
                        print(f"Parent: {chunk.parent_id}")
                    print(f"Pages: {chunk.start_page}-{chunk.end_page}" if chunk.start_page and chunk.end_page else f"Page: {chunk.start_page}" if chunk.start_page else "Pages: N/A")
                    print(f"Tokens: {chunker.count_tokens(chunk.text)}")
                    try:
                        print(f"Text preview: {chunk.text[:100].replace(chr(10), ' ')}...")
                    except UnicodeEncodeError:
                        # Fallback: encode to utf-8 and decode with errors ignored
                        safe_text = chunk.text[:100].encode('gbk', errors='ignore').decode('gbk', errors='ignore')
                        print(f"Text preview: {safe_text.replace(chr(10), ' ')}...")

            # Show first 3 chunks as examples
            print(f"\n{'='*70}")
            print("Example chunks (first 3):")
            print(f"{'='*70}")

            for i, chunk in enumerate(chunks[:3]):
                print(f"\n--- Chunk {i+1} ({chunk.chunk_type}) ---")
                print(f"ID: {chunk.chunk_id}")
                if chunk.parent_id:
                    print(f"Parent: {chunk.parent_id}")
                print(f"Pages: {chunk.start_page}-{chunk.end_page}" if chunk.start_page and chunk.end_page else f"Page: {chunk.start_page}" if chunk.start_page else "Pages: N/A")
                print(f"Tokens: {chunker.count_tokens(chunk.text)}")
                try:
                    print(f"Text:\n{chunk.text[:200].replace(chr(10), ' ')}...")
                except UnicodeEncodeError:
                    # Fallback: encode to gbk with errors ignored, then decode back
                    safe_text = chunk.text[:200].encode('gbk', errors='ignore').decode('gbk', errors='ignore')
                    print(f"Text:\n{safe_text.replace(chr(10), ' ')}...")

            print(f"\n{'='*70}")
            print("Cache chunking test completed successfully!")
            print(f"{'='*70}")

        except Exception as e:
            print(f"\n[ERROR] Failed to load from cache: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    elif args.file:
        # Parse document from file
        try:
            from .document_parser import parse_document

            print(f"\n{'='*70}")
            print(f"Parsing document: {args.file}")
            print(f"{'='*70}")

            # Determine parser settings
            use_llama_cloud = False
            use_llama_parse = None  # None means use environment variable default

            if args.no_llama:
                # --no-llama overrides --parser
                use_llama_parse = False
                print(f"Parser: PyPDF (forced by --no-llama)")
            elif args.parser == "pypdf":
                use_llama_parse = False
                print(f"Parser: PyPDF (forced by --parser)")
            elif args.parser == "llamaparse":
                use_llama_parse = True
                print(f"Parser: LlamaParse (forced by --parser)")
            else:  # "auto" or not specified
                print(f"Parser: auto (from .env configuration)")

            result = parse_document(
                args.file,
                use_llama_cloud=use_llama_cloud,
                use_llama_parse=use_llama_parse
            )
            text = result["text"]
            metadata = result["metadata"]

            print(f"Text length: {len(text):,} characters")
            print(f"Pages: {metadata.get('pages', 'N/A')}")
            print(f"Parser: {metadata.get('parser', 'N/A')}")

            # Chunk the document
            print(f"\n{'='*70}")
            print("Chunking document...")
            print(f"{'='*70}")

            chunks = chunk_document(
                text=text,
                metadata=metadata,
                source_type="manual",
                filename=args.file,
                mcnp_version="5",
                topic="test"
            )

            print(f"Generated {len(chunks)} chunks")

            # Show chunk statistics
            parent_chunks = [c for c in chunks if c.chunk_type == "parent"]
            child_chunks = [c for c in chunks if c.chunk_type == "child"]
            print(f"  - Parent chunks: {len(parent_chunks)}")
            print(f"  - Child chunks: {len(child_chunks)}")

            if parent_chunks:
                avg_parent_tokens = sum(chunker.count_tokens(c.text) for c in parent_chunks) / len(parent_chunks)
                print(f"  - Average parent chunk size: {avg_parent_tokens:.1f} tokens")

            if child_chunks:
                avg_child_tokens = sum(chunker.count_tokens(c.text) for c in child_chunks) / len(child_chunks)
                print(f"  - Average child chunk size: {avg_child_tokens:.1f} tokens")

            # Show page information
            chunks_with_pages = [c for c in chunks if c.start_page is not None]
            print(f"\nChunks with page information: {len(chunks_with_pages)}/{len(chunks)}")

            if chunks_with_pages:
                print("Page ranges in chunks:")
                page_ranges = {}
                for chunk in chunks_with_pages[:10]:  # Show first 10
                    if chunk.start_page and chunk.end_page:
                        range_str = f"{chunk.start_page}-{chunk.end_page}"
                    elif chunk.start_page:
                        range_str = str(chunk.start_page)
                    else:
                        range_str = "N/A"

                    if range_str not in page_ranges:
                        page_ranges[range_str] = 0
                    page_ranges[range_str] += 1

                for range_str, count in sorted(page_ranges.items()):
                    print(f"  {range_str}: {count} chunks")

            # Show detailed chunk information if requested
            if args.show_all:
                print(f"\n{'='*70}")
                print("Detailed chunk information:")
                print(f"{'='*70}")

                for i, chunk in enumerate(chunks[:20]):  # Limit to first 20 chunks
                    print(f"\n--- Chunk {i+1} ({chunk.chunk_type}) ---")
                    print(f"ID: {chunk.chunk_id}")
                    if chunk.parent_id:
                        print(f"Parent: {chunk.parent_id}")
                    print(f"Pages: {chunk.start_page}-{chunk.end_page}" if chunk.start_page and chunk.end_page else f"Page: {chunk.start_page}" if chunk.start_page else "Pages: N/A")
                    print(f"Tokens: {chunker.count_tokens(chunk.text)}")
                    try:
                        print(f"Text preview: {chunk.text[:100].replace(chr(10), ' ')}...")
                    except UnicodeEncodeError:
                        # Fallback: encode to utf-8 and decode with errors ignored
                        safe_text = chunk.text[:100].encode('gbk', errors='ignore').decode('gbk', errors='ignore')
                        print(f"Text preview: {safe_text.replace(chr(10), ' ')}...")

            # Show first 3 chunks as examples
            print(f"\n{'='*70}")
            print("Example chunks (first 3):")
            print(f"{'='*70}")

            for i, chunk in enumerate(chunks[:3]):
                print(f"\n--- Chunk {i+1} ({chunk.chunk_type}) ---")
                print(f"ID: {chunk.chunk_id}")
                if chunk.parent_id:
                    print(f"Parent: {chunk.parent_id}")
                print(f"Pages: {chunk.start_page}-{chunk.end_page}" if chunk.start_page and chunk.end_page else f"Page: {chunk.start_page}" if chunk.start_page else "Pages: N/A")
                print(f"Tokens: {chunker.count_tokens(chunk.text)}")
                try:
                    print(f"Text:\n{chunk.text[:200].replace(chr(10), ' ')}...")
                except UnicodeEncodeError:
                    # Fallback: encode to gbk with errors ignored, then decode back
                    safe_text = chunk.text[:200].encode('gbk', errors='ignore').decode('gbk', errors='ignore')
                    print(f"Text:\n{safe_text.replace(chr(10), ' ')}...")

            print(f"\n{'='*70}")
            print("Chunking test completed successfully!")
            print(f"{'='*70}")

        except Exception as e:
            print(f"\n[ERROR] Failed: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    elif args.text:
        # Test with direct text input
        try:
            print(f"\n{'='*70}")
            print("Testing chunking with direct text input")
            print(f"{'='*70}")

            chunks = chunk_document(
                text=args.text,
                metadata={"source": "direct_input", "parser": "direct"},
                source_type="manual",
                filename="direct_input.txt",
                mcnp_version="5",
                topic="test"
            )

            print(f"Generated {len(chunks)} chunks")

            for i, chunk in enumerate(chunks[:5]):  # Show first 5 chunks
                print(f"\n--- Chunk {i+1} ({chunk.chunk_type}) ---")
                print(f"ID: {chunk.chunk_id}")
                if chunk.parent_id:
                    print(f"Parent: {chunk.parent_id}")
                print(f"Tokens: {chunker.count_tokens(chunk.text)}")
                print(f"Text preview: {chunk.text[:100].replace(chr(10), ' ')}...")

            print(f"\n{'='*70}")
            print("Direct text chunking test completed!")
            print(f"{'='*70}")

        except Exception as e:
            print(f"\n[ERROR] Failed: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    else:
        # Run built-in test
        print(f"\n{'='*70}")
        print("Running built-in chunking test")
        print(f"{'='*70}")

        test_text = """
        Chapter 1: Introduction to MCNP5

        MCNP5 is a general-purpose Monte Carlo radiation transport code.

        Section 1.1: Basic Concepts

        The code simulates the transport of neutrons, photons, and electrons.

        Chapter 2: Geometry Specification

        MCNP5 uses a combinatorial geometry system.
        """

        chunks = chunk_document(
            test_text,
            metadata={"author": "Test"},
            source_type="manual",
            filename="test.txt",
            mcnp_version="5",
            topic="introduction"
        )

        print(f"Generated {len(chunks)} chunks:")
        for chunk in chunks:
            print(f"  - {chunk.chunk_type} chunk: {len(chunk.text)} chars, tokens: {chunker.count_tokens(chunk.text)}")
            if chunk.parent_id:
                print(f"    parent: {chunk.parent_id}")

        print(f"\n{'='*70}")
        print("Built-in test completed!")
        print(f"{'='*70}")