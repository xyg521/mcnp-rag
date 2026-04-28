"""
Data ingestion module for MCNP5 documents.
MCNP5 文档的数据摄取模块 - 负责文档的解析、分块和索引构建
"""

# document_parser: 文档解析器，负责读取和解析各种格式的文档
from .document_parser import DocumentParser, parse_document

# cleaner: 文档清洗管线，原始文本→清洗文本→Markdown 格式输出
from .cleaner import DocumentCleaner, clean_parsed_file, clean_parsed_text

# chunking: 文档分块器，负责将文档切分成适合检索的小块
# 支持纯文本分块和 Markdown 感知分块
from .chunking import DocumentChunker, DocumentChunk, chunk_document, chunk_markdown_file, chunk_markdown_files

# index_builder: 索引构建器，负责将文档块向量化并建立索引
from .index_builder import IndexBuilder, build_index_from_chunks

__all__ = [
    # 文档解析相关
    "DocumentParser",
    "parse_document",

    # 文档清洗相关
    "DocumentCleaner",
    "clean_parsed_file",
    "clean_parsed_text",

    # 文档分块相关
    "DocumentChunker",
    "DocumentChunk",
    "chunk_document",
    "chunk_markdown_file",
    "chunk_markdown_files",

    # 索引构建相关
    "IndexBuilder",
    "build_index_from_chunks",
]