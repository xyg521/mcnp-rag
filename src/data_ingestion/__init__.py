"""
Data ingestion module for MCNP5 documents.
MCNP5 文档的数据摄取模块 - 负责文档的解析、分块和索引构建
"""

# 从当前包的各个子模块中导入核心类和函数
# document_parser: 文档解析器，负责读取和解析各种格式的文档
from .document_parser import DocumentParser, parse_document

# chunking: 文档分块器，负责将长文档切分成适合检索的小块
from .chunking import DocumentChunker, DocumentChunk, chunk_document

# index_builder: 索引构建器，负责将文档块向量化并建立索引
from .index_builder import IndexBuilder, build_index_from_chunks

# __all__ 定义了当使用 "from data_ingestion import *" 时，哪些名称会被导出
# 这是一个良好的模块封装实践，明确指定模块的公共接口
__all__ = [
    # 文档解析相关
    "DocumentParser",      # 文档解析器类，提供高级的文档解析功能
    "parse_document",      # 文档解析函数，快速解析单个文档的便捷函数
    
    # 文档分块相关
    "DocumentChunker",     # 文档分块器类，提供可配置的分块策略
    "DocumentChunk",       # 文档块数据类，表示一个文档片段及其元数据
    "chunk_document",      # 文档分块函数，快速分块文档的便捷函数
    
    # 索引构建相关
    "IndexBuilder",        # 索引构建器类，负责构建向量索引和BM25索引
    "build_index_from_chunks",  # 索引构建函数，从文档块构建索引的便捷函数
]