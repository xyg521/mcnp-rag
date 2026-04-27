"""
Configuration management for the MCNP5 RAG agent.
MCNP5 RAG 智能体的配置管理模块
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings

# Load environment variables from .env file
# 从 .env 文件加载环境变量（如 API 密钥等敏感信息）
load_dotenv()


class Settings(BaseSettings):
    """
    Application settings.
    
    应用配置类，继承自 BaseSettings，可以自动从环境变量读取配置值
    所有配置项都可以通过 .env 文件或系统环境变量覆盖
    """

    # ==================== API Keys / API 密钥 ====================
    deepseek_api_key: str = Field(..., env="DEEPSEEK_API_KEY")
    """DeepSeek API 密钥，必填项，用于调用 DeepSeek 大模型"""
    
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    """OpenAI API 密钥，可选，用于调用 OpenAI 模型"""
    
    huggingface_token: Optional[str] = Field(default=None, env="HUGGINGFACE_TOKEN")
    """HuggingFace 访问令牌，可选，用于下载或使用 HuggingFace 模型"""

    # ==================== Paths / 路径配置 ====================
    # __file__ 是当前文件的完整路径
    # .parent 是上一级目录，连续使用 .parent 可以向上导航目录树
    # 这里：当前文件所在目录 -> src/utils/ -> src/ -> 项目根目录
    project_root: Path = Path(__file__).parent.parent.parent
    """项目根目录路径，通过当前配置文件的层级自动推导得到"""
    
    data_dir: Path = project_root / "knowledge_base"
    """知识库根目录，存储所有文档和向量数据库"""
    
    documents_dir: Path = data_dir / "documents"
    """原始文档存放目录，如 PDF、文本文件等"""
    
    vector_db_dir: Path = data_dir / "vector_db"
    """向量数据库存储目录，存放 Chroma 向量数据库文件"""
    
    error_db_dir: Path = data_dir / "error_db"
    """错误信息数据库目录，存放 MCNP 错误模式相关的数据"""
    
    config_dir: Path = project_root / "config"
    """配置文件目录，存放其他配置相关文件"""
    
    logs_dir: Path = project_root / "logs"
    """日志文件目录，存放程序运行日志"""

    # ==================== Model configurations / 模型配置 ====================
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    """文本嵌入模型名称，用于将文本转换为向量，BAAI/bge-base-en-v1.5 是英文优化模型"""
    
    llm_model: str = "DeepSeek-V4-Flash"
    """大语言模型名称，DeepSeek-V4-Flash 是 DeepSeek 的快速推理模型"""
    
    llm_api_base: str = "https://api.deepseek.com/v1"
    """大语言模型 API 基础 URL，OpenAI 兼容接口的地址"""
    
    llm_temperature: float = 0.1
    """模型生成温度，控制输出的随机性。范围 0-1，值越小输出越确定，越大越随机"""

    # ==================== Chunking settings / 文本分块设置 ====================
    parent_chunk_size: int = 3000
    """父块大小（字符数），较大的块保留更多上下文信息，用于章节级别的检索"""
    
    parent_chunk_overlap: int = 0
    """父块之间的重叠字符数，0 表示无重叠"""
    
    child_chunk_size: int = 256
    """子块大小（字符数），较小的块用于精确检索，提高匹配精度"""
    
    child_chunk_overlap: int = 50
    """子块之间的重叠字符数，保证边界信息不丢失"""
    
    tutorial_chunk_size: int = 256
    """教程文档的专用分块大小，适合教程类文档"""
    
    tutorial_chunk_overlap: int = 50
    """教程文档的专用分块重叠，保持上下文连续性"""

    # ==================== Retrieval settings / 检索设置 ====================
    top_k: int = 5
    """检索时返回的最相关文档块数量，用于最终的 LLM 输入"""
    
    similarity_top_k: int = 10
    """相似度检索时初步筛选的候选数量，之后会通过重排序进一步筛选"""
    
    bm25_weight: float = 0.4
    """BM25 检索算法（基于关键词匹配）的权重，与向量检索混合使用时有效"""
    
    vector_weight: float = 0.6
    """向量检索（语义相似度）的权重，与 BM25 混合使用时权重和为 1"""

    # ==================== Vector database / 向量数据库配置 ====================
    chroma_collection_name: str = "mcnp5_documents"
    """Chroma 向量数据库中的集合名称，相当于数据表名，用于存储文档块"""
    
    # 注意：chroma_persist_directory 不能直接引用 vector_db_dir，
    # 因为 vector_db_dir 在类定义时还不存在，所以使用字符串拼接
    chroma_persist_directory: str = str(Path(__file__).parent.parent.parent / "knowledge_base" / "vector_db" / "chroma")
    """Chroma 向量数据库的持久化存储目录，使用绝对路径确保正确"""

    # ==================== Error database / 错误数据库配置 ====================
    error_collection_name: str = "mcnp5_errors"
    """错误信息集合名称，用于存储和检索 MCNP5 相关的错误模式"""

    class Config:
        """Pydantic 内部配置类，用于控制 Settings 类的行为"""
        env_file = ".env"           # 指定环境变量文件名
        env_file_encoding = "utf-8" # 环境变量文件的编码格式
        # 如果 .env 中有未定义的字段，允许忽略（避免报错）
        extra = "ignore"            # 忽略未在类中定义的额外字段


# ==================== Create global settings instance / 创建全局配置实例 ====================
# 实例化 Settings 类，此时会自动读取环境变量并验证配置
# 如果缺少必填项（如 DEEPSEEK_API_KEY），此处会抛出异常
settings = Settings()

# ==================== Ensure directories exist / 确保目录存在 ====================
# 遍历所有配置中定义的目录路径，确保它们存在
for dir_path in [
    settings.documents_dir,   # 文档目录
    settings.vector_db_dir,   # 向量数据库目录
    settings.error_db_dir,    # 错误数据库目录
    settings.config_dir,      # 配置文件目录
    settings.logs_dir,        # 日志目录
]:
    # mkdir 创建目录
    # parents=True 表示自动创建中间缺失的父目录（类似 mkdir -p）
    # exist_ok=True 表示如果目录已存在，不报错
    dir_path.mkdir(parents=True, exist_ok=True)

# ==================== 配置验证（可选） ====================
# 打印配置信息（仅用于调试，生产环境可注释）
if os.getenv("DEBUG", "false").lower() == "true":
    print("\n" + "=" * 60)
    print("Configuration loaded:")
    print("=" * 60)
    print(f"Project root: {settings.project_root}")
    print(f"Documents dir: {settings.documents_dir}")
    print(f"Vector DB dir: {settings.vector_db_dir}")
    print(f"Embedding model: {settings.embedding_model}")
    print(f"LLM model: {settings.llm_model}")
    print(f"Chunk sizes: parent={settings.parent_chunk_size}, child={settings.child_chunk_size}")
    print(f"Retrieval: top_k={settings.top_k}, bm25_weight={settings.bm25_weight}, vector_weight={settings.vector_weight}")
    print("=" * 60 + "\n")