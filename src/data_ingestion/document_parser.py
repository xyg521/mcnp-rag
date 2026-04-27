"""
Document parser for MCNP5 documents.
Supports PDF, DOCX, PPTX, TXT, and other formats.

MCNP5 文档解析器
支持 PDF、DOCX、PPTX、TXT 等多种格式的文档解析
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Union

from loguru import logger
from dotenv import load_dotenv  # 导入 dotenv 用于加载环境变量

# 加载环境变量（从 .env 文件）
load_dotenv()


class DocumentParser:
    """
    Parse various document formats to extract text and metadata.
    
    文档解析器类：解析各种格式的文档，提取文本内容和元数据
    支持三种 PDF 解析方式（按优先级）：
    1. LlamaCloud（最强大，需要 API 密钥）
    2. LlamaParse（中等，需要 API 密钥）
    3. PyPDF（免费，无需 API 密钥）
    """

    def __init__(self, use_llama_cloud: bool = None, use_llama_parse: bool = None):
        """
        Initialize the document parser.

        初始化文档解析器

        Args:
            use_llama_cloud: Whether to use LlamaCloud for PDF parsing (most accurate)
                           是否使用 LlamaCloud 进行 PDF 解析（最准确，需要 API 密钥）
            use_llama_parse: Whether to use LlamaParse for PDF parsing (more accurate)
                           是否使用 LlamaParse 进行 PDF 解析（较准确，需要 API 密钥）
                           如果 use_llama_cloud 为 True，会优先使用 LlamaCloud
        """
        # 从环境变量读取配置（如果未指定）
        if use_llama_cloud is None:
            env_value = os.getenv("USE_LLAMA_CLOUD", "false").lower()
            use_llama_cloud = env_value in ["true", "1", "yes", "on"]

        if use_llama_parse is None:
            env_value = os.getenv("USE_LLAMA_PARSE", "true").lower()
            use_llama_parse = env_value in ["true", "1", "yes", "on"]

        self.use_llama_cloud = use_llama_cloud
        self.use_llama_parse = use_llama_parse
        self._llama_cloud_available = False
        self._llama_parse_available = False

        # 获取 API 密钥
        self._llama_cloud_api_key = os.getenv("LLAMA_CLOUD_API_KEY")
        self._llama_parse_api_key = os.getenv("LLAMA_PARSE_API_KEY") or os.getenv("LLAMA_CLOUD_API_KEY")

        # 获取 LlamaCloud 解析级别
        self._llama_cloud_tier = os.getenv("LLAMA_CLOUD_TIER", "agentic")

        # 1. 初始化 LlamaCloud（优先级最高）
        if use_llama_cloud:
            try:
                from llama_cloud import AsyncLlamaCloud

                if not self._llama_cloud_api_key:
                    logger.warning("LlamaCloud API key not found. Set LLAMA_CLOUD_API_KEY in .env file.")
                else:
                    # 注意：AsyncLlamaCloud 是异步的，实际使用时需要异步处理
                    # 这里保存客户端供后续使用
                    self.llama_cloud_client = AsyncLlamaCloud(api_key=self._llama_cloud_api_key)
                    self._llama_cloud_available = True
                    logger.info(f"✓ LlamaCloud is available (tier: {self._llama_cloud_tier})")
            except ImportError:
                logger.warning("LlamaCloud not installed. Install with: pip install llama-cloud")
            except Exception as e:
                logger.warning(f"LlamaCloud initialization failed: {e}")

        # 2. 初始化 LlamaParse（优先级次之）
        if use_llama_parse:
            try:
                from llama_parse import LlamaParse

                if not self._llama_parse_api_key:
                    logger.warning("LlamaParse API key not found. Set LLAMA_PARSE_API_KEY in .env file.")
                    raise ValueError("API key required")

                self.llama_parse = LlamaParse(
                    api_key=self._llama_parse_api_key,
                    result_type="text"
                )
                self._llama_parse_available = True
                logger.info("✓ LlamaParse is available for PDF parsing")
            except ImportError:
                logger.warning("LlamaParse not installed. Install with: pip install llama-parse")
            except Exception as e:
                logger.warning(f"LlamaParse initialization failed: {e}")

        # 设置缓存目录
        self.cache_dir = Path(__file__).parent.parent.parent / "knowledge_base" / "parsed"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Cache directory: {self.cache_dir}")

    def _save_to_cache(self, file_path: Path, result: Dict[str, any], parser_type: str) -> None:
        """
        Save parsed result to cache directory.

        将解析结果保存到缓存目录

        Args:
            file_path: Original file path / 原始文件路径
            result: Parsed result dictionary / 解析结果字典
            parser_type: Type of parser used (LlamaParse, PyPDF, etc.) / 使用的解析器类型
        """
        try:
            import json
            from datetime import datetime

            # 生成缓存文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_name = file_path.stem
            cache_base = self.cache_dir / f"{base_name}_{parser_type}_{timestamp}"

            # 1. 保存为JSON（完整结果）
            json_path = cache_base.with_suffix(".json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            logger.info(f"Saved parsed result to JSON cache: {json_path}")

            # 2. 保存为文本文件（仅文本内容）
            text_path = cache_base.with_suffix(".txt")
            with open(text_path, "w", encoding="utf-8") as f:
                f.write(result.get("text", ""))
            logger.info(f"Saved text content to text cache: {text_path}")

            # 3. 保存页面信息（如果有）
            if "pages" in result and result["pages"]:
                pages_path = cache_base.with_suffix(".pages.json")
                with open(pages_path, "w", encoding="utf-8") as f:
                    json.dump(result["pages"], f, indent=2, ensure_ascii=False)
                logger.info(f"Saved page details to cache: {pages_path}")

        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")
    def parse(self, file_path: Union[str, Path]) -> Dict[str, any]:
        """
        Parse a document and return text with metadata.

        解析文档并返回文本内容和元数据

        Args:
            file_path: Path to the document file
                      文档文件的路径

        Returns:
            Dictionary with keys:
            返回的字典包含以下键：
                - text: Extracted text / 提取的文本内容
                - metadata: Document metadata / 文档元数据（标题、作者等）
                - sections: List of sections (if applicable) / 章节列表（如果可用）
        """
        # 将路径转换为 Path 对象，方便操作
        file_path = Path(file_path)

        # 检查文件是否存在
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        logger.info(f"Parsing document: {file_path}")

        # 根据文件扩展名选择对应的解析器
        # 获取文件后缀并转换为小写，如 ".PDF" -> ".pdf"
        extension = file_path.suffix.lower()

        # 根据文件类型调用对应的解析方法
        if extension == ".pdf":
            return self._parse_pdf(file_path)      # PDF 文件
        elif extension == ".docx":
            return self._parse_docx(file_path)     # Word 文档
        elif extension == ".pptx":
            return self._parse_pptx(file_path)     # PowerPoint 演示文稿
        elif extension in [".txt", ".md", ".rst", ".html", ".htm"]:
            return self._parse_text(file_path)      # 文本类文件
        else:
            # 如果不支持的文件格式，尝试按文本文件解析
            logger.warning(f"Unsupported file format: {extension}. Trying text parsing.")
            return self._parse_text(file_path)

    def _parse_pdf(self, file_path: Path) -> Dict[str, any]:
        """
        Parse PDF file.

        解析 PDF 文件（私有方法，仅供内部使用）
        按优先级尝试不同的解析器：LlamaCloud > LlamaParse > PyPDF

        控制方式（从高到低）：
        1. use_llama_cloud=True → 尝试 LlamaCloud，失败后尝试 LlamaParse，再失败用 PyPDF
        2. use_llama_parse=True → 尝试 LlamaParse，失败后用 PyPDF
        3. 以上都 False → 直接用 PyPDF
        """
        # 优先级 1: 使用 LlamaCloud（最强大）
        if self.use_llama_cloud and self._llama_cloud_available:
            try:
                logger.info(f"Using LlamaCloud to parse: {file_path.name}")
                return self._parse_with_llama_cloud(file_path)
            except Exception as e:
                logger.warning(f"LlamaCloud failed: {e}. Falling back to next parser.")
        elif self.use_llama_cloud and not self._llama_cloud_available:
            logger.warning("LlamaCloud requested but not available. Falling back to next parser.")

        # 优先级 2: 使用 LlamaParse（较准确）
        if self.use_llama_parse:
            if self._llama_parse_available:
                try:
                    logger.info(f"Using LlamaParse to parse: {file_path.name}")
                    return self._parse_with_llama_parse(file_path)
                except Exception as e:
                    logger.warning(f"LlamaParse failed: {e}. Falling back to PyPDF.")
            else:
                logger.info("LlamaParse requested but not available (check API key). Using PyPDF instead.")

        # 优先级 3: 回退方案 - 使用 PyPDF 库解析 PDF
        logger.info(f"Using PyPDF to parse: {file_path.name}")
        return self._parse_with_pypdf(file_path)
    
    def _parse_with_llama_cloud(self, file_path: Path) -> Dict[str, any]:
        """
        Use LlamaCloud to parse PDF.
        
        使用 LlamaCloud 解析 PDF（异步操作）
        """
        try:
            import asyncio
            
            async def parse_async():
                # 1. 上传文件
                file_obj = await self.llama_cloud_client.files.create(
                    file=str(file_path),
                    purpose="parse"
                )
                
                # 2. 执行解析
                result = await self.llama_cloud_client.parsing.parse(
                    file_id=file_obj.id,
                    tier=self._llama_cloud_tier,  # 使用配置的解析级别
                    version="latest",
                    expand=["text_full", "markdown_full"]
                )
                
                return result
            
            # 运行异步函数
            result = asyncio.run(parse_async())
            
            # 构建返回结果
            metadata = {
                "title": "",  # LlamaCloud 返回的结果可能包含标题
                "author": "",
                "pages": len(result.markdown_full.split('\n\n')) if result.markdown_full else 0,
                "source": str(file_path.name),
                "parser": f"LlamaCloud({self._llama_cloud_tier})",
            }
            
            return {
                "text": result.text_full if hasattr(result, 'text_full') else "",
                "metadata": metadata,
                "sections": self._split_into_sections(
                    result.text_full if hasattr(result, 'text_full') else ""
                ),
                "markdown": result.markdown_full if hasattr(result, 'markdown_full') else "",  # 额外返回 Markdown
            }
        except Exception as e:
            logger.error(f"LlamaCloud parsing error: {e}")
            raise
    
    def _parse_with_llama_parse(self, file_path: Path) -> Dict[str, any]:
        """
        Use LlamaParse to parse PDF.

        使用 LlamaParse 解析 PDF
        """
        try:
            # 使用 LlamaParse 加载并解析 PDF
            result = self.llama_parse.load_data(str(file_path))
            # 保留每个页面的文本和元数据
            pages = []
            for i, doc in enumerate(result):
                page_info = {
                    "page_num": i + 1,
                    "text": doc.text,
                }
                # 添加页面特定的元数据（如果有）
                if hasattr(doc, 'metadata'):
                    page_info["metadata"] = doc.metadata
                pages.append(page_info)

            # 将所有页面的文本合并（向后兼容）
            combined_text = "\n".join([page["text"] for page in pages])

            # 获取元数据（如果有）
            metadata = {
                "pages": len(pages),
                "source": str(file_path.name),
                "parser": "LlamaParse",
                "page_details": pages,  # 新增：保留页面详细信息
            }
            if result and hasattr(result[0], 'metadata'):
                metadata.update(result[0].metadata)

            result_dict = {
                "text": combined_text,
                "metadata": metadata,
                "sections": self._split_into_sections(combined_text),
                "pages": pages,  # 新增：返回页面列表
            }

            # 保存到缓存
            self._save_to_cache(file_path, result_dict, "LlamaParse")

            return result_dict
        except Exception as e:
            logger.error(f"LlamaParse parsing error: {e}")
            raise
    
    def _parse_with_pypdf(self, file_path: Path) -> Dict[str, any]:
        """
        Use PyPDF to parse PDF.

        使用 PyPDF 解析 PDF（免费，无需 API）
        """
        try:
            import pypdf  # PyPDF2/PyPDF4 的替代库
            reader = pypdf.PdfReader(file_path)  # 创建 PDF 阅读器对象

            # 保留每个页面的文本
            pages = []
            combined_text = ""

            # 逐页提取文本
            for i, page in enumerate(reader.pages):
                page_text = page.extract_text()
                pages.append({
                    "page_num": i + 1,
                    "text": page_text,
                })
                combined_text += page_text + "\n"

            # 提取 PDF 元数据
            metadata = {
                "title": reader.metadata.get("/Title", "") if reader.metadata else "",
                "author": reader.metadata.get("/Author", "") if reader.metadata else "",
                "pages": len(reader.pages),
                "source": str(file_path.name),
                "parser": "PyPDF",
                "page_details": pages,  # 新增：保留页面详细信息
            }

            result_dict = {
                "text": combined_text,
                "metadata": metadata,
                "sections": self._split_into_sections(combined_text),
                "pages": pages,  # 新增：返回页面列表
            }

            # 保存到缓存
            self._save_to_cache(file_path, result_dict, "PyPDF")

            return result_dict
        except Exception as e:
            logger.error(f"Failed to parse PDF with PyPDF: {e}")
            raise

    def _parse_docx(self, file_path: Path) -> Dict[str, any]:
        """
        Parse DOCX file.
        
        解析 Word 文档（.docx 格式）
        """
        try:
            import docx  # python-docx 库
            doc = docx.Document(file_path)  # 打开 Word 文档
            
            # 提取所有段落的文本，用换行符连接
            text = "\n".join([paragraph.text for paragraph in doc.paragraphs])

            # 提取文档属性（元数据）
            metadata = {
                "title": doc.core_properties.title or "",
                "author": doc.core_properties.author or "",
                "source": str(file_path.name),
                "parser": "python-docx",
            }

            sections = []
            # 尝试从标题样式中提取章节信息
            for paragraph in doc.paragraphs:
                # 如果段落样式以 "Heading" 开头，说明是标题
                if paragraph.style and paragraph.style.name.startswith("Heading"):
                    sections.append(paragraph.text)

            return {
                "text": text,
                "metadata": metadata,
                "sections": sections,
            }
        except Exception as e:
            logger.error(f"Failed to parse DOCX: {e}")
            raise

    def _parse_pptx(self, file_path: Path) -> Dict[str, any]:
        """
        Parse PPTX file.
        
        解析 PowerPoint 演示文稿（.pptx 格式）
        """
        try:
            from pptx import Presentation  # python-pptx 库
            prs = Presentation(file_path)   # 打开 PPTX 文件
            text_parts = []   # 存储每张幻灯片的文本
            sections = []      # 存储章节信息（这里用幻灯片编号）

            # 遍历每一张幻灯片
            for i, slide in enumerate(prs.slides):
                slide_text = []
                # 遍历幻灯片中的所有形状（文本框、图片等）
                for shape in slide.shapes:
                    if hasattr(shape, "text"):  # 如果形状有文本属性
                        if shape.text:  # 只添加非空文本
                            slide_text.append(shape.text)

                # 将当前幻灯片的文本组合起来
                if slide_text:
                    slide_content = "\n".join(slide_text)
                    text_parts.append(f"Slide {i+1}:\n{slide_content}")
                    sections.append(f"Slide {i+1}")  # 每张幻灯片作为一个"章节"

            # 将所有幻灯片的文本用空行分隔
            text = "\n\n".join(text_parts)
            metadata = {
                "slides": len(prs.slides),
                "source": str(file_path.name),
                "parser": "python-pptx",
            }

            return {
                "text": text,
                "metadata": metadata,
                "sections": sections,
            }
        except Exception as e:
            logger.error(f"Failed to parse PPTX: {e}")
            raise

    def _parse_text(self, file_path: Path) -> Dict[str, any]:
        """
        Parse plain text file.
        
        解析纯文本文件
        """
        try:
            # 首先尝试 UTF-8 编码
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()

            metadata = {
                "source": str(file_path.name),
                "parser": "text",
            }

            return {
                "text": text,
                "metadata": metadata,
                "sections": self._split_into_sections(text),
            }
        except UnicodeDecodeError:
            # 如果 UTF-8 解码失败，尝试 latin-1 编码（更宽松的编码）
            try:
                with open(file_path, "r", encoding="latin-1") as f:
                    text = f.read()
                metadata = {
                    "source": str(file_path.name),
                    "parser": "text(latin-1)",
                }
                return {
                    "text": text,
                    "metadata": metadata,
                    "sections": self._split_into_sections(text),
                }
            except Exception as e:
                logger.error(f"Failed to parse text file: {e}")
                raise

    def _split_into_sections(self, text: str, max_lines: int = 50) -> List[str]:
        """
        Split text into sections based on common patterns.
        
        根据常见模式将文本分割成章节
        
        Args:
            text: Text to split / 要分割的文本
            max_lines: Maximum lines per section / 每个章节的最大行数

        Returns:
            List of section titles or identifiers / 章节标题或标识符列表
        """
        if not text:
            return []
        
        lines = text.split("\n")  # 按行分割文本
        sections = []             # 存储章节标题

        current_section = []      # 当前正在处理的章节内容
        section_count = 0         # 章节计数器

        # 遍历每一行
        for line in lines:
            current_section.append(line)

            # 判断是否应该开始新的章节
            # 以下模式通常表示新章节的开始：
            # - 以 # 或 ## 开头（Markdown 标题）
            # - 以 Chapter、Section、CHAPTER、SECTION 开头
            # - 当前章节内容达到最大行数限制
            line_stripped = line.strip()
            if (line_stripped.startswith("#") or
                line_stripped.startswith("##") or
                line_stripped.startswith("Chapter") or
                line_stripped.startswith("Section") or
                line_stripped.startswith("CHAPTER") or
                line_stripped.startswith("SECTION") or
                len(current_section) >= max_lines):

                if current_section:
                    # 生成章节标题
                    section_title = f"Section {section_count + 1}"
                    # 尝试从第一行提取标题
                    first_line = current_section[0].strip()
                    if first_line and len(first_line) < 100:  # 标题通常不会太长
                        section_title = first_line

                    sections.append(section_title)
                    section_count += 1
                    current_section = []  # 重置当前章节

        # 添加剩余的文本作为最后一个章节
        if current_section:
            sections.append(f"Section {section_count + 1}")

        return sections


def parse_document(file_path: Union[str, Path], **kwargs) -> Dict[str, any]:
    """
    Convenience function to parse a document.
    
    文档解析的便捷函数，封装了 DocumentParser 的创建和调用
    
    Args:
        file_path: Path to the document file / 文档文件路径
        **kwargs: Additional arguments for DocumentParser / 传递给 DocumentParser 的额外参数
                 支持 use_llama_cloud=True/False 和 use_llama_parse=True/False
    
    Examples:
        # 使用默认配置（从 .env 读取）
        result = parse_document("doc.pdf")
        
        # 强制使用 PyPDF
        result = parse_document("doc.pdf", use_llama_cloud=False, use_llama_parse=False)
        
        # 强制使用 LlamaCloud
        result = parse_document("doc.pdf", use_llama_cloud=True)
        
        # 强制使用 LlamaParse
        result = parse_document("doc.pdf", use_llama_cloud=False, use_llama_parse=True)

    Returns:
        Parsed document dictionary / 解析后的文档字典
    """
    # 创建解析器实例并解析文档
    parser = DocumentParser(**kwargs)
    return parser.parse(file_path)


if __name__ == "__main__":
    """
    命令行入口：直接运行此脚本时，可以测试文档解析功能
    使用方法: python document_parser.py <file_path> [--parser pypdf|llamaparse] [--no-llama]
    """
    import sys

    # 解析命令行参数
    parser_type = None  # None 表示自动选择（根据环境变量）
    file_path = None

    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == "--parser":
            if i + 1 < len(sys.argv):
                parser_type = sys.argv[i + 1]
                i += 2
            else:
                print("Error: --parser requires a value (pypdf or llamaparse)")
                sys.exit(1)
        elif arg == "--no-llama":
            parser_type = "pypdf"  # --no-llama 等价于 --parser pypdf
            i += 1
        elif arg.startswith("--"):
            print(f"Error: Unknown option {arg}")
            sys.exit(1)
        else:
            file_path = arg
            i += 1

    if file_path:
        # 根据 parser_type 设置参数
        use_llama_cloud = False
        use_llama_parse = None  # None 表示使用环境变量默认值

        if parser_type == "pypdf":
            use_llama_cloud = False
            use_llama_parse = False
            print(f"Using parser: PyPDF (forced)")
        elif parser_type == "llamaparse":
            use_llama_cloud = False
            use_llama_parse = True
            print(f"Using parser: LlamaParse (forced)")
        else:
            # 自动选择：使用环境变量配置
            print(f"Using parser: auto (from .env configuration)")

        # 解析文档
        try:
            result = parse_document(
                file_path,
                use_llama_cloud=use_llama_cloud,
                use_llama_parse=use_llama_parse
            )
            # 输出解析结果摘要
            print(f"\n{'='*60}")
            print(f"Parsed document: {file_path}")
            print(f"{'='*60}")
            print(f"Text length: {len(result['text']):,} characters")
            try:
                print(f"Metadata: {result['metadata']}")
            except UnicodeEncodeError:
                # Fallback for Windows console encoding
                meta_str = str(result['metadata']).encode('gbk', errors='ignore').decode('gbk', errors='ignore')
                print(f"Metadata: {meta_str}")
            print(f"Sections: {len(result['sections'])}")

            # 显示前 500 个字符
            print(f"\n{'='*60}")
            print("Preview (first 500 characters):")
            print(f"{'='*60}")
            try:
                print(result['text'][:500])
            except UnicodeEncodeError:
                print(result['text'][:500].encode('gbk', errors='ignore').decode('gbk', errors='ignore'))

            # 如果返回了 Markdown，也显示一部分
            if 'markdown' in result and result['markdown']:
                print(f"\n{'='*60}")
                print("Markdown Preview (first 500 characters):")
                print(f"{'='*60}")
                print(result['markdown'][:500])

        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
    else:
        # 显示使用说明
        print("Usage: python document_parser.py <file_path> [--parser pypdf|llamaparse] [--no-llama]")
        print("\nOptions:")
        print("  --parser pypdf|llamaparse  强制使用指定的解析器")
        print("  --no-llama                 强制使用 PyPDF（等价于 --parser pypdf）")
        print("\nExamples:")
        print("  python document_parser.py document.pdf                    # 自动选择（根据 .env 配置）")
        print("  python document_parser.py document.pdf --parser pypdf     # 强制使用 PyPDF")
        print("  python document_parser.py document.pdf --parser llamaparse # 强制使用 LlamaParse")
        print("  python document_parser.py document.pdf --no-llama         # 强制使用 PyPDF（旧语法）")
        print("  --no-llama    Disable LlamaParse, use PyPDF instead")
        print("\nExamples:")
        print("  python document_parser.py document.pdf")
        print("  python document_parser.py document.pdf --no-llama")