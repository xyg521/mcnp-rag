# MCNP5 RAG 智能助手

面向 MCNP5（蒙特卡罗 N 粒子输运代码）的检索增强生成（RAG）智能助手。从 MCNP5 文档中检索知识，回答问题、生成输入文件并诊断运行时错误。

## 系统架构

```
[PDF 文档] --> [DocumentParser] --> [父子分块] --> [IndexBuilder (ChromaDB + BM25)]
                                                          |
[用户查询] --> [HybridRetriever (向量+BM25+RRF融合)] --> [DeepSeek LLM] --> [回答]
                                                          |
[错误信息] --> [ErrorKnowledgeBase (正则匹配)] --> [诊断+修复建议]
```

### 管线阶段

| 阶段 | 模块 | 说明 |
|------|------|------|
| **文档解析** | `src/data_ingestion/document_parser.py` | 多后端 PDF 解析（LlamaCloud -> LlamaParse -> PyPDF 三级回退），支持 DOCX/PPTX/TXT。结果缓存至 `knowledge_base/parsed/`。 |
| **文本分块** | `src/data_ingestion/chunking.py` | 基于 tiktoken 的父子分块策略。父块（~3000 字符）保留章节上下文；子块（~256 字符）用于精确检索。跟踪每个块的页码范围。 |
| **索引构建** | `src/data_ingestion/index_builder.py` | 双索引体系：ChromaDB 向量索引（HuggingFace `bge-base-en-v1.5`）+ BM25 关键词索引（rank-bm25）。支持重置、增量添加和持久化。 |
| **混合检索** | `src/retrieval/retriever.py` | 向量 + BM25 双路召回，RRF 融合算法（90% 加权相似度 + 10% 排序融合）。包含查询扩展和父子上下文丰富。 |
| **错误诊断** | `src/retrieval/error_knowledge_base.py` | 基于正则的 8 种 MCNP5 预定义错误模式匹配（语法、几何、材料、源项）。返回原因、修复建议和参考章节。 |
| **交互问答** | `deepseek_rag_qa.py` | 终端交互式 Q&A，连接检索器到 DeepSeek LLM（OpenAI 兼容 API），附带源引用。 |

## 项目结构

```
rag/
├── src/
│   ├── data_ingestion/       # 文档解析、分块、索引构建
│   │   ├── document_parser.py
│   │   ├── chunking.py
│   │   └── index_builder.py
│   ├── retrieval/            # 混合检索 + 错误知识库
│   │   ├── retriever.py
│   │   └── error_knowledge_base.py
│   └── utils/                # 配置与日志
│       ├── config.py
│       └── logger.py
├── knowledge_base/
│   ├── documents/            # 原始 PDF / 文档
│   ├── parsed/               # 缓存的解析结果（JSON + TXT）
│   ├── vector_db/            # ChromaDB + BM25 索引文件
│   └── error_db/             # 错误知识库 JSON
├── deepseek_rag_qa.py        # 交互式问答应用
├── test_stage1.py            # 阶段一综合测试套件
├── pyproject.toml            # 项目元数据与依赖
└── uv.lock                   # 锁定的依赖版本
```

## 核心设计决策

- **父子分块**：子块提供精确匹配，父块提供完整上下文。这是检索管线中最重要的架构决策。
- **双索引混合检索**：向量搜索（语义）+ BM25（词汇），通过 RRF 融合互补优势。
- **多后端 PDF 解析**：从付费（LlamaCloud）到免费（PyPDF）的优雅降级。
- **解析即缓存**：所有解析结果持久化到磁盘，解耦解析与索引。
- **便捷函数**：每个主要类都有模块级辅助函数（如 `parse_document()`、`create_retriever()`）。

## 技术栈

| 类别 | 技术 |
|------|------|
| RAG 框架 | LlamaIndex 0.10+ |
| 向量数据库 | ChromaDB 0.4+（SQLite3 后端） |
| 嵌入模型 | HuggingFace `BAAI/bge-base-en-v1.5` |
| 关键词检索 | rank-bm25 |
| Token 计数 | tiktoken（`cl100k_base`） |
| 大语言模型 | DeepSeek-V4-Flash（OpenAI 兼容 API） |
| PDF 解析 | PyPDF 3.0+, LlamaParse（可选）, LlamaCloud（可选） |
| 配置管理 | pydantic-settings, python-dotenv |
| 日志 | loguru |
| 包管理 | UV |

## 环境配置

### 前置条件

- Python 3.10+
- [UV](https://github.com/astral-sh/uv) 包管理器

### 安装步骤

```bash
# 克隆仓库
git clone <repository-url>
cd rag

# 创建 .env 文件，配置 API 密钥
cat > .env << 'EOF'
DEEPSEEK_API_KEY=sk-你的api密钥
EOF

# 安装依赖
uv sync
```

### 环境变量

| 变量 | 必填 | 说明 |
|------|------|------|
| `DEEPSEEK_API_KEY` | 是 | DeepSeek API 密钥 |
| `OPENAI_API_KEY` | 否 | OpenAI API 密钥（备选） |
| `HUGGINGFACE_TOKEN` | 否 | HuggingFace 令牌（用于受限模型） |

核心配置项定义在 [src/utils/config.py](src/utils/config.py)，可通过环境变量覆盖。

## 使用方法

### 构建知识库

```python
from src.data_ingestion import parse_document, chunk_document, build_index_from_chunks

# 解析文档
result = parse_document("knowledge_base/documents/manual.pdf")

# 文本分块
chunks = chunk_document(
    result["text"],
    metadata=result["metadata"],
    source_type="manual",
    filename="manual.pdf",
    topic="geometry"
)

# 构建双索引（ChromaDB + BM25）
builder = build_index_from_chunks(chunks, reset=True)
```

### 运行测试套件

```bash
python test_stage1.py
```

### 交互式问答

```bash
python deepseek_rag_qa.py
```

### 代码调用检索

```python
from src.retrieval import create_retriever

retriever = create_retriever()
results = retriever.hybrid_search("如何定义球面？", top_k=3)

for r in results:
    print(f"Score: {r.score:.3f}  |  {r.text[:200]}...")
```

### 错误诊断

```python
from src.retrieval import create_error_knowledge_base

ekb = create_error_knowledge_base()
diagnosis = ekb.diagnose_error("Error: continuation line expected after column 80")

if diagnosis["matched"]:
    print(f"错误类型: {diagnosis['error_type']}")
    print(f"修复建议: {diagnosis['fix_suggestions'][0]}")
```

## 开发状态

**阶段一（已完成）** — 基础设施与知识库：
- [x] 环境配置与日志系统
- [x] 文档解析（PDF、DOCX、PPTX、TXT）
- [x] 父子分块与页码跟踪
- [x] 双索引（ChromaDB + BM25）持久化
- [x] 混合检索与 RRF 融合
- [x] 错误知识库（8 种错误模式）

**规划中** — 后续阶段：
- LangChain Agent 编排层
- MCNP5 输入文件生成与校验
- MCNP5 执行包装与输出解析
- 自动化调试循环（生成 -> 运行 -> 报错 -> 修复）

## 许可证

MIT License
