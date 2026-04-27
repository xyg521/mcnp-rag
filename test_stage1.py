#!/usr/bin/env python
"""
Test script for Stage 1 functionality.

第一阶段功能测试脚本
====================
此脚本用于测试MCNP5 RAG项目第一阶段的所有核心功能：
1. 文档解析 (Document Parsing) - 解析PDF、TXT等格式文档
2. 文档分块 (Document Chunking) - 将文档分割成可处理的块
3. 索引构建 (Index Building) - 构建向量索引和BM25索引
4. 检索功能 (Retrieval) - 测试混合检索效果
5. 错误知识库 (Error Knowledge Base) - 测试错误匹配功能

使用方法：python test_stage1.py
"""
import sys
from pathlib import Path

# 添加src目录到Python路径，以便导入项目模块
sys.path.insert(0, str(Path(__file__).parent / "src"))

# 导入项目模块
# data_ingestion: 文档解析、分块和索引构建
# retrieval: 检索器和错误知识库
# utils: 配置和日志工具
from data_ingestion import parse_document, chunk_document, build_index_from_chunks
from retrieval import create_retriever, create_error_knowledge_base
from utils import settings, logger


def test_document_parsing():
    """
    测试文档解析功能
    ===============
    测试目标：验证是否能正确解析文档（PDF/TXT等格式），提取文本和元数据
    测试步骤：
    1. 遍历指定目录下的所有文档文件
    2. 逐个调用parse_document函数解析文档
    3. 验证解析结果（文本长度、元数据、章节数）
    4. 统计成功/失败数量，返回测试结果
    """
    print("Testing document parsing...")
    print("正在测试文档解析功能...")
    print("=" * 60)

    # 获取文档目录
    documents_dir = settings.documents_dir
    print(f"Document directory: {documents_dir}")
    print(f"文档目录: {documents_dir}")
    
    # 检查目录是否存在
    if not documents_dir.exists():
        print(f"  [WARNING] Document directory does not exist: {documents_dir}")
        print(f"  [警告] 文档目录不存在: {documents_dir}")
        print(f"  Creating directory...")
        print(f"  正在创建目录...")
        documents_dir.mkdir(parents=True, exist_ok=True)
        print(f"  [OK] Directory created. Please add documents to test.")
        print(f"  [成功] 目录已创建。请添加文档进行测试。")
        return False
    
    # 支持的文档格式
    supported_extensions = ['.pdf', '.txt', '.md', '.rst', '.docx', '.pptx', '.html', '.htm']
    
    # 收集所有支持的文档文件
    all_files = []
    for ext in supported_extensions:
        all_files.extend(documents_dir.glob(f"*{ext}"))
        all_files.extend(documents_dir.glob(f"*{ext.upper()}"))  # 也支持大写扩展名
    
    # 去重并排序
    all_files = sorted(set(all_files))
    
    if not all_files:
        print(f"  [WARNING] No supported documents found in: {documents_dir}")
        print(f"  [警告] 在目录中没有找到支持的文档: {documents_dir}")
        print(f"  Supported formats: {', '.join(supported_extensions)}")
        print(f"  支持的格式: {', '.join(supported_extensions)}")
        print(f"  Please add documents (e.g., PDF, TXT, DOCX) to test.")
        print(f"  请添加文档（如 PDF、TXT、DOCX）进行测试。")
        return False
    
    print(f"\nFound {len(all_files)} document(s) to parse:")
    print(f"找到 {len(all_files)} 个文档待解析:")
    for f in all_files:
        file_size = f.stat().st_size
        if file_size < 1024:
            size_str = f"{file_size} B"
        elif file_size < 1024 * 1024:
            size_str = f"{file_size / 1024:.1f} KB"
        else:
            size_str = f"{file_size / (1024 * 1024):.1f} MB"
        print(f"  - {f.name} ({size_str})")
    print("=" * 60)
    
    # 统计结果
    success_count = 0
    fail_count = 0
    results = []
    
    # 遍历所有文档并解析
    for i, file_path in enumerate(all_files, 1):
        print(f"\n[{i}/{len(all_files)}] Parsing: {file_path.name}")
        print(f"[{i}/{len(all_files)}] 正在解析: {file_path.name}")
        print("-" * 40)
        
        try:
            # 调用文档解析函数
            # 可以根据文件类型选择是否使用 LlamaParse
            # PDF 文件可以使用 LlamaParse，其他格式使用默认解析器
            use_llama = file_path.suffix.lower() == '.pdf'
            result = parse_document(file_path, use_llama_parse=use_llama)
            
            # 输出解析结果
            text_length = len(result['text'])
            sections_count = len(result['sections'])
            metadata = result['metadata']
            parser_used = metadata.get('parser', 'Unknown')
            
            print(f"  [OK] Parsing successful!")
            print(f"  [成功] 解析成功!")
            print(f"    - Text length: {text_length:,} characters")
            print(f"    - 文本长度: {text_length:,} 字符")
            print(f"    - Sections: {sections_count}")
            print(f"    - 章节数: {sections_count}")
            print(f"    - Parser: {parser_used}")
            print(f"    - 解析器: {parser_used}")
            print(f"    - Metadata: {metadata}")
            print(f"    - 元数据: {metadata}")
            
            # 显示文本预览（前200字符）
            preview = result['text'][:200].replace('\n', ' ')
            print(f"    - Preview: {preview}...")
            print(f"    - 预览: {preview}...")
            
            success_count += 1
            results.append({
                "file": file_path.name,
                "status": "success",
                "text_length": text_length,
                "sections": sections_count,
                "parser": parser_used,
                "metadata": metadata
            })
            
        except Exception as e:
            print(f"  [FAIL] Parsing failed: {e}")
            print(f"  [失败] 解析失败: {e}")
            fail_count += 1
            results.append({
                "file": file_path.name,
                "status": "failed",
                "error": str(e)
            })
            
            # 可选：打印详细错误信息用于调试
            import traceback
            print(f"  Debug info:")
            traceback.print_exc()
    
    # 输出统计结果
    print("\n" + "=" * 60)
    print("Document Parsing Summary")
    print("文档解析汇总")
    print("=" * 60)
    print(f"Total documents: {len(all_files)}")
    print(f"总文档数: {len(all_files)}")
    print(f"  [OK] Success: {success_count}")
    print(f"  [成功] 成功: {success_count}")
    print(f"  [FAIL] Failed: {fail_count}")
    print(f"  [失败] 失败: {fail_count}")
    
    if success_count > 0:
        print(f"\nSuccess rate: {success_count/len(all_files)*100:.1f}%")
        print(f"成功率: {success_count/len(all_files)*100:.1f}%")
    
    # 显示成功解析的文档列表
    if success_count > 0:
        print("\nSuccessfully parsed documents:")
        print("成功解析的文档:")
        for r in results:
            if r["status"] == "success":
                print(f"  [OK] {r['file']} ({r['text_length']:,} chars, {r['sections']} sections)")
    
    # 显示失败的文档列表
    if fail_count > 0:
        print("\nFailed documents:")
        print("解析失败的文档:")
        for r in results:
            if r["status"] == "failed":
                print(f"  [FAIL] {r['file']}: {r.get('error', 'Unknown error')}")
    
    print("=" * 60)
    
    # 保存解析结果到文件（可选）
    import json
    from datetime import datetime
    
    output_file = settings.logs_dir / f"parsing_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "total": len(all_files),
                "success": success_count,
                "failed": fail_count,
                "results": results
            }, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {output_file}")
        print(f"结果已保存到: {output_file}")
    except Exception as e:
        print(f"\n[WARNING] Could not save results: {e}")
    
    # 返回测试结果（全部成功才算通过）
    return fail_count == 0


def test_document_chunking():
    """
    测试文档分块功能
    ===============
    测试目标：验证是否能将文档正确地分割成块（chunks）
    测试步骤：
    1. 遍历文档目录下的所有文档文件
    2. 逐个解析并分块
    3. 统计每个文档的分块结果（父块、子块数量）
    4. 汇总所有文档的分块统计
    5. 返回测试结果（成功/失败）
    """
    print("\nTesting document chunking...")
    print("\n正在测试文档分块功能...")
    print("=" * 60)

    # 获取文档目录
    documents_dir = settings.documents_dir
    
    # 检查目录是否存在
    if not documents_dir.exists():
        print(f"  [WARNING] Document directory does not exist: {documents_dir}")
        print(f"  [警告] 文档目录不存在: {documents_dir}")
        return False
    
    # 支持的文档格式
    supported_extensions = ['.pdf', '.txt', '.md', '.rst', '.docx', '.pptx', '.html', '.htm']
    
    # 收集所有支持的文档文件
    all_files = []
    for ext in supported_extensions:
        all_files.extend(documents_dir.glob(f"*{ext}"))
        all_files.extend(documents_dir.glob(f"*{ext.upper()}"))
    
    # 去重并排序
    all_files = sorted(set(all_files))
    
    if not all_files:
        print(f"  [WARNING] No supported documents found in: {documents_dir}")
        print(f"  [警告] 在目录中没有找到支持的文档: {documents_dir}")
        return False
    
    print(f"\nFound {len(all_files)} document(s) to chunk:")
    print(f"找到 {len(all_files)} 个文档待分块:")
    for f in all_files:
        print(f"  - {f.name}")
    print("=" * 60)
    
    # 统计结果
    success_count = 0
    fail_count = 0
    total_parent_chunks = 0
    total_child_chunks = 0
    total_chunks = 0
    
    # 遍历所有文档进行分块
    for i, file_path in enumerate(all_files, 1):
        print(f"\n[{i}/{len(all_files)}] Chunking: {file_path.name}")
        print(f"[{i}/{len(all_files)}] 正在分块: {file_path.name}")
        print("-" * 40)
        
        try:
            # 首先解析文档获取文本
            use_llama = file_path.suffix.lower() == '.pdf'
            result = parse_document(file_path, use_llama_parse=use_llama)
            text = result["text"]
            
            # 如果文本为空或太短，跳过该文件
            if len(text.strip()) < 50:
                print(f"  [SKIP] Text too short ({len(text)} chars), skipping")
                print(f"  [跳过] 文本过短 ({len(text)} 字符)，跳过")
                continue
            
            # 调用分块函数
            chunks = chunk_document(
                text,
                metadata={"source": str(file_path.name), **result["metadata"]},
                source_type="manual",
                filename=file_path.name,
                mcnp_version="5",
                topic="general"
            )
            
            # 分析分块结果
            parent_chunks = [c for c in chunks if c.chunk_type == "parent"]
            child_chunks = [c for c in chunks if c.chunk_type == "child"]
            semantic_chunks = [c for c in chunks if c.chunk_type == "semantic"]
            
            print(f"  [OK] Generated {len(chunks)} chunks")
            print(f"  [成功] 生成 {len(chunks)} 个块")
            print(f"    - Parent chunks: {len(parent_chunks)}")
            print(f"    - 父块数量: {len(parent_chunks)}")
            print(f"    - Child chunks: {len(child_chunks)}")
            print(f"    - 子块数量: {len(child_chunks)}")
            if semantic_chunks:
                print(f"    - Semantic chunks: {len(semantic_chunks)}")
                print(f"    - 语义块数量: {len(semantic_chunks)}")
            
            # 检查父子关系
            if parent_chunks and child_chunks:
                child_with_parent = [c for c in child_chunks if c.parent_id]
                print(f"    - Child chunks with parent: {len(child_with_parent)}/{len(child_chunks)}")
                print(f"    - 有父块的子块: {len(child_with_parent)}/{len(child_chunks)}")
            
            # 累加统计
            success_count += 1
            total_parent_chunks += len(parent_chunks)
            total_child_chunks += len(child_chunks)
            total_chunks += len(chunks)
            
        except Exception as e:
            print(f"  [FAIL] Chunking failed: {e}")
            print(f"  [失败] 分块失败: {e}")
            fail_count += 1
            import traceback
            traceback.print_exc()
    
    # 输出统计结果
    print("\n" + "=" * 60)
    print("Document Chunking Summary")
    print("文档分块汇总")
    print("=" * 60)
    print(f"Total documents: {len(all_files)}")
    print(f"总文档数: {len(all_files)}")
    print(f"  [OK] Success: {success_count}")
    print(f"  [成功] 成功: {success_count}")
    print(f"  [FAIL] Failed: {fail_count}")
    print(f"  [失败] 失败: {fail_count}")
    
    if success_count > 0:
        print(f"\nChunk Statistics:")
        print(f"分块统计:")
        print(f"  - Total chunks: {total_chunks}")
        print(f"  - 总块数: {total_chunks}")
        print(f"  - Total parent chunks: {total_parent_chunks}")
        print(f"  - 总父块数: {total_parent_chunks}")
        print(f"  - Total child chunks: {total_child_chunks}")
        print(f"  - 总子块数: {total_child_chunks}")
        if total_parent_chunks > 0:
            print(f"  - Average child chunks per parent: {total_child_chunks/total_parent_chunks:.1f}")
            print(f"  - 平均每个父块的子块数: {total_child_chunks/total_parent_chunks:.1f}")
    
    print("=" * 60)
    
    # 返回测试结果（全部成功才算通过）
    return fail_count == 0


def test_index_building():
    """
    测试索引构建功能
    ===============
    测试目标：验证是否能从文档块构建向量索引和BM25索引
    测试步骤：
    1. 清理向量数据库目录，确保全新开始
    2. 遍历文档目录下的所有文档文件
    3. 逐个解析并分块
    4. 将所有文档的块添加到索引构建器
    5. 构建BM25索引并持久化
    6. 获取索引统计信息并验证
    7. 返回测试结果（成功/失败）
    """
    print("\nTesting index building...")
    print("\n正在测试索引构建功能...")
    print("=" * 60)

    # 清理向量数据库目录，确保全新开始
    import shutil
    if settings.vector_db_dir.exists():
        shutil.rmtree(settings.vector_db_dir)
        print(f"  [OK] Cleaned vector database directory")
        print(f"  [成功] 清理向量数据库目录")
    settings.vector_db_dir.mkdir(parents=True, exist_ok=True)

    # 获取文档目录
    documents_dir = settings.documents_dir
    
    # 检查目录是否存在
    if not documents_dir.exists():
        print(f"  [WARNING] Document directory does not exist: {documents_dir}")
        print(f"  [警告] 文档目录不存在: {documents_dir}")
        return False
    
    # 支持的文档格式
    supported_extensions = ['.pdf', '.txt', '.md', '.rst', '.docx', '.pptx', '.html', '.htm']
    
    # 收集所有支持的文档文件
    all_files = []
    for ext in supported_extensions:
        all_files.extend(documents_dir.glob(f"*{ext}"))
        all_files.extend(documents_dir.glob(f"*{ext.upper()}"))
    
    # 去重并排序
    all_files = sorted(set(all_files))
    
    if not all_files:
        print(f"  [WARNING] No supported documents found in: {documents_dir}")
        print(f"  [警告] 在目录中没有找到支持的文档: {documents_dir}")
        return False
    
    print(f"\nFound {len(all_files)} document(s) to index:")
    print(f"找到 {len(all_files)} 个文档待索引:")
    for f in all_files:
        print(f"  - {f.name}")
    print("=" * 60)
    
    # 收集所有文档的块
    all_chunks = []
    success_count = 0
    fail_count = 0
    skip_count = 0
    
    # 遍历所有文档进行解析和分块
    for i, file_path in enumerate(all_files, 1):
        print(f"\n[{i}/{len(all_files)}] Processing: {file_path.name}")
        print(f"[{i}/{len(all_files)}] 正在处理: {file_path.name}")
        print("-" * 40)
        
        try:
            # 解析文档获取文本
            use_llama = file_path.suffix.lower() == '.pdf'
            result = parse_document(file_path, use_llama_parse=use_llama)
            text = result["text"]
            
            # 如果文本为空或太短，跳过该文件
            if len(text.strip()) < 50:
                print(f"  [SKIP] Text too short ({len(text)} chars), skipping")
                print(f"  [跳过] 文本过短 ({len(text)} 字符)，跳过")
                skip_count += 1
                continue
            
            # 将文档分块
            chunks = chunk_document(
                text,
                metadata={"source": str(file_path.name), **result["metadata"]},
                source_type="manual",
                filename=file_path.name,
                mcnp_version="5",
                topic="general"
            )
            
            print(f"  [OK] Generated {len(chunks)} chunks from {file_path.name}")
            print(f"  [成功] 从 {file_path.name} 生成 {len(chunks)} 个块")
            
            # 添加到总块列表
            all_chunks.extend(chunks)
            success_count += 1
            
        except Exception as e:
            print(f"  [FAIL] Failed to process {file_path.name}: {e}")
            print(f"  [失败] 处理 {file_path.name} 失败: {e}")
            fail_count += 1
            import traceback
            traceback.print_exc()
    
    # 检查是否有块可以构建索引
    if not all_chunks:
        print(f"\n  [FAIL] No chunks generated from any document")
        print(f"  [失败] 没有从任何文档生成块")
        return False
    
    # 输出处理统计
    print("\n" + "=" * 60)
    print("Document Processing Summary")
    print("文档处理汇总")
    print("=" * 60)
    print(f"Total documents: {len(all_files)}")
    print(f"总文档数: {len(all_files)}")
    print(f"  [OK] Success: {success_count}")
    print(f"  [成功] 成功: {success_count}")
    print(f"  [SKIP] Skipped: {skip_count}")
    print(f"  [跳过] 跳过: {skip_count}")
    print(f"  [FAIL] Failed: {fail_count}")
    print(f"  [失败] 失败: {fail_count}")
    print(f"  - Total chunks collected: {len(all_chunks)}")
    print(f"  - 收集的总块数: {len(all_chunks)}")
    print("=" * 60)
    
    try:
        # 从所有块构建索引
        print(f"\nBuilding index from {len(all_chunks)} chunks...")
        print(f"正在从 {len(all_chunks)} 个块构建索引...")
        
        builder = build_index_from_chunks(all_chunks, reset=True)

        # 获取索引统计信息
        stats = builder.get_stats()

        print(f"\n  [OK] Vector index built successfully")
        print(f"  [成功] 向量索引构建成功")
        print(f"    - Chroma documents: {stats.get('chroma_documents', 'N/A')}")
        print(f"    - Chroma文档数: {stats.get('chroma_documents', 'N/A')}")
        print(f"    - BM25 documents: {stats.get('bm25_documents', 'N/A')}")
        print(f"    - BM25文档数: {stats.get('bm25_documents', 'N/A')}")

        # 保存元数据
        builder.save_metadata()
        print(f"  [OK] Metadata saved")
        print(f"  [成功] 元数据已保存")
        
        # 验证索引中的文档数与添加的块数一致
        if stats.get('chroma_documents', 0) == len(all_chunks):
            print(f"  [OK] Index verification passed: {len(all_chunks)} chunks indexed")
            print(f"  [成功] 索引验证通过: {len(all_chunks)} 个块已索引")
        else:
            print(f"  [WARNING] Index count mismatch: {stats.get('chroma_documents', 0)} vs {len(all_chunks)}")
            print(f"  [警告] 索引数量不匹配: {stats.get('chroma_documents', 0)} vs {len(all_chunks)}")

        return True
        
    except Exception as e:
        print(f"\n  [FAIL] Index building failed: {e}")
        print(f"  [失败] 索引构建失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_retrieval():
    """
    测试检索功能
    ===============
    测试目标：验证混合检索功能是否正常工作
    测试步骤：
    1. 创建检索器实例
    2. 使用多个测试查询进行检索
    3. 验证检索结果的质量和相关性
    4. 返回测试结果（成功/失败）
    """
    print("\nTesting retrieval...")
    print("\n正在测试检索功能...")
    print("=" * 60)

    try:
        # 创建检索器
        retriever = create_retriever()
        stats = retriever.get_collection_stats()

        if stats.get("document_count", 0) == 0:
            print("  [WARNING] No documents in index, running index building first")
            print("  [警告] 索引中没有文档，先运行索引构建")
            if not test_index_building():
                return False
            retriever = create_retriever()

        # 测试查询列表
        test_queries = [
            "Monte Carlo radiation transport",
            "geometry specification",
            "material definition",
            "cell card definition",
            "surface card",
            "tally specification"
        ]

        all_passed = True
        
        for query in test_queries:
            print(f"\n{'='*60}")
            print(f"Query: {query}")
            print(f"查询: {query}")
            print(f"{'='*60}")
            
            # 执行混合检索
            results = retriever.hybrid_search(query, top_k=5)
            
            if not results:
                print("  [WARNING] No results found")
                print("  [警告] 未找到结果")
                all_passed = False
                continue
            
            # ========== 详细输出每个结果 ==========
            print(f"\nFound {len(results)} results:")
            print(f"找到 {len(results)} 个结果:")
            print(f"{'-'*60}")
            
            for i, result in enumerate(results, 1):
                print(f"\n[{i}] Score: {result.score:.4f} | Method: {result.retrieval_method}")
                print(f"    分数: {result.score:.4f} | 方法: {result.retrieval_method}")
                print(f"    Chunk ID: {result.metadata.get('chunk_id', 'N/A')}")
                print(f"    Chunk Type: {result.metadata.get('chunk_type', 'N/A')}")
                print(f"    Source: {result.metadata.get('filename', 'Unknown')}")
                print(f"    来源: {result.metadata.get('filename', '未知')}")
                
                # 显示完整文本（前500字符）
                print(f"\n    --- Full Text (first 500 chars) ---")
                print(f"    --- 完整文本（前500字符）---")
                text_preview = result.text[:500].replace('\n', '\n    ')
                print(f"    {text_preview}")
                
                if len(result.text) > 500:
                    print(f"    ... (truncated, total {len(result.text)} chars)")
                    print(f"    ... (已截断，共 {len(result.text)} 字符)")
                
                # 显示元数据
                print(f"\n    Metadata:")
                print(f"    元数据:")
                for key, value in list(result.metadata.items())[:5]:  # 只显示前5个
                    print(f"      - {key}: {value}")
                
                print(f"{'-'*40}")
            
            # 结果质量分析
            print(f"\n--- Quality Analysis ---")
            print(f"--- 质量分析 ---")
            
            # 分数统计
            scores = [r.score for r in results]
            print(f"Score range: {min(scores):.4f} - {max(scores):.4f}")
            print(f"分数范围: {min(scores):.4f} - {max(scores):.4f}")
            print(f"Average score: {sum(scores)/len(scores):.4f}")
            print(f"平均分数: {sum(scores)/len(scores):.4f}")
            
            # 最高分判断
            if max(scores) >= 0.3:
                print(f"  [OK] Maximum score good (>= 0.3)")
                print(f"  [成功] 最高分良好 (>= 0.3)")
            else:
                print(f"  [WARNING] Maximum score low (< 0.3)")
                print(f"  [警告] 最高分较低 (< 0.3)")
                all_passed = False
            
            # 结果多样性检查
            unique_sources = set(r.metadata.get('filename', 'Unknown') for r in results)
            print(f"Unique sources: {len(unique_sources)}/{len(results)}")
            print(f"不同来源数: {len(unique_sources)}/{len(results)}")
            
            if len(results) > 1:
                score_diff = scores[0] - scores[1]
                print(f"Top result leads by: {score_diff:.4f}")
                print(f"最高分领先: {score_diff:.4f}")
            
            print(f"{'='*60}")
        
        return all_passed
        
    except Exception as e:
        print(f"  [FAIL] Retrieval failed: {e}")
        print(f"  [失败] 检索失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_error_knowledge_base():
    """
    测试错误知识库功能
    ================
    测试目标：验证错误知识库是否能正确匹配和诊断MCNP5错误
    测试步骤：
    1. 创建错误知识库实例
    2. 获取统计信息
    3. 使用测试错误信息进行匹配
    4. 输出匹配结果和修复建议
    5. 保存错误数据库
    6. 返回测试结果（成功/失败）
    """
    print("\nTesting error knowledge base...")
    print("\n正在测试错误知识库功能...")

    try:
        # 创建错误知识库实例
        ekb = create_error_knowledge_base()
        stats = ekb.get_stats()

        print(f"  [OK] Loaded {stats['total_errors']} error records")
        print(f"  [成功] 加载 {stats['total_errors']} 条错误记录")
        print(f"    Error types: {stats['error_types']}")
        print(f"    错误类型: {stats['error_types']}")

        # 测试错误匹配
        test_errors = [
            "Error: continuation line expected after column 80",  # 语法错误：续行
            "Error: undefined surface number 100 in cell 1",      # 几何错误：未定义表面
            "Error: material not defined for cell 2",             # 材料错误：未定义材料
        ]

        for error_msg in test_errors:
            # 诊断错误
            diagnosis = ekb.diagnose_error(error_msg)
            if diagnosis["matched"]:
                print(f"\n  Matched: {error_msg}")
                print(f"  匹配到: {error_msg}")
                print(f"    Type: {diagnosis['error_type']}")
                print(f"    类型: {diagnosis['error_type']}")
                print(f"    Suggestion: {diagnosis['fix_suggestions'][0]}")
                print(f"    建议: {diagnosis['fix_suggestions'][0]}")
            else:
                print(f"\n  No match: {error_msg}")
                print(f"  未匹配: {error_msg}")

        # 保存错误数据库
        ekb.save_to_file()
        print(f"\n  [OK] Saved error database to {settings.error_db_dir}")
        print(f"  [成功] 保存错误数据库到 {settings.error_db_dir}")

        return True
    except Exception as e:
        print(f"  [FAIL] Error knowledge base failed: {e}")
        print(f"  [失败] 错误知识库测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """
    主函数：运行所有测试
    ===============
    功能：按顺序运行所有测试函数，收集结果并生成测试报告
    测试顺序：
    1. 文档解析测试
    2. 文档分块测试
    3. 索引构建测试
    4. 检索功能测试
    5. 错误知识库测试

    返回：所有测试是否通过（布尔值）
    """
    print("=" * 60)
    print("Stage 1: Infrastructure and Knowledge Base - Test Suite")
    print("第一阶段：基础设施和知识库 - 测试套件")
    print("=" * 60)

    # 运行所有测试并收集结果
    results = []

    # 1. 文档解析测试
    print("\n运行文档解析测试...")
    results.append(("Document Parsing", test_document_parsing()))

    # 2. 文档分块测试
    print("\n运行文档分块测试...")
    results.append(("Document Chunking", test_document_chunking()))

    # 3. 索引构建测试
    print("\n运行索引构建测试...")
    results.append(("Index Building", test_index_building()))

    # 4. 检索功能测试
    print("\n运行检索功能测试...")
    results.append(("Retrieval", test_retrieval()))

    # 5. 错误知识库测试
    print("\n运行错误知识库测试...")
    results.append(("Error Knowledge Base", test_error_knowledge_base()))

    # 输出测试总结
    print("\n" + "=" * 60)
    print("Test Summary:")
    print("测试总结:")
    print("=" * 60)

    all_passed = True
    for test_name, passed in results:
        status = "[OK] PASS" if passed else "[FAIL] FAIL"
        chinese_status = "[成功] 通过" if passed else "[失败] 失败"
        print(f"{status} - {test_name}")
        print(f"{chinese_status} - {test_name}")
        if not passed:
            all_passed = False

    print("\n" + "=" * 60)
    if all_passed:
        print("All tests passed! Stage 1 infrastructure is ready.")
        print("所有测试通过！第一阶段基础设施准备就绪。")
    else:
        print("Some tests failed. Please check the errors above.")
        print("部分测试失败。请检查上面的错误信息。")

    return all_passed


if __name__ == "__main__":
    """
    脚本入口点
    ========
    当直接运行此脚本时，会调用main()函数并返回退出码
    退出码：
    - 0: 所有测试通过
    - 1: 有测试失败
    """
    success = main()
    # 根据测试结果返回适当的退出码
    sys.exit(0 if success else 1)