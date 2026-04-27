#!/usr/bin/env python
"""
检索调试脚本 - 用于详细查看和分析检索结果
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from retrieval import create_retriever
from utils import settings
import json
from datetime import datetime


def save_results_to_file(query, results, output_file=None):
    """保存检索结果到文件"""
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"retrieval_results_{query.replace(' ', '_')[:30]}_{timestamp}.json"
    
    data = {
        "query": query,
        "timestamp": datetime.now().isoformat(),
        "total_results": len(results),
        "results": []
    }
    
    for r in results:
        result_data = {
            "score": r.score,
            "method": r.retrieval_method,
            "text": r.text,
            "metadata": r.metadata
        }
        # 添加可能存在的属性
        if hasattr(r, 'chunk_id'):
            result_data["chunk_id"] = r.chunk_id
        if hasattr(r, 'chunk_type'):
            result_data["chunk_type"] = r.chunk_type
        if hasattr(r, 'parent_id'):
            result_data["parent_id"] = r.parent_id
            
        data["results"].append(result_data)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    print(f"Results saved to: {output_file}")
    return output_file


def display_result_detail(result, index):
    """显示单个结果的详细信息"""
    print(f"\n[{index}] Score: {result.score:.4f} | Method: {result.retrieval_method}")
    print(f"    分数: {result.score:.4f} | 方法: {result.retrieval_method}")
    
    # 显示文件名
    filename = result.metadata.get('filename', result.metadata.get('source', 'Unknown'))
    print(f"    File: {filename}")
    print(f"    文件: {filename}")
    
    # 显示元数据（排除过长的内容）
    print(f"\n    Metadata:")
    print(f"    元数据:")
    for key, value in result.metadata.items():
        if key not in ['text', 'content']:  # 跳过文本内容
            value_str = str(value)[:100] if len(str(value)) > 100 else str(value)
            print(f"      - {key}: {value_str}")
    
    # 显示文本预览
    print(f"\n    Text Preview (first 500 chars):")
    print(f"    文本预览（前500字符）:")
    print(f"    {'-'*40}")
    text_preview = result.text[:500].replace('\n', '\n    ')
    print(f"    {text_preview}")
    
    if len(result.text) > 500:
        print(f"    ... (truncated, total {len(result.text)} chars)")
        print(f"    ... (已截断，共 {len(result.text)} 字符)")
    
    print(f"    {'-'*40}")


def analyze_results(query, results):
    """分析检索结果质量"""
    if not results:
        print("\n  [WARNING] No results found")
        print("  [警告] 未找到结果")
        return False
    
    print(f"\n--- Quality Analysis ---")
    print(f"--- 质量分析 ---")
    
    # 分数统计
    scores = [r.score for r in results]
    print(f"Score range: {min(scores):.4f} - {max(scores):.4f}")
    print(f"分数范围: {min(scores):.4f} - {max(scores):.4f}")
    print(f"Average score: {sum(scores)/len(scores):.4f}")
    print(f"平均分数: {sum(scores)/len(scores):.4f}")
    
    # 方法统计
    methods = {}
    for r in results:
        methods[r.retrieval_method] = methods.get(r.retrieval_method, 0) + 1
    print(f"Retrieval methods: {methods}")
    print(f"检索方法分布: {methods}")
    
    # 来源文件统计
    sources = {}
    for r in results:
        source = r.metadata.get('filename', r.metadata.get('source', 'Unknown'))
        sources[source] = sources.get(source, 0) + 1
    print(f"Unique sources: {len(sources)}/{len(results)}")
    print(f"不同来源文件数: {len(sources)}/{len(results)}")
    
    # 最高分判断
    if max(scores) >= 0.3:
        print(f"\n  [OK] Maximum score good (>= 0.3)")
        print(f"  [成功] 最高分良好 (>= 0.3)")
        quality = "good"
    elif max(scores) >= 0.2:
        print(f"\n  [WARNING] Maximum score moderate (0.2-0.3)")
        print(f"  [警告] 最高分中等 (0.2-0.3)")
        quality = "moderate"
    else:
        print(f"\n  [WARNING] Maximum score low (< 0.2)")
        print(f"  [警告] 最高分较低 (< 0.2)")
        quality = "poor"
    
    # 分数差距
    if len(results) > 1:
        score_diff = scores[0] - scores[1]
        print(f"Top result leads by: {score_diff:.4f}")
        print(f"最高分领先: {score_diff:.4f}")
    
    return quality == "good"


def interactive_search():
    """交互式检索测试"""
    print("=" * 60)
    print("Interactive Retrieval Debugger")
    print("交互式检索调试器")
    print("=" * 60)
    
    # 创建检索器
    print("\nInitializing retriever...")
    print("正在初始化检索器...")
    retriever = create_retriever()
    stats = retriever.get_collection_stats()
    
    print(f"\n{'='*40}")
    print(f"Index Statistics:")
    print(f"索引统计:")
    print(f"  - Collection: {stats.get('collection_name', 'N/A')}")
    print(f"  - Documents: {stats.get('document_count', 0)}")
    print(f"  - BM25 documents: {stats.get('bm25_document_count', 0)}")
    print(f"{'='*40}")
    
    if stats.get('document_count', 0) == 0:
        print("\n[ERROR] No documents in index! Please run test_stage1.py first.")
        print("[错误] 索引中没有文档！请先运行 test_stage1.py。")
        return
    
    while True:
        print("\n" + "-" * 60)
        query = input("Enter your query (or 'quit' to exit): ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("\nExiting...")
            break
        
        if not query:
            continue
        
        print(f"\n{'='*60}")
        print(f"Searching for: '{query}'")
        print(f"正在搜索: '{query}'")
        print(f"{'='*60}")
        
        # 执行检索
        results = retriever.hybrid_search(query, top_k=10)
        
        if not results:
            print("\n  [WARNING] No results found.")
            print("  [警告] 未找到结果。")
            continue
        
        print(f"\nFound {len(results)} results:")
        print(f"找到 {len(results)} 个结果:")
        print("-" * 60)
        
        # 显示每个结果的简要信息
        for i, result in enumerate(results, 1):
            filename = result.metadata.get('filename', result.metadata.get('source', 'Unknown'))
            print(f"\n[{i}] Score: {result.score:.4f} | Method: {result.retrieval_method}")
            print(f"    File: {filename}")
            print(f"    Preview: {result.text[:100].replace(chr(10), ' ')}...")
        
        # 询问是否查看详细信息
        print("\n" + "-" * 60)
        detail_choice = input("View detailed results? (y/n/s to save): ").strip().lower()
        
        if detail_choice == 'y':
            for i, result in enumerate(results, 1):
                display_result_detail(result, i)
        
        elif detail_choice == 's':
            output_file = save_results_to_file(query, results)
            print(f"\nResults saved to: {output_file}")
        
        # 分析结果质量
        analyze_results(query, results)
        
        # 询问是否保存
        if detail_choice != 's':
            save_choice = input("\nSave results to file? (y/n): ").strip().lower()
            if save_choice == 'y':
                save_results_to_file(query, results)


def batch_search(queries):
    """批量检索测试"""
    print("=" * 60)
    print("Batch Retrieval Test")
    print("批量检索测试")
    print("=" * 60)
    
    retriever = create_retriever()
    stats = retriever.get_collection_stats()
    print(f"Index stats: {stats}")
    
    all_results = {}
    
    for query in queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"查询: {query}")
        print(f"{'='*60}")
        
        results = retriever.hybrid_search(query, top_k=5)
        all_results[query] = results
        
        if results:
            print(f"Found {len(results)} results:")
            for i, r in enumerate(results, 1):
                filename = r.metadata.get('filename', r.metadata.get('source', 'Unknown'))
                print(f"  {i}. Score={r.score:.4f} | {filename[:50]}")
                print(f"     Preview: {r.text[:100].replace(chr(10), ' ')}...")
            
            analyze_results(query, results)
        else:
            print("No results found.")
    
    # 保存所有结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"batch_retrieval_results_{timestamp}.json"
    
    all_data = {
        "timestamp": datetime.now().isoformat(),
        "queries": queries,
        "results": {}
    }
    
    for query, results in all_results.items():
        all_data["results"][query] = []
        for r in results:
            all_data["results"][query].append({
                "score": r.score,
                "method": r.retrieval_method,
                "text": r.text,
                "metadata": r.metadata
            })
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print(f"All results saved to: {output_file}")
    print(f"所有结果已保存到: {output_file}")


def single_query(query):
    """单次查询模式"""
    print("=" * 60)
    print(f"Query: {query}")
    print(f"查询: {query}")
    print("=" * 60)
    
    retriever = create_retriever()
    results = retriever.hybrid_search(query, top_k=10)
    
    if not results:
        print("No results found.")
        return
    
    print(f"\nFound {len(results)} results:")
    print("-" * 40)
    
    for i, r in enumerate(results, 1):
        filename = r.metadata.get('filename', r.metadata.get('source', 'Unknown'))
        print(f"\n[{i}] Score: {r.score:.4f} | Method: {r.retrieval_method}")
        print(f"    File: {filename}")
        print(f"    Text: {r.text[:300].replace(chr(10), ' ')}...")
    
    # 分析质量
    analyze_results(query, results)
    
    # 保存结果
    save_choice = input("\nSave results to file? (y/n): ").strip().lower()
    if save_choice == 'y':
        save_results_to_file(query, results)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # 命令行模式：直接查询
        query = " ".join(sys.argv[1:])
        single_query(query)
    else:
        # 交互式模式
        interactive_search()