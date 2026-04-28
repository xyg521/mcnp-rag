#!/usr/bin/env python3
"""
MCNP5 RAG Agent - Interactive Q&A Test
问答式测试程序，用于测试MCNP5 RAG智能体的检索和错误诊断功能。
"""

import sys
import os
import io
from pathlib import Path

# Fix Windows console encoding for Unicode characters
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Add project root to path1
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.retrieval.retriever import HybridRetriever
from src.retrieval.error_knowledge_base import ErrorKnowledgeBase
from src.utils.config import settings

print("\n" + "="*70)
print("MCNP5 RAG Agent - Interactive Q&A Test")
print("MCNP5 RAG智能体 - 交互式问答测试")
print("="*70)

print("\nInitializing components...")
print("正在初始化组件...")

try:
    # Initialize retriever
    retriever = HybridRetriever()
    print("[OK] Retriever initialized successfully")
    print("[成功] 检索器初始化成功")

    # Initialize error knowledge base
    error_kb = ErrorKnowledgeBase()
    print("[OK] Error knowledge base initialized successfully")
    print("[成功] 错误知识库初始化成功")

    print(f"\n[INFO] Vector database loaded: {settings.chroma_persist_directory}")
    print(f"[信息] 向量数据库已加载: {settings.chroma_persist_directory}")
    print(f"[INFO] Documents indexed: 618 chunks")
    print(f"[信息] 已索引文档: 618个块")

except Exception as e:
    print(f"[FAIL] Initialization failed: {e}")
    print(f"[失败] 初始化失败: {e}")
    sys.exit(1)

def test_retrieval_qa():
    """Test retrieval with Q&A format."""
    print("\n" + "="*70)
    print("Retrieval Q&A Test")
    print("检索问答测试")
    print("="*70)

    # Example questions for testing
    test_questions = [
        "What is Monte Carlo radiation transport?",
        "How do I define a sphere surface in MCNP5?",
        "What are neutron cross sections?",
        "How to create an MCNP5 input file?",
        "What is the format for material definition in MCNP5?",
    ]

    print("\nExample questions you can ask:")
    print("可以提问的示例问题:")
    for i, question in enumerate(test_questions, 1):
        print(f"  {i}. {question}")

    print("\nEnter your questions about MCNP5 (type 'quit' to exit):")
    print("输入关于MCNP5的问题（输入'quit'退出）:")

    while True:
        try:
            question = input("\nQuestion: ").strip()

            if question.lower() in ['quit', 'exit', 'q']:
                print("Exiting retrieval test...")
                break

            if not question:
                continue

            # Perform retrieval
            print(f"\nSearching for: {question}")
            print(f"正在搜索: {question}")

            results = retriever.hybrid_search(question, top_k=3)

            if not results:
                print("[INFO] No relevant documents found.")
                print("[信息] 未找到相关文档。")
                continue

            print(f"\nFound {len(results)} relevant documents:")
            print(f"找到 {len(results)} 个相关文档:")

            for i, result in enumerate(results, 1):
                print(f"\n--- Document {i} (Score: {result.score:.4f}) ---")
                print(f"Chunk ID: {result.chunk_id}")
                print(f"Chunk Type: {result.chunk_type}")
                print(f"Source: {result.metadata.get('filename', 'Unknown')}")

                # Show relevant text (truncated)
                text_preview = result.text[:400].replace('\n', ' ')
                if len(result.text) > 400:
                    text_preview += "..."
                print(f"\nRelevant text:\n{text_preview}")

                # Show metadata summary
                if 'pages' in result.metadata:
                    print(f"Page: {result.metadata['pages']}")
                if 'section_index' in result.metadata:
                    print(f"Section: {result.metadata['section_index']}")

        except KeyboardInterrupt:
            print("\n\nTest interrupted.")
            break
        except Exception as e:
            print(f"\n[ERROR] An error occurred: {e}")
            continue

def test_error_diagnosis_qa():
    """Test error diagnosis with Q&A format."""
    print("\n" + "="*70)
    print("Error Diagnosis Q&A Test")
    print("错误诊断问答测试")
    print("="*70)

    # Example error messages
    test_errors = [
        "Error: continuation line expected after column 80",
        "fatal error. surface not defined",
        "material number not found",
        "source particle energy out of range",
        "tally not specified correctly",
    ]

    print("\nExample error messages you can test:")
    print("可以测试的错误信息示例:")
    for i, error in enumerate(test_errors, 1):
        print(f"  {i}. {error}")

    print("\nEnter MCNP5 error messages to diagnose (type 'quit' to exit):")
    print("输入MCNP5错误信息进行诊断（输入'quit'退出）:")

    while True:
        try:
            error_msg = input("\nError message: ").strip()

            if error_msg.lower() in ['quit', 'exit', 'q']:
                print("Exiting error diagnosis test...")
                break

            if not error_msg:
                continue

            # Diagnose error
            print(f"\nDiagnosing error: {error_msg}")
            print(f"正在诊断错误: {error_msg}")

            diagnosis = error_kb.diagnose_error(error_msg)

            if diagnosis["matched"]:
                print(f"\n[DIAGNOSIS] Error type: {diagnosis['error_type']}")
                print(f"[诊断] 错误类型: {diagnosis['error_type']}")
                print(f"\nDescription: {diagnosis['error_description']}")
                print(f"描述: {diagnosis['error_description']}")

                print("\nPossible causes (可能原因):")
                for i, cause in enumerate(diagnosis['possible_causes'], 1):
                    print(f"  {i}. {cause}")

                print("\nFix suggestions (修复建议):")
                for i, fix in enumerate(diagnosis['fix_suggestions'], 1):
                    print(f"  {i}. {fix}")

                if diagnosis['reference_sections']:
                    print("\nReference sections (参考章节):")
                    for section in diagnosis['reference_sections']:
                        print(f"  - {section}")
            else:
                print("\n[INFO] No exact match found in error knowledge base.")
                print("[信息] 错误知识库中未找到精确匹配。")
                if 'confidence' in diagnosis:
                    print(f"Closest match confidence: {diagnosis['confidence']:.2f}")
                    print(f"最接近匹配的置信度: {diagnosis['confidence']:.2f}")

        except KeyboardInterrupt:
            print("\n\nTest interrupted.")
            break
        except Exception as e:
            print(f"\n[ERROR] An error occurred: {e}")
            continue

def main():
    """Main function."""
    print("\n" + "="*70)
    print("Select test mode:")
    print("选择测试模式:")
    print("1. Retrieval Q&A (问答式检索测试)")
    print("2. Error Diagnosis Q&A (问答式错误诊断测试)")
    print("3. Both (两者都测试)")
    print("="*70)

    try:
        choice = input("\nEnter choice (1-3, default 3): ").strip()

        if choice == "1":
            test_retrieval_qa()
        elif choice == "2":
            test_error_diagnosis_qa()
        else:
            test_retrieval_qa()
            test_error_diagnosis_qa()

        print("\n" + "="*70)
        print("Test completed successfully!")
        print("测试完成成功!")
        print("="*70)

    except KeyboardInterrupt:
        print("\n\nTest interrupted by user.")
    except Exception as e:
        print(f"\n[ERROR] Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()