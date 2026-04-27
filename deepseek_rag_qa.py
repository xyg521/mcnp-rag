#!/usr/bin/env python3
"""
DeepSeek + RAG interactive Q&A.

- Pre-set expert role prompt (nuclear detection / Monte Carlo / MCNP).
- Retrieve top-k context via HybridRetriever.
- Send question + context to DeepSeek (OpenAI-compatible) and print a grounded answer.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

from openai import OpenAI

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.retrieval.retriever import HybridRetriever, RetrievalResult  # noqa: E402
from src.utils.config import settings  # noqa: E402


DEFAULT_SYSTEM_PROMPT = """你是一位非常有经验的核技术探测领域专家，熟悉蒙特卡洛辐射输运模拟，精通 MCNP（尤其 MCNP5）的建模、输入文件编写、运行与调试。

回答要求：
1) 先给出直接结论/步骤，再解释原因与注意事项。
2) 如果问题涉及 MCNP 输入文件格式，请特别注意：行长度限制、续行符规则、卡片结构（cell/surface/material/source/physics/nps/tally 等）。
3) 只使用提供的“检索上下文”作为事实依据；如果上下文不足以确定，请明确说明缺失信息，并给出你需要用户补充的参数清单。
4) 尽量引用上下文中的来源（文件名/页码/chunk_id），用“【引用: ...】”标注在相关段落末尾。
5) 输出使用中文（除非用户问题强制要求英文）。"""


@dataclass(frozen=True)
class ContextItem:
    idx: int
    chunk_id: str
    filename: str
    pages: str
    text: str


def _safe_str(value: object, default: str = "N/A") -> str:
    if value is None:
        return default
    s = str(value).strip()
    return s if s else default


def _dedupe_results(results: Iterable[RetrievalResult]) -> List[RetrievalResult]:
    seen = set()
    deduped: List[RetrievalResult] = []
    for r in results:
        key = r.metadata.get("chunk_id") or r.text[:200]
        if key in seen:
            continue
        seen.add(key)
        deduped.append(r)
    return deduped


def build_context_items(
    results: List[RetrievalResult],
    max_items: int,
    max_chars_per_item: int = 900,
) -> List[ContextItem]:
    items: List[ContextItem] = []
    for i, r in enumerate(_dedupe_results(results)[:max_items], 1):
        meta = r.metadata or {}
        chunk_id = _safe_str(meta.get("chunk_id"), default=_safe_str(getattr(r, "chunk_id", ""), "N/A"))
        filename = _safe_str(meta.get("filename") or meta.get("source"), default="Unknown")
        pages = _safe_str(meta.get("pages"), default="N/A")
        text = (r.text or "").strip().replace("\r\n", "\n")
        if len(text) > max_chars_per_item:
            text = text[:max_chars_per_item].rstrip() + "..."

        items.append(
            ContextItem(
                idx=i,
                chunk_id=chunk_id,
                filename=filename,
                pages=pages,
                text=text,
            )
        )
    return items


def format_context_block(items: List[ContextItem]) -> str:
    if not items:
        return "(无检索上下文)"

    lines: List[str] = []
    lines.append("检索上下文（仅供参考，需结合问题判断相关性）：")
    for item in items:
        header = f"[{item.idx}] file={item.filename} pages={item.pages} chunk_id={item.chunk_id}"
        lines.append(header)
        lines.append(item.text)
        lines.append("")
    return "\n".join(lines).strip()


def ask_deepseek(
    client: OpenAI,
    system_prompt: str,
    question: str,
    context_block: str,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
) -> str:
    chosen_model = model or settings.llm_model
    chosen_temperature = settings.llm_temperature if temperature is None else temperature

    user_message = f"""用户问题：
{question}

{context_block}

请基于以上上下文回答。如果上下文不足，请说明不足之处，并提出你需要的补充信息。"""

    resp = client.chat.completions.create(
        model=chosen_model,
        temperature=chosen_temperature,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )

    return (resp.choices[0].message.content or "").strip()


def main() -> None:
    print("\n" + "=" * 70)
    print("DeepSeek + RAG Interactive Q&A")
    print("DeepSeek + RAG 交互式问答")
    print("=" * 70)

    retriever = HybridRetriever()
    stats = retriever.get_collection_stats()
    print(f"\n[INFO] Index stats: {stats}")

    # DeepSeek uses OpenAI-compatible API base.
    client = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.llm_api_base)

    system_prompt = DEFAULT_SYSTEM_PROMPT

    # Defaults (user can override interactively)
    top_k = 2
    context_items = 2

    print("\nEnter your questions (type 'quit' to exit).")
    print("输入问题开始问答（输入 quit 退出）。")
    print("Commands: /k <n> set retrieval top_k, /ctx <n> set context items passed to LLM.")

    while True:
        try:
            raw = input("\nQuestion> ").strip()
            if not raw:
                continue

            if raw.lower() in {"quit", "exit", "q"}:
                print("Bye.")
                return

            if raw.startswith("/k "):
                try:
                    top_k = max(1, int(raw.split(maxsplit=1)[1]))
                    print(f"[OK] retrieval top_k = {top_k}")
                except Exception:
                    print("[ERROR] usage: /k <n>")
                continue

            if raw.startswith("/ctx "):
                try:
                    context_items = max(1, int(raw.split(maxsplit=1)[1]))
                    print(f"[OK] context items = {context_items}")
                except Exception:
                    print("[ERROR] usage: /ctx <n>")
                continue

            question = raw
            results = retriever.hybrid_search(question, top_k=top_k)
            items = build_context_items(results, max_items=context_items)
            context_block = format_context_block(items)

            answer = ask_deepseek(
                client=client,
                system_prompt=system_prompt,
                question=question,
                context_block=context_block,
            )

            print("\n" + "-" * 70)
            print(answer)
            print("-" * 70)

            if items:
                print("\n[Sources]")
                for item in items:
                    print(f"- [{item.idx}] {item.filename} pages={item.pages} chunk_id={item.chunk_id}")

        except KeyboardInterrupt:
            print("\nInterrupted.")
            return
        except EOFError:
            # Non-interactive run (e.g., redirected stdin) should exit cleanly.
            return
        except Exception as e:
            print(f"\n[ERROR] {e}")


if __name__ == "__main__":
    main()

