"""
Phase 2: Draft ~60 multi-turn evaluation conversations from the corpus.

Usage:
    python -m carag.draft_eval --n-conversations 60 --output eval_data/draft/conversations_draft.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from tqdm import tqdm

REPO_ROOT = Path(__file__).parent.parent.parent

try:
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass

from carag.config import get_eval_config, get_settings
from carag.data import build_faiss_index, load_silver_table
from carag.llm import get_chat_llm

DRAFT_SYSTEM = """You are an expert at creating evaluation datasets for retrieval-augmented generation (RAG) systems.

Your task: given a passage about web accessibility standards, generate a realistic multi-turn conversation where:
1. Turn 1 (opening): a clear, self-contained question answered by the passage
2. Turns 2-4 (follow-ups): questions that DEPEND on earlier context
   - Use pronouns: "it", "that", "they", "this"
   - Use ellipsis: "What about mobile?", "Does that apply to images?"
   - Topic shifts within accessibility: "What about keyboard navigation for that?"
   - Each follow-up MUST be ambiguous without the history

For each follow-up, provide:
- question: the natural follow-up (must need the context to understand)
- gold_rewrite: the question rewritten as a self-contained question
- reference_answer: a short factual answer (1-2 sentences, cite WCAG criteria if relevant)
- gold_chunk_ids: list of chunk_ids from the passage that support the answer

Output as valid JSON only. Use this exact schema:
{
  "conv_id": "conv_<N>",
  "topic": "brief topic description",
  "turns": [
    {
      "turn_index": 0,
      "type": "opening",
      "question": "...",
      "reference_answer": "...",
      "gold_chunk_ids": ["chunk_id_1", ...]
    },
    {
      "turn_index": 1,
      "type": "follow_up",
      "question": "...",
      "gold_rewrite": "...",
      "reference_answer": "...",
      "gold_chunk_ids": ["chunk_id_1", ...],
      "history": [
        {"role": "human", "content": "<opening question>"},
        {"role": "assistant", "content": "<reference answer to opening>"}
      ]
    }
  ]
}"""


def draft_conversation(chunks: list[dict], conv_index: int, llm, n_turns: int = 3) -> dict | None:
    """Draft one multi-turn conversation from a random set of related chunks."""
    # Sample a seed chunk and use nearby chunks as context
    seed = random.choice(chunks)
    chunk_ids = [seed["chunk_id"]]
    passages = [f"[{seed['chunk_id']}] {seed['section_title']}\n{seed['text']}"]

    prompt = f"""Create a {n_turns}-turn conversation about this accessibility topic.
Use these passage(s):

{chr(10).join(passages)}

Available chunk_ids for gold_chunk_ids: {json.dumps(chunk_ids)}

Conversation number: conv_{conv_index:04d}

Output only the JSON object, no markdown, no explanation."""

    messages = [
        SystemMessage(content=DRAFT_SYSTEM),
        HumanMessage(content=prompt),
    ]

    try:
        result = llm.invoke(messages)
        text = result.content.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        conv = json.loads(text.strip())
        conv["conv_id"] = f"conv_{conv_index:04d}"
        return conv
    except Exception as e:
        print(f"  [warn] Failed to draft conv {conv_index}: {e}")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-conversations", type=int, default=60)
    parser.add_argument(
        "--output", type=Path,
        default=REPO_ROOT / "eval_data" / "draft" / "conversations_draft.jsonl"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    rows, _ = load_silver_table()
    # Filter to chunks with enough text
    rows = [r for r in rows if len(r.get("text", "")) > 200]
    print(f"[draft] {len(rows)} usable chunks available")

    llm = get_chat_llm(temperature=0)

    conversations = []
    failed = 0
    with tqdm(total=args.n_conversations, desc="Drafting conversations") as pbar:
        for i in range(args.n_conversations):
            conv = draft_conversation(rows, i, llm)
            if conv is not None:
                conversations.append(conv)
            else:
                failed += 1
            time.sleep(0.1)
            pbar.update(1)

    # Write output
    with open(args.output, "w") as f:
        for conv in conversations:
            f.write(json.dumps(conv) + "\n")

    n_turns = sum(
        len([t for t in c.get("turns", []) if t.get("type") == "follow_up"])
        for c in conversations
    )
    print(f"\n[draft] Drafted {len(conversations)} conversations, {n_turns} follow-up turns")
    print(f"[draft] Failures: {failed}")
    print(f"[draft] Output: {args.output}")
    print(f"\nNext step: run the annotation review tool:")
    print(f"  streamlit run src/carag/review_tool.py")


if __name__ == "__main__":
    main()
