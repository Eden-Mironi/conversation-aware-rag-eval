"""
Streamlit annotation review tool for Phase 2.

Shows one turn at a time with context chunks.
Lets Eden accept, edit or delete each turn.
Saves accepted turns to eval_data/conversations.jsonl.

Usage:
    streamlit run src/carag/review_tool.py
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).parent.parent.parent
DRAFT_PATH = REPO_ROOT / "eval_data" / "draft" / "conversations_draft.jsonl"
OUTPUT_PATH = REPO_ROOT / "eval_data" / "conversations.jsonl"
PROGRESS_PATH = REPO_ROOT / "eval_data" / ".review_progress.json"

st.set_page_config(page_title="Annotation Review", layout="wide")
st.title("Annotation Review Tool")
st.caption("Review drafted evaluation turns. Accept, edit, or delete each one.")


# ── Load data ─────────────────────────────────────────────────────────────────


@st.cache_data
def load_draft() -> list[dict]:
    if not DRAFT_PATH.exists():
        return []
    convs = []
    with open(DRAFT_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                convs.append(json.loads(line))
    return convs


def load_progress() -> dict:
    if PROGRESS_PATH.exists():
        with open(PROGRESS_PATH) as f:
            return json.load(f)
    return {"reviewed": {}, "accepted": []}


def save_progress(progress: dict) -> None:
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS_PATH, "w") as f:
        json.dump(progress, f, indent=2)


def save_accepted(accepted_turns: list[dict]) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Group back into conversations
    conv_map: dict[str, dict] = {}
    for turn in accepted_turns:
        cid = turn["conv_id"]
        if cid not in conv_map:
            conv_map[cid] = {"conv_id": cid, "turns": []}
        conv_map[cid]["turns"].append(turn)
    with open(OUTPUT_PATH, "w") as f:
        for conv in conv_map.values():
            f.write(json.dumps(conv) + "\n")


# ── Flatten turns ─────────────────────────────────────────────────────────────


def get_all_follow_up_turns(convs: list[dict]) -> list[dict]:
    turns = []
    for conv in convs:
        for turn in conv.get("turns", []):
            if turn.get("type") == "follow_up":
                turns.append({**turn, "conv_id": conv["conv_id"]})
    return turns


# ── Main UI ───────────────────────────────────────────────────────────────────

convs = load_draft()
if not convs:
    st.error(f"No draft found at {DRAFT_PATH}. Run `python -m carag.draft_eval` first.")
    st.stop()

all_turns = get_all_follow_up_turns(convs)
progress = load_progress()
reviewed = progress.get("reviewed", {})
accepted_turns = progress.get("accepted", [])


# Find next unreviewed turn
def turn_key(t):
    return f"{t['conv_id']}_{t['turn_index']}"


unreviewed = [t for t in all_turns if turn_key(t) not in reviewed]

# Stats
st.sidebar.header("Progress")
st.sidebar.metric("Total follow-up turns", len(all_turns))
st.sidebar.metric("Reviewed", len(reviewed))
st.sidebar.metric("Accepted", len(accepted_turns))
st.sidebar.metric("Remaining", len(unreviewed))
st.sidebar.progress(len(reviewed) / max(len(all_turns), 1))

if len(accepted_turns) >= 150:
    st.sidebar.success("Target reached: ≥150 verified turns!")

if not unreviewed:
    st.success(f"All {len(all_turns)} turns reviewed. {len(accepted_turns)} accepted.")
    if st.button("Export conversations.jsonl"):
        save_accepted(accepted_turns)
        st.success(f"Saved {len(accepted_turns)} turns to {OUTPUT_PATH}")
    st.stop()

# Show current turn
current = unreviewed[0]
key = turn_key(current)

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader(f"Conversation `{current['conv_id']}` — Turn {current['turn_index']}")

    if current.get("history"):
        with st.expander("Conversation history", expanded=True):
            for msg in current["history"]:
                role = "👤 User" if msg["role"] == "human" else "🤖 Assistant"
                st.markdown(f"**{role}:** {msg['content']}")

    st.markdown("---")

    # Editable fields
    question = st.text_area("Follow-up question", value=current.get("question", ""), height=80)
    gold_rewrite = st.text_area(
        "Gold standalone rewrite", value=current.get("gold_rewrite", ""), height=80
    )
    reference = st.text_area(
        "Reference answer", value=current.get("reference_answer", ""), height=100
    )
    gold_ids_raw = st.text_input(
        "Gold chunk IDs (comma-separated)", value=", ".join(current.get("gold_chunk_ids", []))
    )

with col2:
    st.subheader("Supporting chunks")
    for chunk_id in current.get("gold_chunk_ids", []):
        st.markdown(f"**Chunk:** `{chunk_id}`")
        # Try to load chunk text from delta export if available
        st.markdown("*(chunk text available after Delta export)*")

# Action buttons
st.markdown("---")
col_a, col_e, col_d, col_s = st.columns(4)

with col_a:
    if st.button("✓ Accept", type="primary", use_container_width=True):
        accepted_turn = {
            **current,
            "question": question,
            "gold_rewrite": gold_rewrite,
            "reference_answer": reference,
            "gold_chunk_ids": [x.strip() for x in gold_ids_raw.split(",") if x.strip()],
        }
        accepted_turns.append(accepted_turn)
        reviewed[key] = "accepted"
        save_progress({"reviewed": reviewed, "accepted": accepted_turns})
        st.rerun()

with col_e:
    if st.button("✎ Save edits & accept", use_container_width=True):
        accepted_turn = {
            **current,
            "question": question,
            "gold_rewrite": gold_rewrite,
            "reference_answer": reference,
            "gold_chunk_ids": [x.strip() for x in gold_ids_raw.split(",") if x.strip()],
        }
        accepted_turns.append(accepted_turn)
        reviewed[key] = "edited"
        save_progress({"reviewed": reviewed, "accepted": accepted_turns})
        st.rerun()

with col_d:
    if st.button("✗ Delete", use_container_width=True):
        reviewed[key] = "deleted"
        save_progress({"reviewed": reviewed, "accepted": accepted_turns})
        st.rerun()

with col_s:
    if st.button("Export now", use_container_width=True):
        save_accepted(accepted_turns)
        st.success(f"Exported {len(accepted_turns)} turns to {OUTPUT_PATH}")
