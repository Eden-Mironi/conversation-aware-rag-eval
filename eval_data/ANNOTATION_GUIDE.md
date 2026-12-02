# Annotation Guide — Evaluation Conversations

This guide explains how to review and verify the drafted evaluation conversations.
Only turns you mark as **accepted** will be used in `conversations.jsonl`.

---

## What you're reviewing

Each item in the review tool shows you:
1. **The conversation history** — previous turns in the conversation
2. **The follow-up question** — what a user might actually say
3. **The gold standalone rewrite** — how the question should be rewritten to be self-contained
4. **The reference answer** — the correct, short answer
5. **The supporting chunks** — the passages from WCAG/WAI-ARIA that support the reference answer

---

## Acceptance criteria

Accept a turn if **all three** of these are true:

### 1. The follow-up genuinely needs the history
The question must be ambiguous or incomplete without the history. Good examples:
- "What about mobile?" (needs earlier context to know what "it" refers to)
- "Does that apply to images too?" (needs earlier topic to know what "that" means)
- "How strict is that requirement?" (needs earlier topic)

Reject if the question could stand alone word-for-word.

### 2. The reference answer is correct and supported
The reference answer must be:
- Directly supported by the listed chunks (you can read the chunk text in the tool)
- Short and factual (1–3 sentences, specific claims only)
- Not contradicted by the chunks

Reject or edit if the answer cites something not in the chunks, or is vague ("it depends").

### 3. The gold rewrite is self-contained
The rewritten question must make sense without reading the history. It should include:
- The specific topic from the history
- The specific aspect being asked about

Reject or edit if the rewrite is still ambiguous.

---

## What to do with each turn

| Action | When to use |
|--------|-------------|
| **Accept** | All three criteria are met |
| **Edit** | One field is fixable (e.g., rewrite is bad but the answer is fine) |
| **Delete** | The turn is not salvageable (question doesn't need history, or no supporting chunks) |

---

## Tips for writing good reference answers

- Write as a short, checkable claim: "WCAG 2.1 Success Criterion 1.4.4 requires text to be resizable up to 200% without loss of content."
- Avoid hedging ("it might be", "generally speaking")
- Cite the standard (WCAG SC number, WAI-ARIA pattern name) when known
- Aim for 1–2 sentences

---

## Goal

Keep at least **150 verified follow-up turns** across the conversations.
Aim for variety: different WCAG success criteria, different levels (A, AA, AAA), different topics.
