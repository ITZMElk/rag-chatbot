"""Answer generation layer for the RAG chatbot.

The generator does not rely on the model's general knowledge alone. Instead,
it is given only the retrieved chunks from the vector database, which makes the
response more grounded and easier to explain to a learner.
"""

from __future__ import annotations

import re
from typing import Sequence

from resources import get_gemini_model


def build_prompt(query: str, context_chunks: Sequence[dict[str, object]]) -> str:
    """Create a grounded prompt that includes the retrieved chunks as context."""
    context_block = []
    for index, chunk in enumerate(context_chunks, start=1):
        context_block.append(
            f"Source {index}: {chunk['source']} (page {chunk['page']})\n{chunk['content']}"
        )

    context_text = "\n\n".join(context_block)
    return (
        "You are a grounded assistant. Answer only using the provided context. "
        "If the answer is not present in the context, say that you do not have enough "
        "information and do not make anything up.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )


def generate_answer(query: str, context_chunks: Sequence[dict[str, object]]) -> dict[str, object]:
    """Call Gemini with the retrieved context and return the answer plus sources."""
    if not context_chunks:
        return {
            "answer": "I do not have enough relevant context to answer that question confidently.",
            "sources": [],
            "grounded": False,
        }

    try:
        model = get_gemini_model()
        prompt = build_prompt(query, context_chunks)
        response = model.generate_content(
            prompt,
            generation_config={"temperature": 0.2, "max_output_tokens": 700},
        )
        answer_text = getattr(response, "text", None) or "I could not generate an answer."
        return {
            "answer": answer_text,
            "sources": list(context_chunks),
            "grounded": True,
        }
    except Exception as exc:  # pragma: no cover - defensive UI handling
        raise RuntimeError(f"Gemini request failed: {exc}") from exc


def generate_suggested_questions(
    context_chunks: Sequence[dict[str, object]],
) -> list[str]:
    """Generate three questions grounded in the supplied document chunks."""
    if not context_chunks:
        raise ValueError("At least one document chunk is required.")

    context_block = "\n\n".join(
        f"Page {chunk['page']}:\n{chunk['content']}"
        for chunk in context_chunks[:3]
    )
    prompt = (
        "Write exactly three useful questions that can be answered from the "
        "document excerpts below. Return one question per line, each ending in "
        "a question mark. Do not include headings, numbering, answers, or "
        "questions that require information outside the excerpts.\n\n"
        f"Document excerpts:\n{context_block}"
    )

    try:
        response = get_gemini_model().generate_content(
            prompt,
            generation_config={"temperature": 0.4, "max_output_tokens": 180},
        )
        response_text = getattr(response, "text", None)
        if not response_text:
            raise ValueError("Gemini returned no suggested questions.")

        questions = []
        for line in response_text.splitlines():
            question = re.sub(r"^\s*(?:\d+[.)]\s*|[-*]\s*)", "", line).strip()
            question = question.strip('"')
            if question.endswith("?") and question not in questions:
                questions.append(question)
        if len(questions) < 3:
            raise ValueError("Gemini did not return three question lines.")
        return questions[:3]
    except Exception as exc:
        raise RuntimeError(f"Suggested-question generation failed: {exc}") from exc
