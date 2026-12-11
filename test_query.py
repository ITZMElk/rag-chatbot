"""Smoke-test script for retrieval and generation.

This script uses a hardcoded question, runs the retriever, passes the retrieved
chunks to the generator, and prints the final answer plus the sources used.

Usage:
    python test_query.py
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from config import COLLECTION_NAME
from generator import generate_answer, generate_suggested_questions
from ingest import get_indexed_documents
from retriever import retrieve_context


class SuggestedQuestionsTests(unittest.TestCase):
    def test_questions_are_generated_from_first_three_chunks(self) -> None:
        model = Mock()
        model.generate_content.return_value = SimpleNamespace(
            text=(
                "1. What is the central finding?\n"
                "2. Which evidence supports it?\n"
                "3. What limitation is discussed?"
            )
        )
        chunks = [
            {"page": index, "content": f"excerpt {index}"}
            for index in range(1, 5)
        ]

        with patch("generator.get_gemini_model", return_value=model):
            questions = generate_suggested_questions(chunks)

        self.assertEqual(len(questions), 3)
        prompt = model.generate_content.call_args.args[0]
        self.assertIn("excerpt 1", prompt)
        self.assertIn("excerpt 3", prompt)
        self.assertNotIn("excerpt 4", prompt)


def main() -> None:
    # Replace this with a question that is relevant to your uploaded resume/PDF.
    question = "What experience does the candidate have in machine learning and software engineering?"

    print(f"Query: {question}\n")
    results = retrieve_context(
        question,
        collection_name=COLLECTION_NAME,
        source_filter=get_indexed_documents(COLLECTION_NAME),
    )

    if not results:
        print("No relevant chunks were retrieved.")
        return

    print(f"Retrieved {len(results)} chunk(s):")
    for index, chunk in enumerate(results, start=1):
        print(f"\n{index}. similarity={chunk['similarity']}")
        print(f"   source={chunk['source']}")
        print(f"   page={chunk['page']}")
        print(f"   chunk_index={chunk['chunk_index']}")
        print(f"   content={chunk['content'][:500]}{'...' if len(chunk['content']) > 500 else ''}")

    print("\nGenerating answer with Gemini...\n")
    response = generate_answer(question, results)
    print("Final answer:")
    print(response["answer"])

    print("\nSources used:")
    for index, source in enumerate(response.get("sources", []), start=1):
        print(
            f"{index}. source={source['source']} | page={source['page']} | similarity={source['similarity']}"
        )


if __name__ == "__main__":
    main()
