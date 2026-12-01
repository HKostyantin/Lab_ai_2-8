"""Локальні тести без мережі. Gemini і Chroma тут імітуються; це не live API-тести."""

import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core


class FakeCollection:
    def __init__(self):
        self.rows = {}
        self.name = core.COLLECTION

    def add(self, *, ids, documents, metadatas, embeddings):
        for chunk_id, text, metadata, vector in zip(ids, documents, metadatas, embeddings):
            self.rows[chunk_id] = (text, metadata, vector)

    def count(self):
        return len(self.rows)

    def get(self, *, limit, include):
        items = list(self.rows.items())[:limit]
        return {
            "ids": [item[0] for item in items],
            "documents": [item[1][0] for item in items],
            "metadatas": [item[1][1] for item in items],
            "embeddings": [item[1][2] for item in items],
        }

    def query(self, *, query_embeddings, n_results, include):
        query_vector = query_embeddings[0]
        result = []
        for chunk_id, (text, meta, vector) in self.rows.items():
            product = sum(a * b for a, b in zip(query_vector, vector))
            a = math.sqrt(sum(x * x for x in query_vector))
            b = math.sqrt(sum(x * x for x in vector))
            similarity = product / (a * b) if a and b else 0.0
            result.append((1 - similarity, chunk_id, text, meta))
        result.sort()
        chosen = result[:n_results]
        return {"distances": [[x[0] for x in chosen]],
                "ids": [[x[1] for x in chosen]],
                "documents": [[x[2] for x in chosen]],
                "metadatas": [[x[3] for x in chosen]]}


class FakeChromaClient:
    def __init__(self):
        self.collections = {}

    def list_collections(self):
        return list(self.collections.values())

    def create_collection(self, *, name, configuration, embedding_function):
        self.collections[name] = FakeCollection()
        return self.collections[name]

    def get_collection(self, *, name, embedding_function):
        return self.collections[name]

    def delete_collection(self, *, name):
        del self.collections[name]


def fake_embeddings(texts, task_type="RETRIEVAL_DOCUMENT"):
    result = []
    for text in texts:
        low = text.lower()
        if "марсі" in low or "марс" in low:
            pos = 3
        elif "персоналіз" in low:
            pos = 0
        elif "конфіден" in low:
            pos = 1
        else:
            pos = 2
        vector = [0.0] * core.VECTOR_SIZE
        vector[pos] = 1.0
        result.append(vector)
    return result


class Lab5Tests(unittest.TestCase):
    def setUp(self):
        self.chroma = FakeChromaClient()
        self.patch_chroma = patch.object(core, "chroma_client", return_value=self.chroma)
        self.patch_embed = patch.object(core, "embed_texts", side_effect=fake_embeddings)
        self.patch_chroma.start()
        self.patch_embed.start()
        self.addCleanup(self.patch_chroma.stop)
        self.addCleanup(self.patch_embed.stop)

    def test_documents_count_and_sources(self):
        docs = core.load_documents()
        self.assertEqual(4, len(docs))
        self.assertTrue(all(x["source"].endswith(".txt") and x["text"] for x in docs))

    def test_chunks_have_unique_ids(self):
        chunks = core.prepare_chunks()
        self.assertGreater(len(chunks), 10)
        self.assertEqual(len(chunks), len({c["id"] for c in chunks}))

    def test_chunk_length_and_overlap(self):
        chunks = core.split_into_chunks(" ".join(f"слово{i}" for i in range(200)))
        self.assertTrue(all(len(x) <= 850 for x in chunks))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(any(x in chunks[1].split() for x in chunks[0].split()[-15:]))

    def test_chunking_empty(self):
        self.assertEqual([], core.split_into_chunks(" "))

    def test_chunking_rejects_invalid_size(self):
        with self.assertRaises(ValueError):
            core.split_into_chunks("a", max_chars=30)

    def test_build_index_preserves_source_metadata(self):
        stats = core.build_index()
        self.assertEqual(4, stats["documents"])
        self.assertEqual(len(core.prepare_chunks()), stats["chunks"])
        self.assertEqual(768, stats["dimensions"])
        self.assertTrue(core.index_info()["samples"][0]["source"].endswith(".txt"))

    def test_reindex_replaces_old_chunks(self):
        core.build_index()
        n1 = self.chroma.get_collection(name=core.COLLECTION, embedding_function=None).count()
        core.build_index()
        n2 = self.chroma.get_collection(name=core.COLLECTION, embedding_function=None).count()
        self.assertEqual(n1, n2)

    def test_search_needs_index(self):
        with self.assertRaises(ValueError):
            core.search("Що таке персоналізація?")

    def test_search_returns_source_and_score(self):
        core.build_index()
        found = core.search("Як ШІ персоналізує навчання?")
        self.assertTrue(found)
        self.assertIn("source", found[0])
        self.assertIn("similarity", found[0])
        self.assertIn("accepted", found[0])

    def test_search_requires_question(self):
        with self.assertRaises(ValueError):
            core.search("   ")

    def test_query_embedding_uses_query_mode(self):
        core.build_index()
        with patch.object(core, "embed_texts", wraps=fake_embeddings) as mocked:
            core.search("Персоналізація навчання")
        mocked.assert_called_once_with(["Персоналізація навчання"], "RETRIEVAL_QUERY")

    def test_rag_uses_only_accepted_chunks(self):
        core.build_index()
        with patch.object(core, "ask_gemini", return_value="Відповідь за джерелом") as llm:
            answer = core.rag_answer("Як працює персоналізація?", min_similarity=0.55)
        self.assertGreater(answer["used_chunks"], 0)
        self.assertIn("КОНТЕКСТ", llm.call_args.args[0])
        self.assertIn("Джерело", llm.call_args.args[0])

    def test_no_relevant_context_skips_llm(self):
        core.build_index()
        with patch.object(core, "ask_gemini", side_effect=AssertionError("LLM shouldn't run")):
            result = core.rag_answer("Яка гора на Марсі?", min_similarity=0.55)
        self.assertEqual(core.NO_ANSWER, result["answer"])
        self.assertEqual(0, result["used_chunks"])

    def test_five_questions_saved_as_real_call_outputs(self):
        core.build_index()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(core, "RESULTS", Path(directory)):
                with patch.object(core, "ask_gemini", return_value="Тестова відповідь"):
                    rows = core.run_five_questions()
                self.assertEqual(5, len(rows))
                self.assertTrue((Path(directory) / "RESULTS.md").exists())
                self.assertEqual(5, len(core.load_results()["five_questions"]))

    def test_comparison_uses_same_question(self):
        core.build_index()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(core, "RESULTS", Path(directory)):
                with patch.object(core, "ask_gemini", return_value="Тестова відповідь") as llm:
                    result = core.run_comparison("Що таке контекст?")
                self.assertEqual(2, llm.call_count)
                self.assertIn("Що таке контекст?", llm.call_args_list[0].args[0])
                self.assertEqual("Що таке контекст?", result["with_rag"]["question"])


if __name__ == "__main__":
    unittest.main()
