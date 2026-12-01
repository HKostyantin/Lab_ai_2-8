import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core


def test_four_real_documents_from_lab5():
    docs = core.load_documents()
    assert len(docs) == 4
    assert {row["category"] for row in docs} == set(core.CATEGORIES)
    assert all(len(row["text"]) > 500 for row in docs)


def test_exactly_eight_balanced_tests():
    assert len(core.TEST_CASES) == 8
    assert Counter(case["expected"] for case in core.TEST_CASES) == {
        category: 2 for category in core.CATEGORIES
    }


def test_fewshot_examples_different_from_test_data():
    tests = {case["text"] for case in core.TEST_CASES}
    assert all(example not in tests for example, _ in core.FEW_SHOT)


def test_fewshot_covers_all_categories():
    assert {category for _, category in core.FEW_SHOT} == set(core.CATEGORIES)


def test_chunking_preserves_words():
    content = " ".join(f"word{i}" for i in range(320))
    chunks = core.split_into_chunks(content, max_chars=125, overlap_words=5)
    assert len(chunks) > 5
    assert all(chunk for chunk in chunks)
    assert all(len(chunk) <= 130 for chunk in chunks)
    assert set(content.split()) == set(" ".join(chunks).split())


def test_prepare_chunks_and_source_metadata():
    chunks = core.prepare_chunks()
    assert len(chunks) > 4
    assert all(chunk["source"] in core.SOURCE_CATEGORIES for chunk in chunks)
    assert all(chunk["id"].endswith(f"{chunk['number']:03d}") for chunk in chunks)
    assert len({chunk["id"] for chunk in chunks}) == len(chunks)


def test_prompt_contains_only_declared_categories():
    prompt = core.base_prompt("Текст")
    assert "ТЕКСТ: Текст" in prompt
    assert all(category in prompt for category in core.CATEGORIES)


def test_fewshot_prompt_contains_examples_but_not_test_labels():
    prompt = core.few_shot_prompt(core.TEST_CASES[0]["text"])
    assert all(example in prompt for example, _ in core.FEW_SHOT)
    assert core.TEST_CASES[0]["text"] in prompt


@pytest.mark.parametrize("source,expected", [
    ("ПРОМПТИ", "ПРОМПТИ"),
    ("Категорія: конфіденційність", "КОНФІДЕНЦІЙНІСТЬ"),
    ("**МАТЕРІАЛИ**", "МАТЕРІАЛИ"),
    ("ПЕРСОНАЛІЗАЦІЯ і ПРОМПТИ", "НЕКОРЕКТНА ВІДПОВІДЬ"),
    ("невідоме", "НЕКОРЕКТНА ВІДПОВІДЬ"),
])
def test_normalize_answer(source, expected):
    assert core.normalize_answer(source) == expected


def test_retry_detects_503_but_not_auth_error():
    assert core.is_temporary_error(RuntimeError("503 UNAVAILABLE"))
    assert not core.is_temporary_error(RuntimeError("401 unauthorized"))


def test_rag_prompt_contains_sources_and_context():
    hit = {"source": "chapter.txt", "category": "ПРОМПТИ", "similarity": 0.89,
           "text": "Контекст важливий", "accepted": True}
    prompt = core.rag_prompt("Що таке контекст?", [hit])
    assert "chapter.txt" in prompt
    assert "Контекст важливий" in prompt
    assert "Що таке контекст?" in prompt


def test_classify_prompt_uses_no_retrieval(monkeypatch):
    monkeypatch.setattr(core, "ask_gemini", lambda prompt: "МАТЕРІАЛИ")
    result = core.classify("Зроби тест", "prompt")
    assert result["label"] == "МАТЕРІАЛИ"
    assert result["hits"] == []


def test_classify_fewshot_uses_examples(monkeypatch):
    prompts = []
    def ask(prompt):
        prompts.append(prompt)
        return "ПРОМПТИ"
    monkeypatch.setattr(core, "ask_gemini", ask)
    result = core.classify("Як додати контекст?", "few_shot")
    assert result["label"] == "ПРОМПТИ"
    assert core.FEW_SHOT[0][0] in prompts[0]


def test_classify_rag_uses_only_accepted_chunks(monkeypatch):
    prompts = []
    hits = [
        {"source": "good.txt", "category": "ПРОМПТИ", "text": "Добрий контекст",
         "similarity": 0.88, "accepted": True},
        {"source": "wrong.txt", "category": "МАТЕРІАЛИ", "text": "Не включати",
         "similarity": 0.21, "accepted": False},
    ]
    monkeypatch.setattr(core, "search", lambda question, min_similarity: hits)
    monkeypatch.setattr(core, "ask_gemini", lambda prompt: prompts.append(prompt) or "ПРОМПТИ")
    result = core.classify("Запит", "rag")
    assert result["label"] == "ПРОМПТИ"
    assert "good.txt" in prompts[0]
    assert "wrong.txt" not in prompts[0]


def test_search_computes_cosine_similarity(monkeypatch):
    class Collection:
        def count(self):
            return 2
        def query(self, **kwargs):
            assert len(kwargs["query_embeddings"][0]) == core.VECTOR_SIZE
            return {"ids": [["a", "b"]], "distances": [[0.2, 0.7]],
                    "documents": [["first", "second"]],
                    "metadatas": [[
                        {"source": "a.txt", "category": "ПРОМПТИ"},
                        {"source": "b.txt", "category": "МАТЕРІАЛИ"}]]}
    monkeypatch.setattr(core, "get_collection", lambda: Collection())
    monkeypatch.setattr(core, "embed_texts", lambda x, task_type: [[0.1] * core.VECTOR_SIZE])
    hits = core.search("запит", min_similarity=0.5)
    assert hits[0]["accepted"] is True and hits[0]["similarity"] == 0.8
    assert hits[1]["accepted"] is False and hits[1]["similarity"] == 0.3


def test_build_index_inserts_all_chroma_fields(monkeypatch):
    class Collection:
        def __init__(self):
            self.kwargs = {}
        def add(self, **kwargs):
            self.kwargs = kwargs
        def count(self):
            return len(self.kwargs["ids"])
    class Client:
        def __init__(self):
            self.collection = Collection()
        def list_collections(self):
            return []
        def create_collection(self, **kwargs):
            assert kwargs["configuration"]["hnsw"]["space"] == "cosine"
            return self.collection
    client = Client()
    monkeypatch.setattr(core, "chroma_client", lambda: client)
    monkeypatch.setattr(core, "embed_texts", lambda texts: [[0.1] * core.VECTOR_SIZE for _ in texts])
    info = core.build_index()
    assert info["documents"] == 4
    assert info["chunks"] == len(core.prepare_chunks())
    assert all("source" in row and "category" in row for row in client.collection.kwargs["metadatas"])


def test_checkpoint_on_model_error(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "RESULTS", tmp_path)
    def classify(text, method, min_similarity):
        if method == "rag":
            raise RuntimeError("503 UNAVAILABLE")
        return {"label": "МАТЕРІАЛИ", "raw": "МАТЕРІАЛИ", "hits": []}
    monkeypatch.setattr(core, "classify", classify)
    with pytest.raises(RuntimeError, match="503"):
        core.run_test(0)
    saved = core.load_results()["cases"]["1"]
    assert "prompt" in saved
    assert "rag" not in saved
    assert (tmp_path / "RESULTS.md").exists()


def test_resume_skips_completed_approaches(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "RESULTS", tmp_path)
    calls = []
    def fake_classify(text, method, min_similarity):
        calls.append(method)
        return {"label": "ПЕРСОНАЛІЗАЦІЯ", "raw": "ПЕРСОНАЛІЗАЦІЯ", "hits": []}
    monkeypatch.setattr(core, "classify", fake_classify)
    core.run_test(0)
    core.run_test(0)
    assert calls == list(core.METHODS)
    assert core.summary()["prompt"]["count"] == 1


def test_summary_uses_real_completed_tests(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "RESULTS", tmp_path)
    data = core.load_results()
    data["cases"] = {
        "1": {"prompt": {"correct": True}, "few_shot": {"correct": False}},
        "2": {"prompt": {"correct": False}},
    }
    stats = core.summary(data)
    assert stats["prompt"] == {"count": 2, "correct": 1, "total": 8, "accuracy": 50.0}
    assert stats["rag"]["accuracy"] is None
    assert stats["few_shot"]["accuracy"] == 0.0


def test_report_labels_missing_as_unfinished(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "RESULTS", tmp_path)
    core.save_results(core.load_results())
    report = (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    assert "Ще не виконано" in report
    assert "імітація" in report.lower()
    assert "Accuracy" in report


def test_analytical_winner_only_when_all_tests_done(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "RESULTS", tmp_path)
    assert "не визначено" in core.analysis()[0][1]
    cases = {}
    for i in range(1, 9):
        cases[str(i)] = {
            "prompt": {"correct": True},
            "rag": {"correct": False},
            "few_shot": {"correct": False},
        }
    result = {"cases": cases}
    assert "Prompt Engineering" in core.analysis(result)[0][1]


def test_situations_match_lab_requirements():
    assert len(core.SITUATIONS) == 3
    assert core.SITUATIONS[0][1] == "Prompt Engineering"
    assert core.SITUATIONS[1][1] == "RAG"
    assert core.SITUATIONS[2][1] == "Справжній Fine-tuning"
