import json
import os
import unittest
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.sax.saxutils import escape
from zipfile import ZipFile

import httpx
from fastapi.testclient import TestClient

from src.backend import create_app
from src.llm import RouterAIGenerator
from src.retrieval import open_index, terms

with patch.dict(os.environ, {"ROUTERAI_API_KEY": ""}):
    from src.rag_app import app, generate


def write_lecture(path: Path, text: str) -> None:
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:body><w:p><w:r><w:t>Тема</w:t></w:r></w:p>'
            '<w:p/>'
            '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>' + escape(text) + '</w:t></w:r></w:p>'
            '</w:tc></w:tr></w:tbl>'
            '<w:p><w:r><w:t>КВ №1. Неотвеченный вопрос</w:t></w:r></w:p>'
            '</w:body></w:document>',
        )


class LectureIndexTests(unittest.TestCase):
    def test_extracts_table_text_and_preserves_exact_locations(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lecture = root / "ЛК 1.docx"
            write_lecture(lecture, "Телескоп нужен для наблюдений. " * 100)
            index = open_index(root, root / "index.json")
            self.assertGreater(len(index.chunks), 2)
            self.assertTrue(all(len(chunk.text) <= 1000 for chunk in index.chunks))
            self.assertTrue(all(chunk.last_paragraph == 3 for chunk in index.chunks))
            self.assertEqual(len({chunk.fragment_id for chunk in index.chunks}), len(index.chunks))
            self.assertEqual(index.rank("неотвеченный вопрос"), [])
            self.assertIn("Телескоп", index.rank("телескопом")[0].anchor)

    def test_reloads_index_when_a_lecture_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lecture = root / "ЛК 2.docx"
            cache = root / "index.json"
            write_lecture(lecture, "Граф описывает сеть.")
            original = open_index(root, cache)
            loaded = open_index(root, cache)
            self.assertEqual(original.rank("графы"), loaded.rank("графы"))
            write_lecture(lecture, "Полимер образует цепочку.")
            updated = open_index(root, cache)
            self.assertNotEqual(original.manifest, updated.manifest)
            self.assertEqual(updated.rank("граф"), [])
            self.assertEqual(updated.rank("полимерами")[0].document, lecture.name)

    def test_lemmas_remove_question_words_and_preserve_technical_terms(self):
        self.assertEqual(terms("Что такое АСОИУ и IDEF0?"), ["асоиу", "idef0"])
        self.assertEqual(terms("ГАС Выборы"), ["гас", "выборы"])
        self.assertEqual(terms("Какие функции выполняют системы?"), ["функция", "выполнять", "система"])


class LectureApiTests(unittest.TestCase):
    question = "Что описывает диаграмма прецедентов UML в ЛК 22?"

    @classmethod
    def setUpClass(cls):
        cls.index = open_index()
        cls.router = RouterAIGenerator("test-token", "test-model")
        cls.client = TestClient(create_app(cls.index.search, partial(generate, cls.router)))

    def reply(self, answer, ids):
        return httpx.Response(
            200,
            request=httpx.Request("POST", "https://routerai.ru/api/v1/chat/completions"),
            json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(
                {"answer": answer, "used_fragment_ids": ids}, ensure_ascii=False
            )}}]},
        )

    def test_default_rag_entrypoint_uses_the_lecture_corpus(self):
        client = TestClient(app)
        self.assertEqual(client.get("/api/health").json(), {"status": "ok"})
        self.assertTrue(client.get("/").headers["content-type"].startswith("text/html"))
        result = client.post("/api/ask", json={"question": "Что такое АСОИУ?"}).json()
        self.assertTrue(result["found"])
        self.assertIn("Автоматизированная система обработки информации и управления", result["answer"])
        self.assertTrue(result["sources"][0]["document"].startswith("ЛК 3.docx · абз."))

    def test_real_fragments_are_passed_and_only_citations_are_returned(self):
        candidates = self.index.search(self.question)
        self.assertGreater(len(candidates), 1)
        cited = candidates[1]
        with patch("src.llm.httpx.post", return_value=self.reply(" Ответ по лекции ", [
            cited.chunk.fragment_id, cited.chunk.fragment_id,
        ])) as provider:
            response = self.client.post("/api/ask", json={"question": self.question})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "answer": "Ответ по лекции", "found": True, "sources": [cited.source.model_dump()],
        })
        provider.assert_called_once()
        message = provider.call_args.kwargs["json"]["messages"][1]
        context = json.loads(message["content"])
        self.assertEqual(context["question"], self.question)
        self.assertEqual(len(context["fragments"]), 5)
        self.assertEqual(context["fragments"][1]["text"], cited.text)
        self.assertEqual(context["fragments"][1]["id"], cited.chunk.fragment_id)
        self.assertTrue(all(fragment["document"] == "ЛК 22.docx" for fragment in context["fragments"]))
        self.assertEqual(self.index.search(self.question), candidates)

    def test_out_of_corpus_question_skips_provider(self):
        for question in ("Что такое фотосинтез?", "Сколько спутников у Юпитера?"):
            with self.subTest(question=question):
                with patch("src.llm.httpx.post") as provider:
                    response = self.client.post("/api/ask", json={"question": question})
                self.assertEqual(response.status_code, 200)
                self.assertFalse(response.json()["found"])
                self.assertEqual(response.json()["sources"], [])
                provider.assert_not_called()

    def test_insufficient_fragments_return_no_sources(self):
        with patch("src.llm.httpx.post", return_value=self.reply(None, [])) as provider:
            response = self.client.post("/api/ask", json={"question": self.question})
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["found"])
        self.assertEqual(response.json()["sources"], [])
        provider.assert_called_once()

    def test_invented_or_missing_source_ids_are_rejected(self):
        for ids in ([], ["invented-id"]):
            with self.subTest(ids=ids):
                with patch("src.llm.httpx.post", return_value=self.reply("Ответ", ids)):
                    response = self.client.post("/api/ask", json={"question": self.question})
                self.assertEqual(response.status_code, 503)

    def test_without_key_returns_an_extract_and_its_source(self):
        client = TestClient(create_app(self.index.search, partial(generate, None)))
        response = client.post("/api/ask", json={"question": self.question})
        result = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(result["found"])
        self.assertIn("Диаграмма прецедентов описывает то, что должна выполнять", result["answer"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertIn("ЛК 22.docx · абз. 30", result["sources"][0]["document"])

    def test_without_key_requires_more_than_a_generic_match(self):
        client = TestClient(create_app(self.index.search, partial(generate, None)))
        for question in ("Как устроена солнечная система?", "что значит ЖИТЬ?", "что значит ПОНИМАТЬ?"):
            with self.subTest(question=question):
                response = client.post("/api/ask", json={"question": question})
                self.assertEqual(response.status_code, 200)
                self.assertFalse(response.json()["found"])
                self.assertEqual(response.json()["sources"], [])

    def test_system_name_returns_its_purpose_instead_of_a_caption(self):
        client = TestClient(app)
        for question in ("ГАС Контур", "Что такое ГАС «Контур»?", "Каково назначение ГАС Контур?"):
            with self.subTest(question=question):
                self.assertEqual(self.index.rank(question)[0].fragment_id, "ЛК 5.docx#p64-66.1")
                response = client.post("/api/ask", json={"question": question})
                result = response.json()
                self.assertEqual(response.status_code, 200)
                self.assertTrue(result["found"])
                self.assertIn("для управления народным хозяйством СССР", result["answer"])
                self.assertEqual(len(result["sources"]), 1)
                self.assertIn("ЛК 5.docx · абз. 64–66", result["sources"][0]["document"])
                self.assertIn("Государственная автоматизированная система", result["sources"][0]["document"])

    def test_definitions_and_purpose_are_found_on_other_topics(self):
        client = TestClient(app)
        for question, expected in (
            ("Что такое жизненный цикл системы?", "упорядоченное множество стадий"),
            ("Что такое декомпозиция в ЛК 21?", "разделения целого на части"),
            ("Что такое ГАС ГРН?", "Государственный регистр населения"),
        ):
            with self.subTest(question=question):
                result = client.post("/api/ask", json={"question": question}).json()
                self.assertTrue(result["found"])
                self.assertIn(expected, result["answer"])


if __name__ == "__main__":
    unittest.main()
