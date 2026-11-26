"""Manually judged retrieval queries for the initial DOCX corpus."""

import unittest
from statistics import mean

from src.retrieval import TOP_K, open_index


CASES = (
    ("Что такое АСОИУ?", {
        "ЛК 1.docx#p88-88.1", "ЛК 3.docx#p195-196.1", "ЛК 4.docx#p113-114.1",
        "ЛК 18.docx#p2-5.1",
    }),
    ("Как преодолевали второй, третий и четвёртый информационные барьеры?", {
        "ЛК 11.docx#p16-18.1", "ЛК 11.docx#p55-55.1", "ЛК 11.docx#p58-58.1",
        "ЛК 11.docx#p60-63.1",
    }),
    ("Чем отличаются жизненные циклы простой и сложной системы?", {
        "ЛК 12.docx#p10-12.1", "ЛК 12.docx#p13-15.1", "ЛК 12.docx#p58-61.1",
        "ЛК 12.docx#p66-66.1", "ЛК 12.docx#p77-80.1",
    }),
    ("Для чего нужна функциональная декомпозиция в SADT?", {
        "ЛК 21.docx#p36-82.1", "ЛК 21.docx#p83-85.1", "ЛК 21.docx#p86-86.1",
        "ЛК 21.docx#p89-102.1",
    }),
    ("Что показывает диаграмма прецедентов UML?", {
        "ЛК 22.docx#p30-30.1", "ЛК 22.docx#p31-34.1", "ЛК 22.docx#p35-38.1",
        "ЛК 22.docx#p40-47.1",
    }),
    ("Для чего делают функционально-стоимостный анализ системы?", {
        "ЛК 19.docx#p175-176.1", "ЛК 24.docx#p7-7.1", "ЛК 24.docx#p43-44.1",
        "ЛК 24.docx#p47-47.1",
    }),
    ("Какие топологии сетей перечислены в курсе?", {
        "ЛК 26.docx#p9-10.1", "ЛК 26.docx#p11-12.1", "ЛК 26.docx#p19-19.1",
        "ЛК 26.docx#p20-20.1", "ЛК 26.docx#p21-21.1", "ЛК 26.docx#p22-23.1",
    }),
    ("Как устроено автоматизированное рабочее место пользователя?", {
        "ЛК 29.docx#p1-4.1", "ЛК 29.docx#p5-6.1", "ЛК 29.docx#p7-7.1",
        "ЛК 29.docx#p14-14.1", "ЛК 29.docx#p31-31.1",
    }),
    ("Чем отличаются ГАС «ГРН» и ГАС «Выборы» по назначению?", {
        "ЛК 7.docx#p1-5.1", "ЛК 7.docx#p11-13.1", "ЛК 7.docx#p14-16.1",
        "ЛК 10.docx#p2-6.1", "ЛК 10.docx#p7-7.1", "ЛК 10.docx#p24-25.1",
    }),
)


class RetrievalBenchmark(unittest.TestCase):
    def test_bm25_on_manually_judged_lecture_questions(self):
        index = open_index()
        known = {chunk.fragment_id for chunk in index.chunks}
        recalls, reciprocals = [], []
        for question, relevant in CASES:
            self.assertLessEqual(relevant, known, msg=question)
            hits = [chunk.fragment_id for chunk in index.rank(question)]
            recall = len(relevant.intersection(hits)) / len(relevant)
            reciprocal = next((1 / rank for rank, hit in enumerate(hits, 1) if hit in relevant), 0.0)
            print(f"{recall:.3f}  {reciprocal:.3f}  {question}")
            recalls.append(recall)
            reciprocals.append(reciprocal)
        print(f"Recall@{TOP_K}={mean(recalls):.3f}, MRR@{TOP_K}={mean(reciprocals):.3f}")
        self.assertGreaterEqual(mean(reciprocals), 0.75)

    def test_search_can_scope_to_one_lecture(self):
        index = open_index()
        results = index.rank("Что такое декомпозиция в ЛК 21?")
        self.assertTrue(results)
        self.assertTrue(all(chunk.document == "ЛК 21.docx" for chunk in results))
        numbers = index.rank("Как описывается проектирование в лекциях 21 и 22?")
        self.assertTrue(numbers)
        self.assertTrue(all(chunk.document in {"ЛК 21.docx", "ЛК 22.docx"} for chunk in numbers))
        self.assertEqual(index.rank("Что такое декомпозиция в ЛК 27?"), [])
