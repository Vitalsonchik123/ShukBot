"""Run and score the fixed KT2 benchmark through the ShukBot API."""

import argparse
import json
from datetime import datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import httpx

from .retrieval import PROJECT_ROOT, TOP_K, BM25Index, open_index


BENCHMARK_DIR = PROJECT_ROOT / "benchmark"
DATASET_PATH = BENCHMARK_DIR / "kt2.json"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path: Path) -> str:
    # Normalize checkout line endings so the fingerprint works on Windows and Linux.
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_dataset() -> dict:
    dataset = read_json(DATASET_PATH)
    documents = dataset["documents"]
    questions = dataset["questions"]
    if [item["id"] for item in documents] != [f"D{i:02}" for i in range(1, 31)]:
        raise ValueError("Ожидается 30 документов с ID D01–D30.")
    if len({item["fragment_id"] for item in documents}) != 30:
        raise ValueError("Фрагменты контрольного корпуса должны быть уникальными.")
    if [item["id"] for item in questions] != [f"Q{i:02}" for i in range(1, 16)]:
        raise ValueError("Ожидается 15 вопросов с ID Q01–Q15.")
    if [item["kind"] for item in questions] != ["answerable"] * 10 + ["trap"] * 5:
        raise ValueError("Ожидаются 10 обычных вопросов и 5 ловушек.")
    known = {item["id"] for item in documents}
    for item in questions:
        relevant = set(item["relevant"])
        if item["kind"] == "answerable":
            if len(relevant) < 3 or not relevant <= known or not item["criteria"]:
                raise ValueError(f"Не хватает разметки {item['id']}.")
        elif relevant or not item["reason"]:
            raise ValueError(f"Неверная разметка ловушки {item['id']}.")
    if dataset["k"] != TOP_K or not 0 < dataset["mrr_depth"] <= TOP_K:
        raise ValueError("Глубина поиска не соответствует контрольному набору.")
    return dataset


def scoped_index(documents: list[dict]) -> tuple[BM25Index, dict[str, str]]:
    full = open_index()
    positions = {chunk.fragment_id: i for i, chunk in enumerate(full.chunks)}
    selected = []
    aliases = {}
    for document in documents:
        position = positions[document["fragment_id"]]
        chunk = full.chunks[position]
        if sha256(chunk.text.encode("utf-8")).hexdigest() != document["text_sha256"]:
            raise ValueError(f"Изменился контрольный фрагмент {document['id']}.")
        selected.append(position)
        aliases[chunk.fragment_id] = document["id"]

    # Retain the existing preprocessing and term frequencies, and recompute BM25
    # corpus statistics from the selected fragments via the normal constructor.
    positions_in_scope = {position: i for i, position in enumerate(selected)}
    postings = {}
    for term, matches in full.postings.items():
        filtered = [(positions_in_scope[i], tf) for i, tf in matches if i in positions_in_scope]
        if filtered:
            postings[term] = filtered
    chunks = [full.chunks[i] for i in selected]
    manifest = {chunk.document: full.manifest[chunk.document] for chunk in chunks}
    return BM25Index(chunks, [full.lengths[i] for i in selected], postings, manifest), aliases


def run(dataset: dict, output: Path, live: bool) -> None:
    from fastapi.testclient import TestClient

    from .backend import create_app
    from .llm import routerai_from_env
    from .rag_app import generate

    router = routerai_from_env(PROJECT_ROOT / ".env") if live else None
    if live and router is None:
        raise ValueError("Для --live задайте ROUTERAI_API_KEY в .env.")
    index, aliases = scoped_index(dataset["documents"])
    recorded = []
    results = {
        "dataset_sha256": digest(DATASET_PATH),
        "mode": "routerai" if router else "local-extract",
        "model": router.model if router else None,
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "k": dataset["k"],
        "mrr_depth": dataset["mrr_depth"],
        "source_files": index.manifest,
        "cases": recorded,
    }
    real_post = httpx.post
    retrieved = []
    cited = []
    provider = []

    def search(question):
        fragments = index.search(question)
        retrieved.extend(aliases[fragment.chunk.fragment_id] for fragment in fragments)
        return fragments

    def answer(question, fragments):
        reply = generate(router, question, fragments)
        if reply is not None:
            cited.extend(aliases[fragment.chunk.fragment_id] for fragment in fragments)
        return reply

    def capture_post(url, **kwargs):
        attempt = {}
        provider.append(attempt)
        try:
            response = real_post(url, **kwargs)
        except httpx.HTTPError as exc:
            attempt["error"] = type(exc).__name__
            raise
        attempt["status"] = response.status_code
        if response.is_success:
            try:
                usage = response.json().get("usage", {})
                attempt["usage"] = {
                    key: usage[key] for key in ("prompt_tokens", "completion_tokens", "cost")
                    if key in usage and isinstance(usage[key], (int, float))
                }
            except (AttributeError, TypeError, ValueError):
                pass
        return response

    with patch("src.llm.httpx.post", side_effect=capture_post), TestClient(create_app(search, answer)) as client:
        for item in dataset["questions"]:
            retrieved.clear()
            cited.clear()
            provider.clear()
            response = client.post("/api/ask", json={"question": item["question"]})
            recorded.append({
                "id": item["id"],
                "retrieved": list(retrieved),
                "cited": list(cited),
                "http_status": response.status_code,
                "response": response.json(),
                "provider": list(provider),
            })
            write_json(output, results)
            print(f"{item['id']} HTTP {response.status_code} · поиск {retrieved} · источники {cited}", flush=True)


def score(dataset: dict, results: dict, review: dict, results_hash: str) -> dict:
    if results["dataset_sha256"] != digest(DATASET_PATH):
        raise ValueError("Результаты относятся к другой версии набора.")
    if review["results_sha256"] != results_hash:
        raise ValueError("Разметка ответов относится к другому прогону.")
    question_ids = [item["id"] for item in dataset["questions"]]
    if [row["id"] for row in results["cases"]] != question_ids or set(review["cases"]) != set(question_ids):
        raise ValueError("Для подсчёта метрик нужны результаты и разметка всех 15 вопросов.")

    recalls, ranks, answers, rejections = [], [], [], []
    k, depth = dataset["k"], dataset["mrr_depth"]
    for item, row in zip(dataset["questions"], results["cases"], strict=True):
        judged = review["cases"][item["id"]]["correct"]
        if not isinstance(judged, bool):
            raise ValueError(f"Ожидается логическая оценка {item['id']}.")
        reply = row["response"]
        if item["kind"] == "answerable":
            gold = set(item["relevant"])
            retrieved = row["retrieved"]
            recalls.append(len(gold.intersection(retrieved[:k])) / len(gold))
            ranks.append(next((1 / rank for rank, key in enumerate(retrieved[:depth], 1) if key in gold), 0))
            answers.append(judged and row["http_status"] == 200 and reply.get("found") is True)
        else:
            rejections.append(judged and row["http_status"] == 200 and reply.get("found") is False and reply.get("sources") == [])
    return {
        f"Recall@{k}": mean(recalls),
        f"MRR@{depth}": mean(ranks),
        "Accuracy": mean(answers),
        "Correct Rejection Rate": mean(rejections),
        "correct_answers": sum(answers),
        "correct_rejections": sum(rejections),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_command = commands.add_parser("run", help="прогнать 15 вопросов через /api/ask")
    run_command.add_argument("--live", action="store_true", help="использовать RouterAI из .env")
    run_command.add_argument("--output", type=Path, required=True)
    score_command = commands.add_parser("score", help="посчитать четыре метрики по проверенным ответам")
    score_command.add_argument("--results", type=Path, default=BENCHMARK_DIR / "results.json")
    score_command.add_argument("--review", type=Path, default=BENCHMARK_DIR / "review.json")
    review_command = commands.add_parser("review-template", help="подготовить форму ручной оценки нового прогона")
    review_command.add_argument("--results", type=Path, required=True)
    review_command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        dataset = load_dataset()
        if args.command == "run":
            run(dataset, args.output, args.live)
        elif args.command == "review-template":
            results = read_json(args.results)
            ids = [item["id"] for item in dataset["questions"]]
            if results["dataset_sha256"] != digest(DATASET_PATH) or [row["id"] for row in results["cases"]] != ids:
                raise ValueError("Нужен полный прогон текущего набора.")
            write_json(args.output, {
                "results_sha256": digest(args.results),
                "cases": {key: {"correct": None, "reason": ""} for key in ids},
            })
        else:
            metrics = score(dataset, read_json(args.results), read_json(args.review), digest(args.results))
            print(json.dumps(metrics, ensure_ascii=False, indent=2))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Benchmark КТ2: {exc}\n")


if __name__ == "__main__":
    main()
