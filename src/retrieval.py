"""Build, persist and search the corpus with a local BM25 index."""

import argparse
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from math import log1p
from pathlib import Path
from tempfile import NamedTemporaryFile
from unicodedata import normalize

import pymorphy3

from .lectures import LectureChunk, extract_chunks, lecture_files
from .models import Fragment, Source


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LECTURES_DIR = PROJECT_ROOT / "data" / "Lectures"
INDEX_PATH = PROJECT_ROOT / "data" / ".rag" / "index.json"
INDEX_VERSION = 5
K1, B, TOP_K = 1.5, 0.75, 5
BIGRAM_WEIGHT = 0.35
WORD = re.compile(r"\w+")
RUSSIAN_WORD = re.compile(r"[а-яё]+")
DEFINITION_REQUEST = re.compile(
    r"^\s*(?:что\s+(?:такое|значит|означает)|как\s+расшифровывается"
    r"|(?:дай(?:те)?|приведи(?:те)?)\s+определение)"
    r"(?:\s+(?:(?:слово|слова|термин|термина|понятие|понятия)\s+)?|(?=[?!.]*\s*$))",
    re.IGNORECASE,
)
PURPOSE_REQUEST = re.compile(
    r"^\s*(?:(?:каково|в\s+ч[её]м)\s+назначение"
    r"|(?:для\s+чего|зачем)\s+(?:нуж[её]н|нужн[аоы]|предназначен[аоы]?))\s+",
    re.IGNORECASE,
)
CAPTION_START = re.compile(
    r"^\s*(?:(?:рис(?:унок)?|табл(?:ица)?)\.?\s*№?\s*\d|обозначения\s*[:—–-])",
    re.IGNORECASE,
)
FIGURE_QUESTION = re.compile(r"\b(?:рис(?:унок|унке|унка)?\.?|табл(?:ица|ице|ицы)?\.?)\s*№?\s*\d", re.I)
LECTURE_HEADING = re.compile(r"^(?:лекция\s*№|\d+(?:\.\d+)+\.\s+)", re.IGNORECASE)
SENTENCE_START = re.compile(r'(?<=[.!?…])\s+(?=[«“"А-ЯЁA-Z])')
PARENTHESES = re.compile(r"\([^()]*\)")
DEFINITION_LINK = re.compile(
    r"\s+[–—]\s*|[–—]\s+|\s+-\s+"
    r"|\s+(?:это|означает|значит|называется|понимается|определяется как"
    r"|представляет собой|является|следует рассматривать (?:как|в качестве)"
    r"|(?:был[аио]?\s+)?предназнач[а-яё]+)\s+",
    re.IGNORECASE,
)
LECTURE_REFERENCE = re.compile(
    r"\b(?:лк|лекци(?:я|и|ю|е|ей|ям|ях))\s*№?\s*(\d+(?:\s*[,и]\s*№?\s*\d+)*)\b",
    re.IGNORECASE,
)
LECTURE_FILENAME = re.compile(r"лк\s+(\d+)\.docx", re.IGNORECASE)
ABBREVIATION_EXPANSIONS = {
    "асоиу": "автоматизированная система обработки информации и управления",
    "арм": "автоматизированное рабочее место",
    "бфсм": "базовая функционально-структурная модель",
    "гас": "государственная автоматизированная система",
    "грн": "государственный регистр населения",
    "фса": "функционально-стоимостный анализ",
    "sadt": "методология структурного анализа и проектирования",
}
ABBREVIATIONS = ABBREVIATION_EXPANSIONS.keys() | {
    "аис", "асу", "бмм", "бмпп", "кса", "фци", "цик",
}
STOP_WORDS = frozenset("""
    а без более бы был быть в вам вас весь во вот все вы где да для до его ее если
    есть еще же за здесь и из или им их к как какой ко когда который кто ли либо
    мне может мочь мы на над надо наш не него нее нет ни но ну о об он она они
    оно от по под при про раз с сам себя со так такой там те тем то того тоже
    том тот тут ты у уже чем через что чтобы это этот я
    пожалуйста расскажи рассказать поясни пояснить объясни объяснить назови назвать
    перечисли перечислить перечисленный опиши описать пересказать перескажи дай дать кратко
    сколько зачем делать показывать сравнить
""".split())


@dataclass(frozen=True)
class LectureFragment(Fragment):
    chunk: LectureChunk

    @classmethod
    def from_chunk(cls, chunk: LectureChunk, excerpt: str | None = None) -> "LectureFragment":
        anchor = chunk.anchor if excerpt is None else " ".join(excerpt.split()[:8])[:75].rstrip()
        return cls(
            text=chunk.text if excerpt is None else excerpt,
            source=Source(
                document=(
                    f"{chunk.document} · абз. {chunk.paragraph_range} "
                    f"· «{anchor}» · текстовый указатель"
                ),
                page=chunk.page,
            ),
            chunk=chunk,
        )


@lru_cache(maxsize=1)
def _morphology() -> pymorphy3.MorphAnalyzer:
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=32768)
def _lemma(word: str) -> str:
    if word not in ABBREVIATIONS and RUSSIAN_WORD.fullmatch(word):
        word = _morphology().parse(word)[0].normal_form
    return word.replace("ё", "е")


def terms(text: str) -> list[str]:
    tokens = WORD.findall(normalize("NFKC", text).casefold())
    lemmas = (_lemma(token) for token in tokens if token.replace("ё", "е") not in STOP_WORDS)
    return [lemma for lemma in lemmas if lemma not in STOP_WORDS and lemma.strip("_")]


def question_terms(question: str) -> list[str]:
    return terms(DEFINITION_REQUEST.sub("", LECTURE_REFERENCE.sub(" ", question)))


def _with_bigrams(words: list[str]) -> list[str]:
    return words + [f"{left} {right}" for left, right in zip(words, words[1:])]


@lru_cache(maxsize=1)
def _normalized_expansions() -> dict[str, str]:
    return {abbr: " ".join(terms(expansion)) for abbr, expansion in ABBREVIATION_EXPANSIONS.items()}


def definition_subjects(question: str, words: list[str]) -> tuple[tuple[str, ...], ...]:
    first_word = WORD.search(question.casefold())
    short_topic = len(words) <= 3 and first_word is not None and first_word[0] not in STOP_WORDS
    purpose = PURPOSE_REQUEST.match(question)
    if purpose is not None:
        words = terms(LECTURE_REFERENCE.sub(" ", question[purpose.end():]))
    elif not (DEFINITION_REQUEST.match(question) or short_topic):
        return ()
    if not words:
        return ()
    expansions = _normalized_expansions()
    expanded = tuple(term for word in words for term in expansions.get(word, word).split())
    subject = tuple(words)
    return (subject,) if expanded == subject else (subject, expanded)


def prose_sentences(text: str, *, include_captions: bool = False) -> Iterator[str]:
    for line in text.splitlines():
        if CAPTION_START.match(line):
            if include_captions:
                yield line
            continue
        if LECTURE_HEADING.match(line):
            continue
        for sentence in SENTENCE_START.split(line):
            if len(sentence) >= 24:
                yield sentence


def definition_sentence(text: str, subjects: tuple[tuple[str, ...], ...]) -> str | None:
    best_sentence = None
    best_score = (False, 0)
    for sentence in prose_sentences(text):
        plain = PARENTHESES.sub("", sentence)
        link = DEFINITION_LINK.search(plain)
        if link is None:
            continue
        head = tuple(terms(plain[:link.start()]))
        tail = terms(plain[link.end():])
        if len(tail) < 2:
            continue
        for subject in subjects:
            if head == subject or (
                1 < len(head) < len(subject)
                and head == subject[:len(head)]
                and set(subject[len(head):]).issubset(tail)
            ):
                score = ("предназнач" in link[0].casefold(), len(set(tail)))
                if score > best_score:
                    best_sentence, best_score = sentence, score
                break
    return best_sentence


class BM25Index:
    def __init__(
        self,
        chunks: list[LectureChunk],
        lengths: list[int],
        postings: dict[str, list[tuple[int, int]]],
        manifest: dict[str, str],
    ) -> None:
        self.chunks = chunks
        self.lengths = lengths
        self.postings = postings
        self.manifest = manifest
        if not chunks or len(chunks) != len(lengths) or not any(lengths):
            raise ValueError("Индекс не содержит текста лекций.")
        average_length = sum(lengths) / len(chunks)
        self.length_factors = [K1 * (1 - B + B * size / average_length) for size in lengths]
        self.document_ids: dict[str, list[int]] = defaultdict(list)
        for index, chunk in enumerate(chunks):
            self.document_ids[chunk.document].append(index)

    def rank(self, question: str, limit: int = TOP_K) -> list[LectureChunk]:
        if limit <= 0:
            return []
        lecture_numbers = {
            number.lstrip("0")
            for reference in LECTURE_REFERENCE.findall(question)
            for number in re.findall(r"\d+", reference)
        }
        allowed_ids = None
        if lecture_numbers:
            allowed_ids = {
                index
                for name, ids in self.document_ids.items()
                if (match := LECTURE_FILENAME.fullmatch(name)) and match[1].lstrip("0") in lecture_numbers
                for index in ids
            }
            if not allowed_ids:
                return []

        words = question_terms(question)
        if not words and allowed_ids:
            # With only a lecture number, sample excerpts across the lecture for an overview.
            ids = sorted(allowed_ids)
            count = min(limit, len(ids))
            return [self.chunks[ids[i * len(ids) // count]] for i in range(count)]

        query_terms = set(_with_bigrams(words))
        if len(words) == 1 and (expansion := _normalized_expansions().get(words[0])):
            query_terms.add(expansion)

        scores: dict[int, float] = defaultdict(float)
        for term in sorted(query_terms):
            matches = self.postings.get(term, ())
            if not matches:
                continue
            idf = log1p((len(self.chunks) - len(matches) + 0.5) / (len(matches) + 0.5))
            if term.count(" ") == 1:
                idf *= BIGRAM_WEIGHT
            for index, frequency in matches:
                if allowed_ids is None or index in allowed_ids:
                    scores[index] += idf * frequency * (K1 + 1) / (
                        frequency + self.length_factors[index]
                    )

        subjects = definition_subjects(question, words)
        figure_requested = FIGURE_QUESTION.search(question) is not None

        def rank_key(index: int) -> tuple[bool, float, int]:
            text = self.chunks[index].text
            explains_subject = bool(subjects) and definition_sentence(text, subjects) is not None
            caption = not figure_requested and CAPTION_START.match(text) is not None
            return not explains_subject, -scores[index] * (0.35 if caption else 1.0), index

        ranked = sorted(scores, key=rank_key)
        return [self.chunks[index] for index in ranked[:limit]]

    def search(self, question: str) -> list[LectureFragment]:
        return [LectureFragment.from_chunk(chunk) for chunk in self.rank(question)]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": INDEX_VERSION,
            "lemmatizer": _lemmatizer_version(),
            "manifest": self.manifest,
            "chunks": [asdict(chunk) for chunk in self.chunks],
            "lengths": self.lengths,
            "postings": self.postings,
        }
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
            ) as file:
                temporary = Path(file.name)
                json.dump(payload, file, ensure_ascii=False, separators=(",", ":"))
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path, manifest: dict[str, str]) -> "BM25Index":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (payload["version"], payload["lemmatizer"], payload["manifest"]) != (
            INDEX_VERSION, _lemmatizer_version(), manifest
        ):
            raise ValueError("Индекс устарел.")
        return cls(
            [LectureChunk(**chunk) for chunk in payload["chunks"]],
            payload["lengths"],
            payload["postings"],
            manifest,
        )


def _lemmatizer_version() -> list[str]:
    return [version("pymorphy3"), version("pymorphy3-dicts-ru")]


def _read_corpus(directory: Path) -> dict[str, bytes]:
    documents = {file.name: file.read_bytes() for file in lecture_files(directory)}
    if not documents:
        raise ValueError(f"В {directory} нет лекций DOCX.")
    return documents


def _manifest(documents: dict[str, bytes]) -> dict[str, str]:
    return {name: sha256(content).hexdigest() for name, content in documents.items()}


def _build(documents: dict[str, bytes], manifest: dict[str, str]) -> BM25Index:
    chunks = []
    lengths = []
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    expansions = _normalized_expansions().values()
    for name, content in documents.items():
        for chunk in extract_chunks(name, content):
            frequencies: Counter[str] = Counter()
            length = 0
            for paragraph in chunk.text.splitlines():
                words = terms(paragraph)
                length += len(words)
                frequencies.update(_with_bigrams(words))
                normalized = " " + " ".join(words) + " "
                for expansion in expansions:
                    count = normalized.count(f" {expansion} ")
                    if count:
                        frequencies[expansion] += count
            for term, frequency in frequencies.items():
                postings[term].append((len(chunks), frequency))
            lengths.append(length)
            chunks.append(chunk)
    return BM25Index(chunks, lengths, postings, manifest)


def open_index(directory: Path = LECTURES_DIR, path: Path = INDEX_PATH) -> BM25Index:
    documents = _read_corpus(directory)
    manifest = _manifest(documents)
    try:
        return BM25Index.load(path, manifest)
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        index = _build(documents, manifest)
        index.save(path)
        return index


def main() -> None:
    parser = argparse.ArgumentParser(description="Индекс лекций ShukBot.")
    parser.add_argument("--source", nargs=2, metavar=("DOCX", "PAGE"),
                        help="показать страницу текстового указателя")
    args = parser.parse_args()
    try:
        index = open_index()
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Индекс лекций: {exc}\n")
    if args.source:
        document, page_text = args.source
        try:
            page = int(page_text)
            ids = index.document_ids.get(document, [])
            if not 1 <= page <= len(ids):
                raise ValueError
        except ValueError:
            parser.error("Укажите имя лекции DOCX и существующий номер страницы указателя.")
        chunk = index.chunks[ids[page - 1]]
        print(f"{document} · абз. {chunk.paragraph_range} · {chunk.fragment_id}\n\n{chunk.text}")
    else:
        print(f"Индекс готов. {len(index.manifest)} лекций, {len(index.chunks)} фрагментов.")


if __name__ == "__main__":
    main()
