"""Extract searchable fragments and their locations from the lecture DOCX files."""

import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile


WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MATH = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
PARAGRAPH_CONTAINERS = {
    WORD + tag for tag in ("tbl", "tr", "tc", "sdt", "sdtContent", "customXml", "ins", "moveTo")
}
HIDDEN_TEXT = {WORD + tag for tag in ("drawing", "pict", "del", "moveFrom")}
TEXT_SPACES = {WORD + tag for tag in ("tab", "br", "cr")}
OUTLINE_LEVELS = {str(level) for level in range(9)}
NUMBERED_HEADING = re.compile(r"^\d+(?:\.\d+)+\.?\s+[А-ЯЁA-Z]")
REVIEW_QUESTION = re.compile(r"^(?:КВ\s*\.?\s*№\s*\d+|Контрольные вопросы\b)", re.IGNORECASE)
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
MIN_CHARS = 280
MAX_CHARS = 1000


@dataclass(frozen=True)
class LectureChunk:
    document: str
    page: int
    first_paragraph: int
    last_paragraph: int
    part: int
    section: str
    text: str

    @property
    def fragment_id(self) -> str:
        return f"{self.document}#p{self.first_paragraph}-{self.last_paragraph}.{self.part}"

    @property
    def paragraph_range(self) -> str:
        if self.first_paragraph == self.last_paragraph:
            return str(self.first_paragraph)
        return f"{self.first_paragraph}–{self.last_paragraph}"

    @property
    def anchor(self) -> str:
        lines = self.text.splitlines()
        line = next((line for line in lines if len(line) >= 40), lines[0])
        return " ".join(line.split()[:8])[:75].rstrip()


def lecture_files(directory: Path) -> list[Path]:
    return sorted(
        (
            path for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() == ".docx" and not path.name.startswith("~$")
        ),
        key=lambda path: (path.name.casefold(), path.name),
    )


def _paragraphs(container: ET.Element) -> Iterator[ET.Element]:
    for child in container:
        if child.tag == WORD + "p":
            yield child
        elif child.tag in PARAGRAPH_CONTAINERS:
            yield from _paragraphs(child)


def _text_runs(element: ET.Element) -> Iterator[str]:
    if element.tag in HIDDEN_TEXT:
        return
    if element.tag in {WORD + "t", MATH + "t"}:
        yield element.text or ""
    elif element.tag in TEXT_SPACES:
        yield " "
    elif element.tag == WORD + "noBreakHyphen":
        yield "-"
    else:
        for child in element:
            yield from _text_runs(child)


def _has_outline(element: ET.Element) -> bool:
    level = element.find(f"{WORD}pPr/{WORD}outlineLvl")
    return level is not None and level.get(WORD + "val") in OUTLINE_LEVELS


def _read_paragraphs(content: bytes) -> Iterator[tuple[int, str, bool]]:
    with ZipFile(BytesIO(content)) as archive:
        document = ET.fromstring(archive.read("word/document.xml"))
        styles = set()
        if "word/styles.xml" in archive.namelist():
            style_tree = ET.fromstring(archive.read("word/styles.xml"))
            styles = {
                style.get(WORD + "styleId")
                for style in style_tree.findall(WORD + "style")
                if _has_outline(style)
            }

    body = document.find(WORD + "body")
    if body is None:
        raise ValueError("в DOCX отсутствует основной текст")
    for number, paragraph in enumerate(_paragraphs(body), start=1):
        text = " ".join("".join(_text_runs(paragraph)).split())
        if text:
            style = paragraph.find(f"{WORD}pPr/{WORD}pStyle")
            heading = _has_outline(paragraph) or (
                style is not None and style.get(WORD + "val") in styles
            ) or (
                len(text) <= 180 and (
                    NUMBERED_HEADING.match(text) is not None or text.casefold().startswith("лекция №")
                )
            )
            yield number, text, heading


def _split_paragraph(text: str) -> Iterator[str]:
    while len(text) > MAX_CHARS:
        window = text[:MAX_CHARS + 1]
        split_at = max((match.start() for match in SENTENCE_END.finditer(window)), default=0)
        if split_at < MIN_CHARS:
            split_at = window.rfind(" ")
        if split_at <= 0:
            split_at = MAX_CHARS
        yield text[:split_at].rstrip()
        text = text[split_at:].lstrip()
    if text:
        yield text


def _groups(content: bytes) -> Iterator[tuple[list[tuple[int, str]], str]]:
    parts: list[tuple[int, str]] = []
    length = 0
    section = ""
    for number, text, heading in _read_paragraphs(content):
        if REVIEW_QUESTION.match(text):
            continue
        if heading:
            if parts and length >= MIN_CHARS // 2:
                yield parts, section
                parts, length = [], 0
            section = text[:180]
        for part in _split_paragraph(text):
            if parts and (length >= MIN_CHARS or length + 1 + len(part) > MAX_CHARS):
                yield parts, section
                parts, length = [], 0
            length += len(part) + (1 if parts else 0)
            parts.append((number, part))
    if parts:
        yield parts, section


def extract_chunks(name: str, content: bytes) -> list[LectureChunk]:
    chunks = []
    spans: Counter[tuple[int, int]] = Counter()
    try:
        for page, (parts, section) in enumerate(_groups(content), start=1):
            first, last = parts[0][0], parts[-1][0]
            spans[first, last] += 1
            chunks.append(LectureChunk(
                document=name,
                page=page,
                first_paragraph=first,
                last_paragraph=last,
                part=spans[first, last],
                section=section,
                text="\n".join(text for _, text in parts),
            ))
    except (BadZipFile, ET.ParseError, KeyError, ValueError) as exc:
        raise ValueError(f"Не удалось прочитать лекцию {name}: {exc}") from exc
    if not chunks:
        raise ValueError(f"В лекции {name} нет текста для индексации.")
    return chunks
