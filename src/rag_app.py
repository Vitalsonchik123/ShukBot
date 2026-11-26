"""Compose the lecture search and generator with the existing FastAPI factory."""

import re
from collections.abc import Sequence
from functools import partial

from .backend import PROJECT_ROOT, create_app
from .llm import GenerationUnavailableError, RouterAIGenerator, routerai_from_env
from .models import Fragment
from .retrieval import (
    DEFINITION_REQUEST,
    FIGURE_QUESTION,
    LectureFragment,
    definition_sentence,
    definition_subjects,
    open_index,
    prose_sentences,
    question_terms,
    terms,
)


QUESTION_PREDICATE = re.compile(r"^\s*(?:что|как)\s+([а-яё]+)\s", re.IGNORECASE)
COURSE_SCOPE = re.compile(r"\b(?:в курсе|в лекциях|по лекциям)\b", re.IGNORECASE)


def _select_excerpt(
    question: str, fragments: Sequence[LectureFragment]
) -> tuple[LectureFragment, str] | None:
    words = question_terms(COURSE_SCOPE.sub("", question))
    subjects = definition_subjects(question, words)
    if subjects:
        for fragment in fragments:
            sentence = definition_sentence(fragment.text, subjects)
            if sentence:
                return fragment, sentence
        if DEFINITION_REQUEST.match(question) or len(set(words)) == 1:
            return None

    predicate = QUESTION_PREDICATE.match(question)
    action_words = terms(predicate[1]) if predicate else []
    action = action_words[0] if action_words else ""
    required = set(words).difference({action})
    available = {word for fragment in fragments for word in terms(fragment.text)}
    if not required.issubset(available):
        return None

    minimum_matches = max(min(2, len(required)), (len(required) + 1) // 2)
    include_captions = FIGURE_QUESTION.search(question) is not None
    phrases = set(zip(words, words[1:]))
    best = None
    best_score = None
    for fragment in fragments:
        for sentence in prose_sentences(fragment.text, include_captions=include_captions):
            if not words and sentence[-1] not in ".!?…":
                continue
            sentence_words = terms(sentence)
            matched = required.intersection(sentence_words)
            if len(matched) < minimum_matches:
                continue
            answers_action = action in sentence_words
            score = (
                len(matched) + answers_action,
                answers_action,
                len(phrases.intersection(zip(sentence_words, sentence_words[1:]))),
            )
            if best_score is None or score > best_score:
                best = (fragment, sentence)
                best_score = score
    return best


def generate(
    routerai: RouterAIGenerator | None, question: str, fragments: Sequence[Fragment]
) -> str | None:
    if not fragments:
        return None
    if not isinstance(fragments, list) or not all(
        isinstance(fragment, LectureFragment) for fragment in fragments
    ):
        raise GenerationUnavailableError("Expected a request-local list of lecture fragments")

    if routerai is None:
        selection = _select_excerpt(question, fragments)
        if selection is None:
            return None
        fragment, excerpt = selection
        fragments[:] = [LectureFragment.from_chunk(fragment.chunk, excerpt)]
        return f"Из лекции «{fragment.chunk.document}»\n\n{excerpt}"

    context = {
        "question": question,
        "fragments": [
            {
                "id": fragment.chunk.fragment_id,
                "document": fragment.chunk.document,
                "section": fragment.chunk.section,
                "paragraphs": fragment.chunk.paragraph_range,
                "text": fragment.text,
            }
            for fragment in fragments
        ],
    }
    response = routerai.lecture_answer(context)
    if response.answer is None:
        return None

    ids = {fragment.chunk.fragment_id for fragment in fragments}
    cited_ids = set(response.used_fragment_ids)
    if not cited_ids or not cited_ids.issubset(ids):
        raise GenerationUnavailableError("RouterAI returned invalid source IDs")

    # The API factory reads this request's list to produce the sources after generation.
    fragments[:] = [fragment for fragment in fragments if fragment.chunk.fragment_id in cited_ids]
    return response.answer


app = create_app(open_index().search, partial(generate, routerai_from_env(PROJECT_ROOT / ".env")))
