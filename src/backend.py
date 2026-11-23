from collections.abc import Callable, Sequence
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .llm import GenerationUnavailableError, routerai_from_env
from .models import Fragment, Source


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AskRequest(BaseModel):
    question: str = Field(examples=["Что такое АСОИУ?"])


class AskResponse(BaseModel):
    answer: str
    found: bool
    sources: list[Source]


def create_app(
    search: Callable[[str], Sequence[Fragment]],
    generate: Callable[[str, Sequence[Fragment]], str | None],
) -> FastAPI:
    app = FastAPI(title="ShukBot")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(PROJECT_ROOT / "design" / "interface-mockup.html", media_type="text/html")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/api/ask",
        responses={
            400: {"description": "Пустой вопрос"},
            503: {"description": "Нейросеть недоступна"},
        },
    )
    def ask(request: AskRequest) -> AskResponse:
        question = request.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Введите вопрос.")

        fragments = search(question)
        try:
            answer = generate(question, fragments) if fragments else None
        except GenerationUnavailableError as exc:
            raise HTTPException(
                status_code=503,
                detail="Сервис временно недоступен. Попробуйте позже.",
            ) from exc

        if answer is None:
            return AskResponse(
                answer="К сожалению, в загруженных документах нет информации по этому вопросу.",
                found=False,
                sources=[],
            )

        return AskResponse(
            answer=answer,
            found=True,
            sources=[fragment.source for fragment in fragments],
        )

    return app


def demo_search(question: str) -> Sequence[Fragment]:
    if question.casefold().rstrip("?").strip() != "что такое асоиу":
        return []

    return [
        Fragment(
            text="АСОИУ — автоматизированная система обработки информации и управления.",
            source=Source(document="Демонстрационный источник.pdf", page=1),
        )
    ]


def demo_generate(_question: str, fragments: Sequence[Fragment]) -> str:
    return f"Демонстрационный ответ. {fragments[0].text}"


app = create_app(demo_search, routerai_from_env(PROJECT_ROOT / ".env") or demo_generate)
