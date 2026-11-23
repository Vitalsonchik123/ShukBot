from dataclasses import dataclass

from pydantic import BaseModel


class Source(BaseModel):
    document: str
    page: int


@dataclass(frozen=True)
class Fragment:
    text: str
    source: Source
