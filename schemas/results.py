from datetime import datetime

from pydantic import BaseModel, Field

from schemas.enrichment import FilterMeta


class SearchHit(BaseModel):
    id: str = Field(
        description="Chunk id for read_chunks, read_neighbors or find_related.",
    )
    score: float = Field(
        description="Rerank score from 0 to 1; higher is more relevant.",
    )
    source: str = Field(
        description="Source filename.",
    )
    page: int | None = Field(
        description="Page the chunk starts on.",
    )
    snippet: str = Field(
        description="Short summary for triage; not citable.",
    )


class ChunkContent(FilterMeta):
    id: str = Field(
        description="Chunk id.",
    )
    page: int | None = Field(
        description="Page the chunk starts on.",
    )
    content_types: list[str] = Field(
        description="Structural types such as text or table; filtered_search values.",
    )
    content: str | None = Field(
        description="Full chunk text, starting with its heading path.",
    )


class SourceChunks(BaseModel):
    source: str = Field(
        description="Source filename.",
    )
    url: str = Field(
        description=(
            "Temporary link to the source; cite it verbatim with `#page=<page>`."
        ),
    )
    modified_at: datetime = Field(
        description="Modification time of the source; filtered_search value.",
    )
    chunks: list[ChunkContent] = Field(
        description="The chunks read from this source.",
    )


class SearchResult(BaseModel):
    hint: str = Field(
        description="What to do next when nothing was found; otherwise empty.",
    )
    hits: list[SearchHit] = Field(
        description="Hits, most relevant first.",
    )


class ReadResult(BaseModel):
    hint: str = Field(
        description="What to do next when nothing was found; otherwise empty.",
    )
    sources: list[SourceChunks] = Field(
        description="The chunks read, grouped by source.",
    )
