from typing import Any

from pydantic import BaseModel, Field

from schemas.enrichment import FilterMeta


class SearchHit(BaseModel):
    id: str = Field(
        description="Chunk id for read_chunks or read_neighbors.",
    )
    score: float = Field(
        description="Rerank score from 0 to 1; higher is more relevant.",
    )
    title: str = Field(
        description="Document title.",
    )
    snippet: str = Field(
        description="Short summary for triage; not citable.",
    )


class ChunkContent(FilterMeta):
    id: str = Field(
        description="Chunk id.",
    )
    content: str | None = Field(
        description="Full chunk text.",
    )


class DocumentChunks(BaseModel):
    title: str = Field(
        description="Document title.",
    )
    url: str = Field(
        description="Document link; cite it verbatim.",
    )
    document_meta: dict[str, Any] = Field(
        description="Metadata of the whole document; filtered_search values.",
    )
    chunks: list[ChunkContent] = Field(
        description="The chunks read from this document.",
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
    documents: list[DocumentChunks] = Field(
        description="The chunks read, grouped by document.",
    )


class DocumentFields(BaseModel):
    hint: str = Field(
        description="What to do next when nothing was found; otherwise empty.",
    )
    fields: dict[str, dict[str, int]] = Field(
        description="Field → its most common exact values → number of chunks.",
    )
