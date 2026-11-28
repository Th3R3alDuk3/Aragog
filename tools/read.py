from typing import Annotated

from fastmcp import Context
from fastmcp.tools import tool
from haystack import Document
from mcp.types import ToolAnnotations
from pydantic import Field
from qdrant_client.http.models import (
    Condition,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
)

from config import settings
from schemas.results import ChunkContent, DocumentChunks, ReadResult


def _read_response(
    documents: list[Document],
    no_match_hint: str = (
        "No chunks found. Pass the full ids exactly as returned by a search."
    ),
) -> ReadResult:

    # title, url and document metadata once per document, not per chunk
    grouped: dict[str, DocumentChunks] = {}

    for document in documents:

        version = document.meta["hash"]
        if version not in grouped:
            grouped[version] = DocumentChunks(
                title=document.meta["title"],
                url=document.meta["url"],
                document_meta=document.meta["document_meta"],
                chunks=[],
            )
        grouped[version].chunks.append(ChunkContent.model_validate({
            **document.meta,
            "id": document.id,
            "content": document.content,
        }))

    return ReadResult(
        hint="" if grouped else no_match_hint,
        documents=list(grouped.values()),
    )


@tool(
    name="read_chunks",
    title="Read chunks",
    description=(
        "Read chunks in full by id. Returns them grouped by document, each "
        "with its title, link to cite and metadata, and every chunk's text "
        "with the keywords, entities and dates for `filtered_search`."
    ),
    annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
    timeout=settings.tool_timeout,
)
async def read_chunks(
    ctx: Context,
    chunk_ids: Annotated[list[str], Field(
        min_length=1, max_length=5,
        description="Ids from search hits, at most 5.",
    )],
) -> ReadResult:

    document_store = ctx.lifespan_context["document_store"]

    documents = await document_store.get_documents_by_id_async(chunk_ids)

    return _read_response(documents)


@tool(
    name="read_neighbors",
    title="Read surrounding chunks",
    description=(
        "Read the chunks before and after the given ones in their document, "
        "in document order — context around a hit already read; the given "
        "chunks are not repeated. Returns the same shape as `read_chunks`."
    ),
    annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
    timeout=settings.tool_timeout,
)
async def read_neighbors(
    ctx: Context,
    chunk_ids: Annotated[list[str], Field(
        min_length=1, max_length=3,
        description="Ids of chunks already read, at most 3; call again for more.",
    )],
    window: Annotated[int, Field(
        ge=1, le=2,
        default=1,
        description="Chunks before and after each id.",
    )],
) -> ReadResult:

    document_store = ctx.lifespan_context["document_store"]

    seeds = await document_store.get_documents_by_id_async(chunk_ids)

    if not seeds:
        return _read_response([])

    conditions: list[Condition] = []

    for seed in seeds:

        index = seed.meta["chunk_index"]
        conditions.append(Filter(must=[
            FieldCondition(
                key="meta.hash",
                match=MatchValue(value=seed.meta["hash"]),
            ),
            FieldCondition(
                key="meta.chunk_index",
                match=MatchAny(any=[
                    neighbor
                    for neighbor in range(index - window, index + window + 1)
                    if 0 <= neighbor < seed.meta["total_chunks"]
                ]),
            ),
        ]))

    neighbors = await document_store.filter_documents_async(
        filters=Filter(
            should=conditions,
            must_not=[FieldCondition(
                key="id",
                match=MatchAny(any=[seed.id for seed in seeds]),
            )],
        ))

    neighbors.sort(key=lambda document: (
        document.meta["hash"],
        document.meta["chunk_index"],
    ))

    return _read_response(neighbors, no_match_hint=(
        "The given chunks have no neighbors: each is a whole document."
    ))
