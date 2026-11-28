from asyncio import Semaphore
from collections.abc import AsyncIterator

from fastmcp import FastMCP
from fastmcp.server.auth.providers.jwt import JWTVerifier
from fastmcp.server.dependencies import get_access_token
from fastmcp.server.lifespan import lifespan as composable_lifespan
from fastmcp.server.middleware.rate_limiting import RateLimitingMiddleware
from fastmcp.server.middleware.timing import DetailedTimingMiddleware

from config import settings
from pipelines._factories import build_document_store, build_qdrant_client
from pipelines.retrieval import (
    build_dense_retrieval_pipeline,
    build_hybrid_retrieval_pipeline,
    build_sparse_retrieval_pipeline,
)
from tools import TOOLS


#-----------------------------------------------------
# Server
#-----------------------------------------------------


@composable_lifespan
async def lifespan(server: FastMCP) -> AsyncIterator[dict]:

    document_store = build_document_store()
    qdrant_client = build_qdrant_client()
    dense_pipeline = build_dense_retrieval_pipeline(document_store)
    sparse_pipeline = build_sparse_retrieval_pipeline(document_store)
    hybrid_pipeline = build_hybrid_retrieval_pipeline(document_store)

    try:
        yield {
            "document_store": document_store,
            "qdrant_client": qdrant_client,
            "dense_pipeline": dense_pipeline,
            "sparse_pipeline": sparse_pipeline,
            "hybrid_pipeline": hybrid_pipeline,
            "search_limiter": Semaphore(settings.search_max_concurrency),
        }
    finally:

        await document_store.close_async()
        await qdrant_client.close()
        await dense_pipeline.close_async()
        await sparse_pipeline.close_async()
        await hybrid_pipeline.close_async()


mcp = FastMCP(
    name="A-RAG-OG",
    instructions=(
        "A-RAG-OG searches and reads a document knowledge base.\n"
        "1. Search: start with `keyword_and_semantic_search`, or `exact_search` "
        "for quoted wording, codes, identifiers, § references or names. Split "
        "complex questions into several searches; for documents with given "
        "metadata use `filtered_search` with values from "
        "`list_document_fields`. If hits are weak, reformulate or retry with "
        f"{settings.sparse_embedding_language.title()} keywords (keyword "
        "search matches only that language). Use `keyword_search` and "
        "`semantic_search` only when the default drifts. Stop searching once "
        "searches return only hits you have already seen.\n"
        "2. Read: hits are ids with snippets for triage only. Read promising "
        "ones with `read_chunks` before answering, and `read_neighbors` for "
        "context around them. Every result stays in the chat, so read only "
        "what you need and never a chunk whose text is still there.\n"
        "3. Answer: only from chunks read in full. If they do not cover the "
        "question, say so — after at least one reformulated search whose hits "
        "you read.\n"
        "4. Cite: each source with title and link — the document's `url` from "
        "a read, verbatim and in full; a shortened or rewritten link points "
        "nowhere."
    ),
    auth=JWTVerifier(
        jwks_uri=settings.jwt_jwks_uri,
        issuer=settings.jwt_issuer,
        algorithm="RS256",
    ),
    lifespan=lifespan,
    middleware=[
        DetailedTimingMiddleware(),
        RateLimitingMiddleware(
            max_requests_per_second=settings.rate_limit_rps,
            burst_capacity=settings.rate_limit_burst,
            # Keycloak access tokens carry the user in the `sub` claim
            get_client_id=lambda context: (
                token.claims.get("sub", "anonymous")
                if (token := get_access_token()) else "anonymous"
            ),
        ),
    ],
    tools=TOOLS,
    mask_error_details=True,
)


if __name__ == "__main__":
    mcp.run(
        host="0.0.0.0",
        port=8000,
        transport="http",
        # no session state, so any replica can serve any request
        stateless_http=True,
        # the banner checks pypi.org for updates on every start
        show_banner=False,
    )
