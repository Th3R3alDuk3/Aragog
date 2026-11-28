from hashlib import sha256

from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.types import DoclingDocument
from fastmcp.utilities.logging import get_logger
from haystack import Document, component

logger = get_logger(__name__)


@component
class DoclingHybridChunker:

    def __init__(self,
        tokenizer: str,
        max_tokens: int,
    ) -> None:
        self._chunker = HybridChunker(
            tokenizer=HuggingFaceTokenizer.from_pretrained(tokenizer, max_tokens))

    @component.output_types(documents=list[Document])
    def run(self,
        documents: list[Document],
    ) -> dict[str, list[Document]]:

        all_chunks: list[Document] = []

        for document in documents:

            docling_document = DoclingDocument.model_validate_json(document.content)

            chunks = list(self._chunker.chunk(docling_document))
            total_chunks = len(chunks)

            for chunk_index, chunk in enumerate(chunks):

                page_number = min((
                    doc_item_prov.page_no
                    for doc_item in chunk.meta.doc_items
                    for doc_item_prov in doc_item.prov
                ), default=None)

                content_types = sorted({
                    doc_item.label.value
                    for doc_item in chunk.meta.doc_items
                })

                content = self._chunker.contextualize(chunk)

                all_chunks.append(Document(
                    # 64 bits: collision-free, short for the agent to copy
                    id=sha256(
                        f"{document.meta['source']}:{chunk_index}:{content}".encode()
                    ).hexdigest()[:16],
                    content=content,
                    meta={
                        **document.meta,
                        "page_number": page_number,
                        "content_types": content_types,
                        "chunk_index": chunk_index,
                        "total_chunks": total_chunks,
                    },
                ))

        logger.info(f"DoclingHybridChunker: {len(documents)} doc(s) "
            f"→ {len(all_chunks)} chunk(s)")
        return {"documents": all_chunks}
