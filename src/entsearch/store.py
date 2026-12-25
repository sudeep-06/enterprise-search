"""Qdrant storage: one collection with a dense and a sparse named vector per chunk."""

from __future__ import annotations

import uuid

from qdrant_client import QdrantClient, models

from .config import Settings
from .models import Chunk, RetrievedChunk

DENSE = "dense"
SPARSE = "sparse"
_NS = uuid.UUID("8f0e2b1a-6f3f-4c4a-9c1d-2f0a6b7c8d90")


def chunk_point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))


class ChunkStore:
    def __init__(self, settings: Settings) -> None:
        self.collection = settings.qdrant_collection
        self.is_local = not settings.qdrant_url
        if settings.qdrant_url:
            self.client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
        else:
            # Embedded mode: one process at a time holds the directory lock.
            settings.collections_dir.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(settings.collections_dir))

    # --- schema ------------------------------------------------------------
    def ensure_collection(self, dim: int, *, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if exists:
            info = self.client.get_collection(self.collection)
            current = info.config.params.vectors[DENSE].size  # type: ignore[index]
            if current != dim:
                raise RuntimeError(
                    f"collection '{self.collection}' has dim {current}, embedder has {dim}. "
                    "Re-ingest with --recreate."
                )
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams()},
        )
        if not self.is_local:
            # Payload indexes only matter on a Qdrant server; local mode ignores them.
            for field in ("doc_id", "source_type"):
                self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection, exact=True).count

    def source_types(self) -> list[str]:
        """Distinct source types in the collection, for UI filters."""
        if not self.client.collection_exists(self.collection):
            return []
        try:
            result = self.client.facet(self.collection, key="source_type", limit=50)
            hits = getattr(result, "hits", []) or []
            values = {str(getattr(hit, "value", "")).strip() for hit in hits}
            return sorted(v for v in values if v)
        except Exception:  # noqa: BLE001 - facet is optional; local stores may not support it
            return []

    # --- writes ------------------------------------------------------------
    def upsert(
        self,
        chunks: list[Chunk],
        dense: list[list[float]],
        sparse: list[models.SparseVector],
        batch_size: int = 128,
    ) -> None:
        points = [
            models.PointStruct(
                id=chunk_point_id(chunk.chunk_id),
                vector={DENSE: dense[i], SPARSE: sparse[i]},
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "chunk_index": chunk.index,
                    "source_type": chunk.source_type,
                    "title": chunk.title,
                    "text": chunk.text,
                    "acl": chunk.acl,
                },
            )
            for i, chunk in enumerate(chunks)
        ]
        for start in range(0, len(points), batch_size):
            self.client.upsert(self.collection, points=points[start : start + batch_size], wait=True)

    # --- reads -------------------------------------------------------------
    def _filter(
        self, source_types: list[str] | None, groups: list[str] | None = None
    ) -> models.Filter:
        """Build the query filter. `groups=None` means no access filter (admin)."""
        must: list[models.Condition] = []
        if source_types:
            must.append(
                models.FieldCondition(key="source_type", match=models.MatchAny(any=source_types))
            )
        if groups is not None:
            # A caller with no groups matches nothing; MatchAny needs at least one value.
            must.append(
                models.FieldCondition(
                    key="acl", match=models.MatchAny(any=groups or ["__no_access__"])
                )
            )
        return models.Filter(must=must)

    def _to_chunk(self, point: models.ScoredPoint, score: float) -> RetrievedChunk:
        payload = point.payload or {}
        return RetrievedChunk(
            chunk_id=str(payload.get("chunk_id", point.id)),
            doc_id=str(payload.get("doc_id", "")),
            text=str(payload.get("text", "")),
            title=str(payload.get("title", "")),
            source_type=str(payload.get("source_type", "")),
            score=score,
            chunk_index=int(payload.get("chunk_index", 0) or 0),
            acl=[str(g) for g in (payload.get("acl") or [])],
        )

    def search_dense(
        self,
        vector: list[float],
        limit: int,
        source_types: list[str] | None = None,
        groups: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        hits = self.client.query_points(
            self.collection,
            query=vector,
            using=DENSE,
            limit=limit,
            query_filter=self._filter(source_types, groups),
            with_payload=True,
        ).points
        return [self._to_chunk(hit, hit.score) for hit in hits]

    def search_sparse(
        self,
        vector: models.SparseVector,
        limit: int,
        source_types: list[str] | None = None,
        groups: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        hits = self.client.query_points(
            self.collection,
            query=vector,
            using=SPARSE,
            limit=limit,
            query_filter=self._filter(source_types, groups),
            with_payload=True,
        ).points
        return [self._to_chunk(hit, hit.score) for hit in hits]

    def search_hybrid(
        self,
        dense: list[float],
        sparse: models.SparseVector,
        limit: int,
        source_types: list[str] | None = None,
        groups: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Both branches in one round trip; Qdrant fuses them with reciprocal rank fusion."""
        query_filter = self._filter(source_types, groups)
        fused = self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(query=dense, using=DENSE, limit=limit, filter=query_filter),
                models.Prefetch(query=sparse, using=SPARSE, limit=limit, filter=query_filter),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
            query_filter=query_filter,
        ).points
        return [self._to_chunk(hit, hit.score) for hit in fused]

    def get_document(self, doc_id: str, limit: int = 500) -> list[RetrievedChunk]:
        """Every chunk of one document, ordered by chunk index."""
        points, _ = self.client.scroll(
            self.collection,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            ),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        chunks = [self._to_chunk(point, 0.0) for point in points]
        return sorted(chunks, key=lambda chunk: chunk.chunk_index)

    def close(self) -> None:
        self.client.close()
