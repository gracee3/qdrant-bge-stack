# Manifest Contract (respkit Chunk JSONL)

The ingestion flow expects one JSON object per line (JSONL). Each row represents a chunk.

Required fields:

```json
{
  "doc_id": "string",
  "chunk_id": "string",
  "chunk_index": 1,
  "source_path": "/absolute/path/file.pdf",
  "title": "Example title",
  "document_type": "motion",
  "date": "YYYY-MM-DD",
  "tags": ["retaliation", "janney"],
  "entities": ["DCPS", "Janney"],
  "canonical_text": "chunk content used for retrieval",
  "display_excerpt": "short excerpt for display",
  "char_start": 0,
  "char_end": 1200,
  "metadata": {
    "sha256": "..."
  }
}
```

Validation behavior:

- `chunk_id`, `doc_id`, and `source_path` must be non-empty strings.
- `canonical_text` is required and must be non-empty.
- Duplicate `chunk_id` values fail the ingest command before any qdrant writes.
- `metadata` is optional, but if present must be a JSON object.

The loader currently builds retrieval text as:

- title, doc id, chunk id, source, type, date
- tags and entities when present
- `Chunk Content:` + `canonical_text`

You can override field names with `id_field` and `text_field` in
`configs/app/ingest.toml` when needed.
