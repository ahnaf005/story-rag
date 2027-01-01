-- Word search, used together with the embeddings (see app/rag/retrieve.py).
ALTER TABLE chunks ADD COLUMN words tsvector
  GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;
CREATE INDEX ON chunks USING gin (words);
