CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  title text NOT NULL,
  collection text NOT NULL CHECK (collection IN ('stories', 'uploads')),
  source_type text NOT NULL CHECK (source_type IN ('txt', 'docx', 'doc', 'pdf')),
  filename text NOT NULL,
  sha256 text NOT NULL UNIQUE,
  metadata jsonb NOT NULL DEFAULT '{}',
  status text NOT NULL DEFAULT 'pending'
    CHECK (status IN ('pending', 'processing', 'ready', 'failed')),
  error text,
  page_count int,
  char_count int,
  chunk_count int NOT NULL DEFAULT 0,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE chunks (
  id bigserial PRIMARY KEY,
  document_id uuid NOT NULL REFERENCES documents ON DELETE CASCADE,
  chunk_index int NOT NULL,
  text text NOT NULL,
  page_start int,
  page_end int,
  char_start int NOT NULL,
  char_end int NOT NULL,
  token_estimate int NOT NULL,
  embedding vector(768),
  embedding_model text,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (document_id, chunk_index)
);

CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops);
