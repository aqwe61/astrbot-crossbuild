//! BM25 sparse index backed by tantivy's on-disk index.
//!
//! Replaces the Python `rank_bm25` fallback which tokenizes the ENTIRE corpus
//! into RAM. With tantivy, only the mmap'd postings and dictionary stay resident.
//! Tokenization stays in Python (Chinese stopwords / jieba semantics preserved);
//! Rust receives pre-tokenized terms as strings.

use serde::{Deserialize, Serialize};
use std::path::Path;
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::{IndexRecordOption, Schema, TextFieldIndexing, TextOptions, Value, STORED, TEXT};
use tantivy::{doc, Index, ReloadPolicy};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SparseError {
    #[error("tantivy error: {0}")]
    Tantivy(#[from] tantivy::TantivyError),
    #[error("query parse error: {0}")]
    Query(#[from] tantivy::query::QueryParserError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparseHit {
    pub chunk_id: String,
    pub score: f32,
}

/// Disk-backed BM25 index. One instance per knowledge base.
pub struct Bm25Index {
    index: Index,
    schema: Schema,
    chunk_id_field: tantivy::schema::Field,
    text_field: tantivy::schema::Field,
}

impl Bm25Index {
    /// Open (or create) an index at `path`.
    pub fn open(path: &Path) -> Result<Self, SparseError> {
        let mut schema_builder = Schema::builder();
        // chunk_id: stored verbatim (STRING-like, not tokenized)
        let chunk_id_field = schema_builder.add_text_field(
            "chunk_id",
            TextOptions::default()
                .set_stored()
                .set_indexing_options(
                    TextFieldIndexing::default()
                        .set_tokenizer("raw")
                        .set_index_option(IndexRecordOption::Basic),
                ),
        );
        // text: tokenized, already-space-separated terms from Python.
        let text_field = schema_builder.add_text_field("text", TEXT | STORED);
        let schema = schema_builder.build();

        // A directory can exist but be empty (e.g. tempfile.mkdtemp). Only
        // reopen when meta.json is present; otherwise create a fresh index.
        let is_existing_index = path.join("meta.json").is_file();
        let index = if is_existing_index {
            Index::open_in_dir(path)?
        } else {
            std::fs::create_dir_all(path)?;
            Index::create_in_dir(path, schema.clone())?
        };

        Ok(Self {
            index,
            schema,
            chunk_id_field,
            text_field,
        })
    }

    /// Add documents. `docs` is a list of (chunk_id, pre-tokenized text).
    /// Pre-tokenized text should have terms joined by spaces, e.g. "你好 世界".
    pub fn add_documents(&mut self, docs: Vec<(String, String)>) -> Result<(), SparseError> {
        if docs.is_empty() {
            return Ok(());
        }
        let mut writer = self.index.writer(64_000_000)?;
        for (chunk_id, text) in docs {
            writer.add_document(doc! {
                self.chunk_id_field => chunk_id,
                self.text_field => text,
            })?;
        }
        writer.commit()?;
        Ok(())
    }

    /// Search with pre-tokenized query terms joined by spaces.
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<SparseHit>, SparseError> {
        let reader = self.index.reader_builder().reload_policy(ReloadPolicy::OnCommitWithDelay).try_into()?;
        let searcher = reader.searcher();
        let query_parser = QueryParser::for_index(&self.index, vec![self.text_field]);
        let parsed = query_parser.parse_query(query)?;
        let top_docs = searcher.search(&parsed, &TopDocs::with_limit(limit))?;

        let mut hits = Vec::with_capacity(top_docs.len());
        for (score, doc_address) in top_docs {
            let retrieved = searcher.doc::<tantivy::TantivyDocument>(doc_address)?;
            let chunk_id = retrieved
                .get_first(self.chunk_id_field)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            hits.push(SparseHit {
                chunk_id,
                score,
            });
        }
        Ok(hits)
    }

    /// Number of indexed documents.
    pub fn doc_count(&self) -> Result<usize, SparseError> {
        let reader = self.index.reader_builder().try_into()?;
        Ok(reader.searcher().num_docs() as usize)
    }

    /// Expose schema field IDs for advanced callers (unused by PyO3 layer).
    pub fn fields(&self) -> (tantivy::schema::Field, tantivy::schema::Field) {
        (self.chunk_id_field, self.text_field)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_search_count() {
        let dir = std::env::temp_dir().join(format!("astrbot_bm25_test_{}", std::process::id()));
        let mut idx = Bm25Index::open(&dir).unwrap();
        idx.add_documents(vec![
            ("c1".into(), "你好 世界 测试".into()),
            ("c2".into(), "另一个 文档 内容".into()),
        ])
        .unwrap();
        assert_eq!(idx.doc_count().unwrap(), 2);
        let hits = idx.search("你好", 5).unwrap();
        assert!(!hits.is_empty());
        // chunk_id must round-trip through the stored field.
        assert_eq!(hits[0].chunk_id, "c1");
        let _ = std::fs::remove_dir_all(dir);
    }
}
