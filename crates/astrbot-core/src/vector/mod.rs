//! Exact float32 flat vector index with parallel L2 search.
//!
//! This module replaces the FAISS `IndexIDMap(IndexFlatL2)` used by AstrBot's
//! `EmbeddingStorage`. Requirements from the project owner:
//!
//!   * Retrieval results must be identical to FAISS (same ids, same order,
//!     similarity scores equal within float32 rounding).
//!   * No precision loss is acceptable, so no quantization is used here.
//!     Vectors are stored verbatim as `f32`, exactly like IndexFlatL2.
//!
//! Memory saved versus FAISS comes from dropping the C++ library, its SWIG
//! bindings and the `IndexIDMap` bookkeeping, not from lossy compression.
//!
//! `search` returns squared L2 distances, matching FAISS `IndexFlatL2` output
//! (AstrBot converts them with `1 - distance / 2`).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum VectorError {
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("id count mismatch: vectors={vectors}, ids={ids}")]
    IdCountMismatch { vectors: usize, ids: usize },
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("codec error: {0}")]
    Codec(#[from] bincode::Error),
}

/// One nearest-neighbour hit, mirroring FAISS `search()` output.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchResult {
    /// Squared L2 distance (smaller is closer), matching FAISS IndexFlatL2.
    pub distance: f32,
    /// External id supplied at insert time.
    pub id: i64,
}

/// Exact float32 flat index.
///
/// Layout: `vectors` is a flat row-major buffer of `len * dimension` f32 values,
/// `ids` is parallel to it. This is the same data FAISS keeps, minus the
/// C++ object overhead and the separate id map allocation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorIndex {
    dimension: usize,
    vectors: Vec<f32>,
    ids: Vec<i64>,
}

impl VectorIndex {
    /// Create an empty index for `dimension`-dimensional vectors.
    pub fn new(dimension: usize) -> Result<Self, VectorError> {
        if dimension == 0 {
            return Err(VectorError::DimensionMismatch {
                expected: 1,
                got: 0,
            });
        }
        Ok(Self {
            dimension,
            vectors: Vec::new(),
            ids: Vec::new(),
        })
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Append a batch of vectors. `vectors` is flat row-major `n * dimension`.
    pub fn add(&mut self, vectors: &[f32], ids: &[i64]) -> Result<(), VectorError> {
        if self.dimension == 0 || vectors.len() % self.dimension != 0 {
            return Err(VectorError::DimensionMismatch {
                expected: self.dimension,
                got: vectors.len(),
            });
        }
        let n = vectors.len() / self.dimension;
        if n != ids.len() {
            return Err(VectorError::IdCountMismatch {
                vectors: n,
                ids: ids.len(),
            });
        }
        if n == 0 {
            return Ok(());
        }
        self.vectors.extend_from_slice(vectors);
        self.ids.extend_from_slice(ids);
        Ok(())
    }

    /// Squared L2 distance between the query and vector at `index`.
    #[inline]
    fn distance_at(&self, index: usize, query: &[f32]) -> f32 {
        let base = index * self.dimension;
        let row = &self.vectors[base..base + self.dimension];
        let mut sum = 0.0f32;
        for (a, b) in row.iter().zip(query.iter()) {
            let diff = a - b;
            sum += diff * diff;
        }
        sum
    }

    /// Search the `k` nearest neighbours by squared L2 distance.
    ///
    /// Results are sorted ascending by distance, exactly like FAISS. Ties keep
    /// insertion order because the sort is stable and distances compare equal.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchResult>, VectorError> {
        if query.len() != self.dimension {
            return Err(VectorError::DimensionMismatch {
                expected: self.dimension,
                got: query.len(),
            });
        }
        if self.ids.is_empty() || k == 0 {
            return Ok(Vec::new());
        }

        let mut scored: Vec<SearchResult> = (0..self.ids.len())
            .into_par_iter()
            .map(|i| SearchResult {
                distance: self.distance_at(i, query),
                id: self.ids[i],
            })
            .collect();

        scored.sort_by(|a, b| {
            a.distance
                .partial_cmp(&b.distance)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(k);
        Ok(scored)
    }

    /// Remove vectors by external id. Rebuilds the buffer (rare operation).
    pub fn delete(&mut self, ids: &[i64]) -> Result<(), VectorError> {
        let remove: std::collections::HashSet<i64> = ids.iter().copied().collect();
        let dim = self.dimension;
        let mut new_vectors = Vec::with_capacity(self.vectors.len());
        let mut new_ids = Vec::with_capacity(self.ids.len());
        for i in 0..self.ids.len() {
            if !remove.contains(&self.ids[i]) {
                new_vectors.extend_from_slice(&self.vectors[i * dim..(i + 1) * dim]);
                new_ids.push(self.ids[i]);
            }
        }
        self.vectors = new_vectors;
        self.ids = new_ids;
        Ok(())
    }

    /// Persist with bincode.
    pub fn save(&self, path: &Path) -> Result<(), VectorError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let bytes = bincode::serialize(self)?;
        std::fs::write(path, bytes)?;
        Ok(())
    }

    /// Load a previously saved index.
    pub fn load(path: &Path) -> Result<Self, VectorError> {
        let bytes = std::fs::read(path)?;
        let index: Self = bincode::deserialize(&bytes)?;
        Ok(index)
    }

    /// Resident bytes of the vector/id payload.
    pub fn memory_bytes(&self) -> usize {
        self.vectors.len() * std::mem::size_of::<f32>() + self.ids.len() * std::mem::size_of::<i64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_and_search_order() {
        let mut idx = VectorIndex::new(3).unwrap();
        idx.add(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[10, 20]).unwrap();
        assert_eq!(idx.len(), 2);
        let res = idx.search(&[1.0, 0.0, 0.0], 2).unwrap();
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].id, 10);
        assert_eq!(res[0].distance, 0.0);
        assert!(res[1].distance > 0.0);
    }

    #[test]
    fn distances_match_manual_l2() {
        let mut idx = VectorIndex::new(2).unwrap();
        idx.add(&[0.0, 0.0, 3.0, 4.0], &[1, 2]).unwrap();
        let res = idx.search(&[0.0, 0.0], 2).unwrap();
        assert_eq!(res[0].id, 1);
        assert_eq!(res[0].distance, 0.0);
        // 3^2 + 4^2 = 25
        assert!((res[1].distance - 25.0).abs() < 1e-6);
    }

    #[test]
    fn dimension_mismatch_rejected() {
        let mut idx = VectorIndex::new(3).unwrap();
        assert!(idx.add(&[1.0, 2.0], &[1]).is_err());
        assert!(idx.search(&[1.0], 1).is_err());
    }

    #[test]
    fn delete_and_roundtrip() {
        let mut idx = VectorIndex::new(2).unwrap();
        idx.add(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 2, 3]).unwrap();
        idx.delete(&[2]).unwrap();
        assert_eq!(idx.len(), 2);

        let path = std::env::temp_dir().join(format!(
            "astrbot_vec_test_{}_{}.bin",
            std::process::id(),
            std::thread::current().name().unwrap_or("t")
        ));
        idx.save(&path).unwrap();
        let loaded = VectorIndex::load(&path).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded.dimension(), 2);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn memory_is_exact_float32() {
        let dim = 128usize;
        let n = 1000usize;
        let mut idx = VectorIndex::new(dim).unwrap();
        let v: Vec<f32> = (0..dim * n).map(|i| i as f32 * 0.001).collect();
        let ids: Vec<i64> = (0..n as i64).collect();
        idx.add(&v, &ids).unwrap();
        // Payload must be exactly n*dim*4 + n*8 bytes (no compression).
        assert_eq!(idx.memory_bytes(), n * dim * 4 + n * 8);
    }

    #[test]
    fn topk_matches_bruteforce() {
        let dim = 16usize;
        let n = 200usize;
        let mut idx = VectorIndex::new(dim).unwrap();
        let mut flat = Vec::with_capacity(dim * n);
        for i in 0..n {
            for d in 0..dim {
                flat.push(((i * 31 + d * 17) % 97) as f32 / 97.0);
            }
        }
        let ids: Vec<i64> = (0..n as i64).collect();
        idx.add(&flat, &ids).unwrap();

        let query: Vec<f32> = (0..dim).map(|d| (d as f32) / 16.0).collect();
        let got = idx.search(&query, 5).unwrap();

        let mut expected: Vec<(f32, i64)> = (0..n)
            .map(|i| {
                let mut sum = 0.0f32;
                for d in 0..dim {
                    let diff = flat[i * dim + d] - query[d];
                    sum += diff * diff;
                }
                (sum, i as i64)
            })
            .collect();
        expected.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        for (got_item, exp_item) in got.iter().zip(expected.iter()) {
            assert_eq!(got_item.id, exp_item.1);
            assert!((got_item.distance - exp_item.0).abs() < 1e-5);
        }
    }
}
