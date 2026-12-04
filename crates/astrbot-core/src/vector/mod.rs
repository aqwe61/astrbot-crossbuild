//! SQ8-quantized vector index with parallel brute-force L2 search.
//!
//! Design decision (2026-12-04): we deliberately use SQ8 quantization plus
//! rayon-parallel brute-force search instead of HNSW. Rationale:
//!   * Pure Rust, no C++ toolchain -> builds on resource-constrained FreeBSD.
//!   * SQ8 cuts vector memory by 4x (float32 -> uint8 per dimension).
//!   * At <=100k chunks, parallel L2 scan is fast enough (<10ms on 5 cores).
//!   * No extra graph structure memory (HNSW needs M*N links).
//! A HNSW backend can be added later behind the same `VectorIndex` trait
//! without touching callers.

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

/// Result of a nearest-neighbour query, mirroring FAISS `search()` output.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchResult {
    /// L2 squared distance (smaller is closer), matching FAISS IndexFlatL2.
    pub distance: f32,
    /// Original external id supplied at insert time.
    pub id: i64,
}

/// SQ8-quantized flat vector index.
///
/// Memory layout per vector: `dim` bytes (quantized) instead of `dim * 4`.
/// Each dimension keeps global min/max for dequantization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorIndex {
    dimension: usize,
    /// Flattened quantized vectors: `len * dimension` bytes.
    codes: Vec<u8>,
    /// External ids parallel to vectors.
    ids: Vec<i64>,
    /// Per-dimension float ranges for dequantization.
    ranges: Vec<(f32, f32)>,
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
            codes: Vec::new(),
            ids: Vec::new(),
            ranges: vec![(0.0, 1.0); dimension],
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

    /// Add a batch of float vectors and their external ids.
    ///
    /// `vectors` is a flat slice of `n * dimension` f32 values.
    pub fn add(&mut self, vectors: &[f32], ids: &[i64]) -> Result<(), VectorError> {
        if vectors.len() % self.dimension != 0 {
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

        // First batch defines per-dimension ranges; later batches clamp into
        // them to keep quantization stable (avoids re-quantizing all vectors).
        if self.ids.is_empty() {
            for d in 0..self.dimension {
                let mut min = f32::INFINITY;
                let mut max = f32::NEG_INFINITY;
                for i in 0..n {
                    let v = vectors[i * self.dimension + d];
                    if v < min {
                        min = v;
                    }
                    if v > max {
                        max = v;
                    }
                }
                // Guard against degenerate range (all equal values).
                if (max - min).abs() < f32::EPSILON {
                    max = min + 1.0;
                }
                self.ranges[d] = (min, max);
            }
        }

        for i in 0..n {
            let base = i * self.dimension;
            for d in 0..self.dimension {
                let (min, max) = self.ranges[d];
                let v = vectors[base + d].clamp(min, max);
                let q = ((v - min) / (max - min) * 255.0).round() as u8;
                self.codes.push(q);
            }
            self.ids.push(ids[i]);
        }
        Ok(())
    }

    /// Dequantize one vector into an owned `Vec<f32>`.
    fn dequantize(&self, index: usize) -> Vec<f32> {
        let base = index * self.dimension;
        (0..self.dimension)
            .map(|d| {
                let (min, max) = self.ranges[d];
                min + (self.codes[base + d] as f32 / 255.0) * (max - min)
            })
            .collect()
    }

    /// Query the `k` nearest vectors by squared L2 distance.
    ///
    /// Runs in parallel via rayon. Returns results sorted ascending by distance.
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

        let dim = self.dimension;
        // Dequantize query into the same scale for fair comparison.
        let q: Vec<f32> = query
            .iter()
            .enumerate()
            .map(|(d, &v)| {
                let (min, max) = self.ranges[d];
                v.clamp(min, max)
            })
            .collect();

        let mut scored: Vec<SearchResult> = (0..self.ids.len())
            .into_par_iter()
            .map(|i| {
                let vec = self.dequantize(i);
                let mut sum = 0.0f32;
                for d in 0..dim {
                    let diff = vec[d] - q[d];
                    sum += diff * diff;
                }
                SearchResult {
                    distance: sum,
                    id: self.ids[i],
                }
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

    /// Delete vectors by external id. Rebuilds storage (rare operation).
    pub fn delete(&mut self, ids: &[i64]) -> Result<(), VectorError> {
        let remove: std::collections::HashSet<i64> = ids.iter().copied().collect();
        let mut new_codes = Vec::with_capacity(self.codes.len());
        let mut new_ids = Vec::with_capacity(self.ids.len());
        for i in 0..self.ids.len() {
            if !remove.contains(&self.ids[i]) {
                new_codes.extend_from_slice(
                    &self.codes[i * self.dimension..(i + 1) * self.dimension],
                );
                new_ids.push(self.ids[i]);
            }
        }
        self.codes = new_codes;
        self.ids = new_ids;
        Ok(())
    }

    /// Persist to disk with bincode.
    pub fn save(&self, path: &Path) -> Result<(), VectorError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let bytes = bincode::serialize(self)?;
        std::fs::write(path, bytes)?;
        Ok(())
    }

    /// Load from disk.
    pub fn load(path: &Path) -> Result<Self, VectorError> {
        let bytes = std::fs::read(path)?;
        let index: Self = bincode::deserialize(&bytes)?;
        Ok(index)
    }

    /// Approximate resident memory of vector data in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.codes.len() + self.ids.len() * 8 + self.ranges.len() * 8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_and_search() {
        let mut idx = VectorIndex::new(3).unwrap();
        idx.add(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[10, 20]).unwrap();
        assert_eq!(idx.len(), 2);
        let res = idx.search(&[1.0, 0.0, 0.0], 2).unwrap();
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].id, 10);
        assert!(res[0].distance < res[1].distance);
    }

    #[test]
    fn dimension_mismatch() {
        let mut idx = VectorIndex::new(3).unwrap();
        assert!(idx.add(&[1.0, 2.0], &[1]).is_err());
        assert!(idx.search(&[1.0], 1).is_err());
    }

    #[test]
    fn delete_and_save_load() {
        let mut idx = VectorIndex::new(2).unwrap();
        idx.add(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 2, 3]).unwrap();
        idx.delete(&[2]).unwrap();
        assert_eq!(idx.len(), 2);
        let dir = std::env::temp_dir();
        let path = dir.join("astrbot_sq8_test.bin");
        idx.save(&path).unwrap();
        let loaded = VectorIndex::load(&path).unwrap();
        assert_eq!(loaded.len(), 2);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn memory_reduced() {
        let mut idx = VectorIndex::new(128).unwrap();
        let v: Vec<f32> = (0..128 * 1000).map(|i| i as f32 * 0.001).collect();
        let ids: Vec<i64> = (0..1000).collect();
        idx.add(&v, &ids).unwrap();
        // Raw f32 would be 128*1000*4 = 512000 bytes; SQ8 <= 128000 + overhead.
        assert!(idx.memory_bytes() < 200_000);
    }
}
