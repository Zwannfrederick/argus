//! In-memory metadata caches for `argusd` with strict invalidation:
//!   - GGUF layout cache keyed by `(canonical_path, file_len, mtime)` — auto-invalidates on file update.
//!   - LoRA adapter registry cache keyed by active `model_sig` + short TTL, explicitly invalidated on
//!     `POST /api/loras` and `POST /api/models/switch`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};

use argus_core::gguf::{inspect_gguf_layout, GgufLayout};
use serde_json::Value;

use crate::api::enrich_loras;

const LORA_CACHE_TTL: Duration = Duration::from_secs(15);

#[derive(Debug, Clone)]
struct CachedGguf {
    len: u64,
    mtime: Option<SystemTime>,
    layout: GgufLayout,
}

#[derive(Debug, Clone)]
struct CachedLoras {
    model_sig: String,
    fetched_at: Instant,
    adapters: Vec<Value>,
}

#[derive(Debug, Default)]
pub struct MetadataCache {
    gguf: HashMap<PathBuf, CachedGguf>,
    loras: Option<CachedLoras>,
    gguf_hits: AtomicU64,
    gguf_misses: u64,
    lora_hits: u64,
    lora_misses: u64,
}

impl MetadataCache {
    pub fn peek_fresh_gguf(&self, path: &Path) -> Option<GgufLayout> {
        let meta = fs::metadata(path).ok()?;
        let len = meta.len();
        let mtime = meta.modified().ok();
        let key = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let hit = self.gguf.get(&key)?;
        if hit.len == len && hit.mtime == mtime {
            self.gguf_hits.fetch_add(1, Ordering::Relaxed);
            return Some(hit.layout.clone());
        }
        None
    }

    pub fn insert_gguf(&mut self, path: &Path, layout: GgufLayout) {
        let Ok(meta) = fs::metadata(path) else {
            return;
        };
        let len = meta.len();
        let mtime = meta.modified().ok();
        let key = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        self.gguf_misses += 1;
        self.gguf.insert(key, CachedGguf { len, mtime, layout });
    }

    pub fn get_or_inspect_gguf(&mut self, path: &Path) -> Option<GgufLayout> {
        let meta = fs::metadata(path).ok()?;
        let len = meta.len();
        let mtime = meta.modified().ok();
        let key = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());

        if let Some(hit) = self.gguf.get(&key) {
            if hit.len == len && hit.mtime == mtime {
                self.gguf_hits.fetch_add(1, Ordering::Relaxed);
                return Some(hit.layout.clone());
            }
        }
        self.gguf_misses += 1;
        let layout = inspect_gguf_layout(&key, false).ok()?;
        self.gguf.insert(
            key,
            CachedGguf {
                len,
                mtime,
                layout: layout.clone(),
            },
        );
        Some(layout)
    }

    pub fn get_cached_loras(&mut self, model_sig: &str) -> Option<Vec<Value>> {
        if let Some(ref entry) = self.loras {
            if entry.model_sig == model_sig && entry.fetched_at.elapsed() < LORA_CACHE_TTL {
                self.lora_hits += 1;
                return Some(entry.adapters.clone());
            }
        }
        None
    }

    pub fn put_loras(&mut self, model_sig: String, raw: &Value) -> Vec<Value> {
        let enriched = enrich_loras(raw);
        self.lora_misses += 1;
        self.loras = Some(CachedLoras {
            model_sig,
            fetched_at: Instant::now(),
            adapters: enriched.clone(),
        });
        enriched
    }

    pub fn invalidate_loras(&mut self) {
        self.loras = None;
    }

    pub fn invalidate_all(&mut self) {
        self.gguf.clear();
        self.loras = None;
    }

    pub fn stats(&self) -> (u64, u64, u64, u64) {
        (
            self.gguf_hits.load(Ordering::Relaxed),
            self.gguf_misses,
            self.lora_hits,
            self.lora_misses,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::TempDir;

    fn minimal_gguf_bytes(block_count: u32) -> Vec<u8> {
        // Minimal valid GGUF v3 header with 2 KV entries: general.architecture="llama", llama.block_count=N
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&0u64.to_le_bytes()); // n_tensors
        buf.extend_from_slice(&2u64.to_le_bytes()); // n_kv

        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        write_str(&mut buf, "llama");

        write_str(&mut buf, "llama.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&block_count.to_le_bytes());
        buf
    }

    #[test]
    fn gguf_cache_hits_and_invalidates_on_file_update() {
        let tmp = TempDir::new().unwrap();
        let p = tmp.path().join("model.gguf");
        fs::write(&p, minimal_gguf_bytes(16)).unwrap();

        let mut cache = MetadataCache::default();
        let l1 = cache.get_or_inspect_gguf(&p).expect("first parse");
        assert_eq!(l1.block_count, 16);
        assert_eq!(cache.stats(), (0, 1, 0, 0));

        let l2 = cache.get_or_inspect_gguf(&p).expect("cache hit");
        assert_eq!(l2.block_count, 16);
        assert_eq!(cache.stats(), (1, 1, 0, 0));

        // Modify file size/content -> must invalidate automatically!
        let mut updated = minimal_gguf_bytes(24);
        updated.extend_from_slice(&[0u8; 32]);
        fs::write(&p, updated).unwrap();
        let l3 = cache
            .get_or_inspect_gguf(&p)
            .expect("re-parse after update");
        assert_eq!(l3.block_count, 24);
        assert_eq!(cache.stats(), (1, 2, 0, 0));
    }

    #[test]
    fn lora_cache_invalidates_on_model_switch_and_explicit_clear() {
        let mut cache = MetadataCache::default();
        let raw = json!([{"id": 0, "path": "/loras/a.gguf", "scale": 1.0}]);
        cache.put_loras("model_a".into(), &raw);

        assert!(cache.get_cached_loras("model_a").is_some());
        assert!(cache.get_cached_loras("model_b").is_none());

        cache.invalidate_loras();
        assert!(cache.get_cached_loras("model_a").is_none());
    }
}
