//! The chunk caches: one per pyramid and one shared by all, kept under a byte limit.

#[allow(unused_imports)]
use super::*;

/// Process-wide decoded chunk cache key: `(pyramid_id, level, chunk index)`.
pub(super) type GlobalChunkKey = (u64, usize, Vec<usize>);

/// Single shared RAM cache across every open [`Pyramid`], bounded by
/// [`lucem_core::memory::ram_memory_limit`] (least recently used dropped first; any single chunk
/// larger than a quarter of the budget is bypassed so total RAM never exceeds the limit).
#[derive(Default)]
pub(super) struct GlobalChunkCacheState {
    pub(super) map: HashMap<GlobalChunkKey, CachedChunk>,
    pub(super) bytes: usize,
    pub(super) clock: u64,
}

pub(super) static GLOBAL_CHUNK_CACHE: std::sync::LazyLock<Mutex<GlobalChunkCacheState>> =
    std::sync::LazyLock::new(Default::default);
pub(super) static NEXT_PYRAMID_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Decoded chunk cache handle for one [`Pyramid`], backed by [`GLOBAL_CHUNK_CACHE`].
#[derive(Debug)]
pub(super) struct ChunkCache {
    pub(super) pyramid_id: u64,
}

impl Default for ChunkCache {
    fn default() -> Self {
        Self { pyramid_id: NEXT_PYRAMID_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) }
    }
}

/// Acquires `m` without ever calling `Atomics.wait` on the `wasm32` browser main thread.
#[inline]
pub(super) fn lock_cache<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    #[cfg(target_family = "wasm")]
    {
        loop {
            match m.try_lock() {
                Ok(g) => return g,
                Err(std::sync::TryLockError::Poisoned(p)) => return p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => core::hint::spin_loop(),
            }
        }
    }
    #[cfg(not(target_family = "wasm"))]
    {
        m.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Drop for ChunkCache {
    fn drop(&mut self) {
        let mut c = lock_cache(&GLOBAL_CHUNK_CACHE);
        let pid = self.pyramid_id;
        let mut freed = 0usize;
        c.map.retain(|k, v| {
            if k.0 == pid {
                freed += v.0.len() * 4;
                false
            } else {
                true
            }
        });
        c.bytes = c.bytes.saturating_sub(freed);
    }
}

impl ChunkCache {
    pub(super) fn get(&self, key: &(usize, Vec<usize>)) -> Option<Arc<Vec<f32>>> {
        let mut c = lock_cache(&GLOBAL_CHUNK_CACHE);
        c.clock += 1;
        let clock = c.clock;
        c.map.get_mut(&(self.pyramid_id, key.0, key.1.clone())).map(|e| {
            e.1 = clock;
            e.0.clone()
        })
    }

    pub(super) fn put(&self, key: (usize, Vec<usize>), data: Arc<Vec<f32>>) {
        let limit = lucem_core::memory::ram_memory_limit().max(CHUNK_CACHE_BYTES);
        let entry_bytes = data.len() * 4;
        // Guarantee: never store a single entry over a quarter of the RAM budget.
        if entry_bytes > limit / 4 {
            return;
        }
        let mut c = lock_cache(&GLOBAL_CHUNK_CACHE);
        let gkey = (self.pyramid_id, key.0, key.1);
        if let Some(old) = c.map.remove(&gkey) {
            c.bytes = c.bytes.saturating_sub(old.0.len() * 4);
        }
        // Make room BEFORE inserting so total never exceeds limit.
        while c.bytes.saturating_add(entry_bytes) > limit {
            let Some(oldest) = c.map.iter().min_by_key(|(_, e)| e.1).map(|(k, _)| k.clone()) else { break };
            if let Some(e) = c.map.remove(&oldest) {
                c.bytes = c.bytes.saturating_sub(e.0.len() * 4);
            }
        }
        c.clock += 1;
        let clock = c.clock;
        c.bytes += entry_bytes;
        c.map.insert(gkey, (data, clock));
    }
}
