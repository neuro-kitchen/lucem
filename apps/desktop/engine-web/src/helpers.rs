//! The engine's side of kitchen-web's helpers (`helpers.js`): after each region it reads, the
//! chunks around it go first in line (the newest view first); a helper takes the next one with
//! its file or address and decoding, and its values come back into the image's decoded chunks.
//! What no helper did, a read decodes itself.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use lucem::io::{ChunkJob, ChunkSlot, Pyramid};

/// At most this many chunks wait (the oldest views' dropped first).
const MAX_QUEUED: usize = 512;

/// Chunks waiting for a helper, and those handed out.
#[derive(Default)]
pub(crate) struct Helpers {
    queue: VecDeque<(String, ChunkJob)>,
    out: HashMap<u32, (String, ChunkSlot)>,
    next: u32,
}

impl Helpers {
    /// The chunks near a region of image `path` just read, first in line.
    pub(crate) fn near(&mut self, path: &str, jobs: Vec<ChunkJob>) {
        for job in jobs.into_iter().rev() {
            let waiting = self.queue.iter().any(|(p, j)| p == path && j.slot == job.slot);
            let handed = self.out.values().any(|(p, s)| p == path && *s == job.slot);
            if !waiting && !handed {
                self.queue.push_front((path.to_string(), job));
            }
        }
        self.queue.truncate(MAX_QUEUED);
    }

    /// The next chunk to decode, with its id: of an image still open, not decoded meanwhile.
    pub(crate) fn next(&mut self, open: &HashMap<String, Arc<Pyramid>>) -> Option<(u32, String, ChunkJob)> {
        while let Some((path, job)) = self.queue.pop_front() {
            if open.get(&path).is_none_or(|p| p.has_chunk(&job.slot)) {
                continue;
            }
            self.next = self.next.wrapping_add(1);
            self.out.insert(self.next, (path.clone(), job.slot.clone()));
            return Some((self.next, path, job));
        }
        None
    }

    /// Where chunk `id`'s values go (it is no longer out).
    pub(crate) fn take(&mut self, id: u32) -> Option<(String, ChunkSlot)> {
        self.out.remove(&id)
    }

    /// Nothing waits or is out (the files changed).
    pub(crate) fn clear(&mut self) {
        self.queue.clear();
        self.out.clear();
    }
}
