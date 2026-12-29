use crate::memory::MemoryStore;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicI64, AtomicU64, Ordering},
};

/// In-process session state for native `serve-proxy`. Withdrawal never shares a lock with
/// upstream LLM forwarding: only brief `MemoryStore` mutex sections on the withdraw path.
pub struct ProxySessionState {
    pub tombstone_epoch: AtomicU64,
    store_gen: AtomicI64,
    store: Arc<Mutex<MemoryStore>>,
    pub chat_requests: AtomicU64,
    pub chat_compiled: AtomicU64,
    pub chat_passthrough: AtomicU64,
    pub withdraw_requests: AtomicU64,
}

impl ProxySessionState {
    pub fn new(store: MemoryStore) -> Result<Self, anyhow::Error> {
        let generation = store.store_gen()?;
        Ok(Self {
            tombstone_epoch: AtomicU64::new(0),
            store_gen: AtomicI64::new(generation),
            store: Arc::new(Mutex::new(store)),
            chat_requests: AtomicU64::new(0),
            chat_compiled: AtomicU64::new(0),
            chat_passthrough: AtomicU64::new(0),
            withdraw_requests: AtomicU64::new(0),
        })
    }

    pub fn store_gen(&self) -> i64 {
        self.store_gen.load(Ordering::Relaxed)
    }

    pub fn refresh_store_gen(&self) {
        if let Ok(store) = self.store.lock()
            && let Ok(generation) = store.store_gen()
        {
            self.store_gen.store(generation, Ordering::Relaxed);
        }
    }

    pub fn bump_tombstone_after_withdraw(&self) {
        self.tombstone_epoch.fetch_add(1, Ordering::SeqCst);
        self.withdraw_requests.fetch_add(1, Ordering::Relaxed);
        self.refresh_store_gen();
    }

    pub fn with_store<T, F>(&self, f: F) -> Result<T, anyhow::Error>
    where
        F: FnOnce(&mut MemoryStore) -> Result<T, anyhow::Error>,
    {
        let mut guard = self
            .store
            .lock()
            .map_err(|_| anyhow::anyhow!("memory store lock poisoned"))?;
        f(&mut guard)
    }
}