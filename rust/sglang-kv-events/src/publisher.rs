//! PUB + ROUTER publisher for encoded KV event batches: the Rust counterpart of
//! `ZmqEventPublisher` in `python/sglang/srt/disaggregation/kv_events.py`.
//!
//! Live batches go out as `[topic, seq (u64 BE), payload]`. A replay request
//! `[identity, "", start_seq (BE)]` is answered with `[identity, "", topic, seq,
//! payload]` for every retained batch from `start_seq` on, then
//! `[identity, "", "", END_SEQ, ""]`.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use bytes::Bytes;
use omq_tokio::options::MAX_QUEUE_CAPACITY;
use omq_tokio::{Message, Options, Socket, SocketType, TrySendError};
use tokio::sync::{Semaphore, mpsc, oneshot};
use tokio::task::{AbortHandle, JoinSet};

/// The sequence frame of the message that ends a replay: -1 as i64 BE.
pub const END_SEQ: [u8; 8] = [0xff; 8];

// Same as ZmqEventPublisher.SHUTDOWN_TIMEOUT.
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(1);
// Same as ZmqEventPublisher.MAX_PENDING_REPLAYS, REPLAY_SEND_BUDGET and
// REPLAY_IDLE_TIMEOUT.
const MAX_PENDING_REPLAYS: usize = 16;
const REPLAY_SEND_BUDGET: usize = 256;
const REPLAY_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
// How long closing the PUB socket may spend handing queued batches to the
// subscribers. Under SHUTDOWN_TIMEOUT, so that a subscriber that stopped
// reading cannot push shutdown into the abort.
const LIVE_LINGER: Duration = Duration::from_millis(500);

#[derive(Debug, Clone)]
pub struct PublisherConfig {
    /// `tcp://host:port` or `ipc://path`; always bound, never connected.
    pub endpoint: String,
    pub replay_endpoint: Option<String>,
    pub topic: String,
    /// Batches retained for replay.
    pub buffer_steps: usize,
    /// Batches queued between `publish` and the publisher thread; 0 for no limit.
    pub max_queue_size: usize,
    /// Batches queued for each subscriber, as ZMQ_SNDHWM; a subscriber this far
    /// behind misses live batches until it catches up. 0 for no limit.
    pub hwm: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum PublisherError {
    #[error("unsupported KV event endpoint {0:?}: expected tcp://host:port or ipc://path")]
    UnsupportedEndpoint(String),
    #[error("cannot bind KV event socket {endpoint}: {source}")]
    Bind {
        endpoint: String,
        #[source]
        source: omq_tokio::Error,
    },
    #[error("cannot start the KV event publisher thread: {0}")]
    Thread(#[from] std::io::Error),
    #[error("Publisher is closed")]
    Closed,
}

/// 0 means no limit, as for `queue.Queue(maxsize=0)`.
fn queue_capacity(limit: usize) -> usize {
    match limit {
        0 => Semaphore::MAX_PERMITS,
        limit => limit.min(Semaphore::MAX_PERMITS),
    }
}

/// 0 means no limit, as for ZMQ_SNDHWM. OMQ bounds every queue at
/// `MAX_QUEUE_CAPACITY` messages.
fn send_hwm(limit: usize) -> u32 {
    let messages = match limit {
        0 => MAX_QUEUE_CAPACITY,
        limit => limit.min(MAX_QUEUE_CAPACITY),
    };
    u32::try_from(messages).unwrap_or(u32::MAX)
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub struct Publisher {
    queue: Mutex<Option<mpsc::Sender<Bytes>>>,
    worker: Mutex<Option<Worker>>,
    local_pub_endpoint: String,
    local_replay_endpoint: Option<String>,
}

struct Worker {
    thread: JoinHandle<()>,
    /// Fires when the thread has drained its queue and closed its sockets.
    done: std::sync::mpsc::Receiver<()>,
    abort: oneshot::Sender<()>,
}

struct Bound {
    pub_endpoint: String,
    replay_endpoint: Option<String>,
}

impl Publisher {
    /// Bind the sockets and start the publisher thread.
    pub fn start(config: PublisherConfig) -> Result<Self, PublisherError> {
        let (queue, batches) = mpsc::channel(queue_capacity(config.max_queue_size));
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let (abort_tx, abort_rx) = oneshot::channel();
        let thread = std::thread::Builder::new()
            .name("kv-events-pub".to_string())
            .spawn(move || {
                // The sockets do their IO on this runtime: no other threads.
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build();
                match runtime {
                    Ok(runtime) => runtime.block_on(async {
                        tokio::select! {
                            () = run(config, batches, ready_tx) => {}
                            _ = abort_rx => {}
                        }
                    }),
                    Err(error) => {
                        let _ = ready_tx.send(Err(PublisherError::Thread(error)));
                    }
                }
                let _ = done_tx.send(());
            })?;
        let bound = match ready_rx.recv() {
            Ok(Ok(bound)) => bound,
            Ok(Err(error)) => {
                let _ = thread.join();
                return Err(error);
            }
            Err(_) => {
                let _ = thread.join();
                return Err(PublisherError::Closed);
            }
        };
        Ok(Self {
            queue: Mutex::new(Some(queue)),
            worker: Mutex::new(Some(Worker {
                thread,
                done: done_rx,
                abort: abort_tx,
            })),
            local_pub_endpoint: bound.pub_endpoint,
            local_replay_endpoint: bound.replay_endpoint,
        })
    }

    /// Queue one encoded batch. Blocks while the queue is full, as
    /// `queue.Queue.put` does; call it outside an async runtime.
    pub fn publish(&self, payload: Bytes) -> Result<(), PublisherError> {
        let queue = lock(&self.queue).clone().ok_or(PublisherError::Closed)?;
        queue
            .blocking_send(payload)
            .map_err(|_| PublisherError::Closed)
    }

    /// The bound PUB endpoint, with the real port for a `:0` bind.
    pub fn local_pub_endpoint(&self) -> &str {
        &self.local_pub_endpoint
    }

    pub fn local_replay_endpoint(&self) -> Option<&str> {
        self.local_replay_endpoint.as_deref()
    }

    /// Publish what is queued, then close the sockets. Idempotent.
    pub fn shutdown(&self) {
        lock(&self.queue).take();
        let Some(worker) = lock(&self.worker).take() else {
            return;
        };
        if worker.done.recv_timeout(SHUTDOWN_TIMEOUT).is_err() {
            tracing::warn!(
                "KV event publisher did not drain its queue within {SHUTDOWN_TIMEOUT:?}"
            );
            let _ = worker.abort.send(());
            // A thread that never reaches an await point cannot be stopped;
            // leave it behind rather than hang the caller.
            if worker.done.recv_timeout(SHUTDOWN_TIMEOUT).is_err() {
                return;
            }
        }
        let _ = worker.thread.join();
    }
}

impl Drop for Publisher {
    fn drop(&mut self) {
        self.shutdown();
    }
}

type SequencedBatch = (u64, Bytes);

/// The retained batches, oldest first, with strictly increasing sequence numbers.
struct Ring {
    entries: VecDeque<SequencedBatch>,
    capacity: usize,
}

impl Ring {
    fn push(&mut self, seq: u64, payload: Bytes) {
        if self.capacity == 0 {
            return;
        }
        if self.entries.len() == self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((seq, payload));
    }

    fn since(&self, start_seq: u64) -> VecDeque<SequencedBatch> {
        let first = self.entries.partition_point(|(seq, _)| *seq < start_seq);
        self.entries.range(first..).cloned().collect()
    }
}

async fn run(
    config: PublisherConfig,
    mut batches: mpsc::Receiver<Bytes>,
    ready: std::sync::mpsc::Sender<Result<Bound, PublisherError>>,
) {
    // Each subscriber gets its own queue of `hwm` batches: one that stops
    // reading misses batches, the others keep receiving every one.
    let live_options = Options::default()
        .send_hwm(send_hwm(config.hwm))
        .linger(LIVE_LINGER);
    let (live, pub_endpoint) = match bind(SocketType::Pub, live_options, &config.endpoint).await {
        Ok(bound) => bound,
        Err(error) => {
            let _ = ready.send(Err(error));
            return;
        }
    };
    let mut router = None;
    if let Some(endpoint) = &config.replay_endpoint {
        // A send to a requester that is gone fails instead of vanishing.
        let options = Options::default().router_mandatory(true);
        match bind(SocketType::Router, options, endpoint).await {
            Ok(bound) => router = Some(bound),
            Err(error) => {
                let _ = ready.send(Err(error));
                return;
            }
        }
    }
    let _ = ready.send(Ok(Bound {
        pub_endpoint,
        replay_endpoint: router.as_ref().map(|(_, endpoint)| endpoint.clone()),
    }));

    let topic = Bytes::from(config.topic.into_bytes());
    let ring = Arc::new(Mutex::new(Ring {
        entries: VecDeque::new(),
        capacity: config.buffer_steps,
    }));
    let replays = router.as_ref().map(|(router, _)| {
        tokio::spawn(serve_replays(router.clone(), ring.clone(), topic.clone()))
    });

    let mut next_seq = 0u64;
    while let Some(payload) = batches.recv().await {
        let seq = next_seq;
        next_seq += 1;
        let message = Message::multipart([topic.clone(), seq_frame(seq), payload.clone()]);
        publish_live(&live, message).await;
        lock(&ring).push(seq, payload);
    }

    if let Some(replays) = replays {
        replays.abort();
    }
    if let Some((router, _)) = router {
        // No linger: pending replays end without their end marker.
        let _ = router.close().await;
    }
    let _ = live.close().await;
}

fn seq_frame(seq: u64) -> Bytes {
    Bytes::copy_from_slice(&seq.to_be_bytes())
}

/// Hand one live batch to every subscriber. A subscriber whose queue holds
/// `hwm` batches misses it, as at libzmq's high-water mark; the batch is still
/// retained for replay. A full lane only means this thread has not written out
/// the earlier batches yet, so wait for it instead.
async fn publish_live(socket: &Socket, mut message: Message) {
    loop {
        match socket.try_send(message) {
            Ok(()) => return,
            Err(TrySendError::Full(returned)) => message = returned,
            Err(error) => {
                tracing::warn!(%error, "KV event publish failed");
                return;
            }
        }
        socket.wait_send_ready().await;
    }
}

/// Serves each replay on its own task, so a requester that stops reading
/// holds up only its own replay. At most `MAX_PENDING_REPLAYS` run at once;
/// further requests wait in the socket. A new request replaces the pending
/// replay of the same requester, as in the Python publisher.
async fn serve_replays(router: Socket, ring: Arc<Mutex<Ring>>, topic: Bytes) {
    let mut replays = JoinSet::new();
    let mut pending: HashMap<Bytes, AbortHandle> = HashMap::new();
    loop {
        tokio::select! {
            Some(done) = replays.join_next_with_id() => {
                let id = match done {
                    Ok((id, ())) => id,
                    Err(error) => error.id(),
                };
                pending.retain(|_, replay| replay.id() != id);
            }
            request = router.recv(), if replays.len() < MAX_PENDING_REPLAYS => {
                // Peers never fail a receive: the socket is closed.
                let Ok(request) = request else {
                    return;
                };
                let Some((identity, start_seq)) = parse_request(&request) else {
                    tracing::warn!("invalid KV event replay request");
                    continue;
                };
                let batches = lock(&ring).since(start_seq);
                let replay = send_replay(router.clone(), identity.clone(), batches, topic.clone());
                if let Some(replaced) = pending.insert(identity, replays.spawn(replay)) {
                    replaced.abort();
                }
            }
        }
    }
}

/// `(identity, start_seq)` of `[identity, "", start_seq]`. Like the Python
/// publisher, any length of big-endian start sequence is accepted.
fn parse_request(request: &Message) -> Option<(Bytes, u64)> {
    let [identity, _delimiter, start_seq] = request.try_as_parts::<3>().ok()?;
    let start_seq = start_seq.iter().try_fold(0u64, |value, byte| {
        value.checked_mul(256).map(|value| value | u64::from(*byte))
    });
    // A start past every u64 sequence number replays nothing.
    Some((identity, start_seq.unwrap_or(u64::MAX)))
}

/// Send `batches` to `identity`, then the end marker. A requester that is
/// gone, or does not make room for the next message within
/// `REPLAY_IDLE_TIMEOUT`, gets no end marker.
async fn send_replay(
    router: Socket,
    identity: Bytes,
    batches: VecDeque<SequencedBatch>,
    topic: Bytes,
) {
    let end = Message::multipart([
        Bytes::new(),
        Bytes::new(),
        Bytes::from_static(&END_SEQ),
        Bytes::new(),
    ]);
    let messages = batches
        .into_iter()
        .map(|(seq, payload)| {
            Message::multipart([Bytes::new(), topic.clone(), seq_frame(seq), payload])
        })
        .chain(std::iter::once(end));
    for (sent, message) in messages.enumerate() {
        if sent > 0 && sent % REPLAY_SEND_BUDGET == 0 {
            // Let live batches and the other replays through.
            tokio::task::yield_now().await;
        }
        let send = router.send_to(&identity, message);
        match tokio::time::timeout(REPLAY_IDLE_TIMEOUT, send).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                tracing::warn!(?identity, %error, "abandoning KV event replay");
                return;
            }
            Err(_stalled) => {
                tracing::warn!(
                    ?identity,
                    "abandoning KV event replay: the requester stopped reading"
                );
                return;
            }
        }
    }
}

async fn bind(
    socket_type: SocketType,
    options: Options,
    endpoint: &str,
) -> Result<(Socket, String), PublisherError> {
    let address = bind_address(endpoint)?;
    let error = |source| PublisherError::Bind {
        endpoint: endpoint.to_string(),
        source,
    };
    let socket = Socket::try_new(socket_type, options).map_err(error)?;
    let bound = socket.bind(address.as_str()).await.map_err(error)?;
    Ok((socket, bound.to_string()))
}

/// OMQ takes an IPv6 host in brackets only; libzmq also takes it bare, as in
/// `tcp://:::5557`.
fn bind_address(endpoint: &str) -> Result<String, PublisherError> {
    let unsupported = || PublisherError::UnsupportedEndpoint(endpoint.to_string());
    if let Some(address) = endpoint.strip_prefix("tcp://") {
        let (host, port) = address.rsplit_once(':').ok_or_else(unsupported)?;
        if host.contains(':') && !host.starts_with('[') {
            return Ok(format!("tcp://[{host}]:{port}"));
        }
        return Ok(endpoint.to_string());
    }
    match endpoint.strip_prefix("ipc://") {
        // An abstract-namespace name has no filesystem path to bind.
        Some(path) if !path.is_empty() && !path.starts_with('@') => Ok(endpoint.to_string()),
        _ => Err(unsupported()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_queue_limit_means_unlimited() {
        // queue.Queue(maxsize=0) and ZMQ_SNDHWM=0 are unbounded; a one-slot
        // queue here would block or drop almost every batch of such a config.
        assert_eq!(queue_capacity(0), Semaphore::MAX_PERMITS);
        assert_eq!(queue_capacity(7), 7);
        assert_eq!(send_hwm(0), u32::try_from(MAX_QUEUE_CAPACITY).unwrap());
        assert_eq!(send_hwm(7), 7);
        assert_eq!(send_hwm(usize::MAX), send_hwm(0));
    }

    #[test]
    fn ring_replays_from_the_requested_sequence_and_evicts_the_oldest() {
        let mut ring = Ring {
            entries: VecDeque::new(),
            capacity: 3,
        };
        for seq in 0..5 {
            ring.push(seq, Bytes::new());
        }
        let seqs = |start| {
            ring.since(start)
                .into_iter()
                .map(|(seq, _)| seq)
                .collect::<Vec<_>>()
        };
        assert_eq!(seqs(0), [2, 3, 4]);
        assert_eq!(seqs(3), [3, 4]);
        assert_eq!(seqs(5), [0u64; 0]);
    }

    #[test]
    fn replay_start_is_any_length_big_endian() {
        let request = |start: &[u8]| {
            let message = Message::multipart([
                Bytes::from_static(b"id"),
                Bytes::new(),
                Bytes::copy_from_slice(start),
            ]);
            parse_request(&message).map(|(_, start)| start)
        };
        assert_eq!(request(&7u64.to_be_bytes()), Some(7));
        assert_eq!(request(&[1, 0]), Some(256));
        assert_eq!(request(&[1; 9]), Some(u64::MAX));
        let short = Message::multipart([Bytes::from_static(b"id"), Bytes::new()]);
        assert_eq!(parse_request(&short), None);
    }

    #[test]
    fn ipv6_hosts_are_bracketed() {
        assert_eq!(bind_address("tcp://*:5557").unwrap(), "tcp://*:5557");
        assert_eq!(bind_address("tcp://:::5557").unwrap(), "tcp://[::]:5557");
        assert_eq!(bind_address("tcp://::1:5557").unwrap(), "tcp://[::1]:5557");
        assert_eq!(bind_address("tcp://[::]:5557").unwrap(), "tcp://[::]:5557");
        assert_eq!(
            bind_address("tcp://127.0.0.1:5557").unwrap(),
            "tcp://127.0.0.1:5557"
        );
        assert!(bind_address("inproc://kv").is_err());
        assert!(bind_address("ipc://@abstract").is_err());
    }
}
