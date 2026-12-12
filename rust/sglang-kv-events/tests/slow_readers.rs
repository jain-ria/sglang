//! A reader that stops reading must cost only itself: the other subscribers
//! keep receiving every live batch and stay connected, and the other replay
//! readers get their whole replay. The reader that stopped gets its missed
//! batches back through replay.

use std::time::{Duration, Instant};

use bytes::Bytes;
use omq_tokio::blocking::Socket;
use omq_tokio::{Context, Message, Options, SocketType};
use sglang_kv_events::publisher::{END_SEQ, Publisher, PublisherConfig};

const TOPIC: &str = "kv@prefill@model";
const TIMEOUT: Duration = Duration::from_secs(10);
// Far more than the kernel and OMQ buffer for a reader that stopped, so it
// has to miss batches.
const BATCHES: u64 = 2_000;
const BATCH_SIZE: usize = 16 << 10;

fn start_publisher(hwm: usize) -> Publisher {
    Publisher::start(PublisherConfig {
        endpoint: "tcp://127.0.0.1:0".to_string(),
        replay_endpoint: Some("tcp://127.0.0.1:0".to_string()),
        topic: TOPIC.to_string(),
        buffer_steps: 10_000,
        max_queue_size: 0,
        hwm,
    })
    .unwrap()
}

fn batch() -> Bytes {
    Bytes::from(vec![7u8; BATCH_SIZE])
}

/// The sequence number of a live `[topic, seq, payload]` message.
fn live_seq(message: &Message) -> u64 {
    assert_eq!(message.len(), 3);
    assert_eq!(message.part_slice(0).unwrap(), TOPIC.as_bytes());
    u64::from_be_bytes(message.part_slice(1).unwrap().try_into().unwrap())
}

fn subscriber(context: &Context, publisher: &Publisher, options: Options) -> Socket {
    let socket = context.blocking_socket(SocketType::Sub, options);
    socket.connect(publisher.local_pub_endpoint()).unwrap();
    socket.subscribe(TOPIC).unwrap();
    socket
}

/// Publish until every subscriber has received a batch. Returns the sequence
/// number of the first batch each one received, and the next sequence number.
fn warm_up(publisher: &Publisher, subscribers: &[&Socket]) -> (Vec<u64>, u64) {
    let mut first = vec![None; subscribers.len()];
    let mut next_seq = 0;
    let deadline = Instant::now() + TIMEOUT;
    while first.contains(&None) {
        assert!(Instant::now() < deadline, "a subscriber never subscribed");
        publisher.publish(Bytes::from_static(b"warm-up")).unwrap();
        next_seq += 1;
        for (seq, socket) in first.iter_mut().zip(subscribers) {
            if seq.is_none()
                && let Ok(message) = socket.recv_timeout(Duration::from_millis(10))
            {
                *seq = Some(live_seq(&message));
            }
        }
    }
    (first.into_iter().map(Option::unwrap).collect(), next_seq)
}

/// Ask the replay socket for every retained batch from `start`, and return
/// the sequence numbers of the replayed batches, checking the end marker.
fn replay(context: &Context, publisher: &Publisher, start: u64) -> Vec<u64> {
    let dealer = context.blocking_socket(SocketType::Dealer, Options::default());
    dealer
        .connect(publisher.local_replay_endpoint().unwrap())
        .unwrap();
    let request = [Bytes::new(), Bytes::copy_from_slice(&start.to_be_bytes())];
    dealer.send(Message::multipart(request)).unwrap();
    read_replay(&dealer)
}

fn read_replay(dealer: &Socket) -> Vec<u64> {
    let mut seqs = Vec::new();
    loop {
        let message = dealer.recv_timeout(TIMEOUT).expect("replay stalled");
        let [delimiter, topic, seq, payload] = message.try_as_parts::<4>().unwrap();
        assert!(delimiter.is_empty());
        if seq.as_ref() == END_SEQ {
            assert!(topic.is_empty() && payload.is_empty());
            return seqs;
        }
        assert_eq!(topic, TOPIC.as_bytes());
        seqs.push(u64::from_be_bytes(seq.as_ref().try_into().unwrap()));
    }
}

#[test]
fn a_stalled_subscriber_costs_the_others_nothing() {
    let context = Context::new();
    let publisher = start_publisher(64);
    // A one-batch queue, so the stalled subscriber's backlog piles up at the publisher.
    let stalled = subscriber(&context, &publisher, Options::default().recv_hwm(1));
    let readers = [
        subscriber(&context, &publisher, Options::default()),
        subscriber(&context, &publisher, Options::default()),
    ];
    let (first, next_seq) = warm_up(&publisher, &[&stalled, &readers[0], &readers[1]]);
    let connections = [&stalled, &readers[0], &readers[1]].map(Socket::connections_generation);
    let last = next_seq + BATCHES - 1;

    std::thread::scope(|scope| {
        for (reader, first) in readers.iter().zip(&first[1..]) {
            scope.spawn(move || {
                let mut expected = first + 1;
                while expected <= last {
                    let message = reader.recv_timeout(TIMEOUT).expect("live batches stopped");
                    assert_eq!(
                        live_seq(&message),
                        expected,
                        "a healthy subscriber lost a batch"
                    );
                    expected += 1;
                }
            });
        }
        let batch = batch();
        for _ in 0..BATCHES {
            publisher.publish(batch.clone()).unwrap();
        }
    });

    for (socket, generation) in [&stalled, &readers[0], &readers[1]]
        .into_iter()
        .zip(connections)
    {
        assert_eq!(
            socket.connections_generation(),
            generation,
            "a subscriber was disconnected"
        );
    }

    // The stalled subscriber missed what did not fit in its queues, and
    // repairs the gaps through replay.
    let mut received = vec![first[0]];
    while let Ok(message) = stalled.recv_timeout(Duration::from_millis(500)) {
        received.push(live_seq(&message));
    }
    assert!(received.is_sorted(), "live batches out of order");
    let first_gap = received
        .windows(2)
        .find(|pair| pair[1] != pair[0] + 1)
        .map_or(received[received.len() - 1] + 1, |pair| pair[0] + 1);
    assert!(first_gap <= last, "the stalled subscriber missed nothing");
    let missed: Vec<u64> = (first_gap..=last).collect();
    assert_eq!(replay(&context, &publisher, first_gap), missed);
}

#[test]
fn a_stalled_replay_reader_holds_up_no_other_replay() {
    let context = Context::new();
    let publisher = start_publisher(1_000);
    let batch = batch();
    for _ in 0..BATCHES {
        publisher.publish(batch.clone()).unwrap();
    }
    let last = BATCHES - 1;
    // Wait until the publisher thread has retained every batch.
    let deadline = Instant::now() + TIMEOUT;
    while replay(&context, &publisher, last) != [last] {
        assert!(Instant::now() < deadline, "the batches were never retained");
    }

    let stalled = context.blocking_socket(SocketType::Dealer, Options::default().recv_hwm(1));
    stalled
        .connect(publisher.local_replay_endpoint().unwrap())
        .unwrap();
    stalled
        .send(Message::multipart([Bytes::new(), Bytes::from_static(&[0])]))
        .unwrap();
    // Its replay has started; now it stops reading.
    stalled.recv_timeout(TIMEOUT).unwrap();
    let stalled_at = Instant::now();

    let all: Vec<u64> = (0..=last).collect();
    assert_eq!(replay(&context, &publisher, 0), all);

    // Python waits 30 s for a stalled replay reader. One that resumes after a
    // few seconds still gets the rest and the end marker.
    std::thread::sleep(Duration::from_secs(2).saturating_sub(stalled_at.elapsed()));
    assert_eq!(read_replay(&stalled), all[1..]);
}
