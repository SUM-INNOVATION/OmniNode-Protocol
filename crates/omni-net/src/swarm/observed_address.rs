//! The address a peer says it observed for this node is a candidate until it
//! is corroborated (AutoNAT confirms it). It is not made this node's external
//! address, and so not advertised to other peers, on one peer's report.
//!
//! Real loopback QUIC swarms with mDNS off; every event goes through the
//! node's own `handle_swarm_event`.

use std::time::Duration;

use futures::StreamExt;
use libp2p::identity::Keypair;
use libp2p::multiaddr::Protocol;
use libp2p::swarm::{ConnectionId, SwarmEvent};
use libp2p::{Multiaddr, PeerId, identify, kad};
use omni_types::config::NetConfig;
use tokio::sync::mpsc;

use super::OmniSwarm;
use crate::behaviour::OmniNodeBehaviourEvent;
use crate::events::OmniNetEvent;

type Event = SwarmEvent<OmniNodeBehaviourEvent>;

/// Bounds a broken run; loopback Identify completes in milliseconds.
const DEADLINE: Duration = Duration::from_secs(20);

fn node() -> OmniSwarm {
    OmniSwarm::build(&NetConfig {
        mdns: false,
        ..NetConfig::default()
    })
    .expect("swarm")
}

fn quic(port: u16) -> Multiaddr {
    format!("/ip4/127.0.0.1/udp/{port}/quic-v1")
        .parse()
        .unwrap()
}

async fn port_of(s: &mut OmniSwarm) -> u16 {
    tokio::time::timeout(DEADLINE, async {
        loop {
            if let SwarmEvent::NewListenAddr { address, .. } = s.inner.select_next_some().await
                && let Some(port) = address.iter().find_map(|p| match p {
                    Protocol::Udp(port) => Some(port),
                    _ => None,
                })
            {
                return port;
            }
        }
    })
    .await
    .expect("the listener reports an address")
}

/// `n` (the node under test) and `q` (another peer), listening.
struct Pair {
    n: OmniSwarm,
    q: OmniSwarm,
    n_port: u16,
    tx: mpsc::Sender<OmniNetEvent>,
    _rx: mpsc::Receiver<OmniNetEvent>,
}

impl Pair {
    async fn new() -> Pair {
        let mut n = node();
        let n_port = port_of(&mut n).await;
        let mut q = node();
        let _ = port_of(&mut q).await;
        let (tx, rx) = mpsc::channel(4096);
        Pair {
            n,
            q,
            n_port,
            tx,
            _rx: rx,
        }
    }

    /// Drive both swarms through their own handlers until `stop` returns
    /// `Some` for an event (`true` = from `n`).
    async fn drive<T>(&mut self, what: &str, mut stop: impl FnMut(bool, &Event) -> Option<T>) -> T {
        let out = tokio::time::timeout(DEADLINE, async {
            loop {
                let (from_n, event) = tokio::select! {
                    e = self.n.inner.select_next_some() => (true, e),
                    e = self.q.inner.select_next_some() => (false, e),
                };
                let out = stop(from_n, &event);
                if from_n {
                    self.n.handle_swarm_event(event, &self.tx);
                } else {
                    self.q.handle_swarm_event(event, &self.tx);
                }
                if let Some(v) = out {
                    return v;
                }
            }
        })
        .await;
        out.unwrap_or_else(|_| panic!("timed out waiting until {what}"))
    }

    /// `q` dials `n` and waits for `n`'s Identify; returns the listen
    /// addresses `n` advertised to `q`.
    async fn q_identifies_n(&mut self) -> Vec<Multiaddr> {
        let n_id = self.n.local_peer_id();
        let addr = quic(self.n_port).with(Protocol::P2p(n_id));
        self.q.inner.dial(addr).expect("the dial starts");
        self.drive("q receives n's Identify", |from_n, e| match (from_n, e) {
            (
                false,
                SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Identify(
                    identify::Event::Received { peer_id, info, .. },
                )),
            ) if *peer_id == n_id => Some(info.listen_addrs.clone()),
            _ => None,
        })
        .await
    }

    fn n_external(&self) -> Vec<Multiaddr> {
        self.n.inner.external_addresses().cloned().collect()
    }
}

/// Identify information as a peer would send it, claiming `observed` as the
/// address it observed for the receiver.
fn identify_claiming(observed: &Multiaddr) -> (PeerId, identify::Info) {
    let key = Keypair::generate_ed25519();
    let peer = key.public().to_peer_id();
    let info = identify::Info {
        public_key: key.public(),
        protocol_version: "/omni-node/0.1.0".into(),
        agent_version: "test".into(),
        listen_addrs: Vec::new(),
        protocols: Vec::new(),
        observed_addr: observed.clone(),
        signed_peer_record: None,
    };
    (peer, info)
}

/// One peer claims an arbitrary observed address for `n`. `n` does not make it
/// an external address, and a second peer is not told it.
#[tokio::test]
async fn a_single_peers_claimed_observed_address_is_not_confirmed_or_advertised() {
    let mut p = Pair::new().await;
    // TEST-NET-3 (RFC 5737): an address nobody in the test can be reached on.
    let claimed: Multiaddr = "/ip4/203.0.113.7/udp/4001/quic-v1".parse().unwrap();
    let (claimant, info) = identify_claiming(&claimed);
    let received = SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Identify(
        identify::Event::Received {
            connection_id: ConnectionId::new_unchecked(0),
            peer_id: claimant,
            info,
        },
    ));
    p.n.handle_swarm_event(received, &p.tx);
    assert!(
        !p.n_external().contains(&claimed),
        "one peer's claim made n's external address: {:?}",
        p.n_external()
    );

    let advertised = p.q_identifies_n().await;
    assert!(
        !advertised.iter().any(|a| a
            .iter()
            .any(|c| c == Protocol::Ip4([203, 0, 113, 7].into()))),
        "n advertised the claimed address to another peer: {advertised:?}"
    );
    // Positive control: n's own listen address is advertised.
    let own = format!("/udp/{}/quic-v1", p.n_port);
    assert!(
        advertised.iter().any(|a| a.to_string().contains(&own)),
        "{advertised:?}"
    );
    assert!(!p.n_external().contains(&claimed));
}

/// What a real peer observed for `n` reaches `n`'s behaviours as a candidate
/// (the event DCUtR and AutoNAT consume), and is not confirmed by that alone.
#[tokio::test]
async fn identify_reports_the_observed_address_as_a_candidate() {
    let mut p = Pair::new().await;
    let n_id = p.n.local_peer_id();
    let addr = quic(p.n_port).with(Protocol::P2p(n_id));
    p.q.inner.dial(addr).expect("the dial starts");
    let candidate = p
        .drive(
            "n's swarm reports an address candidate",
            |from_n, e| match (from_n, e) {
                (true, SwarmEvent::NewExternalAddrCandidate { address }) => Some(address.clone()),
                _ => None,
            },
        )
        .await;
    let own_port = Protocol::Udp(p.n_port);
    assert!(
        candidate.iter().any(|c| c == own_port),
        "the candidate is the address q observed for n: {candidate}"
    );
    assert!(
        !p.n_external().contains(&candidate),
        "a candidate from one peer was confirmed: {:?}",
        p.n_external()
    );
}

/// Compatibility: an address that is confirmed (what AutoNAT does after a
/// successful dial-back, through `ExternalAddrConfirmed`) is still advertised
/// to peers through Identify.
#[tokio::test]
async fn a_confirmed_external_address_is_still_advertised() {
    let mut p = Pair::new().await;
    let confirmed: Multiaddr = "/ip4/198.51.100.20/udp/4001/quic-v1".parse().unwrap();
    p.n.inner.add_external_address(confirmed.clone());
    let advertised = p.q_identifies_n().await;
    assert!(
        advertised.iter().any(|a| a
            .iter()
            .any(|c| c == Protocol::Ip4([198, 51, 100, 20].into()))),
        "{advertised:?}"
    );
}

/// Compatibility: Kademlia stays in server mode (set explicitly by
/// `discovery::build_kademlia`) whether or not any external address is
/// confirmed.
#[tokio::test]
async fn kademlia_stays_in_server_mode_without_a_confirmed_address() {
    let mut p = Pair::new().await;
    let _ = p.q_identifies_n().await;
    assert!(p.n_external().is_empty(), "{:?}", p.n_external());
    assert_eq!(p.n.inner.behaviour().kademlia.mode(), kad::Mode::Server);
    assert_eq!(p.q.inner.behaviour().kademlia.mode(), kad::Mode::Server);
}
