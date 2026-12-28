//! Issue #158: the routing controls on relay and DCUtR paths, on real loopback
//! QUIC swarms with an in-process Circuit Relay v2 server.
//!
//! #160 judges relay and DCUtR where it judges everything else (see
//! [`crate::policy`]):
//!
//! * at the transport gate: a relayed address by its relay part, a
//!   relay-client dial to a relay and a DCUtR hole-punch like any other dial;
//! * at the inbound policy behaviour: a relayed connection by the route it
//!   arrived on;
//! * at admission: a relayed address a peer advertises through Identify.
//!
//! The policy unit tests check those decisions on synthetic addresses. These
//! run them on real circuits, with three nodes:
//!
//! * **R** runs the relay server (`NetConfig::relay_server = true`; `omni-node`
//!   has no option for it, so only test code sets it);
//! * **T** holds a reservation at R and is reached through it;
//! * **D** dials T through R.
//!
//! Every event goes through the real `handle_swarm_event`, so Identify feeds
//! Kademlia and the observed-address handling runs as in a node. Every node
//! runs with mDNS off: a node connects only to what the test dials, and the
//! positive controls show that relay and DCUtR do not depend on mDNS.
//!
//! Each refusal is paired with a positive control, the same sequence with a
//! list that allows the path, so a missing connection is the policy's doing
//! and not a broken setup.
//!
//! The DCUtR tests give each side the address it observed for itself as its
//! upgrade candidate ([`offer_observed_address`]), so every upgrade attempt
//! dials and the lists have something to judge.
//!
//! **Scope.** This is code-path evidence on one host. There is no NAT: the
//! hole-punch crosses loopback and the relay runs in the test process. It
//! says what the code does with relay and DCUtR under the controls; it is not
//! a network test of relay or DCUtR.

use std::time::Duration;

use futures::StreamExt;
use libp2p::core::transport::ListenerId;
use libp2p::multiaddr::Protocol;
use libp2p::swarm::{
    ConnectionId, DialError, FromSwarm, NetworkBehaviour, NewExternalAddrCandidate, SwarmEvent,
};
use libp2p::{Multiaddr, PeerId, identify, relay};
use omni_types::config::NetConfig;
use tokio::sync::mpsc;

use super::OmniSwarm;
use crate::behaviour::OmniNodeBehaviourEvent;
use crate::events::OmniNetEvent;

type Event = SwarmEvent<OmniNodeBehaviourEvent>;

/// Bounds a broken run. A relayed connection, a refused dial and a DCUtR
/// upgrade (or libp2p giving one up after three attempts) each take
/// milliseconds on loopback.
const DEADLINE: Duration = Duration::from_secs(60);

/// The gate's refusal, as it appears in a failed dial.
const GATE_REFUSAL: &str = "refused by the --outbound-allow policy";

/// The inbound policy's refusal, as it appears in a failed inbound connection.
const POLICY_DENIED: &str = "PolicyDenied";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Who {
    R,
    T,
    D,
}

/// Whether R relays.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Relay {
    /// `relay_server = true`.
    Serving,
    /// The default node: `relay_server = false`.
    Default,
}

/// One entry of a node's allow-list, resolved once the ports are known.
#[derive(Clone, Copy, Debug)]
enum Allow {
    /// R's QUIC address, any peer.
    Relay,
    /// R's QUIC address, pinned to R's peer id.
    RelayPinned,
    /// T's QUIC address.
    Target,
    /// The whole loopback host.
    Loopback,
    /// TEST-NET-1 (RFC 5737): nothing in the lab.
    Elsewhere,
}

/// A connection a node saw established.
#[derive(Clone, Debug)]
struct Conn {
    who: Who,
    peer: PeerId,
    id: ConnectionId,
    relayed: bool,
}

/// A connection attempt a node saw fail.
#[derive(Clone, Debug)]
struct Failure {
    who: Who,
    peer: Option<PeerId>,
    inbound: bool,
    /// Inbound only: it arrived on a relay circuit.
    relayed: bool,
    detail: String,
}

impl Failure {
    /// A dial this node's own gate refused.
    fn is_gate_refusal(&self) -> bool {
        !self.inbound
            && self.detail.contains("PermissionDenied")
            && self.detail.contains(GATE_REFUSAL)
    }

    /// An inbound connection this node's policy behaviour refused.
    fn is_policy_denial(&self) -> bool {
        self.inbound && self.detail.contains(POLICY_DENIED)
    }
}

fn is_relayed(addr: &Multiaddr) -> bool {
    addr.iter().any(|p| matches!(p, Protocol::P2pCircuit))
}

fn quic(port: u16) -> Multiaddr {
    format!("/ip4/127.0.0.1/udp/{port}/quic-v1")
        .parse()
        .unwrap()
}

fn udp_port(addr: &Multiaddr) -> Option<u16> {
    addr.iter().find_map(|p| match p {
        Protocol::Udp(port) => Some(port),
        _ => None,
    })
}

fn dial_detail(error: &DialError) -> String {
    match error {
        DialError::Transport(errors) => errors
            .iter()
            .map(|(a, e)| format!("{a}: {e:?}"))
            .collect::<Vec<_>>()
            .join("; "),
        other => other.to_string(),
    }
}

fn build(relay_server: bool, outbound_allow: Vec<String>) -> OmniSwarm {
    OmniSwarm::build(&NetConfig {
        mdns: false,
        relay_server,
        outbound_allow,
        ..NetConfig::default()
    })
    .expect("swarm")
}

/// The UDP port `s` listens on (QUIC on `0.0.0.0`, so loopback reaches it).
async fn port_of(s: &mut OmniSwarm) -> u16 {
    tokio::time::timeout(DEADLINE, async {
        loop {
            if let SwarmEvent::NewListenAddr { address, .. } = s.inner.select_next_some().await
                && let Some(port) = udp_port(&address)
            {
                return port;
            }
        }
    })
    .await
    .expect("the listener reports an address")
}

/// The addresses `owner`'s Kademlia routing table holds for `peer`.
fn kad_addresses(owner: &mut OmniSwarm, peer: PeerId) -> Vec<Multiaddr> {
    let mut out = Vec::new();
    for bucket in owner.inner.behaviour_mut().kademlia.kbuckets() {
        for entry in bucket.iter() {
            if *entry.node.key.preimage() == peer {
                out.extend(entry.node.value.iter().cloned());
            }
        }
    }
    out
}

struct Lab {
    r: OmniSwarm,
    t: OmniSwarm,
    d: OmniSwarm,
    r_id: PeerId,
    t_id: PeerId,
    d_id: PeerId,
    r_port: u16,
    t_port: u16,
    d_port: u16,
    tx: mpsc::Sender<OmniNetEvent>,
    _rx: mpsc::Receiver<OmniNetEvent>,

    // What the nodes reported, in order.
    conns: Vec<Conn>,
    closed: Vec<ConnectionId>,
    failures: Vec<Failure>,
    listening: Vec<(Who, ListenerId, Multiaddr)>,
    listeners_closed: Vec<(Who, ListenerId, Result<(), String>)>,
    /// `(node, peer it identified, the listen addresses the peer advertised)`.
    identified: Vec<(Who, PeerId, Vec<Multiaddr>)>,
    /// `(node, remote, Ok(direct connection) or the error)`.
    dcutr: Vec<(Who, PeerId, Result<ConnectionId, String>)>,
    /// Peers R accepted a reservation from.
    reservations: Vec<PeerId>,
    /// Peers R denied a reservation to.
    denied: Vec<PeerId>,
}

impl Lab {
    /// R, then T, then D, each with mDNS off and the given allow-list (an
    /// empty one is no restriction). R is told its own loopback address, as
    /// Identify would tell it on a network; a relay puts its addresses in
    /// every reservation, and a reservation without one is refused.
    async fn new(relay: Relay, t_allow: &[Allow], d_allow: &[Allow]) -> Lab {
        let mut r = build(relay == Relay::Serving, Vec::new());
        let r_id = r.local_peer_id();
        let r_port = port_of(&mut r).await;
        r.inner.add_external_address(quic(r_port));

        let resolve = |list: &[Allow], t_port: Option<u16>| -> Vec<String> {
            list.iter()
                .map(|a| match a {
                    Allow::Relay => quic(r_port).to_string(),
                    Allow::RelayPinned => quic(r_port).with(Protocol::P2p(r_id)).to_string(),
                    Allow::Target => quic(t_port.expect("T's port is known only to D")).to_string(),
                    Allow::Loopback => "127.0.0.1".to_string(),
                    Allow::Elsewhere => "192.0.2.1".to_string(),
                })
                .collect()
        };

        let mut t = build(false, resolve(t_allow, None));
        let t_id = t.local_peer_id();
        let t_port = port_of(&mut t).await;
        let mut d = build(false, resolve(d_allow, Some(t_port)));
        let d_id = d.local_peer_id();
        let d_port = port_of(&mut d).await;
        let (tx, rx) = mpsc::channel(4096);
        Lab {
            r,
            t,
            d,
            r_id,
            t_id,
            d_id,
            r_port,
            t_port,
            d_port,
            tx,
            _rx: rx,
            conns: Vec::new(),
            closed: Vec::new(),
            failures: Vec::new(),
            listening: Vec::new(),
            listeners_closed: Vec::new(),
            identified: Vec::new(),
            dcutr: Vec::new(),
            reservations: Vec::new(),
            denied: Vec::new(),
        }
    }

    fn id(&self, who: Who) -> PeerId {
        match who {
            Who::R => self.r_id,
            Who::T => self.t_id,
            Who::D => self.d_id,
        }
    }

    fn port(&self, who: Who) -> u16 {
        match who {
            Who::R => self.r_port,
            Who::T => self.t_port,
            Who::D => self.d_port,
        }
    }

    fn swarm(&mut self, who: Who) -> &mut OmniSwarm {
        match who {
            Who::R => &mut self.r,
            Who::T => &mut self.t,
            Who::D => &mut self.d,
        }
    }

    /// `who`'s direct address, with its peer id.
    fn direct(&self, who: Who) -> Multiaddr {
        quic(self.port(who)).with(Protocol::P2p(self.id(who)))
    }

    /// The address T listens on through R.
    fn circuit(&self) -> Multiaddr {
        self.direct(Who::R).with(Protocol::P2pCircuit)
    }

    /// T's address through R.
    fn circuit_to_t(&self) -> Multiaddr {
        self.circuit().with(Protocol::P2p(self.t_id))
    }

    fn record(&mut self, who: Who, event: &Event) {
        match event {
            SwarmEvent::ConnectionEstablished {
                peer_id,
                connection_id,
                endpoint,
                ..
            } => self.conns.push(Conn {
                who,
                peer: *peer_id,
                id: *connection_id,
                relayed: endpoint.is_relayed(),
            }),
            SwarmEvent::ConnectionClosed { connection_id, .. } => self.closed.push(*connection_id),
            SwarmEvent::OutgoingConnectionError { peer_id, error, .. } => {
                self.failures.push(Failure {
                    who,
                    peer: *peer_id,
                    inbound: false,
                    relayed: false,
                    detail: dial_detail(error),
                })
            }
            SwarmEvent::IncomingConnectionError {
                local_addr,
                send_back_addr,
                error,
                peer_id,
                ..
            } => self.failures.push(Failure {
                who,
                peer: *peer_id,
                inbound: true,
                relayed: is_relayed(local_addr),
                detail: format!("{local_addr} <- {send_back_addr}: {error:?}"),
            }),
            SwarmEvent::NewListenAddr {
                listener_id,
                address,
            } => self.listening.push((who, *listener_id, address.clone())),
            SwarmEvent::ListenerClosed {
                listener_id,
                reason,
                ..
            } => self.listeners_closed.push((
                who,
                *listener_id,
                reason.as_ref().map(|_| ()).map_err(|e| e.to_string()),
            )),
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Identify(
                identify::Event::Received { peer_id, info, .. },
            )) => self
                .identified
                .push((who, *peer_id, info.listen_addrs.clone())),
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Dcutr(e)) => self.dcutr.push((
                who,
                e.remote_peer_id,
                e.result.as_ref().copied().map_err(|err| err.to_string()),
            )),
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Relay(
                relay::Event::ReservationReqAccepted { src_peer_id, .. },
            )) => self.reservations.push(*src_peer_id),
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Relay(
                relay::Event::ReservationReqDenied { src_peer_id, .. },
            )) => self.denied.push(*src_peer_id),
            _ => {}
        }
    }

    fn handle(&mut self, who: Who, event: Event) {
        match who {
            Who::R => self.r.handle_swarm_event(event, &self.tx),
            Who::T => self.t.handle_swarm_event(event, &self.tx),
            Who::D => self.d.handle_swarm_event(event, &self.tx),
        }
    }

    /// Drive all three swarms, recording what they report and handing every
    /// event to the node's own handler, until `cond` returns `Some` or `limit`
    /// passes (then `None`). `cond` sees the lab before each event, and the
    /// event itself before the node handles it.
    async fn drive<O>(
        &mut self,
        limit: Duration,
        mut cond: impl FnMut(&Lab, Option<(Who, &Event)>) -> Option<O>,
    ) -> Option<O> {
        let until = tokio::time::Instant::now() + limit;
        loop {
            if let Some(out) = cond(self, None) {
                return Some(out);
            }
            let next = tokio::select! {
                e = self.r.inner.select_next_some() => Some((Who::R, e)),
                e = self.t.inner.select_next_some() => Some((Who::T, e)),
                e = self.d.inner.select_next_some() => Some((Who::D, e)),
                _ = tokio::time::sleep_until(until) => None,
            };
            let (who, event) = next?;
            self.record(who, &event);
            let out = cond(self, Some((who, &event)));
            self.handle(who, event);
            if out.is_some() {
                return out;
            }
        }
    }

    async fn drive_until<O>(
        &mut self,
        what: &str,
        cond: impl FnMut(&Lab, Option<(Who, &Event)>) -> Option<O>,
    ) -> O {
        match self.drive(DEADLINE, cond).await {
            Some(out) => out,
            None => panic!(
                "timed out waiting until {what}\nconnections: {:?}\nclosed: {:?}\nfailures: {:#?}\n\
                 dcutr: {:?}\nlistening: {:?}\nreservations: {:?} denied: {:?}",
                self.conns,
                self.closed,
                self.failures,
                self.dcutr,
                self.listening,
                self.reservations,
                self.denied
            ),
        }
    }

    /// `from` dials `to`'s direct address and connects.
    async fn connect(&mut self, from: Who, to: Who) {
        let to_id = self.id(to);
        let addr = self.direct(to);
        self.swarm(from).inner.dial(addr).expect("the dial starts");
        let seen = self.failures.len();
        self.drive_until(&format!("{from:?} connects to {to:?}"), |lab, _| {
            if let Some(f) = lab.failures[seen..]
                .iter()
                .find(|f| f.who == from && f.peer == Some(to_id) && !f.inbound)
            {
                panic!("{from:?} could not dial {to:?}: {f:?}");
            }
            lab.conns
                .iter()
                .any(|c| c.who == from && c.peer == to_id && !c.relayed)
                .then_some(())
        })
        .await;
    }

    /// Until `who` has received Identify from `peer`: it then holds the
    /// address `peer` observed for it, which DCUtR offers as a candidate.
    async fn wait_identified(&mut self, who: Who, peer: Who) {
        let peer = self.id(peer);
        self.drive_until(&format!("{who:?} identifies {peer}"), |lab, _| {
            lab.identified
                .iter()
                .any(|(w, p, _)| *w == who && *p == peer)
                .then_some(())
        })
        .await;
    }

    /// T reserves a slot at R and listens through it.
    async fn reserve(&mut self) {
        let circuit = self.circuit();
        let l = self
            .t
            .inner
            .listen_on(circuit)
            .expect("T listens through R");
        let t = self.t_id;
        self.drive_until("T listens through R", |lab, _| {
            if let Some(c) = lab
                .listeners_closed
                .iter()
                .find(|c| c.0 == Who::T && c.1 == l)
            {
                panic!("T's circuit listener closed: {c:?}");
            }
            let listening = lab
                .listening
                .iter()
                .any(|(w, id, a)| *w == Who::T && *id == l && is_relayed(a));
            (listening && lab.reservations.contains(&t)).then_some(())
        })
        .await;
    }

    /// T has a listen address through a relay.
    fn t_listens_relayed(&self) -> bool {
        self.listening
            .iter()
            .any(|(w, _, a)| *w == Who::T && is_relayed(a))
    }

    /// Connections between D and T, as either saw them.
    fn d_t_conns(&self) -> impl Iterator<Item = &Conn> {
        self.conns.iter().filter(|c| {
            (c.who == Who::D && c.peer == self.t_id) || (c.who == Who::T && c.peer == self.d_id)
        })
    }

    fn is_open(&self, id: ConnectionId) -> bool {
        !self.closed.contains(&id)
    }
}

// ── Relay ─────────────────────────────────────────────────────────────────────

/// A relayed address is judged by its relay part. D may reach T directly but
/// not R: the dial through R is refused at D's transport, before any packet,
/// so neither R nor T hears from D. The direct dial to the same T connects.
#[tokio::test]
async fn a_relayed_dial_through_a_relay_outside_the_list_is_refused_before_any_packet() {
    let mut lab = Lab::new(Relay::Serving, &[], &[Allow::Target]).await;
    lab.reserve().await;
    let (t, d) = (lab.t_id, lab.d_id);
    let circuit = lab.circuit_to_t();
    let list = lab.d.policy().allow_list().cloned().unwrap();
    assert!(list.allows(&lab.direct(Who::T)) && !list.allows(&circuit));

    lab.d.inner.dial(circuit.clone()).expect("the dial starts");
    let refused = lab
        .drive_until("D's dial through R ends", |lab, ev| {
            if let Some((Who::D, SwarmEvent::ConnectionEstablished { peer_id, .. })) = ev
                && *peer_id == t
            {
                panic!("D reached T through a relay its list refuses");
            }
            lab.failures
                .iter()
                .find(|f| f.who == Who::D && f.peer == Some(t))
                .cloned()
        })
        .await;
    assert!(refused.is_gate_refusal(), "{refused:?}");
    assert!(refused.detail.contains(&circuit.to_string()), "{refused:?}");
    assert!(lab.d.policy().refusals().dial >= 1);

    // Positive control: T itself is allowed.
    lab.connect(Who::D, Who::T).await;
    assert!(
        !lab.conns.iter().any(|c| c.who == Who::R && c.peer == d),
        "no packet from D reached R: {:?}",
        lab.conns
    );
    assert!(lab.d_t_conns().all(|c| !c.relayed), "{:?}", lab.conns);
}

/// The other side of the same rule: with only R on D's list, D reaches T
/// through R although T's own address is refused, and a direct dial to T is
/// refused at D's transport.
#[tokio::test]
async fn a_relayed_dial_through_an_allowed_relay_connects_though_the_target_is_not_listed() {
    let mut lab = Lab::new(Relay::Serving, &[], &[Allow::Relay]).await;
    lab.reserve().await;
    let (t, d) = (lab.t_id, lab.d_id);
    let list = lab.d.policy().allow_list().cloned().unwrap();
    assert!(!list.allows(&lab.direct(Who::T)) && list.allows(&lab.circuit_to_t()));
    assert!(!lab.d.mdns_enabled() && !lab.t.mdns_enabled() && !lab.r.mdns_enabled());

    let circuit = lab.circuit_to_t();
    lab.d.inner.dial(circuit).expect("the dial starts");
    let conn = lab
        .drive_until("D connects to T", |lab, _| {
            if let Some(f) = lab
                .failures
                .iter()
                .find(|f| f.who == Who::D && f.peer == Some(t))
            {
                panic!("D's dial through R failed: {f:?}");
            }
            lab.conns
                .iter()
                .find(|c| c.who == Who::D && c.peer == t)
                .cloned()
        })
        .await;
    assert!(conn.relayed, "through R: {conn:?}");
    lab.drive_until("T has D's relayed connection", |lab, _| {
        lab.conns
            .iter()
            .any(|c| c.who == Who::T && c.peer == d && c.relayed)
            .then_some(())
    })
    .await;

    // T's own address stays refused.
    let direct = lab.direct(Who::T);
    let seen = lab.failures.len();
    lab.d.inner.dial(direct.clone()).expect("the dial starts");
    let refused = lab
        .drive_until("D's direct dial to T ends", |lab, _| {
            lab.failures[seen..]
                .iter()
                .find(|f| f.who == Who::D && f.detail.contains(&direct.to_string()))
                .cloned()
        })
        .await;
    assert!(refused.is_gate_refusal(), "{refused:?}");
    assert!(
        lab.d_t_conns()
            .filter(|c| c.who == Who::D)
            .all(|c| c.relayed)
    );
}

/// A relay-client dial to the relay is judged like any dial: with R outside
/// T's list, T's reservation request never leaves T, and its circuit listener
/// closes with no address.
#[tokio::test]
async fn a_reservation_at_a_relay_outside_the_list_is_refused() {
    let mut lab = Lab::new(Relay::Serving, &[Allow::Elsewhere], &[]).await;
    let (r, t) = (lab.r_id, lab.t_id);
    let circuit = lab.circuit();
    let l = lab
        .t
        .inner
        .listen_on(circuit)
        .expect("the listen request is accepted locally");
    let refused = lab
        .drive_until("T's dial to R ends", |lab, _| {
            lab.failures
                .iter()
                .find(|f| f.who == Who::T && f.peer == Some(r))
                .cloned()
        })
        .await;
    assert!(refused.is_gate_refusal(), "{refused:?}");
    lab.drive_until("T's circuit listener closes", |lab, _| {
        lab.listeners_closed
            .iter()
            .any(|c| c.0 == Who::T && c.1 == l)
            .then_some(())
    })
    .await;
    assert!(!lab.t_listens_relayed(), "{:?}", lab.listening);
    assert!(lab.reservations.is_empty() && lab.denied.is_empty());
    assert!(
        !lab.conns.iter().any(|c| c.who == Who::R && c.peer == t),
        "R never heard from T"
    );
    assert!(lab.t.policy().refusals().dial >= 1);
}

/// An inbound relayed connection is judged by its relay route, not by the
/// peer: with only R on T's list, T keeps D's connection through R and
/// refuses D's direct one.
#[tokio::test]
async fn a_relayed_inbound_connection_is_kept_through_an_allowed_relay() {
    let mut lab = Lab::new(Relay::Serving, &[Allow::Relay], &[]).await;
    lab.reserve().await;
    let (t, d) = (lab.t_id, lab.d_id);
    let circuit = lab.circuit_to_t();
    lab.d.inner.dial(circuit).expect("the dial starts");
    let relayed = lab
        .drive_until("T accepts D through R", |lab, _| {
            if let Some(f) = lab
                .failures
                .iter()
                .find(|f| f.who == Who::T && f.inbound && f.relayed)
            {
                panic!("T refused D's relayed connection: {f:?}");
            }
            lab.conns
                .iter()
                .find(|c| c.who == Who::T && c.peer == d && c.relayed)
                .cloned()
        })
        .await;

    let direct = lab.direct(Who::T);
    lab.d.inner.dial(direct).expect("the dial starts");
    let refused = lab
        .drive_until("T refuses D's direct connection", |lab, _| {
            lab.failures
                .iter()
                .find(|f| f.who == Who::T && f.inbound && !f.relayed)
                .cloned()
        })
        .await;
    assert!(refused.is_policy_denial(), "{refused:?}");
    assert!(lab.t.policy().refusals().inbound >= 1);
    assert!(lab.is_open(relayed.id), "the relayed connection is kept");
    assert!(
        !lab.d_t_conns().any(|c| !c.relayed),
        "no direct connection between D and T: {:?}",
        lab.conns
    );
    // D's side of the relayed connection, which may be reported after T's.
    lab.drive_until("D has its relayed connection to T", |lab, _| {
        lab.conns
            .iter()
            .any(|c| c.who == Who::D && c.peer == t && c.relayed)
            .then_some(())
    })
    .await;
}

/// The refusal branch for a relayed inbound connection, on a real circuit.
/// libp2p reports a relayed connection's route as the address of the
/// connection to the relay it arrived over. Here that connection was opened by
/// R (so its address carries no peer id) and T's only entry pins R's peer id:
/// the connection to R is kept (R's peer id is checked once known), but the
/// route of every circuit over it names no peer, so the circuit is refused.
/// With a plain address entry the route matches whenever the connection to
/// the relay did; this is the one way a route can fail after its relay
/// connection passed, and it fails closed.
#[tokio::test]
async fn a_relayed_inbound_connection_is_refused_when_its_route_does_not_match_the_list() {
    let mut lab = Lab::new(Relay::Serving, &[Allow::RelayPinned], &[]).await;
    let (r, t, d) = (lab.r_id, lab.t_id, lab.d_id);
    lab.connect(Who::R, Who::T).await;
    lab.drive_until("T keeps R's connection", |lab, _| {
        lab.conns
            .iter()
            .any(|c| c.who == Who::T && c.peer == r && !c.relayed)
            .then_some(())
    })
    .await;
    // The reservation goes over that connection.
    lab.reserve().await;
    assert!(
        lab.conns
            .iter()
            .filter(|c| c.who == Who::T && c.peer == r)
            .count()
            == 1,
        "T opened no connection of its own to R: {:?}",
        lab.conns
    );

    let circuit = lab.circuit_to_t();
    lab.d.inner.dial(circuit).expect("the dial starts");
    let refused = lab
        .drive_until("T refuses D's relayed connection", |lab, _| {
            lab.failures
                .iter()
                .find(|f| f.who == Who::T && f.inbound && f.relayed)
                .cloned()
        })
        .await;
    assert!(refused.is_policy_denial(), "{refused:?}");
    assert!(lab.t.policy().refusals().inbound >= 1);
    assert!(
        !lab.conns.iter().any(|c| c.who == Who::T && c.peer == d),
        "T never kept a connection from D: {:?}",
        lab.conns
    );
    assert!(lab.conns.iter().all(|c| !(c.who == Who::D && c.peer == t)));
}

/// A relayed address a peer advertises through Identify is kept out of the
/// peer stores unless its relay is allowed. T holds a reservation at R, so
/// it advertises an address through R. D connects to T directly.
#[tokio::test]
async fn a_relayed_address_from_identify_is_stored_only_through_an_allowed_relay() {
    // (D's list, whether T's address through R may be stored)
    for (d_allow, stored_expected) in [
        (&[Allow::Target][..], false),
        (&[Allow::Target, Allow::Relay][..], true),
    ] {
        let mut lab = Lab::new(Relay::Serving, &[], d_allow).await;
        lab.reserve().await;
        let t = lab.t_id;
        lab.connect(Who::D, Who::T).await;
        lab.wait_identified(Who::D, Who::T).await;
        let advertised: Vec<Multiaddr> = lab
            .identified
            .iter()
            .filter(|(w, p, _)| *w == Who::D && *p == t)
            .flat_map(|(_, _, addrs)| addrs.iter().filter(|a| is_relayed(a)).cloned())
            .collect();
        assert!(
            !advertised.is_empty(),
            "T advertised an address through R, so the path was exercised"
        );
        let stored = kad_addresses(&mut lab.d, t);
        assert!(stored.iter().any(|a| !is_relayed(a)), "{stored:?}");
        let stored_relayed = stored.iter().any(is_relayed);
        assert_eq!(
            stored_relayed, stored_expected,
            "list {d_allow:?}: advertised {advertised:?}, stored {stored:?}"
        );
        if !stored_expected {
            assert!(lab.d.policy().refusals().identify >= 1);
        }
    }
}

/// `relay_server` is off by default, and `omni-node` has no option to turn it
/// on: a default node denies every reservation.
#[tokio::test]
async fn a_default_node_denies_relay_reservations() {
    assert!(!NetConfig::default().relay_server);
    let mut lab = Lab::new(Relay::Default, &[], &[]).await;
    let t = lab.t_id;
    let circuit = lab.circuit();
    let l = lab
        .t
        .inner
        .listen_on(circuit)
        .expect("T asks R for a reservation");
    // T's listener and R's report of the denial arrive in either order.
    let reason = lab
        .drive_until("R denies T and T's circuit listener closes", |lab, _| {
            lab.listeners_closed
                .iter()
                .find(|c| c.0 == Who::T && c.1 == l)
                .map(|c| c.2.clone())
                .filter(|_| lab.denied.contains(&t))
        })
        .await;
    assert!(reason.is_err(), "the reservation failed: {reason:?}");
    assert_eq!(lab.denied, vec![t]);
    assert!(lab.reservations.is_empty());
    assert!(!lab.t_listens_relayed());
}

// ── DCUtR ─────────────────────────────────────────────────────────────────────

/// Hands `who`'s DCUtR the address its peers observed for it (its loopback
/// QUIC address) as an upgrade candidate, so that each upgrade attempt dials
/// and the lists can be seen judging the dials.
fn offer_observed_address(lab: &mut Lab, who: Who) {
    let observed = quic(lab.port(who));
    let dcutr = &mut lab.swarm(who).inner.behaviour_mut().dcutr;
    dcutr.on_swarm_event(FromSwarm::NewExternalAddrCandidate(
        NewExternalAddrCandidate { addr: &observed },
    ));
}

/// The DCUtR sequence the tests below run. D connects to R first, and both D
/// and T have heard Identify from R, so each has its observed address, which
/// each is handed as its DCUtR candidate ([`offer_observed_address`]). D dials
/// T through R; T, which accepted the relayed connection, starts the upgrade;
/// both sides dial the address the other offered.
async fn relayed_d_to_t(t_allow: &[Allow], d_allow: &[Allow]) -> (Lab, Conn) {
    let mut lab = Lab::new(Relay::Serving, t_allow, d_allow).await;
    let t = lab.t_id;
    lab.connect(Who::D, Who::R).await;
    lab.wait_identified(Who::D, Who::R).await;
    lab.reserve().await;
    lab.wait_identified(Who::T, Who::R).await;
    offer_observed_address(&mut lab, Who::T);
    offer_observed_address(&mut lab, Who::D);
    let circuit = lab.circuit_to_t();
    lab.d.inner.dial(circuit).expect("the dial starts");
    let relayed = lab
        .drive_until("D connects to T through R", |lab, _| {
            lab.conns
                .iter()
                .find(|c| c.who == Who::D && c.peer == t && c.relayed)
                .cloned()
        })
        .await;
    (lab, relayed)
}

/// Positive control: with both lists allowing loopback (the gate and the
/// inbound policy active, mDNS off) and the observed addresses offered,
/// DCUtR upgrades the relayed connection to a direct one.
#[tokio::test]
async fn dcutr_upgrades_a_relayed_connection_when_the_lists_allow_it() {
    let (mut lab, relayed) = relayed_d_to_t(&[Allow::Loopback], &[Allow::Loopback]).await;
    assert!(lab.t.policy().is_restricted() && lab.d.policy().is_restricted());
    assert!(!lab.d.mdns_enabled() && !lab.t.mdns_enabled());
    let (t, d) = (lab.t_id, lab.d_id);
    let direct = lab
        .drive_until("DCUtR upgrades the connection", |lab, _| {
            lab.dcutr.iter().find_map(|(w, p, res)| match res {
                Ok(id) if (*w == Who::D && *p == t) || (*w == Who::T && *p == d) => Some(*id),
                _ => None,
            })
        })
        .await;
    let conn = lab
        .d_t_conns()
        .find(|c| c.id == direct)
        .cloned()
        .expect("the upgraded connection was established");
    assert!(!conn.relayed, "{conn:?}");
    assert!(relayed.relayed);
}

/// D (the side that dialled through R) allows only R. Both halves of each
/// upgrade attempt meet D's list: D's dials to T's offered address are
/// refused at D's transport, and T's dials to D (QUIC from T's listen port,
/// the simultaneous-open half) are refused by D's inbound policy. T gives
/// the upgrade up after three attempts, and the connection stays relayed: no
/// direct connection between D and T ever exists.
#[tokio::test]
async fn a_dcutr_dial_outside_the_dialers_list_is_refused_and_the_connection_stays_relayed() {
    let (mut lab, relayed) = relayed_d_to_t(&[Allow::Loopback], &[Allow::Relay]).await;
    let (t, d) = (lab.t_id, lab.d_id);
    let given_up = lab
        .drive_until("T gives the upgrade up", |lab, _| {
            if let Some(c) = lab.d_t_conns().find(|c| !c.relayed) {
                panic!("a direct connection between D and T: {c:?}");
            }
            lab.dcutr.iter().find_map(|(w, p, res)| match res {
                Err(e) if *w == Who::T && *p == d => Some(e.clone()),
                Ok(_) => panic!("DCUtR succeeded: {:?}", lab.dcutr),
                _ => None,
            })
        })
        .await;
    assert!(
        given_up.contains("Giving up after 3 dial attempts"),
        "{given_up}"
    );
    let t_port = format!("/udp/{}/quic-v1", lab.t_port);
    let refused: Vec<&Failure> = lab
        .failures
        .iter()
        .filter(|f| f.who == Who::D && f.peer == Some(t) && f.is_gate_refusal())
        .collect();
    assert!(
        !refused.is_empty() && refused.iter().any(|f| f.detail.contains(&t_port)),
        "D's dials to T's direct address were refused at its transport: {:#?}",
        lab.failures
    );
    assert!(
        lab.failures.iter().any(|f| f.who == Who::D
            && !f.relayed
            && f.is_policy_denial()
            && f.detail.contains(&t_port)),
        "T's upgrade dial was refused as inbound at D: {:#?}",
        lab.failures
    );
    let r = lab.d.policy().refusals();
    assert!(r.dial >= 1 && r.inbound >= 1, "{r:?}");
    assert!(lab.d_t_conns().all(|c| c.relayed), "{:?}", lab.conns);
    assert!(lab.is_open(relayed.id), "the relayed connection is kept");
}

/// T (the side that accepted the relayed connection, and starts the upgrade)
/// allows only R. Its upgrade dials to D are refused at its transport, D's
/// upgrade dials to T are refused by its inbound policy, T gives the upgrade
/// up after three attempts, and the connection stays relayed.
#[tokio::test]
async fn a_dcutr_hole_punch_outside_the_listeners_list_is_refused_and_so_is_its_counterpart() {
    let (mut lab, relayed) = relayed_d_to_t(&[Allow::Relay], &[Allow::Loopback]).await;
    let d = lab.d_id;
    let given_up = lab
        .drive_until(
            "T gives the upgrade up and refuses D's direct dial",
            |lab, _| {
                if let Some(c) = lab.d_t_conns().find(|c| !c.relayed) {
                    panic!("a direct connection between D and T: {c:?}");
                }
                if lab.dcutr.iter().any(|(_, _, res)| res.is_ok()) {
                    panic!("DCUtR succeeded: {:?}", lab.dcutr);
                }
                let inbound_refused = lab
                    .failures
                    .iter()
                    .any(|f| f.who == Who::T && !f.relayed && f.is_policy_denial());
                lab.dcutr
                    .iter()
                    .find_map(|(w, p, res)| match res {
                        Err(e) if *w == Who::T && *p == d => Some(e.clone()),
                        _ => None,
                    })
                    .filter(|_| inbound_refused)
            },
        )
        .await;
    assert!(
        given_up.contains("Giving up after 3 dial attempts"),
        "{given_up}"
    );
    let d_port = format!("/udp/{}/quic-v1", lab.d_port);
    let punches: Vec<&Failure> = lab
        .failures
        .iter()
        .filter(|f| f.who == Who::T && f.peer == Some(d) && f.is_gate_refusal())
        .collect();
    assert!(
        punches.len() >= 3 && punches.iter().any(|f| f.detail.contains(&d_port)),
        "every upgrade dial to D was refused at T's transport: {:#?}",
        lab.failures
    );
    let r = lab.t.policy().refusals();
    assert!(r.dial >= 3 && r.inbound >= 1, "{r:?}");
    assert!(lab.d_t_conns().all(|c| c.relayed), "{:?}", lab.conns);
    assert!(lab.is_open(relayed.id), "the relayed connection is kept");
}
