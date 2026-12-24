use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use futures::StreamExt;
use libp2p::{
    Multiaddr, PeerId,
    core::{
        Transport,
        muxing::StreamMuxerBox,
        transport::{Boxed, timeout::TransportTimeout},
        upgrade::Version,
    },
    dcutr, gossipsub, identify,
    identity::Keypair,
    mdns, noise, quic, relay,
    request_response::{
        self, InboundRequestId, OutboundRequestId, ProtocolSupport, ResponseChannel,
    },
    swarm::{SwarmEvent, behaviour::toggle::Toggle},
    yamux,
};
use tokio::sync::{mpsc, oneshot};
use tracing::{debug, info, warn};

use omni_types::config::NetConfig;

use crate::{
    behaviour::{OmniNodeBehaviour, OmniNodeBehaviourEvent},
    codec::{SHARD_XFER_PROTOCOL, ShardRequest, ShardResponse},
    discovery,
    drain::{self, DrainOutcome, DrainReport, DrainStep, RecentPublish, RecentPublishes},
    events::OmniNetEvent,
    gate::{Gated, OutboundGate, PolicyBehaviour},
    gossip::GossipManager,
    nat::{self, NatStatus},
    policy::{NetPolicy, PolicySource},
    request::{Completion, PendingRequests, RequestError},
    tensor_codec::{TENSOR_XFER_PROTOCOL, TensorRequest, TensorResponse},
};

// ── SwarmCommand ──────────────────────────────────────────────────────────────

/// Commands sent from the [`crate::OmniNet`] handle into the running swarm loop.
#[derive(Debug)]
pub enum SwarmCommand {
    /// Publish bytes to a named Gossipsub topic.
    Publish { topic: String, data: Vec<u8> },

    /// Dial a peer at an explicit multiaddr, bypassing discovery.
    Dial { addr: Multiaddr },

    /// Send a shard request to a remote peer.
    ///
    /// `completion` is this request's private delivery channel. When it is
    /// `Some`, the response — or the failure — is handed to that one caller
    /// and is NOT published on the shared event stream, so two concurrent
    /// requests to the same peer cannot be confused for one another. `None`
    /// keeps the pre-correlation behaviour: the result is broadcast as
    /// [`OmniNetEvent::ShardReceived`] / [`OmniNetEvent::ShardRequestFailed`].
    RequestShard {
        peer_id: PeerId,
        request: ShardRequest,
        completion: Option<Completion<ShardResponse>>,
    },

    /// Send a shard response on a stored response channel.
    SendShardResponse { channel_id: u64, response: ShardResponse },

    /// Send a tensor (hidden-state activation) to a remote pipeline stage.
    ///
    /// `completion` carries the same meaning as on
    /// [`SwarmCommand::RequestShard`].
    RequestTensor {
        peer_id: PeerId,
        request: TensorRequest,
        completion: Option<Completion<TensorResponse>>,
    },

    /// Send a tensor acknowledgment on a stored response channel.
    SendTensorResponse { channel_id: u64, response: TensorResponse },

    /// Report the addresses the swarm is listening on, from its own state.
    ///
    /// Answered at once when the swarm already has at least one; otherwise
    /// the reply is held and sent with the first address the transport
    /// reports. Unlike [`OmniNetEvent::Listening`], which is delivered on the
    /// best-effort event lane, this answer cannot be dropped.
    ListenAddrs {
        reply: tokio::sync::oneshot::Sender<Vec<Multiaddr>>,
    },

    /// Exit the event loop cleanly, after a bounded drain of recently
    /// published gossip (see [`crate::drain`]).
    ///
    /// `drain` is the grace each recent publish is given; zero exits at once,
    /// as the loop did before the drain existed. `done`, when present, is
    /// answered with the drain's report once the loop has stopped — after the
    /// swarm, and with it every connection, has been released.
    Shutdown {
        drain: Duration,
        done: Option<oneshot::Sender<DrainReport>>,
    },
}

impl SwarmCommand {
    /// Short name for logs; never the payload.
    fn kind(&self) -> &'static str {
        match self {
            SwarmCommand::Publish { .. } => "publish",
            SwarmCommand::Dial { .. } => "dial",
            SwarmCommand::RequestShard { .. } => "request_shard",
            SwarmCommand::SendShardResponse { .. } => "send_shard_response",
            SwarmCommand::RequestTensor { .. } => "request_tensor",
            SwarmCommand::SendTensorResponse { .. } => "send_tensor_response",
            SwarmCommand::ListenAddrs { .. } => "listen_addrs",
            SwarmCommand::Shutdown { .. } => "shutdown",
        }
    }
}

// ── PendingInbound ───────────────────────────────────────────────────────────

/// Tracks an inbound request's response channel alongside its libp2p
/// `InboundRequestId` so we can clean up state on `InboundFailure` or
/// `ResponseSent` — preventing a memory leak if the caller never responds.
struct PendingInbound<T> {
    channel: ResponseChannel<T>,
    request_id: InboundRequestId,
}

// ── OmniSwarm ─────────────────────────────────────────────────────────────────

/// Owns the [`libp2p::Swarm`] and the [`GossipManager`].
/// Constructed by [`OmniSwarm::build`] and consumed by [`OmniSwarm::run`].
pub struct OmniSwarm {
    inner:  libp2p::Swarm<OmniNodeBehaviour>,
    gossip: GossipManager,

    /// Inbound shard channels keyed by our monotonic channel_id.
    pending_shard_channels: HashMap<u64, PendingInbound<ShardResponse>>,
    /// Reverse index: InboundRequestId → channel_id for cleanup on failure/sent.
    pending_shard_by_req: HashMap<InboundRequestId, u64>,

    /// Inbound tensor channels keyed by our monotonic channel_id.
    pending_tensor_channels: HashMap<u64, PendingInbound<TensorResponse>>,
    /// Reverse index: InboundRequestId → channel_id for cleanup on failure/sent.
    pending_tensor_by_req: HashMap<InboundRequestId, u64>,

    /// Monotonic counter shared across shard and tensor channel IDs.
    next_channel_id: u64,

    // ── Outbound correlation ─────────────────────────────────────────────
    //
    // Keyed by the `OutboundRequestId` that `send_request` returns — the only
    // identifier that distinguishes two concurrent requests to one peer. Both
    // tables are emptied on every exit from `run`, so a caller is never left
    // waiting on a response the loop can no longer deliver.
    /// Callers waiting on a solicited shard response.
    pending_shard_requests: PendingRequests<OutboundRequestId, ShardResponse>,
    /// Callers waiting on a solicited tensor acknowledgment.
    pending_tensor_requests: PendingRequests<OutboundRequestId, TensorResponse>,

    // ── WAN state ────────────────────────────────────────────────────────

    /// Peers known to have open NATs — candidates for relay reservations.
    relay_peers: Vec<PeerId>,

    /// Current NAT status as determined by AutoNAT.
    nat_status: NatStatus,

    /// The relay peer we currently hold a reservation with, if any.
    /// Prevents spamming the same relay on repeated StatusChanged::Private.
    active_relay_reservation: Option<PeerId>,

    /// [`SwarmCommand::ListenAddrs`] callers waiting for the first listen
    /// address. Answered on the next `NewListenAddr`; dropped (so the caller
    /// sees the loop is gone) on every exit from `run`.
    listen_waiters: Vec<tokio::sync::oneshot::Sender<Vec<Multiaddr>>>,

    /// Gossip this node published recently, which a shutdown drains before
    /// the swarm is dropped. See [`crate::drain`].
    recent_publishes: RecentPublishes,

    /// Issue #158: mDNS switch, outbound allow-list and refusal counters,
    /// shared with the transport gate and the policy behaviours.
    policy: Arc<NetPolicy>,

    /// Unit tests only: holds one message at the transport until the swarm is
    /// driven after a stop request. See [`crate::drain::hold`].
    #[cfg(test)]
    write_hold: Option<crate::drain::hold::WriteHold>,
}

impl OmniSwarm {
    /// Construct and configure the Swarm.
    ///
    /// Transport:  QUIC + relay-client (for /p2p-circuit addresses), behind
    ///             the outbound allow-list gate ([`crate::gate`]; a
    ///             pass-through when `config.outbound_allow` is empty)
    /// Behaviour:  mDNS + Gossipsub + Identify + Kademlia + AutoNAT +
    ///             Relay (server) + Relay (client) + DCUtR +
    ///             shard xfer + tensor xfer
    /// Listener:   `0.0.0.0:<config.listen_port>` (0 = OS-assigned)
    pub fn build(config: &NetConfig) -> Result<Self> {
        let gossip_cfg = gossipsub::ConfigBuilder::default()
            .heartbeat_interval(Duration::from_secs(10))
            .validation_mode(gossipsub::ValidationMode::Strict)
            .history_length(10)
            .history_gossip(3)
            .build()
            .map_err(|msg| anyhow::anyhow!("gossipsub config error: {msg}"))?;

        let relay_server_enabled = config.relay_server;
        let mdns_enabled = config.mdns;
        // Issue #158: a malformed entry fails the build, so a node never runs
        // with a policy other than the one its operator wrote.
        let policy = Arc::new(
            NetPolicy::from_config(config)
                .map_err(|e| anyhow::anyhow!("NetConfig.outbound_allow: {e}"))?,
        );
        policy.log_effective();

        // Stage 12.6 — branch on the operator's identity policy.
        // `Ephemeral` reproduces pre-12.6 behavior (fresh Ed25519
        // each `OmniNet::new`); `KeypairProtobufBytes(_)` decodes
        // an existing libp2p Keypair so `local_peer_id()` is
        // stable across restarts.
        use omni_types::config::NetIdentity;
        let keypair = match &config.identity {
            NetIdentity::Ephemeral => Keypair::generate_ed25519(),
            NetIdentity::KeypairProtobufBytes(bytes) => {
                crate::identity::decode_keypair_protobuf(bytes).map_err(|e| {
                    anyhow::anyhow!("NetConfig.identity: malformed keypair protobuf bytes: {e}")
                })?
            }
        };
        let local_peer_id = keypair.public().to_peer_id();

        // The transport is the stack `SwarmBuilder` produced before issue
        // #158 (`.with_quic().with_relay_client(noise, yamux)`, behind its
        // 10 s connection timeout), composed by hand so that the outbound
        // gate can sit outside all of it. Relay circuits run over TCP-like
        // streams, so they need Noise + Yamux even though the primary
        // transport is QUIC (which has encryption and multiplexing built in).
        let (transport, relay_client) = build_transport(&keypair, policy.clone())?;
        #[cfg(test)]
        let write_hold = crate::drain::hold::take_for_build();
        #[cfg(test)]
        let transport = match &write_hold {
            Some(hold) => hold.wrap(transport),
            None => transport,
        };

        // ── Existing protocols ────────────────────────────────────────────
        // Disabled mDNS is not constructed at all: no socket, no
        // announcement, no discovery.
        let mdns = Toggle::from(
            mdns_enabled
                .then(|| mdns::tokio::Behaviour::new(mdns::Config::default(), local_peer_id))
                .transpose()?,
        );

        let gossipsub = gossipsub::Behaviour::new(
            gossipsub::MessageAuthenticity::Signed(keypair.clone()),
            gossip_cfg,
        )
        .map_err(|msg| anyhow::anyhow!("gossipsub init: {msg}"))?;

        let identify = identify::Behaviour::new(identify::Config::new(
            "/omni-node/0.1.0".into(),
            keypair.public(),
        ));

        let shard_xfer = request_response::Behaviour::new(
            [(SHARD_XFER_PROTOCOL.to_string(), ProtocolSupport::Full)],
            request_response::Config::default().with_request_timeout(Duration::from_secs(120)),
        );

        let tensor_xfer = request_response::Behaviour::new(
            [(TENSOR_XFER_PROTOCOL.to_string(), ProtocolSupport::Full)],
            request_response::Config::default().with_request_timeout(Duration::from_secs(60)),
        );

        // ── New WAN protocols ─────────────────────────────────────────────
        let kademlia = discovery::build_kademlia(local_peer_id);
        let autonat = nat::build_autonat(local_peer_id);
        let relay = nat::build_relay_server(local_peer_id, relay_server_enabled);
        let dcutr = dcutr::Behaviour::new(local_peer_id);

        let behaviour = OmniNodeBehaviour {
            // Built only under an allow-list, so a default node composes
            // exactly the behaviours it did before.
            policy: Toggle::from(
                policy
                    .is_restricted()
                    .then(|| PolicyBehaviour::new(policy.clone())),
            ),
            mdns: Gated::new(mdns, PolicySource::Mdns, policy.clone()),
            gossipsub,
            identify: Gated::new(identify, PolicySource::Identify, policy.clone()),
            shard_xfer,
            tensor_xfer,
            kademlia: Gated::new(kademlia, PolicySource::Kad, policy.clone()),
            autonat,
            relay,
            relay_client,
            dcutr,
        };

        let mut swarm = libp2p::Swarm::new(
            transport,
            behaviour,
            local_peer_id,
            // Keep idle QUIC connections alive between pipeline requests.
            libp2p::swarm::Config::with_tokio_executor()
                .with_idle_connection_timeout(Duration::from_secs(60)),
        );

        // ── Bind QUIC listener ───────────────────────────────────────────
        let listen_addr: Multiaddr =
            format!("/ip4/0.0.0.0/udp/{}/quic-v1", config.listen_port)
                .parse()
                .context("invalid QUIC listen multiaddr")?;

        swarm
            .listen_on(listen_addr)
            .context("failed to bind QUIC listener")?;

        // ── Seed DHT from bootstrap peers ────────────────────────────────
        if !config.bootstrap_peers.is_empty() {
            discovery::bootstrap_dht(&mut swarm, &config.bootstrap_peers, &policy)?;
        }

        Ok(Self {
            inner: swarm,
            gossip: GossipManager::new(),
            pending_shard_channels: HashMap::new(),
            pending_shard_by_req: HashMap::new(),
            pending_tensor_channels: HashMap::new(),
            pending_tensor_by_req: HashMap::new(),
            next_channel_id: 0,
            pending_shard_requests: PendingRequests::new(),
            pending_tensor_requests: PendingRequests::new(),
            relay_peers: Vec::new(),
            nat_status: NatStatus::Unknown,
            active_relay_reservation: None,
            listen_waiters: Vec::new(),
            recent_publishes: RecentPublishes::new(),
            policy,
            #[cfg(test)]
            write_hold,
        })
    }

    /// The network policy this swarm runs under: the effective mDNS switch
    /// and allow-list, and the refusal counters (issue #158).
    pub fn policy(&self) -> Arc<NetPolicy> {
        self.policy.clone()
    }

    /// Subscribe the node to all OmniNode Gossipsub topics.
    pub fn subscribe_all_topics(&mut self) -> Result<()> {
        self.gossip
            .subscribe_all(&mut self.inner.behaviour_mut().gossipsub)
    }

    /// Whether the mDNS behaviour was constructed. `false` exactly when
    /// [`NetConfig::mdns`] was `false` (issue #158).
    pub fn mdns_enabled(&self) -> bool {
        self.inner.behaviour().mdns.is_enabled()
    }

    /// Stage 12.5-pre — return the local libp2p `PeerId`. Cheap copy.
    /// Internally delegates to `Swarm::local_peer_id`; captured by
    /// `OmniNet::new` before the run loop is spawned so callers can
    /// read it without re-entering the swarm task.
    pub fn local_peer_id(&self) -> PeerId {
        *self.inner.local_peer_id()
    }

    /// Publish bytes to a named topic from within the event loop.
    ///
    /// Success means gossipsub queued the message for at least one peer, not
    /// that it left the node. The publish is recorded so that a shutdown
    /// requested shortly afterwards keeps the swarm running long enough for
    /// the queue to be written out (see [`crate::drain`]).
    pub fn publish(&mut self, topic: &str, data: Vec<u8>) -> Result<()> {
        let message_id = self
            .gossip
            .publish(&mut self.inner.behaviour_mut().gossipsub, topic, data)?;
        let topic_hash = gossipsub::IdentTopic::new(topic).hash();
        let recipients = self
            .inner
            .behaviour()
            .gossipsub
            .all_peers()
            .filter(|(_, topics)| topics.contains(&&topic_hash))
            .map(|(peer, _)| *peer)
            .collect();
        self.recent_publishes.record(RecentPublish {
            at: Instant::now(),
            topic: topic.to_string(),
            message_id,
            recipients,
        });
        Ok(())
    }

    /// The core async event loop.
    ///
    /// Runs until a [`SwarmCommand::Shutdown`] is received or every sender of
    /// `cmd_rx` is dropped, then drains recently published gossip for at most
    /// the requested grace ([`crate::drain::DEFAULT_SHUTDOWN_DRAIN`] when the
    /// senders were dropped) before returning. Forwards all meaningful events
    /// to `event_tx`, during the drain as well.
    ///
    /// The loop never awaits a consumer. Unsolicited events go out through
    /// `event_tx.try_send`, and solicited results go out through a `oneshot`,
    /// which also never blocks. Awaiting either here would deadlock the node:
    /// consumers issue requests from inside their event handling, and those
    /// commands are serviced only by this loop.
    ///
    /// On every exit — clean shutdown or a dropped command channel — every
    /// retained request is completed with [`RequestError::RouterGone`].
    pub async fn run(
        mut self,
        event_tx:   mpsc::Sender<OmniNetEvent>,
        mut cmd_rx: mpsc::Receiver<SwarmCommand>,
    ) -> Result<()> {
        let (grace, mut waiters) = loop {
            tokio::select! {
                // ── Swarm events ──────────────────────────────────────────────
                event = self.inner.select_next_some() => {
                    self.handle_swarm_event(event, &event_tx);
                }

                // ── Commands from OmniNet API ──────────────────────────────────
                cmd = cmd_rx.recv() => {
                    match cmd {
                        Some(SwarmCommand::Publish { topic, data }) => {
                            if let Err(e) = self.publish(&topic, data) {
                                warn!(%e, %topic, "gossipsub publish failed");
                            }
                        }
                        Some(SwarmCommand::Dial { addr }) => {
                            if let Err(e) = self.inner.dial(addr.clone()) {
                                warn!(%e, %addr, "dial failed");
                            }
                        }
                        Some(SwarmCommand::RequestShard { peer_id, request, completion }) => {
                            // Capture the id the moment the request exists.
                            // This is the only point at which the caller's
                            // completion channel can be tied to the wire.
                            let request_id = self.inner.behaviour_mut().shard_xfer
                                .send_request(&peer_id, request);
                            if let Some(completion) = completion {
                                self.pending_shard_requests.insert(request_id, completion);
                                debug!(
                                    %request_id,
                                    inflight = self.pending_shard_requests.len(),
                                    "shard request correlated"
                                );
                            }
                        }
                        Some(SwarmCommand::SendShardResponse { channel_id, response }) => {
                            if let Some(pending) = self.pending_shard_channels.remove(&channel_id) {
                                self.pending_shard_by_req.remove(&pending.request_id);
                                if let Err(resp) = self.inner.behaviour_mut().shard_xfer
                                    .send_response(pending.channel, response)
                                {
                                    warn!(cid = %resp.cid, "failed to send shard response — channel closed");
                                }
                            } else {
                                warn!(channel_id, "no pending channel for shard response");
                            }
                        }
                        Some(SwarmCommand::RequestTensor { peer_id, request, completion }) => {
                            let request_id = self.inner.behaviour_mut().tensor_xfer
                                .send_request(&peer_id, request);
                            if let Some(completion) = completion {
                                self.pending_tensor_requests.insert(request_id, completion);
                                debug!(
                                    %request_id,
                                    inflight = self.pending_tensor_requests.len(),
                                    "tensor request correlated"
                                );
                            }
                        }
                        Some(SwarmCommand::SendTensorResponse { channel_id, response }) => {
                            if let Some(pending) = self.pending_tensor_channels.remove(&channel_id) {
                                self.pending_tensor_by_req.remove(&pending.request_id);
                                if let Err(resp) = self.inner.behaviour_mut().tensor_xfer
                                    .send_response(pending.channel, response)
                                {
                                    warn!(
                                        session = %resp.session_id,
                                        "failed to send tensor response — channel closed"
                                    );
                                }
                            } else {
                                warn!(channel_id, "no pending channel for tensor response");
                            }
                        }
                        Some(SwarmCommand::ListenAddrs { reply }) => {
                            let addrs: Vec<Multiaddr> = self.inner.listeners().cloned().collect();
                            if addrs.is_empty() {
                                self.listen_waiters.push(reply);
                            } else {
                                // A caller that stopped waiting is not an error.
                                let _ = reply.send(addrs);
                            }
                        }
                        Some(SwarmCommand::Shutdown { drain, done }) => {
                            break (drain, done.into_iter().collect::<Vec<_>>());
                        }
                        None => break (drain::DEFAULT_SHUTDOWN_DRAIN, Vec::new()),
                    }
                }
            }
        };

        #[cfg(test)]
        if let Some(hold) = &self.write_hold {
            hold.stop_requested();
        }
        let report = self.drain(grace, &event_tx, &mut cmd_rx, &mut waiters).await;
        let released = self.release_pending_requests();
        info!(
            released,
            drain = report.outcome.as_str(),
            drain_waited_ms = report.waited.as_millis() as u64,
            "swarm event loop shutting down"
        );
        // Answered only after the swarm is gone, so a caller that exits the
        // process on this answer cannot cut the drain short.
        drop(self);
        for done in waiters {
            // A caller that stopped waiting is not an error.
            let _ = done.send(report.clone());
        }
        Ok(())
    }

    // ── Private: shutdown drain ──────────────────────────────────────────────

    /// Keep driving the swarm until the gossip this node published recently
    /// has had `requested` (capped) of network service, then report.
    ///
    /// Swarm events are handled exactly as in the main loop. New commands are
    /// refused — the node is stopping, and accepting a publish would extend
    /// the drain — except a further `Shutdown`, whose caller is answered with
    /// this drain's report.
    async fn drain(
        &mut self,
        requested: Duration,
        event_tx: &mpsc::Sender<OmniNetEvent>,
        cmd_rx: &mut mpsc::Receiver<SwarmCommand>,
        waiters: &mut Vec<oneshot::Sender<DrainReport>>,
    ) -> DrainReport {
        let grace = drain::effective_grace(requested);
        if grace < requested {
            warn!(
                requested_ms = requested.as_millis() as u64,
                grace_ms = grace.as_millis() as u64,
                "shutdown drain capped"
            );
        }
        let started = Instant::now();
        let publishes_in_window = self.recent_publishes.in_window(started, grace).count();
        let waited_for_any = publishes_in_window > 0;
        if waited_for_any {
            debug!(
                publishes = publishes_in_window,
                grace_ms = grace.as_millis() as u64,
                "draining recently published gossip before shutdown"
            );
        }
        let mut commands_open = true;

        let outcome = loop {
            let step = drain::next_step(
                Instant::now(),
                grace,
                &self.recent_publishes,
                waited_for_any,
                |peer| self.inner.is_connected(peer),
            );
            let deadline = match step {
                DrainStep::Exit(outcome) => break outcome,
                DrainStep::WaitUntil(deadline) => deadline,
            };
            tokio::select! {
                event = self.inner.select_next_some() => {
                    self.handle_swarm_event(event, event_tx);
                }
                cmd = cmd_rx.recv(), if commands_open => {
                    match cmd {
                        Some(SwarmCommand::Shutdown { done, .. }) => waiters.extend(done),
                        Some(other) => {
                            warn!(command = other.kind(), "command refused: node is shutting down");
                        }
                        None => commands_open = false,
                    }
                }
                _ = tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)) => {}
            }
        };

        let (recipients, recipients_connected) = drain::recipients_in_window(
            started,
            grace,
            &self.recent_publishes,
            |peer| self.inner.is_connected(peer),
        );
        let report = DrainReport {
            outcome,
            grace,
            waited: started.elapsed(),
            publishes_in_window,
            recipients_connected,
        };
        if waited_for_any {
            // What the drain held the node up for. The send queue itself is
            // not observable (see `crate::drain`), so this lists what was
            // inside the window, not what was confirmed delivered.
            let topics: std::collections::BTreeSet<&str> = self
                .recent_publishes
                .in_window(started, grace)
                .map(|p| p.topic.as_str())
                .collect();
            for p in self.recent_publishes.in_window(started, grace) {
                debug!(
                    topic = %p.topic,
                    message_id = %p.message_id,
                    recipients = p.recipients.len(),
                    "publish held by shutdown drain"
                );
            }
            if outcome == DrainOutcome::RecipientsGone {
                warn!(
                    publishes = publishes_in_window,
                    recipients,
                    waited_ms = report.waited.as_millis() as u64,
                    grace_ms = grace.as_millis() as u64,
                    ?topics,
                    "shutdown drain ended early: every peer the recent publishes were \
                     queued for disconnected; they may not have been delivered"
                );
            } else {
                info!(
                    publishes = publishes_in_window,
                    recipients,
                    recipients_connected,
                    waited_ms = report.waited.as_millis() as u64,
                    grace_ms = grace.as_millis() as u64,
                    ?topics,
                    "shutdown drain finished: recent publishes kept on the network for the grace period"
                );
            }
        }
        report
    }

    // ── Private: outbound correlation teardown ───────────────────────────────

    /// Complete every retained outbound request with
    /// [`RequestError::RouterGone`] and empty both tables.
    ///
    /// Returns how many callers were released. Dropping the tables instead
    /// would also wake the callers — a dropped `oneshot::Sender` closes the
    /// channel — but doing it explicitly makes the reason legible to the
    /// caller and keeps the count observable.
    fn release_pending_requests(&mut self) -> usize {
        let shard = self
            .pending_shard_requests
            .fail_all(RequestError::RouterGone);
        let tensor = self
            .pending_tensor_requests
            .fail_all(RequestError::RouterGone);
        shard + tensor
    }

    // ── Private: inbound channel cleanup ─────────────────────────────────────

    /// Remove a shard inbound channel by its libp2p request ID.
    /// Called on InboundFailure and ResponseSent to prevent memory leaks.
    fn cleanup_shard_inbound(&mut self, request_id: &InboundRequestId) {
        if let Some(channel_id) = self.pending_shard_by_req.remove(request_id) {
            self.pending_shard_channels.remove(&channel_id);
            debug!(%channel_id, %request_id, "cleaned up shard inbound channel");
        }
    }

    /// Remove a tensor inbound channel by its libp2p request ID.
    fn cleanup_tensor_inbound(&mut self, request_id: &InboundRequestId) {
        if let Some(channel_id) = self.pending_tensor_by_req.remove(request_id) {
            self.pending_tensor_channels.remove(&channel_id);
            debug!(%channel_id, %request_id, "cleaned up tensor inbound channel");
        }
    }

    // ── Private event dispatcher ──────────────────────────────────────────────

    fn handle_swarm_event(
        &mut self,
        event:    SwarmEvent<OmniNodeBehaviourEvent>,
        event_tx: &mpsc::Sender<OmniNetEvent>,
    ) {
        match event {
            // ── mDNS ──────────────────────────────────────────────────────
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Mdns(e)) => {
                discovery::handle_mdns_event(
                    e,
                    &mut self.inner.behaviour_mut().gossipsub,
                    &self.policy,
                    event_tx,
                );
            }

            // ── Gossipsub: incoming message ────────────────────────────────
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Gossipsub(
                gossipsub::Event::Message {
                    propagation_source,
                    message,
                    ..
                },
            )) => {
                let topic = message.topic.to_string();
                let data  = message.data;
                info!(
                    from  = %propagation_source,
                    %topic,
                    bytes = data.len(),
                    "gossipsub message received"
                );
                if let Err(e) = event_tx.try_send(OmniNetEvent::MessageReceived {
                    from:  propagation_source,
                    topic,
                    data,
                }) {
                    warn!(%e, "event channel full — dropping MessageReceived");
                }
            }

            // Gossipsub mesh formation events (subscribe/unsubscribe) — debug only.
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Gossipsub(e)) => {
                debug!(?e, "gossipsub mesh event");
            }

            // ── Identify ──────────────────────────────────────────────────
            // CRITICAL: feed identified addresses into Kademlia so the DHT
            // routing table grows beyond just bootstrap peers.
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Identify(
                identify::Event::Received { peer_id, info, .. }
            )) => {
                // Feed every listen address into Kademlia, except those the
                // outbound allow-list refuses (issue #158): a refused address
                // is never stored, so it is never redialled.
                for addr in &info.listen_addrs {
                    if !self
                        .policy
                        .admit(PolicySource::Identify, addr, Some(peer_id))
                    {
                        continue;
                    }
                    self.inner
                        .behaviour_mut()
                        .kademlia
                        .add_address(&peer_id, addr.clone());
                }

                // The address this peer observed for us is a candidate, not a
                // confirmed external address. Identify itself reports it to
                // every behaviour as one (`NewExternalAddrCandidate`): DCUtR
                // offers it for an upgrade and AutoNAT probes it. AutoNAT
                // confirms it (`ExternalAddrConfirmed`) once a dial-back
                // succeeds, and only then is it advertised to other peers. One
                // peer's report is not confirmation.

                // If the peer supports the relay protocol, track it as a
                // candidate relay for NAT traversal.
                let supports_relay = info.protocols.iter().any(|p| {
                    p.as_ref().contains("relay")
                });
                if supports_relay && !self.relay_peers.contains(&peer_id) {
                    self.relay_peers.push(peer_id);
                    debug!(%peer_id, "identified as relay-capable peer");
                }

                debug!(
                    %peer_id,
                    observed_addr = %info.observed_addr,
                    protocols = ?info.protocols,
                    addrs = info.listen_addrs.len(),
                    "identify received — fed addresses into kademlia"
                );
            }

            // Other Identify events (Sent, Pushed, Error).
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Identify(e)) => {
                debug!(?e, "identify event");
            }

            // ── Kademlia DHT ──────────────────────────────────────────────
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Kademlia(e)) => {
                discovery::handle_kademlia_event(
                    e,
                    self.inner.behaviour_mut(),
                    &self.policy,
                    event_tx,
                );
            }

            // ── AutoNAT ──────────────────────────────────────────────────
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Autonat(e)) => {
                // [Fix #4] Pass active_relay_reservation to prevent repeated
                // reservation requests to the same relay.
                nat::handle_autonat_event(
                    e,
                    &self.relay_peers,
                    &mut self.inner,
                    &mut self.nat_status,
                    &mut self.active_relay_reservation,
                    event_tx,
                );
            }

            // ── Relay server ──────────────────────────────────────────────
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Relay(e)) => {
                nat::handle_relay_server_event(e);
            }

            // ── Relay client ─────────────────────────────────────────────
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::RelayClient(e)) => {
                nat::handle_relay_client_event(e, event_tx);
            }

            // ── DCUtR (hole-punching) ─────────────────────────────────────
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Dcutr(e)) => {
                nat::handle_dcutr_event(e, event_tx);
            }

            // ── Shard transfer (Phase 2) ──────────────────────────────────
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::ShardXfer(
                request_response::Event::Message { peer, message, .. }
            )) => {
                match message {
                    request_response::Message::Request { request_id, request, channel, .. } => {
                        let channel_id = self.next_channel_id;
                        self.next_channel_id += 1;
                        info!(
                            %peer,
                            cid = %request.cid,
                            channel_id,
                            "inbound shard request"
                        );
                        // [Fix #1] Only store the channel if the event was
                        // successfully delivered. If the channel is full the
                        // caller will never see the request, so holding the
                        // ResponseChannel would leak forever.
                        match event_tx.try_send(OmniNetEvent::ShardRequested {
                            peer_id: peer,
                            request,
                            channel_id,
                        }) {
                            Ok(()) => {
                                self.pending_shard_channels.insert(channel_id, PendingInbound {
                                    channel,
                                    request_id,
                                });
                                self.pending_shard_by_req.insert(request_id, channel_id);
                            }
                            Err(e) => {
                                warn!(%e, "event channel full — dropping ShardRequested");
                                drop(channel);
                            }
                        }
                    }
                    request_response::Message::Response {
                        request_id,
                        response,
                    } => {
                        info!(
                            %peer,
                            %request_id,
                            cid = %response.cid,
                            offset = response.offset,
                            bytes = response.data.len(),
                            "shard chunk received"
                        );
                        // A solicited response belongs to exactly one caller.
                        // Delivering it on the shared event stream instead
                        // would make it indistinguishable from the response
                        // to any other request to the same peer.
                        if self.pending_shard_requests.contains(&request_id) {
                            self.pending_shard_requests
                                .complete(&request_id, Ok(response));
                            return;
                        }
                        if let Err(e) = event_tx.try_send(OmniNetEvent::ShardReceived {
                            peer_id: peer,
                            response,
                        }) {
                            warn!(%e, "event channel full — dropping ShardReceived");
                        }
                    }
                }
            }

            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::ShardXfer(
                request_response::Event::OutboundFailure {
                    peer,
                    request_id,
                    error,
                    ..
                },
            )) => {
                warn!(%peer, %request_id, %error, "shard request outbound failure");
                // Includes libp2p's own request timeout, so a caller whose
                // peer simply went silent is still completed rather than
                // left waiting.
                if self.pending_shard_requests.contains(&request_id) {
                    self.pending_shard_requests.complete(
                        &request_id,
                        Err(RequestError::Outbound {
                            peer: peer.to_string(),
                            error: error.to_string(),
                        }),
                    );
                    return;
                }
                if let Err(e) = event_tx.try_send(OmniNetEvent::ShardRequestFailed {
                    peer_id: peer,
                    error: error.to_string(),
                }) {
                    warn!(%e, "event channel full — dropping ShardRequestFailed");
                }
            }

            // [Fix #1] Clean up leaked channel on inbound failure.
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::ShardXfer(
                request_response::Event::InboundFailure { peer, request_id, error, .. }
            )) => {
                self.cleanup_shard_inbound(&request_id);
                debug!(%peer, %request_id, %error, "shard inbound failure — channel cleaned up");
            }

            // [Fix #1] Clean up channel after successful response send.
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::ShardXfer(
                request_response::Event::ResponseSent { peer, request_id, .. }
            )) => {
                self.cleanup_shard_inbound(&request_id);
                debug!(%peer, %request_id, "shard response sent — channel cleaned up");
            }

            // ── Tensor transfer (Phase 4) ─────────────────────────────────
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::TensorXfer(
                request_response::Event::Message { peer, message, .. }
            )) => {
                match message {
                    request_response::Message::Request { request_id, request, channel, .. } => {
                        let channel_id = self.next_channel_id;
                        self.next_channel_id += 1;
                        info!(
                            %peer,
                            session = %request.session_id,
                            micro_batch = request.micro_batch_index,
                            from_stage = request.from_stage,
                            to_stage = request.to_stage,
                            bytes = request.data.len(),
                            "inbound tensor request"
                        );
                        // [Fix #1] Only store the channel if the event was
                        // successfully delivered — same pattern as shard.
                        match event_tx.try_send(OmniNetEvent::TensorReceived {
                            peer_id: peer,
                            request,
                            channel_id,
                        }) {
                            Ok(()) => {
                                self.pending_tensor_channels.insert(channel_id, PendingInbound {
                                    channel,
                                    request_id,
                                });
                                self.pending_tensor_by_req.insert(request_id, channel_id);
                            }
                            Err(e) => {
                                warn!(%e, "event channel full — dropping TensorReceived");
                                drop(channel);
                            }
                        }
                    }
                    request_response::Message::Response {
                        request_id,
                        response,
                    } => {
                        info!(
                            %peer,
                            %request_id,
                            session = %response.session_id,
                            micro_batch = response.micro_batch_index,
                            stage = response.stage_index,
                            accepted = response.accepted,
                            "tensor response received"
                        );
                        if self.pending_tensor_requests.contains(&request_id) {
                            self.pending_tensor_requests
                                .complete(&request_id, Ok(response));
                            return;
                        }
                        if let Err(e) = event_tx.try_send(OmniNetEvent::TensorResponseReceived {
                            peer_id: peer,
                            response,
                        }) {
                            warn!(%e, "event channel full — dropping TensorResponseReceived");
                        }
                    }
                }
            }

            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::TensorXfer(
                request_response::Event::OutboundFailure {
                    peer,
                    request_id,
                    error,
                    ..
                },
            )) => {
                warn!(%peer, %request_id, %error, "tensor request outbound failure");
                if self.pending_tensor_requests.contains(&request_id) {
                    self.pending_tensor_requests.complete(
                        &request_id,
                        Err(RequestError::Outbound {
                            peer: peer.to_string(),
                            error: error.to_string(),
                        }),
                    );
                    return;
                }
                if let Err(e) = event_tx.try_send(OmniNetEvent::TensorRequestFailed {
                    peer_id: peer,
                    error: error.to_string(),
                }) {
                    warn!(%e, "event channel full — dropping TensorRequestFailed");
                }
            }

            // [Fix #1] Clean up leaked channel on inbound failure.
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::TensorXfer(
                request_response::Event::InboundFailure { peer, request_id, error, .. }
            )) => {
                self.cleanup_tensor_inbound(&request_id);
                debug!(%peer, %request_id, %error, "tensor inbound failure — channel cleaned up");
            }

            // [Fix #1] Clean up channel after successful response send.
            SwarmEvent::Behaviour(OmniNodeBehaviourEvent::TensorXfer(
                request_response::Event::ResponseSent { peer, request_id, .. }
            )) => {
                self.cleanup_tensor_inbound(&request_id);
                debug!(%peer, %request_id, "tensor response sent — channel cleaned up");
            }

            // ── Transport ─────────────────────────────────────────────────
            SwarmEvent::NewListenAddr { address, .. } => {
                info!(%address, "listening on address");
                // The swarm records the address before yielding this event,
                // so `listeners()` already includes it.
                if !self.listen_waiters.is_empty() {
                    let addrs: Vec<Multiaddr> = self.inner.listeners().cloned().collect();
                    for reply in self.listen_waiters.drain(..) {
                        let _ = reply.send(addrs.clone());
                    }
                }
                if let Err(e) = event_tx.try_send(OmniNetEvent::Listening { addr: address }) {
                    warn!(%e, "event channel full — dropping Listening");
                }
            }

            SwarmEvent::ConnectionEstablished { peer_id, .. } => {
                info!(%peer_id, "connection established");
                if let Err(e) = event_tx.try_send(OmniNetEvent::PeerConnected { peer_id }) {
                    warn!(%e, "event channel full — dropping PeerConnected");
                }
            }

            SwarmEvent::ConnectionClosed { peer_id, cause, .. } => {
                debug!(%peer_id, ?cause, "connection closed");
                if let Err(e) = event_tx.try_send(OmniNetEvent::PeerDisconnected { peer_id }) {
                    warn!(%e, "event channel full — dropping PeerDisconnected");
                }
            }

            SwarmEvent::IncomingConnectionError { error, .. } => {
                warn!(%error, "incoming connection error");
            }

            SwarmEvent::OutgoingConnectionError { peer_id, error, .. } => {
                warn!(?peer_id, %error, "outgoing connection error");
            }

            _ => {}
        }
    }
}

/// Transport connection timeout: the value `SwarmBuilder` applies by default.
const CONNECTION_TIMEOUT: Duration = Duration::from_secs(10);

/// OmniNet's transport stack with the outbound gate outermost, plus the
/// relay-client behaviour that pairs with the relay transport.
///
/// The same stack as `SwarmBuilder::with_new_identity().with_tokio()
/// .with_quic().with_relay_client(noise::Config::new, yamux::Config::default)`:
/// the relay-client transport (Noise, Yamux) tried first, then QUIC, behind a
/// 10 s connection timeout. With no allow-list the gate passes every call
/// through, so the default node is unchanged.
fn build_transport(
    keypair: &Keypair,
    policy: Arc<NetPolicy>,
) -> Result<(Boxed<(PeerId, StreamMuxerBox)>, relay::client::Behaviour)> {
    let quic = quic::tokio::Transport::new(quic::Config::new(keypair))
        .map(|(peer, muxer), _| (peer, StreamMuxerBox::new(muxer)));

    let (relay_transport, relay_client) = relay::client::new(keypair.public().to_peer_id());
    let relay_transport = relay_transport
        .upgrade(Version::V1Lazy)
        .authenticate(noise::Config::new(keypair)?)
        .multiplex(yamux::Config::default())
        .map(|(peer, muxer), _| (peer, StreamMuxerBox::new(muxer)));

    let stack = relay_transport
        .or_transport(quic)
        .map(|either, _| either.into_inner());
    let stack = TransportTimeout::new(stack, CONNECTION_TIMEOUT).boxed();

    Ok((OutboundGate::new(stack, policy).boxed(), relay_client))
}

// ── Never-await invariant ─────────────────────────────────────────────────────
//
// There is a real deadlock cycle behind this: a consumer issues a request from
// inside its handling of an event (omni-store's `FetchManager::process` calls
// `request_chunk`, which blocks on `cmd_tx.send`), and that command is
// serviced only by this loop. If the loop ever awaited a congested consumer —
// an awaiting send on the event lane instead of `try_send` — the loop would be
// waiting on the consumer while the consumer waits on the loop, and the node
// stops.
//
// A test that *triggers* the deadlock cannot exist: it either hangs the suite
// or passes without proving anything. So the property is pinned structurally
// instead — once by the compiler, once by reading the source.

#[cfg(test)]
mod mdns_switch {
    use super::*;

    /// `NetConfig::mdns` decides whether the mDNS behaviour runs; the default
    /// keeps it on, as before the switch existed.
    #[tokio::test]
    async fn mdns_runs_by_default_and_only_when_enabled() {
        let on = OmniSwarm::build(&NetConfig::default()).expect("default swarm");
        assert!(on.inner.behaviour().mdns.is_enabled());

        let off = OmniSwarm::build(&NetConfig {
            mdns: false,
            ..NetConfig::default()
        })
        .expect("swarm without mDNS");
        assert!(!off.inner.behaviour().mdns.is_enabled());
    }
}

/// Issue #158: the outbound allow-list, judged at the transport, on real
/// loopback QUIC swarms with mDNS off (so a node connects only to what the
/// test dials).
#[cfg(test)]
mod outbound_allow_gate {
    use super::*;
    use libp2p::multiaddr::Protocol;
    use libp2p::swarm::DialError;

    const DEADLINE: Duration = Duration::from_secs(20);

    fn node(outbound_allow: &[&str]) -> OmniSwarm {
        OmniSwarm::build(&NetConfig {
            mdns: false,
            outbound_allow: outbound_allow.iter().map(|s| s.to_string()).collect(),
            ..NetConfig::default()
        })
        .expect("swarm")
    }

    /// The loopback QUIC address of `target`'s listener, with its peer id.
    async fn loopback_addr(target: &mut OmniSwarm) -> Multiaddr {
        let port = tokio::time::timeout(DEADLINE, async {
            loop {
                if let SwarmEvent::NewListenAddr { address, .. } =
                    target.inner.select_next_some().await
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
        .expect("the listener reports an address");
        format!("/ip4/127.0.0.1/udp/{port}/quic-v1")
            .parse::<Multiaddr>()
            .unwrap()
            .with(Protocol::P2p(target.local_peer_id()))
    }

    /// How a dial from `dialer` to `target` ended.
    enum Outcome {
        Connected,
        Refused(String),
    }

    /// Dial `target` from `dialer`, driving both swarms, until the dial
    /// connects or fails.
    async fn dial(dialer: &mut OmniSwarm, target: &mut OmniSwarm) -> Outcome {
        let addr = loopback_addr(target).await;
        let target_id = target.local_peer_id();
        dialer.inner.dial(addr).expect("the dial starts");
        tokio::time::timeout(DEADLINE, async {
            loop {
                tokio::select! {
                    event = dialer.inner.select_next_some() => match event {
                        SwarmEvent::ConnectionEstablished { peer_id, .. } if peer_id == target_id => {
                            return Outcome::Connected;
                        }
                        SwarmEvent::OutgoingConnectionError { error, .. } => {
                            return Outcome::Refused(match error {
                                DialError::Transport(errors) => errors
                                    .iter()
                                    .map(|(a, e)| format!("{a}: {e:?}"))
                                    .collect::<Vec<_>>()
                                    .join("; "),
                                other => other.to_string(),
                            });
                        }
                        _ => {}
                    },
                    _ = target.inner.select_next_some() => {}
                }
            }
        })
        .await
        .expect("the dial ends")
    }

    #[tokio::test]
    async fn a_dial_outside_the_allow_list_is_refused_before_connecting() {
        let mut target = node(&[]);
        let mut dialer = node(&["192.0.2.1", "/ip4/127.0.0.1/udp/1/quic-v1"]);
        match dial(&mut dialer, &mut target).await {
            Outcome::Refused(why) => {
                assert!(why.contains("PermissionDenied"), "{why}");
                assert!(why.contains("--outbound-allow"), "{why}");
            }
            Outcome::Connected => panic!("a refused address must not connect"),
        }
        assert_eq!(dialer.inner.connected_peers().count(), 0);
        assert_eq!(
            target.inner.connected_peers().count(),
            0,
            "no packet reached it"
        );
    }

    #[tokio::test]
    async fn a_dial_inside_the_allow_list_connects() {
        let mut target = node(&[]);
        let mut dialer = node(&["127.0.0.1"]);
        assert!(matches!(
            dial(&mut dialer, &mut target).await,
            Outcome::Connected
        ));
    }

    #[tokio::test]
    async fn a_peer_pinned_entry_allows_only_that_peer() {
        let mut target = node(&[]);
        let mut other = node(&[]);
        let pinned = format!("/ip4/127.0.0.1/p2p/{}", target.local_peer_id());
        let mut dialer = node(&[&pinned]);
        assert!(matches!(
            dial(&mut dialer, &mut target).await,
            Outcome::Connected
        ));
        assert!(matches!(
            dial(&mut dialer, &mut other).await,
            Outcome::Refused(_)
        ));
    }

    /// No allow-list, as by default: the gate passes every dial through.
    #[tokio::test]
    async fn the_default_node_dials_without_restriction() {
        assert!(NetConfig::default().outbound_allow.is_empty());
        let mut target = node(&[]);
        let mut dialer = node(&[]);
        assert!(matches!(
            dial(&mut dialer, &mut target).await,
            Outcome::Connected
        ));
    }

    #[tokio::test]
    async fn a_malformed_allow_list_fails_the_build() {
        let err = OmniSwarm::build(&NetConfig {
            mdns: false,
            outbound_allow: vec!["127.0.0.1".into(), "not-an-address".into()],
            ..NetConfig::default()
        })
        .err()
        .expect("a malformed entry must be refused");
        assert!(err.to_string().contains("--outbound-allow"), "{err}");
    }

    // ── Items 2 and 3 ───────────────────────────────────────────────────

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Side {
        A,
        B,
    }

    /// Drive both swarms, handing every event to the real
    /// `handle_swarm_event` (so Identify and Kademlia handling run), until
    /// `stop` returns `Some` for an event.
    async fn drive<T>(
        a: &mut OmniSwarm,
        b: &mut OmniSwarm,
        mut stop: impl FnMut(Side, &SwarmEvent<OmniNodeBehaviourEvent>) -> Option<T>,
    ) -> T {
        let (tx, _rx) = mpsc::channel(4096);
        tokio::time::timeout(DEADLINE, async {
            loop {
                let (side, event) = tokio::select! {
                    e = a.inner.select_next_some() => (Side::A, e),
                    e = b.inner.select_next_some() => (Side::B, e),
                };
                let out = stop(side, &event);
                match side {
                    Side::A => a.handle_swarm_event(event, &tx),
                    Side::B => b.handle_swarm_event(event, &tx),
                }
                if let Some(v) = out {
                    return v;
                }
            }
        })
        .await
        .expect("the awaited swarm event never came")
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

    fn on_loopback(addr: &Multiaddr) -> bool {
        addr.iter()
            .next()
            .is_some_and(|p| p == Protocol::Ip4(std::net::Ipv4Addr::LOCALHOST))
    }

    /// Item 2: a node under an allow-list refuses a connection opened from an
    /// address outside it, before any behaviour sees it, and counts it.
    #[tokio::test]
    async fn an_inbound_connection_from_outside_the_allow_list_is_refused() {
        let mut target = node(&["192.0.2.1"]);
        let mut dialer = node(&[]);
        let addr = loopback_addr(&mut target).await;
        dialer.inner.dial(addr).expect("the dial starts");

        let outcome = drive(&mut target, &mut dialer, |side, e| match (side, e) {
            (Side::A, SwarmEvent::IncomingConnectionError { .. }) => Some(true),
            (Side::A, SwarmEvent::ConnectionEstablished { .. }) => Some(false),
            _ => None,
        })
        .await;
        assert!(
            outcome,
            "the target must refuse, not accept, the connection"
        );
        assert!(target.policy().refusals().inbound >= 1);
        assert_eq!(target.inner.connected_peers().count(), 0);

        // The dialer is left without the connection.
        drive(&mut target, &mut dialer, |side, e| {
            matches!(
                (side, e),
                (Side::B, SwarmEvent::OutgoingConnectionError { .. })
                    | (Side::B, SwarmEvent::ConnectionClosed { .. })
            )
            .then_some(())
        })
        .await;
        assert_eq!(dialer.inner.connected_peers().count(), 0);
        assert_eq!(target.inner.connected_peers().count(), 0);
    }

    #[tokio::test]
    async fn an_inbound_connection_from_an_allowed_address_is_kept() {
        let mut target = node(&["127.0.0.1"]);
        let mut dialer = node(&[]);
        let addr = loopback_addr(&mut target).await;
        let dialer_id = dialer.local_peer_id();
        dialer.inner.dial(addr).expect("the dial starts");
        drive(&mut target, &mut dialer, |side, e| match (side, e) {
            (Side::A, SwarmEvent::ConnectionEstablished { peer_id, .. })
                if *peer_id == dialer_id =>
            {
                Some(())
            }
            (Side::A, SwarmEvent::IncomingConnectionError { error, .. }) => {
                panic!("an allowed address was refused: {error}")
            }
            _ => None,
        })
        .await;
        assert_eq!(target.policy().refusals().inbound, 0);
    }

    /// Item 2: addresses a peer advertises through Identify that the list
    /// refuses never enter Kademlia, and a later dial to the peer by id never
    /// offers them to the transport: nothing refused is redialled.
    #[tokio::test]
    async fn refused_addresses_are_never_stored_or_redialled() {
        let mut dialer = node(&["127.0.0.1"]);
        let mut target = node(&[]);
        // An address only Identify can teach the dialer, outside its list.
        let elsewhere: Multiaddr = "/ip4/198.51.100.7/udp/4001/quic-v1".parse().unwrap();
        target.inner.add_external_address(elsewhere.clone());
        let target_id = target.local_peer_id();
        let addr = loopback_addr(&mut target).await;
        dialer.inner.dial(addr).expect("the dial starts");

        // Until the dialer has processed the target's Identify.
        drive(&mut dialer, &mut target, |side, e| {
            matches!(
                (side, e),
                (
                    Side::A,
                    SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Identify(
                        identify::Event::Received { .. }
                    ))
                )
            )
            .then_some(())
        })
        .await;
        let stored = kad_addresses(&mut dialer, target_id);
        assert!(!stored.is_empty(), "the allowed address is stored");
        assert!(
            stored.iter().all(on_loopback),
            "only allowed addresses reach Kademlia: {stored:?}"
        );

        // Reconnect by peer id alone: the addresses come from the peer stores.
        assert!(dialer.inner.disconnect_peer_id(target_id).is_ok());
        drive(&mut dialer, &mut target, |side, e| {
            matches!((side, e), (Side::A, SwarmEvent::ConnectionClosed { .. })).then_some(())
        })
        .await;
        dialer.inner.dial(target_id).expect("the dial starts");
        drive(&mut dialer, &mut target, |side, e| match (side, e) {
            (Side::A, SwarmEvent::ConnectionEstablished { peer_id, .. })
                if *peer_id == target_id =>
            {
                Some(())
            }
            (Side::A, SwarmEvent::OutgoingConnectionError { error, .. }) => {
                panic!("the redial failed: {error}")
            }
            _ => None,
        })
        .await;
        assert_eq!(
            dialer.policy().refusals().dial,
            0,
            "no refused address was ever offered to the transport"
        );
        let refusals = dialer.policy().refusals();
        assert!(
            refusals.identify >= 1,
            "dropped and counted at Identify: {refusals:?}"
        );
    }

    /// Item 2: an address Kademlia learns by itself (here, added straight to
    /// its routing table) is removed again when the list refuses it; a peer
    /// left with no address leaves the table.
    #[tokio::test]
    async fn kademlia_drops_refused_routing_entries() {
        let mut a = node(&["127.0.0.1"]);
        let mut idle = node(&[]);
        let (mixed, refused_only) = (PeerId::random(), PeerId::random());
        let allowed: Multiaddr = "/ip4/127.0.0.1/udp/4001/quic-v1".parse().unwrap();
        let refused: Multiaddr = "/ip4/192.0.2.9/udp/4001/quic-v1".parse().unwrap();
        {
            let kad = &mut a.inner.behaviour_mut().kademlia;
            kad.add_address(&mixed, allowed.clone());
            kad.add_address(&mixed, refused.clone());
            kad.add_address(&refused_only, refused.clone());
        }
        let mut seen = 0;
        drive(&mut a, &mut idle, |side, e| {
            if let (
                Side::A,
                SwarmEvent::Behaviour(OmniNodeBehaviourEvent::Kademlia(
                    libp2p::kad::Event::RoutingUpdated { .. },
                )),
            ) = (side, e)
            {
                seen += 1;
            }
            (seen == 3).then_some(())
        })
        .await;
        assert_eq!(
            kad_addresses(&mut a, mixed),
            vec![allowed.with_p2p(mixed).unwrap()]
        );
        assert!(kad_addresses(&mut a, refused_only).is_empty());
        // Each refused entry is counted when it is dropped (and again if
        // Kademlia offers it for a dial before then).
        assert!(a.policy().refusals().kad >= 2);
    }

    /// Item 2: a `--peer` entry outside the list is neither stored nor
    /// dialled, and the build does not fail.
    #[tokio::test]
    async fn a_refused_bootstrap_peer_is_neither_stored_nor_dialled() {
        let peer = PeerId::random();
        let mut s = OmniSwarm::build(&NetConfig {
            mdns: false,
            outbound_allow: vec!["127.0.0.1".into()],
            bootstrap_peers: vec![format!("/ip4/192.0.2.1/udp/4001/quic-v1/p2p/{peer}")],
            ..NetConfig::default()
        })
        .expect("a refused bootstrap entry does not fail the build");
        let r = s.policy().refusals();
        assert_eq!((r.bootstrap, r.dial), (1, 0), "{r:?}");
        assert!(kad_addresses(&mut s, peer).is_empty());
    }

    /// Item 3: the effective policy is logged once when the swarm is built.
    #[tokio::test]
    async fn the_effective_policy_is_logged_at_startup() {
        if !crate::policy::isolated(
            "swarm::outbound_allow_gate::the_effective_policy_is_logged_at_startup",
        ) {
            return;
        }
        let (built, logs) = crate::policy::capture_logs(|| {
            OmniSwarm::build(&NetConfig {
                mdns: false,
                outbound_allow: vec!["127.0.0.1".into(), "/ip4/192.0.2.7/udp/4001/quic-v1".into()],
                ..NetConfig::default()
            })
        });
        built.expect("swarm");
        let line = "network policy: mdns=off outbound_allow=[127.0.0.1/32, \
                    /ip4/192.0.2.7/udp/4001/quic-v1] (application-level routing control, \
                    not an OS security boundary)";
        assert_eq!(logs.matches(line).count(), 1, "{logs}");

        let (built, logs) = crate::policy::capture_logs(|| OmniSwarm::build(&NetConfig::default()));
        built.expect("default swarm");
        assert_eq!(
            logs.matches("network policy: mdns=on outbound_allow=unrestricted")
                .count(),
            1,
            "{logs}"
        );
    }

    /// No allow-list: no inbound policy behaviour is built and nothing is
    /// counted, so a default node composes what it did before.
    #[tokio::test]
    async fn the_default_node_builds_no_policy_behaviour() {
        let default = OmniSwarm::build(&NetConfig::default()).unwrap();
        assert!(!default.inner.behaviour().policy.is_enabled());
        assert!(!default.policy().is_restricted());
        assert!(node(&["127.0.0.1"]).inner.behaviour().policy.is_enabled());
    }

    #[tokio::test]
    async fn mdns_off_constructs_no_mdns_and_on_is_the_default() {
        assert!(
            OmniSwarm::build(&NetConfig::default())
                .unwrap()
                .mdns_enabled()
        );
        assert!(!node(&[]).mdns_enabled());
    }
}

/// Observed addresses are candidates until corroborated.
#[cfg(test)]
mod observed_address;

#[cfg(test)]
mod never_await_invariant {
    use super::*;

    /// Reading swarm.rs from disk would make the test pass vacuously if the
    /// file moved; `include_str!` is resolved by the compiler against this
    /// very file.
    const SWARM_SRC: &str = include_str!("swarm.rs");

    /// Needles are assembled at runtime so this test module's own text can
    /// never satisfy the scan it performs.
    fn needle(head: &str, tail: &str) -> String {
        format!("{head}{tail}")
    }

    #[test]
    fn handle_swarm_event_is_not_async() {
        // An `async fn` returns an opaque future, which cannot coerce to a
        // function pointer with a `()` return type. This line therefore stops
        // compiling the moment someone makes the dispatcher awaitable — which
        // is the only way an `.await` could be introduced inside it.
        let _: fn(&mut OmniSwarm, SwarmEvent<OmniNodeBehaviourEvent>, &mpsc::Sender<OmniNetEvent>) =
            OmniSwarm::handle_swarm_event;
    }

    /// What the swarm hands to a waiting caller.
    type ShardOutcome = Result<ShardResponse, RequestError>;
    /// The exact shape of a non-blocking, non-awaitable delivery call.
    type SyncDelivery = fn(Completion<ShardResponse>, ShardOutcome) -> Result<(), ShardOutcome>;

    #[test]
    fn completion_delivery_is_synchronous() {
        // The solicited path must be non-blocking too. `oneshot::Sender::send`
        // consumes self and returns a plain `Result`, so it can neither await
        // nor block; pin that in the type system.
        let _: SyncDelivery = Completion::<ShardResponse>::send;
    }

    #[test]
    fn the_swarm_loop_never_blocks_on_the_event_lane() {
        for (head, tail) in [
            // An awaiting send on the event lane — waits on a congested
            // consumer, which is the deadlock.
            ("event_tx.se", "nd("),
            // A blocking send — stalls the whole runtime worker instead.
            ("blocking_se", "nd("),
            // A cloned sender is the same hazard wearing a different name.
            ("event_tx.clone().se", "nd("),
        ] {
            let forbidden = needle(head, tail);
            assert!(
                !SWARM_SRC.contains(&forbidden),
                "swarm.rs contains `{forbidden}`: the swarm loop would then \
                 wait on a consumer that is itself waiting on the swarm loop"
            );
        }
    }

    #[test]
    fn unsolicited_events_are_delivered_with_try_send() {
        // The positive half of the invariant: delivery happens, and it happens
        // through the non-blocking call.
        let try_send = needle("event_tx.try_", "send(");
        assert!(
            SWARM_SRC.matches(&try_send).count() >= 8,
            "expected every unsolicited event to be delivered via `{try_send}`"
        );
    }
}
