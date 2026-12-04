---- MODULE McpSession ----
\* Formal model of `anton/core/mcp/client.py` (`McpSession`),
\* `anton/core/mcp/egress.py` (`EgressGuard`, `PinnedHostTransport`),
\* and `anton/core/mcp/wiring.py` (`discover_mcp_tools`).
\*
\* Promise:
\*   1. PermanentErrorPreserved: `McpEgressBlocked` or `McpTokenRejected` raised
\*      during `_reconnect()` is never swallowed and masked as `McpTransientError`.
\*   2. NoDialAfterEgressRefusal: Once `EgressGuard.refused` is set,
\*      `PinnedHostTransport.handle_async_request` never resolves DNS or dials again.
\*   3. WriteToolAtMostOnce: A non-idempotent `write`-tier MCP tool is never
\*      automatically retried after a post-execution transport drop.
\*   4. SessionLoopAlive: An `McpSession` returned from discovery is bound to a live
\*      event loop (never one closed by `asyncio.run()`).
EXTENDS Naturals

CONSTANTS
  FixReconnectReraisesPermanent, \* FALSE = client.py:304 `except Exception: break`; TRUE = reraise permanent/egress
  FixTransportChecksRefused,     \* FALSE = egress.py:258 omits `if self._guard.refused`; TRUE = short-circuit
  FixNoRetryWriteTools,          \* FALSE = client.py:273 retries all tools; TRUE = never auto-retry write tools
  FixDiscoveryLoopAffinity       \* FALSE = wiring.py:255 `asyncio.run(...)` closes loop; TRUE = open on caller loop

VARIABLES
  loopAlive,             \* BOOLEAN: event loop owning `McpSession` is still open
  sessionState,          \* "init" | "open" | "calling1" | "reconnecting" | "calling2" | "done"
  toolTier,              \* "read" | "write"
  dnsPublic,             \* BOOLEAN: external DNS currently resolves to public IP (may rebind to private)
  egressRefused,         \* BOOLEAN: `EgressGuard.refused` latched
  dialedAfterRefusal,    \* BOOLEAN: latched TRUE if transport resolved/dialed after `egressRefused`
  permanentMasked,       \* BOOLEAN: latched TRUE if `McpEgressBlocked`/`McpTokenRejected` was masked as transient
  writeExecCount,        \* 0..2: number of times remote server executed a `write`-tier tool
  usedClosedLoop         \* BOOLEAN: latched TRUE if `call_tool` ran on a session whose loop was closed

vars == <<loopAlive, sessionState, toolTier, dnsPublic, egressRefused,
          dialedAfterRefusal, permanentMasked, writeExecCount, usedClosedLoop>>

Init ==
  /\ loopAlive = TRUE
  /\ sessionState = "init"
  /\ toolTier \in {"read", "write"}
  /\ dnsPublic = TRUE
  /\ egressRefused = FALSE
  /\ dialedAfterRefusal = FALSE
  /\ permanentMasked = FALSE
  /\ writeExecCount = 0
  /\ usedClosedLoop = FALSE

\* `discover_mcp_tools` (`wiring.py:247-255`): opens `McpSession` inside `asyncio.run()` if unfixed.
DiscoverOpenSession ==
  /\ sessionState = "init"
  /\ sessionState' = "open"
  /\ loopAlive' = FixDiscoveryLoopAffinity
  /\ UNCHANGED <<toolTier, dnsPublic, egressRefused, dialedAfterRefusal,
                 permanentMasked, writeExecCount, usedClosedLoop>>

\* External attacker rebinds DNS to a private/metadata IP (e.g. 169.254.169.254).
DnsRebindToPrivate ==
  /\ dnsPublic
  /\ dnsPublic' = FALSE
  /\ UNCHANGED <<loopAlive, sessionState, toolTier, egressRefused, dialedAfterRefusal,
                 permanentMasked, writeExecCount, usedClosedLoop>>

\* `McpSession.call_tool` attempt 1 (`client.py:273-288`): server executes tool, then drops connection.
CallAttempt1PostExecDrop ==
  /\ sessionState = "open"
  /\ IF ~loopAlive THEN
       /\ usedClosedLoop' = TRUE
       /\ sessionState' = "done"
       /\ UNCHANGED <<writeExecCount, egressRefused>>
     ELSE IF ~dnsPublic THEN
       /\ egressRefused' = TRUE
       /\ sessionState' = "done"
       /\ UNCHANGED <<writeExecCount, usedClosedLoop>>
     ELSE
       /\ writeExecCount' = IF toolTier = "write" THEN writeExecCount + 1 ELSE writeExecCount
       /\ IF FixNoRetryWriteTools /\ toolTier = "write" THEN
            sessionState' = "done"
          ELSE
            sessionState' = "reconnecting"
       /\ UNCHANGED <<egressRefused, usedClosedLoop>>
  /\ UNCHANGED <<loopAlive, toolTier, dnsPublic, dialedAfterRefusal, permanentMasked>>

\* `McpSession._reconnect` (`client.py:153-172, 302-308`): attempts reconnect after attempt 1 drop.
ReconnectAttempt ==
  /\ sessionState = "reconnecting"
  /\ IF ~dnsPublic THEN
       \* Reconnect hits DNS rebinding -> `_connect()` raises `McpEgressBlocked`!
       /\ egressRefused' = TRUE
       /\ sessionState' = "done"
       /\ permanentMasked' = ~FixReconnectReraisesPermanent
     ELSE
       /\ sessionState' = "calling2"
       /\ UNCHANGED <<egressRefused, permanentMasked>>
  /\ UNCHANGED <<loopAlive, toolTier, dnsPublic, dialedAfterRefusal, writeExecCount, usedClosedLoop>>

\* `McpSession.call_tool` attempt 2 (`client.py:273-278`): executes tool a second time.
CallAttempt2Success ==
  /\ sessionState = "calling2"
  /\ sessionState' = "done"
  /\ writeExecCount' = IF toolTier = "write" THEN writeExecCount + 1 ELSE writeExecCount
  /\ UNCHANGED <<loopAlive, toolTier, dnsPublic, egressRefused, dialedAfterRefusal,
                 permanentMasked, usedClosedLoop>>

\* `PinnedHostTransport.handle_async_request` (`egress.py:258-286`): background SSE / teardown
\* request arrives at the transport AFTER `EgressGuard.refused` is already set.
BackgroundTransportRequest ==
  /\ egressRefused
  /\ ~dialedAfterRefusal
  /\ IF FixTransportChecksRefused THEN
       UNCHANGED dialedAfterRefusal
     ELSE
       dialedAfterRefusal' = TRUE
  /\ UNCHANGED <<loopAlive, sessionState, toolTier, dnsPublic, egressRefused,
                 permanentMasked, writeExecCount, usedClosedLoop>>

Next ==
  \/ DiscoverOpenSession
  \/ DnsRebindToPrivate
  \/ CallAttempt1PostExecDrop
  \/ ReconnectAttempt
  \/ CallAttempt2Success
  \/ BackgroundTransportRequest

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ loopAlive \in BOOLEAN
  /\ sessionState \in {"init", "open", "reconnecting", "calling2", "done"}
  /\ toolTier \in {"read", "write"}
  /\ dnsPublic \in BOOLEAN
  /\ egressRefused \in BOOLEAN
  /\ dialedAfterRefusal \in BOOLEAN
  /\ permanentMasked \in BOOLEAN
  /\ writeExecCount \in 0..2
  /\ usedClosedLoop \in BOOLEAN

PermanentErrorPreserved == ~permanentMasked
NoDialAfterEgressRefusal == ~dialedAfterRefusal
WriteToolAtMostOnce == writeExecCount <= 1
SessionLoopAlive == ~usedClosedLoop
====
