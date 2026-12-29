---
id: ADR-0001
title: Durable single-instance auth throttling and authenticated proxy forwarding
status: accepted
kind: decision
enforcement: must
tags:
  - security
  - auth
  - deployment
date: 2026-12-28
supersedes: []
superseded_by: null
overrides: []
---

## Decision

Store login/password failure events in the application database. Trust `X-Forwarded-For` and `X-Forwarded-Proto` only when the direct peer is an operator-configured trusted proxy and presents the configured shared proxy secret. Serialize password-verifying endpoints in the single backend process.

## Alternatives considered

In-memory throttling, Redis, IP-only trusted proxies, and a Unix socket were considered. Redis is absent from the deployment topology; in-memory throttling resets on restart; IP-only loopback trust can be spoofed by another local process; a Unix socket is stronger but requires larger deployment surgery.

## Consequences

Two migrations are required. Proxy secret deployment must be coordinated between backend configuration and the rendered Caddy route, without printing or world-reading the secret. The single-instance topology remains mandatory. Distributed-IP brute force is reduced but not eliminated solely by IP quotas.
