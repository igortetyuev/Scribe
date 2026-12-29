---
id: ADR-0002
title: Validated provider egress policy
status: accepted
kind: decision
enforcement: must
tags:
  - security
  - egress
  - providers
date: 2026-12-28
supersedes: []
superseded_by: null
overrides: []
---

## Decision

Resolve and validate every provider URL before outbound use. Reject non-global IP addresses unless covered by explicit operator-approved CIDR exceptions. Never follow redirects in provider clients.

## Alternatives considered

Literal-IP-only checks, unrestricted private endpoints, custom DNS-pinning transports, and network-level-only controls were considered. Literal-only checks miss hostile DNS answers; unrestricted private endpoints preserve SSRF risk; custom DNS pinning is fragile; network controls alone are not portable across deployments.

## Consequences

Local/private providers require explicit configuration. The approved initial exceptions are loopback and `192.168.1.0/24`. DNS rebinding between validation and connect remains a documented residual risk because true pinning is not implemented.
