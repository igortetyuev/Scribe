---
id: ADR-0003
title: In-memory admission control for provider cost
status: accepted
kind: decision
enforcement: must
tags:
  - security
  - cost-control
  - concurrency
date: 2026-12-28
supersedes: []
superseded_by: null
overrides: []
---

## Decision

Use a process-local rolling action/audio budget, a global LLM concurrency limiter, and a bounded FIFO set of ephemeral per-document workers.

## Alternatives considered

Durable database quotas, Redis, provider token metering, and an external proxy were considered. Durable quotas and Redis exceed the needs of the single-process deployment; provider token metering is provider-specific; an external proxy is a new operational dependency.

## Consequences

Quotas reset on restart. A database commit failure after admission can overcount slightly, which is fail-safe for a protective quota. Semantic embedding-provider cost is not covered by the LLM/STT quota item and remains explicitly out of scope.
