# Postmortem 0001: StateGraph silently dropped undeclared effect keys

- Date: before 2026-08-14
- Status: resolved
- Reference: docs/runtime_architecture.md ("State Schema Parity" and "Research Resonance" sections)

## What happened

The graph state declared no `effect_intents` key; LangGraph's StateGraph schema drops undeclared keys, so effect delivery silently broke — effects were produced but never surfaced to the applier.

## Why it was invisible

The drop was silent: LangGraph raised no error and produced no log. The pipeline ran to completion, but persistence simply didn't happen, so the failure surfaced only as missing writes.

## Fix

`effect_intents` is declared in `AgentState` as an accumulated channel; undeclared keys are dropped loudly by convention now.

## Prevention

`cognitive/contracts.CARRY_FORWARD_FIELDS` is the framework-neutral authoritative carry-forward list; `schemas/state.validate_carry_forward_schema_parity()` plus a test fail when a carry field is missing from `AgentState` or `InitialAgentState`, so a new field cannot be silently dropped again.
