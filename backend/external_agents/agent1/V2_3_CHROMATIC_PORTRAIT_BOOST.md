# Agent 1 V2.3 — Chromatic Portrait Boost

This version improves the standalone Agent 1 behavior for AI/stylized portrait images where the face is blurry but still has strong synthetic cues.

## New rule

If the image has:

- strong chromatic halo score, and
- very centered portrait composition, and
- acceptable face quality,

Agent 1 boosts the score even when blur is high.

This fixes cases where a stylized AI portrait produced high chromatic halo + portrait composition signals but was under-scored because blur reduced reliability.

## Why

Blur should reduce confidence, but it should not fully hide strong AI portrait composition and chromatic edge evidence.
