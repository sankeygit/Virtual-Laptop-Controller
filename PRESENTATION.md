---
marp: true
title: Qwen Computer Agent
paginate: true
theme: default
size: 16:9
---

<!--
DECK SPEC — 6 slides, one idea each. Nothing renders from this comment block.

SLIDE 1 (Title / Hook) MUST contain exactly these four things:
  1. Project name: "Qwen Computer Agent"  (biggest text on the slide)
  2. One-line pitch: what it is, in plain language, no jargon
  3. The single proof line: it verifies every step before moving on
  4. Presenter name + date  (placeholders to fill in)

Do NOT put architecture, features, or buttons on slide 1.
Slide 1 sells the talk. Slide 2 states the problem. Everything else supports them.
-->

<!-- _paginate: false -->

# Qwen Computer Agent

### Speak a goal. It operates your Windows desktop — and proves each step worked.

**Presenter:** _your name_  ·  **Date:** _add date_

<!--
SPEAKER NOTE (slide 1): Open with the one thing that makes this different — it does
not just talk about your computer, it drives it, and it checks itself after every click.
-->

---

## Problem Statement

**AI assistants can talk about your computer. Almost none can actually use it.**

- You still translate intent → menus → clicks → coordinates by hand
- Scripts and macros break the moment a window moves or a layout changes
- Blind automation is worse than none: it clicks twice, or claims success it never proved
- "Done" from an agent is not evidence — and a wrong action is expensive

> The gap: a goal in plain language, executed on a real desktop, **with proof at every step.**

<!--
SPEAKER NOTE (slide 2): Land the last line. The problem is not speed, it is trust.
-->

---

## Solution — The Loop

```
VOICE → PLANNER → SCREEN OBSERVER → VISION DECISION
      → ACTION VALIDATOR → EXECUTOR → VERIFIER → (next / recover / finish)
```

- **Plan** — "organise my downloads" becomes ordered, concrete subgoals
- **See** — a screenshot picks the next action, not a memorised coordinate
- **Act** — the model never writes code; it picks from a fixed, validated action vocabulary
- **Verify** — every screen-changing action is proven before the next step
- Two models, one key: Groq for planning + vision, local Qwen3-VL as offline fallback

---

## What It Can Do

- **Voice-first:** on-device wake word ("hey jarvis"), queued commands, spoken answers
- **Typed fallback:** if the microphone dies, type a command in the console — it still runs
- **Hotkeys:** `F7` mute · `F8` stop · `F9` wake · `Ctrl+F8` shut down
- **Fast paths that skip the model:** 75 known apps open in ~0.1 s; 10 questions
  (time, battery, windows, clipboard…) answered in milliseconds
- **Direct actions from the planner:** "open chrome and play music" → 4 direct steps + 1 visual
- **Optional UI Automation:** six `UIA_*` actions target controls by name, not by pixel

---

## Trust, Safety & Privacy

- **Three outcomes, not two:** `SUCCESS` · `FAILURE` · **`UNKNOWN`**
  — unknown is re-observed, never blindly retried
- **Proof before success:** files, folders and windows checked against the OS first
- **Confirmations you can actually answer:** spoken aloud, silence = **no**
- **No unrestricted shell.** `RUN_COMMAND` does not exist; terminal input is confirmed
- **Password fields refused** for `TYPE` / `PASTE`, re-checked just before typing
- **You choose what leaves the machine:** `cloud` vision or `local` — screenshots never move
- **Speech privacy by default:** Whisper only; the unencrypted Google fallback is opt-in
- **Deletion is recoverable:** files go to the Recycle Bin unless you opt out

---

## Why It Matters

| | Before | This agent |
|---|---|---|
| Input | menus, scripts, coordinates | one spoken sentence |
| Failure | silently repeats | stops as `UNVERIFIED` |
| Speed | 7–12 s per app launch | ~0.1 s via fast path |
| Trust | "it said done" | proven, or reported honestly |

**Next:** run `python agent_step28.py --check`, then `--selftest`, then just talk to it.

<!--
SPEAKER NOTE (slide 6): Close on the trust column, not the speed column. Invite the demo.
-->
