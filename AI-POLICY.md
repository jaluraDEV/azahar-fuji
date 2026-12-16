# Azahar Fuji AI Policy

> [!NOTE]
> This policy applies **solely to Azahar Fuji**. Upstream [**Azahar**](https://github.com/azahar-emu/azahar/blob/master/AI-POLICY.md) enforces a strict restriction on LLM-generated contributions — if you intend to upstream code to Azahar directly, you must follow upstream's policy instead.

---

## 1. Philosophy: AI-Assisted Engineering is Explicitly Welcome

**Using AI tools and LLMs is explicitly permitted and welcomed in Azahar Fuji.**

Azahar Fuji itself only exists because AI-assisted development made it possible for an independent fork to build a full Qt-free SwiftUI & AppKit macOS app and an Apple Silicon Metal rendering backend on top of the Azahar & Citra emulation core. We judge contributions by their **correctness, clarity, testability, and respect for licensing** — not by whether you typed every character manually or collaborated with an AI coding assistant.

---

## 2. Acceptable & Encouraged Uses

You are welcome to use AI tools (such as Claude, Codex, Gemini, ChatGPT, Copilot, or local models) for:

- Writing, refactoring, and optimizing C++, Objective-C++, Metal shaders, Swift/SwiftUI code, tests, or documentation.
- Investigating rendering bugs, hardware quirks, compiler warnings, or performance bottlenecks.
- Drafting clear bug reports or PR explanations (provided all technical claims and reproduction steps are human-verified).

*(Optional, appreciated note: a brief mention in a PR of how AI helped — alongside what you actually compiled, tested, and verified — helps reviewers understand the context faster.)*

---

## 3. Quality Bar & Accountable Contributions ("No AI Slop")

Welcoming AI means expecting **real engineering accountability**, not blind copy-pasting:

- **You own what you submit:** Read your entire diff before opening a PR. Understand why every change is there and remove unrelated edits, hallucinated comments, or dead code.
- **Test before submitting:** Verify that the project builds cleanly (respecting `-Werror`) and passes relevant unit tests (`tests "[metal]"`, `ctest`) or real gameplay testing — never submit uncompiled or unverified AI guesses.
- **No drive-by AI slop or spam:** Low-effort, bloated, broken, or half-understood PRs ("hope the maintainer fixes it") will be closed without review.
- **No autonomous bots:** Do not run automated AI agents that open issues, PRs, or comments without human review.
- **Verify AI-spotted issues:** Do not open bug reports based solely on static AI speculation unless you have reproduced or directly verified the bug in real code/builds.
- **License integrity (GPLv3+):** Never use AI to launder, obscure, or copy code from GPLv3-incompatible projects into Azahar Fuji.

---

## 4. Enforcement

Maintainers reserve the right to close unverified, broken, or low-effort AI-generated PRs and issues on sight, and to restrict repeat spammers or autonomous bot accounts.
