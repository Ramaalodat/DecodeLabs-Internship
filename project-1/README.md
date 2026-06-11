# DecodeLabs – Project 1: Rule-Based AI Chatbot 🤖

**Industrial Training Kit | Batch 2026**

---

## How to Run

Make sure Python 3 is installed, then:

```
python chatbot.py
```

No external libraries needed — pure Python only.

---

## Project Specifications (from the Logic Skeleton)

| Requirement    | Status |
|----------------|--------|
| Input Loop     | ✅ Continuous `while True` cycle |
| Sanitization   | ✅ `.lower().strip()` on every input |
| Knowledge Base | ✅ Dictionary with 25+ intents |
| Fallback       | ✅ Default response via `.get()` |
| Exit Strategy  | ✅ `exit` / `quit` / `q` breaks the loop |

---

## Architecture: IPO Model

```
INPUT (raw text)
    → Sanitization: lower() + strip()
        → PROCESS: dict.get(key, fallback)  ← O(1) lookup
            → OUTPUT: print response
                → loop back
```

---

## Sample Commands to Try

- `hello` / `hi` / `hey`
- `who are you`
- `what is ai`
- `what is this project`
- `tell me about decodelabs`
- `joke`
- `help`
- `exit`
