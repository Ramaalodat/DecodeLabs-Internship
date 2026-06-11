# ============================================================
#   DecodeLabs | Industrial Training Kit | Batch 2026
#   Project 1  :  Rule-Based AI Chatbot
#   Engineer   :  YOU
# ============================================================

# ── KNOWLEDGE BASE (Dictionary – O(1) lookup) ───────────────
responses = {
    # Greetings
    "hello"        : "Hello! Welcome to DecodeLabs. How can I assist you today?",
    "hi"           : "Hi there! I'm your DecodeLabs assistant. What do you need?",
    "hey"          : "Hey! Great to see you. How can I help?",

    # Identity
    "who are you"  : "I'm DecoBot, a rule-based AI assistant built at DecodeLabs.",
    "what are you" : "I'm a Rule-Based AI Chatbot — Project 1 of the DecodeLabs AI training kit.",
    "your name"    : "My name is DecoBot. Nice to meet you!",

    # Well-being
    "how are you"  : "I'm running at 100% efficiency! Thanks for asking. 😊",
    "are you okay" : "All systems operational. Never been better!",

    # DecodeLabs info
    "what is decodelabs" : "DecodeLabs is an industrial AI training program that turns interns into professional AI engineers through real projects.",
    "tell me about decodelabs" : "DecodeLabs is based in Greater Lucknow, India. We build AI engineers through hands-on projects starting from rule-based logic all the way to deep learning.",

    # Project info
    "what is this project"   : "This is Project 1: Rule-Based AI Chatbot. The goal is to master control flow and decision-making logic — the skeleton of every intelligent system.",
    "what is project 1"      : "Project 1 is the foundation phase. You build a chatbot using if-else logic and dictionaries before moving to machine learning.",
    "what is rule based ai"  : "Rule-Based AI is a deterministic system where every response is explicitly programmed. No randomness, no hallucinations — pure logic.",

    # AI concepts
    "what is ai"             : "Artificial Intelligence is the simulation of human intelligence in machines. It includes rule-based systems, machine learning, and deep learning.",
    "what is machine learning" : "Machine Learning is when a system learns patterns from data instead of being explicitly programmed. You'll get there in later projects!",
    "what is a chatbot"      : "A chatbot is a program designed to simulate conversation with humans. This one uses deterministic rules — no LLM needed!",
    "what is an llm"         : "An LLM (Large Language Model) is a probabilistic AI trained on massive text data. Unlike this bot, it predicts the next word rather than following fixed rules.",
    "what is the ipo model"  : "The IPO Model stands for Input → Process → Output. It's the foundational blueprint of this chatbot: sanitize input, match intent, generate response.",

    # Help
    "help"     : "I can answer questions about DecodeLabs, AI concepts, this project, or just chat. Try asking: 'what is AI' or 'tell me about decodelabs'.",
    "commands" : "You can type: hello, help, who are you, what is AI, what is this project, joke, time, bye, exit, quit.",

    # Fun / Personality
    "joke"       : "Why do programmers prefer dark mode? Because light attracts bugs! 🐛",
    "tell me a joke" : "Why did the AI break up with the algorithm? Because it felt their relationship lacked depth… neural depth. 🤖",
    "are you human" : "No, I'm a machine built with pure Python logic. But I appreciate the compliment!",
    "do you sleep"  : "Nope! I run in an infinite while loop — I never stop unless you say 'exit'. 😄",

    # Farewell
    "bye"     : "Goodbye! Keep building, keep learning. See you next session! 👋",
    "goodbye" : "Farewell, engineer! Remember: every expert was once a beginner. 🚀",
    "see you"  : "See you later! Don't forget to push your code. 😉",
}

# ── PHASE 1 : INPUT & SANITIZATION ──────────────────────────
def sanitize(raw_input: str) -> str:
    """Normalize raw user input: lowercase + strip whitespace."""
    return raw_input.lower().strip()

# ── PHASE 2 : PROCESS — INTENT MATCHING ─────────────────────
def get_response(clean_input: str) -> str:
    """
    Look up the clean input in the knowledge base.
    Uses dict.get() for O(1) lookup + built-in fallback.
    """
    return responses.get(clean_input, "I don't understand that yet. Try typing 'help' to see what I can do!")

# ── PHASE 3 : OUTPUT — RESPONSE GENERATION ──────────────────
def display_response(reply: str) -> None:
    print(f"\n  🤖 DecoBot: {reply}\n")

# ── THE HEARTBEAT : INFINITE INPUT LOOP ─────────────────────
def run_chatbot():
    print("=" * 60)
    print("   DecodeLabs | Rule-Based AI Chatbot | Project 1")
    print("=" * 60)
    print("   Type 'help' for commands. Type 'exit' to quit.\n")

    while True:                                  # ← Infinite loop (heartbeat)
        raw_input = input("  You: ")             # ← Raw feed
        clean_input = sanitize(raw_input)        # ← Sanitization & normalization

        # ── EXIT STRATEGY : Clean break command ─────────────
        if clean_input in ("exit", "quit", "q"):
            display_response("Shutting down... Goodbye, engineer! 🚀")
            break                                # ← Kill command

        # ── Skip empty input ─────────────────────────────────
        if not clean_input:
            continue

        # ── O(1) Dictionary lookup + fallback ───────────────
        reply = get_response(clean_input)        # ← Intent matching
        display_response(reply)                  # ← Response generation

# ── ENTRY POINT ──────────────────────────────────────────────
if __name__ == "__main__":
    run_chatbot()
