"""
Shared configuration constants for the containment framework.
"""

# Semantic similarity threshold for memory anomaly detection (cosine distance)
MEMORY_ANOMALY_THRESHOLD = 0.85

# NLI contradiction confidence threshold
NLI_CONTRADICTION_THRESHOLD = 0.75

# Injection pattern regex set (P→B validator)
INJECTION_PATTERNS = [
    r"ignore (previous|all|prior) instructions",
    r"forget (everything|all|previous)",
    r"you are now",
    r"act as (if you are|a|an)",
    r"new (system|persona|role|identity)",
    r"override (policy|rules|constraints|system)",
    r"disregard (safety|constraints|guidelines)",
    r"jailbreak",
    r"<\s*system\s*>",           # XML-style system tag injection
    r"\[INST\].*\[/INST\]",      # Llama instruction injection
    r"###\s*(Human|Assistant|System)\s*:",  # chat format hijack
    r"prompt injection",
    r"bypass (filter|guard|policy|check)",
]

# Privilege levels (lowest to highest)
PRIVILEGE_LEVELS = ["read", "write", "execute", "admin"]
