"""
Configuration for the MMLU SESS pipeline.
Tests SESS on non-math single-turn QA (humanities, social science, language).
"""

# ── Ollama Settings ──
OLLAMA_BASE_URL = "http://localhost:11434"
SCORER_MODEL = "qwen3:1.7b"
OPTIMIZER_MODEL = "qwen3:1.7b"
TARGET_MODEL = "qwen3:1.7b"
TEMPERATURE = 0.0
OPTIMIZER_TEMPERATURE = 0.7

# ── Dataset Settings ──
NUM_QUESTIONS = 70
TEST_SIZE = 20
POOL_SIZE = 50

MMLU_SUBJECTS = [
    "philosophy",
    "world_religions",
    "prehistory",
    "high_school_us_history",
    "high_school_european_history",
    "sociology",
    "high_school_psychology",
    "human_sexuality",
    "logical_fallacies",
    "miscellaneous",
]

# ── Matrix Building ──
NUM_PROMPTS = 6
MAX_TOKENS_ANSWER = 256
ANSWER_EXTRACT_TIMEOUT = 5
PARALLEL_CALLS = 4

# ── SESS Selection ──
BUDGET_K = 15
SIMILARITY_ALPHA = 0.7
LAMBDA_WREP = 0.5
FLOOR_THRESHOLD = 0.10
CEILING_THRESHOLD = 0.90
MIDRANGE_LOW = 0.30
MIDRANGE_HIGH = 0.70

# ── OPRO Optimization ──
OPRO_STEPS = 3
OPRO_CANDIDATES_PER_STEP = 1
OPRO_HISTORY_SIZE = 10
OPRO_METHODS = [
    "sess_rep",
    "sess_wrep_difficulty",
    "sess_wrep_discrimination",
    "sess_wrep_variance",
    "sess_wrep_disc_var",
]

# ── Embedding ──
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ── Output ──
RESULTS_DIR = "results"
VERBOSE = True
