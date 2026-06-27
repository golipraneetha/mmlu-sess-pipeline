"""
OPRO-style prompt optimizer for MMLU multiple-choice questions.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import config
from ollama_client import generate, check_answer


def _eval_one(prompt_text, item, model):
    full_prompt = prompt_text.format(question=item["question"])
    response = generate(full_prompt, model=model)
    return check_answer(response, item["answer"])


def evaluate_prompt(prompt_text: str, questions: list[dict],
                    model: str = None) -> tuple[float, list[bool]]:
    model = model or config.TARGET_MODEL
    parallel = getattr(config, 'PARALLEL_CALLS', 1)
    results = [False] * len(questions)

    with ThreadPoolExecutor(max_workers=parallel) as executor:
        futures = {}
        for j, item in enumerate(questions):
            fut = executor.submit(_eval_one, prompt_text, item, model)
            futures[fut] = j

        for fut in as_completed(futures):
            j = futures[fut]
            try:
                results[j] = fut.result()
            except Exception:
                results[j] = False

    accuracy = sum(results) / len(results) if results else 0
    return accuracy, results


def generate_candidate_prompts(history: list[dict], num_candidates: int = None,
                                model: str = None) -> list[str]:
    num_candidates = num_candidates or config.OPRO_CANDIDATES_PER_STEP
    model = model or config.OPTIMIZER_MODEL

    history_text = "\n".join(
        f"Score: {h['score']:.1%} — Prompt: \"{h['prompt'][:200]}\""
        for h in history[-config.OPRO_HISTORY_SIZE:]
    )

    meta_prompt = f"""You are an expert prompt engineer optimizing prompts for multiple-choice questions across humanities, social science, and language topics.

Below are prompts that were tested, along with their accuracy scores. Higher is better.

{history_text}

Generate {num_candidates} NEW and DIFFERENT prompt templates that will score higher than the best one above.
Each prompt must contain {{question}} as a placeholder where the question and answer choices will be inserted.

Requirements:
- Each prompt should instruct the model to select the correct answer (A, B, C, or D)
- Try different reasoning strategies (elimination, evidence-based, step-by-step analysis)
- The prompt should work well across humanities, social science, and language topics
- Learn from what worked (high scores) and what didn't (low scores)

Output ONLY the prompts, one per block, separated by "---". Nothing else.
"""

    response = generate(meta_prompt, model=model,
                       temperature=config.OPTIMIZER_TEMPERATURE,
                       max_tokens=1024)

    candidates = []
    for part in response.split("---"):
        part = part.strip().strip('"').strip("'")
        if part and "{question}" in part:
            candidates.append(part)
        elif part and len(part) > 20:
            candidates.append(part + "\n\n{question}")

    if not candidates and len(response) > 20:
        candidates = [response.strip() + "\n\n{question}"]

    return candidates[:num_candidates]


def run_opro(eval_questions: list[dict], seed_prompts: list[dict] = None,
             steps: int = None, label: str = "OPRO") -> dict:
    steps = steps or config.OPRO_STEPS

    if seed_prompts is None:
        seed_prompts = [
            "Answer the following multiple-choice question. Reply with just the letter (A, B, C, or D).\n\n{question}",
            "Read the question carefully and select the best answer. Think step by step, then give your final answer as a single letter.\n\n{question}",
            "You are an expert in humanities and social science. Choose the correct answer for this question. Respond with the letter only.\n\n{question}",
        ]
    else:
        seed_prompts = [p["text"] if isinstance(p, dict) else p for p in seed_prompts]

    history = []
    print(f"\n  [{label}] Evaluating {len(seed_prompts)} seed prompts...")
    for prompt_text in seed_prompts:
        score, _ = evaluate_prompt(prompt_text, eval_questions)
        history.append({"prompt": prompt_text, "score": score})

    history.sort(key=lambda x: x["score"])
    best = max(history, key=lambda x: x["score"])
    print(f"  [{label}] Best seed: {best['score']:.1%}")

    for step in tqdm(range(steps), desc=f"  [{label}] OPRO"):
        candidates = generate_candidate_prompts(history)

        for prompt_text in candidates:
            score, _ = evaluate_prompt(prompt_text, eval_questions)
            history.append({"prompt": prompt_text, "score": score})

        history.sort(key=lambda x: x["score"])
        current_best = max(history, key=lambda x: x["score"])

        if current_best["score"] > best["score"]:
            best = current_best
            tqdm.write(f"  [{label}] Step {step+1}: New best = {best['score']:.1%}")

    print(f"  [{label}] Final best: {best['score']:.1%}")

    return {
        "best_prompt": best["prompt"],
        "best_score": best["score"],
        "history": history,
    }
