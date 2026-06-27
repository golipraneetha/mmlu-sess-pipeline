#!/usr/bin/env python3
"""
MMLU-SESS Pipeline — Single-Turn Non-Math Subset Selection

Tests SESS on MMLU humanities/social science/language questions.
Compares difficulty vs disc+var on non-math single-turn QA.

Usage:
    python run_pipeline.py
    python run_pipeline.py --num-questions 40 --budget 10
    python run_pipeline.py --skip-matrix
"""

import argparse
import os
import time
import json
import numpy as np

import config


PROMPT_TEMPLATES = [
    "Answer this question by selecting A, B, C, or D:\n\n{question}\n\nAnswer:",
    "Choose the correct answer. Think carefully before responding.\n\n{question}\n\nThe answer is:",
    "Select the best answer for this multiple-choice question.\n\n{question}\n\nCorrect answer:",
    "Read the question and pick the right option (A, B, C, or D).\n\n{question}\n\nMy answer:",
    "{question}\n\nWhich option is correct? Reply with just the letter.",
    "You are knowledgeable in humanities and social science. Answer:\n\n{question}\n\nAnswer:",
]


def format_prompt(template: str, question: str) -> str:
    return template.format(question=question)


def parse_args():
    parser = argparse.ArgumentParser(description="MMLU-SESS Pipeline")
    parser.add_argument("--scorer-model", type=str, default=None)
    parser.add_argument("--optimizer-model", type=str, default=None)
    parser.add_argument("--num-questions", type=int, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--num-prompts", type=int, default=None)
    parser.add_argument("--opro-steps", type=int, default=None)
    parser.add_argument("--skip-matrix", action="store_true")
    parser.add_argument("--matrix-path", type=str, default="results/matrix.npy")
    parser.add_argument("--skip-opro", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.scorer_model:
        config.SCORER_MODEL = args.scorer_model
        config.TARGET_MODEL = args.scorer_model
    if args.optimizer_model:
        config.OPTIMIZER_MODEL = args.optimizer_model
    if args.num_questions:
        config.NUM_QUESTIONS = args.num_questions
    if args.budget:
        config.BUDGET_K = args.budget
    if args.num_prompts:
        config.NUM_PROMPTS = args.num_prompts
    if args.opro_steps:
        config.OPRO_STEPS = args.opro_steps

    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    print("=" * 70)
    print("MMLU-SESS PIPELINE — Non-Math Single-Turn Subset Selection")
    print("=" * 70)
    print(f"  Model:          {config.SCORER_MODEL}")
    print(f"  Optimizer:      {config.OPTIMIZER_MODEL}")
    print(f"  Questions:      {config.NUM_QUESTIONS}")
    print(f"  Subjects:       {config.MMLU_SUBJECTS}")
    print(f"  Budget k:       {config.BUDGET_K}")
    print(f"  OPRO steps:     {config.OPRO_STEPS}")
    print(f"  Prompts:        {config.NUM_PROMPTS}")
    print("=" * 70)

    start_time = time.time()

    # ── Step 1: Check Ollama ──
    print("\n[Step 1] Checking Ollama connection...")
    from ollama_client import check_ollama_running
    if not check_ollama_running():
        return

    # ── Step 2: Load Data ──
    print("\n[Step 2] Loading MMLU questions...")
    from data_loader import load_mmlu, split_pool_test
    questions = load_mmlu(config.NUM_QUESTIONS)

    subjects = {}
    for q in questions:
        subjects[q["subject"]] = subjects.get(q["subject"], 0) + 1
    print(f"\nSubject distribution:")
    for subj, count in sorted(subjects.items()):
        print(f"  {subj}: {count}")

    pool, test = split_pool_test(questions)

    # ── Step 3: Build or Load Matrix ──
    if args.skip_matrix and os.path.exists(args.matrix_path):
        print(f"\n[Step 3] Loading pre-built matrix from {args.matrix_path}")
        from matrix_builder import load_matrix
        matrix = load_matrix(args.matrix_path)
    else:
        print("\n[Step 3] Building prompt × question matrix...")
        from ollama_client import generate, check_answer
        from matrix_builder import save_matrix
        from concurrent.futures import ThreadPoolExecutor, as_completed

        prompts = PROMPT_TEMPLATES[:config.NUM_PROMPTS]
        num_q = len(pool)
        total = len(prompts) * num_q
        parallel = config.PARALLEL_CALLS

        print(f"  {len(prompts)} prompts × {num_q} questions = {total} calls (parallel={parallel})")

        matrix = np.zeros((len(prompts), num_q), dtype=float)

        def _score_one(template, item, model):
            full_prompt = format_prompt(template, item["question"])
            response = generate(full_prompt, model=model)
            return check_answer(response, item["answer"])

        for i, template in enumerate(prompts):
            futures = {}
            with ThreadPoolExecutor(max_workers=parallel) as executor:
                for j, item in enumerate(pool):
                    fut = executor.submit(_score_one, template, item, config.SCORER_MODEL)
                    futures[fut] = j

                for fut in as_completed(futures):
                    j = futures[fut]
                    try:
                        matrix[i][j] = 1.0 if fut.result() else 0.0
                    except Exception:
                        matrix[i][j] = 0.0

            row_acc = matrix[i].mean()
            print(f"  Prompt {i+1}/{len(prompts)}: {row_acc:.1%} accuracy")

        print(f"\nMatrix built. Shape: {matrix.shape}")
        print(f"Overall accuracy: {matrix.mean():.1%}")
        save_matrix(matrix, os.path.join(config.RESULTS_DIR, "matrix.npy"))

    # ── Step 4: Compute Signals ──
    print("\n[Step 4] Computing signals from matrix...")
    from signals import compute_all_signals
    signals = compute_all_signals(matrix)

    # ── Step 5: Compute Similarity Matrix ──
    print("\n[Step 5] Computing question similarity matrix...")
    from sess_selector import compute_similarity_matrix
    sim_matrix = compute_similarity_matrix(pool)

    # ── Step 6: Select Subsets ──
    print("\n[Step 6] Running SESS subset selection...")
    from sess_selector import select_subsets
    subsets = select_subsets(pool, signals, sim_matrix)

    if args.skip_opro:
        print("\n[Skipping OPRO]")
        from evaluator import save_results
        save_results({}, {}, signals, subsets)
        elapsed = time.time() - start_time
        print(f"\nTotal time: {elapsed/60:.1f} minutes")
        return

    # ── Step 7: Run OPRO on Each Subset ──
    print("\n[Step 7] Running OPRO optimization on each subset...")
    from optimizer import run_opro

    opro_methods = getattr(config, 'OPRO_METHODS', None)
    opro_cache_path = os.path.join(config.RESULTS_DIR, "opro_cache.json")

    optimization_results = {}
    if os.path.exists(opro_cache_path):
        with open(opro_cache_path) as f:
            optimization_results = json.load(f)
        print(f"  Loaded {len(optimization_results)} cached OPRO results")

    for method_name, indices in subsets.items():
        if opro_methods and method_name not in opro_methods:
            print(f"\n  Skipping OPRO for '{method_name}' (not in OPRO_METHODS)")
            continue
        if not indices:
            print(f"\n  Skipping '{method_name}' (empty subset)")
            continue
        if method_name in optimization_results:
            print(f"\n  '{method_name}' already cached, skipping")
            continue

        print(f"\n{'─'*60}")
        print(f"Optimizing with: {method_name} ({len(indices)} questions)")
        print(f"{'─'*60}")

        eval_questions = [pool[i] for i in indices]
        result = run_opro(eval_questions, label=method_name)
        optimization_results[method_name] = result

        with open(opro_cache_path, "w") as f:
            json.dump(optimization_results, f, indent=2, default=str)
        print(f"  Saved '{method_name}' result to cache")

    # ── Step 8: Final Evaluation ──
    print("\n[Step 8] Evaluating best prompts on held-out test set...")
    from evaluator import evaluate_and_report, save_results

    report = evaluate_and_report(
        optimization_results, test,
        signals=signals, subsets=subsets
    )

    save_results(report, optimization_results, signals, subsets)

    elapsed = time.time() - start_time
    print(f"\nTotal pipeline time: {elapsed/60:.1f} minutes")
    print(f"Results saved to {config.RESULTS_DIR}/")


if __name__ == "__main__":
    main()
