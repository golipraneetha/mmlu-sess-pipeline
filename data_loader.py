"""
Load MMLU questions for non-math single-turn evaluation.
Focuses on humanities, social science, and language subjects.
"""

import json
import os
import random
import config


def load_mmlu(num_questions: int = None,
              cache_path: str = "data/mmlu_filtered.json") -> list[dict]:
    num_questions = num_questions or config.NUM_QUESTIONS

    if os.path.exists(cache_path):
        with open(cache_path) as f:
            questions = json.load(f)
        print(f"Loaded {len(questions)} cached MMLU questions")
        return questions[:num_questions]

    print("Loading MMLU from HuggingFace...")
    from datasets import load_dataset

    questions = []
    choice_labels = ["A", "B", "C", "D"]

    for subject in config.MMLU_SUBJECTS:
        try:
            ds = load_dataset("cais/mmlu", subject, split="test", trust_remote_code=True)
        except Exception:
            try:
                ds = load_dataset("lukaemon/mmlu", subject, split="test")
            except Exception as e:
                print(f"  [WARNING] Could not load '{subject}': {e}")
                continue

        for row in ds:
            q_text = row["question"]
            choices = row["choices"] if "choices" in row else [
                row.get("A", ""), row.get("B", ""), row.get("C", ""), row.get("D", "")
            ]
            answer_idx = row["answer"]

            if isinstance(answer_idx, str):
                answer_idx = choice_labels.index(answer_idx) if answer_idx in choice_labels else int(answer_idx)

            choices_text = "\n".join(
                f"{choice_labels[i]}. {c}" for i, c in enumerate(choices)
            )
            answer_letter = choice_labels[answer_idx]

            questions.append({
                "question": f"{q_text}\n\n{choices_text}",
                "answer": answer_letter,
                "subject": subject,
                "raw_question": q_text,
            })

        print(f"  Loaded {subject}: {len([q for q in questions if q['subject'] == subject])} questions")

    random.seed(42)
    random.shuffle(questions)
    questions = questions[:num_questions]

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(questions, f, indent=2)
    print(f"Cached {len(questions)} questions to {cache_path}")

    return questions


def split_pool_test(questions: list[dict],
                    test_size: int = None) -> tuple[list[dict], list[dict]]:
    test_size = test_size or config.TEST_SIZE
    if test_size >= len(questions):
        test_size = max(1, len(questions) // 4)
        print(f"  [WARNING] Adjusted test_size to {test_size}")

    by_subject = {}
    for q in questions:
        by_subject.setdefault(q["subject"], []).append(q)

    pool, test = [], []
    for subj, items in by_subject.items():
        n_test = max(1, round(len(items) * test_size / len(questions)))
        test.extend(items[:n_test])
        pool.extend(items[n_test:])

    print(f"Split: {len(pool)} pool, {len(test)} test (stratified by subject)")
    return pool, test
