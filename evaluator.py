"""
Final evaluation: test optimized prompts on held-out MMLU questions.
"""

import json
import os
import numpy as np
import config
from optimizer import evaluate_prompt


def evaluate_and_report(optimization_results: dict, test_questions: list[dict],
                        signals=None, subsets: dict = None) -> dict:
    print(f"\n{'='*70}")
    print(f"FINAL EVALUATION ON HELD-OUT TEST SET ({len(test_questions)} questions)")
    print(f"{'='*70}")

    report = {}

    for method_name, opro_result in optimization_results.items():
        best_prompt = opro_result["best_prompt"]
        eval_score = opro_result["best_score"]

        test_score, test_results = evaluate_prompt(best_prompt, test_questions)
        print(f"[{method_name}] Test: {test_score:.1%}")

        report[method_name] = {
            "eval_score": eval_score,
            "test_score": test_score,
            "best_prompt": best_prompt,
            "num_opro_steps": len(opro_result["history"]),
        }

        if signals is not None and subsets is not None and method_name in subsets:
            indices = subsets[method_name]
            if indices:
                report[method_name]["subset_avg_disc"] = float(signals.discrimination[indices].mean())
                report[method_name]["subset_avg_pass"] = float(signals.pass_rates[indices].mean())

    print(f"\n{'Method':<28} {'Eval':>10} {'Test':>10} {'Gap':>10} {'Avg Disc':>10}")
    print(f"{'-'*68}")

    for method_name, r in sorted(report.items(), key=lambda x: x[1]["test_score"], reverse=True):
        gap = r["test_score"] - r["eval_score"]
        avg_disc = r.get("subset_avg_disc", 0)
        print(f"{method_name:<28} {r['eval_score']:>9.1%} {r['test_score']:>9.1%} "
              f"{gap:>+9.1%} {avg_disc:>10.3f}")

    winner = max(report.items(), key=lambda x: x[1]["test_score"])
    print(f"\nWINNER: {winner[0]} with {winner[1]['test_score']:.1%} test accuracy")

    return report


def save_results(report: dict, optimization_results: dict,
                 signals=None, subsets: dict = None):
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    report_serializable = {}
    for k, v in report.items():
        report_serializable[k] = {
            key: val for key, val in v.items()
            if isinstance(val, (int, float, str, bool, list))
        }

    with open(os.path.join(config.RESULTS_DIR, "final_report.json"), "w") as f:
        json.dump(report_serializable, f, indent=2)

    if subsets:
        subsets_serializable = {k: [int(i) for i in v] for k, v in subsets.items()}
        with open(os.path.join(config.RESULTS_DIR, "subsets.json"), "w") as f:
            json.dump(subsets_serializable, f, indent=2)

    if signals:
        signals_dict = {
            "pass_rates": signals.pass_rates.tolist(),
            "difficulty": signals.difficulty.tolist(),
            "discrimination": signals.discrimination.tolist(),
            "score_variance": signals.score_variance.tolist(),
        }
        with open(os.path.join(config.RESULTS_DIR, "signals.json"), "w") as f:
            json.dump(signals_dict, f, indent=2)

    print(f"\nResults saved to {config.RESULTS_DIR}/")
