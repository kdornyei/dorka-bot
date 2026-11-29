"""
DOR-7: benchmark the bot against the Metaculus community prediction.

Runs one or more copies of the bot on open binary questions from the main
Metaculus site (at least 30 forecasters, community prediction visible) and
scores each forecast with the expected baseline score, treating the community
prediction as the truth. Nothing is published to Metaculus.

Tournament questions (FutureEval / AIB / MiniBench / Metaculus Cup) are
excluded: tuning the bot on open tournament questions is against the rules.

The chosen questions are saved, so a later benchmark can reuse exactly the same
set (--questions-file), and the real score can be computed once they resolve.

Usage:
    python benchmark.py --num-questions 50 --copies 2
    python benchmark.py --questions-file benchmarks/<run>/questions.json --copies 2

Output (uploaded as a GitHub Actions artifact): benchmarks/run-<time>/
    questions.json  - the question set (post id, url, title, community prediction)
    results.csv     - one row per question and bot copy
    summary.md      - average score per copy, difference, cost
    reports-copy-<n>.json - raw forecast reports of each bot copy
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import math
import os
import statistics
from collections import Counter
from datetime import datetime, timedelta, timezone

from forecasting_tools import ApiFilter, BinaryQuestion, BinaryReport, MetaculusApi
from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import (
    MonetaryCostManager,
)

from main import build_bot

logger = logging.getLogger(__name__)

BENCHMARK_FOLDER = "benchmarks"

# Any question whose tournament / question series slug contains one of these
# is excluded (bot tournaments and the human cup).
EXCLUDED_SLUG_PARTS = ["futureeval", "aib", "minibench", "bot-", "metaculus-cup"]


def is_tournament_question(question: BinaryQuestion) -> bool:
    slugs = [s.lower() for s in question.tournament_slugs]
    return any(part in slug for slug in slugs for part in EXCLUDED_SLUG_PARTS)


def pick_questions(num_questions: int) -> list[BinaryQuestion]:
    """
    Own question filter instead of MetaculusApi.get_benchmark_questions.

    The library version also requires include_bots_in_aggregates == False.
    If the API does not send that field, every question is dropped (this is
    what happened in the first benchmark run: 0 questions). Here that filter
    is left out, and the reason for every dropped question is logged.
    """
    api_filter = ApiFilter(
        allowed_statuses=["open"],
        allowed_types=["binary"],
        num_forecasters_gte=30,
        open_time_gt=datetime.now(timezone.utc) - timedelta(days=365),
        group_question_mode="exclude",
    )
    # Ask for extra questions, because some are removed below.
    candidates = asyncio.run(
        MetaculusApi.get_questions_matching_filter(
            api_filter,
            num_questions=num_questions * 3,
            randomly_sample=True,
            error_if_question_target_missed=False,
        )
    )
    candidates = [q for q in candidates if isinstance(q, BinaryQuestion)]

    no_community = [q for q in candidates if q.community_prediction_at_access_time is None]
    tournament = [
        q
        for q in candidates
        if q.community_prediction_at_access_time is not None and is_tournament_question(q)
    ]
    kept = [
        q
        for q in candidates
        if q.community_prediction_at_access_time is not None and not is_tournament_question(q)
    ]
    bots_field = Counter(str(q.includes_bots_in_aggregates) for q in candidates)
    logger.info(
        f"Benchmark questions: {len(candidates)} candidates, "
        f"{len(no_community)} removed (no community prediction), "
        f"{len(tournament)} removed (tournament question), "
        f"{len(kept)} kept, using {min(num_questions, len(kept))}. "
        f"include_bots_in_aggregates values: {dict(bots_field)}"
    )
    if not kept:
        raise RuntimeError(
            "No benchmark questions left after filtering - nothing to measure. "
            "See the log line above for the reasons."
        )
    return kept[:num_questions]


def load_questions(path: str) -> list[BinaryQuestion]:
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    post_ids = [item["post_id"] for item in saved]
    questions = [MetaculusApi.get_question_by_post_id(pid) for pid in post_ids]
    return [q for q in questions if isinstance(q, BinaryQuestion)]


def save_questions(path: str, questions: list[BinaryQuestion]) -> None:
    data = [
        {
            "post_id": q.id_of_post,
            "url": q.page_url,
            "title": q.question_text,
            "community_prediction": q.community_prediction_at_access_time,
            "scheduled_resolution": (
                q.scheduled_resolution_time.isoformat()
                if q.scheduled_resolution_time
                else None
            ),
        }
        for q in questions
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=True)


def _ci95(values: list[float]) -> float:
    if len(values) < 2:
        return float("nan")
    return 1.96 * statistics.stdev(values) / math.sqrt(len(values))


def write_results(folder: str, runs: list[dict], copies: int) -> None:
    rows = []
    per_copy_scores: list[dict[int, float]] = []
    for i, run in enumerate(runs):
        scores: dict[int, float] = {}
        for report in run["reports"]:
            if not isinstance(report, BinaryReport):
                continue
            score = report.expected_baseline_score
            post_id = report.question.id_of_post
            if score is not None and post_id is not None:
                scores[post_id] = score
            rows.append(
                {
                    "copy": i + 1,
                    "post_id": post_id,
                    "question": report.question.question_text,
                    "community": report.community_prediction,
                    "bot": report.prediction,
                    "expected_baseline_score": score,
                    "cost": report.price_estimate,
                }
            )
        per_copy_scores.append(scores)

    with open(os.path.join(folder, "results.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["copy"], delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

    lines = [f"# Benchmark {os.path.basename(folder)}", ""]
    lines.append("| copy | questions | avg expected baseline score | 95% CI +/- | failed | cost (USD) | minutes |")
    lines.append("|---|---|---|---|---|---|---|")
    for i, (run, scores) in enumerate(zip(runs, per_copy_scores)):
        values = list(scores.values())
        avg = statistics.mean(values) if values else float("nan")
        lines.append(
            f"| {i + 1} | {len(values)} | {avg:.2f} | {_ci95(values):.2f} | "
            f"{len(run['failed'])} | {run['cost']:.2f} | {run['minutes']:.1f} |"
        )

    if copies >= 2 and len(per_copy_scores) >= 2:
        a, b = per_copy_scores[0], per_copy_scores[1]
        common = sorted(set(a) & set(b))
        diffs = [a[k] - b[k] for k in common]
        if diffs:
            lines += [
                "",
                "## Copy 1 vs copy 2 (paired, same questions)",
                "",
                f"- common questions: {len(diffs)}",
                f"- mean difference: {statistics.mean(diffs):.2f} (95% CI +/- {_ci95(diffs):.2f})",
                f"- mean absolute difference per question: {statistics.mean(abs(d) for d in diffs):.2f}",
                "",
                "In an A/A test (identical bots) any difference is random noise. "
                "A later prompt change has to beat this noise to count as a real improvement.",
            ]

    with open(os.path.join(folder, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="DOR-7 benchmark against the community prediction")
    parser.add_argument("--num-questions", type=int, default=50)
    parser.add_argument("--copies", type=int, default=2, help="identical bot copies (A/A test)")
    parser.add_argument("--questions-file", type=str, default="", help="reuse a saved question set")
    args = parser.parse_args()

    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    folder = os.path.join(BENCHMARK_FOLDER, f"run-{run_id}")
    os.makedirs(folder, exist_ok=True)

    if args.questions_file:
        questions = load_questions(args.questions_file)
    else:
        questions = pick_questions(args.num_questions)
    save_questions(os.path.join(folder, "questions.json"), questions)

    runs = []
    for copy_number in range(1, args.copies + 1):
        bot = build_bot(
            publish_to_metaculus=False,
            folder_to_save_reports_to=None,
            skip_previously_forecasted_questions=False,
        )
        started = datetime.now(timezone.utc)
        with MonetaryCostManager() as cost_manager:
            reports = asyncio.run(bot.forecast_questions(questions, return_exceptions=True))
            cost = cost_manager.current_usage
        good = [r for r in reports if isinstance(r, BinaryReport)]
        failed = [r for r in reports if isinstance(r, BaseException)]
        BinaryReport.save_object_list_to_file_path(
            good, os.path.join(folder, f"reports-copy-{copy_number}.json")
        )
        runs.append(
            {
                "reports": good,
                "failed": [f"{e.__class__.__name__}: {e}" for e in failed],
                "cost": cost,
                "minutes": (datetime.now(timezone.utc) - started).total_seconds() / 60,
            }
        )
        logger.info(f"Copy {copy_number}: {len(good)} ok, {len(failed)} failed, cost {cost:.2f} USD")
    write_results(folder, runs, args.copies)

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    main()
