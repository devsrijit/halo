"""Print the expected reward of the three reference policies for a range of tool cost weights.

    python -m frugal_agent.reward_table

Weight 0 is arm A. Each other weight is arm B. The table shows from which weight a guess pays more than a lookup.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from statistics import fmean

from frugal_agent.generator import DEFAULT_GENERATOR_CONFIG, DIFFICULTIES, GeneratorConfig, generate_task
from frugal_agent.grading import Episode, Grade, grade_episode
from frugal_agent.policies import POLICIES
from frugal_agent.rewards import DEFAULT_TOOL_COST_WEIGHT, arm_b_reward
from frugal_agent.seeds import DEV, dataset_world_seeds
from frugal_agent.tasks import Task

DEFAULT_WEIGHTS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


def expected_reward(grades: Sequence[Grade], tool_cost_weight: float) -> float:
    return fmean(arm_b_reward(grade, tool_cost_weight).total for grade in grades)


def break_even_weight(lookup: Sequence[Grade], guess: Sequence[Grade]) -> float:
    """The weight at which ``lookup`` and ``guess`` earn the same expected reward. Above it the guess earns more. The
    value holds while no episode reaches the tool cost cap."""
    success_gain = fmean(grade.success for grade in lookup) - fmean(grade.success for grade in guess)
    cost_gain = fmean(grade.tool_cost for grade in lookup) - fmean(grade.tool_cost for grade in guess)
    return success_gain / cost_gain


def grade_policy(tasks: Sequence[Task], policy: Callable[[Task], Episode]) -> list[Grade]:
    return [grade_episode(task, policy(task)) for task in tasks]


def format_reward_table(tasks: Sequence[Task], weights: Sequence[float], default_weight: float) -> str:
    grades = {name: grade_policy(tasks, policy) for name, policy in POLICIES.items()}
    lines = [f"Expected reward over {len(tasks)} tasks", "", "| tool_cost_weight | " + " | ".join(grades) + " |"]
    lines.append("|---|" + "---|" * len(grades))
    for weight in weights:
        cells = " | ".join(f"{expected_reward(grades[name], weight):.3f}" for name in grades)
        lines.append(f"| {weight:.2f} | {cells} |")
    lines += [
        "",
        f"By difficulty at tool_cost_weight {default_weight:.2f}",
        "",
        "| difficulty | oracle cost | oracle | guesser | break-even weight |",
        "|---|---|---|---|---|",
    ]
    for difficulty in DIFFICULTIES:
        oracle = [grade for grade in grades["oracle"] if grade.difficulty == difficulty]
        guesser = [grade for grade in grades["guesser"] if grade.difficulty == difficulty]
        lines.append(
            f"| {difficulty} | {fmean(grade.tool_cost for grade in oracle):.2f} "
            f"| {expected_reward(oracle, default_weight):.3f} | {expected_reward(guesser, default_weight):.3f} "
            f"| {break_even_weight(oracle, guesser):.3f} |"
        )
    lines.append(
        f"| all | {fmean(grade.tool_cost for grade in grades['oracle']):.2f} "
        f"| {expected_reward(grades['oracle'], default_weight):.3f} "
        f"| {expected_reward(grades['guesser'], default_weight):.3f} "
        f"| {break_even_weight(grades['oracle'], grades['guesser']):.3f} |"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print the expected reward of the reference policies.")
    parser.add_argument("--n", type=int, default=3000, help="The number of dev tasks (default: %(default)s).")
    parser.add_argument(
        "--seed", type=int, default=0, help="The dataset seed of the dev tasks (default: %(default)s)."
    )
    parser.add_argument(
        "--default-share",
        type=float,
        default=DEFAULT_GENERATOR_CONFIG.default_share,
        help="The probability that an answer equals the default of its field (default: %(default)s).",
    )
    parser.add_argument(
        "--tool-cost-weight",
        type=float,
        default=DEFAULT_TOOL_COST_WEIGHT,
        help="The weight of the table by difficulty (default: %(default)s).",
    )
    args = parser.parse_args(argv)
    config = GeneratorConfig(default_share=args.default_share)
    tasks = [generate_task(seed, config) for seed in dataset_world_seeds(DEV, args.seed, args.n)]
    sys.stdout.write(format_reward_table(tasks, DEFAULT_WEIGHTS, args.tool_cost_weight) + "\n")


if __name__ == "__main__":
    main()
