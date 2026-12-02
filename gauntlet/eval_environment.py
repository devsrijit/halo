"""Evaluate a served model on the practice world: register the environment, then run Halo's stock eval.

    python -m gauntlet.eval_environment --training_config gauntlet/configs/eval.yaml \\
        --dataset data/gauntlet/eval-seed7-n500.jsonl --context_fields task --group_by default_tag \\
        --model <served-name> --num_examples 0 --save_trajectories <run.jsonl>

Then grade the trajectory file with ``python -m gauntlet.report``.
"""

import gauntlet.halo_environment  # noqa: F401  The import registers the environment.
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
