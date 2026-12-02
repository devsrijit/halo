"""Environmental GRPO on the gauntlet world: register the environment, then run Halo's stock entry point.

    python -m gauntlet.train_environmental_grpo gauntlet/configs/environmental-grpo.yaml

For more than one trainer GPU, start it with ``torchrun --nproc_per_node=N -m gauntlet.train_environmental_grpo``.
"""

import gauntlet.halo_environment  # noqa: F401  The import registers the environment.
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
