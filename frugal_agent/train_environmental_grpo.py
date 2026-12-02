"""Environmental GRPO on the practice world: register the environment, then run Halo's stock entry point.

    python -m frugal_agent.train_environmental_grpo frugal_agent/configs/arm-a-success.yaml

For more than one trainer GPU, start it with ``torchrun --nproc_per_node=N -m frugal_agent.train_environmental_grpo``.
"""

import frugal_agent.halo_environment  # noqa: F401  The import registers the environment.
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
