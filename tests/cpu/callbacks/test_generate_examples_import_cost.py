"""The example callback loads its experiment loggers only when it logs to one, so every launch that does not use
them skips their import time. The check runs in a fresh interpreter, because other tests may import the loggers."""

import subprocess
import sys

import pytest

_PROBE = """
import sys
import halo.callbacks.generate_examples
print(",".join(name for name in ("clearml", "wandb") if name in sys.modules))
"""


@pytest.mark.parametrize("logger_module", ["clearml", "wandb"])
def test_importing_the_callback_does_not_import_a_logger(logger_module):
    result = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, check=True)
    assert logger_module not in result.stdout.strip().split(",")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
