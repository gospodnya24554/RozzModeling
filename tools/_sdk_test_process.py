"""Run the authored Python test fixtures without a POSIX shebang dependency."""
import subprocess
import sys
from unittest.mock import patch


def activate(test, fixture):
    script = str(fixture.resolve())
    popen = subprocess.Popen

    def launch(argv, *args, **kwargs):
        if isinstance(argv, (list, tuple)) and argv and argv[0] == script:
            argv = [sys.executable, *argv]
        return popen(argv, *args, **kwargs)

    override = patch.object(subprocess, "Popen", new=launch)
    override.start()
    test.addCleanup(override.stop)
