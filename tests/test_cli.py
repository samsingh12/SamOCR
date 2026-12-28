import os
import subprocess
import sys
from pathlib import Path

import samocr


def test_the_help_can_be_written_to_a_file_on_windows():
    """There a file or pipe gets the system's old character set, which has no tick box."""
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONPATH": str(Path(samocr.__file__).parents[1])}
    done = subprocess.run([sys.executable, "-m", "samocr", "--help"], capture_output=True, env=env)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")[-300:]
    assert "\u2611" in done.stdout.decode("utf-8")
