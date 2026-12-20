"""
Pre-commit hook: run the affected tests (pytest --testmon) and keep the output of a run that fails.

A failure that passes on the retry left nothing to read, so the whole output of a failing run is written to
.hook-pytest-last-failure.log (git-ignored) at the top of the repository, and its path is printed. A passing
run leaves the last failure's file as it is.

Usage (called by pre-commit):
    python scripts/run_hook_tests.py [extra pytest arguments]
"""
import subprocess
import sys
from datetime import datetime
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / ".hook-pytest-last-failure.log"

command = [sys.executable, "-m", "pytest", "--testmon", *sys.argv[1:]]
process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
lines = []
for raw in process.stdout:
    line = raw.decode("utf-8", errors="replace")
    lines.append(line)
    sys.stdout.write(line)
    sys.stdout.flush()
code = process.wait()

if code != 0:
    LOG.write_text(f"# {datetime.now().isoformat(timespec='seconds')} exit code {code}: {' '.join(command)}\n"
                   + "".join(lines), encoding="utf-8")
    print(f"\nThe output of this failing run is kept in {LOG}")
sys.exit(code)
