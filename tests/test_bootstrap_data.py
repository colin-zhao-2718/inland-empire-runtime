import subprocess
import sys
from pathlib import Path


def test_bootstrap_data_help_runs_from_repo_root():
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "bootstrap_data.py"

    result = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Reset and bootstrap Inland Empire runtime data stores." in result.stdout
