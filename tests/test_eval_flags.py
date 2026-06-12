import os
import subprocess
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_evaluate_help_lists_sparse_flags():
    env = dict(os.environ)
    out = subprocess.run(
        [sys.executable, "evaluate.py", "--help"],
        capture_output=True, text=True, env=env, cwd=_REPO_ROOT,
    )
    assert out.returncode == 0, out.stderr
    assert "--sparse" in out.stdout
    assert "--keep-ratio" in out.stdout
    assert "--tau" in out.stdout
    assert "--mlp-sparse" in out.stdout
    assert "--mlp-keep-ratio" in out.stdout
