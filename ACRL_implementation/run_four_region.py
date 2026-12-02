"""Launch directly from a checkout without requiring an editable installation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from acrl.experiments.four_region import run

if __name__ == "__main__":
    run()
