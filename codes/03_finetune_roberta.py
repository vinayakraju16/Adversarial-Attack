"""Kept for backward compatibility: same as `python train.py --arch roberta`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from advattack.train import main  # noqa: E402

if __name__ == "__main__":
    main(["--arch", "roberta", *sys.argv[1:]])
