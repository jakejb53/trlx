"""Score one text with the fluency reward, exactly as training computes it.

Usage: scripts/score_prose.py --model MODEL --prompt-file FILE.prompt --dtype DTYPE < text.txt

All of stdin, unchanged, is the completion text. stdout receives the reward
(0 when the model answers Yes, -1 when No), or `null` for a blank text, which training leaves
unscored. Progress and errors go to stderr; failures exit nonzero.
"""

import argparse
import pathlib
import sys

# Run from a checkout: the repo root holds the trlx and dataset packages.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from trlx import TrlxError, rewards  # noqa: E402


# Parses the reward's own arguments; batch size is fixed at 1 because stdin is one text.
def main():
    parser = argparse.ArgumentParser(description="Score stdin as one completion with the fluency reward.")
    parser.add_argument("--model", required=True, help="Chat model path or HF id, as --reward-fluency MODEL.")
    parser.add_argument("--prompt-file", required=True,
                        help="Operator .prompt file with one {text} placeholder, as --reward-fluency-prompt-file.")
    parser.add_argument("--dtype", required=True, help="Torch dtype name, as --reward-fluency-dtype.")
    options = parser.parse_args()
    text = sys.stdin.read()
    try:
        score = rewards.fluency("score_prose", {"model": options.model, "prompt_file": options.prompt_file,
                                                "dtype": options.dtype, "batch_size": 1})([text])[0]
    except TrlxError as error:
        # The reward's errors already lead with the "score_prose" label.
        print(error, file=sys.stderr)
        return 1
    print("null" if score is None else f"{score:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
