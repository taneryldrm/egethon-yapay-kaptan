import argparse
import json
from .engine import frames

parser = argparse.ArgumentParser(description="MLP simulator, one JSON object per line")
parser.add_argument("scenario")
parser.add_argument("--model", choices=["v1", "v2"], default="v2")
args = parser.parse_args()
for frame in frames(args.scenario, args.model):
    print(json.dumps(frame, allow_nan=False, separators=(",", ":")), flush=True)
