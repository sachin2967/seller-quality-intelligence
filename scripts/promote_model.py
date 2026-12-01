"""List the temporal registry or deploy a candidate that passed the gate."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_v2 import REGISTRY_PATH, SERVING_PATH
from src.modeling.registry import ModelRegistry, promote_artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--list", action="store_true")
    command.add_argument("--version", type=int)
    args = parser.parse_args()
    registry = ModelRegistry(REGISTRY_PATH)
    if args.list:
        for model in registry.load()["models"]:
            gate = model.get("validation_gate", {}).get("promote")
            print(f"v{model['version']} {model['stage']} gate={gate} {model['name']}")
        return
    try:
        entry = registry.get(args.version)
        if entry["stage"] == "champion":
            print(f"v{args.version} is already champion.")
            return
        archived = promote_artifact(
            registry, args.version, ROOT / entry["artifact_path"], SERVING_PATH
        )
    except (KeyError, OSError, ValueError) as exc:
        sys.exit(str(exc))
    print(f"Promoted v{args.version} to {SERVING_PATH.relative_to(ROOT).as_posix()}.")
    if archived:
        print(f"Previous champion archived at {archived.relative_to(ROOT).as_posix()}.")


if __name__ == "__main__":
    main()
