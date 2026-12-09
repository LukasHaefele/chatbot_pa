import json
import time
from argparse import Namespace
from urllib.request import Request, urlopen

import dspy

UNLOAD_TIMEOUT = 30


def create_embedder(args: Namespace) -> dspy.Embedder:
    return dspy.Embedder(
        f"ollama/{args.embedder}",
        api_base=args.api_base,
        api_key=args.api_key
    )


def create_lm(args: Namespace) -> dspy.LM:
    return dspy.LM(
        f"ollama_chat/{args.model}",
        api_base=f"{args.api_base}/{args.api_version}",
        api_key=args.api_key,
        cache=args.use_cache,
        # For reproducible answers. The seed is needed because MIPROv2 always writes its instructions with temperature 1
        temperature=0,
        seed=42
    )


def unload(args: Namespace):
    """Makes Ollama start the model freshly, because leftovers of earlier requests can slightly change its answers."""
    body = json.dumps({"model": args.model, "keep_alive": 0}).encode()
    try:
        urlopen(Request(f"{args.api_base}/api/generate", body, {"Content-Type": "application/json"}), timeout=10).close()
        # Ollama replies immediately and unloads the model in the background
        deadline = time.monotonic() + UNLOAD_TIMEOUT
        while find_loaded_model(args):
            if time.monotonic() > deadline:
                raise TimeoutError
            time.sleep(0.2)
    except (OSError, ValueError, KeyError):
        print("WARNING: Ollama did not unload the model, so the scores of this run may not be exactly reproducible.")


def warm_up(lm: dspy.LM):
    """Makes Ollama load the model, so that the first phase does not have to wait for it."""
    lm("Reply with OK.", cache=False)


def read_context_limit(args: Namespace) -> int | None:
    """Asks Ollama how many tokens fit into one request to the loaded model."""
    try:
        model = find_loaded_model(args)
    except (OSError, ValueError, KeyError):
        return None
    return model.get("context_length") if model else None


def find_loaded_model(args: Namespace) -> dict | None:
    """Asks Ollama for the details of the model, or None if it is not loaded."""
    with urlopen(f"{args.api_base}/api/ps", timeout=10) as response:
        loaded_models = json.load(response)["models"]
    return next((model for model in loaded_models if model["name"] == args.model), None)
