from argparse import Namespace

import dspy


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
        cache=args.use_cache
    )


def warm_up(lm: dspy.LM):
    """Makes Ollama load the model, so that the first phase does not have to wait for it."""
    lm("Reply with OK.", cache=False)
