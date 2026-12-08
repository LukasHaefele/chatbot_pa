"""Connects to the embedding and chat models in Ollama."""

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
