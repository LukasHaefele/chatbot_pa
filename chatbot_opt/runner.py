"""Runs the phases in order."""

from argparse import Namespace
from datetime import datetime

import dspy

from chatbot_opt.chatbot import OnePlatformChatbot
from chatbot_opt.dataset import load_dataset
from chatbot_opt.models import create_embedder, create_lm
from chatbot_opt.phases import evaluate, optimize


def run(args: Namespace):
    data = load_dataset(args.dataset)
    print(f"Dataset: {args.dataset} ({len(data.corpus)} documents, {len(data.train)} train, {len(data.dev)} dev and {len(data.test)} test cases)")

    embedder = create_embedder(args)
    dspy.configure(lm=create_lm(args))
    chatbot = OnePlatformChatbot(embedder=embedder, corpus=data.corpus)

    name_prefix = args.name_prefix + "_" if args.name_prefix else ""
    dtstring = datetime.now().strftime("%y-%m-%d_%H-%M")

    baseline_file = f"output/evaluator/baseline/{name_prefix}{dtstring}.json" if args.save_baseline else None
    evaluate(chatbot, data.test, baseline_file)

    optimized_chatbot = optimize(chatbot, data.train, data.dev, args.auto)

    evaluate(optimized_chatbot, data.test, f"output/evaluator/test/{name_prefix}{dtstring}.json")
    optimized_chatbot.save(f"output/configs/optimized_chatbot_{args.auto}_{name_prefix}{dtstring}.json")
