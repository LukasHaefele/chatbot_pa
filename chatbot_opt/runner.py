"""Runs the phases in order."""

from argparse import Namespace
from datetime import datetime

import dspy

from chatbot_opt.chatbot import OnePlatformChatbot
from chatbot_opt.dataset import load_dataset
from chatbot_opt.models import create_embedder, create_lm, read_context_limit, unload, warm_up
from chatbot_opt.phases import evaluate, optimize
from chatbot_opt.timing import Timer
from chatbot_opt.tokens import TokenCounter


def run(args: Namespace, timer: Timer, tokens: TokenCounter):
    data = load_dataset(args.dataset)
    print(f"Dataset: {args.dataset} ({len(data.corpus)} documents, {len(data.train)} train, {len(data.dev)} dev and {len(data.test)} test cases)")

    with timer.phase("setup"):
        embedder = create_embedder(args)
        lm = create_lm(args)
        dspy.configure(lm=lm, usage_tracker=tokens, callbacks=[tokens])
        chatbot = OnePlatformChatbot(embedder=embedder, corpus=data.corpus)

    name_prefix = args.name_prefix + "_" if args.name_prefix else ""
    dtstring = datetime.now().strftime("%y-%m-%d_%H-%M")

    with timer.phase("warm_up"):
        unload(args)
        warm_up(lm)
        tokens.context_limit = read_context_limit(args)

    baseline_file = f"output/evaluator/baseline/{name_prefix}{dtstring}.json" if args.save_baseline else None
    with timer.phase("baseline"):
        before = evaluate(chatbot, data.test, baseline_file)

    with timer.phase("optimization"):
        optimized_chatbot = optimize(chatbot, data.train, data.dev, args.auto)

    # Gives the test the same conditions as the baseline, otherwise even an unchanged chatbot can get a different score
    with timer.phase("warm_up"):
        unload(args)
        warm_up(lm)

    with timer.phase("test"):
        after = evaluate(optimized_chatbot, data.test, f"output/evaluator/test/{name_prefix}{dtstring}.json")
    optimized_chatbot.save(f"output/configs/optimized_chatbot_{args.auto}_{name_prefix}{dtstring}.json")

    run_name = f"{name_prefix}{dtstring}"
    timer.save(run_name, args, before.score, after.score)
    tokens.save(run_name, args)
