"""Counts the tokens that each part of a run uses."""

import threading
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

import dspy
from dspy.utils.callback import BaseCallback

from chatbot_opt.chatbot import OnePlatformChatbot
from chatbot_opt.csv_files import add_rows, run_settings
from chatbot_opt.scoring import judge
from chatbot_opt.timing import Timer

TOKENS_FILE = Path("output/tokens/tokens.csv")
DETAILS_FILE = Path("output/tokens/token_details.csv")
CHARACTERS_PER_TOKEN = 4
WARN_FROM = 0.9


@dataclass
class Usage:
    requests: int = 0
    input: int = 0
    output: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.requests + other.requests, self.input + other.input, self.output + other.output)


class TokenCounter(BaseCallback):
    """Set as usage_tracker and callback in dspy.configure, so that DSPy calls it for every request."""

    def __init__(self, timer: Timer, args: Namespace):
        self.timer = timer
        self.input_price = args.input_price
        self.output_price = args.output_price
        self.usage: dict[tuple[str, str, str], Usage] = {}
        self.largest_request = 0
        self.context_limit: int | None = None
        self.trials_started = False
        self.lock = threading.Lock()

    def __deepcopy__(self, memo):
        # DSPy copies the usage tracker for every thread, and the tokens counted by a copy would be lost
        return self

    # Called by DSPy

    def on_evaluate_start(self, call_id, instance, inputs):
        if self.timer.current == "optimization":
            self.trials_started = True

    def on_lm_start(self, call_id, instance, inputs):
        # Ollama shortens a prompt that is too long and only reports the rest, so its full size is estimated here
        texts = [message["content"] for message in inputs["messages"] or []]
        self.update_largest_request(sum(len(str(text)) for text in texts) // CHARACTERS_PER_TOKEN)

    def add_usage(self, model: str, usage: dict):
        if not usage:
            return
        used_by = find_user()
        key = (self.timer.current, self.find_step(used_by), used_by)
        new = Usage(1, usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0)
        with self.lock:
            # A new dict, because after Ctrl+C the summary may still be reading the old one
            self.usage = {**self.usage, key: self.usage.get(key, Usage()) + new}
        self.update_largest_request(new.input + new.output)

    # Used for counting

    def find_step(self, used_by: str) -> str:
        if self.timer.current != "optimization":
            return ""
        if used_by == "optimizer":
            return "instructions"
        return "trials" if self.trials_started else "examples"

    def update_largest_request(self, tokens: int):
        with self.lock:
            self.largest_request = max(self.largest_request, tokens)

    # Results

    def phases(self) -> dict[str, tuple[Usage, float]]:
        """The usage and seconds of each phase and in total. The setup is left out, it does not use the chat model."""
        seconds = {phase: value for phase, value in self.timer.seconds.items() if phase != "setup"}
        phases = {
            phase: (sum((usage for key, usage in self.usage.items() if key[0] == phase), Usage()), seconds[phase])
            for phase in seconds
        }
        phases["total"] = (sum(self.usage.values(), Usage()), sum(seconds.values()))
        return phases

    def cost(self, usage: Usage) -> float:
        return (usage.input * self.input_price + usage.output * self.output_price) / 1_000_000

    def print_summary(self):
        if not self.usage:
            return
        print(f"\n{'Tokens':<28}{'Requests':>10}{'Input':>12}{'Output':>12}{'Output/s':>10}{'Cost':>10}")
        for phase, (usage, seconds) in self.phases().items():
            self.print_line("  " + phase.replace("_", " ").capitalize(), usage, f"{usage.output / seconds:.1f}")
            for (key_phase, step, used_by), part in self.usage.items():
                if key_phase == phase and used_by != "warm_up":
                    self.print_line("    " + f"{step} {used_by}".strip().capitalize(), part)

        print(f"\nThe cost is an estimate for a paid model: ${self.input_price:g} per million input tokens and ${self.output_price:g} per million output tokens.")
        self.print_largest_request()

    def print_line(self, label: str, usage: Usage, per_second: str = ""):
        cost = f"${self.cost(usage):.4f}"
        print(f"{label:<28}{usage.requests:>10,}{usage.input:>12,}{usage.output:>12,}{per_second:>10}{cost:>10}")

    def print_largest_request(self):
        if not self.context_limit:
            print(f"Largest request: about {self.largest_request:,} tokens. Ollama did not say what the limit is.")
            return
        share = self.largest_request / self.context_limit
        print(f"Largest request: about {self.largest_request:,} tokens, {share:.0%} of the limit of {self.context_limit:,}.")
        if share >= WARN_FROM:
            print("WARNING: That is close to or above the limit. Ollama silently leaves out examples that do not fit, which can lower the score. You can raise the context length in Ollama's settings.")

    def save(self, run_name: str, args: Namespace):
        row = run_settings(run_name, args)
        for phase, (usage, seconds) in self.phases().items():
            row[f"{phase}_requests"] = usage.requests
            row[f"{phase}_in"] = usage.input
            row[f"{phase}_out"] = usage.output
            row[f"{phase}_out_per_s"] = round(usage.output / seconds, 1)
        row["cost_usd"] = round(self.cost(sum(self.usage.values(), Usage())), 4)
        row["largest_request"] = self.largest_request
        row["context_limit"] = self.context_limit
        add_rows(TOKENS_FILE, [row])

        add_rows(DETAILS_FILE, [
            {
                "run": run_name,
                "phase": phase,
                "step": step,
                "used_by": used_by,
                "requests": usage.requests,
                "input": usage.input,
                "output": usage.output,
                "cost_usd": round(self.cost(usage), 4)
            }
            for (phase, step, used_by), usage in self.usage.items()
        ])


def find_user() -> str:
    """Finds out what sent the current request, from the DSPy modules that are running."""
    modules = dspy.settings.caller_modules or []
    if not modules:
        return "warm_up"
    if any(isinstance(module, OnePlatformChatbot) for module in modules):
        return "chatbot"
    if any(module is judge for module in modules):
        return "judge"
    return "optimizer"
