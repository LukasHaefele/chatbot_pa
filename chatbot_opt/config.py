"""Command-line options, with their defaults from vars.json."""

import json
from argparse import ArgumentParser, Namespace

from chatbot_opt.dataset import list_datasets


def parse_args(argparser: ArgumentParser, vars: dict):
    for name, var in vars.items():
        argparser.add_argument(
            *([var["short_argument"]] if "short_argument" in var else []),
            var["argument"],
            type=var_type(var["type"]) if var["default"] is not None else str,
            default=var["default"],
            help=var["description"],
            choices=var.get("choices")
        )


def read_options() -> Namespace:
    with open("vars.json", "r", encoding="utf-8") as f:
        vars = json.load(f)
    argparser = ArgumentParser(description="One Platform Chatbot")
    parse_args(argparser, vars)
    return argparser.parse_args()

def var_type(type_str: str):
    """Returns the Python type corresponding to the string representation."""
    if type_str == "str":
        return str
    elif type_str == "int":
        return int
    elif type_str == "float":
        return float
    elif type_str == "bool":
        return bool
    else:
        raise ValueError(f"Unsupported type: {type_str}")