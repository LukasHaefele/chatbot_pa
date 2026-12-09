"""Command-line options, with their defaults from vars.json."""

import json
from argparse import ArgumentParser, Namespace

from chatbot_opt.dataset import list_datasets


def parse_args(argparser: ArgumentParser, vars: dict):
    argparser.add_argument(
        "-d",
        "--dataset",
        type=lambda name: name.removesuffix(".json"),
        default=vars["dataset"]["default"],
        help=vars["dataset"]["description"],
        choices=list_datasets() or None
    )
    argparser.add_argument(
        "-m",
        "--model",
        type=str,
        default=vars["model"]["default"],
        help=vars["model"]["description"],
        choices=vars["model"]["choices"]
    )
    argparser.add_argument(
        "-e",
        "--embedder",
        type=str,
        default=vars["embedder"]["default"],
        help=vars["embedder"]["description"],
        choices=vars["embedder"]["choices"]
    )
    argparser.add_argument(
        "-a",
        "--auto",
        type=str,
        default=vars["auto"]["default"],
        choices=vars["auto"]["choices"],
        help=vars["auto"]["description"]
    )
    argparser.add_argument(
        "--api_base",
        type=str,
        default=vars["api_base"]["default"],
        help=vars["api_base"]["description"]
    )
    argparser.add_argument(
        "--api_key",
        type=str,
        default=vars["api_key"]["default"],
        help=vars["api_key"]["description"]
    )
    argparser.add_argument(
        "--api_version",
        type=str,
        default=vars["api_version"]["default"],
        help=vars["api_version"]["description"]
    )
    argparser.add_argument(
        "--name_prefix",
        type=str,
        default=vars["name_prefix"]["default"],
        help=vars["name_prefix"]["description"]
    )
    argparser.add_argument(
        "-c",
        "--use_cache",
        action="store_true",
        help=vars["use_cache"]["description"],
        default=vars["use_cache"]["default"]
    )
    argparser.add_argument(
        "--save_baseline",
        action="store_true",
        help=vars["save_baseline"]["description"],
        default=vars["save_baseline"]["default"]
    )
    argparser.add_argument(
        "--input_price",
        type=float,
        default=vars["input_price"]["default"],
        help=vars["input_price"]["description"]
    )
    argparser.add_argument(
        "--output_price",
        type=float,
        default=vars["output_price"]["default"],
        help=vars["output_price"]["description"]
    )


def read_options() -> Namespace:
    with open("vars.json", "r", encoding="utf-8") as f:
        vars = json.load(f)
    argparser = ArgumentParser(description="One Platform Chatbot")
    parse_args(argparser, vars)
    return argparser.parse_args()
