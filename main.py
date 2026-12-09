import sys
from chatbot_opt.config import read_options
from chatbot_opt.dataset import DatasetError
from chatbot_opt.runner import run
from chatbot_opt.timing import Timer
from chatbot_opt.tokens import TokenCounter

if __name__ == "__main__":
    args = read_options()
    timer = Timer()
    tokens = TokenCounter(timer, args)
    try:
        run(args, timer, tokens)
    except DatasetError as error:
        sys.exit(str(error))
    finally:
        # also after a crash or Ctrl+C
        timer.print_summary()
        tokens.print_summary()
