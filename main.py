import sys
from chatbot_opt.config import read_options
from chatbot_opt.dataset import DatasetError
from chatbot_opt.runner import run
from chatbot_opt.timing import Timer

if __name__ == "__main__":
    timer = Timer()
    try:
        run(read_options(), timer)
    except DatasetError as error:
        sys.exit(str(error))
    finally:
        # also after a crash or Ctrl+C
        timer.print_summary()
