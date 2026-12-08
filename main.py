import sys
import time
from chatbot_opt.config import read_options
from chatbot_opt.dataset import DatasetError
from chatbot_opt.runner import run

if __name__ == "__main__":
    # runtime efficiency check
    start_time = time.time()
    try:
        run(read_options())
    except DatasetError as error:
        sys.exit(str(error))
    end_time = time.time()
    print(f"Total runtime: {end_time - start_time:.2f} seconds")
