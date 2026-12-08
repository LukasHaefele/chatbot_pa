import dspy
import json
from datetime import datetime
from argparse import ArgumentParser
from onePlatformClasses import OnePlatformChatbot, judge
import time


def parse_args(argparser: ArgumentParser, vars: dict):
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

def rag_metric(example: dspy.Example, pred: dspy.Prediction, trace=None) -> float:
    """Custom metric function. Calculates a score for the prediction based on the language used and the answerable value, both weighed as absolutes, as well as the referenced sources and the covered points. 

    Args:
        example (dspy.Example): The example variable serving as ground truth
        pred (dspy.Prediction): The llms answer to the question.
        trace (_type_, optional): The final calculated Score.

    Returns:
        float: _description_
    """
    
    answerable_score = 1.0  if bool(pred.answerable) == bool(example.answerable) else 0.0
    source_score = 0.0
    point_score = 0.0
    correct_count = 0.0
    incorrect_count = 0.0
    missing_count = 0.0
    language_score = 0.0
    
    expected_src = set(example.expected_sources)
    pred_src = set(pred.sources or [])
    correct_count = 0.0
    incorrect_count = 0.0
    for src in pred_src:
        if expected_src.__contains__(src):
            correct_count += 1.0
            expected_src.remove(src)
        else:
            incorrect_count += 1.0
    expected_src = set(example.expected_sources)
    if len(expected_src) == 0 and len(pred_src) == 0:
        source_score = 1.0
    else:
        missing_count = len(expected_src)
        source_score = correct_count / max((missing_count + incorrect_count + correct_count), 1)

    points = example.expected_answer_points
    graded = judge(
        question=example.question,
        predicted_answer=pred.answer,
        expected_points = points
    )
    point_score = min(max(int(graded.covered_points_count), 0), len(points)) / len(points)
    language_score = 1.0 if graded.detected_language == example.language else 0.0
    
    pred.answer_language = graded.detected_language
    pred.language_score = language_score
    pred.point_score = point_score
    pred.correct_count = correct_count
    pred.incorrect_count = incorrect_count
    pred.missing_count = missing_count
    pred.source_score = source_score
    pred.answerable_score = answerable_score
    return (0.3 * source_score + 0.7 * point_score) * language_score * answerable_score

def main():
    vars = json.load(open("vars.json", "r", encoding="utf-8"))
    argparser = ArgumentParser(description="One Platform Chatbot")
    parse_args(argparser, vars)
    args = argparser.parse_args()

    auto = args.auto
    model = args.model
    embedder_model = args.embedder
    api_base = args.api_base
    api_key = args.api_key
    api_version = args.api_version
    name_prefix = args.name_prefix
    use_cache = args.use_cache
    save_baseline = args.save_baseline
    with open("one-platform-chatbot-dataset.json", "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    documents = raw_data["documents"]

    splits = {"train": [], "dev": [], "test": []}
    for case in raw_data["cases"]:
        example = dspy.Example(
            id = case["id"],
            question = case["question"],
            language = case["language"],
            answerable = case["answerable"],
            expected_sources = case["expected_sources"],
            expected_answer_points = case["expected_answer_points"]
        ).with_inputs("question")

        splits[case["suggested_split"]].append(example)
        
    trainset, devset, testset = splits["train"], splits["dev"], splits["test"]

    corpus = [
        f"[{doc['id']}] {doc['title']}:\n{doc['content']}" for doc in documents
    ]

    embedder = dspy.Embedder(
        f"ollama/{embedder_model}",
        api_base=api_base,
        api_key=api_key
        )

    lm = dspy.LM(
        f"ollama_chat/{model}",
        api_base=f"{api_base}/{api_version}",
        api_key=api_key,
        cache=use_cache
        )
    dspy.configure(lm=lm)

    chatbot = OnePlatformChatbot(embedder=embedder, corpus=corpus)

    name_prefix = name_prefix + "_" if name_prefix  else "" 

    dtstring = datetime.now().strftime("%y-%m-%d_%H-%M")
    eval_string = f"output/evaluator/baseline/{name_prefix}{dtstring}.json" if save_baseline else None

    evaluator = dspy.Evaluate(devset=testset, metric=rag_metric,num_threads=4, display_progress=True, save_as_json=eval_string)
    baseline_score = evaluator(chatbot)

    optimizer = dspy.MIPROv2(metric=rag_metric, auto=auto)
    opitmized_chatbot = optimizer.compile(chatbot, trainset=trainset, valset=devset)

    test_string = f"output/evaluator/test/{name_prefix}{dtstring}.json"
    test_score = evaluator(opitmized_chatbot, devset=testset, num_threads=4, display_progress=True, save_as_json=test_string)
    opitmized_chatbot.save(f"output/configs/optimized_chatbot_{auto}_{name_prefix}{dtstring}.json")

if __name__ == "__main__":
    # runtime efficiency check
    start_time = time.time()
    main()
    end_time = time.time()
    print(f"Total runtime: {end_time - start_time:.2f} seconds")
