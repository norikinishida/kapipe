import argparse
import logging
import os
import sys

from tqdm import tqdm
import transformers

from kapipe import evaluation
from kapipe import utils
from kapipe.llms import HuggingFaceLLM, OpenAILLM
from kapipe.qa import LLMQA
from kapipe.utils import StopWatch


def main(args):
    transformers.logging.set_verbosity_error()

    sw = StopWatch()
    sw.start("main")

    ##################
    # Arguments
    ##################

    # Method
    method_name = args.method
    config_path = args.config_path
    config_name = args.config_name

    # Input Data
    input_questions_path = args.input_questions
    input_passages_path = args.input_passages

    # Output Path
    results_dir = args.results_dir
    prefix = args.prefix
    if prefix is None or prefix == "None":
        prefix = utils.get_current_time()
        args.prefix = prefix

    # Evaluation
    do_evaluation = args.do_evaluation
    gold_answers_path = args.gold

    # Batch API
    batch_mode: str | None = args.batch_mode

    ##################
    # Logging Setup
    ##################

    # Set base output path
    base_output_path = os.path.join(
        results_dir,
        "qa",
        method_name, 
        config_name,
        prefix
    )
    utils.mkdir(base_output_path)

    # Extract the base filename
    base_filename = os.path.splitext(os.path.basename(input_questions_path))[0]

    # Set logger
    if batch_mode is None:
        set_logger(
            os.path.join(base_output_path, f"{base_filename}.qa.log"),
            # overwrite=True
        )
    else:
        set_logger(
            os.path.join(base_output_path, f"{base_filename}.qa.{batch_mode}.log"),
            # overwrite=True
        )

    # Show arguments
    logging.info(utils.pretty_format_dict(vars(args)))

    ##################
    # Data
    ##################

    # Load questions
    questions = utils.read_json(input_questions_path)

    # Load passages
    if input_passages_path is not None:
        passages_for_questions = utils.read_json(input_passages_path)
    else:
        passages_for_questions = [None] * len(questions)

    ##################
    # Method Instantiation
    ##################

    # Load the experiment configuration
    config = utils.get_hocon_config(config_path=config_path, config_name=config_name)

    # Save the experiment configuration to the output path
    utils.write_json(os.path.join(base_output_path, "config.json"), config)

    # Instantiate the QA component
    if method_name == "llm_qa":
        # Instantiate the LLM wrapper
        if config["provider"] == "openai":
            model = OpenAILLM(
                model_name=config["model_name"],
                max_new_tokens=config["max_new_tokens"],
            )
        elif config["provider"] == "hf":
            model = HuggingFaceLLM(
                model_name=config["model_name"],
                max_new_tokens=config["max_new_tokens"],
                quantization_bits=config["quantization_bits"],
            )
        else:
            raise ValueError(f"Unknown LLM provider: {config['provider']}")
        logging.info("Instantiated the LLM model: %s" % repr(model))

        # Instantiate the LLM-based QA component
        answerer = LLMQA(
            model=model,
            prompt_template_name_or_path=config["prompt_template_name_or_path"],
            n_contexts=config["n_contexts"],
        )
        
    ##################
    # Method Execution
    ##################

    logging.info(
        f"Applying the QA component to {len(questions)} questions (+ context passages) "
        f"in {input_questions_path} ({input_passages_path}) ..."
    )

    # Apply the QA component to the questions
    if batch_mode is None:
        result_answers = []
        for question, passages_for_question in tqdm(
            zip(questions, passages_for_questions),
            total=len(questions)
        ):
            # Format the passages into context texts
            if passages_for_question is None:
                context_texts = None
            else:
                context_texts: list[str] = [
                    utils.create_text_from_passage(passage=p, sep=" : ")
                    for p in passages_for_question["passages"]
                ]

            # Generate an answer
            result_answer = answerer.answer(
                question=question,
                context_texts=context_texts,
            )
            result_answers.append(result_answer)

    elif batch_mode == "submit":
        # Format the passages into context texts
        context_texts_list: list[list[str] | None] = []
        for passages_for_question in passages_for_questions:
            if passages_for_question is None:
                context_texts_list.append(None)
            else:
                context_texts = [
                    utils.create_text_from_passage(passage=p, sep=" : ")
                    for p in passages_for_question["passages"]
                ]
                context_texts_list.append(context_texts)

        # Submit prompts
        batch_ids: list[str] = answerer.submit_batch(
            questions=questions,
            context_texts_list=context_texts_list,
        )
        utils.write_json(
            os.path.join(
                base_output_path,
                f"{base_filename}.batch_ids.json",
            ),
            batch_ids,
        )
        logging.info(f"Submitted batches: {batch_ids}")

    elif batch_mode == "fetch":
        # Format the passages into context texts
        context_texts_list: list[list[str] | None] = []
        for passages_for_question in passages_for_questions:
            if passages_for_question is None:
                context_texts_list.append(None)
            else:
                context_texts = [
                    utils.create_text_from_passage(passage=p, sep=" : ")
                    for p in passages_for_question["passages"]
                ]
                context_texts_list.append(context_texts)

        # Fetch and process the responses
        batch_ids: list[str] = utils.read_json(
            os.path.join(
                base_output_path,
                f"{base_filename}.batch_ids.json",
            )
        )
        result_answers = answerer.fetch_and_process_batch(
            questions=questions,
            context_texts_list=context_texts_list,
            batch_ids=batch_ids,
        )

    else:
        raise ValueError(
            f"Invalid batch_mode: {batch_mode}. "
            "Expected None, 'submit', or 'fetch'."
        )

    if batch_mode != "submit":
        # Save the QA results
        output_answers_path = os.path.join(
            base_output_path,
            f"{base_filename}.pred.json"
        )
        utils.write_json(output_answers_path, result_answers)
        logging.info(f"Saved the prediction results to {output_answers_path}")

        # Save the prompt-response pairs in plain text
        if "qa_prompt" in result_answers[0] and "qa_generated_text" in result_answers[0]:
            output_text_path = os.path.join(
                base_output_path,
                f"{base_filename}.prompt_and_response.txt"
            )
            with open(output_text_path, "w") as f:
                for result_answer in result_answers:
                    question_key = result_answer["question_key"]
                    prompt = result_answer["qa_prompt"]
                    generated_text = result_answer["qa_generated_text"]
                    f.write("-------------------------------------\n\n")
                    f.write(f"QUESTION_KEY: {question_key}\n\n")
                    f.write("PROMPT:\n")
                    f.write(prompt + "\n\n")
                    f.write("GENERATED TEXT:\n")
                    f.write(generated_text + "\n\n")
                    f.flush()

        ##################
        # Evaluation
        ##################

        if do_evaluation:
            # Validate that the gold questions path is provided
            if gold_answers_path is None:
                raise ValueError("--gold is required when --do_evaluation is set")

            # Evaluate the prediction results
            scores = evaluation.qa.accuracy(
                pred_path=output_answers_path,
                gold_path=gold_answers_path,
                exact_match=False,
            )
            scores.update(
                evaluation.qa.token_level_f1(
                    pred_path=output_answers_path,
                    gold_path=gold_answers_path
                )
            )
            scores.update(
                evaluation.qa.recall(
                    pred_path=output_answers_path,
                    gold_path=gold_answers_path,
                    exact_match=False,
                )
            )
            logging.info(utils.pretty_format_dict(scores))

            # Save the evaluation result
            output_evaluation_path = os.path.join(
                base_output_path,
                f"{base_filename}.eval.json"
            )
            utils.write_json(output_evaluation_path, scores)
            logging.info(f"Saved the evaluation results to {output_evaluation_path}")

    ##################
    # Closing
    ##################

    logging.info("Done.")
    sw.stop("main")
    logging.info("Time: %f min." % sw.get_time("main", minute=True))

    return prefix


def set_logger(filename: str, overwrite: bool = False) -> None:
    if os.path.exists(filename) and not overwrite:
        logging.info("%s already exists." % filename)
        do_remove = input("Delete the existing log file? [y/n]: ")
        if (not do_remove.lower().startswith("y")) and (not len(do_remove) == 0):
            logging.info("Done.")
            sys.exit(0)

    root_logger = logging.getLogger()
    handler = logging.FileHandler(filename, "w")
    root_logger.addHandler(handler)


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=logging.INFO
    )
    logging.getLogger("httpx").addFilter(
        lambda r: "huggingface.co" not in r.getMessage()
    )

    parser = argparse.ArgumentParser()

    # Method
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--config_name", type=str, required=True)

    # Input Data
    parser.add_argument("--input_questions", type=str, required=True)
    parser.add_argument("--input_passages", type=str, default=None)

    # Output Path
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument("--prefix", type=str, default=None)

    # Evaluation
    parser.add_argument("--do_evaluation", action="store_true")
    parser.add_argument("--gold", type=str, default=None)

    # Batch API
    parser.add_argument(
        "--batch_mode",
        type=str,
        default=None,
        choices=["submit", "fetch"],
    )

    args = parser.parse_args()

    main(args=args)


