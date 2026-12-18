# Question Answering (`kapipe.qa`)

**Question Answering (QA)** answers a question with or without context.

This component takes a question and optional context texts, and returns the question with a generated answer.

## Input

A question is represented as a dictionary with the following fields.

| Field | Type | Description |
|---|---|---|
| `question_key` | `str` | Unique question identifier |
| `question` | `str` | Natural language question |

```json
{
    "question_key": "question#001",
    "question": "Which metastatic breast cancer treatments were linked to an adverse event also reported in dogs treated with lomustine?"
}
```

Contexts are optional.

Pass contexts as a list of strings (`list[str]`) using the `context_texts` argument. To answer without context, omit `context_texts` or pass `None` or an empty list.

```json
[
    "CCNU (lomustine) toxicity in dogs: a retrospective study (2002-07). : OBJECTIVE: To describe the incidence of haematological, renal, hepatic and gastrointestinal toxicities in tumour-bearing dogs ...",
    "Reduced cardiotoxicity and preserved antitumor efficacy of liposome-encapsulated doxorubicin and cyclophosphamide compared with ... : PURPOSE: To determine whether Myocet (liposome-encapsulated doxorubicin; The Liposome Company, Elan Corporation, Princeton, ..."
]
```

## Output

The output is a dictionary that preserves the input question fields and adds answer-related fields.

| Field | Type | Description |
|---|---|---|
| `output_answer` | `str` | Generated answer |
| `rationale` | `str` | Generated rationale, if parsed |
| `helpfulness_score` | `float` | Parsed helpfulness score, if available |

```json
{
    "question_key": "question#001",
    "question": "Which metastatic breast cancer treatments were linked to an adverse event also reported in dogs treated with lomustine?",
    "output_answer": "Conventional doxorubicin and cyclophosphamide (AC) treatment for metastatic breast cancer was linked to neutropenia, ...",
    "rationale": "The context passages describe various treatments and their associated adverse events. In passage [1], dogs treated with ...",
    "helpfulness_score": 0.95
}
```

## Supported Methods

| Method | Description |
|---|---|
| LLM-based QA | Answers questions using a proprietary or open-source LLM |

## Usage

### LLM-based QA with Contexts:

```python
from kapipe.qa import LLMQA

# Instantiate your LLM wrapper
# OpenAI LLM
from kapipe.llms import OpenAILLM
model = OpenAILLM(
    model_name="gpt-5.4-nano",
    max_new_tokens=8192,
)
# HuggingFace LLM
from kapipe.llms import HuggingFaceLLM
model = HuggingFaceLLM(
    model_name = "meta-llama/Meta-Llama-3.1-70B-Instruct",
    max_new_tokens=1024,
    quantization_bits=4,
)

# Instantiate the LLM-based QA component
answerer = LLMQA(
    model=model,
    prompt_template_name_or_path="qa_04_with_context",
    n_contexts=10,
)

# Answer a question with context texts
result_answer = answerer.answer(
    question=question,
    context_texts=context_texts,
)
```

### LLM-based QA without Contexts:

```python
from kapipe.qa import LLMQA

# Instantiate your LLM wrapper
model = ...

# Instantiate the LLM-based QA component
answerer = LLMQA(
    model=model,
    prompt_template_name_or_path="qa_04_without_context",
)

# Answer a question without context
result_answer = answerer.answer(
    question=question,
    context_texts=None,
)
```

## OpenAI Batch API

`LLMQA` supports the OpenAI Batch API when its model is an `OpenAILLM` instance.

```python
# Submit all question-answering prompts to one or more OpenAI batches
batch_ids = answerer.submit_batch(
    questions=questions,
    context_texts_list=context_texts_list,
)

# Fetch and process the results after all OpenAI batches are complete
result_answers = answerer.fetch_and_process_batch(
    questions=questions,
    context_texts_list=context_texts_list,
    batch_ids=batch_ids,
)
```

`submit_batch()` automatically splits requests into batches containing at most 50,000 requests and 200 MB of JSONL input. It returns the batch IDs in submission order, and `fetch_and_process_batch()` merges their responses in the original question order.

`context_texts_list` is optional. When provided, it must contain one entry per question, in the order of `questions`. Each entry is a list of strings or `None`. Omit `context_texts_list` to answer all questions without context.

Pass the same `questions` and `context_texts_list` in the same order to both methods. Keep the model settings, prompt template, and `n_contexts` unchanged between submission and fetching. `fetch_and_process_batch()` raises a `RuntimeError` if any OpenAI batch is incomplete or contains failed requests.

## Context Usage

`LLMQA` inserts the context texts into `{contexts_prompt}` when the prompt template includes that placeholder.

The `n_contexts` argument controls how many texts are used from the start of `context_texts`. If `n_contexts` is `-1`, all texts are used.

## Custom Prompt Templates

`prompt_template_name_or_path` accepts either the name of a built-in prompt template ([`kapipe/qa/prompt_templates/*.txt`](../../kapipe/qa/prompt_templates)) or a path to a user-defined prompt template.

A custom prompt template for `LLMQA` supports the following placeholders.

| Placeholder | Required | Description |
|---|---|---|
| `{contexts_prompt}` | No | Context block provided for the question |
| `{test_case_prompt}` | Yes | Current question and its candidate answer options (if available) |

`{contexts_prompt}` is used by templates that answer questions with contexts. It can be omitted from templates that answer questions without contexts.

The component validates that `{test_case_prompt}` is present.

## Example

See [experiments/qa](../../experiments/qa) for runnable examples.
