# Repository-Specific Rules

## Scope of Work

KAPipe is a research repository. The primary goal is to understand the techniques to realize knowledge acquisition pipelines.

- AI agents may inspect the repository, explain their findings, and propose changes.
- For each proposed change, explain what would change and why so that a human can review it.
- Every change to the repository must be reviewed and applied by a human.
- Never create or edit files unless explicitly instructed by the user.
- Files may change dynamically. Always check the latest contents of relevant files before answering, suggesting changes, or writing code.

## Directory Structure

- `kapipe/` is a general-purpose library.
- `experiments/*/` contains experimental code, configurations, data, and outputs.

## Python Environments

- Use pyenv and pyenv-virtualenv for Python environments.
- Use an independent virtual environment for each experiment.
- Run `pyenv local <environment_name>` in each experiment directory to create a `.python-version` file.
- Before running commands, move to the relevant experiment directory and verify that the corresponding Python environment is selected.

## Editable Installation

- To run an experiment against your local KAPipe checkout, install KAPipe in editable mode from the experiment's virtual environment. With an editable installation, changes to `kapipe/` are immediately reflected in each experiment without reinstallation.

```bash
cd experiments/<experiment_name>
pyenv local <your-python-environment-name>
python -m pip install -e ../..
```

## Dependency Management

- Manage dependencies directly used by the KAPipe library (`kapipe/`) in the root `pyproject.toml`.
- Keep the dependencies in the root `requirements.txt` and `pyproject.toml` consistent.
- Do not include experiment-specific dependencies in the library dependencies.
- Manage experiment-specific dependencies in the corresponding experiment directory.
- `kapipe.egg-info/` is generated and must not be edited.

## Running Experiments

- Run each experiment from its corresponding `experiments/*/` directory.
- Do not run experiment scripts from the repository root.
- Save experiment outputs according to the existing conventions of each experiment.

## Coding Style

- Prioritize consistency in coding style across the repository. Follow the conventions of existing code that serves a similar purpose, including how processing steps are written and organized, the level of abstraction, and how comments are written.
- Prefer straightforward, explicit code.
- Add type hints.
- Add clear, detailed, and sufficient comments in English.
