import importlib
from typing import Any


__all__ = [
    "AnswerItem",
    "CandEntKeyInfo",
    "CandidateEntitiesForDocument",
    "CommunityRecord",
    "Document",
    "Entity",
    "EntityPage",
    "EntityPassage",
    "Mention",
    "Passage",
    "PassagesForOneExample",
    "Question",
    "QuestionWithAnswer",
    "Triple",
]


_NAME_TO_MODULE = {
    "AnswerItem": "datatypes",
    "CandEntKeyInfo": "datatypes",
    "CandidateEntitiesForDocument": "datatypes",
    "CommunityRecord": "datatypes",
    "Document": "datatypes",
    "Entity": "datatypes",
    "EntityPage": "datatypes",
    "EntityPassage": "datatypes",
    "Mention": "datatypes",
    "Passage": "datatypes",
    "PassagesForOneExample": "datatypes",
    "Question": "datatypes",
    "QuestionWithAnswer": "datatypes",
    "Triple": "datatypes",
}


def __getattr__(name: str) -> Any:
    """Function to lazily import public objects."""

    # Validate that the requested name is part of the public API
    if name not in __all__:
        raise AttributeError(
            f"module '{__name__}' has no attribute '{name}'"
        )

    # Import the module that defines the requested public object
    module = importlib.import_module(f".{_NAME_TO_MODULE[name]}", __name__)

    # Read the requested public object from the imported module
    value = getattr(module, name)

    # Cache the object to avoid importing the module again for the same name
    globals()[name] = value

    return value