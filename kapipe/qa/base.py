from __future__ import annotations

from abc import ABC, abstractmethod

from ..datatypes import Question, QuestionWithAnswer


class BaseQA(ABC):
    """Base class for Question Answering (QA) components."""

    @abstractmethod
    def answer(
        self,
        question: Question,
        context_texts: list[str] | None = None
    ) -> QuestionWithAnswer:
        """Answer a single question."""