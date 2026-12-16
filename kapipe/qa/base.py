from __future__ import annotations

from abc import ABC, abstractmethod

from ..datatypes import PassagesForOneExample, Question


class BaseQA(ABC):
    """Base class for Question Answering (QA) components."""

    @abstractmethod
    def answer(
        self,
        question: Question,
        passages_for_question: PassagesForOneExample | None = None
    ) -> Question:
        """Answer a single question."""