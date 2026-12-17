from abc import ABC, abstractmethod

from .response import ModelResponse


class ModelRunner(ABC):
    """Interface for models that can execute an AI task."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Return the model identifier."""
        raise NotImplementedError
    
    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate a response for the given prompt."""
        raise NotImplementedError

    def generate_with_usage(self, prompt: str) -> ModelResponse:
        """Generate a response and return any usage data the adapter exposes.

        Existing adapters only need to implement ``generate``. Provider
        adapters can override this method to return token counts and a
        configured usage-based cost estimate.
        """
        return ModelResponse(text=self.generate(prompt))
