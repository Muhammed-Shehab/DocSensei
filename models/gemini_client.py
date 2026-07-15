"""
models/gemini_client.py
=========================
Thin, well-typed wrapper around the Google Gemini chat model, used for
answer generation in the RAG pipeline. Wraps LangChain's
`ChatGoogleGenerativeAI` so the rest of the codebase never touches the
underlying SDK directly, which keeps error handling and configuration
centralized.
"""

from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class GeminiClientError(RuntimeError):
    """Raised when the Gemini chat model cannot be reached or fails."""


class GeminiChatClient:
    """Wraps the Gemini chat model with retry-friendly, typed methods."""

    def __init__(self, model_name: str | None = None, temperature: float = 0.1) -> None:
        if not settings.google_api_key:
            raise GeminiClientError(
                "GOOGLE_API_KEY is not set. Add it to your .env file before making requests."
            )

        self.model_name = model_name or settings.gemini_chat_model
        try:
            self._llm = ChatGoogleGenerativeAI(
                model=self.model_name,
                google_api_key=settings.google_api_key,
                temperature=temperature,
                max_output_tokens=1024,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to initialize Gemini chat model '%s'", self.model_name)
            raise GeminiClientError(f"Could not initialize Gemini model: {exc}") from exc

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a response given a system and user prompt.

        Args:
            system_prompt: Instructions that constrain the model's behavior.
            user_prompt: The actual question/context payload.

        Returns:
            The generated text response.

        Raises:
            GeminiClientError: if the API call fails for any reason.
        """
        messages = [
            ("system", system_prompt),
            ("human", user_prompt),
        ]
        try:
            response = self._llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001 - network/API errors vary widely
            logger.exception("Gemini generation failed")
            raise GeminiClientError(
                "Failed to get a response from Gemini. Check your API key, quota, and network "
                f"connection. Original error: {exc}"
            ) from exc

        text = getattr(response, "content", "") or ""
        if not text.strip():
            raise GeminiClientError("Gemini returned an empty response.")
        return text.strip()
