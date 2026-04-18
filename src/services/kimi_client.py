"""Kimi AI client using LangChain NVIDIA endpoints."""

from langchain_nvidia_ai_endpoints import ChatNVIDIA

from src.config import config

# Create Kimi client from environment variable
kimi_client = None


def get_kimi_client() -> ChatNVIDIA:
    """Get or create the Kimi AI client."""
    global kimi_client
    if kimi_client is None:
        api_key = config.NVIDIA_API_KEY
        if not api_key:
            raise ValueError(
                "NVIDIA_API_KEY environment variable must be set for Kimi AI. "
                "Get your key from https://build.nvidia.com/"
            )

        kimi_client = ChatNVIDIA(
            model=config.NVIDIA_MODEL,
            api_key=api_key,
            temperature=1,
            top_p=1,
            max_completion_tokens=16384,
        )
    return kimi_client


def stream_kimi_response(prompt: str):
    """Stream response from Kimi AI with reasoning."""
    client = get_kimi_client()

    for chunk in client.stream(
        [{"role": "user", "content": prompt}],
        chat_template_kwargs={"thinking": True}
    ):
        if chunk.additional_kwargs and "reasoning_content" in chunk.additional_kwargs:
            print(chunk.additional_kwargs["reasoning_content"], end="")

        print(chunk.content, end="")
