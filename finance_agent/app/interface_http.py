"""HTTP client wrapper around the chat API."""

import httpx


class InterfaceHTTP:
    def __init__(self, api_base_url: str) -> None:
        self.api_base_url = api_base_url.rstrip("/")

    def create_interface(self) -> str:
        """Return the browser chat URL served by the FastAPI application."""
        return f"{self.api_base_url}/"

    def chat(self, message: str, thread_id: str, user_id: str = "default") -> dict:
        response = httpx.post(
            f"{self.api_base_url}/chat",
            json={
                "message": message,
                "thread_id": thread_id,
                "user_id": user_id,
            },
            timeout=120.0,
        )
        response.raise_for_status()
        return response.json()
