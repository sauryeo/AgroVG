from __future__ import annotations

import base64
import json
import os
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


class BAIClaudeClient:
    """B.AI Claude-compatible Messages API client for AgroVG grounding eval."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        prompt: str | None = None,
        model: str = "claude-sonnet-4.6",
        temperature: float = 0.0,
        max_tokens: int = 256,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.prompt = prompt
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_attempts = int(os.environ.get("AGROVG_BAI_MAX_ATTEMPTS", "5"))
        self.retry_sleep = float(os.environ.get("AGROVG_BAI_RETRY_SLEEP", "30"))
        self.contents: list[dict[str, Any]] = []
        self.clear_contents()

    def clear_contents(self) -> None:
        self.contents = []

    def change_prompt(self, new_prompt: str) -> None:
        self.prompt = new_prompt
        self.clear_contents()

    def add_message(self, message: str) -> None:
        self.contents.append({"type": "text", "text": message})

    def add_image(self, image_path: str) -> None:
        image_base64, media_type = self._encode_image(image_path)
        self.contents.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": image_base64,
                },
            }
        )

    def get_response(self) -> str:
        if not self.contents:
            raise ValueError("Message contents are empty. Add image/text before calling get_response().")

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": self.contents}],
            "stream": False,
            "temperature": self.temperature,
        }
        if self.prompt:
            payload["system"] = self.prompt

        last_error = ""
        for attempt in range(1, self.max_attempts + 1):
            try:
                data = self._post_json("/v1/messages", payload)
                return self._extract_text(data)
            except urllib.error.HTTPError as exc:
                error_body = exc.read().decode("utf-8", errors="replace")
                last_error = f"HTTP {exc.code}: {error_body}"
                if exc.code not in {429, 500, 502, 503} or attempt == self.max_attempts:
                    raise RuntimeError(f"B.AI Claude request failed: {last_error}") from exc
                print(f"B.AI Claude transient error ({last_error}). Retrying in {self.retry_sleep:g} seconds...")
                time.sleep(self.retry_sleep)
            except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
                last_error = str(exc)
                if attempt == self.max_attempts:
                    raise RuntimeError(f"B.AI Claude request failed: {last_error}") from exc
                print(f"B.AI Claude connection error ({last_error}). Retrying in {self.retry_sleep:g} seconds...")
                time.sleep(self.retry_sleep)

        raise RuntimeError(f"B.AI Claude request failed: {last_error}")

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "x-api-key": self.api_key,
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            raw = response.read().decode("utf-8")
        return json.loads(raw)

    def _extract_text(self, data: dict[str, Any]) -> str:
        content = data.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts = [
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            return "".join(text_parts).strip()

        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            message = choices[0].get("message", {})
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"]

        raise RuntimeError(f"Unexpected B.AI Claude response format: {data}")

    def _encode_image(self, image_path: str) -> tuple[str, str]:
        from PIL import Image
        import io

        path = Path(image_path)
        media_types = {
            "JPEG": "image/jpeg",
            "PNG": "image/png",
            "WEBP": "image/webp",
            "GIF": "image/gif",
        }

        max_size = int(os.environ.get("AGROVG_BAI_MAX_IMAGE_SIZE", "2048"))
        max_base64_bytes = int(os.environ.get("AGROVG_BAI_MAX_IMAGE_BASE64_BYTES", str(5 * 1024 * 1024)))
        target_base64_bytes = int(max_base64_bytes * 0.95)

        original_bytes = path.read_bytes()
        with Image.open(path) as img:
            original_media_type = media_types.get(str(img.format or "").upper())
            width, height = img.size
            should_resize = max(width, height) > max_size
            original_base64 = base64.b64encode(original_bytes)
            if (
                len(original_base64) <= target_base64_bytes
                and not should_resize
                and original_media_type is not None
            ):
                return original_base64.decode("utf-8"), original_media_type

            ratio = min(1.0, max_size / width, max_size / height)
            current_size = (max(1, int(width * ratio)), max(1, int(height * ratio)))
            rgb = img.convert("RGB")

            compressed = b""
            for _ in range(12):
                resized = rgb.resize(current_size, Image.LANCZOS) if current_size != (width, height) else rgb
                for quality in [90, 85, 80, 75, 70, 65, 60, 50, 40]:
                    buffer = io.BytesIO()
                    resized.save(buffer, format="JPEG", quality=quality, optimize=True)
                    compressed = buffer.getvalue()
                    compressed_base64 = base64.b64encode(compressed)
                    if len(compressed_base64) <= target_base64_bytes:
                        print(
                            "Compress image for B.AI: "
                            f"{width}x{height}/{len(original_base64)} base64 bytes -> "
                            f"{current_size[0]}x{current_size[1]}/{len(compressed_base64)} base64 bytes"
                        )
                        return compressed_base64.decode("utf-8"), "image/jpeg"

                current_size = (
                    max(1, int(current_size[0] * 0.85)),
                    max(1, int(current_size[1] * 0.85)),
                )

            raise ValueError(
                f"Unable to compress image below B.AI limit: {path} "
                f"({len(base64.b64encode(compressed))} base64 bytes > {max_base64_bytes} bytes)"
            )
