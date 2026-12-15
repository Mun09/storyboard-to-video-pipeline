"""Lightweight HTTP client for queuing and monitoring ComfyUI workflows (stdlib only)."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


class ComfyUIClient:
    """Minimal zero-dependency ComfyUI REST client."""

    def __init__(self, base_url: str = "http://127.0.0.1:8188", timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _req(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def is_alive(self) -> bool:
        try:
            self._req("/system_stats")
            return True
        except Exception:
            return False

    def object_info(self) -> dict[str, Any]:
        return self._req("/object_info")

    def validate_graph(self, graph: dict[str, Any]) -> list[str]:
        """Verify all class_types in graph exist on the target ComfyUI server."""
        info = self.object_info()
        missing = sorted({node["class_type"] for node in graph.values() if node["class_type"] not in info})
        return missing

    def upload_file(self, local_path: str | Path, subfolder: str = "", overwrite: bool = True) -> dict[str, Any]:
        """Upload an image or audio file to ComfyUI's input directory via multipart/form-data."""
        p = Path(local_path)
        boundary = "----S2VPipelineBoundary7MA4YWxkTrZu0gW"
        body = bytearray()
        body += f"--{boundary}\r\n".encode()
        body += f'Content-Disposition: form-data; name="image"; filename="{p.name}"\r\n'.encode()
        body += b"Content-Type: application/octet-stream\r\n\r\n"
        body += p.read_bytes()
        body += b"\r\n"
        for key, val in (("overwrite", "true" if overwrite else "false"), ("subfolder", subfolder)):
            if val:
                body += f"--{boundary}\r\n".encode()
                body += f'Content-Disposition: form-data; name="{key}"\r\n\r\n{val}\r\n'.encode()
        body += f"--{boundary}--\r\n".encode()

        req = urllib.request.Request(
            f"{self.base_url}/upload/image",
            data=bytes(body),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def queue_prompt(self, graph: dict[str, Any]) -> str:
        res = self._req("/prompt", {"prompt": graph})
        if "prompt_id" not in res:
            raise RuntimeError(f"ComfyUI rejected prompt: {res}")
        return str(res["prompt_id"])

    def wait_prompt(self, prompt_id: str, poll_sec: float = 3.0) -> dict[str, Any]:
        while True:
            hist = self._req(f"/history/{prompt_id}")
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI job {prompt_id} failed: {status.get('messages')}")
                return entry
            time.sleep(poll_sec)

    def download_output(self, filename: str, subfolder: str, dst: str | Path, file_type: str = "output") -> Path:
        qs = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": file_type})
        out = Path(dst)
        out.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{self.base_url}/view?{qs}", timeout=120.0) as resp:
            out.write_bytes(resp.read())
        return out
