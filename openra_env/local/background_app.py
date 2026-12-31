from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass
class BackgroundApp:
    """Background uvicorn server handle for a local-only app."""

    server: object
    thread: threading.Thread
    base_url: str

    def close(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)


def start_background_app(
    app: object,
    host: str,
    port: int,
    ready_path: str,
    startup_timeout: float = 15.0,
) -> BackgroundApp:
    """Start a local-only app in a background thread."""
    import urllib.error
    import urllib.request

    import uvicorn

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        ws_ping_interval=None,
        ws_ping_timeout=None,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://{host}:{port}"
    start = time.time()
    last_error: Exception | None = None
    while time.time() - start < startup_timeout:
        if getattr(server, "started", False):
            return BackgroundApp(server=server, thread=thread, base_url=base_url)
        try:
            req = urllib.request.urlopen(f"{base_url}{ready_path}", timeout=1)
            if req.status == 200:
                return BackgroundApp(server=server, thread=thread, base_url=base_url)
        except (urllib.error.URLError, OSError) as exc:
            last_error = exc
        if not thread.is_alive():
            break
        time.sleep(0.1)

    server.should_exit = True
    thread.join(timeout=5)
    if last_error is not None:
        raise OSError(f"Local app did not become ready on port {port}") from last_error
    raise OSError(f"Local app did not become ready on port {port}")
