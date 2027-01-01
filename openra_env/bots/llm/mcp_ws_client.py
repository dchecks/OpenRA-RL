import asyncio
import json
import os
from dataclasses import dataclass
from typing import Any

from websockets.asyncio.client import connect as ws_connect


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict


class OpenRAMCPClient:

    def __init__(self, base_url: str, message_timeout_s: float):
        self._ws_url = base_url.replace("http://", "ws://").replace("https://", "wss://").rstrip("/") + "/ws"
        self._timeout = message_timeout_s
        self._ws = None
        self._rpc_id = 0

    async def connect(self) -> "OpenRAMCPClient":
        if self._ws is not None:
            return self

        ws_lower = self._ws_url.lower()
        is_localhost = "localhost" in ws_lower or "127.0.0.1" in ws_lower
        old_no_proxy = os.environ.get("NO_PROXY")
        if is_localhost:
            current = old_no_proxy or ""
            if "localhost" not in current.lower():
                os.environ["NO_PROXY"] = f"{current},localhost,127.0.0.1" if current else "localhost,127.0.0.1"

        try:
            self._ws = await ws_connect(self._ws_url, open_timeout=30.0, max_size=50 * 1024 * 1024, ping_interval=None)
        except (asyncio.TimeoutError, OSError, ConnectionRefusedError) as error:
            raise RuntimeError(f"Could not connect to game server at {self._ws_url}: {error}") from error
        finally:
            if is_localhost:
                if old_no_proxy is None:
                    os.environ.pop("NO_PROXY", None)
                else:
                    os.environ["NO_PROXY"] = old_no_proxy
        return self

    async def close(self):
        if self._ws:
            try:
                await self._ws.send(json.dumps({"type": "close"}))
                await asyncio.wait_for(self._ws.wait_closed(), timeout=5.0)
            except Exception:
                pass
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

    async def __aenter__(self) -> "OpenRAMCPClient":
        return await self.connect()

    async def __aexit__(self, *args: object):
        await self.close()

    async def _send_recv(self, message: dict) -> dict:
        if self._ws is None:
            raise RuntimeError("Not connected. Call connect() first.")
        await self._ws.send(json.dumps(message))
        raw = await asyncio.wait_for(self._ws.recv(), timeout=self._timeout)
        return json.loads(raw)

    async def reset(self) -> dict:
        response = await self._send_recv({"type": "reset", "data": {}})
        if response.get("type") == "error":
            raise RuntimeError(f"Reset failed: {response.get('data', {}).get('message', '?')}")
        return response.get("data", {})

    async def list_tools(self) -> list[Tool]:
        self._rpc_id += 1
        response = await self._send_recv({"type": "mcp", "data": {"jsonrpc": "2.0", "method": "tools/list", "params": {}, "id": self._rpc_id}})
        rpc_response = response.get("data", {})
        if "error" in rpc_response:
            raise RuntimeError(f"tools/list failed: {rpc_response['error']}")
        tools = rpc_response.get("result", {}).get("tools", [])
        return [Tool(name=tool.get("name", ""), description=tool.get("description", ""), input_schema=tool.get("inputSchema", tool.get("input_schema", {}))) for tool in tools]

    async def call_tool(self, name: str, **kwargs: Any) -> Any:
        self._rpc_id += 1
        request = {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": name, "arguments": kwargs}, "id": self._rpc_id}
        response = await self._send_recv({"type": "mcp", "data": request})
        rpc_response = response.get("data", {})
        if "error" in rpc_response:
            error = rpc_response["error"]
            raise RuntimeError(f"Tool '{name}' failed: {error.get('message', error)}")
        return self._unwrap_mcp_result(rpc_response.get("result"))

    @staticmethod
    def _unwrap_mcp_result(result: Any) -> Any:
        if not isinstance(result, dict):
            return result

        data = result.get("data")
        if isinstance(data, dict) and data:
            return data

        structured = result.get("structured_content")
        if isinstance(structured, dict):
            structured_result = structured.get("result")
            if structured_result is not None and structured_result != "":
                return structured_result

        if isinstance(data, list) and data != [{}]:
            return data

        content = result.get("content")
        if isinstance(content, list) and content:
            texts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text = item.get("text", "")
                    try:
                        texts.append(json.loads(text))
                    except (json.JSONDecodeError, TypeError):
                        texts.append(text)
                else:
                    texts.append(item)
            if len(texts) == 1:
                return texts[0]
            return texts

        return result
