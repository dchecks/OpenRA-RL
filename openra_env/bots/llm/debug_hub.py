import asyncio
import json
import logging
import os
import threading
import time

import uvicorn
from fastapi import Body, FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse

logger = logging.getLogger(__name__)

HUB_HOST = "127.0.0.1"
HUB_PORT = 8765
HUB_URL = f"http://{HUB_HOST}:{HUB_PORT}"
WINDOW_TITLE = "OpenRA-RL bot debug"
GAME_WATCH_INTERVAL_S = 2
WINDOW_CLOSE_GRACE_S = 5
HUB_STARTUP_TIMEOUT_S = 15


class DebugHub:

    def __init__(self, game_pid: int):
        self.events: list[dict] = []
        self.subscribers: list[asyncio.Queue] = []
        self.game_pid = game_pid
        self.close_with_game = True

    def should_close(self) -> bool:
        return self.close_with_game and not game_running(self.game_pid)

    def add(self, event: dict):
        self.events.append(event)
        for queue in self.subscribers:
            queue.put_nowait(event)

    async def stream(self):
        queue: asyncio.Queue = asyncio.Queue()
        self.subscribers.append(queue)
        try:
            for event in list(self.events):
                yield f"data: {json.dumps(event)}\n\n"
            while True:
                event = await queue.get()
                yield f"data: {json.dumps(event)}\n\n"
        finally:
            self.subscribers.remove(queue)

    def create_app(self) -> FastAPI:
        app = FastAPI()

        @app.get("/")
        async def page():
            return HTMLResponse(PAGE)

        @app.get("/health")
        async def health():
            return {"status": "ok", "events": len(self.events)}

        @app.post("/events")
        async def events(event: dict = Body(...)):
            self.add(event)
            return {"ok": True}

        @app.get("/stream")
        async def stream():
            return StreamingResponse(self.stream(), media_type="text/event-stream")

        @app.get("/settings")
        async def settings():
            return {"close_with_game": self.close_with_game, "game_pid": self.game_pid}

        @app.post("/settings")
        async def update_settings(close_with_game: bool = Body(..., embed=True)):
            self.close_with_game = close_with_game
            logger.info(f"Debug window close_with_game={close_with_game} game_pid={self.game_pid}")
            return {"close_with_game": self.close_with_game}

        @app.post("/watch")
        async def watch(game_pid: int = Body(..., embed=True)):
            logger.info(f"Debug window now follows game_pid={game_pid} previous={self.game_pid}")
            self.game_pid = game_pid
            return {"game_pid": self.game_pid}

        return app


class HubServer:

    def __init__(self, app: FastAPI):
        self.server = uvicorn.Server(uvicorn.Config(app, host=HUB_HOST, port=HUB_PORT, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self):
        self.thread.start()
        deadline = time.time() + HUB_STARTUP_TIMEOUT_S
        while not self.server.started:
            if time.time() > deadline or not self.thread.is_alive():
                self.close()
                raise OSError(f"Debug window server did not start on port {HUB_PORT}")
            time.sleep(0.1)

    def close(self):
        self.server.should_exit = True
        self.thread.join(timeout=10)


def game_running(game_pid: int) -> bool:
    try:
        os.kill(game_pid, 0)
    except OSError:
        return False
    return True


def run_debug_window(game_pid: int):
    from openra_env.bots.llm.native_debug_window import NativeDebugWindow

    hub = DebugHub(game_pid)
    server = HubServer(hub.create_app())
    server.start()
    logger.info(f"Debug window server running at {HUB_URL} game_pid={game_pid}")
    window = NativeDebugWindow(WINDOW_TITLE, HUB_URL, game_pid)
    window.open()

    def close_when_game_exits():
        while not hub.should_close():
            time.sleep(GAME_WATCH_INTERVAL_S)
        logger.info(f"Game process {hub.game_pid} exited, closing debug window events={len(hub.events)}")
        try:
            window.close()
            time.sleep(WINDOW_CLOSE_GRACE_S)
        except Exception:
            logger.exception("Closing the debug window failed")
        logger.info(f"Debug window exiting after game {hub.game_pid} exited")
        os._exit(0)

    threading.Thread(target=close_when_game_exits, daemon=True).start()
    window.run()
    logger.info(f"Debug window stopped events={len(hub.events)}")
    server.close()


PAGE = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>OpenRA-RL bot debug</title>
<style>
  body { margin: 0; font: 13px -apple-system, Helvetica, sans-serif; background: #1b1b1b; color: #ddd; display: flex; height: 100vh; }
  #bots { width: 240px; border-right: 1px solid #333; overflow-y: auto; }
  #bots h2, #main h2 { font-size: 13px; margin: 0; padding: 10px 12px; background: #262626; border-bottom: 1px solid #333; }
  .bot { padding: 10px 12px; border-bottom: 1px solid #2a2a2a; cursor: pointer; }
  .bot.selected { background: #3a2a2a; }
  .bot .name { font-weight: 600; }
  .bot .sub { color: #999; font-size: 11px; margin-top: 3px; }
  #main { flex: 1; display: flex; flex-direction: column; min-width: 0; }
  #state { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; padding: 10px 12px; border-bottom: 1px solid #333; }
  .stat { background: #242424; border-radius: 4px; padding: 6px 8px; }
  .stat .label { color: #999; font-size: 11px; }
  .stat .value { font-size: 15px; font-weight: 600; margin-top: 2px; overflow-wrap: anywhere; }
  #production { grid-column: span 4; }
  #log { flex: 1; overflow-y: auto; padding: 8px 12px; }
  .entry { border-left: 3px solid #444; padding: 4px 8px; margin: 6px 0; white-space: pre-wrap; overflow-wrap: anywhere; }
  .entry .meta { color: #888; font-size: 11px; margin-bottom: 2px; }
  .assistant { border-color: #c9a227; }
  .reasoning { color: #b8b8b8; font-style: italic; }
  .call { color: #7fb3ff; }
  .tool { border-color: #4a7; color: #aaa; }
  .user, .system { border-color: #666; color: #999; }
  .status { border-color: #a55; }
  details summary { cursor: pointer; color: #aaa; }
  #empty { color: #777; padding: 20px; }
  #header { display: flex; align-items: center; justify-content: space-between; background: #262626; border-bottom: 1px solid #333; padding-right: 12px; }
  #header h2 { border-bottom: none; }
  #header label { color: #bbb; font-size: 12px; cursor: pointer; white-space: nowrap; }
</style>
</head>
<body>
<div id="bots"><h2>Bots</h2><div id="botlist"></div></div>
<div id="main">
  <div id="header">
    <h2 id="title">Waiting for an LLM bot to start</h2>
    <label><input type="checkbox" id="closeWithGame" checked> Close when OpenRA-RL closes</label>
  </div>
  <div id="state"></div>
  <div id="log"><div id="empty">The log for the selected bot appears here.</div></div>
</div>
<script>
const bots = {};
let selected = null;

function clock(iso) {
  const d = new Date(iso);
  return d.toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false});
}

function stateFrom(entry) {
  if (entry.role !== "tool" || !entry.content) return null;
  try {
    const data = JSON.parse(entry.content);
    return typeof data === "object" && data !== null && "tick" in data ? data : null;
  } catch (e) {
    return null;
  }
}

function stat(label, value, id) {
  return `<div class="stat" ${id ? `id="${id}"` : ""}><div class="label">${label}</div><div class="value">${value}</div></div>`;
}

function renderState() {
  const el = document.getElementById("state");
  const bot = bots[selected];
  if (!bot) { el.innerHTML = ""; return; }
  const s = bot.state || {};
  const eco = s.economy || {};
  const power = "power_provided" in eco ? `${eco.power_provided - eco.power_drained} (${eco.power_provided}/${eco.power_drained})` : "-";
  el.innerHTML =
    stat("Phase", bot.phase || "-") +
    stat("Game tick", s.tick ?? "-") +
    stat("Cash / ore", "cash" in eco ? `$${eco.cash} / ${eco.ore}` : "-") +
    stat("Power", power) +
    stat("Units", s.own_units ?? (s.units ? s.units.length : "-")) +
    stat("Buildings", s.own_buildings ?? (s.buildings ? s.buildings.length : "-")) +
    stat("Visible enemies", s.visible_enemies ?? "-") +
    stat("Last update", bot.updated ? clock(bot.updated) : "-") +
    stat("Production", (s.production || []).join(", ") || "-", "production");
}

function entryHtml(event) {
  const e = event.entry;
  const meta = `<div class="meta">${clock(event.time)} &middot; ${e.phase || ""} &middot; turn ${e.turn ?? "-"} &middot; ${e.role}</div>`;
  const esc = (t) => String(t).replace(/[&<>]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;"}[c]));
  if (e.role === "assistant") {
    let body = "";
    if (e.reasoning) body += `<div class="reasoning">${esc(e.reasoning)}</div>`;
    if (e.content) body += `<div>${esc(e.content)}</div>`;
    for (const call of e.tool_calls || []) {
      body += `<div class="call">&rarr; ${esc(call.function.name)}(${esc(call.function.arguments)})</div>`;
    }
    return `<div class="entry assistant">${meta}${body}</div>`;
  }
  if (e.role === "tool") {
    const text = String(e.content || "");
    return `<div class="entry tool">${meta}<details><summary>${esc(text.slice(0, 160))}</summary>${esc(text)}</details></div>`;
  }
  if (e.role === "status") return `<div class="entry status">${meta}${esc(e.content)}</div>`;
  const text = String(e.content || "");
  return `<div class="entry ${e.role}">${meta}<details><summary>${esc(text.slice(0, 160))}</summary>${esc(text)}</details></div>`;
}

function renderBots() {
  document.getElementById("botlist").innerHTML = Object.entries(bots).map(([id, b]) =>
    `<div class="bot ${id === selected ? "selected" : ""}" onclick="select('${id}')">
       <div class="name">${b.name}</div>
       <div class="sub">${b.phase || "-"} &middot; tick ${b.state ? b.state.tick : "-"} &middot; ${b.events.length} events</div>
     </div>`).join("");
}

function select(id) {
  selected = id;
  const bot = bots[id];
  document.getElementById("title").textContent = `${bot.name} (session ${id})`;
  document.getElementById("log").innerHTML = bot.events.map(entryHtml).join("");
  renderState();
  renderBots();
  const log = document.getElementById("log");
  log.scrollTop = log.scrollHeight;
}

const closeWithGame = document.getElementById("closeWithGame");
fetch("/settings").then((r) => r.json()).then((s) => { closeWithGame.checked = s.close_with_game; });
closeWithGame.onchange = () => fetch("/settings", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({close_with_game: closeWithGame.checked})});

new EventSource("/stream").onmessage = (msg) => {
  const event = JSON.parse(msg.data);
  const bot = bots[event.session] || (bots[event.session] = {name: event.bot, events: [], state: null, phase: null, updated: null});
  bot.events.push(event);
  bot.phase = event.entry.phase || bot.phase;
  bot.updated = event.time;
  const state = stateFrom(event.entry);
  if (state) bot.state = state;
  if (selected === null) { select(event.session); return; }
  if (selected === event.session) {
    const log = document.getElementById("log");
    const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    log.insertAdjacentHTML("beforeend", entryHtml(event));
    if (atBottom) log.scrollTop = log.scrollHeight;
    renderState();
  }
  renderBots();
};
</script>
</body>
</html>
"""
