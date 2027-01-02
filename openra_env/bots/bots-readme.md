# Bots

Every bot is a plugin: a folder under `openra_env/bots/` that the host finds on its own. Nothing outside the folder names it.

## Setting one up

1. Make a folder `openra_env/bots/<folder>/` with an entry file of the same name, `<folder>/<folder>.py`. Folders starting with `_` or `.` are ignored, and a folder without its entry file is skipped.
2. In the entry file, subclass `ObservationBot` from `openra_env.bots.base` and give it:
   - `lobby_type`: a unique id such as `"goal-bot"`. It keys the bot in the lobby rules and is what you pass on the command line.
   - `lobby_name()`: a classmethod returning the name shown in the skirmish lobby.
   - `__init__` with no arguments; the host creates the bot with `bot_class()`.
   - `decide(obs: OpenRAObservation) -> OpenRAAction`: called once per observation, returning the commands to send this step. An empty `commands` list sends nothing.
   - `async prepare(obs: OpenRAObservation)`, optional: called once with the first observation while the game is held on the Preparing bots screen. Play starts when it returns, so this is where a bot plans. If it raises, the bot leaves the game.

   A bot that runs its own game loop (the LLM and MCP bots) subclasses `LobbyBot` instead and implements `play(server_url, session_id)`.
3. Imports: from the rest of `openra_env` a plugin may import only `openra_env.bots.base` and `openra_env.models`, plus its own files, and nothing outside the folder imports from the plugin. `tests/test_lobby_bots.py` fails on either.
4. There is no registration step. `openra_env/bots/__init__.py` imports every entry file and registers each `LobbyBot` subclass that has a `lobby_type`.
5. To list it in the game's skirmish AI list, run `openra-rl sync-bots --engine-dir OpenRA`, which writes `mods/ra/rules/lobby-bots.yaml` and `mods/ra/fluent/lobby-bots.ftl` into the engine. The dev run does this for you.

## Running it

- Dev run: `uv run python -m openra_env.dev <lobby_type>` syncs the bots, starts OpenRA straight into a skirmish on Mass Confliction with the bot in slot Multi0 against a normal AI, and plays it in the same process. The dev bot's invincibility cheat starts off; turn it on from the spectator cheat buttons. Closing the game ends the run. For PyCharm, copy `.run/Dan's Bot.run.xml` and set its parameter to your `lobby_type`.
- Lobby game: pick the bot for a slot in the skirmish lobby. The game runs `openra-rl warm <lobby_type>` when the bot is placed in the slot (override the `warm_up()` classmethod to load anything slow) and `openra-rl attach <lobby_type> --session <id>` when the game starts.

## While it plays

- The debug window opens alongside the game and shows the path of the bot's full log. Every 25 steps an `ObservationBot` publishes `debug_state(obs, commands)`; override that classmethod to show more.
- If `decide()` raises, the bot sends no commands until you change its code.
- Saving any `.py` file in the bot's folder reloads the folder's modules mid-game (files that fail on a not-yet-reloaded import are retried after the others) and moves the bot, and every object it holds from its own folder (Goal Bot's goals, intel and items, for example), onto the new classes; attributes keep their values. An attribute a new `__init__` adds doesn't exist on objects made before the reload, so code that reads one fails until the next game.

## Two things every bot runs into

- Orders land late. The engine applies an order a few ticks after it arrives (up to 18 ticks at the fastest game speed), and the next observation can come first. A bot that re-checks and re-sends every step will queue the same thing twice, so wait for the order to show up or hold for a few ticks. Goal Bot holds each lane for 25.
- `PLACE_BUILDING` with no target cell lets the engine pick the nearest valid cell around the Construction Yard. A target cell is used when it is valid; otherwise the engine finds one.
