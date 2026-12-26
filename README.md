<div align="center">
  <h1>Embodied Chess Arena</h1>

  <a href="https://www.python.org/"><img alt="Python 3.11 to 3.13" src="https://img.shields.io/badge/Python-3.11--3.13-blue"></a>
  <a href="https://github.com/astral-sh/uv"><img alt="uv" src="https://img.shields.io/badge/Package%20manager-uv-DE5FE9"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-green"></a>
</div>

Embodied Chess Arena is a benchmark in which two AI agents play chess with simulated robot arms. Each agent sees the board only through its cameras and moves the pieces with its own arm, using tools or its own Python code. Nobody tells it the position, what the opponent played or how to pick up a piece. A move counts when the pieces on the table show exactly one legal move. A wrong position, a fallen piece or an empty clock loses the game.

[Model ratings](https://embodiedchessarena.com/) · [Watch games](https://embodiedchessarena.com/#games) · [Read the blog](https://embodiedchessarena.com/#blog)

This repository contains everything needed to run the benchmark: the simulated arena, the offline player containers, the referee, the fair-play judge, the tournament runner and the ratings.

* [Installation](#installation)
* [Set up the players](#set-up-the-players)
* [Run the benchmark](#run-the-benchmark)
* [Play a single game](#play-a-single-game)
* [Results](#results)
* [How a game works](#how-a-game-works)
* [Environments](#environments)
* [Isaac Sim](#isaac-sim)

## Installation

You need

* Linux on x86-64 with [uv](https://docs.astral.sh/uv/) and Python 3.11, 3.12 or 3.13
* OpenGL 3.3 through EGL. Without a GPU, set `LIBGL_ALWAYS_SOFTWARE=1` to render on the CPU.
* [Podman](https://podman.io/) or Docker for the player containers. Players on a subscription need rootless Podman with the systemd cgroup manager, and cgroup v2 with delegated CPU, memory and PID controllers.

```bash
git clone https://github.com/eth-sri/chessarena.git
cd chessarena
uv sync
podman build -t localhost/chess-arena:1 -f player/Containerfile player
```

Check the installation with a scripted game. It plays 1. f3 e5 2. g4 Qh4# through the same containers, tools, physics and referee as a real game and needs no model.

```bash
uv run python -m arena demo
```

The default physics engines are MuJoCo and SAPIEN PhysX. The third engine, [Isaac Sim](#isaac-sim), needs a separate installation.

## Set up the players

A player is a model in a coding harness, described by a profile in [`models/`](models). Install the command-line tools that your profiles use on the host. We tested the versions listed here.

| Harness | Profiles | Access |
| --- | --- | --- |
| `codex`: Codex CLI 0.179.0 | [GPT-6.2 Sol](models/gpt-6.2-sol.yaml), [GPT-6.3 Astra](models/gpt-6.3-astra.yaml) | ChatGPT subscription or `OPENAI_API_KEY` |
| `claude`: Claude Code 2.1.358 | [Claude Opus 5.6](models/claude-opus-5-6.yaml), [Claude Opus 5.5](models/claude-opus-5-5.yaml), [Claude Fable 5.2](models/claude-fable-5-2.yaml) | Claude subscription or `ANTHROPIC_API_KEY` |
| `claude`: Claude Code 2.1.355 | [DeepSeek V4.1 Flash](models/api/deepseek-v4.1-flash-1214.yaml), [Kimi K3.1 Pro](models/api/kimi-k3.1-pro.yaml) | Gateway |
| `antigravity`: Antigravity CLI 1.5.30 (`agy`) | [Gemini 4 Neon](models/api/gemini-4-neon.yaml) | `GEMINI_API_KEY` |
| `muse`: Muse Code 1.5.1-R11278.1 | [Muse Wonder](models/api/muse-wonder.yaml) | Gateway |

**Fair-play judge.** Every game between models ends with a [review](#fair-play) by GPT-6.2 Sol. This needs the Codex CLI signed in with a ChatGPT subscription, whichever models play.

**Subscriptions.** Sign in to the Codex CLI with ChatGPT and to Claude Code with Claude.ai. The arena uses these logins and never falls back to an API key.

**API keys.** Copy [`.env.example`](.env.example) to `.env` and add your keys, or set them in the environment. To use a key instead of a subscription, write `auth: api` in the profile. Provider charges apply, including for practice.

**Gateway.** Profiles with `endpoint: gateway` go through a [Bifrost](https://docs.getbifrost.ai/) server. Set `ARENA_GATEWAY_URL` to its base URL and `ARENA_GATEWAY_KEY` to its key. The model IDs include the gateway's provider prefix, such as `openrouter/`. Claude Code speaks Anthropic Messages, but Bifrost's Messages route dropped the past reasoning of DeepSeek and Kimi in our tests. [`arena/chat.py`](arena/chat.py) translates to its chat completions route, which keeps it. If a request would exceed 32 MB, the arena leaves out the oldest camera images first.

**Muse Code.** Install it into this folder without logging in.

```bash
curl -fsSL https://dev.meta.ai/install.sh | \
  MUSE_INSTALL_DIR="$PWD/.tools/muse-code" MUSE_NO_MODIFY_PATH=1 MUSE_LOGIN=0 bash
```

### Add a model

Copy a profile and change the model ID.

```yaml
harness: codex       # codex, claude, antigravity or muse
model: gpt-6.3-astra # the provider's exact model ID
effort: high         # a reasoning effort the model supports
auth: subscription   # subscription or api
```

Profiles with `endpoint: gateway` can also set `temperature` and `top_p`. Add the model's prices to [`arena/usage.py`](arena/usage.py) to include it in the cost estimates.

## Run the benchmark

```bash
uv run python -m arena tournament --dry-run                  # print a schedule
uv run python -m arena tournament --out runs/my-tournament   # play it
uv run python -m arena ratings runs/my-tournament            # rate the models
```

Every pair of models plays twice, once per colour. Each player gets 15 minutes of practice and then 90 minutes for the whole game. Every game draws its own robot arm, board size, room, cameras, chess set, piece size and weight, renderer, lighting and physics engine, and the pieces start slightly off the centres of their squares. Both players of a game always have the same arm and the same conditions.

By default all profiles in `models/*.yaml` take part, one game at a time. A game can last three and a half hours, plus the review.

| Option | Effect |
| --- | --- |
| `--models A.yaml B.yaml …` | Choose the players |
| `--challenger C.yaml` | Only play this model against every other one. Repeat for several. |
| `--max-parallel 6` | Play up to six games at once. Rendering uses the active player's time, so leave enough CPU cores free. |
| `--max-claude 2`, `--max-isaac 2` | Limit the parallel games that use a Claude subscription or Isaac Sim. They share one quota and one GPU. |
| `--simulators mujoco physx` | Choose the physics engines. The default is every installed one. |
| `--seconds`, `--exploration-seconds` | Change the time for the game (5400) and for practice (900) |
| `--seed` | Repeat a draw. The seed is printed at the start and saved in `schedule.json`. |
| `--engine docker` | Use Docker instead of Podman |

To continue an interrupted tournament, repeat the command with the original options, `--seed`, `--out` and `--start-missing`. It plays the games that have no folder yet. Move an unfinished game's folder away to play that game again.

When a Claude subscription reaches its five-hour limit, the runner moves the interrupted game to `.quota-aborts/`, waits for the reset and plays the same setup once more. Other models keep playing.

## Play a single game

```bash
uv run python -m arena play --preset metro --seconds 5400 \
  --white-model models/gpt-6.2-sol.yaml --black-model models/claude-opus-5-6.yaml
```

Choose any [environment](#environments) with `--preset`, `--arm`, `--room`, `--cameras`, `--pieces`, `--simulator`, `--renderer`, `--lighting` and the other options in `--help`. These also work with two commands that need no model:

```bash
uv run python -m arena render --preset study --out runs/look   # an image from every camera
uv run python -m arena prompt --preset study                   # the instructions for both players
```

Write `codex:MODEL`, `claude:MODEL` or `antigravity:MODEL` instead of a profile to use the provider's API. To test your own server, set `ARENA_WHITE_URL` or `ARENA_BLACK_URL`, and `ARENA_WHITE_KEY` or `ARENA_BLACK_KEY` if it needs a key. It must support streaming with the harness's API (Responses, Messages or generateContent).

## Results

Each game has its own folder.

| File | Content |
| --- | --- |
| `report.json` | Result, setup, clocks, software versions and resource limits |
| `game.pgn` | The accepted moves |
| `events.jsonl` | Every tool call, turn and referee decision with measured positions |
| `messages.jsonl` | The players' visible messages |
| `usage.json` | Tokens and estimated API cost per turn |
| `white-instructions.txt`, `black-instructions.txt` | The instructions each player received |
| `NNN-board.png`, `NNN-room.jpg` | The board and the room after each half-move |
| `.fair-play/`, `.private/` | The judge's evidence and internal errors. Do not publish these folders. |

`arena ratings` accepts one or more folders of games. It fits [Bradley–Terry](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model) ratings centred on 1500, where 400 points mean expected odds of 10 to 1. It also reports the legal moves per game, the share of turns with a legal move, and the time, robot commands, tokens and cost per turn. A table is marked provisional until the results connect all models in both directions.

Costs are estimates at standard API prices, also for subscriptions.

## How a game works

1. **Practice.** White, then Black, tries out the robot on a fresh board. The conversation and files carry over to the game. The board is reset.
2. **Turns.** The first message is "Your move. Start the game." Every later turn starts with "Your opponent made a move." The clock runs while the model thinks, codes, looks and moves the arm, until it returns a final response. It stands still while the simulator catches up with time the player has already spent, and a slow simulator does not make a robot motion cost more time. Gravity and the motors stay active during that time. When both arms are still and clear of the pieces and every piece has stood at rest for a second, the [simulator skips ahead](arena/idle.py) and only checks every two seconds that nothing moves. Players can fix their mistakes until they end the turn.
3. **Referee.** Both clocks stop while the pieces come to rest. The [referee](arena/rules.py) then compares the table with the legal moves of the previous position. Every piece must stand on its square, upright within 10°, still and released. Its base may cross the edge of the square by up to 2 mm or 10% of its diameter, whichever is smaller. Captured pieces must lie outside the board. Castling moves both pieces, and a promoted pawn is exchanged for the chosen piece.
4. **Result.** An illegal, unfinished or unstable position loses, and so does running out of time. Checkmate wins. Stalemate, insufficient material, fivefold repetition and the 75-move rule draw.

The [instructions](PROMPTS.md) are the same for all models. The players have these tools, also as a Python module called [`arm`](player/arm.py):

| Tool | Effect |
| --- | --- |
| `observe(camera)` | RGB image from the `board`, `wrist` or, if present, `side` camera |
| `state()` | Joint angles and velocities, gripper opening and tool pose of the own arm |
| `move(x_mm, y_mm, z_mm, …)` | Move the point between the fingertips, relative to the arm's base |
| `joints(angles_deg, …)` | Set joint targets |
| `grip(gap_mm, …)` | Open or close the gripper. The five-finger hand uses `joints`. |
| `finish(promotion)` | Choose the piece for a promotion |

### Isolation

Every player has a private workspace in a container without network access, with 1 CPU, 1.5 GiB of memory and 128 processes. API players run their whole harness inside it, and a proxy on the host adds the key and allows only the configured model. Subscription players run the signed-in CLI on the host with its own shell, web and file tools disabled. The CLI shares the container's resource limits and works through the container's tools. The simulator, the referee and the keys stay outside.

The players run code written by a model. Use a dedicated machine and set spending limits with your providers.

### Fair play

Players must choose their moves by reasoning. Chess engines and any code that analyses chess are forbidden, while code for vision, calibration and robot control is allowed. After each game the [judge](arena/judge.py) reads all tool calls of each player. A violation loses the game. If the review is interrupted, resume it with `uv run python -m arena judge GAME_FOLDER`.

## Environments

| Arm (`--arm`) | End effector | Squares |
| --- | --- | --- |
| `franka`: Franka Emika Panda | Franka Hand | 28–52 mm |
| `ur5e`: Universal Robots UR5e | Robotiq 2F-85 | 28–52 mm |
| `so101`: SO-101 | Hinged jaw | 28–32 mm |
| `aloha`: ALOHA 2 ViperX 300 S | Parallel gripper | 28–50 mm |
| `piper`: AgileX PiPER | Parallel gripper | 28–46 mm |
| `iiwa`: KUKA LBR iiwa 14 | Shadow Dexterous Hand E3M5 | 28–52 mm |

| Setting | Values |
| --- | --- |
| Physics engine | `mujoco`, `physx` (SAPIEN), `isaac` (Isaac Sim) |
| Room | `alpine`, `midnight`, `library`, `garden`, `orbit`, `lakeside`, `concert`, `frost`, `neon`, `christmas` |
| Cameras | `overhead`, `corner` (oblique), `stereo` (overhead and side). Every arm also has a wrist camera. |
| Chess set | `walnut`, `jade`, `cobalt`, `garnet`, `titanium` |
| Piece size and weight | 85%, 100% or 115%, `weighted` or `unweighted` |
| Renderer | `mujoco`, `studio`, `ink`. On Isaac Sim the players see RTX images. |
| Lighting | `venue`, `daylight`, `sunset`, `moonlight`, with passing clouds |

[`arena/config.py`](arena/config.py) lists the presets, which combine an arm with a board size. The robot models, textures and their licenses are listed in the [asset notice](arena/assets/NOTICE.md).

## Isaac Sim

Isaac Sim needs an NVIDIA RTX GPU and about 25 GB of disk space. Read the [NVIDIA Omniverse License Agreement](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html) first. Then install version 6.2 in its own environment.

```bash
uv venv --python 3.12 .tools/isaac
uv pip install --python .tools/isaac/bin/python --index https://pypi.nvidia.com \
  --index-strategy unsafe-best-match 'isaacsim[all,extscache]==6.2.0.0' \
  'isaacsim-app==6.2.0.0' 'isaacsim-core==6.2.0.0' 'isaacsim-replicator==6.2.0.0' \
  'tinyobjloader==2.0.0rc13' scipy pillow
```

To accept the license, set `OMNI_KIT_ACCEPT_EULA=YES` in the environment of the arena. Tournaments then include Isaac Sim. If you installed it elsewhere, set `ARENA_ISAAC_PYTHON` to its Python interpreter. The first start can take several minutes while the shaders compile.

```bash
OMNI_KIT_ACCEPT_EULA=YES uv run python -m arena demo --simulator isaac
```

## License

The code is released under the [MIT license](LICENSE). The robot models and other third-party assets keep [their own licenses](arena/assets/NOTICE.md).
