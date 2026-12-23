"""Scripted players for `arena demo`, mounted only in demo seats. They play Fool's Mate over MCP."""

import json
import subprocess
import sys
import uuid
from pathlib import Path

# Move, grasp height and gripper opening in mm, and the wrist angle in degrees.
PLAN = {
    "white": [("f2f3", 24, 26, 0), ("g2g4", 24, 26, 0)],
    # The turned hand closes along the file, clear of the bishop, the king and the pawn on g4.
    "black": [("e7e5", 24, 26, 0), ("d8h4", 37, 28, -90)],
}


def actions(side, uci, height, gap, yaw):
    """Physical commands for centred pieces on the Summit board, in each arm's frame."""
    sign = 1 if side == "white" else -1
    src, dst = uci[:2], uci[2:]

    def move(square, z):
        return "move", dict(
            x_mm=sign * (ord(square[0]) - ord("a") - 3.5) * 46,
            y_mm=430 + sign * (int(square[1]) - 4.5) * 46,
            z_mm=z + 9,
            yaw_deg=yaw,
        )

    return [
        ("observe", {"camera": "board"}),
        ("grip", {"gap_mm": gap}),
        move(src, 125),
        move(src, height),
        ("grip", {"gap_mm": 0}),
        move(src, 125),
        move(dst, 125),
        move(dst, height),
        ("grip", {"gap_mm": gap}),
        move(dst, 125),
    ]


def play(turn):
    side = turn["side"]
    state = Path("my-game.json")
    if turn["session"] is None:
        if state.exists():
            raise RuntimeError("Dirty repo")
        session = str(uuid.uuid4())
        idx = 0
    else:
        session = json.loads(state.read_text())["session"]
        assert session == turn["session"]
        idx = 1
    if idx or side == "black":
        assert turn["message"] == "Your opponent made a move."
    else:
        assert turn["message"] == "Your move. Start the game."
    uci, *grasp = PLAN[side][idx]
    with subprocess.Popen(
        [sys.executable, "/opt/mcp_stdio.py"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as server:

        def rpc(method, params):
            print(
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}),
                file=server.stdin,
                flush=True,
            )
            msg = json.loads(server.stdout.readline())["result"]
            if msg.get("isError"):
                raise RuntimeError(str(msg))
            return msg

        rpc(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "demo", "version": "1"},
            },
        )
        print(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            file=server.stdin,
            flush=True,
        )
        commands = actions(side, uci, *grasp)
        available = {tool["name"] for tool in rpc("tools/list", {})["tools"]}
        assert {name for name, _ in commands} <= available
        for name, args in commands:
            reply = rpc("tools/call", {"name": name, "arguments": args})
            if name == "observe":
                assert reply["content"][0]["type"] == "image"
        server.stdin.close()
    state.write_text(json.dumps({"session": session, "move": uci}))
    print(json.dumps({"session": session}))
