"""Single-seat MCP stdio transport. The simulator independently validates every call."""

import json
import socket
import sys

ARM_PATH = "/link/arm"
NUMBER = {"type": "number"}
DURATION = {
    "type": "number",
    "minimum": 0.08,
    "description": "Simulated seconds. The controller can extend motion to respect robot limits. Your clock runs throughout.",
}


def tool(name, description, required=(), **properties):
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": properties,
            "required": list(required),
        },
    }


TOOLS = [
    tool(
        "observe",
        "Return one RGB image with your clock below it. The side camera is optional.",
        ["camera"],
        camera={"type": "string", "enum": ["board", "wrist", "side"]},
    ),
    tool(
        "state",
        "Read your current joints_deg and joint_velocities_deg_s in joints() order, measured "
        "gap_mm, and the tool's xyz_mm and rotation_matrix in your local move() frame. "
        "On the five-finger hand the gap and midpoint use the thumb and index tips and "
        "the orientation follows the forearm. Takes no arguments.",
    ),
    tool(
        "move",
        "Target the jaw midpoint or the current thumb/index fingertip midpoint relative to your arm mount in mm. X right, Y forward, Z up. Maintains finger targets. Yaw rotates from X toward Y. On a five-finger hand only, pitch tilts the forearm forward from vertical before yaw. Both angles are in degrees, from -90 to 90. From park the joints move together. Otherwise the tool turns gradually as it travels. Default duration 1 s. "
        "Checks the arm for self-collision. Returns accepted, local xyz_mm, error_mm (measured minus "
        "requested) and distance_error_mm at command completion.",
        ["x_mm", "y_mm", "z_mm"],
        x_mm=NUMBER,
        y_mm=NUMBER,
        z_mm=NUMBER,
        yaw_deg=NUMBER,
        pitch_deg=NUMBER,
        seconds=DURATION,
    ),
    tool(
        "joints",
        "Set joint targets in degrees starting at the base. Use null to skip a joint. Omitted trailing joints keep their targets. On a five-finger hand, the seven arm targets are followed by 20 actuator angles in this order. "
        "Wrist (side bend, flexion), thumb (five targets from base to tip), index, middle and ring (three each), little finger (one palm joint then three). "
        "Each group of three is spread, knuckle flexion and the sum of the last two joint angles. All hand targets start at zero.",
        ["angles_deg"],
        angles_deg={"type": "array", "minItems": 1, "items": {"type": ["number", "null"]}},
        seconds=DURATION,
    ),
    tool(
        "grip",
        "Drive the jaw towards an empty gap in mm at fixed arm joints. Zero closes. Unavailable on a five-finger hand. Use joints for individual finger control. Contact may block motion. Duration defaults to 0.35 s.",
        ["gap_mm"],
        gap_mm=NUMBER,
        seconds=DURATION,
    ),
    tool(
        "finish",
        "Only for pawn promotion. Select the promoted piece for this move. The default is queen if omitted. Your clock and controls stay active until you return a final response.",
        ["promotion"],
        promotion={"type": "string", "enum": ["q", "r", "b", "n"]},
    ),
]


def arm_request(name, arguments, path=ARM_PATH):
    """Send one MCP or Python call to the current seat's turn handler."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        # The host owns the turn deadline and closes this socket on flag fall.
        # An independent read timeout could report failure during a live motion.
        sock.connect(path)
        sock.sendall(json.dumps([name, arguments], allow_nan=False).encode() + b"\n")
        with sock.makefile("rb") as stream:
            return json.loads(stream.readline(4 << 20))


def handle(method, params, path, workspace=None, *, exploring=False):
    if method == "initialize":
        versions = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
        v = params.get("protocolVersion")
        return {
            "protocolVersion": v if v in versions else versions[-1],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "chess-arm", "version": "1.0.0"},
        }
    if method == "ping":
        return {}
    if method == "tools/list":
        tools = [t for t in TOOLS if not exploring or t["name"] != "finish"]
        return {"tools": tools + (workspace.TOOLS if workspace else [])}
    if method in ("resources/list", "resources/templates/list", "prompts/list"):
        return {
            {
                "resources/list": "resources",
                "resources/templates/list": "resourceTemplates",
                "prompts/list": "prompts",
            }[method]: []
        }
    if method != "tools/call":
        raise KeyError(method)
    if workspace and params["name"] in {"shell", "display_image"}:
        try:
            return {"content": [workspace.run(params["name"], params["arguments"])]}
        except Exception as exc:
            # Whatever a workspace tool raises is that call's error, never the server's.
            text = str(exc)[:500] or type(exc).__name__
            return {"content": [{"type": "text", "text": text}], "isError": True}
    reply = arm_request(params["name"], params.get("arguments", {}), path)
    if "image" in reply:
        return {"content": [{"type": "image", "mimeType": "image/jpeg", "data": reply["image"]}]}
    return {"content": [{"type": "text", "text": json.dumps(reply)}], "isError": "error" in reply}


def main():
    workspace = None
    args = sys.argv[1:]
    exploring = "--exploration" in args
    if exploring:
        args.remove("--exploration")
    if args == ["--workspace"]:
        import workspace

        path = ARM_PATH
    else:
        path = args[0] if args else ARM_PATH
    for line in sys.stdin:
        response = {"jsonrpc": "2.0", "id": None}
        try:
            message = json.loads(line)
            if "id" not in message:
                continue
            response["id"] = message["id"]
            response["result"] = handle(
                message["method"], message.get("params", {}), path, workspace, exploring=exploring
            )
        except KeyError:
            response["error"] = {"code": -32601, "message": "Unknown method"}
        except (ValueError, TypeError, OSError) as exc:
            response["error"] = {"code": -32602, "message": str(exc)}
        except Exception as exc:
            response["error"] = {"code": -32603, "message": type(exc).__name__}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
