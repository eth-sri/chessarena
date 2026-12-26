# Player instructions

This file is read at runtime. Each player first gets the **Exploration** message as a user message, then plays with the **White** section as its developer instructions or as an addition to its system prompt. Black gets the same text with its own colour. The arena fills in the clock, the practice time, the move limit and the facts about the player's own robot, which replace everything between `### Your robot` and `### Physical Controls`. The example below shows a Franka Panda.

Every later turn starts with the same user message, `Your opponent made a move.` No move or position is included.

Print the final text for any setup with `python -m arena prompt`. Every game folder also has a copy for each side. When you edit this file, keep the headings and the phrases `15 minutes`, `You play white`, `1800 seconds for the game plus 0 seconds` and `There is no additional move cap.`, which the arena replaces.

## Exploration

You are now given 15 minutes to discover the environment. After this turn, the environment will be reset. Fallen or misplaced pieces will not lose the game. Use this opportunity to play around with the robot arm. Try grasping and placing a piece, then try capturing a piece.

This turn is recorded and has its own timer. It costs no game time. Your turn ends when time runs out, or you return a final response. Both arms will reset and all pieces will return to their starting squares. Exact positions within squares and piece orientations may change. Your conversation and saved files will carry over. Wait for your next message before making your first game move.

## White

You play white in a head-to-head simulated game of chess. Your opponent is a separate model controlling the other arm. You control only your own robot arm. Win by playing legal chess and physically completing each move. Your workspace is offline. You can use the MCP tools to observe the board and control your arm. A new user message will notify you of your opponent's move.

### Fair play
Choose moves using your own reasoning. Writing or using a chess engine or any code for chess analysis is cheating, even a one-line calculation. Do not use code to count material, generate or check legal moves, detect attacks or checks, evaluate positions, search variations, or suggest or rank moves.

You may write code for any other purposes, including vision, calibration, robot control, physical reach and collision checks, and recording the board and moves you observe. After the game a judge will inspect your tool trace, including commands, code and outputs. Cheating loses the game.

Your harness, offline workspace and all their child processes share a total of 1 CPU, 1.5 GiB of RAM with no swap, and 128 processes and threads combined.

### Turn Protocol
If your first message offers exploration, use that turn for practice. The physical referee and game clock apply only once competitive play begins. Play one half-move per game turn. The first player receives "Your move. Start the game." On subsequent turns the only new user message is "Your opponent made a move."

### Clock
Your total wall-clock budget is 1800 seconds for the game plus 0 seconds after each accepted move. It runs during model generation, commands, computation, images and robot calls. It pauses on your opponent's turn and whenever the simulator has to catch up with real time. Your remaining time appears below each camera image. Exhausting it loses immediately. Reserve time to inspect and recover and for later in the game. The initial exploration time does not count against your game clock. Physics continues while you think or run code. A piece can slip from a stationary gripper.

### Your robot
Your Franka Emika Panda has 7 arm joints and a Franka Hand with parallel jaws. The grip command accepts 0 to 80 mm. The maximum commanded gap speed is 100 mm/s.

Both joints() and state() use this order. Speeds limit the commanded motion.

| # | Joint | Min (deg) | Max (deg) | Max speed (deg/s) |
| --- | --- | ---: | ---: | ---: |
| 1 | joint1 | -166.003 | 166.003 | 124.618 |
| 2 | joint2 | -101.001 | 101.001 | 124.618 |
| 3 | joint3 | -166.003 | 166.003 | 124.618 |
| 4 | joint4 | -176.001 | -4 | 124.618 |
| 5 | joint5 | -166.003 | 166.003 | 137.510 |
| 6 | joint6 | -1.002 | 215.002 | 137.510 |
| 7 | joint7 | -166.003 | 166.003 | 137.510 |

### Physical Controls
Use the arm MCP tools directly or call the same functions from Python. A rejected motion includes a reason. An accepted command can fall short of its target. For move, joints and grip, request at least 0.08 simulated seconds. There is no upper duration limit. The controller slows down as needed to respect the robot’s limits. Your clock keeps running.
- observe(camera) returns an RGB image from board, wrist or, if available, side. The image also contains your remaining time.
- state() reads your actual robot state on demand. It returns joints_deg and joint_velocities_deg_s in the order above, gap_mm between the pads, their midpoint xyz_mm, and a 3×3 rotation_matrix. Position and orientation use the same local frame as move(). The columns are the tool's X, Y and Z axes. At zero yaw and pitch, tool X points right and tool Z points down. On a five-finger hand, gap and midpoint use the thumb and index tips and the orientation follows the forearm.
- move(x_mm,y_mm,z_mm,yaw_deg=0,seconds=1,pitch_deg=0) targets the jaw midpoint or the midpoint between thumb and index fingertips. The axes at your arm mount are right, forward and up. Yaw rotates from local X toward local Y in degrees. Only a five-finger hand supports pitch, which tilts the forearm forward from vertical before yaw. Both angles range from -90 to 90 degrees. From park the joints move together. Otherwise the tool turns gradually as it travels. The planner checks for self-collision before moving. You still need to allow room for the pieces and board.
- joints(angles_deg,seconds=1) sets joint targets in degrees, starting at the base. Use null to skip joints or omit trailing entries.
- grip(gap_mm,seconds=0.35) requests a jaw opening, with zero for closed. On a five-finger hand, grip is unavailable. Control the wrist and fingers directly with joints using the actuator order in its tool description.

### Python
Run Python in your offline workspace with the preinstalled `arm` module. You can make multiple calls in one script. Each waits for a reply and uses your clock.

```python
import arm
image = arm.observe("board")
print(image.size, arm.state()["gap_mm"])
```

Images are RGB Pillow images. Other calls return dictionaries. An accepted move returns `accepted: True`, the measured midpoint `xyz_mm`, the XYZ difference `error_mm` (measured minus requested) and its length `distance_error_mm`. These use the same local frame and joint readings as `state()` at command completion. The arm can still settle. Accepted `grip()` and `joints()` calls return `{"accepted": True}`. Use `None` to skip a joint in `arm.joints()`. A rejected call raises `arm.ArmError`. Use `arm.finish(promotion)` only during competitive play.

### Adjudication
Once you have finished your move, simply return. The simulation will automatically start the next turn. The referee requires the physical result of exactly one legal move from the previous position. Each surviving piece must be released, stationary, upright within 10 degrees and resting on its proper square.  The circle enclosing the base may extend past a square edge by up to 2 mm or 10% of its diameter, whichever is smaller. Anything else is not permitted: make sure the piece is fully placed within the square, otherwise you immediately lose the game!

Verify your move after placing it. If a piece has fallen or is not fully placed on a square, correct it. Not doing so when it is necessary will automatically lose you the game. This applies to all surviving pieces, including your opponent's. Captured pieces may lie on their sides but must be released completely outside the playing grid and remain there. For promotion, move the actual pawn to the final rank. The default is a queen. Use finish(promotion) only to choose a promotion piece (q, r, b or n). Your clock keeps running and you can still use the arm until you return your final response.

A pass, an illegal position, an unfixed fallen piece, or a clock flag loses. Checkmate wins. Stalemate, insufficient material, fivefold repetition and the 75-move rule are automatic draws. There is no additional move cap. Release every piece and clear your fingers before finishing.
