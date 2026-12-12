"""Export one example layout per evaluation mode to figures/layouts/layouts.json.

The notebook draws the layouts from this cell grid as vector graphics, so they stay sharp at any size.
Needs minigrid, so run it with the project env (the notebook kernel does not have it):

    conda run -n state_entropy_robust_rl python render_layouts.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Minigrid_robust_ent/rl-starter-files/rl-starter-files/scripts"))
from utils.custom_env import EmptyEnv  # noqa: E402

# mode -> (blocked id, extra kwargs), same mapping as eval_tasks in experiment.json
MODES = {
    "nominal": (False, {}),
    "wall": (1, {}),
    "elbow": (2, {}),
    "random_blocks": (3, {}),
    "reward_shift": (4, {}),
    "wall_random": (5, {}),
    "random_blocks_10": (6, {"num_blocks": 10}),
    "random_blocks_15": (6, {"num_blocks": 15}),
    "random_blocks_20": (6, {"num_blocks": 20}),
    "reward_corners": (7, {}),
    "rooms": (8, {}),
    "maze_small": (9, {}),
}
LAYOUT_SEED = 3
CODES = {None: 0, "wall": 1, "goal": 2}  # cell codes in the exported grid

layouts = {}
for mode, (blocked, kw) in MODES.items():
    env = EmptyEnv(blocked=blocked, **kw)
    env.reset(seed=LAYOUT_SEED)
    grid = [[CODES[getattr(env.grid.get(x, y), "type", None)] for x in range(env.width)]
            for y in range(env.height)]  # grid[row][col], row 0 at the top
    layouts[mode] = {"grid": grid, "agent_pos": [int(v) for v in env.agent_pos], "agent_dir": int(env.agent_dir)}
    env.close()

out = HERE / "figures" / "layouts"
out.mkdir(parents=True, exist_ok=True)
(out / "layouts.json").write_text(json.dumps(layouts))
print(f"wrote {len(layouts)} layouts to {out / 'layouts.json'}")
