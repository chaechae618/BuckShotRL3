"""The final Buckshot agent against random and rule-based opponents.

Written for the December 2026 write-up. It needs two things that are not in this
fork: the team's Python training environment (game_env.py, the fast Python copy
of the Unity rules used for training) and the final checkpoint (buckshot_eval,
January 29, 2026). The network class comes from Agent/model.py.

Every pair plays N games, half with the row player moving first (BLUE) and half
second (RED). The trained agent plays greedily (no exploration) on the
BLUE-perspective state the training code used.

    python eval/agent_vs_rules.py --env-dir path/to/training_env --model-dir Agent \
        --checkpoint path/to/buckshot_eval --games 2000 --out eval/agent_vs_rules_result.txt
"""
import argparse
import importlib.util
import os
import random
import sys
from collections import Counter

import numpy as np
import torch as T

ap = argparse.ArgumentParser()
ap.add_argument("--env-dir", required=True)      # folder with the team's game_env file
ap.add_argument("--env-file", default="game_env.py")
ap.add_argument("--model-dir", required=True)    # BuckShotRL3/Agent, for DuelingDeepQNetwork
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--games", type=int, default=2000)
ap.add_argument("--out", default=None)
args = ap.parse_args()

spec = importlib.util.spec_from_file_location("game_env", os.path.join(args.env_dir, args.env_file))
game_env = importlib.util.module_from_spec(spec)
spec.loader.exec_module(game_env)
sys.path.insert(0, args.model_dir)
from model import DuelingDeepQNetwork  # noqa: E402

GameEnvironment, Player = game_env.GameEnvironment, game_env.Player
NAMES = ["ShootSelf", "ShootOther", "Drink", "MagGlass", "Cigar", "Knife", "Handcuffs"]
ITEM_OF = {2: "Drink", 3: "MagGlass", 4: "Cigar", 5: "Knife", 6: "Handcuffs"}

net = DuelingDeepQNetwork(0.0, [20], 7, ".", "x")
net.load_state_dict(T.load(args.checkpoint, map_location="cpu"))
net.eval()


def trained(env):
    s = T.tensor(np.array([env.preprocess_state(None)]), dtype=T.float)
    with T.no_grad():
        _, a = net(s)
    return int(T.argmax(a).item())


def random_any(env):  # the opponent of the team's prototype notebook
    return random.randrange(7)


def legal(env):
    items = env._get_current_player_items()
    acts = [0, 1] + [a for a, it in ITEM_OF.items() if items[it] > 0]
    return acts


def random_legal(env):
    return random.choice(legal(env))


def counting(env):
    """No items. Shoot the opponent when live rounds are at least half, else yourself."""
    if env.bullet_knowledge == 1:
        return 1
    if env.bullet_knowledge == 0:
        return 0
    live = sum(1 for r in env.rounds if r == game_env.RoundType.LIVE)
    return 1 if live * 2 >= len(env.rounds) else 0


def counting_items(env):
    """Counting rule plus the obvious item uses: glass when unsure, knife before a known live shot."""
    items = env._get_current_player_items()
    me_hp = env.blue_lives if env.current_turn == Player.BLUE else env.red_lives
    if items["Cigar"] > 0 and me_hp < env.max_hp:
        return 4
    if env.bullet_knowledge == -1 and items["MagGlass"] > 0 and len(env.rounds) > 1:
        return 3
    return counting(env)


def play(agent_seat, agent, opponent, stats):
    env = GameEnvironment()
    env.reset()
    pending_knife = None
    for _ in range(500):
        mover = env.current_turn
        act = agent(env) if mover == agent_seat else opponent(env)
        if mover == agent_seat:
            stats["actions"][NAMES[act]] += 1
            items = env._get_current_player_items()
            if act in ITEM_OF and items[ITEM_OF[act]] == 0:
                stats["invalid"] += 1
            if act == 5 and items["Knife"] > 0 and not env.is_sawed:
                pending_knife = True
        _, _, done, _ = env.step(act)
        if pending_knife and env.current_turn != agent_seat:
            stats["knife_passes_turn"] += 1
            pending_knife = None
        if done:
            agent_lives = env.blue_lives if agent_seat == Player.BLUE else env.red_lives
            return "win" if agent_lives > 0 else "loss"
    return "stuck"


OPPONENTS = [("random action (prototype opponent)", random_any),
             ("random legal action", random_legal),
             ("counting rule, no items", counting),
             ("counting rule with items", counting_items)]
AGENTS = [("trained agent", trained), ("random legal action", random_legal),
          ("counting rule, no items", counting), ("counting rule with items", counting_items)]

random.seed(0)
np.random.seed(0)
lines = [f"Buckshot agent evaluation, {args.games} games per pair, half as first mover (BLUE), half second (RED)",
         f"checkpoint: {os.path.basename(args.checkpoint)}", ""]
header = f"{'player':<28}" + "".join(f"{n[:26]:>28}" for n, _ in OPPONENTS)
lines.append("win rate of the row player against the column opponent")
lines.append(header)
trained_stats = None
for aname, agent in AGENTS:
    row = f"{aname:<28}"
    for oname, opp in OPPONENTS:
        stats = {"actions": Counter(), "invalid": 0, "knife_passes_turn": 0}
        res = Counter()
        for g in range(args.games):
            seat = Player.BLUE if g % 2 == 0 else Player.RED
            res[play(seat, agent, opp, stats)] += 1
        row += f"{100 * res['win'] / args.games:>22.1f}%" + (f" st{res['stuck']:>3}" if res["stuck"] else "     ")
        if aname == "trained agent" and oname.startswith("counting rule with"):
            trained_stats = (stats, res)
    lines.append(row)

stats, res = trained_stats
total = sum(stats["actions"].values())
lines += ["", "trained agent against the counting rule with items:",
          "  action share: " + ", ".join(f"{k} {100 * v / total:.1f}%" for k, v in stats["actions"].most_common()),
          f"  actions on items it does not hold: {stats['invalid']} of {total}",
          f"  knife uses that passed the turn (the doubled shot goes to the opponent): {stats['knife_passes_turn']}",
          f"  games cut at 500 steps: {res['stuck']}"]
text = "\n".join(lines)
print(text)
if args.out:
    open(args.out, "w", encoding="utf-8").write(text + "\n")
