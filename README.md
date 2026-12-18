<div align="center">

# 🔫 BuckShotRL3

### Teaching a Dueling Double DQN to play a hidden-information shotgun game, then testing what it really learned

<img src="https://img.shields.io/badge/Unity-6.3%20LTS-000000?style=for-the-badge&logo=unity&logoColor=white" alt="Unity 6.3 LTS"> <img src="https://img.shields.io/badge/PyTorch-Dueling%20Double%20DQN-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch Dueling Double DQN"> <img src="https://img.shields.io/badge/Prometheus-AI%20club-7C3AED?style=for-the-badge" alt="Prometheus AI club">

[Team repository](https://github.com/hnuu785/BuckShotRL3) &nbsp;|&nbsp; [Agent spec](docs/AGENT_SPEC.md) &nbsp;|&nbsp; [Journey](docs/JOURNEY.md)

</div>

| 🎯 Problem | 🛠️ What I built | 📈 Result |
|:--|:--|:--|
| A small game with hidden shell order, known counts and items that trade resources for information, tempo or damage | Team project: a Python copy of the rules for fast training, a DQN agent, and a socket bridge to the Unity game; my part was on the training side plus the evaluation | Beats a random player **98.7 %**, a shell-counting player **62.5 %**<br>Loses to counting plus items (**30.0 %**)<br>Never uses magnifier, saw or handcuffs |

| | |
|---|---|
| Context | Prometheus (university AI club), project team 7 "성재네 초밥집", January 2026 |
| Team repository | [hnuu785/BuckShotRL3](https://github.com/hnuu785/BuckShotRL3) (Unity game, socket bridge, agent) |
| My role | Team member on the Python training side; the evaluation in `eval/` is mine (December 2026) |
| Stack | Unity 6.3 LTS, C#, Python, PyTorch |

## 📌 Overview

A Prometheus club team project: a Unity version of the turn-based game Buckshot Roulette, and a Dueling Double DQN agent in Python that plays it through a TCP socket.
Each turn the game sends a 20-number state (shells left, live and blank counts, lives, both players' items, gun damage, what the magnifying glass revealed, handcuff status) and the agent answers with one of seven actions: shoot yourself, shoot the opponent, or use one of five items.

This is my fork of the team repository ([hnuu785/BuckShotRL3](https://github.com/hnuu785/BuckShotRL3)); the Unity project and the agent code there are the team's, committed by hnuu785.
What this fork adds is an evaluation of the final trained agent: it wins **98.7 %** of games against a random opponent, but only **30.0 %** against a five-line rule that uses the magnifying glass and cigarettes, because it learned to almost never use items.

## 💡 Why this exists

> 🎲 *Two live shells, one blank, a magnifying glass in your hand. Do you look, or shoot?*

Buckshot Roulette has hidden information and real decisions: the order of the shells is hidden but the counts are known, and items trade a resource for information (magnifying glass), tempo (handcuffs) or damage (saw).

That makes it the right size for learning reinforcement learning end to end: **define the state, shape the rewards, connect a learner to a game engine, and see whether the agent finds the strategy a human would**.

**The question:** after training, does the agent play well, and does it actually use its items?

## 🏗️ Architecture

```mermaid
%%{init: {"htmlLabels": false}}%%
flowchart LR
    subgraph U["🎮 Unity"]
        G["🃏 Game rules and scene"]:::hw --> SK["🔌 Socket server"]:::hw
    end
    SK -->|"20-number state"| A["🧠 Agent<br/>Dueling Double DQN"]:::ai
    A -->|"action 0 to 6"| SK
    subgraph T["🐍 Training in Python"]
        E["♻️ Python copy of the rules"]:::rule --> RB[("🗃️ Replay buffer")]:::store
        RB --> Q["🧮 Online and target networks"]:::ai
        OP["🤺 Opponents: random,<br/>rule levels, past selves"]:::input --> E
    end
    Q -.->|"weights"| A
    classDef input fill:#FFF3E0,stroke:#FB8C00,stroke-width:2px,color:#E65100
    classDef ai fill:#EDE7F6,stroke:#7E57C2,stroke-width:2px,color:#4527A0
    classDef rule fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef store fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef out fill:#FCE4EC,stroke:#D81B60,stroke-width:2px,color:#880E4F
    classDef warn fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    classDef hw fill:#ECEFF1,stroke:#546E7A,stroke-width:2px,color:#263238
```

## 🧭 Design decisions

| Decision | Alternative we rejected | Why |
|---|---|---|
| Dueling Double DQN | Plain DQN or policy gradient | Seven discrete actions; dueling separates "how good is this state" from "which action", double DQN reduces over-estimated values |
| 20-number state from Unity over TCP | Learn from screen images | The game state is small and exact; pixels would only add noise |
| A Python copy of the rules for training, Unity for play | Train through Unity | Thousands of games per minute in Python instead of real-time frames |
| Immediate shaped rewards per action (hits, safe blanks, useful items) and large penalties for using an item you do not hold | Win or loss only | Games are short but sparse rewards made early learning slow |
| Opponents from random to rule-based levels, then self-play with rollback | Self-play from the start | A curriculum keeps the agent from learning only against itself |

The full state, action and reward tables are in [docs/AGENT_SPEC.md](docs/AGENT_SPEC.md).

## 🚀 Quick start

See the team instructions in [docs/AGENT_SPEC.md](docs/AGENT_SPEC.md): open the Unity project, then

    pip install torch numpy matplotlib
    python Agent/agent.py

The evaluation needs the team's Python training environment and the final checkpoint, which are not in the repository:

    python eval/agent_vs_rules.py --env-dir path/to/training_env --model-dir Agent --checkpoint path/to/buckshot_eval --games 2000

## 📊 Evaluation

> [!IMPORTANT]
> Over 2,000 games per pairing the agent beats random play (**98.7 %**) and a shell-counting rule (**62.5 %**), but loses to a rule that also uses items (**30.0 %**). It never learned to use the magnifier, saw or handcuffs.

### What training reported

The early prototype trained against an opponent that picks any of the seven actions at random.
Its win rate over the last 100 of 10,000 games rose from 56 % with no items, to 48 % with one item each, to 93 % with up to four items and a penalty for using an item one does not have.
A random opponent that keeps using items it does not hold loses its turn every time, so these numbers say how well the agent beats a confused opponent, not how well it plays.

### The final agent against fixed opponents

`eval/agent_vs_rules.py` loads the final checkpoint (January 29, 2026) and plays 2,000 games against each opponent, half moving first and half second, with no exploration.
The two rule opponents are deliberately simple: "counting" shoots the opponent when at least half the remaining shells are live and itself otherwise; "counting with items" adds three obvious item uses (cigarette when hurt, magnifying glass when the next shell is unknown, then act on what it showed).

| Row player wins against | Random action | Random legal action | Counting, no items | Counting with items |
|---|---|---|---|---|
| **Trained agent** | **98.7 %** | **93.1 %** | **62.5 %** | **30.0 %** |
| Random legal action | 53.2 % | 49.1 % | 16.0 % | 3.0 % |
| Counting, no items | 90.8 % | 85.1 % | 50.1 % | 21.4 % |
| Counting with items | 98.6 % | 96.2 % | 78.1 % | 50.0 % |

The diagonal sits at about 50 %, so the seat assignment is fair.
The trained agent is clearly better than chance and better than shell counting alone, but a rule that uses the magnifying glass beats it in 70 % of games.

Its action mix against that rule explains why: shoot the opponent 77.5 %, shoot itself 20.8 %, cigarette 1.5 %, beer 0.2 %, and **never** the magnifying glass, saw or handcuffs.
It never tried to use an item it did not hold, so it learned the penalties; it did not learn what items are for.

### Why it avoids items

Reading the Python training environment against the team's rule sheet shows a rule difference.
In the team's rule sheet, items are used before shooting within the same turn (saw then shoot, handcuffs then shoot); in the training environment, using the beer, cigarette, saw or handcuffs ends the turn.
With that rule the saw is harmful: the doubled damage stays on the gun and the **opponent** fires the next shot.
Beer and cigarettes cost a whole turn.
Only the magnifying glass keeps the turn, and its reward (+3) is small next to the shot rewards (+10 for a live hit on the opponent, +15 for a blank at yourself), so the agent never found that looking first pays.
The agent learned the environment it was given, and that environment made most items a bad deal.

### Limitations

- The rule opponents are hand-written baselines, not strong players; a search-based player would be the real reference.
- Evaluation uses the Python copy of the rules; I did not check whether the Unity game ends the turn after items in the same way.

## 🔭 What came next

1. Make item use keep the turn in the training environment, as in the rule sheet, and check the saw's damage reset.
2. Add the counting-with-items rule to the opponent pool and to the evaluation, so progress is measured against a player that uses items.
3. Reward outcomes (lives taken and lost, win or loss) more and item use itself less, so that item value has to be learned from its effect.
4. Report win rate against fixed opponents during training instead of the moving average against the training opponent.

## 🗂️ Repository layout

| Path | Contents |
|---|---|
| `Assets/`, `Packages/`, `ProjectSettings/` | Unity project (team) |
| `Agent/` | Python agent, Dueling Double DQN, socket client (team) |
| `docs/AGENT_SPEC.md` | The team's state, action and reward specification and setup notes |
| `eval/agent_vs_rules.py` | Final agent against random and rule-based opponents, with its result file |
| `docs/JOURNEY.md` | How the agent developed |

## 🧠 What I learned

An agent's win rate means little until it is measured against an opponent that plays sensibly; 98.7 % against random play and 30 % against a five-line rule describe the same agent.
When an agent ignores part of the action space, the first suspect is the environment's rules and rewards, not the network.
