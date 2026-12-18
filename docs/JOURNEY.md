# How the Buckshot agent developed

| Stage | Question | Outcome | Next decision |
|---|---|---|---|
| 1. Prototype (January 3 to 6, 2026) | Can a DDQN learn the basic game? | Python rules with 2 lives and 4 shells; last-100 win rate against random play 56 % without items, 48 % with one item, 93 % with up to four items and a misuse penalty | Port to Unity |
| 2. Unity port (January 6 to 16) | How does the agent play the real game? | Unity scene, 20-number state and 7 actions over TCP, team reward table | Train faster than real time |
| 3. Training environment (January 19 to 21) | How to train on many games? | Python copy of the rules with 4 lives, rule-based opponents by level, imitation pre-training from a level 4 teacher | Stronger opponents |
| 4. Self-play (January 21 to 29) | How to keep improving? | League of past selves, win-rate-driven exploration and rollback; final checkpoint January 29 | Present |
| 5. Evaluation (December 2026) | How good is the final agent? | 98.7 % against random play, 62.5 % against shell counting, 30.0 % against counting with items; never uses glass, saw or handcuffs | Fix the turn rule for items, evaluate against item-using rules |

## 1. Prototype

The first notebook built the smallest version of the game in Python: two lives each, two live and two blank shells, and an opponent choosing actions at random.
Rewards were simple (+2 for hitting the opponent, -2 for shooting yourself with a live shell, +1.5 for a safe blank, and a game-end bonus).
Adding items step by step and penalising the use of items one does not hold raised the last-100 win rate to 93 %.

## 2. Unity

The team moved the game into Unity and connected the agent through a socket: Unity sends the state as 20 comma-separated numbers and receives an action index.
The reward table was expanded per item, with large penalties for illegal item use.

## 3. A training environment

Training through Unity frames was too slow, so the rules were copied into a Python environment that plays thousands of games a minute.
Opponents came in levels, from random to rule-based, and an imitation step first taught the network to copy a level 4 rule player.

## 4. Self-play

The final stage trained against a league of earlier versions of itself, raising exploration when the win rate against a fixed level 5 rule player fell and rolling back to the best model after repeated drops.

## 5. Looking back

For this write-up I played the final checkpoint against fixed opponents.
It beats random play almost always but loses most games to a short rule that uses the magnifying glass, and it never uses the glass, saw or handcuffs itself.
Comparing the Python environment with the team's rule sheet explains this: in the training environment most items end the turn, so the saw arms the opponent's shot and beer and cigarettes cost a turn, while the magnifying glass, the one item that keeps the turn, earns +3 against +10 to +15 for shooting.
The agent learned to avoid items because, in its environment, they were mostly bad.
