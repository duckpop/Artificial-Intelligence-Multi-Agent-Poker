# Poker AI

## 0. In short

Four poker-playing agents that learn limit Texas hold'em at a shared four-player table in PettingZoo, each one trained against the level below it. Over 20,000 hands with the seats rotated, the two trained agents at the top won about 2 big blinds per hand, while the random player lost 2.8.

## 1. The problem

![The training ladder from Random up to High, the four agents seated at one limit hold'em table, and the score: average reward per hand with the seats rotated.](docs/images/overview.svg)

Poker is hard for a program in ways a board game isn't: the other players' cards are hidden, luck decides many single hands, and an agent only learns how good its choices were when the hand ends. With four players at the table it also faces several opponents at once. I wanted to see whether simple learning agents, each trained against weaker ones, would end up ranked in the right order when they all sit down together, and by how much.

## 2. What I built

Four agents of increasing skill, a script that trains them as a ladder, and a tournament script that seats any of them at one limit hold'em table and scores them.

- Four levels: Random, and Low, Medium and High, each seeing more detail of the game
- A training ladder: Low learns against three Random players, Medium against three Low, High against three Medium
- A promotion check: a newly trained agent replaces the saved one only if it wins at least 60% of 200 matches against it (with `--promote`)
- A tournament of any saved agents at one table, reporting each one's average reward per hand
- A deep Q-network trainer (two layers of 128, replay buffer, target network) that the tournament can load, not yet trained

## 3. How it works

![How each agent decides and learns: the observation becomes a short state description, a table of values for call, raise, fold and check picks the best legal move or explores, and after the hand the value of the last move moves toward the reward; the known gap in the state description is marked.](docs/images/how-it-learns.svg)

The table is PettingZoo's `texas_holdem_v4`, limit hold'em for four players, where every move is one of call, raise, fold or check and the reward at the end of a hand is the chips won or lost in big blinds. On its turn an agent describes the state in a few words (the betting round, the type of hand such as a pair or suited cards, and for Medium and High its seat), looks up a stored value for each of the four moves in that state, and plays the best legal one. With a small probability it explores a random legal move instead: 40% for Low, 25% for Medium and 12% for High at first, falling towards 1%.

When the hand ends, the value of the agent's last move moves a step towards the reward it got (a step of 0.2 for Low, 0.15 for Medium and 0.1 for High). That is closer to a multi-armed bandit than to full Q-learning: there is no look-ahead to later betting rounds. I chose a ladder so each level always trains against a fixed, known opponent rather than against copies of itself that keep changing.

There is a known gap, found while writing this README: the state description expects card names, but PettingZoo hands the agent a vector of 72 numbers, so every state falls into the same "pre-flop, unknown hand" bucket. The saved Low agent has 1 state and Medium and High have 3 (one per seat group), so what they learned is one preferred move per seat, not when a hand is worth playing.

## 4. Results

I ran the tournament with all four agents at one table, four times with the seats rotated so each agent played every seat: 4 × 500 games of 10 hands, 20,000 hands in all (`evaluate_tournament.py`, commands below). Rewards are in big blinds per hand; the confidence intervals are over the 2,000 games.

| What was measured | Result | Compared with |
|---|---|---|
| High: average reward per hand | +2.23 (95% CI +1.81 to +2.64) | 0, an even share at the table |
| Medium: average reward per hand | +2.07 (95% CI +1.65 to +2.50) | 0 |
| Low: average reward per hand | −1.52 (95% CI −1.92 to −1.12) | 0 |
| Random: average reward per hand | −2.78 (95% CI −2.86 to −2.70) | 0 |
| Games won (most chips after 10 hands) | High 38%, Medium 38%, Low 23%, Random 1% | 25% each if they were equal |

![Average reward per hand in big blinds for each agent, with 95% confidence intervals, over 2,000 games of 10 hands with the seats rotated.](docs/images/results.png)

The ladder ranks Random clearly last and Low clearly below the two upper levels, but High and Medium can't be told apart: their intervals overlap. A short run like the documented 10-game command swings a lot from one run to the next, so it can't rank them.

<!-- PICTURE NEEDED: a screenshot of the poker table during a hand, if a table view is added -->

## 5. What I learned and what's next

The biggest lesson was to check what an agent actually sees: the agents trained and ranked in a sensible order while ignoring their cards, so a sensible ranking alone didn't prove they had learned poker. Measuring with rotated seats and confidence intervals also mattered, since 10 games could put Low above Medium. Next: fix the state description to read PettingZoo's vector so the agents see their cards and the board, update every decision of the hand rather than only the last one, and train the deep Q-network to compare against the tables.

## Run it yourself

Tested with Python 3.14 in a fresh virtual environment:

```bash
python -m venv .venv && source .venv/bin/activate
pip install "pettingzoo==1.24.3" rlcard pygame numpy torch
```

Run the main program simulation (the four saved agents at one table, 10 games of 10 hands):

```bash
python evaluate_tournament.py --models "rule_models/low_final.pkl,rule_models/medium_final.pkl,rule_models/high_final.pkl,rule_models/random_final.pkl" --num_players 4 --games 10 --hands_per_game 10
```

Train the models. Each level also saves a checkpoint every fifth of its episodes. In a folder that already has saved agents, a new one replaces the saved one only with `--promote` and a win rate of at least 60%, so give a new `--save_dir` to train from scratch:

```bash
python train_rule_models.py --num_players 4 --roles low,medium,high,random --episodes 2000 --save_dir rule_models
```

The results above used the same tournament with `--games 500`, run four times with the `--models` list rotated by one seat each time.

### Options

`evaluate_tournament.py`: `--models` takes one path per seat (`.pkl` for these agents, `.pt` for a deep Q-network); a missing seat falls back to `--fallback` (`random`, `rule_low`, `rule_med` or `rule_high`). `--games` and `--hands_per_game` set the length, and `--labels` names the seats.

`train_rule_models.py`: `--episodes` per level, `--eval_games` and `--hands_per_game` for the promotion check, `--min_win_rate` (default 0.6) and `--promote` to replace a saved agent that the new one beats.

### Files

| File | What it is |
|---|---|
| `rule_models.py` | The agents: state description, value table, move choice and update |
| `train_rule_models.py` | The training ladder and the promotion check |
| `evaluate_tournament.py` | Seats saved agents at one table and scores them |
| `models.py`, `replay_buffer.py` | The deep Q-network trainer (not yet used for a saved agent) |
| `utils.py` | Reading PettingZoo's observations and legal moves |
| `rule_models/` | The saved Low, Medium, High and Random agents |
| `comannds.txt` | The two commands above |

## Built with

Python, PettingZoo, RLCard, NumPy, PyTorch, reinforcement learning (tabular and deep Q-learning)
