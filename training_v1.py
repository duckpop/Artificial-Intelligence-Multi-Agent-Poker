#!/usr/bin/env python3
"""
Train rule-based models for levels: random, low, medium, high.

Behavior (updated):
 - For each role in roles (default: low,medium,high,random) spawn a thread that trains a model for that role.
 - After training a role's model, the script will compare the newly trained "challenger" model
   against the existing incumbent (<role>_final.pkl) using head-to-head matches.
 - The challenger replaces the incumbent only if it wins above the specified minimum win rate
   (default 0.60) over a number of matches (default 200 matches of 10 hands each).
 - If no incumbent exists, the challenger is saved as the incumbent automatically.
 - Random role still saved as a non-trainable random policy.

Usage example:
  python train_rule_models.py --num_players 4 --roles low,medium,high,random --episodes 2000 \
    --save_dir rule_models --eval_games 200 --hands_per_game 10 --min_win_rate 0.6 --promote

Note:
 - Comparison (evaluation) runs locally inside each role's training thread after training completes.
 - This avoids saving a final model that performs worse than the previous incumbent.
"""
import argparse
import threading
import os
import time
import random
from pettingzoo.classic import texas_holdem_v4
from rule_models import TrainableRuleAgent, LowLevelAgent, MidLevelAgent, HighLevelAgent, RandomAgent
from utils import get_obs_and_mask, normalize_last
import numpy as np
import pathlib
from collections import defaultdict

ROLE_OPPONENT_MAP = {
    'low': 'random',
    'medium': 'low',
    'high': 'medium',
    'random': 'random',
}

def make_policy_for_role(role, train=False):
    role = role.lower()
    if role == 'random':
        return RandomAgent(train)
    if role == 'low':
        return LowLevelAgent(train)
    if role == 'medium':
        return MidLevelAgent(train)
    if role == 'high':
        return HighLevelAgent(train)
    return RandomAgent(train)

# -------------- Evaluation helper (compare challenger vs incumbent) --------------
def infer_label_from_path(path):
    if not path:
        return None
    name = os.path.basename(path).lower()
    if "random" in name:
        return "random"
    if "low" in name:
        return "low"
    if "med" in name or "medium" in name:
        return "medium"
    if "high" in name:
        return "high"
    return pathlib.Path(name).stem

def load_rule_agent_from_path(path, train=False):
    """
    Load a TrainableRuleAgent from a .pkl file. Returns the agent instance.
    """
    if not path or not os.path.exists(path):
        return None
    agent = TrainableRuleAgent.load(path, train=train)
    return agent

def build_fallback_agent(fallback, train=False):
    """
    Build a non-file-based agent for filling remaining seats during evaluation.
    """
    fb = (fallback or "rule_med").lower()
    if fb == 'random':
        return RandomAgent(train)
    if fb.startswith('rule'):
        level = fb.split('_')[-1] if '_' in fb else 'med'
        if level in ('low',):
            return LowLevelAgent(train)
        elif level in ('med','medium'):
            return MidLevelAgent(train)
        else:
            return HighLevelAgent(train)
    return RandomAgent(train)

def play_match(challenger_agent, incumbent_agent, num_players, hands_per_game, fallback_policy, device=None, delay=0.0):
    """
    Play a single match of hands_per_game hands. challenger_agent and incumbent_agent are
    TrainableRuleAgent (or compatible) instances placed into rotating seats.
    Returns tuple (challenger_total, incumbent_total) for that match.
    The function will create its own env and assign agents to seats.
    """
    env = texas_holdem_v4.env(num_players=num_players)
    env.reset()
    agents = env.possible_agents
    n = len(agents)
    # pick seats randomly for challenger/incumbent to reduce positional bias within a match
    challenger_seat = random.randrange(n)
    incumbent_seat = (challenger_seat + n//2) % n
    if incumbent_seat == challenger_seat:
        incumbent_seat = (incumbent_seat + 1) % n

    # Build seat_agents map for this match
    seat_agents = {}
    for idx, a in enumerate(agents):
        if idx == challenger_seat:
            seat_agents[a] = {'type': 'rule', 'obj': challenger_agent, 'label': 'challenger'}
        elif idx == incumbent_seat:
            seat_agents[a] = {'type': 'rule', 'obj': incumbent_agent, 'label': 'incumbent'}
        else:
            # fill with fallback policy instances (non-trainable)
            seat_agents[a] = {'type': 'rule', 'obj': build_fallback_agent(fallback_policy, train=False), 'label': f'opp_{idx}'}

    challenger_total = 0.0
    incumbent_total = 0.0

    for _hand in range(hands_per_game):
        env.reset()
        done_flags = {a: False for a in agents}
        hand_rewards = defaultdict(float)

        while True:
            for a in env.agent_iter():
                obs, reward, done, info = normalize_last(env)
                hand_rewards[seat_agents[a]['label']] += float(reward)

                obs_vec, mask = get_obs_and_mask(obs)
                seat = seat_agents[a]
                # Give learning agents observe_reward for their previous action (they may ignore if not trainable)
                try:
                    if hasattr(seat['obj'], 'observe_reward'):
                        seat['obj'].observe_reward(env, a, reward, done)
                except Exception:
                    pass

                if done:
                    action = None
                else:
                    action = seat['obj'].select_action(env, a, obs, mask)

                env.step(action)

                if delay > 0:
                    time.sleep(delay)

                if done:
                    done_flags[a] = True

            if all(done_flags.values()):
                break

        # accumulate totals
        challenger_total += hand_rewards['challenger']
        incumbent_total += hand_rewards['incumbent']

    return challenger_total, incumbent_total

def evaluate_challenger_vs_incumbent(challenger_path, incumbent_path, num_players, eval_games, hands_per_game, fallback_policy, min_win_rate=0.6, delay=0.0):
    """
    Loads challenger and incumbent agents from given paths (.pkl). If incumbent_path
    does not exist, challenger is considered better by default (and should be promoted).
    Returns (win_rate, challenger_total_all, incumbent_total_all, promote_bool)
    """
    # Load challenger agent
    challenger_agent = load_rule_agent_from_path(challenger_path, train=False)
    if challenger_agent is None:
        raise FileNotFoundError("Challenger model not found or failed to load: " + str(challenger_path))

    # If no incumbent, auto-promote (return True)
    if not incumbent_path or not os.path.exists(incumbent_path):
        # sum totals quickly by playing matches against fallback opponents to sanity-check
        # but treat as auto-promote
        return 1.0, None, None, True

    incumbent_agent = load_rule_agent_from_path(incumbent_path, train=False)
    if incumbent_agent is None:
        return 1.0, None, None, True

    wins = 0.0
    ties = 0
    challenger_total_all = 0.0
    incumbent_total_all = 0.0

    for g in range(eval_games):
        ch_total, in_total = play_match(challenger_agent, incumbent_agent, num_players, hands_per_game, fallback_policy, delay=delay)
        challenger_total_all += ch_total
        incumbent_total_all += in_total
        if ch_total > in_total:
            wins += 1.0
        elif ch_total == in_total:
            ties += 1
            wins += 0.5  # count ties as half-win
        # else incumbent wins; no increment

    win_rate = wins / eval_games
    promote = win_rate >= min_win_rate
    return win_rate, challenger_total_all, incumbent_total_all, promote

# -------------- Training per-role (modified) --------------
def train_role(role, num_players, episodes, save_dir, device=None, seed=0, eval_games=200, hands_per_game=10, min_win_rate=0.6, promote=False, delay=0.0, fallback_policy='rule_med'):
    """
    Train a role. After training, compare challenger vs incumbent and promote if above min_win_rate.
    """
    np.random.seed(seed)
    random.seed(seed + 7)
    role = role.lower()
    if role not in ROLE_OPPONENT_MAP:
        raise ValueError("Unknown role: " + role)

    # Prepare save paths
    final_path = os.path.join(save_dir, f"{role}_final.pkl")
    candidate_path = os.path.join(save_dir, f"{role}_candidate.pkl")

    if role == 'random':
        # save a random policy file (no training)
        pol = RandomAgent(train=False)
        pol.save(final_path)
        print(f"[{role}] saved random policy to {final_path}")
        return

    # opponents role
    opp_role = ROLE_OPPONENT_MAP[role]

    env = texas_holdem_v4.env(num_players=num_players)
    env.reset()
    agents = env.possible_agents
    target_name = agents[0]  # we'll train seat 0 for simplicity
    obs_sample = env.observe(target_name)
    obs_vec, _ = get_obs_and_mask(obs_sample)

    # create target trainable agent (challenger)
    target = make_policy_for_role(role, train=True)

    # create fixed opponent policies (non-trainable)
    opponent_policies = []
    for i in range(len(agents)):
        if i == 0:
            opponent_policies.append(target)
        else:
            opponent_policies.append(make_policy_for_role(opp_role, train=False))

    print(f"[{role}] training started vs opponents: {opp_role}. Episodes: {episodes}")

    for ep in range(1, episodes+1):
        env.reset()
        done_flags = {a: False for a in agents}
        while True:
            for a in env.agent_iter():
                obs, reward, done, info = normalize_last(env)
                idx = agents.index(a)
                pol = opponent_policies[idx]
                obs_vec, mask = get_obs_and_mask(obs)

                # call observe_reward for learning agents (reward is for PREVIOUS action)
                try:
                    pol.observe_reward(env, a, reward, done)
                except Exception:
                    pass

                # choose action: if done -> None
                if done:
                    action = None
                else:
                    action = pol.select_action(env, a, obs, mask)

                env.step(action)

                if done:
                    done_flags[a] = True

            if all(done_flags.values()):
                break

        # optional logging and checkpointing
        if ep % max(1, episodes//5) == 0:
            path = os.path.join(save_dir, f"{role}_ep{ep}.pkl")
            target.save(path)
            print(f"[{role}] saved checkpoint {path}")

    # Save challenger as candidate (do not immediately overwrite incumbent)
    target.save(candidate_path)
    print(f"[{role}] training complete. Candidate saved to {candidate_path}")

    # Compare candidate vs incumbent
    if not os.path.exists(final_path):
        # no incumbent: promote candidate to final immediately
        os.replace(candidate_path, final_path)
        print(f"[{role}] No incumbent found. Candidate promoted to incumbent at {final_path}")
        return

    print(f"[{role}] Evaluating candidate vs incumbent ({final_path}) with {eval_games} matches Ã— {hands_per_game} hands...")
    win_rate, ch_total_all, in_total_all, should_promote = evaluate_challenger_vs_incumbent(
        candidate_path, final_path, num_players, eval_games, hands_per_game, fallback_policy, min_win_rate=min_win_rate, delay=delay
    )

    print(f"[{role}] Evaluation complete. Challenger win rate = {win_rate:.4f} (threshold {min_win_rate:.2f})")
    if should_promote:
        if promote:
            # backup incumbent then replace
            backup = final_path + ".bak"
            try:
                os.replace(final_path, backup)
                os.replace(candidate_path, final_path)
                print(f"[{role}] Challenger promoted. Old incumbent backed up at {backup}")
            except Exception as e:
                print(f"[{role}] Promotion failed: {e}. Candidate retained at {candidate_path}")
        else:
            # auto-promote even if --promote not set? We choose to promote only if user asked.
            print(f"[{role}] Challenger exceeded threshold but --promote not set. Candidate left at {candidate_path}")
    else:
        # Challenger did not beat incumbent: keep incumbent, optionally keep candidate for inspection
        discard_path = os.path.join(save_dir, f"{role}_candidate_rejected.pkl")
        try:
            os.replace(candidate_path, discard_path)
            print(f"[{role}] Challenger did not meet threshold. Candidate moved to {discard_path}")
        except Exception:
            print(f"[{role}] Candidate did not meet threshold and could not be moved; path: {candidate_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_players', type=int, default=4)
    parser.add_argument('--roles', type=str, default='low,medium,high,random',
                        help='Comma-separated roles to train')
    parser.add_argument('--episodes', type=int, default=1000, help='episodes per role (hands)')
    parser.add_argument('--save_dir', type=str, default='rule_models')
    parser.add_argument('--eval_games', type=int, default=200, help='Matches to evaluate challenger vs incumbent')
    parser.add_argument('--hands_per_game', type=int, default=10, help='Hands per match during evaluation')
    parser.add_argument('--min_win_rate', type=float, default=0.6, help='Minimum win rate required to promote challenger')
    parser.add_argument('--promote', action='store_true', help='If set, automatically replace incumbent with challenger when threshold met')
    parser.add_argument('--delay', type=float, default=0.0, help='Optional per-step delay during evaluation (for readability)')
    parser.add_argument('--fallback', type=str, default='rule_med', help='Policy to fill other seats during evaluation')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    roles = [r.strip().lower() for r in args.roles.split(',') if r.strip()]

    threads = []
    for i, role in enumerate(roles):
        t = threading.Thread(target=train_role, args=(
            role, args.num_players, args.episodes, args.save_dir, None, i*13,
            args.eval_games, args.hands_per_game, args.min_win_rate, args.promote, args.delay, args.fallback
        ), daemon=True)
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    print("All rule models trained and processed.")

if __name__ == '__main__':
    main()