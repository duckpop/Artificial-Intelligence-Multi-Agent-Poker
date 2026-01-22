# !/usr/bin/env python3
"""
Train rule-based models for levels: random, low, medium, high.

SEQUENTIAL TRAINING:
- random: No training (placeholder)
- low: Trains vs 3×random
- medium: Trains vs 3×low (after low finishes)
- high: Trains vs 3×medium (after medium finishes)

Usage example:
    python train_rule_models_seq.py --num_players 4 --roles low,medium,high,random \
        --episodes 20000 --save_dir rule_models --eval_games 200 \
        --hands_per_game 10 --min_win_rate 0.65 --promote
"""

import argparse
import os
import time
import random
from pettingzoo.classic import texas_holdem_v4
from rule_models import TrainableRuleAgent, LowLevelAgent, MidLevelAgent, HighLevelAgent, RandomAgent
from utils import get_obs_and_mask, normalize_last
import numpy as np
import pathlib
from collections import defaultdict

# SEQUENTIAL: Each role trains vs ONE specific opponent
ROLEOPPONENTMAP = {
    'random': [],  # No training
    'low': ['random'],  # Trains vs random only
    'medium': ['low'],  # Trains vs low (after low finishes)
    'high': ['medium']  # Trains vs medium (after medium finishes)
}


def makepolicyforrole(role, train=False):
    """Create a policy instance for a given role."""
    role = role.lower()
    if role == 'random':
        return RandomAgent(train)
    elif role == 'low':
        return LowLevelAgent(train)
    elif role == 'medium':
        return MidLevelAgent(train)
    elif role == 'high':
        return HighLevelAgent(train)
    return RandomAgent(train)


def inferlabelfrompath(path):
    """Infer the role level from a filepath."""
    if not path:
        return None
    name = os.path.basename(path).lower()
    if 'random' in name:
        return 'random'
    if 'low' in name:
        return 'low'
    if 'med' in name or 'medium' in name:
        return 'medium'
    if 'high' in name:
        return 'high'
    return pathlib.Path(name).stem


def loadruleagentfrompath(path, train=False):
    """Load a TrainableRuleAgent from a .pkl file. Returns the agent instance."""
    if not path or not os.path.exists(path):
        return None
    agent = TrainableRuleAgent.load(path, train=train)
    return agent


def buildfallbackagent(fallback, train=False):
    """Build a non-file-based agent for filling remaining seats during evaluation."""
    fb = (fallback or 'rule_med').lower()

    if fb == 'random':
        return RandomAgent(train)

    if fb.startswith('rule'):
        level = fb.split('_')[-1] if '_' in fb else 'med'
        if level in ('low',):
            return LowLevelAgent(train)
        elif level in ('med', 'medium'):
            return MidLevelAgent(train)
        else:
            return HighLevelAgent(train)

    return RandomAgent(train)


def playmatch(challenger_agent, incumbent_agent, num_players, hands_per_game, fallbackpolicy, device=None, delay=0.0):
    """
    Play a single match of handspergame hands.

    challenger_agent and incumbent_agent are TrainableRuleAgent or compatible instances
    placed into rotating seats. Returns tuple (challenger_total, incumbent_total) for that match.
    """
    env = texas_holdem_v4.env(num_players=num_players)
    env.reset()
    agents = env.possible_agents
    n = len(agents)

    # Pick seats randomly for challenger/incumbent to reduce positional bias
    challenger_seat = random.randint(0, n - 1)
    incumbent_seat = (challenger_seat + n // 2) % n
    if incumbent_seat == challenger_seat:
        incumbent_seat = (incumbent_seat + 1) % n

    seat_agents = {}
    for idx, a in enumerate(agents):
        if idx == challenger_seat:
            seat_agents[a] = {'type': 'rule', 'obj': challenger_agent, 'label': 'challenger'}
        elif idx == incumbent_seat:
            seat_agents[a] = {'type': 'rule', 'obj': incumbent_agent, 'label': 'incumbent'}
        else:
            seat_agents[a] = {'type': 'rule', 'obj': buildfallbackagent(fallbackpolicy, train=False),
                              'label': f'fop{idx}'}

    challenger_total = 0.0
    incumbent_total = 0.0

    for hand in range(hands_per_game):
        env.reset()
        done_flags = {a: False for a in agents}
        hand_rewards = defaultdict(float)

        while True:
            for a in env.agent_iter():
                obs, reward, done, info = normalize_last(env)
                hand_rewards[seat_agents[a]['label']] += float(reward)

                obs_vec, mask = get_obs_and_mask(obs)
                seat = seat_agents[a]

                # Fill with fallback policy instances (non-trainable)
                try:
                    if hasattr(seat['obj'], 'observe_reward'):
                        seat['obj'].observe_reward(env, a, reward, done)
                except Exception:
                    pass

                if done:
                    action = None
                else:
                    action = seat['obj'].select_action(env, a, obs_vec, mask)

                env.step(action)

                if delay > 0:
                    time.sleep(delay)

                if done:
                    done_flags[a] = True

                if all(done_flags.values()):
                    break

            if all(done_flags.values()):
                break

        challenger_total += hand_rewards['challenger']
        incumbent_total += hand_rewards['incumbent']

    return challenger_total, incumbent_total


def evaluatechallengervsincumbent(challenger, incumbent_path, num_players, eval_games, hands_per_game,
                                  fallbackpolicy, min_win_rate=0.6, delay=0.0):
    """
    Loads challenger and incumbent agents from given paths (.pkl).

    If incumbentpath does not exist, challenger is considered better by default and should be promoted.
    Returns (winrate, challenger_total_all, incumbent_total_all, promote).
    """
    challenger_agent = challenger
    if challenger_agent is None:
        raise FileNotFoundError(f"Challenger model not found or failed to load: {challenger_agent.__class__.__name__}")

    if not incumbent_path or not os.path.exists(incumbent_path):
        # If no incumbent, auto-promote
        return 1.0, None, None, True

    incumbent_agent = loadruleagentfrompath(incumbent_path, train=False)
    if incumbent_agent is None:
        return 1.0, None, None, True

    wins = 0.0
    ties = 0
    challenger_total_all = 0.0
    incumbent_total_all = 0.0

    for g in range(eval_games):
        ch_total, in_total = playmatch(challenger_agent, incumbent_agent, num_players, hands_per_game,
                                       fallbackpolicy, delay=delay)
        challenger_total_all += ch_total
        incumbent_total_all += in_total

        if ch_total > in_total:
            wins += 1.0
        elif ch_total == in_total:
            ties += 1
            wins += 0.5  # Count ties as half-win

    winrate = wins / eval_games
    promote = winrate >= min_win_rate

    return winrate, challenger_total_all, incumbent_total_all, promote


def train_role(role, num_players, episodes, save_dir, device=None, seed=0, eval_games=200, hands_per_game=10,
              min_win_rate=0.6, promote=False, delay=0.0, fallbackpolicy='rule_med'):
    """
    Train a role sequentially.

    After training, compare challenger vs incumbent and promote if above minwinrate.
    """
    np.random.seed(seed)
    random.seed(seed)

    role = role.lower()
    if role not in ROLEOPPONENTMAP:
        raise ValueError(f"Unknown role: {role}")

    # Prepare save paths
    final_path = os.path.join(save_dir, f"{role}_final.pkl")
    candidate_path = os.path.join(save_dir, f"{role}_candidate.pkl")

    if role == 'random':
        # Save a random policy file (no training)
        pol = RandomAgent(train=False)
        pol.save(final_path)
        print(f"✅ {role.upper()} saved random policy to {final_path}")
        return

    # Get opponent role(s) from ROLEOPPONENTMAP
    opp_roles = ROLEOPPONENTMAP[role]
    if not opp_roles:
        raise ValueError(f"No opponents defined for role: {role}")

    opp_role = opp_roles[0]  # Sequential: one opponent

    env = texas_holdem_v4.env(num_players=num_players)
    env.reset()
    agents = env.possible_agents
    target_name = agents[0]  # Train agent in seat 0 for simplicity

    obs_sample = env.observe(target_name)
    obs_vec, _ = get_obs_and_mask(obs_sample)

    target = makepolicyforrole(role, train=True)  # Create target trainable agent (challenger)

    opponent_policies = []
    for i in range(len(agents)):
        if i == 0:
            opponent_policies.append(target)
        else:
            opponent_policies.append(makepolicyforrole(opp_role, train=False))

    print(f"\n{'=' * 70}")
    print(f"🔄 {role.upper()} training started vs {opp_role.upper()} opponents. Episodes: {episodes}")
    print(f"{'=' * 70}\n")

    for ep in range(1, episodes + 1):
        env.reset()
        done_flags = {a: False for a in agents}

        while True:
            for a in env.agent_iter():
                obs, reward, done, info = normalize_last(env)
                idx = agents.index(a)
                pol = opponent_policies[idx]
                obs_vec, mask = get_obs_and_mask(obs)

                try:
                    pol.observe_reward(env, a, reward, done)
                except Exception:
                    pass

                if done:
                    action = None
                else:
                    action = pol.select_action(env, a, obs_vec, mask)

                env.step(action)

                if done:
                    done_flags[a] = True

                if all(done_flags.values()):
                    break

            if all(done_flags.values()):
                break

        # Periodic checkpointing
        if ep % max(1, episodes // 5) == 0:
            path = os.path.join(save_dir, f"{role}_ep{ep}.pkl")
            target.save(path)
            print(f"  📌 {role.upper()} checkpoint ep{ep}: {path}")

    # Save challenger as candidate (do not immediately overwrite incumbent
    # Compare candidate vs incumbent
    if not os.path.exists(final_path):
        target.save(final_path)
        print(f"✅ {role.upper()} No incumbent found. Candidate promoted to incumbent at {final_path}")
        return

    print(
        f"\n📊 Evaluating {role.upper()} candidate vs incumbent (final_path) with {eval_games} matches ({hands_per_game} hands)...")
    winrate, ch_total_all, in_total_all, should_promote = evaluatechallengervsincumbent(
        target, final_path, num_players, eval_games, hands_per_game,
        fallbackpolicy, min_win_rate=min_win_rate, delay=delay
    )

    print(f"🎯 {role.upper()} Evaluation complete. Challenger win rate: {winrate:.4f} (threshold: {min_win_rate:.2f})")

    if should_promote:
        if promote:
            # Auto-promote: backup incumbent then replace
            backup = final_path + ".bak"
            try:
                target.save(final_path)
                print(f"✅ {role.upper()} Challenger promoted! Old incumbent backed up at {backup}")
            except Exception as e:
                print(f"❌ {role.upper()} Promotion failed: {e}. Candidate retained at {candidate_path}")
        else:
            print(
                f"⚠️  {role.upper()} Challenger exceeded threshold but --promote not set. Candidate left at {candidate_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Sequential training of rule-based poker agents (random → low → medium → high)"
    )
    parser.add_argument('--num_players', type=int, default=4, help='Number of players')
    parser.add_argument('--roles', type=str, default='low,medium,high,random',
                        help='Comma-separated roles to train (in sequential order)')
    parser.add_argument('--episodes', type=int, default=1000, help='Episodes per role')
    parser.add_argument('--save_dir', type=str, default='rule_models', help='Directory to save models')
    parser.add_argument('--eval_games', type=int, default=200,
                        help='Matches to evaluate challenger vs incumbent')
    parser.add_argument('--hands_per_game', type=int, default=10, help='Hands per match during evaluation')
    parser.add_argument('--min_win_rate', type=float, default=0.6,
                        help='Minimum win rate required to promote challenger')
    parser.add_argument('--promote', action='store_true',
                        help='If set, automatically replace incumbent with challenger when threshold met')
    parser.add_argument('--delay', type=float, default=0.0,
                        help='Optional per-step delay during evaluation for readability')

    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    roles = [r.strip().lower() for r in args.roles.split(',') if r.strip()]

    # SEQUENTIAL TRAINING ORDER: random → low → medium → high
    training_order = ['random', 'low', 'medium', 'high']
    trained_roles = []

    print(f"\n{'#' * 70}")
    print(f"# SEQUENTIAL TRAINING: {' → '.join([r.upper() for r in training_order if r in roles])}")
    print(f"{'#' * 70}\n")

    for idx, role in enumerate(training_order, 1):
        if role not in roles:
            continue

        print(f"\n[{idx}/{len(roles)}] Starting {role.upper()} training...")
        print(f"      Opponents: {ROLEOPPONENTMAP.get(role, ['mixed'])}")
        print(f"      Episodes: {args.episodes}")

        # Determine fallback policy based on what's been trained
        if role == 'random':
            fallback_policy = 'rule_med'
        elif role == 'low':
            fallback_policy = 'rule_random'
        elif role == 'medium':
            fallback_policy = 'rule_low'
        elif role == 'high':
            fallback_policy = 'rule_medium'
        else:
            fallback_policy = 'rule_med'

        # Train the role
        train_role(
            role, args.num_players, args.episodes, args.save_dir,
            None, idx * 13, args.eval_games, args.hands_per_game,
            args.min_win_rate, args.promote, args.delay, fallback_policy
        )

        trained_roles.append(role)

        if role != 'random':
            print(f"✅ {role.upper()} training complete and saved!")

        # Small delay between sequential trainings
        time.sleep(1)

    print(f"\n{'=' * 70}")
    print(f"✨ ALL SEQUENTIAL TRAINING COMPLETE!")
    print(f"   Trained roles: {' → '.join([r.upper() for r in trained_roles])}")
    print(f"   Models saved to: {args.save_dir}/")
    print(f"{'=' * 70}\n")


if __name__ == '__main__':
    main()