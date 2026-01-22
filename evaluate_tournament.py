#!/usr/bin/env python3
"""
Tournament evaluator that can load both DQN (*.pt) and rule-model (*.pkl) agents.

Usage examples:
  # DQN models for all seats:
  python evaluate_tournament.py --models multi_models/agent_0_final.pt,multi_models/agent_1_final.pt,multi_models/agent_2_final.pt,multi_models/agent_3_final.pt --num_players 4 --games 10 --hands_per_game 10

  # Use trained rule models (pickled) for seats (no continued training):
  python evaluate_tournament.py --models rule_models/low_final.pkl,rule_models/medium_final.pkl,rule_models/high_final.pkl, \
    --num_players 4 --games 10 --hands_per_game 10

  # Use rule models and let them keep learning during the run:
  python evaluate_tournament.py --models rule_models/low_final.pkl,rule_models/medium_final.pkl,rule_models/high_final.pkl, \
    --num_players 4 --games 10 --hands_per_game 10 --rule_train

Notes:
 - DQN files should be .pt and use DQNTrainer load() as before.
 - Rule model files should be .pkl as saved with TrainableRuleAgent.save and loaded with TrainableRuleAgent.load.
"""
import argparse
import os
import time
from pettingzoo.classic import texas_holdem_v4
from models import DQNTrainer
# import rule-model utilities (trainable/pickled) if present
try:
    from rule_models import TrainableRuleAgent, LowLevelAgent, MidLevelAgent, HighLevelAgent, RandomAgent as RuleRandomAgent
except Exception:
    TrainableRuleAgent = None
    LowLevelAgent = None
    MidLevelAgent = None
    HighLevelAgent = None
    RuleRandomAgent = None

from utils import get_obs_and_mask, normalize_last, decode_action
import numpy as np
import pathlib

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

def build_agent_for_seat(path, fallback, obs_dim, n_actions, device='cpu', rule_train=False):
    """
    Return a dict {'type': 'dqn'|'rule'|'random', 'obj': agent_obj, 'label': label, 'path': path_or_None}
    Recognizes:
      - path endswith .pt => DQNTrainer
      - path endswith .pkl => TrainableRuleAgent.load
      - path None/'' => create fallback as specified (fallback string)
    """
    # normalize
    if path is not None and path == '':
        path = None

    # 1) If explicit model path provided
    if path:
        if path.lower().endswith('.pt'):
            # DQN model
            ag = DQNTrainer(obs_dim, n_actions, device=device)
            try:
                ag.load(path, map_location=device)
            except Exception as e:
                print(f"Warning: failed to load DQN {path}: {e}. Using random fallback.")
                return {'type': 'random', 'obj': RuleRandomAgent(train=False) if RuleRandomAgent else None, 'label': infer_label_from_path(path) or 'dqn', 'path': None}
            ag.epsilon = 0.0
            return {'type': 'dqn', 'obj': ag, 'label': infer_label_from_path(path) or 'dqn', 'path': path}
        elif path.lower().endswith('.pkl') and TrainableRuleAgent is not None:
            # rule model pickle
            try:
                ag = TrainableRuleAgent.load(path, train=rule_train)
                # loaded TrainableRuleAgent carries its level in ag.level if implemented
                label = getattr(ag, 'level', infer_label_from_path(path) or 'rule')
                return {'type': 'rule', 'obj': ag, 'label': label, 'path': path}
            except Exception as e:
                print(f"Warning: failed to load rule model {path}: {e}. Falling back.")
                path = None  # fallback handled below

    # 2) No path or load failed -> use fallback policy
    fb = (fallback or "rule_med").lower()
    if fb == 'random':
        # use rule random agent if available; otherwise create a simple random wrapper
        if RuleRandomAgent is not None:
            return {'type': 'random', 'obj': RuleRandomAgent(train=False), 'label': 'random', 'path': None}
        else:
            # fallback simple random policy object compatible with select_action signature
            class SimpleRandom:
                def select_action(self, env, a, obs, mask):
                    if mask is None:
                        return np.random.randint(env.action_space(a).n)
                    legal = np.nonzero(mask)[0]
                    return int(np.random.choice(legal)) if len(legal)>0 else 0
                def observe_reward(self, *args, **kwargs):
                    pass
            return {'type': 'random', 'obj': SimpleRandom(), 'label': 'random', 'path': None}
    elif fb.startswith('rule'):
        # support rule_low, rule_med, rule_high names
        level = fb.split('_')[-1] if '_' in fb else 'med'
        # choose a default class if rule_models available
        if TrainableRuleAgent is not None:
            if level in ('low',):
                obj = LowLevelAgent(train=rule_train) if LowLevelAgent is not None else TrainableRuleAgent(level='low', train=rule_train)
            elif level in ('med','medium'):
                obj = MidLevelAgent(train=rule_train) if MidLevelAgent is not None else TrainableRuleAgent(level='medium', train=rule_train)
            else:
                obj = HighLevelAgent(train=rule_train) if HighLevelAgent is not None else TrainableRuleAgent(level='high', train=rule_train)
            return {'type': 'rule', 'obj': obj, 'label': 'medium' if level in ('med','medium') else level, 'path': None}
        else:
            # fallback to random if rule_models not available
            return build_agent_for_seat(None, 'random', obs_dim, n_actions, device, rule_train)
    else:
        # unknown fallback -> random
        return build_agent_for_seat(None, 'random', obs_dim, n_actions, device, rule_train)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', type=str, required=False,
                        help='Comma-separated list of model paths (one per seat). Use .pt for DQN, .pkl for rule models. Missing entries fall back to --fallback.')
    parser.add_argument('--num_players', type=int, default=4)
    parser.add_argument('--games', type=int, default=10, help='Number of games (outer loop)')
    parser.add_argument('--hands_per_game', type=int, default=10, help='Number of hands per game (inner loop)')
    parser.add_argument('--delay', type=float, default=0.0)
    parser.add_argument('--fallback', type=str, default='rule_med',
                        help='Fallback policy for missing models: random, rule_low, rule_med, rule_high')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--labels', type=str, default='',
                        help='Optional comma-separated labels for seats (overrides inferred labels). Example: --labels "random,low,medium,high"')
    parser.add_argument('--rule_train', action='store_true',
                        help='If set, loaded rule models and fallback rule agents will continue learning during evaluation (observe_reward is called).')
    args = parser.parse_args()

    model_paths = []
    if args.models:
        # allow empty entries to represent missing models: "a,,c,"
        model_paths = [p if p is not None else '' for p in [s.strip() for s in args.models.split(',')]]
    explicit_labels = [l.strip() for l in args.labels.split(',')] if args.labels else []

    env = texas_holdem_v4.env(num_players=args.num_players)
    env.reset()
    agents = env.possible_agents
    if len(agents) != args.num_players:
        print(f"Warning: env returned {len(agents)} possible_agents instead of {args.num_players}")

    # sample obs to determine obs_dim/n_actions
    env.reset()
    sample_agent = agents[0]
    obs_sample = env.observe(sample_agent)
    obs_vec, _ = get_obs_and_mask(obs_sample)
    obs_dim = int(np.prod(obs_vec.shape))
    n_actions = env.action_space(sample_agent).n

    # build per-seat agents
    seat_agents = {}
    for i, a in enumerate(agents):
        path = model_paths[i] if i < len(model_paths) else None
        explicit_label = explicit_labels[i] if i < len(explicit_labels) else None
        ag = build_agent_for_seat(path, args.fallback, obs_dim, n_actions, device=args.device, rule_train=args.rule_train)
        # override label if user provided it
        if explicit_label:
            ag['label'] = explicit_label
        # if object provides 'level' attribute, prefer it in label for rule agents
        if ag['type'] == 'rule':
            ag['label'] = getattr(ag['obj'], 'level', ag['label'])
        seat_agents[a] = ag
        print(f"Seat {a} ({ag['label']}): using {ag['type']} (path={ag['path']})")

    # prepare for tournament: averages-of-averages
    per_game_averages = []
    labels_order = [seat_agents[a]['label'] for a in agents]
    overall_totals_of_avgs = {lbl: 0.0 for lbl in labels_order}

    for game_idx in range(1, args.games + 1):
        game_totals = {lbl: 0.0 for lbl in labels_order}

        for hand_idx in range(1, args.hands_per_game + 1):
            env.reset()
            done_flags = {a: False for a in agents}
            hand_rewards = {seat_agents[a]['label']: 0.0 for a in agents}

            while True:
                for a in env.agent_iter():
                    obs, reward, done, info = normalize_last(env)

                    lbl = seat_agents[a]['label']
                    hand_rewards[lbl] += float(reward)

                    obs_vec, mask = get_obs_and_mask(obs)
                    seat = seat_agents[a]

                    # If rule agent (trainable or not), give it its reward for the previous action
                    try:
                        if hasattr(seat['obj'], 'observe_reward'):
                            seat['obj'].observe_reward(env, a, reward, done)
                    except Exception:
                        pass

                    # choose action (None if done)
                    if done:
                        action = None
                        human = "None (dead)"
                    else:
                        if seat['type'] == 'dqn':
                            action = seat['obj'].select_action(obs_vec, legal_mask=mask, epsilon=0.0)
                            human = decode_action(env, a, action)
                        elif seat['type'] in ('rule','random'):
                            # rule models and random wrappers follow same select_action signature
                            action = seat['obj'].select_action(env, a, obs, mask)
                            # try to show a descriptive human string
                            human = f"{getattr(seat['obj'], 'level', seat['label'])}->{action}"
                        else:
                            action = None
                            human = str(action)

                    print(f"[Game {game_idx}][Hand {hand_idx}] [{lbl}] reward={reward:+.2f} action={action} ({human})")

                    try:
                        env.step(action)
                    except ValueError as e:
                        print(f"Error in env.step for seat {lbl} (env agent {a}): action={action}, done={done}, error={e}")
                        raise

                    if args.delay > 0:
                        time.sleep(args.delay)

                    if done:
                        done_flags[a] = True

                if all(done_flags.values()):
                    break

            # accumulate hand totals into game totals
            for lbl in hand_rewards:
                game_totals[lbl] += hand_rewards[lbl]

            # per-hand summary
            print(f"--- Game {game_idx} Hand {hand_idx} summary ---")
            for lbl in labels_order:
                print(f"  {lbl}: {hand_rewards[lbl]:+.2f}")
            print("")

        # compute per-game averages (per-hand average in this game)
        game_avgs = {lbl: (game_totals[lbl] / args.hands_per_game) for lbl in labels_order}
        per_game_averages.append(game_avgs)
        for lbl in labels_order:
            overall_totals_of_avgs[lbl] += game_avgs[lbl]

        print(f"=== End of Game {game_idx} (averages over {args.hands_per_game} hands) ===")
        for lbl in labels_order:
            print(f"  {lbl}: avg_per_hand={game_avgs[lbl]:+.2f} (sum across hands={game_totals[lbl]:+.2f})")
        print("")

    # final: average of per-game averages
    final_avg_of_avgs = {lbl: (overall_totals_of_avgs[lbl] / args.games) for lbl in labels_order}
    sorted_final = sorted(final_avg_of_avgs.items(), key=lambda x: x[1], reverse=True)

    print("=== Tournament Results ===")
    print(f"Games: {args.games}, Hands per game: {args.hands_per_game}")
    print("\nPer-game averages (each row is a game):")
    for i, game_avgs in enumerate(per_game_averages, start=1):
        row = f"Game {i}: " + ", ".join([f"{lbl}:{game_avgs[lbl]:+.2f}" for lbl in labels_order])
        print(row)

    print("\nFinal average-of-averages (mean of per-game averages):")
    for rank, (lbl, val) in enumerate(sorted_final, start=1):
        print(f"{rank}. {lbl}: avg_of_avgs={val:+.2f}, With total: {overall_totals_of_avgs[lbl]:+.2f}")

    best_label = sorted_final[0][0] if sorted_final else None
    print(f"\nBest player (by avg-of-avgs): {best_label}")

if __name__ == '__main__':
    main()