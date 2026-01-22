import random
import pickle
import os
from collections import defaultdict
import numpy as np

# ---------- Utilities ----------
def safe_get(obs, *keys):
    if not isinstance(obs, dict):
        return None
    for k in keys:
        if k in obs:
            return obs[k]
    return None

def card_features_from_obs(obs):
    hole = safe_get(obs, "hand", "player_hand", "hole_cards")
    community = safe_get(obs, "community_cards", "community", "public_cards")
    def parse(cards):
        if cards is None:
            return None, None
        ranks = []
        suits = []
        try:
            for c in cards:
                if c is None:
                    continue
                if isinstance(c, (list, tuple)) and len(c) >= 2:
                    ranks.append(int(c[0]))
                    suits.append(int(c[1]))
                elif isinstance(c, int):
                    ranks.append(int(c))
                    suits.append(0)
            if len(ranks) == 0:
                return None, None
            return ranks, suits
        except Exception:
            return None, None
    return parse(hole) + parse(community)

# ---------- Trainable rule-based agent ----------
class TrainableRuleAgent:
    """
    Trainable rule-based agent using lightweight tabular Q (state -> action values).
    - level: 'low','medium','high','random'
    - If train=False, the agent will not update on observe_reward (useful as fixed opponent).
    - Save/Load with pickle (Q dict + params).
    """
    def __init__(self, level='low', train=True, alpha=0.15, epsilon=0.3, min_epsilon=0.01, decay=1e-5):
        assert level in ('low','medium','high','random')
        self.level = level
        self.train = train
        self.alpha = alpha
        self.epsilon = epsilon
        self.min_epsilon = min_epsilon
        self.decay = decay
        self.q = defaultdict(lambda: None)   # state -> 1d np array of action-values
        self.n_actions = None
        self.last_state = None
        self.last_action = None

    # ----- featurizers -----
    def featurize_common(self, env, agent_name, obs, mask):
        hole_ranks, hole_suits, comm_ranks, comm_suits = card_features_from_obs(obs)
        # stage: 0 preflop,1 flop,2 turn,3 river
        stage = 0
        if comm_ranks:
            l = len(comm_ranks)
            if l >= 3 and l < 4:
                stage = 1
            elif l == 4:
                stage = 2
            elif l >= 5:
                stage = 3
        # hole category coarse
        hole_cat = "unknown"
        if hole_ranks and len(hole_ranks) >= 2:
            try:
                r0, r1 = hole_ranks[0], hole_ranks[1]
                if r0 == r1:
                    hole_cat = "pair"
                elif hole_suits and hole_suits[0] == hole_suits[1]:
                    hole_cat = "suited"
                elif abs(r0 - r1) <= 1:
                    hole_cat = "connected"
                else:
                    hole_cat = "other"
            except Exception:
                hole_cat = "other"
        # position bucket
        try:
            idx = env.possible_agents.index(agent_name)
            n = len(env.possible_agents)
            if idx < max(1, n//3):
                pos = "early"
            elif idx >= 2*(n//3):
                pos = "late"
            else:
                pos = "mid"
        except Exception:
            pos = "mid"
        return (stage, hole_cat, pos)

    def featurize(self, env, agent_name, obs, mask):
        # different granularity by level
        if self.level == 'low':
            s = self.featurize_common(env, agent_name, obs, mask)
            # reduce dimensionality for low
            return (s[0], s[1])  # (stage, hole_cat)
        elif self.level == 'medium':
            s = self.featurize_common(env, agent_name, obs, mask)
            return s  # (stage, hole_cat, pos)
        else:  # high
            s = self.featurize_common(env, agent_name, obs, mask)
            # include simple aggression bucket placeholder (kept static here)
            return s + ("agg_low",)

    # ----- action selection -----
    def _ensure_q(self, state, n_actions):
        if self.q[state] is None:
            self.q[state] = np.zeros(n_actions, dtype=np.float32)

    def select_action(self, env, agent_name, obs, mask):
        # initialize n_actions if unknown
        if self.n_actions is None:
            self.n_actions = env.action_space(agent_name).n

        state = self.featurize(env, agent_name, obs, mask)
        self._ensure_q(state, self.n_actions)

        # epsilon schedule: higher epsilon for low, lower for high
        eps = self.epsilon
        if random.random() < eps:
            # uniform over legal
            if mask is not None:
                legal = np.nonzero(mask)[0]
                if len(legal) == 0:
                    a = 0
                else:
                    a = int(random.choice(legal))
            else:
                a = int(random.randrange(self.n_actions))
        else:
            qvals = self.q[state]
            if mask is not None:
                qmasked = qvals.copy()
                illegal = (mask == 0)
                qmasked[illegal] = -1e9
                a = int(np.argmax(qmasked))
            else:
                a = int(np.argmax(qvals))
        # save last for update
        self.last_state = state
        self.last_action = a
        return a

    # ----- online update -----
    def observe_reward(self, env, agent_name, reward, done):
        if not self.train:
            # no learning for fixed opponents (or random)
            if done:
                self.last_state = None
                self.last_action = None
            return
        if self.last_state is None or self.last_action is None:
            return
        qvals = self.q.get(self.last_state)
        if qvals is None:
            return
        a = self.last_action
        # simple incremental update to observed reward (bandit style)
        qvals[a] = qvals[a] + self.alpha * (reward - qvals[a])
        # decay epsilon slowly
        self.epsilon = max(self.min_epsilon, self.epsilon - self.decay)
        if done:
            self.last_state = None
            self.last_action = None

    # ----- serialization -----
    def save(self, path):
        data = {
            'level': self.level,
            'q': dict(self.q),
            'alpha': self.alpha,
            'epsilon': self.epsilon,
            'min_epsilon': self.min_epsilon,
            'decay': self.decay,
        }
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(data, f)

    @classmethod
    def load(cls, path, train=False):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        inst = cls(level=data.get('level','low'), train=train,
                   alpha=data.get('alpha',0.15),
                   epsilon=data.get('epsilon',0.3),
                   min_epsilon=data.get('min_epsilon',0.01),
                   decay=data.get('decay',1e-5))
        # restore q dict
        inst.q = defaultdict(lambda: None, {k: np.asarray(v, dtype=np.float32) for k,v in data.get('q',{}).items()})
        return inst

# Backwards compatibility names
LowLevelAgent = lambda train=True: TrainableRuleAgent(level='low', train=train, alpha=0.2, epsilon=0.4)
MidLevelAgent = lambda train=True: TrainableRuleAgent(level='medium', train=train, alpha=0.15, epsilon=0.25)
HighLevelAgent = lambda train=True: TrainableRuleAgent(level='high', train=train, alpha=0.1, epsilon=0.12)
RandomAgent = lambda train=False: TrainableRuleAgent(level='random', train=False, alpha=0.0, epsilon=1.0)