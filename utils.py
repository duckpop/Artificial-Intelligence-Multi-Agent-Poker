import numpy as np

def get_obs_and_mask(observation):
    """
    Return flattened observation vector and action mask (if present).
    """
    if isinstance(observation, dict):
        if 'observation' in observation:
            obs = np.asarray(observation['observation'], dtype=np.float32).ravel()
        else:
            parts = []
            for k, v in observation.items():
                try:
                    arr = np.asarray(v, dtype=np.float32).ravel()
                    parts.append(arr)
                except Exception:
                    pass
            obs = np.concatenate(parts).astype(np.float32) if parts else np.zeros(1, dtype=np.float32)
        if 'action_mask' in observation:
            mask = np.asarray(observation['action_mask']).astype(np.int8)
        elif 'legal_actions' in observation:
            mask = np.asarray(observation['legal_actions']).astype(np.int8)
        else:
            mask = None
        return obs, mask
    else:
        return np.asarray(observation, dtype=np.float32).ravel(), None

def normalize_last(env):
    """
    Normalize env.last() return to (obs, reward, done, info) across PettingZoo variants.
    """
    ret = env.last()
    if isinstance(ret, (tuple, list)):
        if len(ret) == 4:
            obs, reward, done, info = ret
            return obs, reward, done, info
        elif len(ret) == 5:
            obs, reward, terminated, truncated, info = ret
            done = bool(terminated) or bool(truncated)
            return obs, reward, done, info
    # fallback
    obs = ret[0]
    reward = ret[1] if len(ret) > 1 else 0.0
    done = bool(ret[2]) if len(ret) > 2 else False
    info = ret[-1] if len(ret) > 0 else {}
    return obs, reward, done, info

def decode_action(env, agent, action):
    """
    Simple human-friendly action decoder. Best-effort mapping.
    """
    if action is None:
        return "None"
    try:
        meanings = getattr(env, "action_meanings", None)
        if meanings and len(meanings) > action:
            return meanings[action]
    except Exception:
        pass
    if action == 0:
        return "fold"
    if action == 1:
        return "check/call"
    return f"raise(level {action})"