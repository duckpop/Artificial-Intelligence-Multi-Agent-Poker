import random
import numpy as np
from collections import deque, namedtuple
import threading

Transition = namedtuple('Transition', ('obs', 'action', 'reward', 'next_obs', 'done'))

class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.lock = threading.Lock()

    def push(self, *args):
        with self.lock:
            self.buffer.append(Transition(*args))

    def sample(self, batch_size):
        with self.lock:
            if len(self.buffer) < batch_size:
                return None
            batch = random.sample(self.buffer, batch_size)
        obs = np.asarray([b.obs for b in batch], dtype=np.float32)
        actions = np.asarray([b.action for b in batch], dtype=np.int64)
        rewards = np.asarray([b.reward for b in batch], dtype=np.float32)
        next_obs = np.asarray([b.next_obs for b in batch], dtype=np.float32)
        dones = np.asarray([b.done for b in batch], dtype=np.float32)
        return obs, actions, rewards, next_obs, dones

    def __len__(self):
        with self.lock:
            return len(self.buffer)