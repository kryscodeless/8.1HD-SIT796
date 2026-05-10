
import argparse
import os
import random
from collections import deque

import gymnasium as gym
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


# ---------------------------------------------------------------------------
# Uniform replay buffer
# ---------------------------------------------------------------------------
class UniformReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size, beta=None):
        idxs = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in idxs]
        states, actions, rewards, next_states, dones = zip(*batch)
        weights = np.ones(batch_size, dtype=np.float32)
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int32),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
            weights,
            None,
        )

    def update_priorities(self, idxs, td_errors):
        pass

    def __len__(self):
        return len(self.buffer)


# ---------------------------------------------------------------------------
# Sum-tree (segment tree) for PER
# ---------------------------------------------------------------------------
class SumTree:
    """
    Binary heap-style sum tree. Internal nodes store the sum of their
    subtree's leaf priorities. Leaves store transition priorities.
    Supports O(log N) add / update / sampling.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data = [None] * capacity
        self.write = 0
        self.n_entries = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        right = left + 1
        if left >= len(self.tree):
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        return self._retrieve(right, s - self.tree[left])

    def total(self):
        return float(self.tree[0])

    def add(self, priority, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, priority)
        self.write = (self.write + 1) % self.capacity
        if self.n_entries < self.capacity:
            self.n_entries += 1

    def update(self, idx, priority):
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, s):
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, float(self.tree[idx]), self.data[data_idx]


class PrioritizedReplayBuffer:
    """
    Proportional PER (Schaul et al. 2015).
        p_i = (|delta_i| + eps)^alpha
        P(i) = p_i / sum_j p_j
        w_i = (N * P(i))^(-beta) / max_j w_j
    """

    def __init__(self, capacity, alpha=0.6, eps=1e-6):
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.eps = eps
        self.max_priority = 1.0

    def push(self, state, action, reward, next_state, done):
        # New transitions get max priority -> sampled at least once
        self.tree.add(self.max_priority, (state, action, reward, next_state, done))

    def sample(self, batch_size, beta):
        batch = []
        idxs = []
        priorities = []
        total = self.tree.total()
        segment = total / batch_size

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = np.random.uniform(a, b)
            idx, priority, data = self.tree.get(s)
            # Defensive (rare boundary case where data is None)
            while data is None:
                s = np.random.uniform(0, total)
                idx, priority, data = self.tree.get(s)
            batch.append(data)
            idxs.append(idx)
            priorities.append(priority)

        priorities = np.asarray(priorities, dtype=np.float64)
        probs = priorities / total
        weights = (self.tree.n_entries * probs) ** (-beta)
        weights /= weights.max()  # normalise so max IS weight is 1

        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int32),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
            np.asarray(weights, dtype=np.float32),
            np.asarray(idxs, dtype=np.int64),
        )

    def update_priorities(self, idxs, td_errors):
        for idx, td in zip(idxs, td_errors):
            priority = (abs(float(td)) + self.eps) ** self.alpha
            self.tree.update(idx, priority)
            if priority > self.max_priority:
                self.max_priority = priority

    def __len__(self):
        return self.tree.n_entries


# ---------------------------------------------------------------------------
# Q-network
# ---------------------------------------------------------------------------
def build_qnet(state_size, action_size, hidden=64):
    inputs = layers.Input(shape=(state_size,))
    x = layers.Dense(hidden, activation="relu")(inputs)
    x = layers.Dense(hidden, activation="relu")(x)
    q = layers.Dense(action_size)(x)
    return models.Model(inputs=inputs, outputs=q)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
class DQNAgent:
    def __init__(
        self,
        state_size,
        action_size,
        variant="dqn",
        lr=1e-3,
        gamma=0.99,
        buffer_size=50000,
        batch_size=64,
        target_update=200,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        hidden=64,
        per_alpha=0.6,
        per_beta_start=0.4,
        per_beta_anneal_steps=40000,
    ):
        self.state_size = int(state_size)
        self.action_size = int(action_size)
        self.variant = variant
        self.use_double = variant in ("ddqn", "ddqn_per")
        self.use_per = variant == "ddqn_per"
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.per_beta_start = per_beta_start
        self.per_beta_anneal_steps = per_beta_anneal_steps

        self.model = build_qnet(self.state_size, self.action_size, hidden)
        self.target_model = build_qnet(self.state_size, self.action_size, hidden)
        self.target_model.set_weights(self.model.get_weights())
        self.optimizer = optimizers.Adam(learning_rate=lr)

        if self.use_per:
            self.memory = PrioritizedReplayBuffer(buffer_size, alpha=per_alpha)
        else:
            self.memory = UniformReplayBuffer(buffer_size)

        self.train_step = 0

    def act(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.action_size)
        q = self.model(state[None, :], training=False).numpy()
        return int(np.argmax(q[0]))

    @tf.function
    def _train_step_fn(self, states, actions, rewards, next_states, dones, weights):
        # `self.use_double` is a Python attribute -> resolved at trace time
        next_q_target = self.target_model(next_states, training=False)
        if self.use_double:
            next_q_online = self.model(next_states, training=False)
            next_action = tf.argmax(next_q_online, axis=1, output_type=tf.int32)
            idxs = tf.stack(
                [tf.range(tf.shape(next_action)[0]), next_action], axis=1
            )
            next_q = tf.gather_nd(next_q_target, idxs)
        else:
            next_q = tf.reduce_max(next_q_target, axis=1)

        targets = rewards + self.gamma * next_q * (1.0 - dones)
        targets = tf.stop_gradient(targets)

        with tf.GradientTape() as tape:
            q_values = self.model(states, training=True)
            action_idxs = tf.stack(
                [tf.range(tf.shape(actions)[0]), actions], axis=1
            )
            q_taken = tf.gather_nd(q_values, action_idxs)
            td_errors = targets - q_taken
            loss = tf.reduce_mean(weights * tf.square(td_errors))

        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        return td_errors

    def _current_beta(self):
        fraction = min(1.0, self.train_step / self.per_beta_anneal_steps)
        return self.per_beta_start + fraction * (1.0 - self.per_beta_start)

    def replay(self):
        if len(self.memory) < self.batch_size:
            return
        beta = self._current_beta() if self.use_per else 0.0
        s, a, r, s2, d, w, idxs = self.memory.sample(self.batch_size, beta=beta)

        td_errors = self._train_step_fn(
            tf.constant(s),
            tf.constant(a),
            tf.constant(r),
            tf.constant(s2),
            tf.constant(d),
            tf.constant(w),
        )

        if self.use_per:
            self.memory.update_priorities(idxs, td_errors.numpy())

        self.train_step += 1
        if self.train_step % self.target_update == 0:
            self.target_model.set_weights(self.model.get_weights())
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


# ---------------------------------------------------------------------------
# Training driver
# ---------------------------------------------------------------------------
def train(
    variant,
    seed,
    env_name="CartPole-v1",
    max_steps=50000,
    warmup_steps=1000,
    log_dir="./logs",
    verbose=True,
):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    random.seed(seed)

    env = gym.make(env_name)
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    per_beta_anneal_steps = max(1, max_steps - warmup_steps)

    agent = DQNAgent(
        state_size,
        action_size,
        variant=variant,
        per_beta_anneal_steps=per_beta_anneal_steps,
    )

    state, _ = env.reset(seed=seed)
    state = np.asarray(state, dtype=np.float32)

    step_log = []
    episode_return = 0.0
    episode_count = 0

    for step in range(max_steps):
        if step < warmup_steps:
            action = env.action_space.sample()
        else:
            action = agent.act(state)

        next_state, reward, terminated, truncated, _ = env.step(action)
        next_state = np.asarray(next_state, dtype=np.float32)
        done = terminated or truncated
        episode_return += float(reward)

        agent.memory.push(state, action, float(reward), next_state, float(done))
        state = next_state

        if step >= warmup_steps:
            agent.replay()

        if done:
            step_log.append((step, episode_return))
            episode_count += 1
            if verbose and episode_count % 25 == 0:
                recent = float(np.mean([r for _, r in step_log[-25:]]))
                print(
                    f"[{variant} seed={seed}] step={step} "
                    f"ep={episode_count} mean_ret(25)={recent:.1f} "
                    f"eps={agent.epsilon:.3f}"
                )
            state, _ = env.reset()
            state = np.asarray(state, dtype=np.float32)
            episode_return = 0.0

    env.close()

    os.makedirs(log_dir, exist_ok=True)
    out_path = os.path.join(log_dir, f"{env_name}_{variant}_seed{seed}.npz")
    steps_arr = np.asarray([s for s, _ in step_log])
    rets_arr = np.asarray([r for _, r in step_log])
    np.savez(out_path, steps=steps_arr, returns=rets_arr)
    print(f"Saved: {out_path}  ({episode_count} episodes)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        required=True,
        choices=["dqn", "ddqn", "ddqn_per"],
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--max_steps", type=int, default=50000)
    parser.add_argument("--log_dir", default="./logs")
    args = parser.parse_args()

    train(
        variant=args.variant,
        seed=args.seed,
        env_name=args.env,
        max_steps=args.max_steps,
        log_dir=args.log_dir,
    )
