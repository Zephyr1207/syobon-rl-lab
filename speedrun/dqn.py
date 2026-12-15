"""Double DQN with proportional prioritized replay and n-step targets."""
from collections import deque
import json

import numpy as np


def n_step_transitions(episode, steps):
    """Combine up to n decisions; a zero discount masks terminal bootstrap."""
    pending = deque()

    def combine():
        state, action, _, _, _ = pending[0]
        reward, discount = 0.0, 1.0
        for _, _, step_reward, next_state, step_discount in pending:
            reward += discount * step_reward
            discount *= step_discount
        return state, action, reward, next_state, discount

    for transition in episode:
        pending.append(transition)
        if len(pending) == steps:
            yield combine()
            pending.popleft()
    while pending:
        yield combine()
        pending.popleft()


def forward(weights, states):
    first = np.maximum(states @ weights[0] + weights[1], 0)
    second = np.maximum(first @ weights[2] + weights[3], 0)
    return first, second, second @ weights[4] + weights[5]


class DQN:
    def __init__(self, inputs, actions, seed, capacity=50_000):
        self.rng = np.random.default_rng(seed)
        self.online = []
        for src, dst in zip((inputs, 64, 64), (64, 64, actions)):
            self.online.extend([
                (self.rng.standard_normal((src, dst)) * (2 / src) ** 0.5).astype(np.float32),
                np.zeros(dst, dtype=np.float32),
            ])
        self.target = [x.copy() for x in self.online]
        self.adam_mean = [np.zeros_like(x) for x in self.online]
        self.adam_var = [np.zeros_like(x) for x in self.online]
        self.states = np.zeros((capacity, inputs), np.float32)
        self.next_states = np.zeros_like(self.states)
        self.actions = np.zeros(capacity, np.int32)
        self.rewards = np.zeros(capacity, np.float32)
        self.discounts = np.zeros(capacity, np.float32)
        self.priorities = np.zeros(capacity, np.float32)
        self.max_priority = 1.0
        self.priority_updates = 0
        self.seen = self.updates = self.episodes = 0
        self.initial_epsilon = 1.0

    def learn(self, transitions):
        losses = []
        for state, action, reward, next_state, discount in transitions:
            index = self.seen % len(self.states)
            self.states[index] = state
            self.actions[index] = action
            self.rewards[index] = reward
            self.next_states[index] = next_state
            self.discounts[index] = discount
            self.priorities[index] = self.max_priority
            self.seen += 1
            if self.seen >= 256 and self.seen % 4 == 0:
                losses.append(self.update())
        return losses

    def sample(self, size):
        count = min(self.seen, len(self.states))
        cumulative = np.cumsum(self.priorities[:count], dtype=np.float64)
        total = cumulative[-1]
        points = (np.arange(size) + self.rng.random(size)) * (total / size)
        batch = np.searchsorted(cumulative, points, side='right')
        beta = min(1.0, 0.4 + 0.6 * self.priority_updates / 200_000)
        weights = (count * self.priorities[batch] / total) ** -beta
        return batch, weights / weights.max()

    def update(self, expert=None):
        size = 64
        batch, weights = self.sample(size)
        state = self.states[batch]
        next_states = self.next_states[batch]
        rows = np.arange(size)
        best_actions = forward(self.online, next_states)[-1].argmax(axis=1)
        future_q = forward(self.target, next_states)[-1][rows, best_actions]
        target = self.rewards[batch] + self.discounts[batch] * future_q
        first, second, values = forward(self.online, state)
        action = self.actions[batch]
        error = values[rows, action] - target
        # Store the sampling mass directly so alpha is applied only once.
        priorities = (np.abs(error) + 1e-3) ** 0.6
        self.priorities[batch] = priorities
        self.max_priority = max(self.max_priority, float(priorities.max()))
        self.priority_updates += 1
        output_grad = np.zeros_like(values)
        output_grad[rows, action] = weights * np.clip(error, -1, 1) / size
        if expert is not None:
            # DQfD large-margin loss, alongside the regular Double DQN targets.
            examples, labels = expert
            h1, h2, scores = forward(self.online, examples)
            indices = np.arange(len(labels))
            scores[indices, labels] -= 0.8
            rivals = scores.argmax(axis=1)
            grad = np.zeros_like(scores)
            grad[indices, rivals] += 1 / len(labels)
            grad[indices, labels] -= 1 / len(labels)
            state = np.vstack((state, examples))
            first = np.vstack((first, h1))
            second = np.vstack((second, h2))
            output_grad = np.vstack((output_grad, grad))
        second_grad = (output_grad @ self.online[4].T) * (second > 0)
        first_grad = (second_grad @ self.online[2].T) * (first > 0)
        gradients = (
            state.T @ first_grad, first_grad.sum(axis=0),
            first.T @ second_grad, second_grad.sum(axis=0),
            second.T @ output_grad, output_grad.sum(axis=0),
        )
        self.updates += 1
        for param, mean, var, grad in zip(self.online, self.adam_mean, self.adam_var, gradients):
            mean *= 0.9
            mean += 0.1 * grad
            var *= 0.999
            var += 0.001 * grad ** 2
            corrected_mean = mean / (1 - 0.9 ** self.updates)
            corrected_var = var / (1 - 0.999 ** self.updates)
            param -= 0.0003 * corrected_mean / (corrected_var ** 0.5 + 1e-8)
        if self.updates % 500 == 0:
            self.target = [x.copy() for x in self.online]
        loss = np.where(abs(error) < 1, 0.5 * error ** 2, abs(error) - 0.5)
        return float((weights * loss).mean())

    def save(self, path, settings):
        count = min(self.seen, len(self.states))
        arrays = {}
        for group in ('online', 'target', 'adam_mean', 'adam_var'):
            arrays.update({f'{group}_{i}': a for i, a in enumerate(getattr(self, group))})
        for name in ('states', 'next_states', 'actions', 'rewards', 'discounts', 'priorities'):
            arrays[name] = getattr(self, name)[:count]
        metadata = dict(settings=settings, seen=self.seen, updates=self.updates,
                        episodes=self.episodes, rng=self.rng.bit_generator.state,
                        initial_epsilon=self.initial_epsilon, max_priority=self.max_priority,
                        priority_updates=self.priority_updates)
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as file:
            np.savez(file, **arrays, metadata=json.dumps(metadata))
        temporary.replace(path)

    def load(self, path, settings):
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(saved['metadata'].item())
            version = metadata['settings']['version']
            if version not in (1, 2, 3) or metadata['settings'] != dict(settings, version=version):
                raise ValueError('DQN checkpoint settings differ from this run.')
            if version == 1:
                # Avoid replaying transitions labeled with the previous pipe reward.
                for i, param in enumerate(self.online):
                    param[:] = saved[f'online_{i}']
                    self.target[i][:] = param
                self.episodes = metadata['episodes']
                self.initial_epsilon = 0.25
                return True
            self.seen, self.updates, self.episodes = (
                metadata[k] for k in ('seen', 'updates', 'episodes'))
            self.initial_epsilon = metadata['initial_epsilon']
            self.rng.bit_generator.state = metadata['rng']
            for group in ('online', 'target', 'adam_mean', 'adam_var'):
                for i, target in enumerate(getattr(self, group)):
                    target[:] = saved[f'{group}_{i}']
            for name in ('states', 'next_states', 'actions', 'rewards', 'discounts'):
                values = saved[name]
                getattr(self, name)[:len(values)] = values
            count = min(self.seen, len(self.priorities))
            if version == 2:
                self.priorities[:count] = 1.0
            else:
                self.priorities[:count] = saved['priorities']
                self.max_priority = metadata['max_priority']
                self.priority_updates = metadata['priority_updates']
            return False
