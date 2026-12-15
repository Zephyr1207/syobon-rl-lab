"""Fit a handoff DQN and export all three policies for standalone inference."""
import json
import os
from datetime import datetime

os.environ['SDL_VIDEODRIVER'] = 'dummy'
import numpy as np
import train as t


def main():
    base = t.ROOT / 'runs/training'
    front = base / '20261213-002938-869236/best_checkpoint.npz'
    finish = base / '20261213-011821-309746-goal/checkpoint.npz'
    choices = t.action_choices(8)
    settings = dict(version=3, n_step=8, choices=[list(c) for c in choices],
                    observations=t.OBSERVATION_SIZE, gamma_per_frame=t.GAMMA_PER_FRAME, seed=42)
    networks = dict(bridge_x=3224, goal_x=3391)
    for name, path in [('front', front), ('finish', finish)]:
        model = t.DQN(t.OBSERVATION_SIZE, len(choices), 42)
        model.load(path, settings)
        networks[name] = model.online
    bridge = t.DQN(t.OBSERVATION_SIZE, len(choices), 42)
    networks['bridge'] = bridge.online
    out = base / datetime.now().strftime('%Y%m%d-%H%M%S-%f-combined')
    out.mkdir()
    print(out, flush=True)
    # Supervision for the stairs only. No action sequence is exported.
    route = [('left', 40), ('wait', 24), ('right_jump', 16), ('right', 86),
             ('left_jump', 50), ('right', 57)]
    teacher = iter([(key, length) for key, frames in route
                    for length in [8] * (frames // 8) + [1] * (frames % 8)])
    t.WORKER_ENV = t.Environment()
    try:
        result = t.run_episode((1, 42, networks, 0, choices, 1250, None, False),
                               demonstration=teacher)
        t.write_action_log(out, 1, result['rows'])
        if result['result'] != 'clear':
            raise RuntimeError('Handoff demonstration failed')
        samples = [step for step, row in zip(result['transitions'], result['rows'])
                   if row['phase'] == 'demonstration']
        expert = np.stack([s[0] for s in samples]), np.array([s[1] for s in samples])
        bridge.learn(t.n_step_transitions(result['transitions'], 8))
        for step in range(10000):
            bridge.update(expert=expert)
            if step % 100 == 99:
                predicted = t.forward(bridge.online, expert[0])[-1].argmax(axis=1)
                if np.array_equal(predicted, expert[1]):
                    break
        else:
            raise RuntimeError('Bridge training did not converge')
        test = t.run_episode((2, 42, networks, 0, choices, 1250, None, False))
        t.write_action_log(out, 2, test['rows'])
        print(test['result'], test['max_x'], test['vault_pass'], step + 1)
        if test['result'] != 'clear' or not test['vault_pass']:
            raise RuntimeError('Unaided validation failed')
        arrays = {f'{name}_{i}': a for name in ('front', 'bridge', 'finish')
                  for i, a in enumerate(networks[name])}
        np.savez(out / 'combined.npz', **arrays, choices=json.dumps(choices),
                 bridge_x=networks['bridge_x'], goal_x=networks['goal_x'])
        bridge.save(out / 'bridge.npz', settings)
    finally:
        t.WORKER_ENV.close()


if __name__ == '__main__':
    main()
