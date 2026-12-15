"""Fine-tune a DQN on a verified goal demonstration, then test without guidance."""
import argparse
import itertools
import json
import os
from datetime import datetime

os.environ['SDL_VIDEODRIVER'] = 'dummy'
import train as t
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', type=t.Path, required=True)
    parser.add_argument('--demo', default='runs/practice/vault_fish_demo.csv')
    args = parser.parse_args()
    source = t.resolve_run_path(args.resume)
    with np.load(source, allow_pickle=False) as saved:
        settings = json.loads(saved['metadata'].item())['settings']
    choices = t.action_choices(8)
    settings.update(choices=[list(c) for c in choices], observations=t.OBSERVATION_SIZE)
    model = t.DQN(t.OBSERVATION_SIZE, len(choices), settings['seed'])
    model.load(source, settings)
    out = t.ROOT / 'runs/training' / datetime.now().strftime('%Y%m%d-%H%M%S-%f-goal')
    out.mkdir(parents=True)
    print(out, flush=True)
    t.WORKER_ENV = t.Environment()
    results = []

    def play(x, teacher=None):
        practice = t.load_practice(args.demo, x) if x else None
        number = len(results) + 1
        task = (number, settings['seed'], model.online, 0, choices, 1250, practice, False)
        info = t.run_episode(task, demonstration=teacher)
        transitions = info.pop('transitions')
        info['action_log'] = t.write_action_log(out, number, info.pop('rows'))
        info.update(teacher=teacher is not None, updates=model.updates)
        results.append(info)
        print(number, x, info['result'], info['vault_pass'], info['max_x'], flush=True)
        (out / 'results.json').write_text(json.dumps(dict(
            resume=str(source), demo=str(args.demo), results=results), indent=2), encoding='utf-8')
        return transitions

    try:
        # Only collect demonstrations here. Evaluation calls play without a teacher.
        teacher = itertools.chain([('left_jump', 8)] * 6, [('left_jump', 1)] * 2,
                                  [('right', 8)] * 7, [('right_jump', 8)] * 7,
                                  [('left_jump', 8)] * 12)
        samples = []
        for x, actions in [(3336, teacher), (3606, iter([('left_jump', 8)] * 12))]:
            episode = play(x, actions)
            if results[-1]['result'] != 'clear' or not results[-1]['vault_pass']:
                raise RuntimeError('Invalid demonstration')
            model.learn(t.n_step_transitions(episode, settings['n_step']))
            samples.extend(episode)
        expert = np.stack([s[0] for s in samples]), np.array([s[1] for s in samples])
        for _ in range(20):
            for _ in range(200):
                model.update(expert=expert)
            if np.all(t.forward(model.online, expert[0])[-1].argmax(axis=1) == expert[1]):
                break
        model.save(out / 'checkpoint.npz', settings)
        model.load(out / 'checkpoint.npz', settings)
        for x in (3393, 3606, 3670, 3386, 3336, None):
            play(x)
    finally:
        t.WORKER_ENV.close()


if __name__ == '__main__':
    main()
