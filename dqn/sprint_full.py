"""Integrate the fast white-enemy policies with the trained castle policy."""
import argparse
import csv
import itertools
import json
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import train as t
import train_white as tw
from dqn import DQN, forward


OPTIONS = list(itertools.product((-2, -1, 0, 1), (3354, 3357, 3360), (11, 12, 13, 14)))
NAMES = ('sprint', 'turn', 'handoff', 'finish')


def load_layers(file, prefix):
    return [file[f'{prefix}_{i}'] for i in range(6)]


def move(race, rows, policy, action, duration, stop=None):
    env = race.env
    for count in range(1, duration+1):
        win, dead, x, y = env.frame(action)
        race.n += 1
        p = env.player.player
        if not dead and p.goal is None:
            if p.isGrounding:
                race.safe = max(race.safe, x)
            if x >= env.flag_x and t.pole_approach_metrics(
                    x, y+p.height, env.flag_x, env.flag_width, env.flag_top)[0] == 0:
                race.vault = True
        if win or dead or env.false_clear or (stop and stop(x, p)):
            break
    result = 'clear' if win else 'death' if dead else 'stuck_goal' if env.false_clear else 'moving'
    rows.append(dict(action=action, frames_executed=count, elapsed_frames=race.n, x=round(x,3),
                     y=round(y,3), delay='', status=result, policy=policy,
                     fish_triggered=int(env.goal_fish.specific.isAnimation), vault_pass=int(race.vault)))
    return result


def start(race, networks, seed):
    rows = tw.approach(race, SimpleNamespace(online=networks['sprint']), seed)
    for row in rows:
        row.update(policy='sprint', fish_triggered=0, vault_pass=0)
    index = int(forward(networks['turn'], race.state())[-1].argmax())
    coast, retreat = tw.TIMINGS[index]
    race.safe, race.vault = 0., False
    for key, duration in [('right_jump', coast), ('left', race.limit-race.n-coast)]:
        if duration > 0:
            move(race, rows, 'turn', key, duration, lambda x, p: race.trigger.isAnimation)
        if race.trigger.isAnimation:
            break
    if race.env.player.player.isDeath or not race.trigger.isAnimation or race.n >= 900:
        raise RuntimeError('The sprint did not reach the live trigger within 15 seconds')
    rows[-1]['status'] = 'trigger'
    return rows, retreat


def finish(race, rows, retreat, option, weights):
    shift, brake_x, back = OPTIONS[option]
    race.safe, race.vault = 0., False
    race.env.false_clear = False
    for key, duration, stop in (
        ('left', retreat+shift, None),
        ('right_jump', 175, lambda x,p: x >= brake_x),
        ('left', 90, lambda x,p: p.isGrounding),
        ('left', back, None),
        ('right', 100, lambda x,p: x >= 3390),
    ):
        status = move(race, rows, 'handoff', key, duration, stop)
        if status != 'moving':
            return status
    choices = t.action_choices(8)
    for _ in range(160):
        state = t.observe(race.env, race.safe, race.vault)
        action, duration = choices[int(forward(weights, state)[-1].argmax())]
        result = move(race, rows, 'finish', action, duration, lambda x,p: p.goal is not None)
        if result != 'moving':
            return result
        if race.env.player.player.goal is not None:
            rows[-1]['status'] = 'flag'
            return move(race, rows, 'goal', 'wait', 1000)
    return 'timeout'


def fit(race, directory):
    networks = {}
    for name, path, prefix in (
        ('sprint', '20261213-024913-629390-white/white.npz', 'online'),
        ('turn', '20261213-025202-484021-white/turn.npz', 'online'),
        ('finish', '20261213-014805-516788/combined.npz', 'finish'),
    ):
        with np.load(t.ROOT/'runs/training'/path, allow_pickle=False) as data:
            networks[name] = load_layers(data, prefix)
    _, retreat = start(race, networks, 42)
    snapshot, state = race.snapshot(), race.state()
    agent = DQN(len(state), len(OPTIONS), 42, capacity=1024)
    # Each timing option is a single terminal decision with the finish policy frozen.
    with (directory/'options.csv').open('w', newline='') as f:
        log = csv.writer(f)
        log.writerow(['option','shift','brake_x','back','result','frames','vault','reward'])
        for i, option in enumerate(OPTIONS):
            race.restore(snapshot)
            result = finish(race, [], retreat, i, networks['finish'])
            reward = 10 + (1800-race.n)/30 if result == 'clear' else -2
            log.writerow([i,*option,result,race.n,race.vault,reward])
            agent.learn([(state, i, reward, state, 0.)])
            if result == 'clear':
                print('clear', i, race.n, flush=True)
    for _ in range(1200):
        agent.update()
    networks['handoff'] = agent.online
    np.savez(directory/'full.npz', options=OPTIONS, delays=tw.DELAYS, timings=tw.TIMINGS,
             **{f'{k}_{i}': a for k, layers in networks.items() for i,a in enumerate(layers)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=t.Path, help='evaluate an exported full.npz')
    parser.add_argument('--visible', action='store_true')
    parser.add_argument('--episodes', type=int, default=4)
    parser.add_argument('--seed', type=int, default=43)
    args = parser.parse_args()
    if args.episodes < 1 or (args.visible and not args.model):
        parser.error('Use a positive episode count and supply --model for visible playback.')
    group = 'evaluation' if args.model else 'training'
    directory = t.ROOT/'runs'/group/datetime.now().strftime('%Y%m%d-%H%M%S-%f-full')
    directory.mkdir(parents=True)
    print(directory, flush=True)
    race = tw.Race(899, args.visible)
    try:
        if not args.model:
            fit(race, directory)
        source = t.resolve_run_path(args.model) if args.model else directory/'full.npz'
        with np.load(source, allow_pickle=False) as data:
            if not all(np.array_equal(data[k], v) for k,v in
                       [('options',OPTIONS), ('delays',tw.DELAYS), ('timings',tw.TIMINGS)]):
                raise ValueError('Model action definitions differ')
            networks = {k:load_layers(data,k) for k in NAMES}
        results = []
        for seed in range(args.seed, args.seed+args.episodes):
            rows, retreat = start(race, networks, seed)
            trigger = race.n
            index = int(forward(networks['handoff'], race.state())[-1].argmax())
            result = finish(race, rows, retreat, index, networks['finish'])
            tw.write_rows(directory/f'episode_{seed:06}.csv', rows, seed)
            flag = next((r['elapsed_frames'] for r in rows if r['status']=='flag'), None)
            info = dict(seed=seed, trigger=trigger, option=index, flag=flag, result=result,
                        frames=race.n, seconds=race.n/60, entered=bool(race.env.player._inGoal_tower))
            print(info, flush=True)
            results.append(info)
        (directory/'results.json').write_text(json.dumps(results, indent=2))
        if not all(r['entered'] and r['flag'] and r['result']=='clear' for r in results):
            raise RuntimeError('Full clear verification failed')
    finally:
        race.env.close()


if __name__ == '__main__':
    main()
