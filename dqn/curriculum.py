"""Failure-driven practice and validated speed optimization for combined DQNs."""
import csv
import json
import multiprocessing
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
from dqn import DQN, forward, n_step_transitions


def decisions(item):
    return [r for r in item['rows'] if r['phase'] == 'dqn']


def zone(x):
    return int(x // 160) * 160


class Curriculum:
    def __init__(self):
        self.deaths = Counter()
        self.difficulty = Counter()
        self.passes = Counter()
        self.targets = Counter()
        self.starts = {}

    def observe(self, item):
        if item['death_x'] is not None:
            self.deaths[zone(item['death_x'])] += 1
        # An automatic animation cannot be corrected after control is lost.
        active = decisions(item)
        failed = None if item['result'] == 'clear' else zone(active[-1]['x'])
        for key in list(self.difficulty):
            if key == failed or item['start_x'] > key + 160:
                continue
            if item['result'] == 'clear' or item['safe_x'] >= key + 160:
                self.difficulty[key] *= 0.55
                self.passes[key] += 1
        if failed is not None:
            self.difficulty[failed] = min(12, self.difficulty[failed] + 1)
            # A failed run still supplies a reproducible prefix before its trap.
            prefix = []
            for row in item['rows']:
                if row['automatic'] or row['dead'] or row['goal_started']:
                    break
                prefix.append((row['action'], row['frames_executed']))
                if row['x'] >= failed - 160:
                    if failed >= 320 and len(prefix) < len(item['rows']):
                        self.starts[failed] = dict(exact=True, x=row['x'], path='automatic',
                                                   game_seed=row['game_seed'], actions=prefix)
                    break

    def probability(self):
        total = sum(self.difficulty.values())
        return 0.7 * total / (total + 2)

    def select(self, rng):
        if rng.random() >= self.probability():
            return None
        key = rng.choices(list(self.difficulty), list(self.difficulty.values()))[0]
        self.targets[key] += 1
        return key

    def report(self, include_starts=False):
        data = dict(deaths=self.deaths, difficulty=self.difficulty, passes=self.passes,
                    targets=self.targets, practice_probability=self.probability())
        if include_starts:
            data['starts'] = self.starts
        return data

    def restore(self, path):
        if path.exists():
            data = json.loads(path.read_text(encoding='utf-8'))
            for key in ('deaths', 'difficulty', 'passes', 'targets'):
                getattr(self, key).update({int(k): v for k, v in data[key].items()})
            self.starts = {int(k): v for k, v in data.get('starts', {}).items()}
            return data.get('attempts', 0)
        return 0


def propose(best, target, index, rng):
    rows = decisions(best)
    begin = 0
    practice = None
    if target is not None:
        # Keep the exact decision boundary and policy latch, even on a retreat.
        stop = next((i for i, r in enumerate(rows) if r['x'] >= target - 160), 0)
        if stop and stop < len(rows) - 1:
            begin = stop + 1
            practice = dict(exact=True, x=rows[stop]['x'], path='validated policy',
                            policy=rows[begin]['policy'], game_seed=rows[0]['game_seed'],
                            actions=[(r['action'], r['frames_executed']) for r in rows[:begin]])
    available = [i for i in range(begin, len(rows)-1)
                 if target is None or target-160 <= rows[i]['x'] < target+160]
    if not available:
        available = list(range(begin, len(rows)))
    turns = [i for i in reversed(available) if i+1 < len(rows)
             and rows[i]['frames_executed'] == 8
             and rows[i]['action'] != rows[i+1]['action']]
    # Try earlier direction changes, then explore individual actions.
    if turns and index % 5 != 4:
        i = turns[(index // 5) % len(turns)]
        keep = (3, 4, 0, 6, 1, 2, 5, 7)[(index % 5 + 4 * (index // (5*len(turns)))) % 8]
        next_key = rows[i+1]['action']
        if (index % 5 in (1, 2) and i > begin and rows[i-1]['action'] == rows[i]['action']
                and rows[i-1]['frames_executed'] == 8):
            i -= 1
        edits = [(rows[i]['action'], 1)] * keep + [(next_key, 8)] * 2
    else:
        i = rng.choice(available)
        edits = [(rng.choice(('left', 'left_jump', 'right_jump', 'right', 'jump', 'wait')),
                  rng.choice((1, 8)))]
    return practice, dict(enumerate(edits, start=i-begin)), begin


def successful(item, require_vault):
    return (item['result'] == 'clear' and item['goal_step'] is not None
            and (not require_vault or item['vault_pass']))


def export(directory, weights, choices, item):
    arrays = {f'{name}_{i}': a for name in ('front', 'bridge', 'finish')
              for i, a in enumerate(weights[name])}
    temp = directory / 'candidate.npz'
    np.savez(temp, **arrays, choices=json.dumps(choices), bridge_x=weights['bridge_x'],
             goal_x=weights['goal_x'])
    temp.replace(directory / 'combined.npz')
    record = {key: item[key] for key in ('episode', 'frames', 'game_seconds', 'vault_pass', 'action_log')}
    (directory / 'fastest.json').write_text(json.dumps(record, indent=2), encoding='utf-8')


def train_speed(args, weights, choices, directory, recording, pool_type, write_log):
    print(f'自動課程 {directory}', flush=True)
    started = time.perf_counter()
    rng = random.Random(args.seed)
    schedule = Curriculum()
    offset = schedule.restore(Path(args.combined).with_name('curriculum.json'))
    learners = {}
    for name in ('front', 'bridge', 'finish'):
        agent = DQN(weights[name][0].shape[0], len(choices), args.seed)
        agent.online = [p.copy() for p in weights[name]]
        agent.target = [p.copy() for p in weights[name]]
        learners[name] = agent
    serial = 0
    counter = multiprocessing.Value('i', 0)
    with pool_type(args.workers, counter, not args.headless, recording) as pool, (
            directory / 'episodes.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = None

        def submit(bundle, practice=None, edits=None):
            nonlocal serial
            serial += 1
            pool.submit((serial, args.seed, bundle, 0, choices, args.max_steps, practice,
                         True, edits or {}))
            return serial

        def log(item, kind, target=None):
            nonlocal writer
            item['action_log'] = write_log(directory, item['episode'], item['rows'])
            info = {k: v for k, v in item.items() if k not in ('rows', 'transitions')}
            info.update(kind=kind, target_zone=target, elapsed_seconds=round(time.perf_counter()-started, 3),
                        practice_probability=round(schedule.probability(), 4))
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(info))
                writer.writeheader()
            writer.writerow(info)
            file.flush()

        submit(weights)
        best = pool.get()
        log(best, 'baseline')
        if not successful(best, args.require_vault):
            raise SystemExit('Baseline did not meet the requested clear conditions. Check --require-vault and --combined.')
        export(directory, weights, choices, best)
        print(f"基準 {best['frames']} 幀", flush=True)
        for first in range(0, args.episodes, args.workers):
            pending = {}
            for index in range(first, min(first + args.workers, args.episodes)):
                target = schedule.select(rng)
                practice, edits, begin = propose(best, target, index + offset, rng)
                pending[submit(weights, practice, edits)] = (target, begin)
            candidates = []
            for item in sorted((pool.get() for _ in pending), key=lambda r: r['episode']):
                target, begin = pending[item['episode']]
                schedule.observe(item)
                log(item, 'practice' if begin else 'explore', target)
                rows = decisions(item)
                samples = list(n_step_transitions(item['transitions'], args.n_step))
                for name, agent in learners.items():
                    agent.learn(s for r, s in zip(rows, samples) if r['policy'] == name)
                if successful(item, args.require_vault) and item['frames'] < best['frames']:
                    candidates.append((item, begin))
            stats = dict(schedule.report(), attempts=offset + first + len(pending))
            (directory / 'curriculum.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
            if candidates:
                candidate, begin = min(candidates, key=lambda pair: pair[0]['frames'])
                rows = decisions(best)[:begin] + decisions(candidate)
                samples = best['transitions'][:begin] + candidate['transitions']
                trial = weights.copy()
                for name in {r['policy'] for r in rows if r['exploratory']}:
                    agent = learners[name]
                    selected = [s for r, s in zip(rows, samples) if r['policy'] == name]
                    expert = np.stack([s[0] for s in selected]), np.array([s[1] for s in selected])
                    # Keep the closest fit even if later TD updates disturb a rare action.
                    fewest = len(selected) + 1
                    for attempt in range(2):
                        if attempt:
                            fresh = DQN(expert[0].shape[1], len(choices), args.seed)
                            combined = n_step_transitions(samples, args.n_step)
                            fresh.learn(s for r, s in zip(rows, combined) if r['policy'] == name)
                            agent = fresh
                        for step in range(4000):
                            agent.update(expert=expert)
                            if step % 20 == 19:
                                pred = forward(agent.online, expert[0])[-1].argmax(axis=1)
                                errors = np.count_nonzero(pred != expert[1])
                                if errors < fewest:
                                    trial[name] = [p.copy() for p in agent.online]
                                    fewest = errors
                                if not fewest:
                                    break
                        if not fewest:
                            break
                submit(trial)
                check = pool.get()
                log(check, 'validation')
                if successful(check, args.require_vault) and check['frames'] < best['frames']:
                    weights, best = trial, check
                    export(directory, weights, choices, best)
                    print(f"整關新紀錄 {best['frames']} 幀，{best['game_seconds']} 秒", flush=True)
            print(f"已練習 {first+len(pending)}/{args.episodes}，分段機率 {schedule.probability():.0%}", flush=True)
