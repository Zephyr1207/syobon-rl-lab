"""Learn the first white-enemy trigger from scratch, without demonstrations."""
import argparse
import copy
import csv
from datetime import datetime
import json
import os
import random
import time

import numpy as np
import train as t
from dqn import DQN, forward, n_step_transitions
import Block


DELAYS = (0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 2, 6, 10, 14, 18)


class Race:
    def __init__(self, limit, visible=False):
        if not visible:
            os.environ['SDL_VIDEODRIVER'] = 'dummy'
        self.env = t.Environment(visible)
        self.limit = limit
        self.images = {id(v): v for v in [self.env.screen, *t.LoadImage.image_list.values()]}

    def reset(self, seed):
        random.seed(seed)
        self.env.reset()
        self.n = 0
        self.trigger = next(b for b in t.Stage.block_object_list if b.data == 39)

    def snapshot(self):
        return (self.n, t.SpritePlayer.scroll, t.SpritePlayer.scroll_sum,
                Block.Coin.generate_count, Block.PoisonKinoko.generate_count,
                random.getstate(), (self.env.player, self.env.enemy, self.trigger,
                                    t.Stage.block_object_list, t.Stage.enemy_object_list, t.Text.text_list))

    def restore(self, snapshot):
        (self.n, t.SpritePlayer.scroll, t.SpritePlayer.scroll_sum, Block.Coin.generate_count,
         Block.PoisonKinoko.generate_count, rng, objects) = snapshot
        random.setstate(rng)
        (self.env.player, self.env.enemy, self.trigger, t.Stage.block_object_list,
         t.Stage.enemy_object_list, t.Text.text_list) = copy.deepcopy(objects, self.images.copy())
        t.Stage.player_object = self.env.player.player
        self.env.stage = self.env.player.stage
        self.env.goal_fish = next((v for v in t.Stage.enemy_object_list if v.name == 'fish2'
                                   and v.x > self.env.flag_x), None)

    def state(self):
        p = self.env.player.player
        x = p.x + t.SpritePlayer.scroll_sum
        features = t.observe(self.env, x, False)
        # Local features distinguish similar landings in different parts of the level.
        cells = np.maximum(0, 1 - abs(np.arange(110) - x / 32))
        return np.concatenate([features, cells * 4]).astype(np.float32)

    def step(self, index, stop_x=None):
        # Each option runs right for a chosen duration, then jumps until landing.
        rows = []
        status = 'land'
        for key, duration in [('right', DELAYS[index]), ('right_jump', 110)]:
            if not duration:
                continue
            for k in range(1, duration + 1):
                _, dead, x, y = self.env.frame(key)
                self.n += 1
                if dead:
                    status = 'death'
                elif self.trigger.isAnimation:
                    status = 'trigger'
                elif stop_x is not None and x >= stop_x:
                    status = 'approach'
                elif self.n >= self.limit:
                    status = 'timeout'
                if status != 'land' or (key == 'right_jump' and self.env.player.player.isGrounding):
                    break
            rows.append(dict(action=key, frames_executed=k, elapsed_frames=self.n,
                             x=round(x, 3), y=round(y, 3), delay=DELAYS[index], status=status))
            if status != 'land':
                break
        return x, status, rows


def greedy(race, model, seed):
    race.reset(seed)
    rows = []
    while True:
        a = int(forward(model.online, race.state())[-1].argmax())
        x, status, part = race.step(a)
        rows.extend(part)
        if status != 'land':
            return status, race.n, x, rows


def write_rows(path, rows, seed):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['game_seed', *rows[0]])
        writer.writeheader()
        writer.writerows(dict(game_seed=seed, **r) for r in rows)


def approach(race, model, seed):
    race.reset(seed)
    prefix = []
    while True:
        index = int(forward(model.online, race.state())[-1].argmax())
        _, result, part = race.step(index, race.trigger.x - 128)
        prefix.extend(part)
        if result == 'approach':
            return prefix
        if result != 'land':
            raise RuntimeError('Unable to reach the approach')


# A terminal option selects when to brake and how long to retreat after the drop.
TIMINGS = [(a, b) for a in range(0, 31, 2) for b in range(0, 61, 4)]


def evade(race, index):
    coast, retreat = TIMINGS[index]
    start = race.n
    trigger = None
    rows = []
    while True:
        key = ('right_jump' if race.n-start < coast or
               (trigger is not None and race.n-trigger >= retreat) else 'left')
        _, dead, x, y = race.env.frame(key)
        race.n += 1
        if not rows or rows[-1]['action'] != key or trigger == race.n-1:
            rows.append(dict(action=key, frames_executed=0))
        if race.trigger.isAnimation and trigger is None:
            trigger = race.n
        status = 'trigger' if trigger == race.n else 'moving'
        if dead:
            status = 'death'
        elif trigger and x >= 3367:
            status = 'past'
        elif (not trigger and race.n >= race.limit) or race.n-start >= 230:
            status = 'timeout'
        rows[-1].update(frames_executed=rows[-1]['frames_executed']+1, elapsed_frames=race.n,
                        x=round(x,3), y=round(y,3), delay='', status=status)
        if status in ('death', 'past', 'timeout'):
            return status, trigger, rows


def train_turn(race, model, seed, directory, turn, settings):
    approach(race, model, seed)
    snap, state = race.snapshot(), race.state()
    order = list(range(len(TIMINGS)))
    random.Random(seed).shuffle(order)
    with (directory/'timings.csv').open('w', newline='') as f:
        log = csv.writer(f)
        log.writerow(['option','coast','retreat','trigger_frame','last_frame','result','return'])
        for index in order:
            race.restore(snap)
            status, trigger, _ = evade(race, index)
            reward = (10 + (900-trigger)/4 - (race.n-trigger)/100
                      if status == 'past' else -2 if trigger else -4)
            log.writerow([index,*TIMINGS[index],trigger,race.n,status,reward])
            turn.learn([(state, index, reward, race.state(), 0.)])
    # Each option ends the task. Its Q target is the observed terminal return.
    for _ in range(1500):
        turn.update()
    turn.save(directory/'turn.npz', settings)


def train(race, model, seed, directory, budget, settings):
    race.reset(seed)
    rng = random.Random(seed)
    root = (race.snapshot(), race.state(), 55., [], [], [])
    nodes = [root]
    visited = {}
    high = 0
    start = time.perf_counter()
    with (directory / 'rollouts.csv').open('w', newline='') as f:
        log = csv.writer(f)
        log.writerow(['trial','parent','delay','frames','x','result','reward','wall_seconds'])
        for trial in range(1, budget + 1):
            def priority(node):
                snap, _, x, _, _, used = node
                lag = snap[0] - (x-55)/4
                return x - 11*lag - 54*len(used) + rng.uniform(0, 70)
            node = max(nodes, key=priority)
            snap, state, origin, history, trace, tried = node
            race.restore(snap)
            candidates = [a for a in range(len(DELAYS)) if a not in tried]
            if rng.random() < .6:
                a = rng.choice(candidates)
            else:
                q = forward(model.online, state)[-1]
                a = max(candidates, key=lambda i: q[i])
            tried.append(a)
            if len(tried) == len(DELAYS):
                nodes.remove(node)
            x, status, part = race.step(a)
            reward = (x-origin)/100 - (race.n-snap[0])/25
            if status == 'trigger':
                reward += 20
            elif status != 'land':
                reward -= 5
            nxt = race.state()
            transition = (state, a, reward, nxt, 1. if status == 'land' else 0.)
            path = history + [transition]
            log.writerow([trial,trace[-1]['trial'] if trace else 0,DELAYS[a],race.n,round(x,2),status,
                          round(reward,4),round(time.perf_counter()-start,3)])
            f.flush()
            for row in part:
                row['trial'] = trial
            if x > high+75 or status == 'trigger' or trial % 250 == 0:
                high = max(high, x)
                print(trial,status,round(x,1),race.n,'frontier',len(nodes),flush=True)
            if status == 'land':
                key = (int(x/12), int(part[-1]['y']/12), round(race.env.player.player.x_speed,1))
                lag = race.n - (x-55)/4
                if lag < visited.get(key, float('inf'))-.01 and lag < race.limit-780:
                    visited[key] = lag
                    nodes.append((race.snapshot(), nxt, x, path, trace+part, []))
            else:
                model.learn(n_step_transitions(path, len(path)))
            if status == 'trigger':
                write_rows(directory/'discovery.csv', trace+part, seed)
                # Replay only the agent's own experience with full-episode returns.
                for i in range(500):
                    model.learn(n_step_transitions(path, len(path)))
                    if i % 10 == 9:
                        if all(forward(model.online, s)[-1].argmax() == action for s, action, *_ in path):
                            model.save(directory/'white.npz',settings)
                            return
                print('continuing exploration',flush=True)
    raise RuntimeError('No verified policy within search budget')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--budget',type=int,default=3000)
    parser.add_argument('--evaluate',type=t.Path)
    parser.add_argument('--evade',action='store_true',help='train the final approach using a saved sprint policy')
    parser.add_argument('--turn',type=t.Path,help='evaluate the saved evasion network')
    args = parser.parse_args()
    race = Race(899)
    settings = dict(version=3, delays=DELAYS, limit=race.limit, seed=args.seed)
    settings = json.loads(json.dumps(settings))
    model = DQN(142,len(DELAYS),args.seed)
    testing = args.evaluate and (not args.evade or args.turn)
    directory = t.ROOT/'runs'/('evaluation' if testing else 'training')/datetime.now().strftime('%Y%m%d-%H%M%S-%f-white')
    directory.mkdir(parents=True)
    print(directory,flush=True)
    try:
        if not args.evaluate:
            train(race,model,args.seed,directory,args.budget,settings)
        model.load(t.resolve_run_path(args.evaluate) if args.evaluate else directory/'white.npz',settings)
        if args.evade or args.turn:
            turn = DQN(142,len(TIMINGS),args.seed,capacity=1024)
            turn_settings = dict(version=3, timings=[list(pair) for pair in TIMINGS], seed=args.seed)
            if not args.turn:
                train_turn(race, model, args.seed, directory, turn, turn_settings)
            turn.load(t.resolve_run_path(args.turn) if args.turn else directory/'turn.npz',turn_settings)
        results = []
        for seed in range(args.seed+1,args.seed+5):
            if args.evade or args.turn:
                rows = approach(race, model, seed)
                index = int(forward(turn.online, race.state())[-1].argmax())
                status,n,tail = evade(race, index)
                rows.extend(tail)
                if status != 'past':
                    raise RuntimeError(f'Failed evasion: {index}, {status}')
                info = dict(seed=seed,status=status,frames=n,seconds=n/60,pass_frames=race.n,
                            pass_seconds=race.n/60,option=index)
            else:
                status,n,x,rows = greedy(race,model,seed)
                info = dict(seed=seed,status=status,frames=n,seconds=n/60,x=x)
            write_rows(directory/f'episode_{seed:06}.csv',rows,seed)
            results.append(info)
            print(results[-1],flush=True)
        (directory/'results.json').write_text(json.dumps(results,indent=2))
        if not all(r['status'] in ('past','trigger') and r['frames']<900 for r in results):
            raise RuntimeError('Verification failed')
    finally:
        race.env.close()


if __name__ == '__main__':
    main()
