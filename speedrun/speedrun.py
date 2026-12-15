"""Full-stage visual demonstration adaptation, timing search and behavior cloning."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from train_white import Race
import train as t

# yosshii https://youtu.be/Rtp7Xv09k0I (visual landmarks, no input log).
# Python timing calibration from simulator trials. Durations are game frames.
R, J, L, B = 'right', 'right_jump', 'left', 'left_jump'
PREFIX = [(R,56),(J,53),(R,32),(J,2),(R,32),(J,156),  # pipes and gaps
          (R,48),(J,53),(R,32),(J,3),(R,12),(J,25),  # middle blocks
          (R,8),(J,20),(R,12),(J,25),(R,8),(J,59),(R,12),(J,68),
          (R,56)]  # under cloud
# White enemies, beam, run-up, vault, return. First is the slower calibration.
BASE = (23,40,69,49,50,43)
FAST = (25,40,62,44,50,44)
TARGET = 17.267


def suffix(timing):
    return list(zip([J,L,J,L,R,J,B], (*timing,100)))


def play(race, policy, seed, log, tag, collect=False):
    race.reset(seed)
    samples = []
    flag = tower = white = None
    status = 'timeout'
    while race.n < 2000:
        state = race.state()
        key, duration = ('wait', 550) if flag else policy(state)
        start = race.n
        for _ in range(duration):
            won, dead, x, y = race.env.frame(key)
            race.n += 1
            if race.trigger.isAnimation and white is None:
                white = race.n
            if race.env.player._inGoal_tower and tower is None:
                tower = race.n
            if dead or race.env.false_clear or won:
                status = 'clear' if won and tower and flag and not dead else 'failed'
                break
            if not flag and race.env.player.player.goal is not None:
                flag = race.n
                break
            if race.n >= 2000:
                break
        used = race.n - start
        log.writerow([tag,seed,start,key,used,round(x,3),round(y,3),status if won or dead or race.env.false_clear else ''])
        if collect and key != 'wait':
            samples.append((state, (key, used)))
        if won or dead or race.env.false_clear:
            break
    result = dict(seed=seed, status=status, white=white, flag=flag, tower=tower, end=race.n,
                  flag_seconds=flag/60 if flag else None, below_reference=bool(status=='clear' and flag/60 < TARGET))
    return result, samples


def search(race, log, out, trials):
    best = None
    with out.open('w',encoding='utf8') as stream:
        # Probe nearby take-off and reversal timings. All candidates start at frame zero.
        timings = [BASE, FAST]
        for delta in (1,-1,2,-2):
            for turn in (0,-1,1,-2,2):
                timings.append((*FAST[:4],50+delta,44+turn))
        for i, timing in enumerate(timings[:trials]):
            actions = iter(PREFIX + suffix(timing))
            result, samples = play(race, lambda _: next(actions, ('wait',550)),43,log,f'trial{i}',True)
            print(json.dumps(dict(trial=i,timing=timing,**result)),file=stream,flush=True)
            if result['status']=='clear' and (best is None or result['flag'] < best[0]['flag']):
                best = result, samples
                print('Best',timing,result,flush=True)
    if best is None:
        raise RuntimeError('No verified demonstration')
    return best


def fit(samples, path):
    # Cross-entropy classification of key + duration from current observations only.
    vocab = sorted(set(action for _,action in samples))
    x = np.stack([s for s,_ in samples])
    y = np.array([vocab.index(a) for _,a in samples])
    mean = x.mean(axis=0)
    scale = x.std(axis=0).clip(.1)
    x = (x-mean)/scale
    rng = np.random.default_rng(43)
    w = rng.normal(0,.1,(x.shape[1],128))
    v = rng.normal(0,.05,(128,len(vocab)))
    for epoch in range(3000):
        h = np.tanh(x @ w)
        z = h @ v
        p = np.exp(z-z.max(axis=1,keepdims=True))
        p /= p.sum(axis=1,keepdims=True)
        if p[np.arange(len(y)),y].min() > .98:
            break
        p[np.arange(len(y)),y] -= 1
        grad = (p @ v.T)*(1-h*h)
        v -= .01*h.T @ p
        w -= .01*x.T @ grad
    if not np.array_equal(z.argmax(axis=1),y):
        raise RuntimeError('Imitation did not converge')
    np.savez(path,w=w,v=v,mean=mean,scale=scale,keys=[k for k,_ in vocab],frames=[n for _,n in vocab])
    print('Samples',len(y),'epochs',epoch+1)


def load(path):
    with np.load(path,allow_pickle=False) as data:
        m = dict(data)
    def predict(state):
        x = (state-m['mean'])/m['scale']
        index = (np.tanh(x @ m['w']) @ m['v']).argmax()
        return str(m['keys'][index]), int(m['frames'][index])
    return predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluate', type=Path, help='model.npz, relative to repository root')
    parser.add_argument('--visible',action='store_true')
    parser.add_argument('--trials',type=int,default=22,choices=range(1,23))
    args = parser.parse_args()
    out = t.ROOT/'runs'/'speedrun'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    print(out,flush=True)
    race = Race(2000, args.visible)
    try:
        with (out/'actions.csv').open('w',newline='') as stream:
            log = csv.writer(stream)
            log.writerow(['run','seed','start_frame','key','frames','end_x','end_y','result'])
            if not args.evaluate:
                best, samples = search(race,log,out/'search.jsonl',args.trials)
                model = out/'model.npz'
                fit(samples,model)
            else:
                model = t.ROOT/args.evaluate
            policy = load(model)
            results = []
            for seed in ([43] if args.visible else [43,101,202,303]):
                result,_ = play(race,policy,seed,log,'policy')
                results.append(result)
                print(result,flush=True)
            (out/'results.json').write_text(json.dumps(dict(model=str(model),runs=results),indent=2))
            if any(r['status']!='clear' or (not args.evaluate and r['flag']!=best['flag']) for r in results):
                raise RuntimeError('Policy failed verification')
    finally:
        race.env.close()


if __name__ == '__main__':
    main()

