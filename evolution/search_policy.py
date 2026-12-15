"""Population and local action-timing search for Cat Mario."""
import json

def pole_approach_metrics(player_x, player_bottom, flag_x, flag_width, flag_top, margin=12):
    """Distance until the whole player clears the far edge and has headroom.

    Coordinates are world x and screen y; smaller screen y is higher.
    Zero requires both conditions at the same frame, not just the leading edge.
    """
    gap = max(0.0, flag_x + flag_width + margin - player_x)
    clearance = player_bottom - flag_top  # Negative is above the flag top.
    height_shortfall = max(0.0, clearance + margin)
    return gap + height_shortfall, gap, clearance


class RouteArchive:
    def __init__(self, limit=8, score_window=350):
        self.limit = limit
        self.score_window = score_window
        self.routes = []

    @staticmethod
    def distance(a, b):
        # Only compare actions actually reached by both candidates.
        end = min(a['frontier'], b['frontier'])
        return sum(x != y or dx != dy for x, y, dx, dy in zip(
            a['actions'][:end], b['actions'][:end], a['durations'][:end], b['durations'][:end]))

    def add(self, candidate):
        stage = int(candidate.get('trap_stage', 0))
        # Preserve the best representative of each observed end-trap milestone,
        # even when its reward is lower than the overall best.
        stage_best = max((r['reward'] for r in self.routes if int(r.get('trap_stage', 0)) == stage), default=float('-inf'))
        heights = [r['pole_metric'] for r in self.routes if r.get('pole_metric') is not None]
        novel_height = candidate.get('pole_metric') is not None and (not heights or candidate['pole_metric'] < max(heights))
        novel_milestone = (stage > 0 and candidate['reward'] > stage_best) or novel_height
        if self.routes and candidate['reward'] < self.routes[0]['reward'] - self.score_window and not novel_milestone:
            return False
        for i, existing in enumerate(self.routes):
            if self.distance(candidate, existing) == 0 and int(existing.get('trap_stage', 0)) == stage:
                if candidate['reward'] <= existing['reward']:
                    return False
                self.routes.pop(i)
                break
        pool = sorted(self.routes + [candidate], key=lambda r: r['reward'], reverse=True)
        best = pool[0]['reward']
        selected = [pool[0]]
        for milestone in (3, 2, 1):
            matching = next((r for r in pool if int(r.get('trap_stage', 0)) == milestone), None)
            if matching is not None and all(matching is not r for r in selected):
                selected.append(matching)
        high_attempts = sorted((r for r in pool if r.get('pole_metric') is not None),
                               key=lambda r: (r['pole_metric'], -r['reward']))
        reserved = 0
        for route in high_attempts:
            if len(selected) >= self.limit or reserved >= 2:
                break
            if all(route is not r for r in selected) and all(self.distance(route, prior) >= 2 for prior in selected):
                selected.append(route)
                reserved += 1
        remaining = [r for r in pool if r['reward'] >= best - self.score_window and all(r is not x for x in selected)]
        while remaining and len(selected) < self.limit:
            chosen = max(remaining, key=lambda route: (
                min(self.distance(route, prior) for prior in selected), route['reward']))
            selected.append(chosen)
            remaining.remove(chosen)
        self.routes = sorted(selected[:self.limit], key=lambda r: r['reward'], reverse=True)
        return any(candidate is r for r in self.routes)

    def save(self, path, frames):
        path.write_text(json.dumps({'version': 1, 'frames_per_action': frames, 'routes': self.routes}, indent=2), encoding='utf-8')


def pole_trial(route, trial, stairs=False):
    """Keep the approach through its last grounded frame and vary the launch."""
    step, count = route['stair_anchor' if stairs else 'pole_anchor']
    # Interleave short and long run-ups before refining by single frames.
    delay = (trial * 7) % 33
    hold = (18, 9, 6)[(trial // 33) % 3]
    actions = route['actions']
    durations = route['durations']
    suffix = ([('right', delay)] if delay else []) + [
        ('right_jump', hold), ('right', 72 - hold), ('left', 64)]
    if stairs:
        # Use the parent's travel time from stair entry to its last grounded
        # frame as a reference. Try launching both earlier and later.
        end_step, end_count = route['pole_anchor']
        elapsed = sum(durations[step-1:end_step-1]) + end_count - count
        run = max(1, elapsed + (trial * 7) % 25 - 12)
        lead = ([], [('right_jump', 10)], [('wait', 4)], [('left', 4)])[(trial // 25) % 4]
        suffix = lead + [('right', run), ('right_jump', 18), ('right', 55), ('left', 64)]
    start = step - 1
    prefix = list(zip(actions[:start], durations[:start])) + [(actions[start], count)]
    resume = end_step if stairs else step
    sequence = (prefix + suffix + list(zip(actions[resume:], durations[resume:])))[:len(actions)]
    operation = 'stair_runup' if stairs else 'pole_trial'
    return [a for a, _ in sequence], [d for _, d in sequence], operation, step + 1


def mutate(route, rng, names, weights, default_frames, strategy=None):
    actions = route['actions'].copy()
    durations = route['durations'].copy()
    frontier = min(len(actions), max(1, route['frontier']))
    # Change a short, deliberate sequence close enough to affect the obstacle.
    lo = max(0, frontier - 10)
    hi = max(lo + 1, min(len(actions), frontier - 1))
    index = rng.randrange(lo, hi)
    choices = ['retreat', 'wait', 'jump', 'timing']
    if route.get('safe_x', 0) >= 3100:
        choices.extend(['lure_return', 'lure_return', 'vault', 'vault', 'vault'])
    operation = strategy or rng.choice(choices)
    if operation == 'vault':
        # Begin earlier than the pole collision, build speed, then hold the jump.
        lo = max(0, frontier - 30)
        hi = max(lo + 1, min(len(actions), frontier - 4))
        index = rng.randrange(lo, hi)
        sequence = [('right', rng.randint(5, 18)), ('right_jump', rng.randint(10, 22)),
                    ('right', rng.randint(5, 18)), ('left', rng.randint(4, 18))]
        for offset, (action, duration) in enumerate(sequence):
            if index + offset < len(actions):
                actions[index + offset], durations[index + offset] = action, duration
    elif operation == 'lure_return':
        # Propose a multi-action detour; the environment still decides whether it works.
        sequence = [('right_jump', rng.randint(8, 24)), ('right', rng.randint(8, 24)),
                    ('left', rng.randint(12, 36)), ('wait', rng.randint(4, 24))]
        for offset, (action, duration) in enumerate(sequence):
            if index + offset < len(actions):
                actions[index + offset] = action
                durations[index + offset] = duration
    elif operation == 'retreat':
        # Momentum takes time to reverse, so hold left for 12–32 frames.
        actions[index] = rng.choice(('left', 'left', 'left_jump'))
        durations[index] = rng.randint(12, 32)
        if index + 1 < len(actions):
            actions[index + 1] = rng.choice(('wait', 'right', 'right_jump'))
            durations[index + 1] = rng.randint(4, 16)
    elif operation == 'wait':
        actions[index] = 'wait'
        durations[index] = rng.randint(8, 36)
        if index + 1 < len(actions):
            actions[index + 1] = rng.choice(('right', 'right_jump', 'jump'))
            durations[index + 1] = rng.randint(4, 16)
    elif operation == 'jump':
        actions[index] = rng.choice(('jump', 'right_jump', 'left_jump'))
        durations[index] = rng.randint(2, 20)
    elif operation == 'timing':
        delta = rng.choice((-4, -3, -2, -1, 1, 2, 3, 4))
        durations[index] = max(1, min(default_frames * 3, durations[index] + delta))
    else:
        raise ValueError(f'Unknown strategy: {operation}')
    return actions, durations, operation, index + 1


def trajectory_samples(rows, interval=30):
    """Sample recorded positions by elapsed game frames (a heuristic, not visual proof)."""
    result = []
    frame = 0
    next_sample = interval
    for row in rows:
        frame += int(row['frames_executed'])
        while frame >= next_sample:
            result.append([float(row['x']), float(row['y'])])
            next_sample += interval
    return result


def distinct_trajectory(candidate, previous, threshold=40, required=5):
    """Require differences at five sampled times; replay is needed to judge visually."""
    for other in previous:
        count = sum(1 for (x,y), (ox,oy) in zip(candidate, other['trajectory'])
                    if (x-ox)**2 + (y-oy)**2 >= threshold**2)
        if count < required:
            return False
    return True


def exchange_best(branches):
    """Offer each branch the best route from another branch, from one snapshot."""
    snapshot = {name: list(archive.routes) for name, archive in branches.items()}
    events = []
    for target, archive in branches.items():
        donors = [(name, routes[0]) for name, routes in snapshot.items() if name != target and routes]
        if not donors:
            continue
        source, route = max(donors, key=lambda entry: entry[1]['reward'])
        accepted = archive.add(route.copy())
        events.append({'from_branch':source, 'to_branch':target, 'reward':route['reward'],
                       'source_run':route.get('source', ''), 'source_episode':route.get('episode', ''),
                       'accepted':int(accepted)})
    return events
