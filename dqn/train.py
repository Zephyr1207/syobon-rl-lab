import argparse, csv, itertools, json, os, random, shutil, subprocess, sys, types
import multiprocessing
import math
import queue
import traceback
import time
from multiprocessing.util import Finalize
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GAME = ROOT / 'game'
sys.path.insert(0, str(GAME))
os.chdir(GAME)
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')

# The original game uses xlrd 1.2 to read xlsx, which is incompatible with modern Python.
import openpyxl
class Workbook:
    def __init__(self, filename):
        self.book = openpyxl.load_workbook(filename, data_only=True)
    def sheet_by_name(self, name):
        sheet = self.book[name]
        columns = list(sheet.iter_cols(values_only=True))
        return types.SimpleNamespace(ncols=len(columns), col_values=lambda i: [v if v is not None else '' for v in columns[i]])
xlrd = types.ModuleType('xlrd')
xlrd.open_workbook = Workbook
xlrd.biffh = types.SimpleNamespace(XLRDError=KeyError)
sys.modules['xlrd'] = xlrd

import numpy as np
import pygame
from Image import LoadImage
from Sound import Sound
from Stage import Stage
from Player import Player
from Enemy import Enemy
from Sprite import SpriteBlock, SpritePlayer
from Text import Text
from dqn import DQN, forward, n_step_transitions
from search_policy import trajectory_samples, distinct_trajectory, pole_approach_metrics

ACTIONS = {'right': (pygame.K_RIGHT,), 'right_jump': (pygame.K_RIGHT, pygame.K_z),
           'jump': (pygame.K_z,), 'left': (pygame.K_LEFT,), 'left_jump': (pygame.K_LEFT, pygame.K_z),
           'wait': (), 'down': (pygame.K_DOWN,)}
VAULT_REWARD = 25
GAMMA_PER_FRAME = 0.99 ** (1 / 8)
OBSERVATION_SIZE = 32

class Keys:
    def __init__(self, keys): self.keys = keys
    def __getitem__(self, key): return key in self.keys

class Environment:
    def __init__(self, visible=False, worker_id=None):
        if visible and worker_id is not None:
            os.environ['SDL_VIDEO_WINDOW_POS'] = f'{((worker_id - 1) % 2) * 500},{((worker_id - 1) // 2) * 460}'
        pygame.init()
        self.screen = pygame.display.set_mode((480, 420), 0 if visible else pygame.HIDDEN)
        pygame.display.set_caption(f'Cat Mario RL - {worker_id}' if worker_id else 'Cat Mario RL - Replay')
        LoadImage(); Sound(); Text()
        self.visible = visible
        self.clock = pygame.time.Clock()
        self.original_keys = pygame.key.get_pressed
        self.recorder = None
    def reset(self):
        self.false_clear = False
        SpritePlayer.initial_x, SpritePlayer.initial_y, SpritePlayer.initial_scroll_sum = 55, 320, 0
        SpritePlayer.scroll = SpritePlayer.scroll_sum = 0
        self.stage = Stage(self.screen, 1, '1-1')
        self.player = Player(self.screen, self.stage)
        self.enemy = Enemy(self.screen)
        flag = next((b for b in Stage.block_object_list if b.name == 'goal_pole' and b.data == 9.1), None)
        self.flag_x = float(flag.x) if flag is not None else None
        self.flag_top = float(flag.rect.top) if flag is not None else None
        self.flag_width = float(flag.rect.width) if flag is not None else None
        self.goal_fish = next((e for e in Stage.enemy_object_list
                               if e.name == 'fish2' and self.flag_x is not None and e.x > self.flag_x), None)
    def frame(self, action):
        for event in pygame.event.get():
            if event.type == pygame.QUIT: raise RuntimeError('Game window closed')
        pygame.key.get_pressed = lambda: Keys(ACTIONS[action])
        self.screen.fill((160, 180, 250))
        animation_finished = self.player.goal_animation()
        # The original timer can expire even if the character is stuck at the pole.
        # A real clear requires the castle entry as well as completion of the animation.
        self.false_clear = bool(animation_finished and not self.player._inGoal_tower)
        won = bool(animation_finished and self.player._inGoal_tower and not self.player.player.isDeath)
        if not animation_finished:
            self.player.dokan_animation()
            self.player.death_animation()
            self.player.update(); self.enemy.update(); self.player.item_animation(); self.stage.update(); Text.update()
        if self.recorder is not None:
            self.recorder.capture(self.screen, force=won or self.false_clear or self.player.player.isDeath)
        if self.visible:
            pygame.display.flip(); self.clock.tick(60)
        p = self.player.player
        return won, p.isDeath, float(p.x + SpritePlayer.scroll_sum), float(p.y)
    def close(self):
        pygame.key.get_pressed = self.original_keys
        pygame.quit()

def arguments():
    p = argparse.ArgumentParser(description='Train Cat Mario using DQN with n-step returns.')
    limit = p.add_mutually_exclusive_group()
    limit.add_argument('--episodes', type=int, default=None, help='maximum attempts (default: 100)')
    limit.add_argument('--until-clear', action='store_true', help='continue without an episode limit until a level is cleared')
    p.add_argument('--max-steps', type=int, help='maximum decisions per episode (combined: 1250, otherwise 500)')
    p.add_argument('--frames', type=int, default=8, help='long action duration; the DQN can also choose a 1-frame action')
    p.add_argument('--n-step', type=int, default=8, help='decisions per n-step return')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--visible', action='store_true', help='show windows (default)')
    p.add_argument('--headless', action='store_true', help='run without visible windows')
    p.add_argument('--workers', type=int, default=4, help='parallel game environments (default: 4)')
    p.add_argument('--solutions', type=int, default=1, help='distinct clear trajectories to find before stopping (default: 1)')
    p.add_argument('--replay', type=Path, help='replay a recorded episode CSV')
    p.add_argument('--resume', type=Path, help='resume from a DQN checkpoint or its run directory')
    p.add_argument('--combined', type=Path, help='evaluate a combined DQN policy bundle')
    p.add_argument('--auto-curriculum', action='store_true',
                   help='adapt practice to failures; with --combined also optimize clear time')
    p.add_argument('--require-vault', action='store_true',
                   help='only accept speed records that also earn the extra vault bonus')
    p.add_argument('--practice', action='append', nargs=2, default=[], metavar=('CSV', 'X'),
                   help='replay an episode to world X before giving control to DQN; repeatable')
    p.add_argument('--practice-only', action='store_true',
                   help='rotate practice starts every training episode; evaluation still starts at level start')
    p.add_argument('--evaluate', action='store_true',
                   help='run the checkpoint from the level start with fixed weights and no exploration')
    p.add_argument('--gap-cloud-practice', type=Path, metavar='CSV',
                   help='add practice at x=2650 and 2850 using a replay that reaches both')
    p.add_argument('--eval-every', type=int, default=None,
                   help='evaluate during training every N episodes (0 disables it)')
    p.add_argument('--eval-episodes', type=int, default=4,
                   help='fixed whole-level evaluation attempts per checkpoint')
    p.add_argument('--test-run', action='store_true', help='save development tests under runs/tests')
    p.add_argument('--no-record', action='store_true', help='disable time-lapse recording')
    p.add_argument('--record-every', type=int, default=12, help='capture every N game frames (default: 12)')
    p.add_argument('--video-fps', type=int, default=30, help='time-lapse playback frames per second (default: 30)')
    return p.parse_args()

class TimeLapse:
    def __init__(self, path, ffmpeg, every, fps, worker):
        self.every = every
        self.frame_number = 0
        self.last_sample = 0
        self.worker = worker
        self.label = ''
        self.first_in_episode = True
        self.font = pygame.font.Font(None, 25)
        self.path = path
        command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
                   '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', '480x420',
                   '-framerate', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
                   '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', str(path)]
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))

    def start_episode(self, episode):
        self.label = f'Episode {episode}  |  Window {self.worker}'
        self.first_in_episode = True

    def capture(self, screen, force=False):
        self.frame_number += 1
        if not self.first_in_episode and self.frame_number % self.every and not force:
            return
        self.first_in_episode = False
        image = screen.copy()
        label = self.font.render(self.label, True, (255, 255, 255), (0, 0, 0))
        image.blit(label, (4, 4))
        try:
            self.proc.stdin.write(pygame.image.tobytes(image, 'RGB'))
        except BrokenPipeError:
            raise RuntimeError(f'FFmpeg failed while recording {self.path}')
        self.last_sample = self.frame_number

    def close(self):
        self.proc.stdin.close()
        error = self.proc.stderr.read().decode('utf-8', errors='replace')
        self.proc.stderr.close()
        code = self.proc.wait()
        if code:
            raise RuntimeError(f'FFmpeg failed ({code}) while recording {self.path}: {error}')

WORKER_ENV = None
WORKER_ID = None
WORKER_RECORDER = None

def finish_recording(recorder, status_path):
    try:
        recorder.close()
        status_path.write_text('ok', encoding='utf-8')
    except Exception as exc:
        status_path.write_text(f'error: {exc}', encoding='utf-8')
        print(f'錄影結束失敗：{exc}', file=sys.stderr, flush=True)

def start_worker(counter, visible, recording):
    global WORKER_ENV, WORKER_ID, WORKER_RECORDER
    with counter.get_lock():
        counter.value += 1
        WORKER_ID = counter.value
    if not visible:
        os.environ['SDL_VIDEODRIVER'] = 'dummy'
    WORKER_ENV = Environment(visible, WORKER_ID)
    if recording is not None:
        video_dir, ffmpeg, every, fps = recording
        video_path = Path(video_dir) / f'window_{WORKER_ID:02}.mp4'
        WORKER_RECORDER = TimeLapse(video_path, ffmpeg, every, fps, WORKER_ID)
        status_path = Path(video_dir) / f'window_{WORKER_ID:02}.status'
        Finalize(WORKER_RECORDER, finish_recording, args=(WORKER_RECORDER, status_path), exitpriority=10)

def worker_loop(counter, visible, recording, tasks, results):
    try:
        start_worker(counter, visible, recording)
        while True:
            try:
                task = tasks.get(timeout=0.05)
            except queue.Empty:
                # SDL window events must be handled on the thread that created it.
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        raise RuntimeError(f'視窗 {WORKER_ID} 已關閉')
                continue
            if task is None:
                break
            results.put(('ok', run_episode(task)))
    except Exception:
        results.put(('error', traceback.format_exc()))

class WorkerPool:
    def __init__(self, workers, counter, visible, recording):
        self.tasks = multiprocessing.Queue()
        self.results = multiprocessing.Queue()
        self.processes = [multiprocessing.Process(target=worker_loop, args=(counter, visible, recording, self.tasks, self.results)) for _ in range(workers)]

    def __enter__(self):
        for process in self.processes:
            process.start()
        return self

    def submit(self, task):
        self.tasks.put(task)

    def get(self):
        while True:
            try:
                kind, value = self.results.get(timeout=0.2)
                if kind == 'error':
                    raise RuntimeError(f'訓練視窗發生錯誤：\n{value}')
                return value
            except queue.Empty:
                if any(not process.is_alive() for process in self.processes):
                    raise RuntimeError('訓練視窗程序意外停止，請檢查錯誤訊息。')

    def __exit__(self, exc_type, exc, tb):
        for _ in self.processes:
            self.tasks.put(None)
        for process in self.processes:
            process.join(timeout=5 if exc_type else None)
            if process.is_alive():
                process.terminate()
                process.join()
        self.tasks.close()
        self.results.close()

def observe(env, safe_x, vault_pass):
    player = env.player.player
    x = float(player.x + SpritePlayer.scroll_sum)
    y = float(player.y)
    fish = env.goal_fish
    block_tops = []
    for offset in (-26, 0, 26, 54, 90):
        screen_x = player.rect.centerx + offset
        below = (b.rect.top for b in Stage.block_object_list
                 if not b.isHide and b.name not in SpriteBlock.BG
                 and b.name not in ('goal_pole', 'end')
                 and b.rect.left <= screen_x < b.rect.right and b.rect.top >= y)
        block_tops.append(np.clip((min(below, default=y+160) - y) / 160, 0, 1))
    enemies = sorted((e for e in Stage.enemy_object_list if e.isDraw and not e.isRemove),
                     key=lambda e: abs(e.x - x))[:3]
    nearby = []
    for enemy in enemies:
        nearby.extend((1, (enemy.x - x)/160, (enemy.rect.top - y)/160,
                       enemy.x_speed/8, enemy.y_speed/8))
    nearby.extend([0] * (15 - len(nearby)))
    flag_x = env.flag_x if env.flag_x is not None else x + 480
    active_fish = fish is not None and fish.isDraw and not fish.isRemove
    values = [
        x/4000, y/420, player.x_speed/4, player.y_speed/10,
        player.isGrounding, player.isJump, player.max_speed/4,
        (safe_x-x)/160, (flag_x-x)/480, vault_pass,
        bool(active_fish and fish.specific.isAnimation),
        (fish.rect.top-y)/160 if active_fish else 0,
        *block_tops, *nearby,
    ]
    return np.clip(np.array(values, dtype=np.float32), -3, 3)


def action_choices(frames):
    return [(action, duration) for action in ACTIONS for duration in sorted({1, frames})]


def forced_animation(player):
    if player.goal is not None:
        return 'goal'
    pipe = player.dive_dokan
    return 'flying_pipe' if pipe is not None and pipe.data == 20.2 else None


def exploration_rate(base, x):
    if base == 0 or not 2650 <= x < 3100:
        return base
    return min(1.0, base + 0.10)


def run_episode(task, *, demonstration=None):
    started = time.perf_counter()
    episode, seed, weights, epsilon, choices, max_steps, practice, record, *options = task
    proposal = options[0] if options else {}
    game_seed = practice['game_seed'] if practice else seed + episode
    random.seed(game_seed)
    rng = np.random.default_rng(seed + episode)
    env = WORKER_ENV
    env.reset()
    recorder = WORKER_RECORDER if record else None
    if recorder is not None:
        recorder.start_episode(episode)
        env.recorder = recorder
    safe_x = max_x = float(env.player.player.x)
    max_control_x = start_x = safe_x
    reward = 0.0
    frames = 0
    vault_pass = False
    pole_metric = pole_gap = pole_clearance = None
    rows, transitions = [], []
    result = 'timeout'
    won = dead = False
    goal_step = pipe_step = None

    def advance(action, duration, phase='dqn', stop_x=None):
        nonlocal safe_x, max_x, frames, vault_pass, pole_metric, pole_gap, pole_clearance
        nonlocal won, dead, goal_step, pipe_step, result, max_control_x
        raw = discounted = 0.0
        discount = 1.0
        bonus = 0
        for count in range(1, duration + 1):
            won, dead, x, y = env.frame(action)
            frames += 1
            max_x = max(max_x, x)
            player = env.player.player
            animation = forced_animation(player)
            if animation == 'goal' and goal_step is None:
                goal_step = len(transitions) + 1
            if animation == 'flying_pipe' and pipe_step is None:
                pipe_step = len(transitions) + 1
            old_safe = safe_x
            if not dead and animation is None:
                max_control_x = max(max_control_x, x)
                if player.isGrounding and y < 420:
                    safe_x = max(safe_x, x)
            frame_reward = safe_x - old_safe - (0.1 if options else 0.01)
            if not dead and animation is None and env.flag_x is not None:
                if env.flag_x-100 <= x <= env.flag_x + env.flag_width + 52:
                    metric, gap, clearance = pole_approach_metrics(
                        x, y + player.height, env.flag_x, env.flag_width, env.flag_top)
                    if pole_metric is None or metric < pole_metric:
                        pole_metric, pole_gap, pole_clearance = metric, gap, clearance
                    if metric == 0 and not vault_pass:
                        frame_reward += VAULT_REWARD
                        bonus = VAULT_REWARD
                        vault_pass = True
            if won:
                frame_reward += 1000
                result = 'clear'
            elif dead or env.false_clear:
                frame_reward -= 20
                result = 'death' if dead else 'stuck_goal'
            raw += frame_reward
            discounted += discount * frame_reward
            discount *= GAMMA_PER_FRAME
            if (result != 'timeout' or (animation and phase in ('dqn', 'practice'))
                    or (stop_x is not None and x >= stop_x)):
                break
        fish = env.goal_fish
        rows.append(dict(
            episode=episode, game_seed=game_seed, step=len(rows)+1, action=action,
            elapsed_frames=frames, game_seconds=round(frames / 60, 4),
            frames_executed=count, phase=phase, policy='', automatic=int(phase in ('goal', 'flying_pipe')),
            epsilon=None, exploratory=None,
            frames_requested=duration if phase == 'dqn' else None,
            x=round(x, 2), y=round(y, 2),
            x_speed=round(float(player.x_speed), 2), y_speed=round(float(player.y_speed), 2),
            grounded=int(player.isGrounding), goal_started=int(player.goal is not None),
            fish_triggered=int(fish is not None and fish.specific.isAnimation),
            fish_y=fish.rect.top if fish is not None and fish.isDraw and not fish.isRemove else None,
            vault_pass=int(vault_pass), vault_bonus=bonus if phase != 'practice' else 0,
            reward=round(raw, 3) if phase != 'practice' else 0,
            dead=int(dead), cleared=int(won),
        ))
        return raw, discounted, discount

    try:
        if practice:
            target = practice['x']
            for action, duration in practice['actions']:
                advance(action, duration, phase='practice', stop_x=None if practice.get('exact') else target)
                player = env.player.player
                if result != 'timeout' or forced_animation(player):
                    break
                start_x = float(player.x + SpritePlayer.scroll_sum)
                if not practice.get('exact') and start_x >= target:
                    break
            missed = (abs(start_x-target) > 0.01 if practice.get('exact') else start_x < target)
            if missed:
                raise RuntimeError(f"Practice replay missed x={target}")
            if result != 'timeout' or forced_animation(env.player.player):
                raise RuntimeError(f"Practice replay did not reach x={target} with input available: {practice['path']}")
        state = observe(env, safe_x, vault_pass)
        combined = isinstance(weights, dict)
        policy = 'front' if combined else 'single'
        if combined and practice:
            policy = practice.get('policy', policy)
        for _ in range(max_steps):
            player = env.player.player
            world_x = player.x + SpritePlayer.scroll_sum
            # Latch each handoff so retreating never reactivates the previous policy.
            if combined:
                if policy == 'front' and world_x >= weights['bridge_x']:
                    policy = 'bridge'
                if policy == 'bridge' and world_x >= weights['goal_x'] and player.isGrounding:
                    policy = 'finish'
            teaching = demonstration is not None and policy in ('single', 'bridge')
            rate = exploration_rate(epsilon, player.x + SpritePlayer.scroll_sum)
            exploring = rng.random() < rate
            if len(transitions) in proposal:
                action_index = choices.index(proposal[len(transitions)])
                exploring = True
            elif teaching:
                action_index = choices.index(next(demonstration))
            elif exploring:
                action_index = int(rng.integers(len(choices)))
            else:
                active = weights[policy] if combined else weights
                action_index = int(forward(active, state)[-1].argmax())
            action, duration = choices[action_index]
            raw, discounted, discount = advance(action, duration)
            rows[-1]['policy'] = policy
            if teaching:
                rows[-1]['phase'] = 'demonstration'
            rows[-1].update(epsilon=round(rate, 4), exploratory=int(exploring))
            animation = forced_animation(env.player.player)
            if animation and result == 'timeout':
                # Credit locked-input frames to the last decision the player controlled.
                auto_raw, auto_discounted, auto_discount = advance('wait', 1000, phase=animation)
                if result == 'timeout':
                    raise RuntimeError(f'{animation} animation exceeded its expected frame limit.')
                raw += auto_raw
                discounted += discount * auto_discounted
                discount *= auto_discount
            reward += raw
            next_state = observe(env, safe_x, vault_pass)
            transitions.append((state, action_index, discounted / 25, next_state,
                                discount if result == 'timeout' else 0.0))
            state = next_state
            if result != 'timeout':
                break
    finally:
        env.recorder = None
        if recorder is not None and recorder.frame_number and recorder.last_sample != recorder.frame_number:
            recorder.capture(env.screen, force=True)
    return dict(episode=episode, worker=WORKER_ID, decisions=len(transitions),
                frames=frames, game_seconds=round(frames / 60, 4),
                wall_seconds=round(time.perf_counter() - started, 4),
                death_x=rows[-1]['x'] if dead else None,
                result=result, max_x=round(max_x, 2), safe_x=round(safe_x, 2),
                practice_x=practice['x'] if practice else None, start_x=round(start_x, 2),
                max_control_x=round(max_control_x, 2), pipe_step=pipe_step,
                goal_step=goal_step, pole_metric=pole_metric, pole_gap=pole_gap,
                pole_clearance=pole_clearance, vault_pass=int(vault_pass),
                reward=round(reward, 3), rows=rows, transitions=transitions)


def resolve_run_path(path):
    path = path if path.is_absolute() else ROOT / path
    if path.exists():
        return path
    # Preserve old commands that referenced runs/<timestamp> before the split.
    try:
        parts = path.relative_to(ROOT / 'runs').parts
    except ValueError:
        return path
    if parts and parts[0] not in ('training', 'tests'):
        for group in ('training', 'tests'):
            candidate = ROOT / 'runs' / group / Path(*parts)
            if candidate.exists():
                return candidate
    return path

def recorded_actions(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f'No actions in {path}')
    seed = rows[0].get('game_seed')
    if not seed:
        config = json.loads((path.parent / 'config.json').read_text(encoding='utf-8'))
        seed = config['seed'] + int(rows[0]['episode'])
    return int(seed), [(row['action'], int(row['frames_executed'])) for row in rows]


def load_practice(raw_path, raw_x):
    path = resolve_run_path(Path(raw_path)).resolve()
    x = float(raw_x)
    if not math.isfinite(x) or x <= 55:
        raise ValueError('Practice X must be a finite world coordinate greater than 55.')
    seed, actions = recorded_actions(path)
    if any(action not in ACTIONS or frames < 1 for action, frames in actions):
        raise ValueError(f'Invalid action or duration in {path}')
    return dict(path=str(path), x=x, game_seed=seed, actions=actions)


def replay(args):
    if args.headless: os.environ['SDL_VIDEODRIVER'] = 'dummy'
    env = Environment(not args.headless)
    try:
        replay_path = resolve_run_path(args.replay)
        seed, actions = recorded_actions(replay_path)
        random.seed(seed)
        env.reset()
        for action, duration in actions:
            for _ in range(duration):
                won, dead, x, y = env.frame(action)
                if won or dead or env.false_clear: break
            if won or dead or env.false_clear: break
        print(f'Replay: x={x:.1f}, death={dead}, clear={won}, stuck_goal={env.false_clear}')
    finally:
        env.close()

def write_action_log(directory, episode, rows):
    filename = f'episode_{episode:06}.csv'
    with (directory / filename).open('w', newline='', encoding='utf-8-sig') as log:
        actions = csv.DictWriter(log, fieldnames=list(rows[0]))
        actions.writeheader()
        actions.writerows(rows)
    return filename


def evaluate_checkpoint(pool, learner, choices, args, logdir):
    trial_dir = logdir / 'evaluations' / f'after_{learner.episodes:06}'
    trial_dir.mkdir(parents=True)
    weights = [param.copy() for param in learner.online]
    results = []
    for first in range(1, args.eval_episodes + 1, args.workers):
        stop = min(first + args.workers, args.eval_episodes + 1)
        for episode in range(first, stop):
            pool.submit((episode, args.seed + 1_000_000, weights, 0.0, choices,
                         args.max_steps, None, False))
        for _ in range(first, stop):
            item = pool.get()
            item.pop('transitions')
            item['action_log'] = write_action_log(trial_dir, item['episode'], item.pop('rows'))
            results.append(item)
    with (trial_dir / 'episodes.csv').open('w', newline='', encoding='utf-8-sig') as log:
        writer = csv.DictWriter(log, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(sorted(results, key=lambda item: item['episode']))
    distances = [item['max_control_x'] for item in results]
    return dict(
        clears=sum(item['result'] == 'clear' for item in results),
        vaults=sum(item['vault_pass'] for item in results),
        flags=sum(item['goal_step'] is not None for item in results),
        passed_2600=sum(x >= 2600 for x in distances),
        median_x=float(np.median(distances)),
        best_x=max(distances),
    )


def main():
    args = arguments()
    if args.require_vault and not (args.auto_curriculum and args.combined):
        raise SystemExit('--require-vault is for --combined --auto-curriculum')
    if args.max_steps is None:
        args.max_steps = 1250 if args.combined or args.auto_curriculum else 500
    if args.auto_curriculum and (args.evaluate or args.replay or (args.combined and args.until_clear)):
        raise SystemExit('Automatic practice requires training. Combined optimization needs a finite run.')
    if args.combined:
        if args.resume or args.replay:
            raise SystemExit('--combined cannot be used with --resume or --replay')
        args.evaluate = not args.auto_curriculum
        args.combined = str(resolve_run_path(args.combined).resolve())
    if args.eval_every is None:
        args.eval_every = 0 if args.evaluate or args.replay or args.combined else 100
    if args.gap_cloud_practice:
        args.practice.extend((str(args.gap_cloud_practice), x) for x in (2650, 2850))
    if args.practice_only and (not args.practice or args.until_clear or args.replay):
        raise SystemExit('--practice-only requires practice starts and a finite training run.')
    if args.episodes is None and not args.until_clear:
        args.episodes = 100
    if min(args.max_steps, args.frames, args.workers, args.record_every,
           args.video_fps, args.solutions, args.n_step) < 1 or (args.episodes is not None and args.episodes < 1):
        raise SystemExit('All count and duration arguments must be positive.')
    if args.headless and args.visible:
        raise SystemExit('Choose either --visible or --headless.')
    if args.eval_every < 0 or args.eval_episodes < 1 or (args.evaluate and args.eval_every):
        raise SystemExit('--eval-every is for training and requires a nonnegative interval and positive --eval-episodes.')
    if args.auto_curriculum and (args.practice or (args.combined and args.eval_every)):
        raise SystemExit('Automatic practice chooses its own starts. Combined validation is automatic.')
    if args.evaluate and (not (args.resume or args.combined) or args.practice or args.until_clear or args.replay):
        raise SystemExit('--evaluate requires --resume and a finite episode limit; it starts from the level start.')
    if args.replay:
        replay(args)
        return
    ffmpeg = None if args.no_record else shutil.which('ffmpeg')
    if not args.no_record and ffmpeg is None:
        raise SystemExit('找不到 FFmpeg，請使用 --no-record 關閉錄影。')
    choices = action_choices(args.frames)
    learner = DQN(OBSERVATION_SIZE, len(choices), args.seed)
    settings = dict(version=3, n_step=args.n_step, choices=[list(c) for c in choices],
                    observations=OBSERVATION_SIZE, gamma_per_frame=GAMMA_PER_FRAME, seed=args.seed)
    resume_path = None
    bundle = None
    if args.combined:
        with np.load(args.combined, allow_pickle=False) as data:
            if json.loads(data['choices'].item()) != settings['choices']:
                raise SystemExit('Combined model requires matching action durations.')
            bundle = {name: [data[f'{name}_{i}'] for i in range(len(learner.online))]
                      for name in ('front', 'bridge', 'finish')}
            bundle.update(bridge_x=float(data['bridge_x']), goal_x=float(data['goal_x']))
            for name in ('front', 'bridge', 'finish'):
                if any(a.shape != b.shape for a, b in zip(bundle[name], learner.online)):
                    raise SystemExit(f'Incompatible network: {name}')
    if args.resume:
        resume_path = resolve_run_path(args.resume).resolve()
        if resume_path.is_dir():
            resume_path /= 'checkpoint.npz'
        if not resume_path.is_file():
            raise SystemExit(f'找不到 DQN checkpoint.npz：{resume_path}')
        try:
            migrated = learner.load(resume_path, settings)
        except (ValueError, KeyError, OSError) as exc:
            raise SystemExit(f'無法載入 DQN checkpoint：{exc}') from exc
        if migrated and not args.evaluate:
            print('沿用模型權重，依新版水管獎勵重新累積回放資料與優化器狀態。', flush=True)
    try:
        practices = [load_practice(*spec) for spec in args.practice]
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(f'無法載入分段訓練路線：{exc}') from exc

    group = 'tests' if args.test_run else 'evaluation' if args.evaluate else 'training'
    logdir = ROOT / 'runs' / group / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    logdir.mkdir(parents=True)
    config = vars(args).copy()
    config.update(replay=None, resume=str(resume_path) if resume_path else None,
                  practice_only=args.practice_only,
                  practice=[{k: p[k] for k in ('path', 'x', 'game_seed')} for p in practices],
                  gap_cloud_practice=str(args.gap_cloud_practice) if args.gap_cloud_practice else None,
                  algorithm='double_dqn_n_step_per', dqn=settings, first_episode=learner.episodes + 1,
                  game_fps=60, frame_cost=0.1 if args.auto_curriculum and args.combined else 0.01)
    (logdir / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    recording = None
    if ffmpeg:
        video_dir = logdir / 'videos'
        video_dir.mkdir()
        recording = (str(video_dir), ffmpeg, args.record_every, args.video_fps)

    if args.auto_curriculum and args.combined:
        from curriculum import train_speed
        return train_speed(args, bundle, choices, logdir, recording, WorkerPool, write_action_log)
    schedule = None
    if args.auto_curriculum:
        from curriculum import Curriculum
        schedule = Curriculum()
        scheduler_rng = random.Random(args.seed + learner.episodes)
        if resume_path:
            schedule.restore(resume_path.with_name('curriculum.json'))
    mode = '評估' if args.evaluate else '訓練'
    print(f'DQN 開始{mode}，紀錄位置：{logdir}', flush=True)
    counter = multiprocessing.Value('i', 0)
    fields = ['episode', 'worker', 'decisions', 'frames', 'game_seconds', 'wall_seconds',
              'death_x', 'result', 'start_x', 'practice_x',
              'max_x', 'max_control_x', 'safe_x', 'pipe_step',
              'goal_step', 'pole_metric', 'pole_gap', 'pole_clearance', 'vault_pass', 'reward', 'epsilon',
              'replay_size', 'updates', 'loss', 'action_log']
    offset = learner.episodes
    solutions = []
    checkpoint = logdir / 'checkpoint.npz'
    last_saved_episode = offset
    last_evaluation = None
    best_rank = None
    evaluations = []

    def evaluate_and_save(pool):
        nonlocal best_rank, last_evaluation
        scores = evaluate_checkpoint(pool, learner, choices, args, logdir)
        rank = tuple(scores[key] for key in
                     ('clears', 'vaults', 'flags', 'passed_2600', 'median_x', 'best_x'))
        improved = best_rank is None or rank > best_rank
        if improved:
            learner.save(logdir / 'best_checkpoint.npz', settings)
            best_rank = rank
        evaluations.append(dict(episode=learner.episodes, **scores, saved_best=improved))
        (logdir / 'evaluation_history.json').write_text(
            json.dumps(evaluations, indent=2), encoding='utf-8')
        last_evaluation = learner.episodes
        print(f"整關評估 @ {learner.episodes} | 通關 {scores['clears']}/{args.eval_episodes}"
              f" | 到達 x=2600 {scores['passed_2600']}/{args.eval_episodes}"
              f" | 中位 x={scores['median_x']:.2f}"
              f"{' | 已存最佳 checkpoint' if improved else ''}", flush=True)

    try:
        with (logdir / 'episodes.csv').open('w', newline='', encoding='utf-8-sig') as summary:
            writer = csv.DictWriter(summary, fieldnames=fields)
            writer.writeheader()
            with WorkerPool(args.workers, counter, not args.headless, recording) as pool:
                if args.eval_every:
                    evaluate_and_save(pool)
                batches = itertools.count(0, args.workers) if args.until_clear else range(0, args.episodes, args.workers)
                for first in batches:
                    size = args.workers if args.until_clear else min(args.workers, args.episodes - first)
                    epsilon = 0.0 if args.evaluate else (
                        learner.initial_epsilon - (learner.initial_epsilon - 0.05)
                        * min(1.0, learner.seen / 100_000))
                    weights = bundle or [a.copy() for a in learner.online]
                    for local in range(first, first + size):
                        practice = None
                        if schedule:
                            practice = schedule.starts.get(schedule.select(scheduler_rng))
                        elif args.practice_only:
                            practice = practices[local % len(practices)]
                        elif practices and local % 2:
                            practice = practices[(local // 2) % len(practices)]
                        exploration = max(epsilon, 0.20) if practice else epsilon
                        pool.submit((offset + local + 1, args.seed, weights, exploration,
                                     choices, args.max_steps, practice, True))
                    results = sorted((pool.get() for _ in range(size)), key=lambda item: item['episode'])
                    for item in results:
                        episode = item['episode']
                        if schedule:
                            schedule.observe(item)
                        rows = item.pop('rows')
                        transitions = item.pop('transitions')
                        losses = [] if args.evaluate else learner.learn(n_step_transitions(transitions, args.n_step))
                        filename = write_action_log(logdir, episode, rows)
                        exploration = epsilon if item['practice_x'] is None else max(epsilon, 0.20)
                        writer.writerow(dict(item, epsilon=round(exploration, 4), updates=learner.updates,
                                             replay_size=min(learner.seen, len(learner.states)),
                                             loss=round(float(np.mean(losses)), 6) if losses else '',
                                             action_log=filename))
                        summary.flush()
                        if not args.evaluate:
                            learner.episodes = episode
                        if item['result'] == 'clear' and item['practice_x'] is None:
                            trajectory = trajectory_samples(rows)
                            if distinct_trajectory(trajectory, solutions):
                                solutions.append(dict(episode=episode, action_log=filename, trajectory=trajectory))
                                (logdir / 'solutions.json').write_text(
                                    json.dumps({'solutions': solutions}, indent=2), encoding='utf-8')
                        print(f"第 {episode} 次 | {item['result']} | 最遠 x={item['max_x']:.1f}"
                              f" | 遊戲 {item['game_seconds']:.3f} 秒"
                              f" | 回饋={item['reward']:.1f} | DQN 更新={learner.updates}", flush=True)
                    if schedule:
                        (logdir / 'curriculum.json').write_text(
                            json.dumps(schedule.report(include_starts=True)), encoding='utf-8')
                    if learner.episodes - last_saved_episode >= 50:
                        learner.save(checkpoint, settings)
                        last_saved_episode = learner.episodes
                    if args.eval_every and learner.episodes - last_evaluation >= args.eval_every:
                        evaluate_and_save(pool)
                    if args.until_clear and len(solutions) >= args.solutions:
                        break
                if args.eval_every and learner.episodes != last_evaluation:
                    evaluate_and_save(pool)
    except KeyboardInterrupt:
        print(f'已停止{mode}。', flush=True)
    finally:
        if not args.evaluate:
            learner.save(checkpoint, settings)
        if recording:
            for video in sorted(video_dir.glob('window_*.mp4')):
                status = video.with_suffix('.status')
                if not status.exists() or status.read_text(encoding='utf-8') != 'ok':
                    print(f'警告：影片可能未完成：{video}', file=sys.stderr)
        print('紀錄位置:', logdir)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
