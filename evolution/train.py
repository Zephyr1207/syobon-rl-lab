import argparse, csv, itertools, json, os, random, shutil, subprocess, sys, types
import multiprocessing
import queue
import traceback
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

import pygame
from Image import LoadImage
from Sound import Sound
from Stage import Stage
from Player import Player
from Enemy import Enemy
from Sprite import SpritePlayer
from Text import Text
from search_policy import RouteArchive, pole_trial, mutate, trajectory_samples, distinct_trajectory, pole_approach_metrics

ACTIONS = {'right': (pygame.K_RIGHT,), 'right_jump': (pygame.K_RIGHT, pygame.K_z),
           'jump': (pygame.K_z,), 'left': (pygame.K_LEFT,), 'left_jump': (pygame.K_LEFT, pygame.K_z),
           'wait': (), 'down': (pygame.K_DOWN,)}
VAULT_REWARD = 25
# Left edge of the penultimate stair in stage 1-1 (world pixels).
PENULTIMATE_STAIR_X = 3306
WEIGHTS = [40, 28, 5, 5, 5, 15, 2]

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
    p = argparse.ArgumentParser(description='Train Cat Mario using an evolutionary reinforcement-learning policy.')
    limit = p.add_mutually_exclusive_group()
    limit.add_argument('--episodes', type=int, default=None, help='maximum attempts (default: 100)')
    limit.add_argument('--until-clear', action='store_true', help='continue without an episode limit until a level is cleared')
    p.add_argument('--max-steps', type=int, default=500, help='maximum decisions per episode (default: 500)')
    p.add_argument('--frames', type=int, default=8, help='frames per action')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--visible', action='store_true', help='show windows (default)')
    p.add_argument('--headless', action='store_true', help='run without visible windows')
    p.add_argument('--workers', type=int, default=4, help='parallel game environments (default: 4)')
    p.add_argument('--solutions', type=int, default=1, help='distinct clear trajectories to find before stopping (default: 1)')
    p.add_argument('--replay', type=Path, help='replay a recorded episode CSV')
    p.add_argument('--resume', type=Path, help='start from the best sequence in a previous run directory')
    p.add_argument('--test-run', action='store_true', help='save development tests under runs/tests')
    p.add_argument('--stop-file', help='finish the current batch when this file appears')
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
            process.join()
        self.tasks.close()
        self.results.close()

def run_episode(task):
    episode, sequence, durations, seed = task
    random.seed(seed + episode)
    env = WORKER_ENV
    env.reset()
    recorder = WORKER_RECORDER
    if recorder is not None:
        recorder.start_episode(episode)
        env.recorder = recorder
    max_x = 55.0; safe_x = 55.0; safe_step = 1; goal_step = None; reward = 0.0; total_frames = 0; result = 'timeout'; rows = []
    stair_anchor = pole_anchor = None
    crossed = False; fish_triggered = False; returned = False; trap_stage = 0; trap_step = None; vault_y = None; vault_x = None; vault_step = None; pole_metric = None; pole_gap = None; pole_clearance = None; vault_pass = False
    try:
        for step, action in enumerate(sequence, 1):
            count = 0
            old_safe = safe_x
            passed_before_step = vault_pass
            launch_x = launch_speed = None
            for _ in range(durations[step - 1]):
                grounded_before = env.player.player.isGrounding
                won, dead, x, y = env.frame(action)
                count += 1; total_frames += 1
                max_x = max(max_x, x)
                player = env.player.player
                if player.goal is not None and goal_step is None:
                    goal_step = step
                fish = env.goal_fish
                if fish is not None and fish.specific.isAnimation:
                    fish_triggered = True
                if not dead and env.flag_x is not None:
                    if (player.goal is None and PENULTIMATE_STAIR_X <= x + player.width
                            and x < env.flag_x and not crossed):
                        if stair_anchor is None:
                            stair_anchor = (step, count)
                        if grounded_before and not player.isGrounding and player.y_speed < 0 and 'jump' in action:
                            launch_x, launch_speed = round(x, 2), round(float(player.x_speed), 2)
                    if (player.goal is None and not crossed and player.isGrounding
                            and env.flag_x - 260 <= x < env.flag_x - player.width
                            and y < env.flag_top + 120):
                        pole_anchor = (step, count)
                    if player.goal is None and env.flag_x - 100 <= x <= env.flag_x + env.flag_width + 52:
                        if vault_y is None or y < vault_y:
                            vault_y, vault_x, vault_step = y, x, step
                        # Use the trailing edge: the whole character must be beyond
                        # the pole's far edge, with 12 pixels of horizontal and vertical margin.
                        metric, gap, clearance = pole_approach_metrics(
                            x, y + player.height, env.flag_x, env.flag_width, env.flag_top)
                        if pole_metric is None or metric < pole_metric:
                            pole_metric, pole_gap, pole_clearance = metric, gap, clearance
                        if metric == 0:
                            vault_pass = True
                    if player.goal is None and x > env.flag_x + 24:
                        crossed = True
                    if crossed and fish_triggered and x < env.flag_x:
                        returned = True
                    stage_now = 3 if returned else 2 if crossed and fish_triggered else 1 if crossed or (fish_triggered and goal_step is None) else 0
                    if stage_now > trap_stage:
                        trap_stage = stage_now
                        trap_step = step
                if not dead and player.isGrounding and y < 420 and x > safe_x:
                    safe_x = x
                    safe_step = step
                if won or dead or env.false_clear: break
            step_reward = safe_x - old_safe - 0.01 * count + (1000 if won else -20 if dead or env.false_clear else 0)
            vault_bonus = VAULT_REWARD if vault_pass and not passed_before_step else 0
            step_reward += vault_bonus
            reward += step_reward
            rows.append(dict(episode=episode,step=step,action=action,stair_launch_x=launch_x,stair_launch_speed=launch_speed,vault_bonus=vault_bonus,frames_executed=count,x=round(x,2),y=round(y,2),x_speed=round(float(player.x_speed),2),y_speed=round(float(player.y_speed),2),grounded=int(player.isGrounding),flag_side=('right' if x > env.flag_x + 24 else 'left' if x < env.flag_x else 'near') if env.flag_x is not None else 'unknown',fish_x=round(float(fish.x),2) if fish is not None else '',max_x=round(max_x,2),safe_x=round(safe_x,2),goal_started=int(goal_step is not None),fish_triggered=int(fish_triggered),fish_y=round(fish.rect.top,2) if fish is not None and fish.isDraw and not fish.isRemove else '',crossed_flag=int(crossed),returned_after_fish=int(returned),trap_stage=trap_stage,vault_pass=int(vault_pass),false_clear=int(env.false_clear),reward=round(step_reward,3),dead=int(dead),cleared=int(won)))
            if won or dead or env.false_clear:
                result = 'clear' if won else 'death' if dead else 'stuck_goal'
                break
    finally:
        env.recorder = None
        if recorder is not None and recorder.frame_number and recorder.last_sample != recorder.frame_number:
            recorder.capture(env.screen, force=True)
    return dict(episode=episode, worker=WORKER_ID, sequence=sequence, durations=durations, steps=len(rows), frames=total_frames,
                result=result, stair_anchor=stair_anchor, pole_anchor=pole_anchor, max_x=max_x, safe_x=safe_x, safe_step=safe_step, goal_step=goal_step, trap_stage=trap_stage, trap_step=trap_step, vault_y=vault_y, vault_x=vault_x, vault_step=vault_step, pole_metric=pole_metric, pole_gap=pole_gap, pole_clearance=pole_clearance, vault_pass=vault_pass, reward=reward, rows=rows)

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

def replay(args):
    if args.headless: os.environ['SDL_VIDEODRIVER'] = 'dummy'
    env = Environment(not args.headless)
    try:
        replay_path = resolve_run_path(args.replay)
        config = json.loads((replay_path.parent / 'config.json').read_text(encoding='utf-8'))
        episode_number = int(replay_path.stem.split('_')[-1])
        random.seed(config['seed'] + episode_number)
        env.reset()
        with replay_path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                for _ in range(int(row['frames_executed'])):
                    won, dead, x, y = env.frame(row['action'])
                    if won or dead or env.false_clear: break
                if won or dead or env.false_clear: break
        print(f'Replay: x={x:.1f}, death={dead}, clear={won}, stuck_goal={env.false_clear}')
    finally:
        env.close()

def main():
    args = arguments()
    if args.episodes is None and not args.until_clear:
        args.episodes = 100
    if min(args.max_steps, args.frames, args.workers, args.record_every, args.video_fps, args.solutions) < 1 or (args.episodes is not None and args.episodes < 1):
        raise SystemExit('episodes, max-steps, frames, workers, record-every and video-fps must be positive')
    if args.headless and args.visible:
        raise SystemExit('Choose either --visible or --headless')
    if args.replay:
        replay(args)
        return
    ffmpeg = None if args.no_record else shutil.which('ffmpeg')
    if not args.no_record and ffmpeg is None:
        raise SystemExit('找不到 FFmpeg，請安裝並加入 PATH；或使用 --no-record 關閉錄影。')
    archive = RouteArchive(limit=16)
    seeds = []
    resume_path = None

    def extend_route(actions, durations):
        if len(actions) != len(durations):
            raise SystemExit('路線的動作與持續時間數量不一致。')
        if len(actions) > args.max_steps:
            raise SystemExit(f'續訓的 --max-steps 至少需要 {len(actions)}。')
        missing = args.max_steps - len(actions)
        return list(actions) + ['right'] * missing, list(durations) + [args.frames] * missing

    if args.resume:
        resume_path = resolve_run_path(args.resume).resolve()
        previous = json.loads((resume_path / 'best_sequence.json').read_text(encoding='utf-8'))
        if previous['frames_per_action'] != args.frames:
            raise SystemExit('續訓的 --frames 必須與原訓練相同。')
        best_actions, best_durations = extend_route(previous['actions'], previous.get('durations', [args.frames] * len(previous['actions'])))
        seeds.append((best_actions, best_durations, str(resume_path), previous.get('episode', '')))
        routes_path = resume_path / 'routes.json'
        if routes_path.exists():
            saved = json.loads(routes_path.read_text(encoding='utf-8'))
            if saved['frames_per_action'] != args.frames:
                raise SystemExit('路線庫的 --frames 不一致。')
            seen = {(tuple(best_actions), tuple(best_durations))}
            for route in saved.get('routes', []):
                actions, durations = extend_route(route['actions'], route['durations'])
                key = (tuple(actions), tuple(durations))
                if key not in seen:
                    seeds.append((actions, durations, route.get('source', str(resume_path)), route.get('episode', '')))
                    seen.add(key)
                if len(seeds) >= 16:
                    break
        print(f'載入 {len(seeds)} 條舊路線，將依新獎勵規則重新評估。', flush=True)
    rng = random.Random(args.seed)
    logdir = ROOT / 'runs' / ('tests' if args.test_run else 'training') / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    logdir.mkdir(parents=True)
    recording = None
    if ffmpeg:
        video_dir = logdir / 'videos'
        video_dir.mkdir()
        recording = (str(video_dir), ffmpeg, args.record_every, args.video_fps)
    config = vars(args).copy(); config['replay'] = None; config['resume'] = str(resume_path) if resume_path else None; config['reward_version'] = 'grounded_v2_vault25'
    (logdir / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    names = list(ACTIONS); best = None; best_score = float('-inf')
    def save_routes():
        archive.save(logdir / 'routes.json', args.frames)
    save_routes()
    solutions = []
    def pole_prefix(route, stairs):
        step, count = route['pole_anchor']
        anchor = tuple(route['stair_anchor']) if stairs else None
        return (anchor, tuple(route['actions'][:step]), tuple(route['durations'][:step-1]), count)

    pole_trials = {}
    seed_index = 0
    counter = multiprocessing.Value('i', 0)
    summary_fields = ['episode','worker','parent_episode','mutation','mutation_step','steps','frames','result','max_x','safe_x','goal_step','trap_stage','vault_y','vault_x','pole_metric','pole_gap','pole_clearance','vault_pass','reward','best_reward','action_log']
    action_fields = ['episode','step','action','stair_launch_x','stair_launch_speed','vault_bonus','frames_executed','x','y','x_speed','y_speed','grounded','flag_side','fish_x','max_x','safe_x','goal_started','fish_triggered','fish_y','crossed_flag','returned_after_fish','trap_stage','vault_pass','false_clear','reward','dead','cleared']
    limit_text = f'直到找到 {args.solutions} 種通關路線' if args.until_clear else f'最多 {args.episodes} 次嘗試'
    print(f'開始訓練：{args.workers} 個環境，{limit_text}。紀錄位置：{logdir}', flush=True)
    try:
        with (logdir / 'episodes.csv').open('w', newline='', encoding='utf-8-sig') as summary:
            writer = csv.DictWriter(summary, fieldnames=summary_fields)
            writer.writeheader(); summary.flush()
            with WorkerPool(args.workers, counter, not args.headless, recording) as pool:
                # A generation is made from the previous generation's best policy.
                # Processing results in episode order makes learning reproducible.
                batches = itertools.count(1, args.workers) if args.until_clear else range(1, args.episodes + 1, args.workers)
                for first in batches:
                    if args.stop_file and (ROOT / args.stop_file).is_file():
                        print('已收到停止要求，正在儲存訓練紀錄及錄影。', flush=True)
                        break
                    tasks = []
                    batch_end = first + args.workers if args.until_clear else min(first + args.workers, args.episodes + 1)
                    task_details = {}
                    for episode in range(first, batch_end):
                        stairs = episode % 4 == 0
                        if seed_index < len(seeds):
                            sequence, durations, source, source_episode = seeds[seed_index]
                            seed_index += 1
                            parent, operation, mutation_step = f'{source}:{source_episode}', 'reevaluate', ''
                        elif episode % 2 == 0 and (approaches := [
                            r for r in archive.routes if r.get('pole_anchor') and
                            r.get('pole_metric') is not None and not r.get('trap_stage')
                            and (not stairs or (r.get('stair_anchor') and r['stair_anchor'] <= r['pole_anchor']))
                            and pole_trials.get(pole_prefix(r, stairs), 0) < (100 if stairs else 99)
                        ]):
                            # Give other approaches a turn after each group of launch timings.
                            route = min(approaches, key=lambda r: (
                                pole_trials.get(pole_prefix(r, stairs), 0) // 8, r['pole_metric']))
                            key = pole_prefix(route, stairs)
                            trial = pole_trials.get(key, 0)
                            pole_trials[key] = trial + 1
                            sequence, durations, operation, mutation_step = pole_trial(route, trial, stairs)
                            parent = f"{route.get('source', '')}:{route['episode']}"
                        elif not archive.routes or rng.random() < 0.10:
                            sequence = rng.choices(names, weights=WEIGHTS, k=args.max_steps)
                            durations = [args.frames] * args.max_steps
                            parent, operation, mutation_step = '', 'random', ''
                        else:
                            route = rng.choice(archive.routes)
                            sequence, durations, operation, mutation_step = mutate(route, rng, names, WEIGHTS, args.frames)
                            parent = f"{route.get('source', '')}:{route['episode']}"
                        task_details[episode] = (parent, operation, mutation_step)
                        tasks.append((episode, sequence, durations, args.seed))
                    for task in tasks:
                        pool.submit(task)
                    # Write completed episodes promptly, including every episode in the
                    # generation where a clear occurs. No worker writes shared files.
                    completed = []
                    recorded_best = best_score
                    for _ in tasks:
                        item = pool.get()
                        filename = f"episode_{item['episode']:06}.csv"
                        with (logdir / filename).open('w', newline='', encoding='utf-8-sig') as f:
                            log = csv.DictWriter(f, fieldnames=action_fields)
                            log.writeheader(); log.writerows(item['rows'])
                        completed.append(item)
                        recorded_best = max(recorded_best, item['reward'])
                        parent, operation, mutation_step = task_details[item['episode']]
                        writer.writerow(dict(episode=item['episode'],worker=item['worker'],parent_episode=parent,mutation=operation,mutation_step=mutation_step,steps=item['steps'],frames=item['frames'],result=item['result'],max_x=round(item['max_x'],2),safe_x=round(item['safe_x'],2),goal_step=item['goal_step'] or '',trap_stage=item['trap_stage'],vault_y=round(item['vault_y'],2) if item['vault_y'] is not None else '',vault_x=round(item['vault_x'],2) if item['vault_x'] is not None else '',pole_metric=round(item['pole_metric'],2) if item['pole_metric'] is not None else '',pole_gap=round(item['pole_gap'],2) if item['pole_gap'] is not None else '',pole_clearance=round(item['pole_clearance'],2) if item['pole_clearance'] is not None else '',vault_pass=int(item['vault_pass']),reward=round(item['reward'],3),best_reward=round(recorded_best,3),action_log=filename))
                        summary.flush()
                    for item in sorted(completed, key=lambda x: x['episode']):
                        archive.add({'actions':item['sequence'], 'durations':item['durations'], 'reward':item['reward'],
                                     'stair_anchor':item['stair_anchor'], 'pole_anchor':item['pole_anchor'], 'frontier':item['goal_step'] or item['trap_step'] or item['safe_step'], 'goal_step':item['goal_step'], 'trap_stage':item['trap_stage'], 'vault_y':item['vault_y'], 'vault_x':item['vault_x'], 'vault_step':item['vault_step'], 'pole_metric':item['pole_metric'], 'pole_gap':item['pole_gap'], 'pole_clearance':item['pole_clearance'], 'vault_pass':item['vault_pass'], 'safe_x':item['safe_x'], 'source':str(logdir), 'episode':item['episode'],
                                     'strategy':task_details[item['episode']][1]})
                        save_routes()
                        if item['result'] == 'clear':
                            trajectory = trajectory_samples(item['rows'])
                            if distinct_trajectory(trajectory, solutions):
                                solutions.append({'number':len(solutions) + 1, 'episode':item['episode'],
                                                  'action_log':f"episode_{item['episode']:06}.csv",
                                                  'worker':item['worker'], 'strategy':task_details[item['episode']][1],
                                                  'trajectory':trajectory})
                                (logdir / 'solutions.json').write_text(json.dumps({'criterion':'40 pixels at 5 sampled times, every 30 game frames', 'solutions':solutions}, indent=2), encoding='utf-8')
                                print(f"已找到通關路線 {len(solutions)}/{args.solutions}：第 {item['episode']} 次；請重播確認視覺差異。", flush=True)
                        if item['reward'] > best_score:
                            best_score = item['reward']; best = item['sequence'].copy(); frontier = item['goal_step'] or item['safe_step']
                            (logdir / 'best_sequence.json').write_text(json.dumps({'episode':item['episode'],'reward':best_score,'frames_per_action':args.frames,'actions':best,'durations':item['durations'],'frontier':frontier}, indent=2), encoding='utf-8')
                        print(f"第 {item['episode']} 次 | 視窗 {item['worker']} | {item['result']} | 最遠 x={item['max_x']:.1f} | 回饋={item['reward']:.1f} | 最佳={best_score:.1f}", flush=True)
                    if len(solutions) >= args.solutions: break
    except KeyboardInterrupt:
        print('已停止；已寫入的紀錄保存在', logdir)
    finally:
        if recording:
            for video in sorted(video_dir.glob('window_*.mp4')):
                status_path = video.with_suffix('.status')
                if not status_path.exists():
                    print(f'警告：影片可能未完成：{video}', file=sys.stderr)
                else:
                    status = status_path.read_text(encoding='utf-8')
                    if status != 'ok':
                        print(f'警告：影片錄製失敗：{video}：{status}', file=sys.stderr)
        print('紀錄位置:', logdir)

if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
