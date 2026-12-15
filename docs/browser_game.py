"""Small browser adapter for the project's Stage, Player and Enemy modules."""
import json
import math
import random
import sys
from types import SimpleNamespace as NS

import js

class Rect:
    def __init__(self, x, y, w, h):
        self.left, self.top, self.w, self.h = int(x), int(y), int(w), int(h)

    left = property(lambda s: s.x, lambda s, x: setattr(s, 'x', int(x)))
    top = property(lambda s: s.y, lambda s, y: setattr(s, 'y', int(y)))
    right = property(lambda s: s.x + s.w)
    bottom = property(lambda s: s.y + s.h, lambda s, y: setattr(s, 'y', int(y) - s.h))

    def colliderect(self, r):
        return (self.w and self.h and r.w and r.h and self.x < r.right and r.x < self.right
                and self.y < r.bottom and r.y < self.bottom)

class Sprite:
    def remove(self, *args):
        pass

    kill = remove

class Image:
    def __init__(self, name, w, h, flip=False):
        self.name, self.w, self.h, self.flip = name, w, h, flip

    def get_width(self):
        return self.w

    def get_height(self):
        return self.h

class Screen:
    def blit(self, img, pos):
        x, y = (pos.left, pos.top) if isinstance(pos, Rect) else pos[:2]
        if isinstance(img, Image):
            if -img.w < x < 480 and -img.h < y < 420:
                js.paintSprite(img.name, int(x), int(y), img.flip)
        else:
            js.paintText(*img, int(x), int(y))

def nop(*args):
    pass

def circle(screen, color, pos, radius):
    js.paintCircle(*pos, radius, *color)

def font(name, size):
    return NS(render=lambda txt, aa, col: (txt, size, col[0]))

images = {k: Image(k, *v) for k, v in json.loads(sprite_sizes).items()}
level = json.loads(level_json)
keys = [False] * 4
local = NS(Rect=Rect, K_LEFT=0, K_RIGHT=1, K_UP=2, K_z=2, K_DOWN=3)
sys.modules.update({
    'pygame': NS(sprite=NS(Sprite=Sprite), key=NS(get_pressed=lambda: keys),
                 transform=NS(flip=lambda im, x, y: Image(im.name, im.w, im.h, not im.flip)),
                 draw=NS(circle=circle), font=NS(SysFont=font), locals=local),
    'pygame.locals': local,
    'numpy': NS(sign=lambda x: (x > 0) - (x < 0),
                clip=lambda x, lo, hi: min(x if lo is None else max(lo, x), hi),
                sin=math.sin, cos=math.cos, pi=math.pi),
    'Image': NS(LoadImage=NS(image_list=images)),
    'Sound': NS(Sound=NS(play_SE=nop, stop_BGM=nop, stop_SE=nop, play_BGM=nop)),
    'tkinter': NS(messagebox=None),
    'xlrd': NS(open_workbook=lambda _: NS(sheet_by_name=lambda name:
               NS(ncols=len(level), col_values=lambda i: level[i]))),
})

from Stage import Stage
from Player import Player
from Enemy import Enemy
from Sprite import SpritePlayer
from Text import Text

screen = Screen()

def reset():
    global stage, player, enemy
    random.seed(43)
    SpritePlayer.initial_x, SpritePlayer.initial_y, SpritePlayer.initial_scroll_sum = 55, 320, 0
    SpritePlayer.scroll = SpritePlayer.scroll_sum = 0
    stage = Stage(screen, 1, '1-1')
    player = Player(screen, stage)
    enemy = Enemy(screen)
    js.clearStage()
    stage.update()
    screen.blit(player.player.img_right[0], player.player.rect)

def step(mask):
    keys[:] = [bool(mask & (1 << i)) for i in range(4)]
    p = player.player
    if player.goal_animation():
        return 2 if player._inGoal_tower and not p.isDeath else 1
    js.clearStage()
    player.dokan_animation()
    player.death_animation()
    player.update()
    enemy.update()
    player.item_animation()
    stage.update()
    Text.update()
    js.reportPosition(float(p.x + SpritePlayer.scroll_sum), float(p.y))
    return int(p.isDeath)
