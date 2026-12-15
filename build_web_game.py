"""Package the local DQN game snapshot and stage 1-1 for docs/play.html."""
import base64
import json
from pathlib import Path

import openpyxl

root = Path(__file__).resolve().parent
game = root / "dqn/game"
sheet = openpyxl.load_workbook(game / "res/ステージデータ.xlsx", data_only=True)["1-1"]
data = {
    "license": (game / "LICENSE").read_text(encoding="utf-8"),
    "level": [[v if v is not None else "" for v in col] for col in sheet.iter_cols(values_only=True)],
    "modules": {name: (game / (name + ".py")).read_text(encoding="utf-8")
                for name in ("Stage", "Sprite", "Block", "Enemy", "Player", "Text")},
    "images": {p.stem: base64.b64encode(p.read_bytes()).decode("ascii")
               for p in sorted((game / "res").glob("*/*.png"))},
}
(root / "docs/stage1.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
