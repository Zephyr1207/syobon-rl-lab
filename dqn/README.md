# Cat Mario DQN 訓練

整關從起點開始由同一個 DQN 選動作。四個遊戲環境共用一個中央學習器，每批回合用同一份網路權重與探索率。網路讀取角色位置、速度、著地狀態、附近地形和敵人等數值，並估計每種按鍵及持續時間的價值。探索時會隨機選動作。預設每回合最多 500 次決策，每種按鍵都可維持 1 或 8 幀。

預設使用 8 步回報、經驗回放和目標網路。碰旗或進入飛天水管後，環境會讓動畫跑到結束，把期間的回饋併入觸發動畫的學習樣本。每幀折扣依實際經過的遊戲時間計算。通關、死亡和卡住結束學習樣本的未來回報估計。達到動作上限視為截斷，仍保留最後狀態的價值估計。

可控制時，站在地面刷新向右最遠位置，每像素加 1 分。水管和旗桿動畫的自動位移沒有前進分。每幀扣 0.01 分，死亡或卡在動畫扣 20 分，首次達成完整越桿加 25 分，進屋並完成動畫加 1,000 分。越桿需存活且尚未碰旗，角色左緣超過桿右側至少 12 像素，且腳底同時高於桿頂至少 12 像素。

## 啟動

使用目前專案的 Python 虛擬環境。DQN 以 NumPy 實作，可在 CPU 執行。

```powershell
# Run from this directory
..\.venv\Scripts\python train.py --episodes 1000 --headless --no-record
```

獨立複製分支時，先執行 `git submodule update --init`，建立虛擬環境後用 `python -m pip install -r requirements.txt` 安裝依賴，再於分支根目錄執行 `python train.py`。

- `--n-step 8` 設定多步回報的決策數，`--workers 4` 設定並行環境數。
- `--until-clear` 一直跑到找到通關路線，可搭配 `--solutions 4` 搜尋多種路線。
- `--no-record` 關閉錄影。啟用錄影需要 FFmpeg。
- `--resume` 接受 DQN 訓練目錄或 `checkpoint.npz` 檔案。續訓需使用相同的 `--n-step`、`--frames` 和 `--seed`。checkpoint 儲存網路、優化器、經驗回放和訓練進度。舊演化搜尋的路線清單無法當作 DQN checkpoint。
- `--replay` 接受逐回合 CSV，重播實際執行過的按鍵。傳入絕對路徑可重播舊版紀錄。

## 分段訓練和整關評估

用 `--practice CSV X` 增加分段練習。程式以原回合的亂數種子重播，角色第一次抵達指定世界座標時才交給 DQN。重播期間的按鍵會寫入紀錄，從接管開始才計算獎勵、動作決策數和訓練樣本。提供多個位置時，一半回合從起點開始，其餘回合輪流練習各位置。練習回合的探索率至少為 20%。

從原本的 3,000 回合 checkpoint 接著練水管和旗桿，使用下列指令。

```powershell
# Run from this directory
$pipe = (Resolve-Path runs\training\20261201-142538-899882\episode_000274.csv).Path
$flag = (Resolve-Path runs\training\20261201-134444-636385\episode_000018.csv).Path
..\.venv\Scripts\python train.py --episodes 2000 --max-steps 1250 --headless --no-record --resume runs\training\20261201-143912-329843 --practice $pipe 790 --practice $flag 3275
```

第一次載入第 1 版 DQN checkpoint 時會保留網路權重和回合編號，重建優化器與回放資料，並從 25% 探索率往下調。新版 checkpoint 可完整續訓。

用 `--evaluate --resume <DQN 訓練目錄>` 從關卡起點評估模型。評估固定權重、探索率為零，紀錄寫入 `runs/evaluation`。用 `max_control_x` 判斷模型在可操作期間真正推進多遠，用 `pipe_step`、`goal_step`、`vault_pass` 和 `result` 確認水管、旗桿和通關進度。

訓練預設使用 `--eval-every 100 --eval-episodes 4`，會在第一批訓練前、每累計至少 100 回合後及訓練結束時，用相同的一組種子從起點評估。依序比較通關、越桿、碰旗、到達 x=2600 的次數和可操作距離，最佳版本存為 `best_checkpoint.npz`，評估總表是 `evaluation_history.json`，按鍵紀錄在 `evaluations`。一般的 `checkpoint.npz` 儲存最新訓練進度。使用 `--resume` 指定最佳 checkpoint 檔案即可用它評估或續訓。

要同時練習中段缺口，從最近一批整關紀錄的第 3655 回合重播到 x=2300，再讓 DQN 接手。

```powershell
$gap = (Resolve-Path runs\training\20261201-174933-341193\episode_003655.csv).Path
..\.venv\Scripts\python train.py --episodes 2000 --max-steps 1250 --headless --no-record --resume runs\training\20261201-174933-341193 --eval-every 100 --eval-episodes 4 --practice $pipe 790 --practice $gap 2300 --practice $flag 3275
```

## 訓練紀錄

正式訓練寫入分支工作目錄下的 `runs/training`，`--test-run` 寫入 `runs/tests`。每回合有結果、探索率、網路更新次數與逐步動作 CSV。`automatic=1` 表示水管或旗桿動畫接管的畫格，這一列可供重播，其回饋歸入前一筆 DQN 決策。checkpoint 每批累計至少 50 回合及訓練結束時儲存。

## Double DQN 與優先經驗回放

第 3 版使用線上網路選下一個動作，再由目標網路估值。依 TD 誤差抽樣，優先權為 (|誤差| + 0.001)^0.6，重要性取樣的 β 在 20 萬次優先回放更新中從 0.4 增至 1。載入第 2 版模型時保留權重、優化器和回放資料，舊樣本從等優先權開始。

訓練時 x 在 2650 到 3100 之間（不含 3100）會額外增加 10 個百分點的探索率。逐步動作紀錄的 epsilon 欄顯示實際探索率。零探索整關評估始終使用 0。訓練預設保留最佳與最後的兩份 checkpoint，可用 `--eval-every 0` 停用定期評估。

從第 7000 回合起接續訓練，加入水管、缺口、旗桿及 x=2650、2850 兩個新練習點。使用以下 PowerShell 指令。

```powershell
# Run from this directory
$pipe = 'runs\training\20261201-142538-899882\episode_000274.csv'
$gap = 'runs\training\20261201-174933-341193\episode_003655.csv'
$flag = (Resolve-Path runs\training\20261201-134444-636385\episode_000018.csv).Path
$cloud = 'runs\training\20261201-184906-585068\episode_006072.csv'
$best = 'runs\training\20261201-184906-585068\best_checkpoint.npz'
..\.venv\Scripts\python train.py --episodes 5000 --max-steps 1250 --headless --no-record --resume $best --practice $pipe 790 --practice $gap 2300 --practice $flag 3275 --gap-cloud-practice $cloud
```
## 終點分段訓練

從專案根目錄執行。以下指令需要本機的整關模型和分支內的 `runs/practice/vault_fish_demo.csv`，兩者都保存在 Git 忽略的 runs 目錄。

```powershell
..\.venv\Scripts\python train_goal.py --resume runs/training/20261213-002938-869236/best_checkpoint.npz
```

程式以無視窗、無錄影模式執行。它先重播到指定位置，再收集兩段示範。訓練使用 8 步回報、Double DQN 和示範動作的間隔損失。模型存在分支的 `runs/training/*-goal/checkpoint.npz`，不會覆蓋載入的模型。離線更新不增加整關回合數。

`results.json` 的 teacher 欄位標示是否使用示範動作。評估會重新載入模型，關閉隨機探索，測試五個分段起點及一次整關。CSV 的 practice 是重播前段，demonstration 是示範，dqn 是模型決策，goal 是自動動畫。檢查自主越桿時，請確認 dqn 行得到 vault_bonus 25。重播前段也可能已經越桿。

若要單純輪流練習各個起點，可在 train.py 的多個 --practice 參數之外加上 --practice-only 和 --episodes。整關評估仍從起點開始。

## 整關組合模型

在專案根目錄執行以下指令，可直接讓模型從起點遊玩。加上 --headless 可隱藏視窗。

```powershell
..\.venv\Scripts\python train.py --combined runs/training/20261213-012647-912221-combined/combined.npz --episodes 1 --workers 1 --max-steps 1250 --no-record
```

--combined 會使用固定權重評估。組合檔包含三套網路權重和切換條件，無需讀取動作紀錄。動作 CSV 的 policy 欄會依序顯示 front、bridge、finish。第一次到達 x ≥ 3224 時由樓梯模型接手，x ≥ 3391 且站在地面時交給終點模型。回頭時仍由目前模型控制。

若要重建，使用原本兩份本機模型執行 `..\.venv\Scripts\python combine.py`。程式會以示範和 8 步回報訓練樓梯模型，驗證自主越桿且進屋後才匯出新的 combined.npz。此檔供推論使用，無法用 --resume 續訓。

## 自動課程和通關時間

在專案根目錄執行。單一 DQN 可在原本的訓練指令加上 --auto-curriculum，自動使用先前回合的動作重播至卡點前，僅學習接手後的決策。請勿同時指定 --practice。組合模型需要先能從起點通關，才能啟用下列速度訓練。

```powershell
..\.venv\Scripts\python train.py --combined runs/training/20261213-014805-516788/combined.npz --auto-curriculum --episodes 100 --workers 4 --headless --no-record
```

每 160 像素統計一區。curriculum.json 中 deaths 是死亡位置，difficulty 依失敗前最後可控區域累計，包含卡旗和逾時。通過該區後難度乘 0.55。總分段抽樣機率為 0.7 × 難度總和 / (難度總和 + 2)，其餘從頭跑。重用同一目錄的模型時會讀回課程統計。

組合訓練會探索提早切換動作和隨機動作，用 8 步回報及較快成功路線的示範更新 DQN。每幀扣 0.1 分，一般 DQN 則扣 0.01 分。每批挑最快的候選重新訓練相關網路，只有關閉探索、從起點自主碰旗進屋且幀數減少時才更新 combined.npz 和 fastest.json。若要額外要求越桿獎勵，請以符合條件的模型如 runs/training/20261213-014628-212000/combined.npz 啟動並加上 --require-vault。每次執行開新目錄，重用組合檔會沿用最佳權重，重新建立優化器與經驗池。

episodes.csv 的 frames 和 game_seconds 以 60 FPS 換算，包含重播前段及過關動畫。wall_seconds 為該環境執行回合的實際耗時。速度訓練另有 elapsed_seconds 表示整批執行至該列寫入的時間。baseline 與 validation 為自主整關，explore 和 practice 不計入正式紀錄。--episodes 只計探索及練習，基準與驗證另外列出。動作檔的 elapsed_frames 和 game_seconds 是執行完該動作後的累計值。

