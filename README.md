# 瑪莉喵 AI 實驗室 · Syobon RL Lab

[開啟互動實錄](https://zephyr1207.github.io/syobon-rl-lab/) · [訓練批次 CSV](docs/batches.csv) · [速通方法與限制](speedrun/SPEEDRUN.md)

模型怎麼學會先越過旗桿，再回頭躲魚？網頁把第一關的 Python 遊戲實錄、逐幀位置和按鍵放在同一條時間軸上。點選「開始折返」後用 0.25 倍速播放，可以看清楚落魚與碰旗的先後順序。

|方法|碰旗|動畫結束|
|---|---:|---:|
|組合 DQN（課程訓練）|26.317 秒|34.683 秒|
|衝刺混合模型|19.833 秒|28.200 秒|
|全程示範（行為克隆）|18.017 秒|26.383 秒|

計時以 60 FPS 換算。只有進屋並完成動畫才算通關。全程示範於第 815 幀觸發白怪、1,081 幀碰旗、1,326 幀進屋、1,583 幀結束。四個測試種子跑出相同時間，未驗證偏離路線後的恢復能力。這是 Python 版實驗，不能直接比照原版官方競速成績。

## 專案結構

- [evolution](evolution/) 包含演化式按鍵序列搜尋及早期近終點存檔。
- [dqn](dqn/) 包含 8 步回報、示範學習、自動課程、三網路接力和 combined.npz。
- [speedrun](speedrun/) 包含示範路線搜尋、行為克隆、模型及驗證記錄。
- [docs](docs/) 是 GitHub Pages 靜態網站，直接開啟 index.html 也能使用。影片為種子 43 的無聲重播，結尾保留最後可見畫面。網站讀取已錄製的結果。
- 歷史統計涵蓋演化式 52,070 筆、DQN 與組合訓練 17,266 筆，共 34 批 69,336 筆，包含續訓、局部練習與評估。原始 clear 欄保留早期誤判。大型歷史 runs 目錄未附，進階腳本引用的批次須自行訓練並替換路徑。

## 第一次安裝

以下在 Windows PowerShell 及 Python 3.14 測試。兩份修正各套用一次，演化式保留原始環境。

~~~powershell
git clone --recurse-submodules https://github.com/Zephyr1207/syobon-rl-lab.git
cd syobon-rl-lab
python -m venv .venv
.\.venv\Scripts\python -m pip install -r speedrun/requirements.txt
git -C dqn/game apply ../ridefall.patch
git -C speedrun/game apply ../ridefall.patch
~~~

## 執行

在倉庫根目錄選擇一項執行。模型路徑相對於各自的程式目錄。移除第一行的 --visible 可在背景驗證四個種子。

~~~powershell
.\.venv\Scripts\python speedrun/speedrun.py --evaluate checkpoints/speedrun/model.npz --visible
.\.venv\Scripts\python dqn/train.py --combined checkpoints/combined.npz --evaluate --episodes 1 --workers 1 --headless --no-record
.\.venv\Scripts\python dqn/train.py --episodes 2000 --max-steps 1250 --headless --no-record
.\.venv\Scripts\python evolution/train.py --episodes 2000 --headless --no-record
~~~

## 來源

遊戲環境為 [sakusaku3939/SyobonAction](https://github.com/sakusaku3939/SyobonAction)，原作者及遊戲素材作者為ちく。遊戲子模組與相關修正請見 [BSD 3-Clause 授權](GAME-LICENSE)。速通參考 [yosshii 的影片](https://youtu.be/Rtp7Xv09k0I)，按鍵時機在本機模擬器重建。
