# 第一關全程示範學習

以 [yosshii 的影片](https://youtu.be/Rtp7Xv09k0I) 和 [17.267 秒紀錄](https://www.speedrun.com/api/v1/runs/m3jj82wz) 為參考。原版 PC 的實時計時和 Python 版每 60 幀換算一秒不能直接等同比較。

影片沒有逐幀按鍵。人工讀取畫面後，依照下列路標在模擬器中搜尋可行按鍵。影片秒數只用來判讀路線，沒有當作精確的按鍵時間。

|影片約秒數|路線線索|
|---|---|
|0.55、3.45|向右助跑，跳向水管|
|6.01、9.28|從落磚下方跑過，登上中間問號磚|
|12.21|跳過水管後接近雲|
|15.11、15.51|從白怪上方越過，抵達階梯邊緣|
|15.91、16.31|避開光束，跳過旗桿|
|16.71、17.11|魚落下，從右側折回|
|17.28|碰旗附近畫面計時停止，之後進屋|

Python 版加入白怪和光束附近的折返。speedrun.py 的 PREFIX 和兩組終點時間由模擬器試跑校準。預設試跑 22 條候選，包含 20 種起跳與回頭時間微調。只有最後進屋且動畫完成才依首次碰旗幀排名。以最快成功示範的 28 個決策點從零訓練行為克隆分類器，輸入為當前遊戲狀態與位置特徵，輸出為按鍵和持續幀數。碰旗後只等待遊戲動畫。模型沒有讀取舊權重或進行 DQN 更新。這是單一路線擬合，沒有測試偏離路線後的恢復能力。

## 執行

在這個分支的根目錄執行。現有工作樹已套用原 DQN 工作樹的掉落平台修正。全新 checkout 才需要先執行 git submodule update --init，再執行 git -C game apply ../ridefall.patch。

```powershell
$py = (Resolve-Path ..\.venv\Scripts\python.exe).Path
& $py speedrun.py --evaluate checkpoints/speedrun/model.npz --visible
& $py speedrun.py --evaluate checkpoints/speedrun/model.npz
& $py speedrun.py
```

依序為觀看一次、無視窗驗證四次、重新搜尋與訓練。每次輸出至 runs/speedrun 的新目錄。actions.csv 的 start_frame 從零開始，frames 是實際持續幀數。search.jsonl 記錄各候選，results.json 中 white、flag、tower、end 分別是白怪觸發、首次碰旗、進屋、動畫結束的累計幀。checkpoints/speedrun 保存這次訓練輸出。
