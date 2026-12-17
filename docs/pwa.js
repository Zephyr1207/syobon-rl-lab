(() => {
  const tools = document.createElement('div');
  tools.className = 'app-tools';
  tools.innerHTML = `
    <button type="button" class="version-link" aria-haspopup="dialog">版本資訊 <span>v1.2.0</span></button>
    <button type="button" class="install-app">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M12 2v13m-5-5 5 5 5-5M3 15v6h18v-6"/></svg>
      安裝應用程式
    </button>`;
  document.querySelector('header nav').append(tools);
  const modal = document.createElement('dialog');
  modal.className = 'app-info';
  modal.setAttribute('aria-labelledby','info-heading');
  modal.innerHTML = `<form method="dialog"><button aria-label="關閉" autofocus>×</button></form>
    <h2 id="info-heading"></h2><div class="info-copy"></div>`;
  document.body.append(modal);
  const install = tools.querySelector('.install-app');
  const history = `
    <p>瑪莉喵 AI 實驗室 · 第一關<br>每秒 60 幀，通關時間包含進屋動畫。</p>
    <h3>v1.2.0 <time>2026-12-17</time></h3>
    <ul><li>從手機主畫面開啟獨立視窗。</li><li>首頁和遊戲頁新增版本與安裝資訊。</li></ul>
    <h3>v1.1.0 <time>2026-12-16</time></h3>
    <ul><li>開放第一關遊玩，支援觸控和鍵盤。</li><li>顯示遊戲時間、最遠位置與死亡次數。</li></ul>
    <h3>v1.0.0 <time>2026-12-15</time></h3>
    <ul><li>切換組合 DQN、衝刺混合模型與全程示範的通關實錄。</li><li>比較路線、通關時間及訓練紀錄。</li></ul>`;
  const help = `
    <p>安裝後可從主畫面開啟。遊戲與影片需要網路連線。</p>
    <h3>Android</h3><p>用 Chrome 開啟本頁，點右上角「⋮」，選「安裝並建立捷徑」或「加到主畫面」，再選「安裝」。</p>
    <h3>iPhone 與 iPad</h3><p>用 Safari 開啟本頁，點「分享」→「加入主畫面」。若看到「打開為 Web App」，請開啟後點「加入」。</p>
    <h3>電腦</h3><p>使用 Chrome 或 Edge，點網址列的安裝圖示。</p>
    <p>若只看到建立捷徑，請確認使用一般瀏覽視窗、尚未安裝，並在頁面載入後再試一次。</p>`;
  function openInfo(title, content) {
    modal.querySelector('h2').textContent = title;
    modal.querySelector('.info-copy').innerHTML = content;
    modal.showModal();
    modal.scrollTop = 0;
  }
  tools.querySelector('.version-link').onclick = () => openInfo('版本資訊', history);
  let promptEvent;
  const standalone = matchMedia('(display-mode: standalone)');
  function syncMode() { install.hidden = standalone.matches || !!navigator.standalone; }
  syncMode();
  standalone.addEventListener('change', syncMode);
  window.addEventListener('beforeinstallprompt', event => {
    event.preventDefault();
    promptEvent = event;
  });
  window.addEventListener('appinstalled', () => {
    promptEvent = null;
    install.hidden = true;
    if (modal.open) modal.close();
  });
  install.onclick = async () => {
    if (!promptEvent) return openInfo('安裝應用程式', help);
    const current = promptEvent;
    promptEvent = null;
    try { await current.prompt(); }
    catch { openInfo('安裝應用程式', help); }
  };
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register('./sw.js').catch(error => console.warn('Service worker', error));
  }
})();
