/**
 * Main application orchestration.
 * Connects input (text / voice) -> API -> result display -> boat control.
 */
(function () {
  'use strict';

  // ---- DOM refs ----
  const commandInput  = document.getElementById('commandInput');
  const submitBtn      = document.getElementById('submitBtn');
  const voiceBtn       = document.getElementById('voiceBtn');
  const voiceFeedback  = document.getElementById('voiceFeedback');
  const voiceText      = document.getElementById('voiceText');
  const resultPlaceholder = document.getElementById('resultPlaceholder');
  const resultContent  = document.getElementById('resultContent');
  const intentLabel    = document.getElementById('intentLabel');
  const intentConf     = document.getElementById('intentConf');
  const intentBars     = document.getElementById('intentBars');
  const entityResult   = document.getElementById('entityResult');
  const smcpEn         = document.getElementById('smcpEn');
  const smcpZh         = document.getElementById('smcpZh');
  const historyList    = document.getElementById('historyList');
  const modelStatus    = document.getElementById('modelStatus');

  let isLoading = false;

  // ---- Init scene ----
  MaritimeScene.init(document.getElementById('maritimeCanvas'));

  // ---- Init speech ----
  SpeechInput.init({
    onResult(text, isFinal) {
      commandInput.value = text;
      if (isFinal) {
        submitCommand();
      }
    },
    onStateChange(recording) {
      voiceBtn.classList.toggle('recording', recording);
      voiceFeedback.classList.toggle('hidden', !recording);
      voiceText.textContent = recording ? 'Listening …' : '';
    },
  });

  if (!SpeechInput.supported) {
    voiceBtn.title = 'Voice input not supported in this browser';
    voiceBtn.style.opacity = '0.4';
    voiceBtn.style.cursor = 'not-allowed';
  }

  // ---- Event listeners ----
  submitBtn.addEventListener('click', submitCommand);
  commandInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submitCommand();
    }
  });
  voiceBtn.addEventListener('click', () => {
    if (SpeechInput.supported) SpeechInput.toggle();
  });

  // ---- API call ----
  async function submitCommand() {
    const text = commandInput.value.trim();
    if (!text || isLoading) return;

    isLoading = true;
    submitBtn.disabled = true;
    showLoading(true);

    try {
      const resp = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      });

      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      displayResults(data);
      addHistory(data);
      MaritimeScene.executeAction(data.boat_action);
      modelStatus.classList.add('ready');
    } catch (err) {
      console.error('[API]', err);
      MaritimeScene.showNotification('API request failed');
    } finally {
      isLoading = false;
      submitBtn.disabled = false;
      showLoading(false);
    }
  }

  function showLoading(on) {
    submitBtn.style.opacity = on ? '0.5' : '1';
  }

  // ---- Display results ----
  function displayResults(data) {
    resultPlaceholder.classList.add('hidden');
    resultContent.classList.remove('hidden');

    // Intent
    intentLabel.textContent = data.intent;
    intentConf.textContent = `${(data.intent_confidence * 100).toFixed(1)}%`;

    // Intent bars (top 5)
    intentBars.innerHTML = '';
    const topIntents = Object.entries(data.top_intents);
    for (const [label, score] of topIntents) {
      const row = document.createElement('div');
      row.className = 'intent-bar-row';

      const isTop = label === data.intent;
      row.innerHTML = `
        <span class="intent-bar-label">${label}</span>
        <div class="intent-bar-track">
          <div class="intent-bar-fill ${isTop ? 'top' : ''}" style="width:${(score * 100).toFixed(1)}%"></div>
        </div>
        <span class="intent-bar-val">${(score * 100).toFixed(1)}%</span>
      `;
      intentBars.appendChild(row);
    }

    // Entities
    entityResult.innerHTML = '';
    if (data.entities.length === 0) {
      entityResult.innerHTML = '<span class="entity-none">No entities detected</span>';
    } else {
      for (const ent of data.entities) {
        const chip = document.createElement('span');
        chip.className = `entity-chip ${ent.entity}`;
        chip.innerHTML = `<span class="etype">${ent.entity}</span>${ent.text}`;
        entityResult.appendChild(chip);
      }
    }

    // SMCP
    smcpEn.textContent = data.smcp_en;
    smcpZh.textContent = data.smcp_zh;
  }

  // ---- History ----
  const history = [];

  function addHistory(data) {
    const time = new Date().toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    history.unshift({ text: data.input_text, intent: data.intent, time, data });

    renderHistory();
    commandInput.value = '';
  }

  function renderHistory() {
    historyList.innerHTML = '';
    if (history.length === 0) {
      historyList.innerHTML = '<div class="placeholder-text">No commands yet</div>';
      return;
    }
    for (const item of history) {
      const el = document.createElement('div');
      el.className = 'history-item';
      el.innerHTML = `
        <span class="h-intent">${item.intent}</span>
        <span class="h-text">${item.text}</span>
        <span class="h-time">${item.time}</span>
      `;
      el.addEventListener('click', () => {
        commandInput.value = item.text;
        displayResults(item.data);
        MaritimeScene.executeAction(item.data.boat_action);
      });
      historyList.appendChild(el);
    }
  }

  // ---- Mark model ready once first call succeeds ----
  // Also try a health ping on load
  (async () => {
    try {
      const resp = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: 'ping' }),
      });
      if (resp.ok) modelStatus.classList.add('ready');
    } catch (e) {
      /* model not ready yet */
    }
  })();
})();
