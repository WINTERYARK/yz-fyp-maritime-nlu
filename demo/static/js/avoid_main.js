/**
 * Orchestration for the Obstacle Avoidance demo page.
 */
(function () {
  'use strict';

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
  const modelStatus    = document.getElementById('modelStatus');

  let isLoading = false;

  // ---- Init scene ----
  AvoidScene.init(document.getElementById('maritimeCanvas'));

  // ---- Init speech (simplified - use browser API only) ----
  SpeechInput.init({
    onResult(text, isFinal) {
      commandInput.value = text;
      if (isFinal) submitCommand();
    },
    onStateChange(recording) {
      voiceBtn.classList.toggle('recording', recording);
      voiceFeedback.classList.toggle('hidden', !recording);
      voiceText.textContent = recording ? 'Listening...' : '';
    },
  });

  if (!SpeechInput.supported) {
    voiceBtn.style.opacity = '0.4';
    voiceBtn.style.cursor = 'not-allowed';
    voiceBtn.title = 'Voice not supported';
  }

  // ---- Events ----
  submitBtn.addEventListener('click', () => submitCommand());
  commandInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submitCommand(); }
  });
  voiceBtn.addEventListener('click', () => {
    if (SpeechInput.supported) SpeechInput.toggle();
  });

  // ---- API ----
  async function submitCommand(overrideText) {
    const text = (overrideText || commandInput.value).trim();
    if (!text || isLoading) return;

    isLoading = true;
    submitBtn.disabled = true;
    submitBtn.style.opacity = '0.5';
    submitBtn.innerHTML = '<div class="spinner" style="width:20px;height:20px;border-width:2px;"></div>';

    try {
      const resp = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();

      displayResults(data);
      AvoidScene.executeAction(data.boat_action);
      modelStatus.classList.add('ready');
      commandInput.value = '';
    } catch (err) {
      console.error('[API]', err);
      AvoidScene.showNotification('API request failed');
    } finally {
      isLoading = false;
      submitBtn.disabled = false;
      submitBtn.style.opacity = '1';
      submitBtn.innerHTML = '<svg viewBox="0 0 24 24" width="20" height="20"><path fill="currentColor" d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>';
      commandInput.focus();
    }
  }

  // ---- Display ----
  function displayResults(data) {
    resultPlaceholder.classList.add('hidden');
    resultContent.classList.remove('hidden');

    intentLabel.textContent = data.intent;
    intentConf.textContent = `${(data.intent_confidence * 100).toFixed(1)}%`;

    intentBars.innerHTML = '';
    for (const [label, score] of Object.entries(data.top_intents)) {
      const isTop = label === data.intent;
      const row = document.createElement('div');
      row.className = 'intent-bar-row';
      row.innerHTML = `
        <span class="intent-bar-label">${label}</span>
        <div class="intent-bar-track">
          <div class="intent-bar-fill ${isTop ? 'top' : ''}" style="width:${(score * 100).toFixed(1)}%"></div>
        </div>
        <span class="intent-bar-val">${(score * 100).toFixed(1)}%</span>`;
      intentBars.appendChild(row);
    }

    entityResult.innerHTML = '';
    if (!data.entities.length) {
      entityResult.innerHTML = '<span class="entity-none">No entities detected</span>';
    } else {
      for (const ent of data.entities) {
        const chip = document.createElement('span');
        chip.className = `entity-chip ${ent.entity}`;
        chip.innerHTML = `<span class="etype">${ent.entity}</span>${ent.text}`;
        entityResult.appendChild(chip);
      }
    }

    smcpEn.textContent = data.smcp_en;
    smcpZh.textContent = data.smcp_zh;
  }

  // Health ping
  (async () => {
    try {
      const r = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: 'ping' }),
      });
      if (r.ok) modelStatus.classList.add('ready');
    } catch (_) {}
  })();
})();
