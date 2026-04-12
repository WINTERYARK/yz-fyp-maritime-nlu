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
  const modelStatus    = document.getElementById('modelStatus');

  let isLoading = false;
  let isVoiceProcessing = false;
  let voiceFeedbackTimer = null;
  let voiceBackendAvailable = true;
  let voiceUnavailableReason = '';

  // ---- Init scene ----
  MaritimeScene.init(document.getElementById('maritimeCanvas'));

  function normalizeVoiceTranscript(text) {
    return text.replace(/[，。！？,.!?]/g, '').replace(/\s+/g, '').trim();
  }

  function showVoiceFeedback(message, tone = 'info', timeoutMs = 0) {
    clearTimeout(voiceFeedbackTimer);

    voiceFeedback.classList.remove('hidden', 'is-recording', 'is-error', 'is-success', 'is-info');
    voiceFeedback.classList.add(`is-${tone}`);
    voiceText.textContent = message;

    if (timeoutMs > 0) {
      voiceFeedbackTimer = window.setTimeout(() => {
        if (!SpeechInput.isRecording && !isVoiceProcessing) {
          hideVoiceFeedback();
        }
      }, timeoutMs);
    }
  }

  function hideVoiceFeedback() {
    clearTimeout(voiceFeedbackTimer);
    voiceFeedback.classList.add('hidden');
    voiceFeedback.classList.remove('is-recording', 'is-error', 'is-success', 'is-info');
    voiceText.textContent = '';
  }

  function syncVoiceButtonState() {
    const disabled = !SpeechInput.supported || !voiceBackendAvailable || isVoiceProcessing || isLoading;
    voiceBtn.disabled = disabled;
    voiceBtn.title = voiceUnavailableReason || voiceBtn.title || 'Voice input';
  }

  async function blobToBase64(blob) {
    return await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onloadend = () => {
        if (typeof reader.result !== 'string') {
          reject(new Error('Failed to read recording.'));
          return;
        }

        const parts = reader.result.split(',');
        resolve(parts[parts.length - 1] || '');
      };
      reader.onerror = () => reject(new Error('Failed to read recording.'));
      reader.readAsDataURL(blob);
    });
  }

  async function parseApiError(resp, fallbackMessage) {
    try {
      const payload = await resp.json();
      if (payload && payload.detail) {
        return payload.detail;
      }
    } catch (e) {
      /* ignore */
    }
    return fallbackMessage;
  }

  async function transcribeAudio(blob, mimeType) {
    isVoiceProcessing = true;
    syncVoiceButtonState();
    showVoiceFeedback('Recording complete, transcribing...', 'info');

    try {
      const audioBase64 = await blobToBase64(blob);
      const resp = await fetch('/api/transcribe', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          audio_base64: audioBase64,
          mime_type: mimeType,
        }),
      });

      if (!resp.ok) {
        throw new Error(await parseApiError(resp, `Audio transcription failed (HTTP ${resp.status})`));
      }

      const data = await resp.json();
      const normalizedText = normalizeVoiceTranscript(data.text || '');

      if (!normalizedText) {
        throw new Error('Whisper did not recognize valid text, please try again.');
      }

      commandInput.value = normalizedText;
      showVoiceFeedback(`Recognized: ${normalizedText}`, 'success', 3500);
      await submitCommand(normalizedText);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Audio transcription failed';
      showVoiceFeedback(message, 'error', 6000);
      MaritimeScene.showNotification(message);
    } finally {
      isVoiceProcessing = false;
      syncVoiceButtonState();
    }
  }

  // ---- Init speech ----
  SpeechInput.init({
    onAudioCaptured(blob, mimeType) {
      transcribeAudio(blob, mimeType);
    },
    onStateChange(recording) {
      voiceBtn.classList.toggle('recording', recording);
      if (recording) {
        showVoiceFeedback('Recording, click microphone to stop. Max 10 seconds.', 'recording');
      } else if (!isVoiceProcessing && voiceFeedback.classList.contains('is-recording')) {
        hideVoiceFeedback();
      }
    },
    onError(message) {
      showVoiceFeedback(message, 'error', 6000);
      MaritimeScene.showNotification(message);
    },
    onUnsupported(message) {
      showVoiceFeedback(message, 'info');
    }
  });

  if (!SpeechInput.supported) {
    voiceUnavailableReason = SpeechInput.unavailableReason || 'Recording not supported in this browser';
    showVoiceFeedback(voiceUnavailableReason, 'info');
  }
  syncVoiceButtonState();

  // ---- Event listeners ----
  submitBtn.addEventListener('click', submitCommand);
  commandInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submitCommand();
    }
  });
  voiceBtn.addEventListener('click', () => {
    if (!voiceBtn.disabled) SpeechInput.toggle();
  });

  // ---- API call ----
  async function submitCommand(overrideText = null) {
    const text = (overrideText == null ? commandInput.value : overrideText).trim();
    if (!text || isLoading) return;

    isLoading = true;
    submitBtn.disabled = true;
    syncVoiceButtonState();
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
      MaritimeScene.executeAction(data.boat_action);
      modelStatus.classList.add('ready');
      
      // Clear input after successful submission
      commandInput.value = '';
    } catch (err) {
      console.error('[API]', err);
      MaritimeScene.showNotification('API request failed');
    } finally {
      isLoading = false;
      submitBtn.disabled = false;
      syncVoiceButtonState();
      showLoading(false);
      commandInput.focus(); // Keep focus for next command
    }
  }

  function showLoading(on) {
    submitBtn.style.opacity = on ? '0.5' : '1';
    if (on) {
      // Add visual loading feedback to the button
      submitBtn.innerHTML = '<div class="spinner" style="width:20px;height:20px;border-width:2px;"></div>';
    } else {
      // Restore SVG icon
      submitBtn.innerHTML = '<svg viewBox="0 0 24 24" width="20" height="20"><path fill="currentColor" d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg>';
    }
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

  // ---- Mark model ready once first call succeeds ----
  // Also try a health ping and ASR status on load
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

  (async () => {
    try {
      const resp = await fetch('/api/asr-status');
      if (!resp.ok) {
        voiceBackendAvailable = false;
        if (SpeechInput.supported) {
          voiceUnavailableReason = 'Unable to reach Whisper backend.';
          showVoiceFeedback(voiceUnavailableReason, 'info');
        }
        syncVoiceButtonState();
        return;
      }

      const data = await resp.json();
      voiceBackendAvailable = !!data.available;
      if (SpeechInput.supported) {
        voiceUnavailableReason = data.available ? 'Click to record audio' : (data.detail || 'Whisper backend unavailable');
      }
      syncVoiceButtonState();

      if (SpeechInput.supported && !data.available) {
        showVoiceFeedback(voiceUnavailableReason, 'info');
      }
    } catch (e) {
      voiceBackendAvailable = false;
      if (SpeechInput.supported) {
        voiceUnavailableReason = 'Cannot connect to Whisper backend.';
      }
      syncVoiceButtonState();
      if (SpeechInput.supported) {
        showVoiceFeedback(voiceUnavailableReason, 'info');
      }
    }
  })();
})();
