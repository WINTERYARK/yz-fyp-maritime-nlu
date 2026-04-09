/**
 * Web Speech API wrapper for voice input.
 * Supports Chinese (zh-CN) primary with English fallback.
 */
const SpeechInput = (() => {

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  let recognition = null;
  let isRecording = false;
  let onResult = null;
  let onStateChange = null;

  const supported = !!SpeechRecognition;

  function init(opts) {
    onResult = opts.onResult || (() => {});
    onStateChange = opts.onStateChange || (() => {});

    if (!supported) {
      console.warn('[Speech] Web Speech API not supported in this browser');
      return;
    }

    recognition = new SpeechRecognition();
    recognition.lang = 'zh-CN';
    recognition.continuous = false;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;

    recognition.onresult = (event) => {
      let finalTranscript = '';
      let interimTranscript = '';

      for (let i = event.resultIndex; i < event.results.length; i++) {
        const transcript = event.results[i][0].transcript;
        if (event.results[i].isFinal) {
          finalTranscript += transcript;
        } else {
          interimTranscript += transcript;
        }
      }

      if (finalTranscript) {
        onResult(finalTranscript, true);
        stop();
      } else if (interimTranscript) {
        onResult(interimTranscript, false);
      }
    };

    recognition.onerror = (event) => {
      console.warn('[Speech] Error:', event.error);
      if (event.error !== 'aborted') {
        stop();
      }
    };

    recognition.onend = () => {
      if (isRecording) {
        stop();
      }
    };
  }

  function start() {
    if (!supported || !recognition || isRecording) return;
    try {
      recognition.start();
      isRecording = true;
      onStateChange(true);
    } catch (e) {
      console.warn('[Speech] Start failed:', e);
    }
  }

  function stop() {
    if (!recognition) return;
    try { recognition.stop(); } catch (e) { /* ignore */ }
    isRecording = false;
    onStateChange(false);
  }

  function toggle() {
    if (isRecording) stop(); else start();
  }

  return {
    supported,
    init,
    start,
    stop,
    toggle,
    get isRecording() { return isRecording; },
  };
})();
