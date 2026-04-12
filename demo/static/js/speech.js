/**
 * Audio capture wrapper based on MediaRecorder.
 * Records from the microphone and returns an audio blob for backend ASR.
 */
const SpeechInput = (() => {
  const MAX_RECORDING_MS = 10000;

  let mediaRecorder = null;
  let mediaStream = null;
  let chunks = [];
  let isRecording = false;
  let stopTimer = null;

  let onAudioCaptured = () => {};
  let onStateChange = () => {};
  let onError = () => {};
  let onUnsupported = () => {};

  function setRecording(nextState) {
    if (isRecording === nextState) return;
    isRecording = nextState;
    onStateChange(isRecording);
  }

  function isTrustedLocalhost() {
    const host = window.location.hostname;
    return host === 'localhost' || host === '127.0.0.1' || host === '::1';
  }

  function getSupportInfo() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      return {
        supported: false,
        reason: 'Microphone recording is not supported in this browser. Please use a recent version of Chrome / Edge / Safari.',
      };
    }

    if (!window.MediaRecorder) {
      return {
        supported: false,
        reason: 'MediaRecorder is not supported in this browser. Recording is unavailable.',
      };
    }

    if (!window.isSecureContext && !isTrustedLocalhost()) {
      return {
        supported: false,
        reason: 'Recording requires HTTPS or localhost. Please open the page via http://localhost:8000.',
      };
    }

    return { supported: true, reason: '' };
  }

  function getErrorMessage(error) {
    const code = error && (error.name || error.code);
    switch (code) {
      case 'NotAllowedError':
      case 'PermissionDeniedError':
        return 'Microphone permission denied. Please allow microphone access in the browser address bar and try again.';
      case 'NotFoundError':
      case 'DevicesNotFoundError':
        return 'No microphone detected. Please check your system input devices.';
      case 'NotReadableError':
      case 'TrackStartError':
        return 'Microphone is in use by another application. Please close it and try again.';
      case 'SecurityError':
        return 'Recording is not allowed in this page context. Please use localhost or HTTPS.';
      default:
        return 'Failed to start recording. Please check browser permissions and microphone status.';
    }
  }

  function cleanupStream() {
    if (mediaStream) {
      for (const track of mediaStream.getTracks()) {
        track.stop();
      }
      mediaStream = null;
    }
  }

  function clearStopTimer() {
    if (stopTimer) {
      clearTimeout(stopTimer);
      stopTimer = null;
    }
  }

  function getPreferredMimeType() {
    const candidates = [
      'audio/webm;codecs=opus',
      'audio/webm',
      'audio/ogg;codecs=opus',
      'audio/mp4',
    ];

    for (const mimeType of candidates) {
      if (window.MediaRecorder.isTypeSupported(mimeType)) {
        return mimeType;
      }
    }

    return '';
  }

  const supportInfo = getSupportInfo();
  const supported = supportInfo.supported;

  function init(opts) {
    onAudioCaptured = opts.onAudioCaptured || (() => {});
    onStateChange = opts.onStateChange || (() => {});
    onError = opts.onError || (() => {});
    onUnsupported = opts.onUnsupported || (() => {});

    if (!supported) {
      onUnsupported(supportInfo.reason);
    }
  }

  async function start() {
    if (!supported || isRecording) return;

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      chunks = [];

      const mimeType = getPreferredMimeType();
      mediaRecorder = mimeType ? new MediaRecorder(mediaStream, { mimeType }) : new MediaRecorder(mediaStream);

      mediaRecorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          chunks.push(event.data);
        }
      };

      mediaRecorder.onstop = async () => {
        const audioBlob = new Blob(chunks, {
          type: mediaRecorder && mediaRecorder.mimeType ? mediaRecorder.mimeType : (mimeType || 'audio/webm'),
        });

        cleanupStream();
        clearStopTimer();
        mediaRecorder = null;
        chunks = [];
        setRecording(false);

        if (audioBlob.size > 0) {
          onAudioCaptured(audioBlob, audioBlob.type);
        } else {
          onError('Recording is empty, please try again.', 'empty-audio');
        }
      };

      mediaRecorder.onerror = (event) => {
        onError(`Recording failed: ${event.error && event.error.message ? event.error.message : 'unknown error'}`, 'recorder-error');
        stop();
      };

      mediaRecorder.start();
      setRecording(true);
      stopTimer = window.setTimeout(() => {
        if (isRecording) {
          stop();
        }
      }, MAX_RECORDING_MS);
    } catch (error) {
      cleanupStream();
      clearStopTimer();
      onError(getErrorMessage(error), error && error.name ? error.name : 'record-start-failed');
    }
  }

  function stop() {
    if (!mediaRecorder || mediaRecorder.state === 'inactive') {
      cleanupStream();
      clearStopTimer();
      setRecording(false);
      return;
    }

    clearStopTimer();
    mediaRecorder.stop();
  }

  function toggle() {
    if (isRecording) stop(); else start();
  }

  return {
    supported,
    unavailableReason: supportInfo.reason,
    init,
    start,
    stop,
    toggle,
    get isRecording() { return isRecording; },
  };
})();
