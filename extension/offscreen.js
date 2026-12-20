// Runs in the offscreen document: owns the captured tab stream, the audio graph and the WebSocket.
let stream = null;
let audioCtx = null;
let worklet = null;
let ws = null;
let settings = null;
let reconnectTimer = null;
let retries = 0;
let running = false;

function report(status, error = '') {
  chrome.runtime.sendMessage({ target: 'background', type: 'status', status, error }).catch(() => {});
}

function sendConfig() {
  if (ws?.readyState !== WebSocket.OPEN) return;
  ws.send(JSON.stringify({
    type: 'config', source_lang: settings.sourceLang, target_langs: settings.targetLangs,
  }));
}

function connect() {
  clearTimeout(reconnectTimer);
  report(retries ? 'reconnecting' : 'connecting');
  ws = new WebSocket(settings.serverUrl);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => {
    retries = 0;
    sendConfig();
  };
  ws.onmessage = (e) => {
    const event = JSON.parse(e.data);
    if (event.type === 'ready') report('live');
    else if (event.type === 'error') report('error', event.message);
    else chrome.runtime.sendMessage({ target: 'background', type: 'subtitle', event }).catch(() => {});
  };
  ws.onclose = () => {
    if (!running) return;
    retries += 1;
    report('error', "Can't reach the translation server. Start it in Terminal with: python server.py (retrying…)");
    reconnectTimer = setTimeout(connect, Math.min(10000, 1000 * 2 ** Math.min(retries, 4)));
  };
}

async function start(streamId, newSettings) {
  await stop();
  settings = newSettings;
  running = true;
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { mandatory: { chromeMediaSource: 'tab', chromeMediaSourceId: streamId } },
    video: false,
  });
  audioCtx = new AudioContext();
  await audioCtx.audioWorklet.addModule('audio-processor.js');
  const source = audioCtx.createMediaStreamSource(stream);
  // Capturing a tab mutes it; route the audio back out so the user still hears it.
  source.connect(audioCtx.destination);

  worklet = new AudioWorkletNode(audioCtx, 'pcm16k-processor', {
    processorOptions: { targetRate: 16000, chunkMs: 100 },
  });
  worklet.port.onmessage = (e) => {
    if (ws?.readyState === WebSocket.OPEN) ws.send(e.data);
  };
  const sink = audioCtx.createGain();
  sink.gain.value = 0; // keeps the worklet pulled by the graph without doubling the audio
  source.connect(worklet).connect(sink).connect(audioCtx.destination);
  connect();
}

async function stop() {
  running = false;
  clearTimeout(reconnectTimer);
  if (ws) {
    if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'flush' }));
    const old = ws;
    setTimeout(() => old.close(), 1500); // give the server a moment to return the last line
    ws = null;
  }
  worklet?.port.postMessage('stop');
  stream?.getTracks().forEach((t) => t.stop());
  await audioCtx?.close().catch(() => {});
  stream = audioCtx = worklet = null;
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.target !== 'offscreen') return;
  if (msg.type === 'start') {
    start(msg.streamId, msg.settings).then(
      () => sendResponse({ ok: true }),
      (err) => sendResponse({ ok: false, error: String(err.message || err) }),
    );
    return true;
  }
  if (msg.type === 'stop') {
    stop().then(() => sendResponse({ ok: true }));
    return true;
  }
  if (msg.type === 'client-stats') {
    if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'client_stats', ...msg.stats }));
    return;
  }
  if (msg.type === 'config') {
    settings = { ...settings, ...msg.settings };
    sendConfig();
    sendResponse({ ok: true });
  }
});
