import { getSettings } from './settings.js';

const OFFSCREEN_URL = 'offscreen.html';

async function getState() {
  const { vtState } = await chrome.storage.session.get('vtState');
  return vtState || { tabId: null, status: 'idle', error: '' };
}

async function setState(patch) {
  const state = { ...(await getState()), ...patch };
  await chrome.storage.session.set({ vtState: state });
  return state;
}

async function ensureOffscreen() {
  const contexts = await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] });
  if (contexts.length) return;
  await chrome.offscreen.createDocument({
    url: OFFSCREEN_URL,
    reasons: ['USER_MEDIA'],
    justification: 'Capture tab audio to generate live subtitles',
  });
}

async function ensureOverlay(tabId) {
  try {
    await chrome.tabs.sendMessage(tabId, { type: 'vt-ping' });
  } catch {
    // Tab was open before the extension was installed/reloaded.
    await chrome.scripting.executeScript({ target: { tabId }, files: ['content.js'] }).catch(() => {});
  }
}

function sendToTab(tabId, message) {
  if (tabId != null) chrome.tabs.sendMessage(tabId, message).catch(() => {});
}

async function start(tabId, streamId) {
  const current = await getState();
  if (current.tabId != null) await stop();
  try {
    streamId ??= await chrome.tabCapture.getMediaStreamId({ targetTabId: tabId });
    await ensureOverlay(tabId);
    await ensureOffscreen();
    await setState({ tabId, status: 'connecting', error: '' });
    const res = await chrome.runtime.sendMessage({
      target: 'offscreen', type: 'start', streamId, settings: await getSettings(),
    });
    if (!res?.ok) throw new Error(res?.error || 'Could not start audio capture');
    sendToTab(tabId, { type: 'vt-show' });
  } catch (err) {
    await setState({ tabId: null, status: 'error', error: String(err.message || err) });
    throw err;
  }
}

async function stop() {
  const { tabId } = await getState();
  await chrome.runtime.sendMessage({ target: 'offscreen', type: 'stop' }).catch(() => {});
  sendToTab(tabId, { type: 'vt-hide' });
  await setState({ tabId: null, status: 'idle', error: '' });
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.target !== 'background') return;
  (async () => {
    switch (msg.type) {
      case 'start':
        await start(msg.tabId, msg.streamId);
        return { ok: true };
      case 'stop':
        await stop();
        return { ok: true };
      case 'status': {
        const state = await getState();
        // Ignore late status updates after the user pressed Stop.
        if (state.tabId == null && msg.status !== 'error') return { ok: true };
        await setState({ status: msg.status, error: msg.error || '' });
        sendToTab(state.tabId, { type: 'vt-status', status: msg.status, error: msg.error || '' });
        return { ok: true };
      }
      case 'subtitle': {
        const { tabId } = await getState();
        sendToTab(tabId, { type: 'vt-subtitle', event: msg.event });
        return { ok: true };
      }
      case 'client-stats':
        chrome.runtime.sendMessage({ target: 'offscreen', type: 'client-stats', stats: msg.stats }).catch(() => {});
        return { ok: true };
    }
  })().then(sendResponse, (err) => sendResponse({ ok: false, error: String(err.message || err) }));
  return true;
});

chrome.storage.onChanged.addListener(async (changes, area) => {
  if (area !== 'sync') return;
  const { tabId } = await getState();
  if (tabId == null) return;
  chrome.runtime.sendMessage({ target: 'offscreen', type: 'config', settings: await getSettings() }).catch(() => {});
});

chrome.tabs.onRemoved.addListener(async (tabId) => {
  if ((await getState()).tabId === tabId) await stop();
});

chrome.commands.onCommand.addListener(async (command, tab) => {
  if (command !== 'toggle-subtitles' || !tab?.id) return;
  const state = await getState();
  if (state.tabId === tab.id) await stop();
  else await start(tab.id).catch(() => {});
});
