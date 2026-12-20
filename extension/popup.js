import { getSettings } from './settings.js';

const $ = (id) => document.getElementById(id);
const toggle = $('toggle');

const PILL = {
  idle: ['off', 'Off'],
  connecting: ['connecting', 'Connecting'],
  reconnecting: ['connecting', 'Reconnecting'],
  live: ['live', 'Live'],
  error: ['error', 'Error'],
};
const PREVIEW = {
  original: '오늘은 서울에서 가장 유명한 맛집을 소개할게요.',
  translations: {
    en: "Today I'll introduce Seoul's most famous restaurant.",
    vi: 'Hôm nay mình sẽ giới thiệu quán ăn nổi tiếng nhất Seoul.',
  },
};
const PREVIEW_FONT = { S: 12, M: 14, L: 16, XL: 18 };

let activeTab = null;
let settings = null;
let localError = null;

function hostOf(url) {
  try {
    return new URL(url).hostname.replace(/^www\./, '');
  } catch {
    return '';
  }
}

function showError(message) {
  const unreachable = /reach the (translation )?server|websocket/i.test(message);
  $('error').hidden = !message;
  if (!message) return;
  if (unreachable) {
    $('errorTitle').textContent = "Can't reach the translation server";
    $('errorText').innerHTML = 'Open Terminal in the project\'s <b>server</b> folder and run:<code>source .venv/bin/activate<br>python server.py</code>Subtitles reconnect by themselves once it\'s running.';
  } else {
    $('errorTitle').textContent = 'Subtitles stopped';
    $('errorText').textContent = message;
  }
}

async function renderState() {
  const { vtState: state = { tabId: null, status: 'idle' } } = await chrome.storage.session.get('vtState');
  const capturingHere = state.tabId != null && state.tabId === activeTab?.id;
  const capturingElsewhere = state.tabId != null && !capturingHere;

  toggle.textContent = capturingHere ? 'Stop subtitles' : capturingElsewhere ? 'Move subtitles to this tab' : 'Start subtitles';
  toggle.classList.toggle('stop', capturingHere);

  const host = hostOf(activeTab?.url);
  $('where').textContent = capturingElsewhere ? 'Subtitles are running on another tab'
    : capturingHere ? `Showing subtitles on ${host || 'this tab'}`
      : host ? `on ${host}` : '';

  const [cls, label] = PILL[state.status] || PILL.idle;
  $('statePill').className = `pill ${cls}`;
  $('statePill').textContent = label;
  showError(localError || (state.status === 'error' ? state.error : ''));
}

toggle.addEventListener('click', async () => {
  toggle.disabled = true;
  localError = null;
  try {
    const { vtState } = await chrome.storage.session.get('vtState');
    if (vtState?.tabId === activeTab.id) {
      await chrome.runtime.sendMessage({ target: 'background', type: 'stop' });
    } else {
      if (vtState?.tabId != null) await chrome.runtime.sendMessage({ target: 'background', type: 'stop' });
      // Must be requested while the popup (a user gesture on this tab) is open.
      const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: activeTab.id });
      const res = await chrome.runtime.sendMessage({
        target: 'background', type: 'start', tabId: activeTab.id, streamId,
      });
      if (!res?.ok) throw new Error(res?.error);
    }
  } catch (err) {
    localError = /chrome:\/\/|Chrome pages|cannot be captured/i.test(String(err.message))
      ? "This page can't be captured. Open a normal website, like YouTube."
      : String(err.message || err);
  } finally {
    toggle.disabled = false;
    renderState();
  }
});

// Same one-line behaviour as the captions: keep the end of the text, drop words from the front.
function fitTail(span, text) {
  span.textContent = text;
  const words = text.split(' ');
  for (let i = 1; span.scrollWidth > span.clientWidth && i < words.length; i++) {
    span.textContent = `… ${words.slice(i).join(' ')}`;
  }
}

function previewRow(box, cls, tagLang, text) {
  const row = document.createElement('div');
  row.className = cls;
  if (tagLang) {
    const tag = document.createElement('span');
    tag.className = `cap-tag ${tagLang}`;
    tag.textContent = tagLang.toUpperCase();
    row.append(tag);
  }
  const span = document.createElement('span');
  span.className = 'cap-text';
  row.append(span);
  box.append(row);
  return () => fitTail(span, text);
}

function renderPreview() {
  const box = $('previewBox');
  box.replaceChildren();
  box.style.fontSize = `${PREVIEW_FONT[settings.textSize] || 14}px`;
  const both = settings.targetLangs.length > 1;
  const fits = settings.targetLangs.map((lang) => previewRow(box, 'cap-row', both ? lang : null, PREVIEW.translations[lang]));
  if (settings.showOriginal) fits.push(previewRow(box, 'cap-orig', null, PREVIEW.original));
  fits.forEach((fit) => fit());
}

function save(patch) {
  settings = { ...settings, ...patch };
  chrome.storage.sync.set(patch);
  renderControls();
}

function renderControls() {
  for (const b of $('sourceLang').querySelectorAll('button')) {
    b.setAttribute('aria-checked', String(b.dataset.value === settings.sourceLang));
  }
  for (const b of $('targets').querySelectorAll('button')) {
    b.setAttribute('aria-pressed', String(settings.targetLangs.includes(b.dataset.value)));
  }
  for (const b of $('textSize').querySelectorAll('button')) {
    b.setAttribute('aria-checked', String(b.dataset.value === settings.textSize));
  }
  $('showOriginal').checked = settings.showOriginal;
  renderPreview();
}

function initControls() {
  $('sourceLang').addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (b) save({ sourceLang: b.dataset.value });
  });
  $('targets').addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    const on = settings.targetLangs.includes(b.dataset.value);
    const next = on ? settings.targetLangs.filter((t) => t !== b.dataset.value) : [...settings.targetLangs, b.dataset.value];
    if (!next.length) return; // keep at least one subtitle language
    save({ targetLangs: ['en', 'vi'].filter((t) => next.includes(t)) });
  });
  $('textSize').addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (b) save({ textSize: b.dataset.value });
  });
  $('showOriginal').addEventListener('change', (e) => save({ showOriginal: e.target.checked }));
  $('serverUrl').value = settings.serverUrl;
  $('serverUrl').addEventListener('change', (e) => save({ serverUrl: e.target.value.trim() }));
  renderControls();
}

// The file page is served by the same local server as the live subtitles.
$('openFiles').addEventListener('click', () => {
  let url = 'http://127.0.0.1:8765/';
  try {
    const ws = new URL(settings.serverUrl);
    url = `${ws.protocol === 'wss:' ? 'https:' : 'http:'}//${ws.host}/`;
  } catch {
    // keep the default address
  }
  chrome.tabs.create({ url });
});

async function showPinHint() {
  try {
    const { isOnToolbar } = await chrome.action.getUserSettings();
    $('pinHint').hidden = isOnToolbar;
  } catch {
    // getUserSettings needs Chrome 91+; without it, just skip the hint.
  }
}

[activeTab] = await chrome.tabs.query({ active: true, currentWindow: true });
settings = await getSettings();
initControls();
showPinHint();
chrome.storage.session.onChanged.addListener(renderState);
renderState();
