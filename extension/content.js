// Subtitle overlay. Lives in a shadow root so page styles can't break it.
// Captions sit on top of the page's main video (like built-in captions) and follow it as it moves.
(() => {
  if (window.__vtOverlayLoaded) return;
  window.__vtOverlayLoaded = true;

  const LANG_TAGS = { en: 'EN', vi: 'VI', ko: 'KO', ja: 'JA' };
  const TEXT_SCALE = { S: 0.8, M: 1, L: 1.2, XL: 1.45 };
  const MAX_CUES = 2; // the current sentence plus the one before it
  const HIDE_AFTER_MS = 7000;

  let prefs = { showOriginal: true, textSize: 'M', targetLangs: ['en'] };
  // Subtitle lines by id: { id, lang, text, translations, final }. Partials and finals share ids.
  const lines = new Map();
  let status = null;
  let hideTimer = null;
  let visible = false;
  let customPos = null; // { x, y } as fractions of the viewport, set by dragging
  let baseFont = 24;

  const host = document.createElement('div');
  host.id = 'vt-subtitle-host';
  const root = host.attachShadow({ mode: 'open' });
  root.innerHTML = `
    <style>
      :host { all: initial; }
      .wrap {
        position: fixed; left: 50%; bottom: 8%; transform: translateX(-50%);
        z-index: 2147483647; width: min(90vw, 1000px);
        display: flex; flex-direction: column; align-items: center; gap: .3em;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans",
          "Apple SD Gothic Neo", "Noto Sans KR", "Hiragino Sans", "Noto Sans JP", sans-serif;
        line-height: 1.4; cursor: grab; user-select: none;
        transition: opacity .25s ease;
        -webkit-font-smoothing: antialiased;
      }
      .wrap.dragging { cursor: grabbing; transition: none; }
      .wrap.idle { opacity: 0; pointer-events: none; }

      /* One fixed-width box, one line per language. Text rolls: new words appear on the right and
         the oldest scroll off the left, so the box never jumps or changes size. */
      .box {
        display: flex; flex-direction: column; gap: .12em; width: 100%; box-sizing: border-box;
        padding: .4em .7em; border-radius: .4em; text-align: left; color: #fff;
        background: rgba(14, 10, 13, .9); box-shadow: 0 4px 18px rgba(0, 0, 0, .35);
      }
      .row { display: flex; align-items: baseline; gap: .45em; min-width: 0; }
      .text { flex: 0 1 auto; min-width: 0; white-space: nowrap; overflow: hidden; }
      .tr { font-weight: 650; letter-spacing: .005em; }
      .orig { font-size: .68em; font-weight: 500; color: #ffc6dc; }
      .tag {
        flex: none; padding: .14em .4em; border-radius: .35em; min-width: 1.6em; text-align: center;
        background: #ff5c9a; color: #fff; font-size: .5em; font-weight: 700; letter-spacing: .06em;
        line-height: 1.2; position: relative; top: -.15em;
      }
      .tag.vi { background: #8f6bff; }
      .live-dot {
        display: inline-block; width: .32em; height: .32em; margin-left: .4em; border-radius: 50%;
        background: #ff5c9a; vertical-align: .18em; animation: pulse 1s ease-in-out infinite;
      }
      @keyframes pulse { 50% { opacity: .25; transform: scale(.7); } }

      .status {
        display: inline-flex; align-items: center; gap: 8px; font-size: 13px; font-weight: 600;
        padding: 7px 12px; border-radius: 999px; background: rgba(14, 10, 13, .88); color: #fff;
      }
      .status::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: #ff5c9a; }
      .status.connecting::before { background: #f6b73c; }
      .status.error { background: #b3261e; max-width: 420px; text-align: left; line-height: 1.4; }
      .status.error::before { background: #fff; flex: none; }

      @media (prefers-reduced-motion: reduce) {
        .live-dot { animation: none; }
        .wrap { transition: none; }
      }
    </style>
    <div class="wrap idle" title="Drag to move · Double-click to put back on the video"></div>`;
  const wrap = root.querySelector('.wrap');

  function mount() {
    // In fullscreen only descendants of the fullscreen element are visible.
    const fs = document.fullscreenElement;
    const parent = fs && fs.tagName !== 'VIDEO' ? fs : document.documentElement;
    if (host.parentNode !== parent) parent.appendChild(host);
    place();
  }

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }

  // ---- Placement -------------------------------------------------------------------------

  // The largest visible video, preferring one that is playing.
  function findVideo() {
    let best = null;
    let bestScore = 0;
    for (const v of document.querySelectorAll('video')) {
      const r = v.getBoundingClientRect();
      const w = Math.min(r.right, innerWidth) - Math.max(r.left, 0);
      const h = Math.min(r.bottom, innerHeight) - Math.max(r.top, 0);
      if (w < 200 || h < 120) continue;
      const score = w * h * (v.paused ? 0.5 : 1);
      if (score > bestScore) {
        best = v;
        bestScore = score;
      }
    }
    return best;
  }

  function place() {
    const video = findVideo();
    if (video) {
      const r = video.getBoundingClientRect();
      const top = Math.max(r.top, 0);
      const bottom = Math.min(r.bottom, innerHeight);
      baseFont = Math.min(34, Math.max(15, (bottom - top) * 0.045));
      wrap.style.width = `${Math.min(r.width * 0.9, 1200)}px`;
      if (!customPos) {
        Object.assign(wrap.style, {
          left: `${r.left + r.width / 2}px`, top: '', transform: 'translateX(-50%)',
          bottom: `${innerHeight - bottom + (bottom - top) * 0.1}px`,
        });
      }
    } else {
      baseFont = 22;
      wrap.style.width = 'min(90vw, 1000px)';
      if (!customPos) Object.assign(wrap.style, { left: '50%', top: '', bottom: '8%', transform: 'translateX(-50%)' });
    }
    if (customPos) {
      Object.assign(wrap.style, {
        left: `${customPos.x * innerWidth}px`, top: `${customPos.y * innerHeight}px`,
        bottom: 'auto', transform: 'translateX(-50%)',
      });
    }
    wrap.style.fontSize = `${Math.round(baseFont * (TEXT_SCALE[prefs.textSize] || 1))}px`;
    const size = `${wrap.style.width}|${wrap.style.fontSize}`;
    const resized = size !== lastSize;
    lastSize = size;
    return resized;
  }
  let lastSize = '';

  // Videos move on scroll, resize, theater mode and layout changes; re-check a few times a second.
  let placeQueued = false;
  function queuePlace() {
    if (placeQueued || !visible) return;
    placeQueued = true;
    requestAnimationFrame(() => {
      placeQueued = false;
      if (place() && lines.size) render(); // re-fit the lines to the new box width
    });
  }
  addEventListener('scroll', queuePlace, { passive: true, capture: true });
  addEventListener('resize', queuePlace, { passive: true });
  setInterval(queuePlace, 400);

  // ---- Rendering -------------------------------------------------------------------------

  // Text of one line in one language. When another language is shown too, the video's own language uses
  // the text that was translated rather than the newest words, so all rows change at the same moment.
  function textIn(line, lang, synced) {
    if (line.lang === lang) return synced ? line.trText || '' : line.text;
    return line.translations?.[lang] || '';
  }

  // Words of one row across the recent lines, each tagged with where it came from.
  function rowItems(recent, getText, spaced) {
    const items = [];
    for (const l of recent) {
      const t = getText(l);
      if (!t) continue;
      // Japanese has no spaces between words: page by character.
      (spaced ? t.split(' ').filter(Boolean) : [...t]).forEach((w, i) => items.push({ id: l.id, i, w }));
    }
    return items;
  }

  // Shows the last line of the text as if it were word-wrapped from the beginning, like a page of
  // subtitles: words already shown never move, and the row starts over when it's full. A sentence that
  // would be split at the end of a row starts on the next row instead, if it fits there whole.
  function fitPage(span, items, sep) {
    const text = (from, to) => items.slice(from, to).map((it) => it.w).join(sep);
    const fits = (from, to) => {
      span.textContent = text(from, to);
      return span.scrollWidth <= span.clientWidth;
    };
    const sentenceStart = (k) => k > 0 && (items[k].i === 0 || /[.!?。！？]$/.test(items[k - 1].w));
    const sentenceEnd = (k) => {
      let e = k + 1;
      while (e < items.length && !sentenceStart(e)) e++;
      return e;
    };
    let rowStart = 0;
    for (let k = 1; k < items.length; k++) {
      if (!fits(rowStart, k + 1)) {
        rowStart = k; // word k doesn't fit: wrap
      } else if (sentenceStart(k)) {
        const end = sentenceEnd(k);
        if (!fits(rowStart, end) && fits(k, end)) rowStart = k; // keep the sentence together
      }
    }
    span.textContent = text(rowStart);
  }

  function addRow(box, cls, tagLang, items, sep, live) {
    const row = el('div', `row ${cls}`);
    if (tagLang) row.append(el('span', `tag ${tagLang}`, LANG_TAGS[tagLang]));
    const span = el('span', 'text');
    row.append(span);
    if (live) row.append(el('span', 'live-dot'));
    box.append(row);
    return () => fitPage(span, items, sep);
  }

  // The last finished sentence and the one being spoken share each row, so a new sentence continues
  // the page instead of replacing the box.
  function render() {
    wrap.replaceChildren();
    const recent = [...lines.values()].sort((a, b) => a.id - b.id).slice(-MAX_CUES);
    if (recent.length) {
      const box = el('div', 'box');
      const live = !recent[recent.length - 1].final;
      const videoLang = recent[recent.length - 1].lang;
      const langs = ['en', 'vi'].filter((t) => prefs.targetLangs.includes(t));
      const synced = langs.some((t) => t !== videoLang);
      const sep = (lang) => (lang === 'ja' ? '' : ' ');
      const fits = [];
      const rows = langs
        .map((lang) => [lang, rowItems(recent, (l) => textIn(l, lang, synced), lang !== 'ja')])
        .filter(([, items]) => items.length);
      rows.forEach(([lang, items], i) => {
        fits.push(addRow(box, 'tr', langs.length > 1 ? lang : null, items, sep(lang), live && i === rows.length - 1));
      });
      // When the video's language is one of the subtitle languages, that row already is the original.
      if (prefs.showOriginal && !langs.includes(videoLang)) {
        const items = rowItems(recent, (l) => l.trText || '', videoLang !== 'ja');
        if (items.length) fits.push(addRow(box, 'orig', null, items, sep(videoLang), false));
      }
      if (fits.length) {
        wrap.append(box);
        place(); // sets the width and font size the text is fitted to
        fits.forEach((fit) => fit());
      }
    }
    if (status && !recent.length) wrap.append(el('div', `status ${status.kind}`, status.text));
    wrap.classList.toggle('idle', !visible || !wrap.childElementCount);
    place();
  }

  // Original text shows as soon as Whisper hears it; its translation replaces it when ready.
  function applyEvent(ev) {
    const line = lines.get(ev.id);
    if (ev.type === 'partial') {
      if (ev.text) lines.set(ev.id, { translations: {}, ...line, id: ev.id, lang: ev.lang, text: ev.text, final: false });
      else if (line && !line.final) lines.delete(ev.id);
    } else if (ev.type === 'final') {
      // Keeps the quick translation of the in-progress line on screen until the full one arrives.
      lines.set(ev.id, { translations: {}, ...line, id: ev.id, lang: ev.lang, text: ev.text, final: true });
    } else if (ev.type === 'translation') {
      if (line && (ev.final || !line.final)) {
        line.translations = ev.translations;
        line.trText = ev.text; // the exact source text this translation belongs to
      }
    }
    const ids = [...lines.keys()].sort((a, b) => a - b);
    for (const id of ids.slice(0, -MAX_CUES)) lines.delete(id);
  }

  function bump() {
    clearTimeout(hideTimer);
    hideTimer = setTimeout(() => {
      lines.clear();
      render();
    }, HIDE_AFTER_MS);
  }

  // Reports how long subtitles take from the server to this page, so the server log shows the whole delay.
  const relay = { n: 0, sum: 0, max: 0 };
  function recordRelay(ev) {
    if (!ev.server_ts) return;
    const ms = Date.now() - ev.server_ts;
    relay.n += 1;
    relay.sum += ms;
    relay.max = Math.max(relay.max, ms);
  }
  setInterval(() => {
    if (!relay.n) return;
    const stats = { n: relay.n, relay_avg_ms: Math.round(relay.sum / relay.n), relay_max_ms: Math.round(relay.max) };
    Object.assign(relay, { n: 0, sum: 0, max: 0 });
    chrome.runtime.sendMessage({ target: 'background', type: 'client-stats', stats }).catch(() => {});
  }, 10000);

  // ---- Dragging: position is remembered per browser; double-click snaps back to the video ----

  let drag = null;
  wrap.addEventListener('pointerdown', (e) => {
    const r = wrap.getBoundingClientRect();
    drag = { dx: e.clientX - (r.left + r.width / 2), dy: e.clientY - r.top };
    wrap.setPointerCapture(e.pointerId);
    wrap.classList.add('dragging');
  });
  wrap.addEventListener('pointermove', (e) => {
    if (!drag) return;
    customPos = { x: (e.clientX - drag.dx) / innerWidth, y: (e.clientY - drag.dy) / innerHeight };
    place();
  });
  wrap.addEventListener('pointerup', () => {
    if (!drag) return;
    drag = null;
    wrap.classList.remove('dragging');
    chrome.storage.local.set({ overlayPos: customPos });
  });
  wrap.addEventListener('dblclick', () => {
    customPos = null;
    chrome.storage.local.remove('overlayPos');
    place();
  });

  chrome.storage.local.get('overlayPos').then(({ overlayPos }) => {
    // Older versions stored pixel strings; only fractions are reused.
    if (overlayPos && typeof overlayPos.x === 'number') customPos = overlayPos;
  });

  function loadPrefs() {
    chrome.storage.sync.get(prefs).then((p) => {
      prefs = { ...prefs, ...p };
      render();
    });
  }
  chrome.storage.onChanged.addListener((_c, area) => area === 'sync' && loadPrefs());
  document.addEventListener('fullscreenchange', mount);

  const STATUS = {
    connecting: { kind: 'connecting', text: 'Connecting to the translation server…' },
    reconnecting: { kind: 'connecting', text: 'Reconnecting…' },
    live: { kind: 'live', text: 'Listening' },
  };

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    switch (msg.type) {
      case 'vt-ping':
        sendResponse({ ok: true });
        return;
      case 'vt-show':
        visible = true;
        mount();
        break;
      case 'vt-hide':
        visible = false;
        lines.clear();
        status = null;
        break;
      case 'vt-status':
        visible = true;
        mount();
        status = msg.status === 'error' ? { kind: 'error', text: msg.error } : STATUS[msg.status] || null;
        break;
      case 'vt-subtitle':
        visible = true;
        mount();
        recordRelay(msg.event);
        applyEvent(msg.event);
        bump();
        break;
      default:
        return;
    }
    render();
  });

  mount();
  loadPrefs();
})();
