export const DEFAULT_SETTINGS = {
  serverUrl: 'ws://127.0.0.1:8765/ws',
  sourceLang: 'auto', // auto | en | vi | ko | ja
  targetLangs: ['en'], // any of en, vi
  showOriginal: true,
  textSize: 'M', // S | M | L | XL, scales the size picked from the video's height
};

export async function getSettings() {
  const stored = await chrome.storage.sync.get(DEFAULT_SETTINGS);
  return { ...DEFAULT_SETTINGS, ...stored };
}
