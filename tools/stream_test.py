"""Streams WAV files to the running server in real time (like the extension) and times the replies.

usage: server/.venv/bin/python tools/stream_test.py SOURCE_LANG TARGETS WAV [WAV...]   (VT_PORT picks the server port)
  e.g. server/.venv/bin/python tools/stream_test.py en en talk.wav
WAV files must be 16 kHz mono 16-bit. To make one from text on a Mac:
  say -v Samantha -o talk.wav --data-format=LEI16@16000 "Hello there, this is a test."
"""
import asyncio
import json
import os
import sys
import time
import wave

import websockets


async def stream(path, source, targets):
    with wave.open(path) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, "need 16 kHz mono int16"
        pcm = w.readframes(w.getnframes())
    pcm += b"\x00\x00" * 16000 * 2  # 2 s of silence after the speech
    chunk = 1600 * 2  # 100 ms of int16, like the extension
    print(f"\n=== {path.rsplit('/', 1)[-1]}")
    async with websockets.connect(f"ws://127.0.0.1:{os.environ.get('VT_PORT', '8765')}/ws", max_size=None) as ws:
        await ws.send(json.dumps({"type": "config", "source_lang": source, "target_langs": targets}))
        await ws.recv()
        t0 = time.perf_counter()

        async def send():
            for i in range(0, len(pcm), chunk):
                await ws.send(pcm[i:i + chunk])
                await asyncio.sleep(max(0, t0 + (i + chunk) / 32000 - time.perf_counter()))
            await asyncio.sleep(3)

        async def recv():
            async for raw in ws:
                e = json.loads(raw)
                now = time.perf_counter() - t0
                if e["type"] == "partial" and e["text"]:
                    print(f"  {now:5.2f}s partial     #{e['id']}  {e['text'][:70]}")
                elif e["type"] == "final":
                    print(f"  {now:5.2f}s FINAL       #{e['id']}  words ended at {e['end']:.2f}s, final {now - e['end']:.2f}s later"
                          f"\n                         {e['text']}")
                elif e["type"] == "translation" and e["text"] != next(iter(e["translations"].values()), None):
                    tag = "FINAL TR " if e["final"] else "partial tr"
                    print(f"  {now:5.2f}s {tag}  #{e['id']}  " + " | ".join(f"{k}: {v[:60]}" for k, v in e["translations"].items()))

        sender = asyncio.create_task(send())
        receiver = asyncio.create_task(recv())
        await sender
        receiver.cancel()


async def main():
    source, targets = sys.argv[1], sys.argv[2].split(",")
    for path in sys.argv[3:]:
        await stream(path, source, targets)


asyncio.run(main())
