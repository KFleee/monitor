"""Subscribe through /ws, count fMP4 samples (trun), JPEGs, published detections and E2."""
import asyncio
from collections import Counter, defaultdict
import json
import os
import struct
import time
import urllib.request

import websockets


def health():
    with urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=5) as f:
        obj = json.load(f)
    return {k: obj[k] for k in ('ok', 'nvrOk', 'fresh')}


def samples(buf):
    n = 0
    while len(buf) >= 8:
        size, kind = struct.unpack_from('!I4s', buf)
        if size < 8 or size > 16000000:
            buf.clear()
            break
        if len(buf) < size:
            break
        if kind == b'moof':
            pos = buf.find(b'trun', 8, size)
            if pos >= 0 and pos+12 <= size:
                n += struct.unpack_from('!I', buf, pos+8)[0]
        del buf[:size]
    return n


def percentiles(values):
    a = sorted(values)
    return [a[int(p*len(a))] for p in (.5, .95)] if a else None


async def main():
    duration = int(os.getenv('SECONDS_TEST', 45))
    start = health()
    counts = defaultdict(Counter)
    lag, skew = defaultdict(list), defaultdict(list)
    buffers = defaultdict(bytearray)
    async with websockets.connect('ws://127.0.0.1:8000/ws', max_size=2**24,
                                  compression=None, proxy=None) as ws:
        for ch in json.loads(await ws.recv())['channels']:
            await ws.send(json.dumps(dict(op='sub', ch=ch['ch'])))
        t0 = time.monotonic()+4
        while time.monotonic() < t0+duration:
            msg = await asyncio.wait_for(ws.recv(), timeout=6)
            if not isinstance(msg, bytes):
                continue
            ch, kind = struct.unpack_from('!HB', msg)
            active = time.monotonic() >= t0
            c = counts[ch]
            if kind in (0, 1):
                buf = buffers[ch]
                if not buf and msg[7:11] not in (b'ftyp', b'moof', b'mdat'):
                    continue
                buf.extend(msg[3:])
                n = samples(buf)
                if active:
                    c['video'] += n
            elif active and kind == 2:
                c['video'] += 1
            elif active and kind == 3:
                obj = json.loads(msg[3:])
                if obj['type'] == 'pose':
                    c['pose'] += 1
                if obj['type'] != 'det':
                    continue
                c['det'] += 1
                lag[ch].append(round(time.time()*1000)-obj['ts'])
                hd = obj.get('hd') or obj.get('e2')
                if hd:
                    c['hd'] += 1
                    c[hd.get('reason', 'fixed')] += 1
                    skew[ch].append(hd['ageMs'])
                if 'e2' in obj:
                    c['e2'] += 1
                    c['added'] += obj['e2']['added']
                    c['promoted'] += obj['e2']['promoted']
        dt = time.monotonic()-t0
    total = sum(counts.values(), Counter())
    print(json.dumps(dict(start=start, end=health(), seconds=round(dt, 3),
        rates={k: round(total[k]/dt, 3) for k in ['video','det','pose','e2','hd']},
        total=total, lag=percentiles(sum(lag.values(), [])), age=percentiles(sum(skew.values(), [])),
        channels={ch: dict(c, lag=percentiles(lag[ch]), age=percentiles(skew[ch]))
                  for ch,c in sorted(counts.items())}), indent=2))


if __name__ == '__main__':
    asyncio.run(main())
