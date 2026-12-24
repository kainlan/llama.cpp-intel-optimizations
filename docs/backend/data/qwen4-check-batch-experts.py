#!/usr/bin/env python3
"""Distinct experts a check batch of 1 to 4 consecutive tokens touches (llama.cpp-1cvc).

Reads the archived fayu/probe prompt-routes.bin: 1,766 positions x 40 layers x 8 expert ids.  Layer 39 was
captured for the last position only, so it is left out.  Host means the default placement's host experts:
layer 25 from id 204, and layers 26 up.  These are prompt positions of one code text, not generated tokens.
"""
import hashlib
import struct
import sys

SHA256 = '89c153b80d986b2c9269de10a4a5a74ff2313d430bc00f3bd2787283ce81493a'
N_LAYER, N_TOKEN = 40, 1766


def distinct(routes, layers, n, first_host_id):
    """Mean number of distinct (layer, expert) pairs over every window of n consecutive positions."""
    total = 0
    windows = len(routes) - n + 1
    for t in range(windows):
        for layer in layers:
            total += len({e for row in routes[t:t + n] for e in row[layer] if e >= first_host_id.get(layer, 0)})
    return total / windows


def main(path):
    data = open(path, 'rb').read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit('expected the archived fayu/probe prompt-routes.bin')
    rows = list(struct.iter_unpack('<8i', data))
    routes = [rows[t * N_LAYER:(t + 1) * N_LAYER] for t in range(N_TOKEN)]
    groups = [('all layers 0-38', range(39), {}), ('host experts', range(25, 39), {25: 204})]
    for name, layers, first in groups:
        base = distinct(routes, layers, 1, first)
        for n in range(1, 5):
            d = distinct(routes, layers, n, first)
            print(f'{name}: {n} tokens: {d:.1f} distinct, {d / base:.2f}x one token')


if __name__ == '__main__':
    main(sys.argv[1])
