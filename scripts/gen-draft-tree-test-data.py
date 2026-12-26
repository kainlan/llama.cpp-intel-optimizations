#!/usr/bin/env python3
"""Write the reference table of test-draft-tree.

    python3 scripts/gen-draft-tree-test-data.py DUMP > tests/test-draft-tree-data.h

DUMP is a file written by --spec-draft-dump with the draft-dflash2 drafter. The rounds are cut to a few candidates per
position, and their trees come from the code below, not from common/draft-tree.cpp: it is the offline replay that judged
the candidate tree before it was built, so that the test compares two implementations.
"""

import hashlib
import heapq
import math
import sys

K_CUT = 4                  # candidates kept per position
N_POS = 7                  # drafted positions of the rounds used
N_NODE = 15                # nodes per tree
N_ROUND = 3
TEMPS = (1.0, 1.4, 2.0)


def load(path):
    """K and the rounds; the scores of a position stay as the text of the dump."""
    k, rounds = 0, []
    with open(path) as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            if t[0] == 'K':
                k = int(t[1])
            elif t[0] == 'R':
                rounds.append({'n_accepted': int(t[5]), 'next': int(t[6]), 'D': []})
            elif t[0] == 'D':
                rounds[-1]['D'].append((int(t[2]), [int(x) for x in t[3:3 + k]], t[3 + k:3 + k + k * k]))
    return k, rounds


def truth(rounds):
    """The tokens the target produced over all rounds, and where each round starts in them."""
    tokens, starts = [], []
    for r in rounds:
        starts.append(len(tokens))
        tokens += [ids[picked] for picked, ids, _ in r['D'][:r['n_accepted']]] + [r['next']]
    return tokens, starts


def cut(k, r):
    """The round with K_CUT candidates per position: the best by score, the drafted one among them."""
    positions, rows_kept = [], None
    for picked, ids, scores in r['D']:
        # at the first position all rows are alike; later, the rows are those of the candidates kept before
        rows = range(k) if rows_kept is None else rows_kept
        best = sorted(range(k), key=lambda c: -max(float(scores[p * k + c]) for p in rows))
        keep = best[:K_CUT]
        if picked not in keep:
            keep[-1] = picked
        keep.sort()
        rows = range(K_CUT) if rows_kept is None else rows_kept
        positions.append((keep.index(picked), [ids[c] for c in keep], [scores[p * k + c] for p in rows for c in keep]))
        rows_kept = keep
    return positions


def softmax(row, temp):
    v = [float(x) / temp for x in row]
    m = max(v)
    e = [math.exp(x - m) for x in v]
    z = sum(e)
    return [x / z for x in e]


def tree(positions, temp):
    """Best first by the product of the probabilities: (parent, depth from 0, candidate) in the order taken."""
    probs = [[softmax(sc[p * K_CUT:(p + 1) * K_CUT], temp) for p in range(K_CUT)] for _, _, sc in positions]
    heap, nodes = [], []

    def push(parent, depth, pred, rank, order, base):
        row = probs[depth][pred]
        heapq.heappush(heap, (-base * row[order[rank]], depth, parent, pred, rank, order, base))

    def expand(parent, depth, pred, base):
        if depth < len(probs):
            row = probs[depth][pred]
            push(parent, depth, pred, 0, tuple(sorted(range(K_CUT), key=lambda c: -row[c])), base)

    expand(-1, 0, 0, 1.0)
    while heap and len(nodes) < N_NODE:
        score, depth, parent, pred, rank, order, base = heapq.heappop(heap)
        nodes.append((parent, depth, order[rank]))
        if rank + 1 < K_CUT:
            push(parent, depth, pred, rank + 1, order, base)
        expand(len(nodes) - 1, depth + 1, order[rank], -score)
    return nodes


def accepted(positions, nodes, tokens):
    """How many nodes the walk accepts when the target produces `tokens`."""
    index = {(parent, c): i for i, (parent, _, c) in enumerate(nodes)}
    parent, n = -1, 0
    for (_, ids, _), token in zip(positions, tokens):
        if token not in ids or (parent, ids.index(token)) not in index:
            break
        parent = index[(parent, ids.index(token))]
        n += 1
    return n


def breadth_first(nodes):
    """(candidate, parent, depth from 1) in the order of common_draft_tree."""
    order, out = [-1], []
    head = 0
    while head < len(order):
        for i, (parent, _, c) in enumerate(nodes):
            if parent == order[head]:
                out.append((c, head - 1, 1 if head == 0 else out[head - 1][2] + 1))
                order.append(i)
        head += 1
    return out


def literal(x):
    return x + ('.f' if '.' not in x and 'e' not in x else 'f')


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = sys.argv[1]
    with open(path, 'rb') as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    k, rounds = load(path)
    tokens, starts = truth(rounds)

    picked = []
    for i, (r, b) in enumerate(zip(rounds, starts)):
        if len(r['D']) != N_POS or b + N_POS + 1 > len(tokens):
            continue
        positions = cut(k, r)
        # rounds where the tree gets further than the chain did
        if accepted(positions, tree(positions, 1.4), tokens[b:]) >= r['n_accepted'] + 2:
            picked.append((i, tokens[b:b + N_POS + 1], positions))
            if len(picked) == N_ROUND:
                break

    print('// Reference for test-draft-tree.cpp: rounds of a DFlash-2 candidate dump cut to %d candidates per position, with'
          % K_CUT)
    print('// the trees of %d nodes that an implementation of its own picks for them and how many nodes the walk accepts'
          % N_NODE)
    print('// given the tokens the target really produced.')
    print('//')
    print('// Generated by scripts/gen-draft-tree-test-data.py, not edited by hand. The committed table is made from the dump')
    print('// of a code prompt, Muse Glimmer 1.5 30B Q8_0 with its DFlash-2 drafter Q4_0 at c104426276 (greedy, n-max %d);'
          % N_POS)
    print('// the dump is not committed. This one: %d rounds, md5 %s.' % (len(rounds), md5))
    print()
    print('#pragma once')
    print()
    print('#include "draft-tree.h"')
    print()
    print('static const size_t REF_K      = %d;' % K_CUT)
    print('static const size_t REF_N_POS  = %d;' % N_POS)
    print('static const size_t REF_N_NODE = %d;' % N_NODE)
    print()
    print('struct ref_tree {')
    print('    float                  temp;')
    print('    size_t                 n_accepted;')
    print('    common_draft_tree_node nodes[REF_N_NODE];  // token, parent, depth, candidate')
    print('};')
    print()
    print('struct ref_round {')
    print('    float       rows[REF_N_POS][REF_K + REF_K * REF_K];')
    print('    llama_token truth[REF_N_POS + 1];')
    print('    ref_tree    trees[%d];' % len(TEMPS))
    print('};')
    print()
    print('// clang-format off')
    print('static const ref_round REF_ROUNDS[] = {')
    for i, round_truth, positions in picked:
        print('    { // round %d of the dump' % i)
        print('        {')
        for _, ids, scores in positions:
            print('            { %s,' % ', '.join('%d.f' % x for x in ids))
            for p in range(K_CUT):
                row = ', '.join(literal(x) for x in scores[p * K_CUT:(p + 1) * K_CUT])
                print('              %s%s' % (row, ' },' if p == K_CUT - 1 else ','))
        print('        },')
        print('        { %s },' % ', '.join(map(str, round_truth)))
        print('        {')
        for temp in TEMPS:
            nodes = tree(positions, temp)
            assert len(nodes) == N_NODE
            print('            { %.1ff, %d, {' % (temp, accepted(positions, nodes, round_truth)))
            cells = ['{%d, %d, %d, %d}' % (positions[d - 1][1][c], parent, d, c)
                     for c, parent, d in breadth_first(nodes)]
            for j in range(0, N_NODE, 5):
                print('                %s,' % ', '.join(cells[j:j + 5]))
            print('            } },')
        print('        },')
        print('    },')
    print('};')
    print('// clang-format on')


if __name__ == '__main__':
    main()
