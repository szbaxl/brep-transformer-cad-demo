"""Candidate instances from predicted classes, topology and cylindrical geometry."""

import numpy as np


def candidate_instances(x, adj, probabilities):
    labels = probabilities.argmax(-1)
    family = labels // 2
    remaining = set(range(len(x)))
    groups = []
    # Cylinder walls anchor distinct profiles even when their operation class agrees.
    for i in np.flatnonzero(x[:, 1] > 0.5):
        if i not in remaining:
            continue
        group = {int(i)}
        lo, hi = x[i, 24:27], x[i, 27:30]
        for j in np.flatnonzero(adj[i]):
            if j == i or j not in remaining or family[j] != family[i] or x[j, 0] < 0.5:
                continue
            if np.all(x[j, 24:26] >= lo[:2] - 1e-4) and np.all(
                x[j, 27:29] <= hi[:2] + 1e-4
            ):
                group.add(int(j))
        remaining -= group
        groups.append(sorted(group))
    while remaining:
        seed = min(remaining)
        group = {seed}
        frontier = [seed]
        remaining.remove(seed)
        while frontier:
            i = frontier.pop()
            for j in np.flatnonzero(adj[i]):
                if j in remaining and family[j] == family[seed]:
                    remaining.remove(j)
                    group.add(int(j))
                    frontier.append(int(j))
        groups.append(sorted(group))
    relation = np.eye(len(groups), dtype=np.float32)
    for i, a in enumerate(groups):
        for j, b in enumerate(groups):
            if i != j:
                relation[i, j] = float(np.any(adj[np.ix_(a, b)]))
    return groups, relation
