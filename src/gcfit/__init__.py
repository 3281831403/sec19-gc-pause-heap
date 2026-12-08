"""堆与暂停配置选型。

按样本量与数据分散度决定分桶粒度，再用一张稠密小表给出配置编号。
观测到的格子用多数投票；没有样本落入的格子用各类质心距离补全，
使整张表在特征空间内处处有依据，而不是复制某个邻近格子。
"""

from __future__ import annotations

import struct

N_ACTIONS = 6
_D = 3
_SIDE_CAP = 5
_SIDE_SMALL = 3
_SMALL_SAMPLES = 24
_SPREAD_LIMIT = 0.45
_MAGIC = b"SC11"
_RANGE = struct.Struct("<" + "d" * (2 * _D))


def _plan(count, spread):
    target = 3 * count
    if target < 8:
        target = 8
    side = int(round(target ** (1.0 / _D)))
    if side < 2:
        side = 2
    if side > _SIDE_CAP:
        side = _SIDE_CAP
    # 样本太少时粗网格更稳：每格样本不足时细网格只会放大噪声。
    if count <= _SMALL_SAMPLES:
        side = min(side, _SIDE_SMALL)
    # 数据集中在特征空间一小块时，细网格的多数格子靠外推填充，
    # 收紧到粗网格让决策更多依赖真实样本。
    if side == _SIDE_CAP and spread < _SPREAD_LIMIT:
        side = _SIDE_SMALL
    return side


def _cell(value, low, high, side):
    if high - low <= 1e-12:
        return 0
    pos = (value - low) / (high - low)
    if pos <= 0.0:
        return 0
    if pos >= 1.0:
        return side - 1
    return int(pos * side)


def _coords(key, side):
    cells = []
    for _ in range(_D):
        cells.append(key % side)
        key //= side
    return tuple(reversed(cells))


def fit(samples):
    rows = []
    for sample in samples:
        rows.append(([float(x) for x in sample["f"]][:_D], int(sample["a"])))
    if rows:
        low = [min(row[0][j] for row in rows) for j in range(_D)]
        high = [max(row[0][j] for row in rows) for j in range(_D)]
        spread = sum(high[j] - low[j] for j in range(_D)) / _D
    else:
        low = [0.0] * _D
        high = [1.0] * _D
        spread = 0.0
    side = _plan(len(rows), spread)
    cells = side ** _D
    tally = {}
    overall = {}
    sums = [[0.0] * _D for _ in range(N_ACTIONS)]
    counts = [0] * N_ACTIONS
    for feats, action in rows:
        key = 0
        norm = []
        for j in range(_D):
            span = high[j] - low[j]
            norm.append(0.5 if span <= 1e-12 else (feats[j] - low[j]) / span)
            key = key * side + _cell(feats[j], low[j], high[j], side)
        bucket = tally.setdefault(key, {})
        bucket[action] = bucket.get(action, 0) + 1
        overall[action] = overall.get(action, 0) + 1
        counts[action] += 1
        for j in range(_D):
            sums[action][j] += norm[j]
    default = 0
    if overall:
        default = min(overall.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    centroids = [
        [sums[a][j] / counts[a] for j in range(_D)] if counts[a] else None
        for a in range(N_ACTIONS)
    ]
    table = [default] * cells
    for key in range(cells):
        if key in tally:
            table[key] = min(
                tally[key].items(), key=lambda kv: (-kv[1], kv[0])
            )[0]
            continue
        center = [(c + 0.5) / side for c in _coords(key, side)]
        best = default
        best_dist = None
        for action in range(N_ACTIONS):
            centroid = centroids[action]
            if centroid is None:
                continue
            dist = sum(
                (center[j] - centroid[j]) ** 2 for j in range(_D)
            )
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best = action
        table[key] = best
    return {"low": low, "high": high, "side": side, "table": table, "default": default}


def score(model, queries):
    low = model["low"]
    high = model["high"]
    side = model["side"]
    table = model["table"]
    out = []
    for query in queries:
        feats = [float(x) for x in query["f"]]
        key = 0
        for j in range(_D):
            key = key * side + _cell(feats[j], low[j], high[j], side)
        out.append(int(table[key]))
    return out


def serialize(model):
    head = _MAGIC + bytes([_D, model["side"]])
    body = _RANGE.pack(*(list(model["low"]) + list(model["high"])))
    return head + body + bytes(model["table"])


def deserialize(data):
    data = bytes(data)
    if len(data) < 6 + 16 * _D or data[:4] != _MAGIC:
        raise ValueError("bad model bytes")
    dims = data[4]
    side = data[5]
    if dims != _D or side < 2:
        raise ValueError("bad layout")
    cells = side ** _D
    start = 6
    end = start + 16 * _D
    if len(data) != end + cells:
        raise ValueError("bad length")
    values = _RANGE.unpack(data[start:end])
    return {
        "low": list(values[:_D]),
        "high": list(values[_D:]),
        "side": side,
        "table": list(data[end:]),
        "default": 0,
    }
