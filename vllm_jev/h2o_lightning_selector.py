"""Query-aware record selection for the H2O-Lightning v1.4.2 prompt.

Adapted from H2O.ai's Apache-2.0 selector_v2.py at
h2oai/h2o-lightning-4b@708e93926a034195d908e033fcb796c55398a6f5.
"""

from __future__ import annotations

import json
import math
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import chain

_WORD = re.compile(r"[^\W_]+")
_CJK = re.compile(
    "[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\u0e00-\u0e7f\uf900-\ufaff]"
)
_EXACT = re.compile(
    r"\b(?:[A-Za-z]{1,6}-?\d[\w-]*|\d{4}-\d{2}-\d{2}|\d+(?:[.,]\d+)*)\b"
)
_NEWLINE = re.compile(r"\n")
_SPLITS = (
    re.compile(r"\n[ \t]*\n"),
    _NEWLINE,
    re.compile(r"""(?<=[.!?。！？])\s+(?=[A-Z0-9"'(\[\u3040-\u9fff])"""),
)
_HEADING = re.compile(
    r"^\s*(#{1,6}\s+\S.*|={2,}.*={2,}|[A-Z][A-Za-z0-9 ,&()/'-]{0,60}:"
    r"|(?:section|part|chapter|article)\s+\S+.*|\d+(?:\.\d+)*[.)]\s+[A-Z].{0,80})\s*$",
    re.I,
)
_STOP = frozenset(
    "a an the of to in on for and or is are be was were by with as at from that "
    "this it its what which should would will can could do does did how why when "
    "who whom whose".split()
)
_GAP = "\n[…]\n"


class EvidenceSelectionUnsupported(ValueError):
    """The query has no matching whole units that fit."""


def render_state(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _terms(text):
    for word in _WORD.findall(text.lower()):
        if not _CJK.search(word):
            if word not in _STOP:
                yield word
            continue
        run = []
        for char in word + " ":
            if _CJK.match(char):
                run.append(char)
            else:
                if len(run) == 1:
                    yield run[0]
                else:
                    yield from (a + b for a, b in zip(run, run[1:]))
                run.clear()
                if char != " ":
                    yield char


@dataclass
class _Unit:
    text: str
    heading: str
    source: str | None = None
    start: int = 0
    end: int = 0
    terms: Counter = field(default_factory=Counter)
    length: int = 0
    cost: int = 0


def _spans(text, start, end, size, estimate, level=0):
    if start == end:
        return
    if estimate(text[start:end]) <= size:
        yield start, end
        return
    if level == len(_SPLITS):
        step = max(64, 3 * size)
        for offset in range(start, end, step):
            yield offset, min(end, offset + step)
        return
    cuts = (m.end() for m in _SPLITS[level].finditer(text, start, end))
    group_start = previous = start
    for cut in chain(cuts, (end,)):
        if cut == previous:
            continue
        if previous > group_start and estimate(text[group_start:cut]) > min(size, 150):
            yield from _spans(text, group_start, previous, size, estimate, level + 1)
            group_start = previous
        previous = cut
    yield from _spans(text, group_start, end, size, estimate, level + 1)


def _units(value, size, estimate, path=""):
    if not isinstance(value, (dict, list)):
        source = render_state(value)
        heading = path
        for start, end in _spans(source, 0, len(source), size, estimate):
            piece = source[start:end]
            if not piece.strip():
                continue
            first = piece.strip().partition("\n")[0]
            if len(first) < 120 and _HEADING.match(first):
                heading = (path + " > " if path else "") + first.strip()
            yield _Unit(piece, heading, source, start, end)
        return
    if isinstance(value, dict):
        children = ((f"{path}.{k}" if path else k, v) for k, v in value.items())
    else:
        children = ((f"{path}[{i}]", v) for i, v in enumerate(value))
    lines = []
    for key, child in children:
        line = f"{key}: {render_state(child)}"
        if estimate(line) <= size:
            if lines and estimate("\n".join([*lines, line])) > size:
                yield _Unit("\n".join(lines), path)
                lines = []
            lines.append(line)
        else:
            if lines:
                yield _Unit("\n".join(lines), path)
                lines = []
            yield from _units(child, size, estimate, key)
    if lines:
        yield _Unit("\n".join(lines), path)


def _scores(units, instructions, criteria):
    query = dict.fromkeys(_terms(instructions), 1.0)
    if isinstance(criteria, dict):
        options = (f"{k} {v}" for k, v in criteria.items())
    else:
        options = map(str, criteria or [])
    for term in _terms(" ".join(options)):
        # Instruction terms retain their full weight when options repeat them.
        query.setdefault(term, 0.5)
    exact = {match.group().lower() for match in _EXACT.finditer(instructions)}
    frequency = Counter(t for unit in units for t in unit.terms)
    count = len(units)
    average = sum(u.length for u in units) / count or 1
    bonus = [2 * sum(t in u.text.lower() for t in exact) for u in units]

    def rank():
        weights = {
            t: w * math.log(1 + (count - frequency[t] + 0.5) / (frequency[t] + 0.5))
            for t, w in query.items()
            if t in frequency
        }
        scores = []
        for index, unit in enumerate(units):
            norm = 1.5 * (0.25 + 0.75 * unit.length / average)
            score = 0.0
            for term, weight in weights.items():
                occurrences = unit.terms.get(term)
                if occurrences:
                    score += weight * occurrences * 2.5 / (occurrences + norm)
            scores.append(score + bonus[index])
        return scores

    first = rank()
    feedback = {}
    for i in sorted(range(count), key=lambda i: (-first[i], i))[:4]:
        if first[i] > 0:
            for term in units[i].terms.keys() - query.keys():
                feedback[term] = math.log(1 + count / (frequency[term] + 0.5))
    for term in sorted(feedback, key=lambda t: (-feedback[t], t))[:30]:
        query[term] = 0.3
    return rank()


def _runs(indices):
    runs = []
    for i in sorted(indices):
        if runs and runs[-1][1] == i - 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return runs


def _line_parents(units):
    newlines = {}
    for index, unit in enumerate(units):
        if unit.source is not None:
            source_id = id(unit.source)
            if source_id not in newlines:
                newlines[source_id] = [
                    m.start() for m in _NEWLINE.finditer(unit.source)
                ]
            offsets = newlines[source_id]
            line = bisect_left(offsets, unit.start)
            # A trailing newline belongs to the line it terminates.
            if line == len(offsets) or unit.end <= offsets[line] + 1:
                yield (source_id, line)
                continue
        # Structured units and spans across lines are packed individually.
        yield (index,)


def _assemble(units, indices):
    runs = []
    for start, end in _runs(indices):
        pieces = []
        previous = None
        heading = None
        first = units[start].start
        for unit in units[start : end + 1]:
            if (
                unit.heading
                and unit.heading != heading
                and not (unit.text.lstrip().startswith(unit.heading))
            ):
                pieces.append(unit.heading)
                heading = unit.heading
                previous = None
            if unit.source is None:
                pieces.append(unit.text)
            elif (
                previous
                and previous.source is unit.source
                and previous.end == unit.start
            ):
                pieces[-1] = unit.source[first : unit.end].strip("\n")
            else:
                first = unit.start
                pieces.append(unit.text.strip("\n"))
            previous = unit
        runs.append("\n".join(pieces))
    return _GAP.join(runs)


def select_state(state, instructions, criteria, budget, encode):
    """Pack relevance-ranked evidence in source order, within a token budget."""
    full = render_state(state)
    if len(encode(full)) <= budget:
        return full
    sample = full[:16000]
    ratio = len(encode(sample)) / max(1, len(sample.encode()))

    def estimate(text):
        return int(len(text.encode()) * ratio * 1.05) + 1

    size = max(48, min(400, budget // 6))
    units = list(_units(state, size, estimate))
    if len(units) <= 2:
        raise EvidenceSelectionUnsupported("too few whole units to select")
    lines = defaultdict(set)
    parents = list(_line_parents(units))
    for index, unit in enumerate(units):
        unit.terms = Counter(_terms(unit.text))
        unit.length = sum(unit.terms.values())
        unit.cost = estimate(unit.text) + 1
        lines[parents[index]].add(index)

    scores = _scores(units, instructions, criteria)
    ranked = sorted(
        (i for i, s in enumerate(scores) if s > 0),
        key=lambda i: (-scores[i], i),
    )
    if not ranked:
        raise EvidenceSelectionUnsupported("no query-relevant evidence")

    def cost(indices):
        runs = _runs(indices)
        total = (estimate(_GAP) + 2) * (len(runs) - 1)
        for start, end in runs:
            total += sum(u.cost for u in units[start : end + 1])
            first = units[start]
            if first.heading and not first.text.startswith(first.heading):
                total += estimate(first.heading) + 1
        return total

    last = len(units) - 1
    keep = {0, last}
    if cost(keep) > budget:
        keep = {last}
    if cost(keep) > budget:
        raise EvidenceSelectionUnsupported("boundary exceeds evidence budget")
    minimum = min(u.cost for u in units)

    def fill(limit):
        used = cost(keep)
        # Price a whole line before copying its units into a candidate set.
        remaining = Counter()
        for i, unit in enumerate(units):
            if i not in keep:
                remaining[parents[i]] += unit.cost
        for i in ranked:
            if limit - used < minimum:
                break
            if i in keep:
                continue
            parent = parents[i]
            candidates = ((lines[parent], remaining[parent]), ({i}, units[i].cost))
            for group, tokens in candidates:
                if len(group) > 1 and tokens > max(size, budget // 3):
                    continue
                if used + tokens <= limit and cost(keep | group) <= limit:
                    keep.update(group)
                    remaining[parent] -= tokens
                    used = cost(keep)
                    break

    fill(int(0.75 * budget))
    for i in [i for i in ranked if i in keep]:
        adjacent = (j for j in (i - 1, i + 1) if 0 <= j <= last)
        for j in sorted(adjacent, key=lambda j: -scores[j]):
            if j not in keep and cost(keep | {j}) <= budget:
                keep.add(j)
    runs = _runs(keep)
    for (_, end), (start, _) in zip(runs, runs[1:]):
        gap = set(range(end + 1, start))
        short_gap = len(gap) == 1 or sum(units[j].cost for j in gap) <= 40
        if short_gap and cost(keep | gap) <= budget:
            keep.update(gap)
    fill(budget)
    result = _assemble(units, keep)
    while len(encode(result)) > budget:
        removable = keep - {0, last}
        if not removable:
            raise EvidenceSelectionUnsupported("whole units exceed the token budget")
        keep.remove(min(removable, key=lambda i: (scores[i], -i)))
        result = _assemble(units, keep)
    return result
