"""A dynamic written in most of an ensemble's parts and not in the others.

Scores of ensemble music often mark a dynamic only in some parts: Bach marks piano in the parts that accompany and
leaves the bass unmarked, and the part carrying the line keeps its forte. Played as written part by part, the
unmarked bass stays loud under an accompaniment gone quiet, and parts marked piano early never hear of the forte the
others return to. So: where at least a third of the parts that are playing take the same dynamic at the same moment, a part without a mark there takes it too, unless it is carrying a line of its
own (it has clearly more notes over the next two bars than the marked parts have), or has a mark of its own there.

And a movement that opens unmarked and whose first marks are quiet ones opens at the loud dynamic its parts then
return to (a tutti's forte goes without saying; the first piano is the news).
"""
from statistics import median

WITHIN_Q = 1.0        # quarters: marks this close are one moment
SHARE = 1 / 3         # of the parts playing, how many must carry the mark
OWN_LINE = 1.5        # times the marked parts' notes: a part with more is carrying its own line


def follow(marks: dict, onsets: dict, bar_q: float = 4.0) -> dict:
    """{part: [[quarter, dynamic], ...]} to add. `marks`: each part's written dynamics ([[quarter, value], ...]);
    `onsets`: each part's note starts in quarters."""
    every = sorted((q, v, name) for name, rows in marks.items() if name in onsets for q, v in rows)
    added = {name: [] for name in onsets}
    done = set()
    for i, (q, v, name) in enumerate(every):
        if i in done:
            continue
        same = [j for j in range(i, len(every)) if every[j][0] - q <= WITHIN_Q and every[j][1] == v]
        done.update(same)
        marked = {every[j][2] for j in same}
        count = {n: sum(q - 1e-6 <= o < q + 2 * bar_q for o in rows) for n, rows in onsets.items()}
        playing = {n for n, c in count.items() if c}
        if not marked & playing or len(marked & playing) < SHARE * len(playing) - 1e-9:
            continue
        usual = median(count[n] for n in marked & playing)
        for n in sorted(playing - marked):
            if any(abs(o - q) <= WITHIN_Q for o, _ in marks.get(n, [])):
                continue                               # it has a mark of its own here
            if count[n] > OWN_LINE * usual:
                continue                               # it carries a line of its own
            added[n].append([q, v])
    return {n: rows for n, rows in added.items() if rows}


CARRIES = 0.75        # of the busiest part's notes in a bar: a part with fewer is accompanying there


def under(onsets: dict, bar_q: float = 4.0, end_q: float | None = None) -> dict:
    """{part: [[from quarter, to quarter], ...]}: where each part accompanies. In an ensemble of equals the line
    passes from part to part, and whoever does not have it plays under whoever does. Bar by bar, the parts with the
    most notes carry the line (a running line against repeated chords or held notes); a part with clearly fewer
    (under CARRIES of the busiest) accompanies for that bar. Bars where every part is as busy as the others (a
    tutti) have no accompaniment. Bars next to each other are joined."""
    end_q = max((max(v) for v in onsets.values() if v), default=0.0) + bar_q if end_q is None else end_q
    out = {name: [] for name in onsets}
    bar = 0.0
    while bar < end_q:
        count = {name: sum(bar - 1e-6 <= o < bar + bar_q - 1e-6 for o in rows) for name, rows in onsets.items()}
        most = max(count.values(), default=0)
        for name, c in count.items():
            if 0 < c < CARRIES * most:
                if out[name] and abs(out[name][-1][1] - bar) < 1e-6:
                    out[name][-1][1] = bar + bar_q
                else:
                    out[name].append([bar, bar + bar_q])
        bar += bar_q
    return {name: spans for name, spans in out.items() if spans}


QUIET = ('ppp', 'pp', 'p', 'mp')


def opening(marks: dict):
    """The dynamic an unmarked opening is played at, or None for the usual: the loud dynamic most parts first return
    to, when most parts' first mark is a quiet one that comes after the start."""
    firsts = [rows[0] for rows in marks.values() if rows]
    if not firsts or sum(q > 1e-6 and v in QUIET for q, v in firsts) <= len(firsts) / 2:
        return None
    back = [next((v for _, v in rows[1:] if v not in QUIET), None) for rows in marks.values() if rows and rows[0][1] in QUIET]
    back = [v for v in back if v]
    return max(set(back), key=back.count) if back else None
