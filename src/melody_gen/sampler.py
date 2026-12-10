"""自己寫的 AMT 取樣迴圈：一次取一個音，並在取樣當下就套用限制。

為什麼不用 `anticipation.sample.generate`：
1. 它沒有 KV cache，每個 token 都要把整段上下文重算一次；整首歌長度在 M1 上會慢到不能用。
2. 它只能在生成完之後再整理（量化、移到調內），整理會把旋律改壞。這裡直接在取樣時
   限制「只能落在 16 分音符格線上」「只能用調內音」「前一個音結束才能開始下一個音」，
   模型會在這些限制裡自己找出合理的寫法。

AMT 的事件格式（arrival-time encoding）：每個音 3 個 token（起音時間、時值、樂器×128+音高），
時間單位是 10 毫秒。訓練資料裡兩個事件相隔超過 1 秒時，會每隔 1 秒插入一個 REST
（見 `anticipation.ops.pad`），這裡照同樣的規則處理，模型才不會看到沒見過的序列。

時間全部用 tick（10 毫秒）表示；呼叫端負責讓上下文的時間從 0 開始、不超過 100 秒
（`MAX_CONTEXT_TICKS`），也不超過模型的 1024 個 token。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

TICKS_PER_SEC = 100
PAD_TICKS = 100  # 訓練資料裡 REST 的間隔：1 秒
CONTEXT_TOKENS = 1024
# 上下文最多放幾個事件（1 個開頭的 AUTOREGRESS token + 每個事件 3 個 token）
MAX_CONTEXT_EVENTS = (CONTEXT_TOKENS - 1) // 3
MAX_CONTEXT_TICKS = 9_500  # 模型的時間詞彙最多 100 秒，保留一點緩衝


@dataclass(frozen=True)
class Event:
    """一個音（或 REST）：起音、時值都以 tick 表示。pitch 為 None 代表 REST。"""

    onset: int
    dur: int
    pitch: int | None


def pad_events(notes: Iterable[Event]) -> list[Event]:
    """依訓練資料的規則插入 REST：相隔超過 1 秒時，每 1 秒插入一個。"""
    out: list[Event] = []
    previous = 0
    for n in sorted(notes, key=lambda e: (e.onset, e.pitch or 0)):
        while n.onset > previous + PAD_TICKS:
            previous += PAD_TICKS
            out.append(Event(previous, 0, None))
        out.append(n)
        previous = n.onset
    return out


@dataclass
class NoteRule:
    """下一個音的限制。

    earliest／latest：起音時間的範圍（tick，含兩端）。
    grid：起音與時值都必須是 grid 的整數倍（16 分音符的 tick 數）。
    pitches：允許的音高。
    durations：允許的時值（tick），必須都是正的。
    """

    earliest: int
    latest: int
    grid: int
    pitches: frozenset[int]
    durations: Sequence[int]


class AmtSampler:
    """包住一個 AMT 模型與它的 KV cache，一次加入或取樣一個事件。"""

    def __init__(self, model, instrument: int = 0, seed: int = 0, top_p: float = 0.95):
        import torch
        from anticipation import vocab

        self._torch = torch
        self._vocab = vocab
        self.model = model
        self.device = model.device
        self.instrument = instrument
        self.top_p = top_p
        self._gen = torch.Generator(device="cpu").manual_seed(seed)
        self.events: list[Event] = []
        self._cache = None
        self._logits = None  # 上一個 token 之後的 logits（下一個 token 的分佈）
        self._n_tokens = 0

    # ------------------------------------------------------------ 餵 token

    def _feed(self, tokens: Sequence[int]) -> None:
        torch = self._torch
        if self._n_tokens + len(tokens) > CONTEXT_TOKENS:
            raise ValueError("上下文超過模型的 1024 個 token")
        ids = torch.tensor([list(tokens)], device=self.device)
        with torch.no_grad():
            out = self.model(input_ids=ids, cache=self._cache, use_cache=True, logits_to_keep=1)
        self._cache = out.cache
        self._logits = out.logits[0, -1].float()
        self._n_tokens += len(tokens)

    def _tokens(self, e: Event) -> list[int]:
        v = self._vocab
        note = v.REST if e.pitch is None else v.NOTE_OFFSET + self.instrument * 128 + e.pitch
        return [v.TIME_OFFSET + e.onset, v.DUR_OFFSET + e.dur, note]

    def start(self, notes: Iterable[Event]) -> None:
        """重新開始：把 notes（從 0 開始的 tick）當成上下文。"""
        from anticipation.vocab import AUTOREGRESS

        events = pad_events(notes)
        if len(events) > MAX_CONTEXT_EVENTS:
            raise ValueError("上下文的音太多，超過模型上限")
        if events and events[-1].onset >= MAX_CONTEXT_TICKS:
            raise ValueError("上下文超過 95 秒")
        self.events = []
        self._cache = None
        self._n_tokens = 0
        tokens = [AUTOREGRESS]
        for e in events:
            tokens += self._tokens(e)
        self.events = events
        self._feed(tokens)

    @property
    def room(self) -> int:
        """上下文還能放幾個事件。"""
        return (CONTEXT_TOKENS - self._n_tokens) // 3

    @property
    def last_onset(self) -> int:
        return self.events[-1].onset if self.events else 0

    @property
    def last_note_end(self) -> int:
        notes = [e for e in self.events if e.pitch is not None]
        return notes[-1].onset + notes[-1].dur if notes else 0

    def force(self, e: Event) -> None:
        """把一個指定的音加進上下文（會自動補 REST）。"""
        while e.onset > self.last_onset + PAD_TICKS:
            self._append(Event(self.last_onset + PAD_TICKS, 0, None))
        self._append(e)

    def _append(self, e: Event) -> None:
        self._feed(self._tokens(e))
        self.events.append(e)

    # ------------------------------------------------------------ 取樣

    def _sample(self, allowed: Sequence[int]) -> int:
        """只在 allowed 這些 token 之間，依模型機率做 nucleus 取樣。"""
        torch = self._torch
        idx = torch.tensor(list(allowed), device=self._logits.device)
        probs = torch.softmax(self._logits[idx], dim=-1).cpu()
        if self.top_p < 1.0:
            sorted_p, order = torch.sort(probs, descending=True)
            keep = torch.cumsum(sorted_p, 0) - sorted_p < self.top_p
            keep[0] = True
            mask = torch.zeros_like(probs, dtype=torch.bool)
            mask[order[keep]] = True
            probs = torch.where(mask, probs, torch.zeros_like(probs))
        choice = int(torch.multinomial(probs / probs.sum(), 1, generator=self._gen))
        return int(allowed[choice])

    def sample_note(
        self,
        rule: NoteRule,
        pitch_rule: Callable[[int, int], frozenset[int] | None] | None = None,
        dur_rule: Callable[[int], Sequence[int]] | None = None,
        onset_rule: Callable[[list[int]], list[int]] | None = None,
    ) -> Event | None:
        """依 rule 取樣下一個音（中間需要的 REST 會自動處理）。

        pitch_rule(onset, dur) 可以依起音位置再縮小允許的音高（例如句尾只能落在穩定音）；
        回傳 None 表示不額外限制。dur_rule(onset) 可以依起音位置決定允許的時值，
        回傳空的時候改用 rule.durations。onset_rule(候選起音) 可以再刪掉一些起音位置
        （刪光時視同沒有限制）。範圍內已經放不下任何音時回傳 None。
        """
        v = self._vocab
        while True:
            if self.room < 2:
                return None
            pad_slot = self.last_onset + PAD_TICKS
            earliest = max(rule.earliest, self.last_note_end)
            lo = -(-earliest // rule.grid) * rule.grid
            hi = min(rule.latest, pad_slot)
            times = list(range(lo, hi + 1, rule.grid))
            if onset_rule is not None and times:
                times = onset_rule(times) or times
            rest_ok = pad_slot <= rule.latest and pad_slot not in times
            if not times and not rest_ok:
                return None
            options = [v.TIME_OFFSET + t for t in times]
            if rest_ok:
                options.append(v.TIME_OFFSET + pad_slot)
            onset = self._sample(options) - v.TIME_OFFSET
            if onset not in times:  # 選了 REST 的位置：照訓練資料放一個 REST，再繼續
                self._feed([v.TIME_OFFSET + onset, v.DUR_OFFSET + 0, v.REST])
                self.events.append(Event(onset, 0, None))
                continue
            self._feed([v.TIME_OFFSET + onset])
            durs = [d for d in (dur_rule(onset) if dur_rule else ()) if d > 0]
            durs = durs or [d for d in rule.durations if d > 0]
            dur = self._sample([v.DUR_OFFSET + d for d in durs]) - v.DUR_OFFSET
            self._feed([v.DUR_OFFSET + dur])
            pitches = rule.pitches
            if pitch_rule is not None:
                narrowed = pitch_rule(onset, dur)
                if narrowed:
                    pitches = narrowed
            base = v.NOTE_OFFSET + self.instrument * 128
            pitch = self._sample([base + p for p in sorted(pitches)]) - base
            self._feed([base + pitch])
            e = Event(onset, dur, pitch)
            self.events.append(e)
            return e

    def resample_pitch(self, onset: int, dur: int, pitches: frozenset[int]) -> int:
        """起音與時值固定（照抄），只讓模型選音高：用來做「節奏不變、改幾個音」的變奏。"""
        v = self._vocab
        while onset > self.last_onset + PAD_TICKS:
            self._append(Event(self.last_onset + PAD_TICKS, 0, None))
        self._feed([v.TIME_OFFSET + onset])
        self._feed([v.DUR_OFFSET + dur])
        base = v.NOTE_OFFSET + self.instrument * 128
        pitch = self._sample([base + p for p in sorted(pitches)]) - base
        self._feed([base + pitch])
        self.events.append(Event(onset, dur, pitch))
        return pitch
