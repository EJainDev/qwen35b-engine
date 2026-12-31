"""Executable adapter contract. No listener, external packages or weights."""
from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass(frozen=True)
class Config:
    revision: str  # include weights, tokenizer, template, quant and backend state ABI
    positions: int
    vocab: int
    eos: frozenset[int]


class Adapter(Protocol):
    config: Config

    def encode(self, messages: list[tuple[str, str]]) -> tuple[int, ...]: ...
    def open(self, slot: int, prefix: tuple[int, ...], suffix: tuple[int, ...]) -> None: ...
    def step(self, slot: int) -> int: ...
    def close(self, slot: int, keep_prompt: bool) -> None: ...


class Scheduler:
    """Serial reference. A real scheduler must atomically lease each slot."""
    def __init__(self, adapter: Adapter, slots: int):
        if slots < 1:
            raise ValueError("invalid capacity")
        self.model = adapter
        self.cache = [None] * slots
        self.busy = set()

    def run(self, slot: int, scope: str, messages, limit: int, send: Callable[[int], None],
            cancelled=lambda: False, cache=True):
        if not 0 <= slot < len(self.cache) or not scope:
            raise ValueError("invalid route")
        if slot in self.busy:
            raise BlockingIOError("busy")
        config = self.model.config
        ids = self.model.encode(messages)
        if not ids or limit < 1 or len(ids)+limit > config.positions:
            raise ValueError("context")
        if any(not 0 <= token < config.vocab for token in ids):
            raise ValueError("bad prompt ID")
        self.busy.add(slot)
        old = self.cache[slot]
        self.cache[slot] = None
        prefix = ()
        if cache and old and old[:2] == (scope, config.revision) and ids[:len(old[2])] == old[2]:
            prefix = old[2]
        keep = False
        try:
            if cancelled():
                return "cancelled"
            self.model.open(slot, prefix, ids[len(prefix):])
            for _ in range(limit):
                if cancelled():
                    return "cancelled"
                token = self.model.step(slot)
                if not 0 <= token < config.vocab:
                    raise RuntimeError("bad generated ID")
                if token in config.eos:
                    keep = cache
                    return "stop"
                send(token)
            keep = cache
            return "length"
        finally:
            try:
                self.model.close(slot, keep)  # must tolerate partial open
                if keep:
                    self.cache[slot] = (scope, config.revision, ids)
            finally:
                self.busy.remove(slot)


class Fake:
    config = Config("toy-v1", 8, 257, frozenset({256}))

    def __init__(self):
        self.saved = {}
        self.active = {}

    def encode(self, messages):
        return tuple("".join(role+"="+text for role, text in messages).encode())

    def open(self, slot, prefix, suffix):
        if prefix and self.saved.get(slot) != prefix:
            raise RuntimeError("wrong checkpoint")
        self.reused = len(prefix)
        self.active[slot] = (prefix+suffix, iter((65, 256)))

    def step(self, slot):
        return next(self.active[slot][1])

    def close(self, slot, keep_prompt):
        state = self.active.pop(slot, None)
        if keep_prompt:
            self.saved[slot] = state[0]
        else:
            self.saved.pop(slot, None)


if __name__ == "__main__":
    model = Fake()
    server = Scheduler(model, 2)
    output = []
    def request(scope="a", limit=2, **opts):
        return server.run(0, scope, [("u","test")], limit, output.append, **opts)

    assert request() == "stop" and output == [65]
    assert request(limit=1) == "length" and model.reused == 6
    assert request("b") == "stop" and model.reused == 0
    assert request("b", cache=False) == "stop" and not model.saved
    assert request(cancelled=lambda: True) == "cancelled" and not server.busy
    try:
        request(limit=3)
    except ValueError:
        pass
    else:
        raise AssertionError("overflow accepted")
    def disconnect(token):
        raise BrokenPipeError
    try:
        server.run(1, "a", [("u","x")], 2, disconnect)
    except BrokenPipeError:
        pass
    else:
        raise AssertionError("lost write error")
    assert not server.busy and not model.active and not model.saved
    print("mock passed: boundary, EOS, length, scope, bypass, cancel, disconnect")
