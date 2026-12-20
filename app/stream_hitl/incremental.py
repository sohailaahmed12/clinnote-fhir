"""Parse partial JSON while it streams. Owner: Alyaa.

The model writes ONE JSON document, a few characters at a time:

    {"conditions": [ {item}, {item} ], "medications": [ {item} ], "allergies": [ ... ]}

Because the shape is known (a schema forces it) we do not need a general partial-JSON library. We walk
the text character by character with a tiny state machine and keep only:
  * a stack of the open containers  ({ and [ ),  to know how deep we are
  * whether we are inside a "string" (braces inside strings, like in a source_span, must be ignored)
  * the name of the top-level key we are in ("conditions", "medications", "allergies")
  * the text of the item being read

An item is an object that opens at depth 3 (root { -> array [ -> item {). When it closes we json.loads it
and hand it out. State survives between feed() calls, so chunk boundaries can fall anywhere:
inside a word, inside an escape sequence like \\" or between two items.
"""
import json


class IncrementalFieldParser:
    """Feed text chunks in, get completed items out (each item exactly once, in order)."""

    def __init__(self):
        self.buffer = ""            # everything received so far (handy for debugging and tests)
        self._stack: list[str] = []  # open containers, e.g. ["{", "[", "{"] while inside an item
        self._in_str = False
        self._escape = False
        self._expect_key = False     # at root level: the next string is a key name
        self._reading_key = False
        self._key_chars: list[str] = []
        self._key: str | None = None  # current top-level key = the "kind" of the items we are reading
        self._item: list[str] | None = None  # characters of the item in progress

    def feed(self, chunk: str) -> list[dict]:
        """Return newly completed items as [{"kind": "medications", "item": {...}}, ...]."""
        self.buffer += chunk
        done: list[dict] = []
        for ch in chunk:
            if self._in_str:
                self._on_string_char(ch)
                continue
            if self._item is not None:
                self._item.append(ch)

            if ch == '"':
                if not self._stack:
                    continue                     # a quote in text before/after the JSON (e.g. a markdown fence)
                self._in_str = True
                if len(self._stack) == 1 and self._expect_key:
                    self._reading_key, self._key_chars = True, []
            elif ch in "{[":
                self._stack.append(ch)
                if ch == "{" and len(self._stack) == 1:
                    self._expect_key = True
                elif self._stack == ["{", "[", "{"]:
                    self._item = ["{"]           # an item starts here
            elif ch in "}]":
                if not self._stack:
                    continue
                self._stack.pop()
                if self._item is not None and self._stack == ["{", "["]:
                    done.append(self._finish_item())
            elif ch == "," and len(self._stack) == 1:
                self._expect_key = True
        return done

    # ------------------------------------------------------------------
    def _on_string_char(self, ch: str) -> None:
        if self._item is not None:
            self._item.append(ch)
        if self._escape:
            self._escape = False
        elif ch == "\\":
            self._escape = True
        elif ch == '"':
            self._in_str = False
            if self._reading_key:
                self._key = "".join(self._key_chars)
                self._reading_key = False
                self._expect_key = False
        elif self._reading_key:
            self._key_chars.append(ch)

    def _finish_item(self) -> dict:
        text, self._item = "".join(self._item), None
        try:
            item = json.loads(text)
        except json.JSONDecodeError as e:
            # Never drop an item silently: a lost allergy is dangerous. Fail loudly instead.
            raise ValueError(f"model produced a broken {self._key} item ({e.msg}): {text[:80]!r}") from e
        return {"kind": self._key, "item": item}
