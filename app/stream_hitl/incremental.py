"""Parse partial JSON while it streams. Owner: Alyaa."""


class IncrementalFieldParser:
    """Feed text chunks in, get completed items out.

    Because the output always matches the schema, we know the shape ahead of time.
    """

    def __init__(self):
        self.buffer = ""

    def feed(self, chunk: str) -> list[dict]:
        """Return newly completed items as [{"kind": "medications", "item": {...}}, ...]."""
        # TODO[Alyaa]: simplest approach: track which top-level array we are in and count { } depth
        #   (ignore braces inside strings); when depth returns to 0 an item is complete -> json.loads it
        # TODO[Alyaa]: alternative: use a library for partial JSON (e.g. partial-json-parser) and compare
        raise NotImplementedError
