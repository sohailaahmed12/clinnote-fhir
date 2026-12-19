"""Prompt templates. Owner: Sohaila."""

SYSTEM = (
    "You extract structured data from clinical notes. "
    "Only use information stated in the note. Never guess. "
    "Return JSON that matches the schema."
)


def build_prompt(note: str) -> str:
    # TODO[Sohaila]: write the final prompt (keep the fixed instructions FIRST and the note LAST,
    #   so Yomna's prefix caching can reuse the shared part across notes)
    # TODO[Sohaila]: add 1-2 few-shot examples if accuracy is low
    return f"{SYSTEM}\n\nNOTE:\n{note}"
