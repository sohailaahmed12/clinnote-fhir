# Owner: Alyaa
import pytest


def test_incremental_parser():
    pytest.skip("TODO[Alyaa]: feed the canned JSON in 5-char chunks, expect 3 items, each emitted exactly once")

# TODO[Alyaa]: low-confidence medication triggers review_required
# TODO[Alyaa]: approve -> stream continues; reject -> item dropped; timeout -> safe default
