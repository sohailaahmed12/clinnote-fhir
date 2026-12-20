# Alyaa notes: Streaming Responses & Human-in-the-Loop (HITL) Interruption

Plain-English notes for presenting. Code: `app/stream_hitl/` (parser, rules, sessions), wired by `app/pipeline.py`,
shown by `ui/index.html`. Tests: `tests/test_stream_hitl.py`.

---------------------------------------------------------------------------------------------------

## 1. Why stream?

A 7B model writes about 20-60 tokens per second on a small GPU, and a full answer is a few hundred tokens: a
few seconds of silence. Without streaming the clinician stares at a spinner until the LAST token. With
streaming the first field (the diagnosis) appears as soon as it is written, and the clinician can already start
reading or reviewing while the model writes the medications.

```
 no streaming:   [ ............ model writes everything ............ ] -> screen shows all at once
 streaming:      [ cond ][ meds .......... ][ allergies ....... ]
                    |         |                  |
                    v         v                  v
                 card 1     card 2             card 3      (each appears the moment it is complete)
```
`benchmarks/measure_stream.py` measures exactly this: time to the first field vs time to the whole answer.
(Numbers must come from the real engine: the mock only checks the script.)

## 2. How can we show a field before the JSON is finished?

Half-written JSON cannot be parsed: `{"conditions": [{"code": {"sys` is not valid. Normally you would wait.
We can do better because **the output always has the same shape** (the schema forces it, Sohaila's part):

```
 { "conditions": [ {item1}, {item2} ], "medications": [ {item1} ], "allergies": [ {item1} ] }
   ^root  ^key      ^each item is an object at depth 3
```
`IncrementalFieldParser` reads the text one character at a time and remembers four things:

| It remembers | Why |
|---|---|
| a stack of open `{` and `[` | when the stack is `{ [ {` we are inside an item; when it drops back to `{ [` the item just closed |
| "am I inside a string?" and "was the last character a backslash?" | a `}` inside a source_span like `dose "5 mg" }` must NOT end the item |
| the current top-level key | tells us the kind: conditions, medications or allergies |
| the characters of the current item | when it closes we `json.loads` that small piece and hand it out |

Why this is robust: the state is kept between calls, so a chunk may end anywhere (inside a word, between
the backslash and the quote of an escape, between two items). The tests feed every document in chunks of
1, 2, 3, 7, 13 and 1000 characters, with and without indentation, and require identical output.
It never gives the same item twice, and it **fails loudly** if an item is broken: silently losing an allergy would
be worse than showing an error.

Why not a "partial JSON" library? It would also work, but it guesses values that are not finished yet (half a dose
like `"5"` of `"500 mg"`). We want only COMPLETE items, which the stack approach gives exactly.

## 3. Why pause on risky fields, and why these rules?

The model does the bulk work, the human checks only where a mistake can hurt. `risk_rules.py`:

| Rule | Items | Reason in plain English |
|---|---|---|
| Low confidence (< `CONFIDENCE_THRESHOLD`, default 0.85) | any | The model says "I am not sure". A person decides. A missing or unreadable confidence counts as 0, so it is reviewed. |
| Medication dose and frequency | **every medication** | Wrong doses are the classic dangerous error, and language models are weakest on exact numbers and units. A confident model can still be confidently wrong, so confidence alone is not enough. |
| Allergies | **every allergy** | A missed or wrong allergy can cause an anaphylactic reaction. The cost of a click is tiny compared to the cost of a miss. |
| Everything else (confident conditions) | conditions | Auto-accepted. This is where the clinician's time is saved. |

Confidence is the model's own estimate, not a measured probability, so it is a weak signal. That is another reason the
medication and allergy rules do not depend on it. The 0.85 threshold is a starting guess to tune with data.

## 4. How pause, resume, timeout and cancel work

```
 pipeline (server)                                   clinician (browser)
 ------------------                                  -------------------
 parser gives a risky item
 -> event review_required  ------------------------> shows the card with the reason
 await wait_for_decision()   (stops reading chunks)   Approve / Edit / Reject
                            <----------------------- POST /review/{session_id}  -> set_decision()
 wake up, read answer, CLEAR the event
 approve -> keep, edit -> patch then keep, reject -> drop
 continue with the next chunk
```
* **One session, many reviews.** A note can have several risky items, so after every answer the event and decision
  are cleared. Otherwise the first "approve" would silently answer the second question too. (Tested.)
* **Answer arrives early.** If the click arrives before the server starts waiting, it is not lost: the event stays set.
* **Timeout (300 s).** Nobody answered, so the item is **rejected**, never kept. An unchecked dose must not slip
  into a medical record just because the clinician went to lunch.
* **Anything we do not understand = reject.** Unknown action, empty answer, wrong type.
* **Cancel / closed tab.** The pipeline notices the stream was closed, calls `engine.cancel(session_id)` and closes the
  session. Any task still waiting is woken up, so nothing hangs. (Tested with a spy engine.)
* **Be accurate when presenting:** "pause" means the server stops READING the stream. The GPU keeps generating the short
  answer into a buffer. Only `cancel` really stops the GPU work (Yomna's `abort`).

## 5. Edit: patch or regenerate? (decision, for the report)

We **patch**: the clinician's value is merged into the item (`{**item, **edited_value}` in `pipeline._apply_decision`)
and the stream carries on.

| | Patch (chosen) | Regenerate with the correction in the prompt |
|---|---|---|
| Speed | instant | another full model run (seconds, GPU time) |
| Is the clinician's value kept exactly? | yes, by construction | no: the model may "improve" or ignore it |
| Other items | untouched, already reviewed ones stay reviewed | may change, so earlier approvals would be invalid |
| Cost of a mistake | none | new risk of new errors |

The clinician is the authority, so their typed value should go in verbatim. Sohaila's validator still runs on the final
result (code allowed, source text really in the note), so an edit cannot break the record's shape.

## 6. Tests (what they prove)

* Parser: every chunk size and layout, braces/quotes/escapes in strings, Unicode, fenced text around JSON, no early emission, loud failure.
* Rules: each rule, both reasons together, threshold read from config, bad confidence.
* Sessions: early answer, pause, timeout, no leaking between reviews, garbage input, close, wake on close.
* Pipeline: only medications and allergies pause, nothing after a review is shown early, approve/reject/edit end in the right bundle, timeout drops the item, closing cancels the engine.
* **Real SSE:** a test starts the server on a port, reads `/extract/stream` like the browser, answers `/review/{id}` and checks the events.

## 7. Questions you may get

* *Why not review everything?* Then it is no faster than typing. We review where the risk is.
* *Why not review nothing?* A wrong dose or missed allergy can harm a patient.
* *What if the model output is broken?* Constrained decoding makes the shape valid. If an item is still unreadable the stream stops with an error instead of dropping it silently.
* *What happens if the clinician never answers?* The item is rejected after 300 s.

## Status

| Item | Status |
|---|---|
| Parser, rules, sessions, pipeline behaviour, SSE flow | Run and passing here with `ENGINE=mock` |
| Live latency numbers (`measure_stream.py`) | **Not measured yet**: needs the real engine |
| Real model through the same flow | **Not run yet** (needs the GPU run in docs/RUNBOOK_YOMNA.md) |
| UI changes | None. The UI already matches the events; test it manually in a browser. |
