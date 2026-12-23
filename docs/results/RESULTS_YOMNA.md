# FP16 vs 4-bit results (Yomna)

Setup: Qwen2.5-3B-Instruct and Qwen2.5-3B-Instruct-AWQ, vLLM 0.19.0, Google Colab T4.

## Batch size 32

| Variant | Weights (GB) | Notes/min | Tokens/s | TTFT (s) | Valid JSON | Field F1 |
|---|---|---|---|---|---|---|
| FP16 | 6.2 | 95 | 594 | 0.53 | 100% | 0.727 |
| AWQ 4-bit | 2.7 | 15 | 156 | 0.74 | 66% | 0.842 |

Valid JSON comes from the benchmark. F1 comes from a separate run of the 3 hand-labelled notes.
Peak GPU memory (about 14 GB for both) is mostly vLLM's reservation, not model size.

## Errors on the 3 labelled notes

| Model | Note | Error |
|---|---|---|
| FP16 | 02 | Added hypertension, diabetes and metformin; missed amoxicillin |
| FP16 | 03 | Reported penicillin allergy instead of sulfonamide allergy |
| 4-bit | 01 | Added hypertension |
| 4-bit | 02 | Broken JSON: the answer was cut off before it finished |

## Conclusion

4-bit is smaller but was slower here. FP16 was faster and always valid, yet made serious coding errors.
Three notes are too few to rank accuracy. Neither model is safe without clinician review.

## Limitation found

The validator checks that a code is allowed and that the quoted text is in the note.
It does not check that the quoted text means that code. A possible improvement is to check the
quoted text against known names for each code.
