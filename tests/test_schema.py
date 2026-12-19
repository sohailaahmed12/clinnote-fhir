# Owner: Sohaila
import copy
import json
import sys
from pathlib import Path

import pytest

from app.schema import terminology
from app.schema.fhir_models import ExtractionResult, extraction_json_schema, to_fhir_bundle
from app.schema.metrics import load_gold, score, summarize
from app.schema.prompts import EXAMPLE_ANSWER, EXAMPLE_NOTE, FIXED_PREFIX, build_prompt
from app.schema.validator import ExtractionValidationError, check_result, validate_result

ROOT = Path(__file__).resolve().parents[1]
NOTES = {p.name: p.read_text(encoding="utf-8").strip() for p in sorted((ROOT / "data" / "sample_notes").glob("note_*.txt"))}
RAW_GOLD = json.loads((ROOT / "data" / "gold" / "gold.json").read_text(encoding="utf-8"))
GOLD = load_gold()
N1 = NOTES["note_01.txt"]


def good():
    return copy.deepcopy(RAW_GOLD["note_01.txt"])


def errors(raw, note=N1):
    _, issues = check_result(json.dumps(raw), note)
    return [i for i in issues if i.severity == "error"]


# ---------- layer 1: shape ----------
def test_gold_passes_every_layer():
    for name, note in NOTES.items():
        validate_result(json.dumps(RAW_GOLD[name]), note)


def test_not_json():
    _, issues = check_result("{oops", N1)
    assert issues[0].layer == "shape" and "not valid JSON" in issues[0].message


def test_missing_field_rejected():
    raw = good()
    del raw["medications"][0]["source_span"]
    assert any(i.layer == "shape" and i.kind == "medications" for i in errors(raw))


def test_wrong_type_rejected():
    raw = good()
    raw["conditions"][0]["confidence"] = "high"
    assert any(i.layer == "shape" for i in errors(raw))


def test_extra_field_rejected():
    raw = good()
    raw["conditions"][0]["invented"] = "x"
    assert any(i.layer == "shape" for i in errors(raw))


def test_null_dose_accepted_for_clinician_edits():
    raw = good()
    raw["medications"][0]["dose"] = None
    validate_result(json.dumps(raw), N1)


# ---------- layer 2: terminology ----------
def test_unknown_code_rejected_with_hint():
    raw = good()
    raw["conditions"][0]["code"]["code"] = "99999999"
    errs = errors(raw)
    assert errs and errs[0].layer == "terminology"


def test_code_must_match_its_kind():
    raw = good()
    raw["allergies"][0]["code"].update(code="44054006", system="http://snomed.info/sct")  # a condition code
    assert any(i.layer == "terminology" for i in errors(raw))


def test_display_mismatch_is_only_a_warning():
    raw = good()
    raw["conditions"][0]["code"]["display"] = "Sugar disease"
    _, issues = check_result(json.dumps(raw), N1)
    assert [i.severity for i in issues] == ["warning"]


# ---------- layer 3: grounding ----------
def test_span_not_in_note_rejected():
    raw = good()
    raw["medications"][0]["source_span"] = "metformin 1000 mg BID"
    assert any(i.layer == "grounding" for i in errors(raw))


def test_span_match_ignores_case_and_spacing():
    raw = good()
    raw["conditions"][0]["source_span"] = "KNOWN  type 2   diabetes"
    validate_result(json.dumps(raw), N1)


def test_validate_result_raises_value_error():
    with pytest.raises(ExtractionValidationError) as e:
        validate_result("{}x", N1)
    assert isinstance(e.value, ValueError)


# ---------- schema for constrained decoding ----------
def test_schema_is_flat_and_closed():
    text = json.dumps(extraction_json_schema())
    assert "$ref" not in text and "$defs" not in text
    item = extraction_json_schema()["properties"]["medications"]["items"]
    assert item["additionalProperties"] is False
    assert set(item["required"]) == set(item["properties"])


def test_schema_limits_codes_to_the_table():
    s = extraction_json_schema()["properties"]
    for kind in ("conditions", "medications", "allergies"):
        code = s[kind]["items"]["properties"]["code"]["properties"]
        assert code["code"]["enum"] == terminology.codes(kind)
        assert code["system"]["enum"] == [terminology.system(kind)]


# ---------- prompt ----------
def test_note_comes_last_and_prefix_is_shared():
    a, b = build_prompt("note A"), build_prompt("note B")
    assert a.startswith(FIXED_PREFIX) and b.startswith(FIXED_PREFIX)
    assert a.rstrip().endswith("JSON:") and "note A" in a


def test_prompt_example_is_itself_valid():
    validate_result(json.dumps(EXAMPLE_ANSWER), EXAMPLE_NOTE)


# ---------- terminology ----------
def test_suggest():
    assert terminology.suggest("conditions", "high blood pressure")[0]["code"] == "38341003"
    assert terminology.suggest("allergies", "sulfa drugs")[0]["code"] == "91939003"


# ---------- FHIR bundle ----------
def test_bundle_structure():
    b = to_fhir_bundle(validate_result(json.dumps(RAW_GOLD["note_03.txt"]), NOTES["note_03.txt"]))
    types = [e["resource"]["resourceType"] for e in b["entry"]]
    assert b["resourceType"] == "Bundle" and types.count("Condition") == 2
    assert types.count("MedicationStatement") == 2 and types.count("AllergyIntolerance") == 1
    med = next(e["resource"] for e in b["entry"] if e["resource"]["resourceType"] == "MedicationStatement")
    assert med["dosage"][0]["text"] == "5 mg daily" and med["status"] == "unknown"


def test_bundle_is_valid_fhir_r4():
    pytest.importorskip("fhir.resources")
    try:
        from fhir.resources.R4B.bundle import Bundle
    except ImportError:
        from fhir.resources.bundle import Bundle
    for name, note in NOTES.items():
        bundle = to_fhir_bundle(validate_result(json.dumps(RAW_GOLD[name]), note))
        (getattr(Bundle, "model_validate", None) or Bundle.parse_obj)(bundle)


# ---------- metrics ----------
def test_gold_against_itself_is_perfect():
    s = summarize([score(GOLD[n], GOLD[n]) for n in GOLD])
    assert s["overall"]["f1"] == 1.0 and s["dose_accuracy"] == 1.0


def test_missing_item_lowers_recall_and_extra_lowers_precision():
    pred = ExtractionResult.model_validate(good())
    pred.medications = []
    assert score(pred, GOLD["note_01.txt"])["medications"] == {"tp": 0, "fp": 0, "fn": 1}
    extra = ExtractionResult.model_validate(good())
    extra.allergies.append(GOLD["note_03.txt"].allergies[0])
    assert score(extra, GOLD["note_01.txt"])["allergies"]["fp"] == 1


def test_frequency_synonyms_match():
    pred = ExtractionResult.model_validate(good())
    pred.medications[0].frequency = "twice daily"
    assert score(pred, GOLD["note_01.txt"])["dose"]["freq_correct"] == 1


# ---------- the with / without enforcement experiment ----------
async def test_experiment_counts_validity():
    sys.path.insert(0, str(ROOT / "benchmarks"))
    from schema_experiment import run

    class FakeEngine:  # pretends the unconstrained model wraps its JSON in code fences
        async def generate_batch(self, prompts, json_schema):
            out = []
            for p in prompts:
                name = next(n for n, t in NOTES.items() if t in p)
                raw = json.dumps(RAW_GOLD[name])
                out.append(raw if json_schema is not None else f"```json\n{raw}\n```")
            return out

    r = await run(FakeEngine(), NOTES, GOLD, repeats=2)
    assert r["with_enforcement"]["valid_json_%"] == 100 and r["with_enforcement"]["f1"] == 1.0
    assert r["without_enforcement"]["valid_json_%"] == 0
    assert r["without_enforcement"]["valid_json_after_fence_strip_%"] == 100
    assert r["without_enforcement"]["f1"] == 0.0


# ---------- the schema itself accepts good output and rejects bad output ----------
def test_gold_satisfies_the_decoder_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = extraction_json_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    for raw in RAW_GOLD.values():
        jsonschema.validate(raw, schema)
    bad = good()
    bad["conditions"][0]["code"]["code"] = "99999999"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema)