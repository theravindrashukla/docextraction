"""Smoke test: python -m pytest tests -q   (needs DOCEXTRACT_MODELS; set DOCEXTRACT_SAMPLE to any PDF with a table)"""
import os, pytest
import docextract

SAMPLE = os.environ.get("DOCEXTRACT_SAMPLE")
needs = pytest.mark.skipif(not (SAMPLE and os.environ.get("DOCEXTRACT_MODELS")), reason="set DOCEXTRACT_SAMPLE and DOCEXTRACT_MODELS")


def test_parse_pages():
    assert docextract.parse_pages("1-3,5") == [1, 2, 3, 5]
    assert docextract.parse_pages(None) is None
    assert docextract.parse_pages(7) == [7]


def test_tune_rejects_typo():
    with pytest.raises(KeyError):
        docextract.tune(header_simm=1)


@needs
def test_extract(tmp_path):
    r = docextract.extract(SAMPLE, pages="1-5", figdir=str(tmp_path))
    assert r["items"] and {i["type"] for i in r.items} <= {"section", "table", "figure"}
    json_text = r.to_json()
    assert '"items"' in json_text
