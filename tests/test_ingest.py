from pathlib import Path

import pytest

from pramaan.config import ROOT
from pramaan.ingest import parse_act

PDF = ROOT / "data" / "raw" / "bns_2023.pdf"


@pytest.fixture(scope="module")
def sections():
    return {s.number: s for s in parse_act(Path(PDF), "BNS", "Bharatiya Nyaya Sanhita, 2023")}


def test_all_sections_found_in_order(sections):
    numbered = [n for n in sections if n != "SOR"]
    assert numbered == [str(i) for i in range(1, 359)]
    assert "SOR" in sections


def test_section_text_starts_with_its_number_and_title(sections):
    for n, s in sections.items():
        if n == "SOR":
            continue
        assert s.text.startswith(f"{n}."), n
        assert s.title.lower()[:10] in s.text.lower()[:200], n


def test_subheadings_are_not_glued_onto_titles(sections):
    assert sections["317"].title == "Stolen property."
    assert sections["318"].subheading == "Of cheating"
    assert sections["103"].chapter == "VI"


def test_key_content(sections):
    assert "death or imprisonment for life" in sections["103"].text
    assert "ten years" in sections["106"].text  # hit-and-run clause, 106(2)
    assert sections["358"].text.count("Indian Penal Code") >= 1
