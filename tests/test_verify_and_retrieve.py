from pramaan.bm25 import BM25, tokenize
from pramaan.index import Index
from pramaan.retrieve import search
from pramaan.verify import split_sentences, windows


def test_split_sentences_extracts_citations():
    s = split_sentences("Murder is punishable with death [103]. Theft is defined in s. 303 [303, 304]. Okay.")
    assert s[0] == ("Murder is punishable with death.", ["103"])
    assert s[1][1] == ["303", "304"]
    assert s[2] == ("Okay.", [])


def test_split_handles_citation_after_period():
    s = split_sentences("Snatching is theft. [304] It is punishable.[304]")
    assert [c for _, c in s] == [["304"], ["304"]]


def test_windows_cover_long_text():
    text = "x" * 5000
    ws = windows(text)
    assert len(ws) > 1 and ws[-1].endswith("x")
    assert sum(len(w) for w in ws) >= len(text)


def test_bm25_prefers_matching_doc():
    bm = BM25(["the punishment for murder is death", "theft of movable property"])
    s = bm.scores("murder punishment")
    assert s[0] > s[1]
    assert "the" not in tokenize("the murder")


def test_explicit_section_reference_ranks_first():
    hits = search(Index(), "what does section 304 say?", k=5)
    assert hits[0].chunk.number == "304"
    assert "ref" in hits[0].sources


def test_bm25_finds_punishment_for_murder():
    nums = [h.chunk.number for h in search(Index(), "punishment for murder", k=6)]
    assert "103" in nums


def test_ipc_crosswalk_rows_match_bns_titles():
    import json

    from pramaan.config import settings

    idx = Index()
    rows = json.loads((settings.data_dir / "ipc_to_bns.json").read_text())["rows"]
    for r in rows:
        s = idx.sections[f"BNS-{r['bns']}"]
        assert r["check"].lower() in (s.title + " " + s.text[:600]).lower(), r


def test_ipc_reference_is_mapped():
    from pramaan.retrieve import ipc_to_bns

    assert ipc_to_bns("what is IPC 420 now?") == [("420", "318")]
    assert ipc_to_bns("section 302 of the IPC") == [("302", "103")]
    assert ipc_to_bns("498A IPC") == [("498A", "85")]
    hits = search(Index(), "What replaced IPC 302?", k=4)
    assert hits[0].chunk.number == "103"


def test_glossary_bridges_colloquial_terms():
    nums = [h.chunk.number for h in search(Index(), "punishment for hit-and-run deaths", k=6)]
    assert "106" in nums


def test_subsection_citations_map_to_section():
    s = split_sentences("Hit-and-run is punishable with ten years [106(2)]. See [64(2)(a), 70].")
    assert s[0][1] == ["106"]
    assert s[1][1] == ["64", "70"]


def test_ipc_numbers_do_not_keyword_match_same_bns_number():
    nums = [h.chunk.number for h in search(Index(), "IPC 302 has been replaced. What does the new section say?", k=6)]
    assert nums[0] == "103"
    assert "302" not in nums
