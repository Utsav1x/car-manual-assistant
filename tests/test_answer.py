"""Day 13: grounded prompts, citation checking and rendering."""
from src.answer import (
    NOT_FOUND,
    build_messages,
    check_answer,
    cited_ids,
    no_context_answer,
    render_citations,
    short_section,
)
from src.retriever import Hit, RetrievalResult


def hit(i, pages, section, text="text", score=0.7):
    return Hit(i, f"c{i}", text, score, round(1 - score, 3), pages, 1, 1, section, 10, "m.pdf")


HITS = [
    hit(1, "4-12", "Tyres › Changing a wheel", "Loosen the wheel nuts before jacking."),
    hit(2, "4-13", "Tyres › Changing a wheel", "Tighten the nuts to 110 Nm."),
    hit(3, "5-2", ""),
]


def test_prompt_numbers_sources_with_page_and_section():
    system, user = build_messages("How do I change a wheel?", HITS)
    assert system["role"] == "system" and "ONLY" in system["content"] and NOT_FOUND in system["content"]
    assert "[S1] (page 4-12; section: Tyres › Changing a wheel)" in user["content"]
    assert "[S3] (page 5-2; section: unknown)" in user["content"]
    assert "Loosen the wheel nuts" in user["content"]
    assert user["content"].rstrip().endswith("citing them like [S1].")


def test_cited_ids_handles_formats():
    assert cited_ids("A [S1]. B [S1][S3]. C [S2, S3]. D [s4]. E [S1,5]") == [1, 3, 2, 4, 5]
    assert cited_ids("no citations here") == []


def test_render_citations_to_pages_and_sections():
    out = render_citations("Loosen the nuts [S1]. Tighten to 110 Nm [S1][S2].", HITS)
    assert out == (
        "Loosen the nuts *(p. 4-12, Changing a wheel)*. "
        "Tighten to 110 Nm *(p. 4-12, Changing a wheel; p. 4-13, Changing a wheel)*."
    )
    assert render_citations("Jack it [S3].", HITS) == "Jack it *(p. 5-2)*."


def test_answer_with_valid_citations_is_grounded():
    a = check_answer("Loosen the nuts [S1]. Tighten to 110 Nm [S2].", HITS)
    assert a.status == "answered" and a.grounded
    assert [h.pages for h in a.sources] == ["4-12", "4-13"]


def test_invalid_citations_are_removed_and_reported():
    a = check_answer("Loosen the nuts [S1]. Made up [S9].", HITS)
    assert a.status == "answered" and a.invalid_citations == [9]
    assert "S9" not in a.rendered


def test_answer_without_citations_is_flagged():
    a = check_answer("Just loosen the nuts and lift the car.", HITS)
    assert a.status == "no_citations" and not a.grounded and a.sources == []


def test_not_found_answer():
    a = check_answer("I couldn't find this in the manual.", HITS)
    assert a.status == "not_found" and a.rendered == NOT_FOUND


def test_no_context_answer_mentions_best_score():
    res = RetrievalResult("capital of France", 4, 0.5, dropped=[hit(1, "1", "", score=0.21)])
    a = no_context_answer(res)
    assert a.status == "no_context" and "0.21" in a.rendered and NOT_FOUND in a.rendered


def test_short_section():
    assert short_section("Tyres › Changing a wheel") == "Changing a wheel"
    assert short_section("Tyres › Pressure; Battery › Jump starting; ...") == "Pressure / Jump starting"
    assert short_section("") == ""
