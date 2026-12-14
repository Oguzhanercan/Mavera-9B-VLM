from benchmarks.score import choice, consensus, cvbench, final_choice, normalized, pope_label


def test_turkish_normalization():
    assert normalized("  İnsan. ") == normalized("insan")
    assert normalized("Kayak yapıyor") == "kayak yapıyor"


def test_option_letters():
    assert choice("(B) 2", 4) == "B" and choice("C.", 4) == "C" and choice("E", 4) == ""
    assert choice("left", 4) == ""
    assert final_choice("Counting the chairs.\n\nCorrect answer: **(C) 1**", 4, True) == "C"
    assert final_choice("Counting the chairs.\nCorrect answer: (C)", 4, False) == ""
    assert final_choice("The television (B) is closer.", 4, True) == ""


def test_pope_rule():
    assert pope_label("No, there is not.") == "no"
    assert pope_label("Yes.") == "yes"
    assert pope_label("unclear") == "yes"


def test_vqa_consensus():
    refs = ["iki"] * 3 + ["üç"] * 7
    assert consensus("2", refs) == 0.9
    assert consensus("üç", refs) == 1.0


def test_cvbench_source_weighting():
    rows = [{"source": s, "answer": "(A)", "choices": ["x", "y"], "generation": {"text": t}}
            for s, t in (("ADE20K", "A"), ("COCO", "B"), ("Omni3D", "A"), ("Omni3D", "B"))]
    result = cvbench(rows, lambda r: choice(r["generation"]["text"], 2))
    assert abs(result["score"] - (0.5 * (1 + 0) / 2 + 0.5 * 0.5)) < 1e-12
