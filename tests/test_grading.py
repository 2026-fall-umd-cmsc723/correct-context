from correct_context.grading import extract_answer, is_correct, last_boxed, normalize


def test_last_boxed_nested():
    assert last_boxed(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert last_boxed(r"\boxed{1} then \boxed{2}") == "2"
    assert last_boxed("no box") is None


def test_extract_fallbacks():
    assert extract_answer("blah #### 42") == "42"
    assert extract_answer("it costs 1,200 dollars, then 15") == "15"


def test_is_correct_numeric_and_latex():
    assert is_correct("1,200", "1200")
    assert is_correct("18.00", "18")
    assert is_correct(r"\dfrac{1}{2}", r"\frac{1}{2}")
    assert is_correct(r"\frac12", "0.5")
    assert is_correct(r"\$18", "18")
    assert is_correct(r"x = 5", "5")
    assert is_correct(r"90^\circ", "90")
    assert is_correct(r"\text{(C)}", "(C)")
    assert not is_correct("17", "18")
    assert not is_correct(None, "18")


def test_normalize_strips_units():
    assert normalize("5 dollars") == "5"
