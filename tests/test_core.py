from src.analysis import _age_days, compute_salary, compute_stats
from src.brief import confidence, decide_outlook, _grounded
from src.graph import apply_plan_edits, dedupe, route_after_plan
from src.main import _prompt_plan_decision, parse_args


def test_confidence_boundaries():
    assert confidence(30) == "High"
    assert confidence(29) == "Medium"
    assert confidence(10) == "Medium"
    assert confidence(9) == "Low"


def test_salary_excludes_predicted():
    postings = [
        {"id": "1", "salary_min": 100, "salary_max": 200, "salary_is_predicted": True},
        {"id": "2", "salary_min": 1000, "salary_max": 2000, "salary_is_predicted": False},
        {"id": "3", "salary_min": None, "salary_max": None, "salary_is_predicted": False},
    ]
    s = compute_salary(postings, "us")
    assert s["postings_with_salary"] == 1
    assert s["median"] == 1500
    assert s["disclosure_rate"] == round(1 / 3, 2)


def test_dedupe_by_id_and_by_title_company_location():
    p = {"id": "1", "title": "A", "company": "X", "location": "L"}
    same_id = dict(p)
    same_key = {"id": "2", "title": " a ", "company": "x", "location": "l"}
    other = {"id": "3", "title": "B", "company": "Y", "location": "L"}
    assert len(dedupe([p, same_id, same_key, other])) == 2


def _a(fresh):
    return {"demand": {"posted_last_7_days": fresh}}


PLAN = {"max_days_old": 30}


def test_outlook_thin_data_is_hard_to_fill():
    postings = [{"company": f"c{i}"} for i in range(9)]
    assert decide_outlook(postings, _a(5), PLAN)["label"] == "Hard to fill"


def test_outlook_concentrated_is_favourable():
    postings = [{"company": "Acme"} for _ in range(10)]
    assert decide_outlook(postings, _a(5), PLAN)["label"] == "Favourable"


def test_outlook_competitive_when_brisk_and_many_employers():
    postings = [{"company": f"emp{i % 25}"} for i in range(40)]
    assert decide_outlook(postings, _a(20), PLAN)["label"] == "Competitive"


def test_outlook_favourable_when_not_brisk():
    postings = [{"company": f"emp{i % 25}"} for i in range(40)]
    assert decide_outlook(postings, _a(5), PLAN)["label"] == "Favourable"


def test_number_guard_rejects_invented_numbers():
    fact = "5 of 98 postings request SQL (5%)."
    assert _grounded("SQL appears in 5 of 98 postings.", fact)
    assert not _grounded("SQL appears in 12 of 98 postings.", fact)


def test_compute_stats_returns_demand_and_salary():
    postings = [
        {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Bangalore",
         "created": "2026-12-01T10:00:00Z", "salary_min": 100000, "salary_max": 200000,
         "salary_is_predicted": False},
        {"id": "2", "title": "Data Analyst", "company": "Beta", "location": "Bangalore",
         "created": "2026-11-20T08:00:00Z", "salary_min": 150000, "salary_max": 180000,
         "salary_is_predicted": False},
        {"id": "3", "title": "Data Analyst", "company": "Gamma", "location": "Bangalore",
         "created": "2026-12-10T12:00:00Z", "salary_min": None, "salary_max": None,
         "salary_is_predicted": False},
    ]
    result = compute_stats(postings, "in")
    assert "demand" in result
    assert "salary" in result
    assert result["demand"]["relevant_postings"] == 3


def test_age_days_malformed_and_naive():
    assert _age_days("not-a-date") is None
    age = _age_days("2026-12-01T10:00:00")
    assert isinstance(age, int)


BASE_PLAN = {
    "title_variants": ["data analyst", "business analyst"],
    "where": "Bangalore",
    "country": "in",
    "max_days_old": 30,
    "target_postings": 100,
}


def test_apply_plan_edits_valid_title_variants():
    updated, notes = apply_plan_edits(BASE_PLAN, {"title_variants": ["Data Analyst", "BI Analyst"]})
    assert updated["title_variants"] == ["Data Analyst", "BI Analyst"]
    assert updated["where"] == "Bangalore"
    assert any("Plan edited by user" in n and "title_variants" in n for n in notes)


def test_apply_plan_edits_invalid_country_rejected():
    updated, notes = apply_plan_edits(BASE_PLAN, {"country": "zz"})
    assert updated["country"] == "in"
    assert any("rejected" in n.lower() and "country" in n for n in notes)


def test_apply_plan_edits_max_days_old_as_string_rejected():
    for bad in ("30", "thirty"):
        updated, notes = apply_plan_edits(BASE_PLAN, {"max_days_old": bad})
        assert updated["max_days_old"] == 30
        assert any("rejected" in n.lower() and "max_days_old" in n for n in notes)


def test_apply_plan_edits_empty_keeps_plan_unchanged():
    for empty in ({}, "", "yes", None):
        updated, notes = apply_plan_edits(BASE_PLAN, empty)
        assert updated == BASE_PLAN
        assert notes == ["Plan approved by user without changes."]


def test_apply_plan_edits_mixed_valid_and_invalid():
    updated, notes = apply_plan_edits(BASE_PLAN, {"where": "Mumbai", "country": "xx"})
    assert updated["where"] == "Mumbai"
    assert updated["country"] == "in"
    assert any("Plan edited by user" in n and "where" in n for n in notes)
    assert any("rejected" in n.lower() and "country" in n for n in notes)


def test_route_after_plan():
    assert route_after_plan({}) == "fetch_postings"
    assert route_after_plan({"review_plan": False}) == "fetch_postings"
    assert route_after_plan({"review_plan": True}) == "approve_plan"


def test_parse_args_positional_and_review_plan_flag():
    args_default = parse_args(["Engineer, Texas", "my-folder"])
    assert args_default.request == "Engineer, Texas"
    assert args_default.folder == "my-folder"
    assert args_default.review_plan is False

    args_flag_first = parse_args(["--review-plan", "Engineer, Texas", "my-folder"])
    assert args_flag_first.request == "Engineer, Texas"
    assert args_flag_first.folder == "my-folder"
    assert args_flag_first.review_plan is True

    args_flag_only = parse_args(["--review-plan"])
    assert args_flag_only.request == "Data Analyst, Bangalore"
    assert args_flag_only.folder is None
    assert args_flag_only.review_plan is True

    args_flag_last = parse_args(["Engineer, Texas", "my-folder", "--review-plan"])
    assert args_flag_last.request == "Engineer, Texas"
    assert args_flag_last.folder == "my-folder"
    assert args_flag_last.review_plan is True


def test_prompt_plan_decision_invalid_json_twice_approves_as_is(monkeypatch, capsys):
    inputs = iter(["{bad json", "still bad"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    assert _prompt_plan_decision() == ""
    out = capsys.readouterr().out
    assert out.count("Invalid JSON") == 2


def test_prompt_plan_decision_recovers_on_second_try(monkeypatch):
    inputs = iter(["{bad json", '{"where": "Delhi"}'])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    assert _prompt_plan_decision() == {"where": "Delhi"}