from src.analysis import _age_days, compute_salary, compute_stats
from src.brief import confidence, decide_outlook, _grounded
from src.graph import dedupe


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