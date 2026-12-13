import time
import httpx
from langchain_core.tools import tool
from src.config import ADZUNA_APP_ID, ADZUNA_APP_KEY

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"


@tool
def search_jobs(what: str, where: str, country: str = "us", max_days_old: int = 30, page: int = 1) -> dict:
    """Search real job postings on the Adzuna API.

    Args:
        what: job title keywords, e.g. 'data analyst'
        where: city, state or region, e.g. 'Bangalore'
        country: Adzuna 2-letter country code, e.g. 'in', 'us', 'gb'
        max_days_old: only postings newer than this many days
        page: result page number, starting at 1
    Returns a dict with ok, total_available, jobs (and error if ok is False).
    """
    url = BASE_URL.format(country=country, page=page)
    params = {
        "app_id": ADZUNA_APP_ID,
        "app_key": ADZUNA_APP_KEY,
        "what": what,
        "where": where,
        "max_days_old": max_days_old,
        "results_per_page": 50,
        "content-type": "application/json",
    }
    last_error = None
    for attempt in range(3):  # rate limit / timeout pe retry with backoff
        try:
            r = httpx.get(url, params=params, timeout=20)
            if r.status_code == 429 or r.status_code >= 500:
                last_error = f"HTTP {r.status_code}"
                time.sleep(2 ** attempt)
                continue
            if r.status_code != 200:
                return {"ok": False, "error": f"HTTP {r.status_code}: {r.text[:200]}", "jobs": []}
            data = r.json()
            jobs = [
                {
                    "id": str(j.get("id")),
                    "title": j.get("title"),
                    "company": (j.get("company") or {}).get("display_name"),
                    "location": (j.get("location") or {}).get("display_name"),
                    "salary_min": j.get("salary_min"),
                    "salary_max": j.get("salary_max"),
                    "salary_is_predicted": str(j.get("salary_is_predicted")) == "1",
                    "created": j.get("created"),
                    "contract_time": j.get("contract_time"),
                    "category": (j.get("category") or {}).get("label"),
                    "description": (j.get("description") or "")[:600],
                    "url": j.get("redirect_url"),
                }
                for j in data.get("results", [])
            ]
            return {"ok": True, "total_available": data.get("count", 0), "jobs": jobs}
        except (httpx.TimeoutException, httpx.TransportError, ValueError) as e:
            last_error = type(e).__name__
            time.sleep(2 ** attempt)
    return {"ok": False, "error": last_error, "jobs": []}
