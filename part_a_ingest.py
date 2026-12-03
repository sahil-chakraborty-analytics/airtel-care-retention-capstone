"""Part A, Task 2 - ingest the tickets from the paginated, rate-limited ticket service.

Run:  python part_a_ingest.py   ->  writes outputs/ingest_report.json

The real service is replaced by mock_api.MockTicketAPI (offline, no key). fetch_all() is written
against the small interface it shares with requests: .get(page, per_page, headers) returning an
object with .status_code, .headers and .json().
"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_CONSECUTIVE_FAILURES = 5   # after 5 failures in a row on the same page we give up


class ApiError(RuntimeError):
    """A non-retryable answer (400 / 401). Carries the status code for the report."""

    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


def auth_headers():
    """Build the Authorization header. The token is read from the environment and never printed."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    return {"Authorization": "Bearer " + token}


def new_stats():
    return {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0,
            "waits": [], "simulated_wait_seconds": 0}


def get_page(api, page, per_page, headers, sleep, stats):
    """Fetch ONE page, retrying 429s and timeouts. Returns the list of rows on that page.

    - 429: wait Retry-After seconds if the header is present, else 1, 2, 4, ... (exponential backoff)
    - Timeout: wait 1, 2, 4, ... seconds
    - 400 / 401: raise ApiError at once (retrying cannot fix a bad request or a bad key)
    - 5 consecutive failures on the same page: raise RuntimeError
    """
    failures = 0
    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            failures += 1
            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError("page %d failed %d times in a row" % (page, failures))
            wait = 2 ** (failures - 1)                       # 1, 2, 4, ...
            stats["waits"].append(wait)
            sleep(wait)
            continue

        if resp.status_code in (400, 401):
            raise ApiError(resp.status_code, "ticket API returned HTTP %d (not retried)" % resp.status_code)

        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            failures += 1
            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError("page %d failed %d times in a row" % (page, failures))
            retry_after = resp.headers.get("Retry-After")   # exact key: the mock returns a plain dict
            wait = float(retry_after) if retry_after is not None else 2 ** (failures - 1)
            stats["waits"].append(wait)
            sleep(wait)
            continue

        if not resp.ok:
            raise RuntimeError("unexpected HTTP %d" % resp.status_code)
        return resp.json()


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Request pages 1, 2, 3, ... until the first empty page. Returns (rows, stats).

    rows are de-duplicated on ticket_id (keep the first): the service inserts records while we page,
    so from page 8 onward some tickets are delivered twice.
    """
    stats = new_stats()
    headers = auth_headers()
    raw_rows = []
    page = 1
    while True:
        rows = get_page(api, page, per_page, headers, sleep, stats)
        if not rows:                      # the empty page ends the loop (and was counted as a call)
            break
        stats["pages_with_data"] += 1
        raw_rows.extend(rows)
        page += 1

    seen, unique = set(), []
    for r in raw_rows:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            unique.append(r)

    stats["raw_rows_fetched"] = len(raw_rows)
    stats["unique_tickets"] = len(unique)
    stats["duplicates_removed"] = len(raw_rows) - len(unique)
    stats["simulated_wait_seconds"] = sum(stats["waits"])
    return unique, stats


def auth_failure_check():
    """Call a fresh API once WITHOUT the header through the same error handling.
    Returns (status seen, whether the code retried)."""
    api = MockTicketAPI()
    stats = new_stats()
    status = None
    try:
        get_page(api, 1, 50, {}, lambda s: None, stats)
    except ApiError as e:
        status = e.status_code
    retried = api.calls > 1
    return status, retried


def main():
    os.makedirs("outputs", exist_ok=True)
    rows, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    status, retried = auth_failure_check()
    w = stats["simulated_wait_seconds"]
    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": stats["unique_tickets"],
        "duplicates_removed": stats["duplicates_removed"],
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": int(w) if float(w).is_integer() else w,
        "auth_failure_status": status,
        "auth_failure_retried": retried,
    }
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
