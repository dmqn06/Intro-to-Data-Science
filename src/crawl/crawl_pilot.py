import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

parser = argparse.ArgumentParser()
parser.add_argument("--appid", type=int, required=True)
parser.add_argument("--limit", type=int, default=200)
args = parser.parse_args()

if args.appid <= 0 or args.limit <= 0:
    parser.error("appid và limit phải lớn hơn 0")

endpoint = (
    "https://api.steampowered.com/"
    "IUserReviewsService/GetAppReviews/v1/"
)

run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
output = Path("data/raw") / str(args.appid) / run_id
output.mkdir(parents=True, exist_ok=False)

params = {
    "appid": args.appid,
    "languages": ["english"],
    "filter": 1,
    "review_type": 0,
    "purchase_type": 1,
    "filter_offtopic_activity": True,
    "num_per_page": 100,
    "cursor": "*",
}

session = requests.Session()
retry = Retry(
    total=4,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
    respect_retry_after_header=True,
)
session.mount("https://", HTTPAdapter(max_retries=retry))

seen_ids = set()
seen_cursors = {"*"}
stop_reason = "limit_reached"

with (output / "reviews.jsonl").open("w", encoding="utf-8") as file:
    for page_number in range(1, 101):
        params["num_per_page"] = min(100, args.limit - len(seen_ids))

        response = session.get(
            endpoint,
            params={"input_json": json.dumps(params)},
            timeout=(10, 60),
        )
        response.raise_for_status()
        payload = response.json()

        snapshot = {
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "endpoint": endpoint,
            "parameters": dict(params),
            "payload": payload,
        }
        (output / f"page_{page_number:04d}.json").write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        body = payload.get("response", payload)
        reviews = body.get("reviews")
        if not isinstance(reviews, list):
            raise RuntimeError(
                "Phản hồi không có danh sách reviews; kiểm tra file page vừa lưu."
            )

        if not reviews:
            stop_reason = "empty_page"
            break

        for review in reviews:
            review_id = str(review["recommendationid"])
            if review_id in seen_ids:
                continue

            seen_ids.add(review_id)
            record = {
                "app_id": args.appid,
                "collected_at": snapshot["collected_at"],
                "source_page": page_number,
                "raw_review": review,
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

        file.flush()
        print(f"Trang {page_number}: đã lưu {len(seen_ids)} review")

        if len(seen_ids) >= args.limit:
            break

        next_cursor = body.get("cursor")
        if not next_cursor or next_cursor in seen_cursors:
            stop_reason = "missing_or_repeated_cursor"
            break

        seen_cursors.add(next_cursor)
        params["cursor"] = next_cursor
        time.sleep(2)
    else:
        stop_reason = "page_limit"

summary = {
    "app_id": args.appid,
    "saved_reviews": len(seen_ids),
    "requested_limit": args.limit,
    "stop_reason": stop_reason,
}
(output / "summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)

print(f"Hoàn thành: {output.resolve()}")