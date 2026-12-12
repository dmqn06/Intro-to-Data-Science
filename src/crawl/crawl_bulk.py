from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


FetchFn = Callable[[str, dict[str, Any], tuple[float, float]], dict[str, Any]]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_session(max_retries: int = 4, backoff_factor: float = 2.0) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=max_retries,
        backoff_factor=backoff_factor,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def make_http_fetcher(session: requests.Session) -> FetchFn:
    def fetch(endpoint: str, params: dict[str, Any], timeout: tuple[float, float]) -> dict[str, Any]:
        resp = session.get(
            endpoint,
            params={"input_json": json.dumps(params, separators=(",", ":"))},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()

    return fetch


def build_stream_params(
    appid: int,
    api_cfg: dict[str, Any],
    stream_cfg: dict[str, Any],
    cursor: str,
    num_per_page: int,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "appid": int(appid),
        "languages": list(api_cfg["languages"]),
        "filter": int(stream_cfg["filter"]),
        "review_type": int(api_cfg["review_type"]),
        "purchase_type": int(api_cfg["purchase_type"]),
        "filter_offtopic_activity": bool(api_cfg["filter_offtopic_activity"]),
        "num_per_page": int(num_per_page),
        "cursor": cursor,
    }
    if "day_range" in stream_cfg and stream_cfg["day_range"] is not None:
        params["day_range"] = int(stream_cfg["day_range"])
    return params


def crawl_stream(
    appid: int,
    api_cfg: dict[str, Any],
    stream_cfg: dict[str, Any],
    stream_dir: Path,
    prior_seen_ids: set[str],
    fetch: FetchFn,
    *,
    resume: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    stream_dir.mkdir(parents=True, exist_ok=True)
    state_path = stream_dir / "state.json"
    jsonl_path = stream_dir / "stream_reviews.jsonl"

    target_new = int(stream_cfg["target_new_reviews"])
    max_pages = int(stream_cfg.get("max_pages", 40))
    per_page_cap = int(api_cfg.get("num_per_page", 100))
    sleep_seconds = float(api_cfg.get("sleep_seconds", 1.5))
    timeout = (
        float(api_cfg.get("timeout_connect_seconds", 10)),
        float(api_cfg.get("timeout_read_seconds", 60)),
    )

    if resume and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("completed"):
            return state
        existing_records = read_jsonl(jsonl_path)
        stream_seen_ids = {str(r["review_id"]) for r in existing_records}
        new_unique_ids = {rid for rid in stream_seen_ids if rid not in prior_seen_ids}
        cursor = state["next_cursor"]
        seen_cursors = set(state["seen_cursors"])
        page_number = int(state["pages_fetched"])
        query_summary = state.get("query_summary")
    else:
        if jsonl_path.exists():
            jsonl_path.unlink()
        for old_page in stream_dir.glob("page_*.json"):
            old_page.unlink()
        stream_seen_ids = set()
        new_unique_ids = set()
        cursor = "*"
        seen_cursors = {"*"}
        page_number = 0
        query_summary = None

    stop_reason = "in_progress"
    completed = False

    with jsonl_path.open("a", encoding="utf-8") as fh:
        while page_number < max_pages:
            remaining = target_new - len(new_unique_ids)
            if remaining <= 0:
                stop_reason = "limit_reached"
                completed = True
                break

            page_number += 1
            request_size = per_page_cap if prior_seen_ids else min(per_page_cap, remaining)
            params = build_stream_params(appid, api_cfg, stream_cfg, cursor, request_size)

            payload = fetch(api_cfg["endpoint"], params, timeout)
            collected_at = utc_now_iso()

            snapshot = {
                "collected_at": collected_at,
                "endpoint": api_cfg["endpoint"],
                "stream": stream_cfg["name"],
                "parameters": params,
                "payload": payload,
            }
            write_json_atomic(stream_dir / f"page_{page_number:04d}.json", snapshot)

            body = payload.get("response", payload)
            if query_summary is None and isinstance(body.get("query_summary"), dict):
                query_summary = body["query_summary"]

            reviews = body.get("reviews")
            if reviews is None and isinstance(body.get("query_summary"), dict) and body["query_summary"].get("num_reviews") == 0:
                reviews = []
            if not isinstance(reviews, list):
                raise RuntimeError(
                    f"App {appid} stream {stream_cfg['name']} page {page_number}: missing 'reviews' list."
                )

            if not reviews:
                stop_reason = "empty_page"
                completed = True
                state = {
                    "app_id": str(appid),
                    "stream": stream_cfg["name"],
                    "pages_fetched": page_number,
                    "stream_unique_reviews": len(stream_seen_ids),
                    "new_unique_reviews": len(new_unique_ids),
                    "overlap_with_prior_streams": len(stream_seen_ids) - len(new_unique_ids),
                    "target_new_reviews": target_new,
                    "next_cursor": cursor,
                    "seen_cursors": sorted(seen_cursors),
                    "completed": True,
                    "stop_reason": stop_reason,
                    "updated_at": collected_at,
                    "query_summary": query_summary,
                }
                write_json_atomic(state_path, state)
                break

            for raw_review in reviews:
                review_id = str(raw_review["recommendationid"])
                if review_id in stream_seen_ids:
                    continue

                is_new_for_game = review_id not in prior_seen_ids
                if is_new_for_game and len(new_unique_ids) >= target_new:
                    break

                stream_seen_ids.add(review_id)
                if is_new_for_game:
                    new_unique_ids.add(review_id)

                record = {
                    "app_id": str(appid),
                    "review_id": review_id,
                    "stream": stream_cfg["name"],
                    "source_page": page_number,
                    "collected_at": collected_at,
                    "raw_review": raw_review,
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

            fh.flush()

            next_cursor = body.get("cursor")
            if len(new_unique_ids) >= target_new:
                stop_reason = "limit_reached"
                completed = True
            elif not next_cursor or next_cursor in seen_cursors:
                stop_reason = "missing_or_repeated_cursor"
                completed = True
            elif page_number >= max_pages:
                stop_reason = "max_pages_reached"
                completed = True
            else:
                seen_cursors.add(next_cursor)
                cursor = next_cursor

            state = {
                "app_id": str(appid),
                "stream": stream_cfg["name"],
                "pages_fetched": page_number,
                "stream_unique_reviews": len(stream_seen_ids),
                "new_unique_reviews": len(new_unique_ids),
                "overlap_with_prior_streams": len(stream_seen_ids) - len(new_unique_ids),
                "target_new_reviews": target_new,
                "next_cursor": cursor,
                "seen_cursors": sorted(seen_cursors),
                "completed": completed,
                "stop_reason": stop_reason,
                "updated_at": collected_at,
                "query_summary": query_summary,
            }
            write_json_atomic(state_path, state)

            if completed:
                break
            if sleep_seconds > 0:
                sleep_fn(sleep_seconds)

    if not state_path.exists():
        state = {
            "app_id": str(appid),
            "stream": stream_cfg["name"],
            "pages_fetched": page_number,
            "stream_unique_reviews": len(stream_seen_ids),
            "new_unique_reviews": len(new_unique_ids),
            "overlap_with_prior_streams": len(stream_seen_ids) - len(new_unique_ids),
            "target_new_reviews": target_new,
            "next_cursor": cursor,
            "seen_cursors": sorted(seen_cursors),
            "completed": True,
            "stop_reason": stop_reason,
            "updated_at": utc_now_iso(),
            "query_summary": query_summary,
        }
        write_json_atomic(state_path, state)

    return json.loads(state_path.read_text(encoding="utf-8"))


def percentile(sorted_values: list[int], q: float) -> float | None:
    if not sorted_values:
        return None
    idx = (len(sorted_values) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(sorted_values[lo])
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (idx - lo))


def flatten_review(
    game_cfg: dict[str, Any],
    record: dict[str, Any],
    streams: list[str],
) -> dict[str, Any]:
    raw = record["raw_review"]
    author = raw.get("author") or {}
    text = raw.get("review", "")
    if text is None:
        text = ""
    stripped = text.strip()
    word_count = len(stripped.split()) if stripped else 0

    return {
        "game_id": str(game_cfg["appid"]),
        "game_name": game_cfg["name"],
        "genre": game_cfg.get("genre", ""),
        "role": game_cfg.get("role", ""),
        "review_id": str(raw["recommendationid"]),
        "review_text": text,
        "is_empty": not bool(stripped),
        "word_count": word_count,
        "language": raw.get("language", ""),
        "voted_up": bool(raw.get("voted_up")),
        "votes_up": int(raw.get("votes_up", 0) or 0),
        "votes_funny": int(raw.get("votes_funny", 0) or 0),
        "weighted_vote_score": float(raw.get("weighted_vote_score", 0.0) or 0.0),
        "timestamp_created": int(raw.get("timestamp_created", 0) or 0),
        "timestamp_updated": int(raw.get("timestamp_updated", 0) or 0),
        "playtime_at_review": int(author.get("playtime_at_review", 0) or 0),
        "playtime_forever": int(author.get("playtime_forever", 0) or 0),
        "steam_purchase": bool(raw.get("steam_purchase", False)),
        "received_for_free": bool(raw.get("received_for_free", False)),
        "written_during_early_access": bool(raw.get("written_during_early_access", False)),
        "source_streams": list(streams),
        "first_seen_stream": streams[0],
        "collected_at": record["collected_at"],
    }


def merge_and_summarize(
    config: dict[str, Any],
    raw_run_dir: Path,
    processed_run_dir: Path,
    selected_games: list[dict[str, Any]],
) -> dict[str, Any]:
    processed_run_dir.mkdir(parents=True, exist_ok=True)
    by_game_dir = processed_run_dir / "by_game"
    by_game_dir.mkdir(parents=True, exist_ok=True)

    stream_order = [s["name"] for s in config["sampling"]["streams"]]
    all_rows: list[dict[str, Any]] = []
    game_summaries: list[dict[str, Any]] = []

    for game_cfg in selected_games:
        appid = str(game_cfg["appid"])
        game_dir = raw_run_dir / appid
        merged_records: dict[str, dict[str, Any]] = {}
        stream_membership: dict[str, list[str]] = {}
        stream_states: dict[str, Any] = {}

        for stream_name in stream_order:
            stream_dir = game_dir / stream_name
            state_path = stream_dir / "state.json"
            if state_path.exists():
                stream_states[stream_name] = json.loads(state_path.read_text(encoding="utf-8"))
            for rec in read_jsonl(stream_dir / "stream_reviews.jsonl"):
                rid = str(rec["review_id"])
                if rid not in merged_records:
                    merged_records[rid] = rec
                    stream_membership[rid] = [stream_name]
                elif stream_name not in stream_membership[rid]:
                    stream_membership[rid].append(stream_name)

        game_rows = [
            flatten_review(game_cfg, rec, stream_membership[rid])
            for rid, rec in merged_records.items()
        ]

        game_out = by_game_dir / f"{appid}.jsonl"
        with game_out.open("w", encoding="utf-8") as fh:
            for row in game_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        all_rows.extend(game_rows)

        nonempty_lengths = sorted(r["word_count"] for r in game_rows if not r["is_empty"])
        timestamps = [r["timestamp_created"] for r in game_rows if r["timestamp_created"] > 0]
        recent_rows = [r for r in game_rows if "recent" in r["source_streams"]]
        helpful_rows = [r for r in game_rows if "helpful_365d" in r["source_streams"]]
        overlap_count = sum(1 for r in game_rows if len(r["source_streams"]) > 1)

        game_summaries.append(
            {
                "appid": appid,
                "name": game_cfg["name"],
                "genre": game_cfg.get("genre", ""),
                "role": game_cfg.get("role", ""),
                "unique_reviews": len(game_rows),
                "nonempty_reviews": len(nonempty_lengths),
                "empty_reviews": len(game_rows) - len(nonempty_lengths),
                "short_1_to_5_words": sum(1 for n in nonempty_lengths if n <= 5),
                "median_words": percentile(nonempty_lengths, 0.5),
                "p90_words": percentile(nonempty_lengths, 0.9),
                "voted_up_all": sum(1 for r in game_rows if r["voted_up"]),
                "voted_up_pct_all": round(100 * sum(1 for r in game_rows if r["voted_up"]) / len(game_rows), 2)
                if game_rows
                else None,
                "voted_up_pct_recent_only": round(
                    100 * sum(1 for r in recent_rows if r["voted_up"]) / len(recent_rows), 2
                )
                if recent_rows
                else None,
                "stream_counts": {
                    "recent": len(recent_rows),
                    "helpful_365d": len(helpful_rows),
                    "overlap": overlap_count,
                },
                "created_min_utc": datetime.fromtimestamp(min(timestamps), timezone.utc).isoformat()
                if timestamps
                else None,
                "created_max_utc": datetime.fromtimestamp(max(timestamps), timezone.utc).isoformat()
                if timestamps
                else None,
                "streams": {
                    name: {
                        "pages_fetched": st.get("pages_fetched"),
                        "new_unique_reviews": st.get("new_unique_reviews"),
                        "overlap_with_prior_streams": st.get("overlap_with_prior_streams"),
                        "stop_reason": st.get("stop_reason"),
                        "completed": st.get("completed"),
                    }
                    for name, st in stream_states.items()
                },
            }
        )

    all_out = processed_run_dir / "reviews_all.jsonl"
    with all_out.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "run_name": processed_run_dir.name,
        "generated_at": utc_now_iso(),
        "api": config["api"],
        "sampling": config["sampling"],
        "totals": {
            "games": len(game_summaries),
            "unique_reviews": len(all_rows),
            "nonempty_reviews": sum(g["nonempty_reviews"] for g in game_summaries),
            "empty_reviews": sum(g["empty_reviews"] for g in game_summaries),
            "short_1_to_5_words": sum(g["short_1_to_5_words"] for g in game_summaries),
        },
        "games": game_summaries,
    }
    write_json_atomic(processed_run_dir / "crawl_manifest.json", manifest)
    return manifest


def run_bulk_crawl(
    config: dict[str, Any],
    raw_root: Path,
    processed_root: Path,
    *,
    run_name: str | None = None,
    only_appids: set[int] | None = None,
    limit_override: int | None = None,
    sleep_override: float | None = None,
    resume: bool = True,
    rebuild_only: bool = False,
    fetch: FetchFn | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    effective_run_name = run_name or config["run_name"]
    raw_run_dir = raw_root / effective_run_name
    processed_run_dir = processed_root / effective_run_name

    api_cfg = dict(config["api"])
    if sleep_override is not None:
        api_cfg["sleep_seconds"] = sleep_override

    streams = [dict(s) for s in config["sampling"]["streams"]]
    if limit_override is not None:
        for s in streams:
            s["target_new_reviews"] = limit_override

    selected_games = [
        g for g in config["games"] if only_appids is None or int(g["appid"]) in only_appids
    ]
    if not selected_games:
        raise ValueError("No games matched the provided --appids filter.")

    if not rebuild_only:
        if fetch is None:
            session = build_session(
                max_retries=int(api_cfg.get("max_retries", 4)),
                backoff_factor=float(api_cfg.get("backoff_factor", 2.0)),
            )
            fetch = make_http_fetcher(session)

        for game_cfg in selected_games:
            appid = int(game_cfg["appid"])
            prior_seen: set[str] = set()
            print(f"\n=== [{appid}] {game_cfg['name']} ({game_cfg.get('role', '')}) ===", flush=True)
            for stream_cfg in streams:
                stream_dir = raw_run_dir / str(appid) / stream_cfg["name"]
                state = crawl_stream(
                    appid=appid,
                    api_cfg=api_cfg,
                    stream_cfg=stream_cfg,
                    stream_dir=stream_dir,
                    prior_seen_ids=prior_seen,
                    fetch=fetch,
                    resume=resume,
                    sleep_fn=sleep_fn,
                )
                for rec in read_jsonl(stream_dir / "stream_reviews.jsonl"):
                    prior_seen.add(str(rec["review_id"]))
                print(
                    f"  stream={stream_cfg['name']}: pages={state['pages_fetched']} "
                    f"new={state['new_unique_reviews']} overlap={state['overlap_with_prior_streams']} "
                    f"stop={state['stop_reason']}",
                    flush=True,
                )

    effective_cfg = dict(config, api=api_cfg, sampling={"streams": streams})
    manifest = merge_and_summarize(effective_cfg, raw_run_dir, processed_run_dir, selected_games)
    print(
        f"\nCompleted {effective_run_name}: {manifest['totals']['unique_reviews']} unique reviews "
        f"across {manifest['totals']['games']} games -> {processed_run_dir}",
        flush=True,
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-game, multi-stream Steam review bulk crawler.")
    parser.add_argument("--config", type=Path, default=Path("configs/crawl_games.json"))
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--appids", type=int, nargs="*", default=None)
    parser.add_argument("--limit-override", type=int, default=None, help="Override target_new_reviews per stream.")
    parser.add_argument("--sleep", type=float, default=None, help="Override sleep_seconds between API calls.")
    parser.add_argument("--no-resume", action="store_true", help="Restart streams from page 1.")
    parser.add_argument("--rebuild-only", action="store_true", help="Rebuild processed outputs from raw data only.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    run_bulk_crawl(
        config=config,
        raw_root=args.raw_dir,
        processed_root=args.processed_dir,
        run_name=args.run_name,
        only_appids=set(args.appids) if args.appids else None,
        limit_override=args.limit_override,
        sleep_override=args.sleep,
        resume=not args.no_resume,
        rebuild_only=args.rebuild_only,
    )


if __name__ == "__main__":
    main()