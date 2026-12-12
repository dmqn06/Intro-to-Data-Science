import json
import tempfile
import unittest
from pathlib import Path

from crawl_bulk import read_jsonl, run_bulk_crawl


def make_review(rid: str, text: str, voted_up: bool = True, ts: int = 1790000000) -> dict:
    return {
        "recommendationid": rid,
        "author": {"steamid": f"user_{rid}", "playtime_at_review": 120, "playtime_forever": 300},
        "language": "english",
        "review": text,
        "timestamp_created": ts,
        "timestamp_updated": ts,
        "voted_up": voted_up,
        "votes_up": 3,
        "votes_funny": 0,
        "weighted_vote_score": 0.6,
        "steam_purchase": True,
        "received_for_free": False,
        "written_during_early_access": False,
    }


class TestCrawlBulk(unittest.TestCase):
    def test_config_is_valid_and_unique(self):
        cfg_path = Path(__file__).resolve().parents[2] / "configs" / "crawl_games.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(len(cfg["games"]), 8)
        appids = [g["appid"] for g in cfg["games"]]
        self.assertEqual(len(appids), len(set(appids)))
        self.assertEqual(cfg["api"]["purchase_type"], 1)
        self.assertEqual(len(cfg["sampling"]["streams"]), 2)
        self.assertEqual(sum(s["target_new_reviews"] for s in cfg["sampling"]["streams"]), 2000)

    def test_omitted_reviews_key_with_zero_num_reviews_stops_cleanly(self):
        config = {
            "run_name": "empty_page_run",
            "api": {
                "endpoint": "https://example.test/GetAppReviews/v1/",
                "languages": ["english"],
                "review_type": 0,
                "purchase_type": 1,
                "filter_offtopic_activity": True,
                "num_per_page": 2,
                "sleep_seconds": 0,
            },
            "sampling": {
                "streams": [
                    {"name": "recent", "filter": 1, "target_new_reviews": 10, "max_pages": 5}
                ]
            },
            "games": [{"appid": 2357570, "name": "OW2", "genre": "FPS", "role": "main"}],
        }
        pages = {
            "*": {
                "response": {
                    "query_summary": {"num_reviews": 1, "total_reviews": 1},
                    "cursor": "c2",
                    "reviews": [make_review("100", "Matchmaking takes long.", False, 1790000100)],
                }
            },
            "c2": {
                "response": {
                    "query_summary": {"num_reviews": 0},
                    "cursor": "c2",
                    "total_matching": 1,
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            manifest = run_bulk_crawl(
                config,
                Path(td) / "raw",
                Path(td) / "processed",
                fetch=lambda ep, p, t: pages[p["cursor"]],
                sleep_fn=lambda _: None,
            )
            self.assertEqual(manifest["totals"]["unique_reviews"], 1)
            self.assertEqual(manifest["games"][0]["streams"]["recent"]["stop_reason"], "empty_page")
            self.assertTrue(manifest["games"][0]["streams"]["recent"]["completed"])

    def test_two_stream_dedup_empty_preservation_and_resume(self):
        config = {
            "run_name": "unit_test_run",
            "api": {
                "endpoint": "https://example.test/GetAppReviews/v1/",
                "languages": ["english"],
                "review_type": 0,
                "purchase_type": 0,
                "filter_offtopic_activity": True,
                "num_per_page": 2,
                "sleep_seconds": 0,
            },
            "sampling": {
                "streams": [
                    {"name": "recent", "filter": 1, "target_new_reviews": 3, "max_pages": 5},
                    {"name": "helpful_365d", "filter": 0, "day_range": 365, "target_new_reviews": 2, "max_pages": 5},
                ]
            },
            "games": [
                {"appid": 1174180, "name": "RDR2", "genre": "Action", "role": "pilot_carryover"}
            ],
        }

        pages = {
            (1, "*"): {
                "response": {
                    "cursor": "c_r2",
                    "reviews": [
                        make_review("1", "Great [i]story[/i]!", True, 1790000100),
                        make_review("2", "   ", False, 1790000090),
                    ],
                }
            },
            (1, "c_r2"): {
                "response": {
                    "cursor": "c_r3",
                    "reviews": [
                        make_review("3", "Peak", True, 1790000080),
                        make_review("4", "Extra ignored because limit=3", True, 1790000070),
                    ],
                }
            },
            (0, "*"): {
                "response": {
                    "cursor": "c_h2",
                    "reviews": [
                        make_review("1", "Great [i]story[/i]!", True, 1790000100),
                        make_review("10", "UI menus are clunky and confusing.", False, 1785000000),
                    ],
                }
            },
            (0, "c_h2"): {
                "response": {
                    "cursor": "c_h3",
                    "reviews": [
                        make_review("3", "Peak", True, 1790000080),
                        make_review("11", "Soundtrack is unforgettable.", True, 1784000000),
                    ],
                }
            },
        }

        calls = []

        def fake_fetch(endpoint, params, timeout):
            calls.append((params["filter"], params["cursor"]))
            return pages[(params["filter"], params["cursor"])]

        with tempfile.TemporaryDirectory() as td:
            raw_root = Path(td) / "raw"
            proc_root = Path(td) / "processed"

            def flaky_fetch(endpoint, params, timeout):
                if params["filter"] == 0 and params["cursor"] == "c_h2":
                    raise RuntimeError("Simulated network drop")
                return fake_fetch(endpoint, params, timeout)

            with self.assertRaises(RuntimeError):
                run_bulk_crawl(config, raw_root, proc_root, fetch=flaky_fetch, sleep_fn=lambda _: None)

            self.assertEqual(calls, [(1, "*"), (1, "c_r2"), (0, "*")])

            calls.clear()
            manifest = run_bulk_crawl(config, raw_root, proc_root, fetch=fake_fetch, sleep_fn=lambda _: None)
            self.assertEqual(calls, [(0, "c_h2")])

            rows = read_jsonl(proc_root / "unit_test_run" / "reviews_all.jsonl")
            by_id = {r["review_id"]: r for r in rows}
            self.assertEqual(set(by_id), {"1", "2", "3", "10", "11"})
            self.assertEqual(by_id["1"]["source_streams"], ["recent", "helpful_365d"])
            self.assertEqual(by_id["3"]["source_streams"], ["recent", "helpful_365d"])
            self.assertEqual(by_id["10"]["source_streams"], ["helpful_365d"])
            self.assertTrue(by_id["2"]["is_empty"])
            self.assertEqual(by_id["1"]["review_text"], "Great [i]story[/i]!")

            gsum = manifest["games"][0]
            self.assertEqual(gsum["unique_reviews"], 5)
            self.assertEqual(gsum["empty_reviews"], 1)
            self.assertEqual(gsum["stream_counts"]["recent"], 3)
            self.assertEqual(gsum["stream_counts"]["helpful_365d"], 4)
            self.assertEqual(gsum["stream_counts"]["overlap"], 2)


if __name__ == "__main__":
    unittest.main()