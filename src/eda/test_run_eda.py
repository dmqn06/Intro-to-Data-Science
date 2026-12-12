import json
import tempfile
import unittest
from pathlib import Path

from run_eda import run_eda


def make_clean_row(game_id: str, name: str, rid: str, text: str, split: str, stream: str, voted_up: bool, ts: int, dup: bool = False) -> dict:
    words = text.split()
    return {
        "game_id": game_id,
        "game_name": name,
        "role": "unseen_test" if split == "unseen_test" else "main",
        "review_id": rid,
        "review_text": text,
        "text_clean": text,
        "clean_word_count": len(words),
        "clean_char_count": len(text),
        "has_bbcode": False,
        "has_url": False,
        "is_checkbox_template": False,
        "is_short_review": len(words) <= 5,
        "is_duplicate_text": dup,
        "dup_group_id": "g1" if dup else f"g_{rid}",
        "dup_group_size": 2 if dup else 1,
        "voted_up": voted_up,
        "playtime_at_review": 600,
        "timestamp_created": ts,
        "source_streams": [stream],
        "split": split,
        "segment_count": 1,
    }


class TestRunEda(unittest.TestCase):
    def test_run_eda_generates_summary_charts_and_reports(self):
        clean_rows = [
            make_clean_row("100", "Game A", "1", "Peak", "train", "recent", True, 1770000000, dup=True),
            make_clean_row("100", "Game A", "2", "Peak", "train", "recent", True, 1775000000, dup=True),
            make_clean_row("100", "Game A", "3", "Great story and music, but UI menus crash with low FPS and bad launcher login.", "dev", "helpful_365d", False, 1780000000),
            make_clean_row("200", "Hades", "4", "Fast combat and unforgettable soundtrack, worth the price on sale.", "unseen_test", "recent", True, 1785000000),
            make_clean_row("200", "Hades", "5", "Multiplayer servers and matchmaking lag horribly.", "unseen_test", "helpful_365d", False, 1790000000),
        ]
        excluded_rows = [
            {"game_id": "100", "game_name": "Game A", "role": "main", "review_id": "9", "filter_reason": "empty"},
            {"game_id": "200", "game_name": "Hades", "role": "unseen_test", "review_id": "10", "filter_reason": "non_english_script"},
        ]
        segments_rows = [
            {"game_id": r["game_id"], "review_id": r["review_id"], "split": r["split"], "segment_id": 0, "start": 0, "end": len(r["text_clean"]), "text": r["text_clean"]}
            for r in clean_rows
        ]

        with tempfile.TemporaryDirectory() as td:
            clean_dir = Path(td) / "clean"
            out_dir = Path(td) / "out"
            clean_dir.mkdir()
            (clean_dir / "reviews_clean.jsonl").write_text("\n".join(json.dumps(r) for r in clean_rows) + "\n", encoding="utf-8")
            (clean_dir / "reviews_excluded.jsonl").write_text("\n".join(json.dumps(r) for r in excluded_rows) + "\n", encoding="utf-8")
            (clean_dir / "reviews_segments.jsonl").write_text("\n".join(json.dumps(r) for r in segments_rows) + "\n", encoding="utf-8")

            summary = run_eda(clean_dir, out_dir)
            self.assertEqual(summary["corpus"]["clean_reviews"], 5)
            self.assertEqual(summary["corpus"]["excluded_reviews"], 2)
            self.assertEqual(summary["corpus"]["total_segments"], 5)
            self.assertTrue((out_dir / "eda_summary.json").exists())
            self.assertTrue((out_dir / "FINDINGS.md").exists())
            self.assertTrue((out_dir / "eda_report.html").exists())
            pngs = list((out_dir / "charts").glob("*.png"))
            svgs = list((out_dir / "charts").glob("*.svg"))
            self.assertEqual(len(pngs), 7)
            self.assertEqual(len(svgs), 7)


if __name__ == "__main__":
    unittest.main()