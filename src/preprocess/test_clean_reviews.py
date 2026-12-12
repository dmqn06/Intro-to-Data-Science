import json
import tempfile
import unittest
from pathlib import Path

from clean_reviews import clean_text, preprocess_dataset, read_jsonl, segment_text


def make_row(game_id: str, review_id: str, text: str, role: str = "main", voted_up: bool = True, stream: str = "recent") -> dict:
    return {
        "game_id": game_id,
        "game_name": f"Game {game_id}",
        "genre": "RPG",
        "role": role,
        "review_id": review_id,
        "review_text": text,
        "is_empty": not bool(text.strip()),
        "word_count": len(text.split()),
        "language": "english",
        "voted_up": voted_up,
        "votes_up": 1,
        "votes_funny": 0,
        "weighted_vote_score": 0.5,
        "timestamp_created": 1790000000,
        "timestamp_updated": 1790000000,
        "playtime_at_review": 100,
        "playtime_forever": 200,
        "steam_purchase": True,
        "received_for_free": False,
        "written_during_early_access": False,
        "source_streams": [stream],
        "first_seen_stream": stream,
        "collected_at": "2026-12-12T00:00:00+00:00",
    }


class TestCleanReviews(unittest.TestCase):
    def test_clean_text_preserves_meaning_and_strips_markup(self):
        raw = "[h1]Great Game[/h1]\r\n[b]Not[/b] bad! Check https://youtu.be/abc\r\n[list][*]Good combat[*]Bad UI[/list]\r\n──────────\r\n10/10"
        cleaned, flags = clean_text(raw)
        self.assertTrue(flags["has_bbcode"])
        self.assertTrue(flags["has_url"])
        self.assertNotIn("[h1]", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertNotIn("\r", cleaned)
        self.assertNotIn("──────────", cleaned)
        self.assertIn("Not bad!", cleaned)
        self.assertIn("- Good combat", cleaned)
        self.assertIn("10/10", cleaned)

    def test_segments_exact_offsets(self):
        text = "Combat is fun!\n\nThe UI is clunky. Audio is great."
        segs = segment_text(text)
        self.assertEqual([s["text"] for s in segs], ["Combat is fun!", "The UI is clunky.", "Audio is great."])
        for seg in segs:
            self.assertEqual(text[seg["start"]:seg["end"]], seg["text"])

    def test_pipeline_filters_noise_and_prevents_split_leakage(self):
        rows = [
            make_row("100", "1", "   "),
            make_row("100", "2", "https://youtu.be/QBz4MWzjC1o"),
            make_row("100", "3", "ف"),
            make_row("100", "4", "非常推荐加上dlc"),
            make_row("100", "5", "No sabía muy bien cómo empezar esta reseña porque el juego tiene una historia increíble."),
            make_row("100", "6", "..."),
            make_row("100", "7", "⣿" * 30),
            make_row("100", "8", "10/10"),
            make_row("100", "9", "Peak"),
            make_row("100", "10", "Peak"),
            make_row("100", "11", "Peak"),
            make_row("100", "12", "Great story, terrible UI menus."),
            make_row("100", "13", "Crashes every 10 minutes on PC."),
            make_row("100", "14", "Soundtrack is unforgettable and combat feels snappy."),
            make_row("100", "15", "Worth every dollar on sale."),
            make_row("100", "16", "Matchmaking takes forever in ranked."),
            make_row("100", "17", "Required launcher refuses to log in."),
            make_row("200", "21", "Beautiful art style and crisp audio.", role="unseen_test"),
            make_row("200", "22", "Fast gameplay loop.", role="unseen_test", voted_up=False, stream="helpful_365d"),
        ]

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "in.jsonl"
            out = Path(td) / "clean"
            inp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            report = preprocess_dataset(inp, out, seed=42)

            self.assertEqual(report["totals"]["unique_input_reviews"], len(rows))
            self.assertEqual(report["totals"]["excluded_reviews"], 7)
            self.assertEqual(report["totals"]["kept_clean_reviews"], len(rows) - 7)
            self.assertEqual(report["excluded_by_reason"]["empty"], 1)
            self.assertEqual(report["excluded_by_reason"]["url_only"], 1)
            self.assertEqual(report["excluded_by_reason"]["non_english_script"], 2)
            self.assertEqual(report["excluded_by_reason"]["non_english_latin"], 1)
            self.assertEqual(report["excluded_by_reason"]["no_alphanumeric"], 1)
            self.assertEqual(report["excluded_by_reason"]["ascii_braille_art"], 1)

            clean = read_jsonl(out / "reviews_clean.jsonl")
            by_id = {r["review_id"]: r for r in clean}
            self.assertIn("8", by_id)
            self.assertEqual(by_id["9"]["split"], by_id["10"]["split"])
            self.assertEqual(by_id["10"]["split"], by_id["11"]["split"])
            self.assertEqual(by_id["9"]["dup_group_size"], 3)
            self.assertEqual(by_id["21"]["split"], "unseen_test")
            self.assertEqual(by_id["22"]["split"], "unseen_test")

            segs = read_jsonl(out / "reviews_segments.jsonl")
            for s in segs:
                parent = by_id[s["review_id"]]
                self.assertEqual(parent["text_clean"][s["start"]:s["end"]], s["text"])


if __name__ == "__main__":
    unittest.main()