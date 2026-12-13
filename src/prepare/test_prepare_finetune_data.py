import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from convert_to_absa_format import convert_file, convert_record
from prepare_finetune_data import (
    aggregate_sentiments,
    build_segment_records,
    collapse_mixed_to_neutral,
    compute_dup_group_id,
    detect_bilingual_unlabeled_segment_ids,
    run_preparation,
)


def make_labeled_review(
    game_id: str,
    review_id: str,
    split: str,
    text_clean: str,
    status: str = "a",
    opinions: list[dict] | None = None,
    segments: list[dict] | None = None,
    notes: str = "",
    needs_adjudication: bool = False,
    voted_up: bool = True,
) -> dict:
    if segments is None:
        segments = [{"segment_id": 0, "start": 0, "end": len(text_clean), "text": text_clean}]
    return {
        "game_id": game_id,
        "game_name": f"Game {game_id}",
        "review_id": review_id,
        "split": split,
        "sampling_bucket": "train_core" if split == "train" else "dev_natural",
        "source_streams": ["helpful_365d"],
        "voted_up": voted_up,
        "text_clean": text_clean,
        "review_text": text_clean,
        "segments": segments,
        "status": status,
        "needs_adjudication": needs_adjudication,
        "notes": notes,
        "opinions": opinions or [],
        "teacher_model": "test_teacher",
        "annotation_source": "llm_silver",
        "human_verified": False,
        "guideline_version": "1.2",
        "batch_id": "batch_001",
    }


def make_clean_review(
    game_id: str,
    review_id: str,
    split: str,
    text_clean: str,
    voted_up: bool = True,
    stream: str = "helpful_365d",
) -> dict:
    return {
        "game_id": game_id,
        "game_name": f"Game {game_id}",
        "genre": "RPG",
        "role": "unseen_test" if split == "unseen_test" else "main",
        "review_id": review_id,
        "review_text": text_clean,
        "text_clean": text_clean,
        "clean_word_count": len(text_clean.split()),
        "voted_up": voted_up,
        "source_streams": [stream],
        "is_checkbox_template": False,
        "is_short_review": len(text_clean.split()) <= 5,
        "dup_group_id": compute_dup_group_id(text_clean),
        "split": split,
    }


class TestConvertToAbsaFormat(unittest.TestCase):
    def test_convert_record_exact_schema(self):
        src = make_labeled_review(
            "1091500",
            "243501301",
            "train",
            "Amazing graphics and good storyline.",
            opinions=[
                {"aspect": "graphics", "sentiment": "positive", "segment_ids": [0], "evidence_text": "Amazing graphics"},
                {"aspect": "story", "sentiment": "positive", "segment_ids": [0], "evidence_text": "good storyline"},
            ],
        )
        out = convert_record(src)
        self.assertEqual(
            out,
            {
                "review_id": "243501301",
                "review_text": "Amazing graphics and good storyline.",
                "opinions": [
                    {"aspect": "graphics", "sentiment": "positive", "evidence": "Amazing graphics"},
                    {"aspect": "story", "sentiment": "positive", "evidence": "good storyline"},
                ],
            },
        )

    def test_convert_file_exclude_statuses_and_json_array(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_path = tmp_dir / "in.jsonl"
            out_jsonl = tmp_dir / "out.jsonl"
            out_json = tmp_dir / "out.json"
            rows = [
                make_labeled_review("1", "10", "dev", "Great combat!", status="a"),
                make_labeled_review("1", "11", "dev", "Keren sekali", status="wl"),
                make_labeled_review("1", "12", "dev", "shitpost", status="na"),
                make_labeled_review("1", "13", "dev", "very entertaining", status="nsa"),
            ]
            src_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            stats = convert_file(src_path, out_jsonl, exclude_statuses={"wl", "na"})
            self.assertEqual(stats["output_records"], 2)
            loaded = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual([r["review_id"] for r in loaded], ["10", "13"])

            stats_arr = convert_file(src_path, out_json, as_json_array=True)
            self.assertEqual(stats_arr["output_records"], 4)
            loaded_arr = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded_arr), 4)

    def test_convert_record_and_file_aspect_filtering(self):
        src = make_labeled_review(
            "553850",
            "999",
            "train",
            "Fun combat, bad EAC, bad menus.",
            opinions=[
                {"aspect": "gameplay", "sentiment": "positive", "segment_ids": [0], "evidence_text": "Fun combat"},
                {"aspect": "external_services", "sentiment": "negative", "segment_ids": [0], "evidence_text": "bad EAC"},
                {"aspect": "ui_ux", "sentiment": "negative", "segment_ids": [0], "evidence_text": "bad menus"},
            ],
        )
        filtered = convert_record(src, drop_aspects={"external_services", "ui_ux", "online_multiplayer"})
        self.assertEqual([o["aspect"] for o in filtered["opinions"]], ["gameplay"])

        kept = convert_record(src, keep_aspects={"gameplay", "story"})
        self.assertEqual([o["aspect"] for o in kept["opinions"]], ["gameplay"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_path = tmp_dir / "in.jsonl"
            out_path = tmp_dir / "out.jsonl"
            only_rare = make_labeled_review(
                "553850",
                "1000",
                "train",
                "Bad menus.",
                opinions=[{"aspect": "ui_ux", "sentiment": "negative", "segment_ids": [0], "evidence_text": "Bad menus."}],
            )
            src_path.write_text("\n".join(json.dumps(r) for r in [src, only_rare]) + "\n", encoding="utf-8")
            stats_keep_empty = convert_file(src_path, out_path, drop_aspects={"ui_ux", "external_services"})
            self.assertEqual(stats_keep_empty["output_records"], 2)
            self.assertEqual(stats_keep_empty["output_opinions"], 1)

            stats_drop_empty = convert_file(
                src_path, out_path, drop_aspects={"ui_ux", "external_services"}, drop_empty_opinions=True
            )
            self.assertEqual(stats_drop_empty["output_records"], 1)
            self.assertEqual(stats_drop_empty["dropped_empty_opinions"], 1)


class TestPrepareFinetuneData(unittest.TestCase):
    def test_sentiment_aggregation(self):
        self.assertEqual(aggregate_sentiments(set()), "none")
        self.assertEqual(aggregate_sentiments({"positive"}), "positive")
        self.assertEqual(aggregate_sentiments({"positive", "negative"}), "mixed")
        self.assertEqual(aggregate_sentiments({"positive", "neutral"}), "positive")
        self.assertEqual(collapse_mixed_to_neutral("mixed"), "neutral")
        self.assertEqual(collapse_mixed_to_neutral("negative"), "negative")

    def test_bilingual_unlabeled_segment_detection(self):
        rev = make_labeled_review(
            "1222680",
            "225000421",
            "train",
            "Graphics are great.\n---\nGrafik ist sehr gut und das Spiel macht Spass.",
            notes="Bilingual English/German review; skipped duplicate German translation.",
            segments=[
                {"segment_id": 0, "start": 0, "end": 19, "text": "Graphics are great."},
                {"segment_id": 1, "start": 20, "end": 23, "text": "---"},
                {"segment_id": 2, "start": 24, "end": 70, "text": "Grafik ist sehr gut und das Spiel macht Spass."},
            ],
            opinions=[
                {"aspect": "graphics", "sentiment": "positive", "segment_ids": [0], "evidence_text": "Graphics are great."}
            ],
        )
        dropped = detect_bilingual_unlabeled_segment_ids(rev)
        self.assertEqual(dropped, {1, 2})

        seg_recs, stats = build_segment_records([rev], {}, drop_statuses={"wl", "na"})
        self.assertEqual(len(seg_recs), 1)
        self.assertEqual(seg_recs[0]["segment_id"], 0)
        self.assertEqual(stats["dropped_bilingual_unlabeled_segments"], 2)

    def test_end_to_end_preparation_no_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_dir = root / "clean"
            labeled_dir = root / "labeled"
            audit_dir = root / "audit"
            ft_dir = root / "finetune"
            clean_dir.mkdir()
            labeled_dir.mkdir()

            clean_rows = []
            clean_segs = []
            train_rows = []
            dev_rows = []

            # Train labeled (2 valid, 1 wl, 1 na) + unused train expansion candidates
            t1 = make_labeled_review(
                "100", "t1", "train", "Great gameplay. Terrible bugs.",
                segments=[
                    {"segment_id": 0, "start": 0, "end": 15, "text": "Great gameplay."},
                    {"segment_id": 1, "start": 16, "end": 30, "text": "Terrible bugs."},
                ],
                opinions=[
                    {"aspect": "gameplay", "sentiment": "positive", "segment_ids": [0], "evidence_text": "Great gameplay."},
                    {"aspect": "performance_bugs", "sentiment": "negative", "segment_ids": [1], "evidence_text": "Terrible bugs."},
                ],
            )
            t2 = make_labeled_review("100", "t2", "train", "Very fun overall.", status="nsa")
            t3 = make_labeled_review("100", "t3", "train", "Keren sekali banget", status="wl")
            t4 = make_labeled_review("100", "t4", "train", "Pure sarcasm meme", status="na", needs_adjudication=True)
            train_rows.extend([t1, t2, t3, t4])

            d1 = make_labeled_review(
                "100", "d1", "dev", "Story is decent and music is awesome.",
                opinions=[
                    {"aspect": "story", "sentiment": "neutral", "segment_ids": [0], "evidence_text": "Story is decent"},
                    {"aspect": "audio", "sentiment": "positive", "segment_ids": [0], "evidence_text": "music is awesome."},
                ],
            )
            d2 = make_labeled_review("100", "d2", "dev", "Non English text", status="wl")
            dev_rows.extend([d1, d2])

            for r in train_rows + dev_rows:
                clean_rows.append(make_clean_review(r["game_id"], r["review_id"], r["split"], r["text_clean"]))
                for s in r["segments"]:
                    clean_segs.append({"game_id": r["game_id"], "review_id": r["review_id"], "split": r["split"], **s})

            # Unused train candidates for expansion
            for i in range(6):
                txt = f"The multiplayer servers and UI menu are okay and decent for gameplay sample {i} with extra words."
                clean_rows.append(make_clean_review("100", f"u{i}", "train", txt, voted_up=True))
                clean_segs.append({"game_id": "100", "review_id": f"u{i}", "split": "train", "segment_id": 0, "start": 0, "end": len(txt), "text": txt})

            # Test and unseen_test candidates
            for i in range(5):
                txt = f"Test review number {i} discussing combat and visuals in detail."
                clean_rows.append(make_clean_review("100", f"te{i}", "test", txt, voted_up=(i % 2 == 0)))
                clean_segs.append({"game_id": "100", "review_id": f"te{i}", "split": "test", "segment_id": 0, "start": 0, "end": len(txt), "text": txt})
            for i in range(5):
                txt = f"Hades unseen review {i} talking about soundtrack and roguelike gameplay."
                clean_rows.append(make_clean_review("1145360", f"un{i}", "unseen_test", txt, voted_up=(i >= 2)))
                clean_segs.append({"game_id": "1145360", "review_id": f"un{i}", "split": "unseen_test", "segment_id": 0, "start": 0, "end": len(txt), "text": txt})

            (clean_dir / "reviews_clean.jsonl").write_text("\n".join(json.dumps(r) for r in clean_rows) + "\n", encoding="utf-8")
            (clean_dir / "reviews_segments.jsonl").write_text("\n".join(json.dumps(r) for r in clean_segs) + "\n", encoding="utf-8")
            (labeled_dir / "train_850.jsonl").write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
            (labeled_dir / "dev_150.jsonl").write_text("\n".join(json.dumps(r) for r in dev_rows) + "\n", encoding="utf-8")

            res = run_preparation(
                clean_dir=clean_dir,
                labeled_dir=labeled_dir,
                audit_output_dir=audit_dir,
                finetune_output_dir=ft_dir,
                test_per_game=3,
                unseen_target=4,
                unseen_min_negative=2,
                train_expand_target=5,
            )

            self.assertEqual(res["finetune_manifest"]["review_level"]["train_rows"], 2)
            self.assertEqual(res["finetune_manifest"]["review_level"]["dev_rows"], 1)
            self.assertEqual(res["gold_manifest"]["test_gold_pool"]["count"], 3)
            self.assertEqual(res["gold_manifest"]["unseen_test_gold_pool"]["count"], 4)
            self.assertEqual(res["gold_manifest"]["unseen_test_gold_pool"]["negative_reviews"], 2)
            self.assertTrue((audit_dir / "AUDIT_SUMMARY.md").exists())
            self.assertTrue((ft_dir / "segment_train.jsonl").exists())
            self.assertTrue((ft_dir / "llm_sft_train.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
