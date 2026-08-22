from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
def _load_script_module():
    script_path = PROJECT_ROOT / "scripts" / "build_track_manifests.py"
    spec = importlib.util.spec_from_file_location("build_track_manifests", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load build_track_manifests module")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestTrackManifestBuild(unittest.TestCase):
    def test_static_and_dynamic_tracks_are_split_by_case(self) -> None:
        mod = _load_script_module()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "input.jsonl"
            rows = []
            for frame in (1, 19, 37, 55, 72, 90, 108):
                rows.append(
                    {
                        "id": f"case_a_f{frame:04d}",
                        "case_id": "case_a",
                        "frame": frame,
                        "gt": {"blend": f"gt_{frame}.blend", "image": f"gt_{frame}.png"},
                        "pred": {"blend": f"pred_{frame}.blend", "image": f"pred_{frame}.png"},
                    }
                )
            rows.append(
                {
                    "id": "case_b_f0001",
                    "case_id": "case_b",
                    "frame": 1,
                    "gt": {"blend": "gt_b.blend", "image": "gt_b.png"},
                    "pred": {"blend": "pred_b.blend", "image": "pred_b.png"},
                }
            )
            manifest.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

            out_dir = root / "tracks"
            result = mod.build_track_manifests([manifest], out_dir, dynamic_frame_count=3)

            static_rows = [
                json.loads(line)
                for line in (out_dir / "static.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            dynamic_rows = [
                json.loads(line)
                for line in (out_dir / "dynamic.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            case_index = json.loads((out_dir / "case_index.json").read_text(encoding="utf-8"))

            self.assertEqual(len(static_rows), 2)
            self.assertEqual(len(dynamic_rows), 4)

            static_by_case = {row["case_id"]: row for row in static_rows}
            dynamic_by_sample_id = {row["id"]: row for row in dynamic_rows}
            case_a_index = next(item for item in case_index if item["case_id"] == "case_a")
            case_b_index = next(item for item in case_index if item["case_id"] == "case_b")

            self.assertEqual(static_by_case["case_a"]["benchmark_track"], "static")
            self.assertEqual(static_by_case["case_a"]["selected_frames"], [1])
            self.assertEqual(static_by_case["case_b"]["selected_frames"], [1])

            self.assertEqual(case_a_index["static_sample_id"], "case_a_f0001")
            self.assertEqual(case_a_index["dynamic_frames"], [1, 55, 108])
            self.assertEqual(case_a_index["dynamic_sample_ids"], ["case_a_f0001", "case_a_f0055", "case_a_f0108"])

            self.assertEqual(dynamic_by_sample_id["case_a_f0001"]["benchmark_track"], "dynamic")
            self.assertEqual(dynamic_by_sample_id["case_a_f0001"]["selected_frames"], [1, 55, 108])
            self.assertEqual(dynamic_by_sample_id["case_a_f0001"]["track_rank"], 0)
            self.assertEqual(dynamic_by_sample_id["case_a_f0055"]["track_rank"], 1)
            self.assertEqual(dynamic_by_sample_id["case_a_f0108"]["track_rank"], 2)
            self.assertEqual(dynamic_by_sample_id["case_a_f0108"]["selected_sample_ids"], ["case_a_f0001", "case_a_f0055", "case_a_f0108"])

            self.assertIn("case_b_f0001", dynamic_by_sample_id)
            self.assertEqual(dynamic_by_sample_id["case_b_f0001"]["benchmark_track"], "dynamic")
            self.assertEqual(dynamic_by_sample_id["case_b_f0001"]["selected_frames"], [1])
            self.assertEqual(dynamic_by_sample_id["case_b_f0001"]["track_rank"], 0)
            self.assertEqual(case_b_index["dynamic_sample_count"], 1)
            self.assertEqual(result["summary"]["case_count"], 2)
            self.assertEqual(result["summary"]["static_row_count"], 2)
            self.assertEqual(result["summary"]["dynamic_row_count"], 4)


if __name__ == "__main__":
    unittest.main()
