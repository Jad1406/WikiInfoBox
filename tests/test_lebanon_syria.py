"""
Integration test: Lebanon vs Syria pipeline
============================================
Covers every stage in order:
  1. Tokenization
  2. Tree loading
  3. TED (Chawathe distance + similarity)
  4. Edit script (extraction + basic sanity)
  5. Patching  (apply + strict verification)
  6. Reconstruction (token values are joined back)

Run from the project root:
  cd src && python -m pytest ../tests/test_lebanon_syria.py -v
or:
  cd src && python -m unittest ../tests/test_lebanon_syria.py -v
"""

import sys
import os
import json
import unittest
from pathlib import Path

# Make the pipeline importable
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from pipeline.preprocess import tokenize
from pipeline.ted import (
    load_tree_json, build_ld_pairs, chawathe_distance,
    compute_similarity, extract_edit_script, _last_dp,
)
from pipeline.diff_script import generate_edit_script, save_edit_script
from pipeline.patch import apply_patch, save_patched_tree, verify_patch
from pipeline.reconstruct import tree_to_infobox_text

BASE_DIR = Path(__file__).resolve().parent.parent
TREES_DIR   = BASE_DIR / "data"  / "trees"
OUTPUTS_DIR = BASE_DIR / "outputs"

SOURCE = "Lebanon"
TARGET = "Syria"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Tokenization
# ─────────────────────────────────────────────────────────────────────────────
class TestTokenize(unittest.TestCase):

    def test_simple_sentence(self):
        self.assertEqual(tokenize("I like data processing"),
                         ["I", "like", "data", "processing"])

    def test_single_word(self):
        self.assertEqual(tokenize("Beirut"), ["Beirut"])

    def test_two_words(self):
        self.assertEqual(tokenize("Lebanese Republic"),
                         ["Lebanese", "Republic"])

    def test_coordinate_kept_intact(self):
        # Whitespace-only split: coordinate must not be shattered
        result = tokenize("33°50′N")
        self.assertEqual(result, ["33°50′N"])

    def test_empty_string(self):
        self.assertEqual(tokenize(""), [])

    def test_whitespace_only(self):
        self.assertEqual(tokenize("   "), [])

    def test_non_string(self):
        self.assertEqual(tokenize(None), [])
        self.assertEqual(tokenize(42),   [])


# ─────────────────────────────────────────────────────────────────────────────
# 2. Tree loading
# ─────────────────────────────────────────────────────────────────────────────
class TestTreeLoading(unittest.TestCase):

    def setUp(self):
        self.tree_lb = load_tree_json(SOURCE)
        self.tree_sy = load_tree_json(TARGET)

    def test_trees_loaded(self):
        self.assertIsInstance(self.tree_lb, dict)
        self.assertIsInstance(self.tree_sy, dict)

    def test_root_labels(self):
        self.assertEqual(self.tree_lb.get("label"), SOURCE)
        self.assertEqual(self.tree_sy.get("label"), TARGET)

    def test_has_children(self):
        self.assertGreater(len(self.tree_lb.get("children", [])), 0)
        self.assertGreater(len(self.tree_sy.get("children", [])), 0)

    def test_leaf_nodes_are_tokens(self):
        # Every grandchild (value/token node) must have label "token" or "value"
        for child in self.tree_lb["children"]:
            for grandchild in child.get("children", []):
                self.assertIn(grandchild["label"], ("token", "value"),
                              f"Unexpected leaf label: {grandchild['label']}")

    def test_ld_pairs_built(self):
        ld = build_ld_pairs(self.tree_lb)
        self.assertGreater(len(ld), 0)
        # Root is depth 0
        self.assertEqual(ld[0]["depth"], 0)
        self.assertEqual(ld[0]["label"], SOURCE)
        # All depths must be non-negative integers
        for node in ld:
            self.assertIsInstance(node["depth"], int)
            self.assertGreaterEqual(node["depth"], 0)


# ─────────────────────────────────────────────────────────────────────────────
# 3. TED — distance and similarity
# ─────────────────────────────────────────────────────────────────────────────
class TestTED(unittest.TestCase):

    def setUp(self):
        self.tree_lb = load_tree_json(SOURCE)
        self.tree_sy = load_tree_json(TARGET)
        self.distance = chawathe_distance(self.tree_lb, self.tree_sy)

    def test_distance_is_non_negative_int(self):
        self.assertIsInstance(self.distance, int)
        self.assertGreaterEqual(self.distance, 0)

    def test_distance_against_itself(self):
        # A tree compared to itself must have distance 0
        d = chawathe_distance(self.tree_lb, self.tree_lb)
        self.assertEqual(d, 0)

    def test_similarity_range(self):
        sim = compute_similarity(self.distance, self.tree_lb, self.tree_sy)
        self.assertGreaterEqual(sim, 0.0)
        self.assertLessEqual(sim, 1.0)

    def test_similarity_against_itself(self):
        d   = chawathe_distance(self.tree_lb, self.tree_lb)
        sim = compute_similarity(d, self.tree_lb, self.tree_lb)
        self.assertEqual(sim, 1.0)

    def test_last_dp_populated(self):
        # _last_dp must be populated after chawathe_distance
        self.assertIsNotNone(_last_dp["A"])
        self.assertIsNotNone(_last_dp["B"])
        self.assertIsNotNone(_last_dp["Dist"])
        self.assertEqual(_last_dp["n"], len(_last_dp["A"]))
        self.assertEqual(_last_dp["m"], len(_last_dp["B"]))


# ─────────────────────────────────────────────────────────────────────────────
# 4. Edit script
# ─────────────────────────────────────────────────────────────────────────────
class TestEditScript(unittest.TestCase):

    def setUp(self):
        self.tree_lb   = load_tree_json(SOURCE)
        self.tree_sy   = load_tree_json(TARGET)
        self.distance  = chawathe_distance(self.tree_lb, self.tree_sy)
        self.script    = extract_edit_script(self.tree_lb, self.tree_sy)

    def test_script_is_list(self):
        self.assertIsInstance(self.script, list)

    def test_empty_on_identity(self):
        # Comparing a tree with itself produces an empty edit script
        chawathe_distance(self.tree_lb, self.tree_lb)
        script = extract_edit_script(self.tree_lb, self.tree_lb)
        self.assertEqual(script, [])

    def test_op_types_valid(self):
        valid_ops = {"insert", "delete", "update"}
        for op in self.script:
            self.assertIn(op["op"], valid_ops,
                          f"Unknown op type: {op['op']}")

    def test_no_costless_updates(self):
        # Step 2(i): all update ops must have cost == 1
        for op in self.script:
            if op["op"] == "update":
                self.assertEqual(op["cost"], 1,
                                 f"Costless update leaked: {op}")

    def test_update_has_required_keys(self):
        for op in self.script:
            if op["op"] == "update":
                for key in ("a_index", "b_index", "from", "to", "cost"):
                    self.assertIn(key, op)

    def test_delete_has_required_keys(self):
        for op in self.script:
            if op["op"] == "delete":
                for key in ("a_index", "label", "depth"):
                    self.assertIn(key, op)

    def test_insert_has_required_keys(self):
        for op in self.script:
            if op["op"] == "insert":
                for key in ("b_index", "label", "depth", "position"):
                    self.assertIn(key, op)

    def test_script_saved_to_disk(self):
        save_edit_script(SOURCE, TARGET, self.script)
        path = OUTPUTS_DIR / "edit_scripts" / "lebanon_to_syria_edit_script.json"
        self.assertTrue(path.exists())
        with open(path, encoding="utf-8") as f:
            loaded = json.load(f)
        self.assertEqual(loaded, self.script)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Patching
# ─────────────────────────────────────────────────────────────────────────────
class TestPatch(unittest.TestCase):

    def setUp(self):
        # Run the full patch pipeline so files are on disk
        self.tree_lb    = load_tree_json(SOURCE)
        self.tree_sy    = load_tree_json(TARGET)
        self.distance   = chawathe_distance(self.tree_lb, self.tree_sy)
        self.script     = extract_edit_script(self.tree_lb, self.tree_sy)
        save_edit_script(SOURCE, TARGET, self.script)

        self.patched    = apply_patch(SOURCE, TARGET)
        save_patched_tree(SOURCE, TARGET, self.patched)

    def test_patched_tree_is_dict(self):
        self.assertIsInstance(self.patched, dict)

    def test_patched_root_label_is_target(self):
        self.assertEqual(self.patched.get("label"), TARGET)

    def test_patched_has_children(self):
        self.assertGreater(len(self.patched.get("children", [])), 0)

    def test_strict_match_with_target(self):
        """
        The gold-standard test: applying the edit script to the source tree
        must reproduce the target tree exactly (same fields, same tokens,
        same order).
        """
        result = verify_patch(SOURCE, TARGET)
        self.assertTrue(
            result["match"],
            f"Patch verification failed.\n"
            f"  patched root : {result['patched_root']}\n"
            f"  target root  : {result['target_root']}\n"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 6. Reconstruction
# ─────────────────────────────────────────────────────────────────────────────
class TestReconstruct(unittest.TestCase):

    def setUp(self):
        self.tree_sy = load_tree_json(TARGET)
        self.text    = tree_to_infobox_text(self.tree_sy)

    def test_starts_and_ends_with_infobox_markers(self):
        lines = self.text.strip().splitlines()
        self.assertTrue(lines[0].startswith("{{Infobox"))
        self.assertEqual(lines[-1], "}}")

    def test_fields_appear_as_pipe_lines(self):
        pipe_lines = [l for l in self.text.splitlines() if l.startswith("|")]
        self.assertGreater(len(pipe_lines), 0)

    def test_no_empty_pipe_values_for_text_fields(self):
        # Every field that has token children must appear with a non-blank value
        for child in self.tree_sy.get("children", []):
            first_leaf = (child.get("children") or [{}])[0]
            if first_leaf.get("label") == "token":
                field = child["label"]
                # Find the matching pipe line
                for line in self.text.splitlines():
                    if line.startswith(f"| {field} ="):
                        value_part = line.split("=", 1)[1].strip()
                        self.assertNotEqual(
                            value_part, "",
                            f"Field '{field}' has tokens but was reconstructed as empty"
                        )
                        break

    def test_patched_infobox_is_non_empty(self):
        # The patched (Lebanon → Syria) tree should also reconstruct cleanly
        patched_path = (
            OUTPUTS_DIR / "patched" /
            f"{SOURCE.lower()}_patched_to_{TARGET.lower()}.json"
        )
        if patched_path.exists():
            with open(patched_path, encoding="utf-8") as f:
                patched_tree = json.load(f)
            text = tree_to_infobox_text(patched_tree)
            pipe_lines = [l for l in text.splitlines() if l.startswith("|")]
            self.assertGreater(len(pipe_lines), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
