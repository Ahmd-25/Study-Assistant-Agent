"""Unit & integration tests for StudyPilot core tools, RAG pipeline, and safety gates.
Compatible with both `python -m unittest` and `pytest`.
"""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from studypilot.rag_pipeline import build_chunk_records, load_pdf_documents, retrieve_course_material
from studypilot.tools import grade_calculator_fn, make_study_plan_fn, save_study_plan_fn


class TestStudyPilot(unittest.TestCase):
    def test_knowledge_base_has_at_least_10_pdfs(self):
        pdfs = list((ROOT / "knowledge_base").glob("*.pdf"))
        self.assertGreaterEqual(len(pdfs), 10)

    def test_pdf_loading_and_chunking(self):
        pages = load_pdf_documents(ROOT / "knowledge_base")
        self.assertGreaterEqual(len(pages), 12)
        chunks = build_chunk_records(ROOT / "knowledge_base")
        self.assertGreaterEqual(len(chunks), 24)
        self.assertTrue(all(len(c["content"]) <= 850 for c in chunks))

    def test_rag_retrieval_cites_correct_document(self):
        res = retrieve_course_material("How does PWM duty cycle and prescaler work?", k=4)
        self.assertTrue(res.found)
        self.assertEqual(len(res.results), 4)
        sources = [c.source for c in res.results]
        self.assertIn("ES_L03_Timers_Counters_PWM.pdf", sources)

    def test_rag_empty_query_handled_gracefully(self):
        res = retrieve_course_material("   ")
        self.assertFalse(res.found)
        self.assertIn("empty", res.message.lower())

    def test_make_study_plan_structure(self):
        plan = make_study_plan_fn(
            course_name="Embedded Systems",
            topics=["GPIO", "Timers & PWM", "Interrupts", "UART/SPI/I2C"],
            days=3,
            hours_per_day=3.0,
        )
        self.assertEqual(plan.total_days, 3)
        self.assertEqual(plan.total_hours, 9.0)
        self.assertEqual(len(plan.schedule), 3)
        self.assertTrue(plan.schedule[-1].focus.startswith("Full Revision"))

    def test_grade_calculator_achievable_and_unreachable(self):
        ok = grade_calculator_fn(current_score=44, current_weight=60, remaining_weight=40, target_grade=80)
        self.assertTrue(ok.achievable)
        self.assertEqual(ok.required_marks_remaining, 36.0)
        self.assertEqual(ok.required_percentage_on_remaining, 90.0)

        impossible = grade_calculator_fn(current_score=35, current_weight=60, remaining_weight=40, target_grade=90)
        self.assertFalse(impossible.achievable)
        self.assertEqual(impossible.max_possible_grade, 75.0)

    def test_grade_calculator_invalid_input_raises(self):
        with self.assertRaises(ValueError):
            grade_calculator_fn(current_score=70, current_weight=60, remaining_weight=40, target_grade=85)

    def test_save_study_plan_requires_human_confirmation(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            blocked = save_study_plan_fn("test_plan.md", "Day 1: Study Timers and PWM", confirmed=False, outputs_dir=tmp_path)
            self.assertFalse(blocked.saved)
            self.assertIn("CONFIRMATION_REQUIRED", blocked.message)

            approved = save_study_plan_fn("test_plan.md", "Day 1: Study Timers and PWM", confirmed=True, outputs_dir=tmp_path)
            self.assertTrue(approved.saved)
            self.assertTrue((tmp_path / "test_plan.md").exists())


if __name__ == "__main__":
    unittest.main()
