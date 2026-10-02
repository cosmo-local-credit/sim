from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class StreamlitAppTest(unittest.TestCase):
    def test_mobile_layout_contract_is_present(self) -> None:
        source = (ROOT / "app.py").read_text(encoding="utf-8")

        self.assertIn("@media (max-width: 640px)", source)
        self.assertIn('min-height: 44px', source)
        self.assertIn('data-testid="stSidebar"', source)
        self.assertIn('class="clc-scroll-surface"', source)
        self.assertIn('overflow-x: auto', source)

    def test_app_renders_without_streamlit_exceptions(self) -> None:
        app = AppTest.from_file(ROOT / "app.py", default_timeout=30)

        app.run()

        self.assertEqual(len(app.tabs), 12)
        self.assertEqual(list(app.exception), [])
        scenario = next(widget for widget in app.selectbox if widget.label == "Scenario")
        self.assertEqual(scenario.value, "sarafu_engine_validation")
        self.assertIn("bond_issuer_frontier", scenario.options)
        treatment = next(
            widget for widget in app.selectbox if widget.label == "Research treatment preset"
        )
        self.assertEqual(treatment.value, "cpp_single_pool_v1")
        self.assertTrue(any(option.startswith("cpp_federated_routed_v1") for option in treatment.options))

        scenario.select("bond_issuer_frontier").run()
        self.assertEqual(list(app.exception), [])


if __name__ == "__main__":
    unittest.main()
