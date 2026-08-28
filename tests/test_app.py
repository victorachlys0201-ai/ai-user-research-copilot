import os
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AppRenderingTests(unittest.TestCase):
    def test_home_renders_when_api_key_is_present(self) -> None:
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-only-key"}):
            app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=45)

        self.assertFalse(app.exception)
        self.assertEqual(app.success[0].value, "DeepSeek 已连接")

    def test_all_navigation_pages_render_without_live_calls(self) -> None:
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-only-key"}):
            app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=45)
            for page in ["访谈分析", "标准需求库", "研究问答", "质量与迭代"]:
                app.sidebar.radio[0].set_value(page)
                app.run(timeout=45)
                self.assertFalse(app.exception, page)


if __name__ == "__main__":
    unittest.main()
