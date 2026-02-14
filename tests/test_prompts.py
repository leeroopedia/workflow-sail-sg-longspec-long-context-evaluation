"""Tests for prompt formatting utilities."""

import pytest
from src.data.prompts import (
    LONGBENCH_PROMPTS,
    format_aime_prompt,
    format_longbench_prompt,
)


class TestLongBenchPrompts:
    def test_all_tasks_have_templates(self):
        expected_tasks = {"gov_report", "qmsum", "multi_news", "lcc", "repobench-p"}
        assert set(LONGBENCH_PROMPTS.keys()) == expected_tasks

    def test_gov_report_formatting(self):
        result = format_longbench_prompt("gov_report", context="Test report content")
        assert "Test report content" in result
        assert "summary" in result.lower()

    def test_qmsum_formatting(self):
        result = format_longbench_prompt(
            "qmsum", context="Meeting transcript", input_text="What was decided?"
        )
        assert "Meeting transcript" in result
        assert "What was decided?" in result

    def test_lcc_formatting(self):
        result = format_longbench_prompt("lcc", context="def hello():\n    pass")
        assert "def hello():" in result

    def test_unknown_task_raises(self):
        with pytest.raises(ValueError, match="Unknown LongBench task"):
            format_longbench_prompt("nonexistent_task", context="test")


class TestAIMEPrompts:
    def test_basic_formatting(self):
        result = format_aime_prompt("Find the value of x.")
        assert "Find the value of x." in result
        assert "<|im_start|>" in result
        assert "<|im_end|>" in result

    def test_contains_system_prompt(self):
        result = format_aime_prompt("Test problem")
        assert "system" in result
        assert "helpful assistant" in result


class TestModelRegistry:
    def test_known_models(self):
        from src.data.model_registry import get_model_config

        config = get_model_config("vicuna7b")
        assert config.family == "llama"
        assert "vicuna" in config.target

        config = get_model_config("qwq")
        assert config.family == "qwen2"
        assert "QwQ" in config.target

    def test_unknown_model_raises(self):
        from src.data.model_registry import get_model_config

        with pytest.raises(ValueError, match="Unknown model"):
            get_model_config("nonexistent_model")
