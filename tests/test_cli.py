from __future__ import annotations

import json

from asciigpt.cli import main


def _run(pipeline_config, *args: str) -> int:
    return main(
        [
            "--config",
            str(pipeline_config.config_path),
            "--repo-root",
            str(pipeline_config.repo_root),
            *args,
        ]
    )


def test_cli_converters_lists_configured_types(pipeline_config, capsys):
    assert _run(pipeline_config, "converters") == 0
    out = capsys.readouterr().out
    assert "classic_test" in out and "lineart_test" in out


def test_cli_status_reports_empty_state(pipeline_config, capsys):
    assert _run(pipeline_config, "status") == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dataset"]["total"] == 0


def test_cli_full_cycle(pipeline_config, capsys):
    assert _run(pipeline_config, "generate", "--no-vlm") == 0
    capsys.readouterr()
    assert _run(pipeline_config, "validate") == 0
    capsys.readouterr()
    assert _run(pipeline_config, "export") == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["total"] == 2


def test_cli_caption_prints_resolved_captions(pipeline_config, capsys):
    assert _run(pipeline_config, "caption", "--category", "general_object") == 0
    out = capsys.readouterr().out
    assert "object_gradient" in out
    assert "gradient" in out.lower()


def test_cli_review_writes_html(pipeline_config, capsys):
    _run(pipeline_config, "generate", "--no-vlm")
    _run(pipeline_config, "validate")
    capsys.readouterr()
    assert _run(pipeline_config, "review") == 0
    page = pipeline_config.path("paths.reports") / "review.html"
    assert page.exists()
    html = page.read_text()
    assert "object_" in html and "lineart_" in html


def test_cli_unknown_category_fails(pipeline_config):
    assert _run(pipeline_config, "generate", "--category", "nope") == 1
