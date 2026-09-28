from pathlib import Path

from bout_control.workspace import prepare_run_directory, update_bout_options


def test_prepare_and_update_input(tmp_path: Path):
    template = tmp_path / "template.inp"
    template.write_text("nout = 10\n\n[mesh]\nnx = 8\nnz = 8\n", encoding="utf-8")
    run = prepare_run_directory(template, tmp_path / "runs", "case")
    update_bout_options(run / "BOUT.inp", {"": {"nout": 20}, "mesh": {"nx": 16}})
    text = (run / "BOUT.inp").read_text(encoding="utf-8")
    assert "nout = 20" in text
    assert "nx = 16" in text
    assert "nz = 8" in text
