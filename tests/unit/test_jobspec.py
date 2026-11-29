import json

import pytest

from gpu_rich.jobspec import JobSpecError, build_spec, read_script_metadata

HEADER = '''# /// script
# requires-python = ">=3.11"
# dependencies = ["transformers", "datasets>=2"]
#
# [tool.gpu-rich]
# gpu = "T4"
# max_hours = 2
# outputs = ["out", "metrics.json"]
# include = ["data"]
# secrets = ["HF_TOKEN"]
# [tool.gpu-rich.env]
# WANDB_MODE = "offline"
# ///
print("hi")
'''


def test_reads_pep723_header(tmp_path):
    f = tmp_path / "train.py"
    f.write_text(HEADER)
    spec = build_spec(f)
    assert spec.kind == "script"
    assert spec.dependencies == ["transformers", "datasets>=2"]
    assert spec.requires_python == ">=3.11"
    assert (spec.gpu, spec.max_hours) == ("T4", 2.0)
    assert spec.outputs == ["out", "metrics.json"]
    assert spec.include == ["data"]
    assert spec.secrets == ["HF_TOKEN"]
    assert spec.env == {"WANDB_MODE": "offline"}


def test_flags_win_over_header(tmp_path):
    f = tmp_path / "train.py"
    f.write_text(HEADER)
    spec = build_spec(f, gpu="none", hours=0.5, outputs=["x"], env={"A": "1"}, args=["--epochs", "3"])
    assert (spec.gpu, spec.max_hours, spec.outputs) == ("none", 0.5, ["x"])
    assert spec.env == {"WANDB_MODE": "offline", "A": "1"}
    assert spec.args == ["--epochs", "3"]


def test_defaults_without_header(tmp_path):
    f = tmp_path / "plain.py"
    f.write_text("print(1)\n")
    spec = build_spec(f)
    assert (spec.gpu, spec.max_hours, spec.outputs, spec.dependencies) == (None, 1.0, ["outputs"], [])
    assert read_script_metadata("print(1)") == {}


def test_notebook_metadata(tmp_path):
    f = tmp_path / "nb.ipynb"
    f.write_text(json.dumps({"cells": [], "metadata": {"gpu-rich": {"gpu": "T4", "max_hours": 3,
                 "dependencies": ["peft"], "bogus": 1}}, "nbformat": 4, "nbformat_minor": 5}))
    spec = build_spec(f)
    assert (spec.kind, spec.gpu, spec.max_hours, spec.dependencies) == ("notebook", "T4", 3.0, ["peft"])


@pytest.mark.parametrize("name,body,msg", [
    ("a.txt", "x", "Unsupported file type"),
    ("bad.py", "# /// script\n# dependencies = [\n# ///\n", "not valid TOML"),
    ("unk.py", "# /// script\n# [tool.gpu-rich]\n# gpus = 2\n# ///\n", "Unknown keys"),
    ("neg.py", "# /// script\n# [tool.gpu-rich]\n# max_hours = 0\n# ///\n", "greater than 0"),
    ("nb.ipynb", "{not json", "not a valid notebook"),
])
def test_errors(tmp_path, name, body, msg):
    f = tmp_path / name
    f.write_text(body)
    with pytest.raises(JobSpecError, match=msg):
        build_spec(f)


def test_missing_file(tmp_path):
    with pytest.raises(JobSpecError, match="File not found"):
        build_spec(tmp_path / "nope.py")
