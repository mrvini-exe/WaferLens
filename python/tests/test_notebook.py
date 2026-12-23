"""The Colab notebook is code too: check it against the real command lines."""

import ast
import json
import zipfile
from pathlib import Path

import pytest

from waferlens import evaluate, explain, export, prepare, train

NOTEBOOK = Path(__file__).parents[2] / "notebooks/train_colab.ipynb"
PARSERS = {m.__name__.split(".")[-1]: m.build_parser for m in (prepare, train, evaluate, explain, export)}


@pytest.fixture(scope="module")
def code_cells():
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def stage_calls(code_cells):
    for source in code_cells:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "stage":
                yield [a.value if isinstance(a, ast.Constant) else "1" for a in node.args]


def test_every_stage_runs_once_and_in_order(code_cells):
    names = [call[0] for call in stage_calls(code_cells)]
    assert list(dict.fromkeys(names)) == ["prepare", "train", "evaluate", "explain", "export"]


def test_stage_arguments_are_accepted_by_the_real_parsers(code_cells):
    for name, *arguments in stage_calls(code_cells):
        PARSERS[name]().parse_args(arguments)


@pytest.mark.parametrize("prefix", ["", "WaferLens/", "WaferLens-main/"])
def test_uploaded_zip_works_with_or_without_a_top_folder(code_cells, tmp_path, prefix):
    source = next(c for c in code_cells if "def unpack_code" in c)
    tree = ast.parse(source)
    wanted = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    names = {}
    exec(compile(ast.Module(wanted, []), "cell", "exec"), names)
    with zipfile.ZipFile(tmp_path / "src.zip", "w") as bundle:
        bundle.writestr(f"{prefix}python/src/waferlens/__init__.py", "")
        bundle.writestr(f"{prefix}CLAUDE.md", "")
    names["unpack_code"](tmp_path / "src.zip", tmp_path / "root")
    assert (tmp_path / "root/python/src/waferlens/__init__.py").is_file()


def test_notebook_has_no_saved_output():
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        assert not cell.get("outputs")


def test_smoke_mode_is_off_by_default(code_cells):
    assert any("SMOKE_TEST = False" in c for c in code_cells)
