"""The README and the guide show code that runs and commands that exist."""

import re
import shlex
from pathlib import Path

import pytest
from test_importers import log, sample

from heldfixed import Episode
from heldfixed.cli import _parser

DOCUMENTS = ["README.md", "docs/guide.md"]


def blocks(name, language):
    text = (Path(__file__).parents[1] / name).read_text()
    found = re.findall(rf"```{language}\n(.*?)```", text, flags=re.S)
    assert found
    return "\n".join(found)


class Shop:
    """The test environment that the documents leave to the reader."""

    cost, seconds, model_calls = 0.001, 1.0, 2

    def __init__(self):
        self.log, self.calls, self.messages = [], [], []


@pytest.mark.parametrize("name", DOCUMENTS)
def test_the_python_runs(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log(tmp_path / "logs" / "today", "one.json", [sample("a", 1)])
    readers = {
        "Shop": Shop,
        "my_agent": lambda text, shop: "It is refunded.",
        "my_workflow": lambda text, shop: "I can refund it for 30 days.",
        "workflow": lambda tasks, trial: [Episode(t.id, reply="No.", actions=[]) for t in tasks],
        "ask_model": lambda text, reply: True,
    }
    exec(compile(blocks(name, "python"), name, "exec"), readers)


@pytest.mark.parametrize("name", DOCUMENTS)
def test_the_commands_exist(name):
    commands = re.findall(r"^heldfixed .*", blocks(name, "bash"), flags=re.M)
    assert commands
    for command in commands:
        _parser().parse_args(shlex.split(command, comments=True)[1:])


def test_the_readme_has_no_relative_links():
    """PyPI shows the README without the files beside it."""
    text = (Path(__file__).parents[1] / "README.md").read_text()
    links = re.findall(r"\]\(([^)]*)\)", text)
    images = re.findall(r'(?:src|srcset|href)="([^"]*)"', text)
    assert links and images
    assert [x for x in links + images if not x.startswith(("https://", "http://", "#"))] == []


def test_the_readme_shows_images_that_exist():
    """They load from the main branch, so a wrong name would show only after a merge."""
    root = Path(__file__).parents[1]
    main = "https://raw.githubusercontent.com/slavadubrov/heldfixed/main/"
    images = re.findall(r'(?:src|srcset)="([^"]*)"', (root / "README.md").read_text())
    assert [image for image in images if not (root / image.removeprefix(main)).is_file()] == []
