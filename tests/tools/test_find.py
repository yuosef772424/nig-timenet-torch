"""tools.find: the best card for some words, the importers of a module, the test files of a change."""

import subprocess

import pytest

from tools import find


@pytest.fixture
def repo(tmp_path):
    files = {
        "src/pkg/__init__.py": "",
        "src/pkg/ranks.py": '"""PURPOSE: Average ranks of a vector.\nTAGS: rank, spearman\nPITFALLS: none\n"""\n',
        "src/pkg/book.py": '"""PURPOSE: A daily book that uses ranks.\nTAGS: book, costs\nPITFALLS: none\n"""\n'
                           "from pkg import ranks\n",
        "lab/look.py": '"""A look at spearman."""\nimport pkg.ranks as r\n',
        "tools/other.py": '"""Nothing."""\n',
        "tests/test_ranks.py": "from pkg.ranks import x\n",
        "tests/test_book.py": "from pkg import book\n",
        "tests/helpers.py": "import pkg.ranks\n",
    }
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    return tmp_path


def test_search_puts_the_module_named_by_the_words_first(repo):
    hits = [rel for rel, _ in find.search(repo, ["spearman", "ranks"])]
    assert hits == ["src/pkg/ranks.py", "lab/look.py", "src/pkg/book.py"]           # equal scores: by path
    assert find.search(repo, ["costs"]) == [("src/pkg/book.py", "A daily book that uses ranks.")]
    assert find.search(repo, ["zebra"]) == []


def test_users_and_tests_follow_both_import_forms(repo):
    assert find.users(repo, ["src/pkg/ranks.py"], ("src", "lab", "tools", "tests")) == [
        "src/pkg/book.py", "lab/look.py", "tests/helpers.py", "tests/test_ranks.py"]
    assert find.tests_for(repo, ["src/pkg/ranks.py", "tests/test_book.py"]) == ["tests/test_book.py",
                                                                              "tests/test_ranks.py"]


def test_changed_sees_committed_uncommitted_and_new_files(repo, capsys):
    def vcs(*args):
        subprocess.run(["git", "-C", str(repo), "-c", "user.email=a@b", "-c", "user.name=t", "-c",
                        "commit.gpgsign=false", *args], check=True, capture_output=True)

    vcs("init", "-q", "-b", "main")
    vcs("add", "-A")
    vcs("commit", "-qm", "start")
    vcs("checkout", "-qb", "work")
    (repo / "src/pkg/book.py").write_text("x = 1\n")
    vcs("commit", "-qam", "book")
    (repo / "tools/other.py").write_text("y = 1\n")
    (repo / "lab/new.py").write_text("z = 1\n")
    assert find.changed(repo, "main") == ["lab/new.py", "src/pkg/book.py", "tools/other.py"]
    assert find.main(["--tests", "--base", "main"], root=repo) == 0
    assert capsys.readouterr().out == "pytest -q tests/test_book.py\n"


def test_the_command_refuses_a_missing_file_and_an_empty_question(repo):
    for argv in ([], ["--users"], ["--users", "src/pkg/no.py"]):
        with pytest.raises(SystemExit):
            find.main(argv, root=repo)
