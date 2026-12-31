from pathlib import Path

from app.ingest.stories import find_stories


def write(root: Path, name: str, text: str = "Some text.") -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_finds_only_stories_in_order(tmp_path: Path) -> None:
    write(tmp_path, "plot10/m1/simulation1/baseline.txt")
    write(tmp_path, "plot2/m1/simulation1/free_indirect_discourse.txt")
    write(tmp_path, "plot2/m1/simulation1/baseline.txt", "### The Chair\n\nIt burned.")
    for ignored in (
        "plot2/plot.txt",
        "plot2/m1/simulation1/prompt.txt",
        "plot2/m1/simulation1/model_name.txt",
        "plot2/m1/run_1/baseline.txt",
        "run_1/m1/simulation1/baseline.txt",
    ):
        write(tmp_path, ignored)

    stories = find_stories(tmp_path)
    assert [story.title for story in stories] == [
        "The Chair · Plot 2 · m1 · sim 1 · baseline",
        "Plot 2 · m1 · sim 1 · fid",
        "Plot 10 · m1 · sim 1 · baseline",
    ]
    assert stories[0].metadata == {"plot": 2, "model": "m1", "sim": 1, "condition": "baseline"}
    assert stories[0].filename == "plot2/m1/simulation1/baseline.txt"
    assert stories[0].chunks == 1


def test_filters(tmp_path: Path) -> None:
    for plot in (1, 2):
        for model in ("a", "b"):
            write(tmp_path, f"plot{plot}/{model}/simulation1/baseline.txt")
    [story] = find_stories(tmp_path, models={"b"}, plots={2})
    assert story.metadata["plot"] == 2
    assert story.metadata["model"] == "b"
    assert find_stories(tmp_path, plots={3}) == []
