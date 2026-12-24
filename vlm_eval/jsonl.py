"""JSON Lines files: one JSON object per line."""
import json
from pathlib import Path


def line(row):
    return json.dumps(row, ensure_ascii=False) + "\n"


def complete(path):
    """The text of a file up to its last complete line. A program that is killed while it adds a row leaves half of
    one, and a reader can meet a row that is still being written."""
    text = Path(path).read_text() if Path(path).exists() else ""
    return text[:text.rfind("\n") + 1]


def read(path):
    """The rows of a file."""
    return [json.loads(row) for row in complete(path).split("\n") if row]


def repair(path):
    """Cut off half a row at the end, so that the next row gets a line of its own."""
    if Path(path).exists():
        Path(path).write_text(complete(path))


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line(row) for row in rows))


def append(path, row):
    with Path(path).open("a") as file:
        file.write(line(row))
