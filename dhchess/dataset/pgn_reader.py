"""Stream games from .pgn and .pgn.zst files without unpacking them."""

from __future__ import annotations

import io
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

import chess.pgn
import zstandard


@contextmanager
def open_pgn(path: str | Path) -> Iterator[TextIO]:
    path = Path(path)
    with path.open("rb") as raw:
        if path.suffix == ".zst":
            dctx = zstandard.ZstdDecompressor()
            stream = dctx.stream_reader(raw)
        else:
            stream = raw
        yield io.TextIOWrapper(stream, encoding="utf-8", errors = "replace")



def game_id_from_site(site: str) -> str:
    parts = site.split("/")
    return parts[-1] if parts[-1] != "" else parts[-2]


def iter_headers(handle: TextIO) -> Iterator[chess.pgn.Headers]:
    while (header := chess.pgn.read_headers(handle)) is not None:
        yield header

