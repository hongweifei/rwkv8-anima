"""分片整理：比例保持与极端宽高比的丢弃。"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from PIL import Image

from anima.data.prepare import prepare_zip_shard


def _make_zip(path: Path, items: dict[str, tuple[int, int]]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for stem, (width, height) in items.items():
            buffer = io.BytesIO()
            Image.new("RGB", (width, height), color=(30, 60, 90)).save(buffer, format="PNG")
            archive.writestr(f"{stem}.png", buffer.getvalue())
            archive.writestr(f"{stem}.txt", "1girl, solo")


def test_prepare_keeps_aspect_and_drops_extreme_wide(tmp_path: Path) -> None:
    archive = tmp_path / "shard.zip"
    _make_zip(archive, {"normal": (800, 600), "banner": (3000, 600)})
    out = tmp_path / "dataset"
    added = prepare_zip_shard(archive, out, long_side=576, min_short_side=288)

    assert added == 1
    rows = [json.loads(line) for line in (out / "tags.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["post_id"] for row in rows] == ["normal"]
    assert rows[0]["size"] == [576, 432]
    assert sorted(path.stem for path in (out / "images").iterdir()) == ["normal"]
