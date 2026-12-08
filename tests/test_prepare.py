"""分片整理：比例保持，只跳过超出比例桶覆盖范围的图。"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from PIL import Image

from anima.data.prepare import MAX_ASPECT, prepare_zip_shard


def _make_zip(path: Path, items: dict[str, tuple[int, int]]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for stem, (width, height) in items.items():
            buffer = io.BytesIO()
            Image.new("RGB", (width, height), color=(30, 60, 90)).save(buffer, format="PNG")
            archive.writestr(f"{stem}.png", buffer.getvalue())
            archive.writestr(f"{stem}.txt", "1girl, solo")


def test_prepare_keeps_aspect_and_drops_beyond_max_aspect(tmp_path: Path) -> None:
    archive = tmp_path / "shard.zip"
    # 800x600 是 4:3，3000x600 是 5:1，后者超出比例桶覆盖范围
    _make_zip(archive, {"normal": (800, 600), "banner": (3000, 600), "wide4": (2304, 576)})
    out = tmp_path / "dataset"
    added = prepare_zip_shard(archive, out, long_side=576)

    assert added == 2
    rows = [json.loads(line) for line in (out / "tags.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["post_id"] for row in rows] == ["normal", "wide4"]
    sizes = {row["post_id"]: row["size"] for row in rows}
    assert sizes["normal"] == [576, 432]
    # 恰好达到上限的 4:1 保留，比例交给训练阶段的比例桶裁切
    assert max(sizes["wide4"]) / min(sizes["wide4"]) == MAX_ASPECT
    assert sorted(path.stem for path in (out / "images").iterdir()) == ["normal", "wide4"]
