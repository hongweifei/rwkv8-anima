"""词表布局：图像离散码在前，特殊符号居中，标签词在后。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenLayout:
    """一条训练序列的结构为 [BOS, 标签…, SEP, 图像码…, EOS]。"""

    n_image: int
    n_tag: int

    @property
    def bos(self) -> int:
        return self.n_image

    @property
    def sep(self) -> int:
        return self.n_image + 1

    @property
    def eos(self) -> int:
        return self.n_image + 2

    @property
    def pad(self) -> int:
        return self.n_image + 3

    @property
    def vocab_size(self) -> int:
        return self.n_image + 4 + self.n_tag

    def tag_id(self, index: int) -> int:
        return self.n_image + 4 + index
