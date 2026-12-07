"""统一词表：图像码与文本码共用同一段码字，模态靠位置与边界标记区分。

词表布局::

    [0, n_image)                共享码本，图像块与文本块都用这段码字
    n_image + 0                 BOS
    n_image + 1                 SEP，段与段的分隔
    n_image + 2                 EOS，整条序列结束
    n_image + 3                 PAD，补齐用，不参与损失
    n_image + 4                 IMG_START，图像段开始
    n_image + 5                 IMG_END，图像段结束
    n_image + 6 …               GRID，码网格尺寸标记，每种比例桶一个
    …                           LEVEL，残差级标记，每级一个
    …                           TAG，标签词表

图像段按残差级分层排布，三级残差的序列形态::

    T2I  [BOS, 标签…, SEP, IMG_START, GRID,
          LEVEL1, 一级码…, LEVEL2, 二级码…, LEVEL3, 三级码…, IMG_END, EOS]

一级码解出结构与主色，二级补轮廓与中等尺度纹理，三级补高频细节。按层排列而非按位置
排列，生成时可以在任意一级截断，用前 k 级解码出对应的保真度。

四种任务的序列形态::

    T2T  [BOS, 文本…, SEP, 文本…, EOS]
    T2I  [BOS, 文本…, SEP, IMG_START, GRID, LEVEL1, 码…, LEVEL2, 码…, LEVEL3, 码…, IMG_END, EOS]
    I2T  [BOS, IMG_START, GRID, LEVEL1, 码…, LEVEL2, 码…, LEVEL3, 码…, IMG_END, SEP, 文本…, EOS]
    I2I  [BOS, IMG_START, GRID, 码…, IMG_END, SEP, 文本…, SEP, IMG_START, GRID, 码…, IMG_END, EOS]

模态不靠专属嵌入区分，只靠 IMG_START 与 IMG_END 划定图像段的边界，这是交错序列
能够连续生成的前提。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenLayout:
    n_image: int
    n_tag: int = 0
    n_grid: int = 4
    n_stage: int = 3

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
    def img_start(self) -> int:
        return self.n_image + 4

    @property
    def img_end(self) -> int:
        return self.n_image + 5

    @property
    def n_special(self) -> int:
        """码字之后的固定标记数量，即 BOS 到 LEVEL 的占用。"""
        return 6 + self.n_grid + self.n_stage

    def grid_id(self, index: int) -> int:
        if not 0 <= index < self.n_grid:
            raise IndexError(f"网格标记下标 {index} 超出范围 0…{self.n_grid - 1}")
        return self.n_image + 6 + index

    def level_id(self, index: int) -> int:
        if not 0 <= index < self.n_stage:
            raise IndexError(f"残差级下标 {index} 超出范围 0…{self.n_stage - 1}")
        return self.n_image + 6 + self.n_grid + index

    def tag_id(self, index: int) -> int:
        return self.n_image + self.n_special + index

    @property
    def vocab_size(self) -> int:
        return self.n_image + self.n_special + self.n_tag

    def is_code(self, token: int) -> bool:
        return 0 <= token < self.n_image
