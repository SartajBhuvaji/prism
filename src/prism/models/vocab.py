"""Token vocabulary for generative retrieval over semantic IDs.

Layout, as in TIGER: padding and end-of-sequence first, then one token per user bucket (user IDs
are hashed into a fixed number of buckets), then one block of codes per semantic-ID level. The
same code value at different levels gets different tokens, so the model always knows which level
it is generating.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

PAD = 0
EOS = 1


@dataclass(frozen=True)
class SIDVocab:
    levels: int  # tokens per item, including the uniqueness code
    codebook_size: int  # codes per level
    user_buckets: int = 2000

    @property
    def user_offset(self) -> int:
        return 2

    @property
    def code_offset(self) -> int:
        return self.user_offset + self.user_buckets

    @property
    def size(self) -> int:
        return self.code_offset + self.levels * self.codebook_size

    def user_token(self, user: str) -> int:
        digest = hashlib.blake2b(user.encode(), digest_size=8).digest()
        return self.user_offset + int.from_bytes(digest, "big") % self.user_buckets

    def item_tokens(self, sid: Sequence[int]) -> list[int]:
        if len(sid) != self.levels:
            raise ValueError(f"expected {self.levels} codes, got {len(sid)}")
        tokens = []
        for level, code in enumerate(sid):
            if not 0 <= code < self.codebook_size:
                raise ValueError(
                    f"code {code} at level {level} is outside 0..{self.codebook_size - 1}"
                )
            tokens.append(self.code_offset + level * self.codebook_size + int(code))
        return tokens

    def level_tokens(self, level: int) -> range:
        start = self.code_offset + level * self.codebook_size
        return range(start, start + self.codebook_size)

    def decode(self, tokens: Sequence[int]) -> tuple[int, ...] | None:
        """Codes for one generated item, or None if a token is at the wrong level."""
        if len(tokens) != self.levels:
            return None
        codes = []
        for level, token in enumerate(tokens):
            code = token - self.code_offset - level * self.codebook_size
            if not 0 <= code < self.codebook_size:
                return None
            codes.append(code)
        return tuple(codes)
