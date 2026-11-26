"""Pinned SGLang multimodal compatibility fixes.

Logprob clamp: https://github.com/sgl-project/sglang/pull/14414
Image placeholders occupy the range above the supported Qwen vocabulary.
"""
import hashlib
import importlib.metadata
import importlib.util
from pathlib import Path

ORIGINAL_HASH = 'b7e01020f934cfe4682c84f41e0bca546917f8357f349d2afcaab0c079c8c1cb'
PATCHED_HASH = 'b959db33de270b7f650f2a8adabb649e00e57af1ef7cf77b54d8f0f2499bef06'
OLD = '            extend_input_logprob_token_ids = torch.tensor(\n                extend_input_logprob_token_ids\n            )'
NEW = '            extend_input_logprob_token_ids = torch.tensor(\n                extend_input_logprob_token_ids\n            )\n            extend_input_logprob_token_ids.clamp_(0, self.model_config.vocab_size - 1)'


def patch_source(source):
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest == PATCHED_HASH:
        return source
    if digest != ORIGINAL_HASH:
        raise RuntimeError('Unrecognized SGLang schedule_batch source; compatibility review required')
    result = source.replace(OLD, NEW).replace(
        'self.pad_value = self.hash % (1 << 30)',
        'self.pad_value = 1_000_000 + self.hash % (1 << 30)')
    assert hashlib.sha256(result.encode()).hexdigest() == PATCHED_HASH
    return result


def ensure_compatibility(check_only=False):
    if importlib.metadata.version('sglang') != '0.5.6':
        raise RuntimeError('Compatibility fixes require SGLang 0.5.6')
    root = Path(importlib.util.find_spec('sglang').origin).parent
    path = root/'srt/managers/schedule_batch.py'
    source = path.read_text()
    updated = patch_source(source)
    if check_only and source != updated:
        raise RuntimeError('SGLang compatibility fixes missing; run scripts/setup.sh')
    if source != updated:
        from ssr.common.io import atomic_write_bytes
        atomic_write_bytes(path, updated.encode())


if __name__ == '__main__':
    ensure_compatibility()
