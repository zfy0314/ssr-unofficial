import json
from pathlib import Path


def load_entries(path, *, allow_bare=False):
    data = json.loads(Path(path).read_text())
    entries = data.get('entries') or (data if allow_bare else {})
    if not isinstance(entries, dict) or not entries:
        raise ValueError('Library must have a nonempty entries object')
    for key, entry in entries.items():
        if not isinstance(entry.get('text'), str) or not entry['text'].strip():
            raise ValueError(f'Empty reasoning candidate: {key}')
        if any(tag in entry['text'] for tag in ('<thinking>', '</thinking>', '<tool_call>', '<answer>')):
            raise ValueError('Library entries must be plain reasoning text, without delimiters')
    return entries


def tokenize_entries(entries, tokenizer, *, sort_keys=False, tag='thinking', check_roundtrip=False):
    result = {}
    for key in sorted(entries) if sort_keys else entries:
        text = entries[key]['text'].strip()
        if not text:
            raise ValueError(f'Empty reasoning candidate: {key}')
        wrapped = f'<{tag}>{text}</{tag}>'
        ids = tokenizer.encode(wrapped, add_special_tokens=False)
        if check_roundtrip and tokenizer.decode(ids, skip_special_tokens=False) != wrapped:
            raise RuntimeError(f'tokenizer round-trip mismatch for {key}')
        result[key] = ids
    return result


def descriptions(entries, *, include_actions=True, omit_empty_actions=False, strip_text=True):
    lines = []
    for index, (_, entry) in enumerate(sorted(entries.items())):
        text = entry['text'].strip() if strip_text else entry['text']
        line = f'[{index}] "{text}"'
        actions = entry.get('expected_actions') or []
        if include_actions and (actions or not omit_empty_actions):
            line += f'  (expected action: {", ".join(actions)})'
        lines.append(line)
    return lines
