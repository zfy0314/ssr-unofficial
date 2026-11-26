"""Reasoning library and tool prompting.

reasoning_library.json contains six plain-text candidates and expected_actions
metadata. The metadata describes intent; it does not force a tool. --library
replaces the entries object, and descriptions in reasoning_instructions.txt are
rebuilt from those entries. Scoring uses JSON insertion order for tie-breaking;
the prompt lists descriptions by ID. tokenize_library adds thinking delimiters.
system_prompt.txt supplies the tool/answer schema; --system-prompt overrides the
complete rendered prompt. The asset checksum test protects the default text.
summary_prompts.json supplies optional page summarization; provenance.json records
packaged library and prompt hashes. These assets are packaged with the wheel.
"""
from importlib.resources import files
import json


def asset(name):
    return files("ssr").joinpath("assets", name)


from .common.library import load_entries, tokenize_entries, descriptions as library_descriptions


def load_library(path=None):
    return load_entries(path or asset('reasoning_library.json'))


def render_system_prompt(entries):
    # Prompt descriptions are listed by ID; scoring retains JSON
    # insertion order, which also determines the first-maximum tie break.
    descriptions = library_descriptions(entries)
    prefix = asset("reasoning_instructions.txt").read_text().format(
        num_candidates=len(entries), reasoning_library="\n".join(descriptions))
    return prefix + asset("system_prompt.txt").read_text()


def tokenize_library(entries, tokenizer):
    return list(tokenize_entries(entries, tokenizer).values())
