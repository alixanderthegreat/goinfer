"""Write testdata/chat_think_goldens/qwen4.json: the Qwen4 chat protocol rendered by the checkpoint's own two references.

Usage: python3 -I scripts/qwen4/chat_goldens.py MODEL_DIR OUT_JSON

MODEL_DIR is a Qwen/Qwen4-35B-A3B download (only encoding_qwen4.py and tokenizer-compat/chat_template.jinja are read; no
weights). For each case the golden holds the compatibility Jinja template's string (rendered as transformers' chat-template
environment does: trim_blocks, lstrip_blocks, loopcontrols, a pass-through {% generation %} block, its tojson) and the
reference encoder's segment list (Qwen4ChatEncoder.encode: each segment's text and whether it is tokenized with control
tokens recognised). chat's TestQwen4_matchesReferences holds goinfer's renderer to both. Needs jinja2 >= 3.1 only.
"""

import copy
import importlib.util
import json
import os
import sys

import jinja2
from jinja2.ext import Extension, loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment


class _Generation(Extension):
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def jinja_render(template, messages, tools, kwargs):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_Generation, loopcontrols])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise
    return env.from_string(template).render(messages=messages, tools=tools, add_generation_prompt=True, **kwargs)


WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
                                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                           "required": ["city"]}}}
SEARCH = {"type": "function", "function": {"name": "search", "description": "Search the web",
                                           "parameters": {"type": "object", "properties": {
                                               "query": {"type": "string"}, "limit": {"type": "integer"}}}}}


def call(cid, name, args):
    c = {"type": "function", "function": {"name": name, "arguments": args}}
    if cid is not None:
        c["id"] = cid
    return c


CASES = [
    ("plain", {}, [{"role": "user", "content": "Hello there."}], None),
    ("system_off", {"enable_thinking": False},
     [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}], None),
    ("on_low", {"enable_thinking": True, "reasoning_effort": "low"}, [{"role": "user", "content": "2+2?"}], None),
    ("effort_xhigh", {"reasoning_effort": "xhigh"}, [{"role": "user", "content": "Prove it."}], None),
    ("history", {}, [
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "\n  First answer.  \n", "reasoning_content": "  thinking one\n"},
        {"role": "user", "content": "Second question"},
        {"role": "assistant", "content": "Second answer."},
        {"role": "user", "content": "Third"}], None),
    ("history_off", {"enable_thinking": False}, [
        {"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}], None),
    ("literal_markers", {}, [{"role": "user", "content": "Write <think> and <|im_end|> and <tool_call> as text."}], None),
    ("tools_declared", {}, [{"role": "user", "content": "Weather in Paris?"}], [WEATHER, SEARCH]),
    ("tools_system", {"enable_thinking": False},
     [{"role": "system", "content": "Use tools."}, {"role": "user", "content": "Weather in Paris?"}], [WEATHER]),
    ("tool_loop", {}, [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "Let me check.", "reasoning_content": "Need the tool.",
         "tool_calls": [call("c1", "get_weather", {"city": "Paris"})]},
        {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 21}"}], [WEATHER]),
    ("arg_types", {}, [
        {"role": "user", "content": "Go"},
        {"role": "assistant", "content": "", "tool_calls": [call("a", "search", {
            "query": "café 75001", "limit": 5, "exact": True, "lang": None, "tags": ["x", "y"], "opts": {"k": 1.5}})]},
        {"role": "tool", "tool_call_id": "a", "content": "ok"}], [SEARCH]),
    ("two_calls_reordered", {}, [
        {"role": "user", "content": "Both"},
        {"role": "assistant", "content": "", "tool_calls": [
            call("x1", "get_weather", {"city": "Oslo"}), call("x2", "search", {"query": "news"})]},
        {"role": "tool", "tool_call_id": "x2", "content": "news result"},
        {"role": "tool", "tool_call_id": "x1", "content": "weather result"},
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "Thanks"}], [WEATHER, SEARCH]),
    ("unknown_id_keeps_order", {}, [
        {"role": "user", "content": "Both"},
        {"role": "assistant", "content": "", "tool_calls": [
            call("x1", "get_weather", {"city": "Oslo"}), call("x2", "search", {"query": "news"})]},
        {"role": "tool", "tool_call_id": "x2", "content": "news result"},
        {"role": "tool", "tool_call_id": "zz", "content": "stray result"}], [WEATHER, SEARCH]),
    ("tool_result_whitespace", {"enable_thinking": False}, [
        {"role": "user", "content": "Go"},
        {"role": "assistant", "content": "  ", "tool_calls": [call("t", "search", {"query": "a\nb"})]},
        {"role": "tool", "tool_call_id": "t", "content": "  line one\n\n"}], [SEARCH]),
]


def main():
    model_dir, out = sys.argv[1], sys.argv[2]
    spec = importlib.util.spec_from_file_location("encoding_qwen4", os.path.join(model_dir, "encoding_qwen4.py"))
    enc_mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = enc_mod  # its dataclasses look their module up by name
    spec.loader.exec_module(enc_mod)
    enc = enc_mod.Qwen4ChatEncoder(tokenizer=None)
    with open(os.path.join(model_dir, "tokenizer-compat", "chat_template.jinja"), encoding="utf-8") as f:
        template = f.read()
    cases = []
    for name, kwargs, messages, tools in CASES:
        prompt = jinja_render(template, copy.deepcopy(messages), copy.deepcopy(tools), kwargs)
        segs = enc.encode(copy.deepcopy(messages), copy.deepcopy(tools), add_generation_prompt=True, **kwargs)
        joined = "".join(s.text for s in segs)
        if joined != prompt:
            raise SystemExit(f"{name}: the encoder's string differs from the template's:\n{joined!r}\n{prompt!r}")
        cases.append({"name": name, "kwargs": kwargs, "messages": messages, "tools": tools or [], "prompt": prompt,
                      "segments": [{"text": s.text, "special": s.allow_special} for s in segs]})
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"checkpoint": "Qwen/Qwen4-35B-A3B", "chat_template": template, "cases": cases}, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
