"""Write testdata/chat_think_goldens/lfm3.json: LFM3's prompts in each thinking setting, rendered by its own template.

Usage: python3 -I scripts/lfm3/chat_goldens.py MODEL_DIR OUT_JSON

MODEL_DIR is a LiquidAI/LFM3-1.7B download (only chat_template.jinja is read; no weights). Each case renders a
conversation with enable_thinking unset, false and true, as transformers' chat-template environment does (trim_blocks,
lstrip_blocks, loopcontrols, a pass-through {% generation %} block, bos_token <|startoftext|>). chat's TestLFM3_matchesTemplate holds goinfer's renderer to them.
Needs jinja2 >= 3.1 only.
"""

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


def render(template, messages, kwargs):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_Generation, loopcontrols])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise
    return env.from_string(template).render(messages=messages, add_generation_prompt=True,
                                            bos_token="<|startoftext|>", **kwargs)


# The conversations chat's convTurns builds (reasoning_test.go).
CONVS = {
    "user": [{"role": "user", "content": "Hi"}],
    "sys_user": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
    "multi": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"},
              {"role": "user", "content": "And?"}],
}
MODES = {"unset": {}, "false": {"enable_thinking": False}, "true": {"enable_thinking": True}}


def main():
    model_dir, out = sys.argv[1], sys.argv[2]
    with open(os.path.join(model_dir, "chat_template.jinja")) as f:
        template = f.read()
    cases = [{"conv": c, "mode": m, "tools": False, "prompt": render(template, msgs, kw)}
             for c, msgs in CONVS.items() for m, kw in MODES.items()]
    with open(out, "w") as f:
        json.dump({"checkpoint": "lfm3-1.7b", "chat_template": template, "cases": cases}, f, indent=1, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
