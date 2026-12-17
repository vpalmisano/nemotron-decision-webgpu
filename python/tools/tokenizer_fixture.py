"""Write tokenizer and json.dumps fixtures for the TypeScript unit tests."""
import json, sys
from pathlib import Path
from transformers import AutoTokenizer

ckpt, out = Path(sys.argv[1]), Path(sys.argv[2])
tok = AutoTokenizer.from_pretrained(ckpt)
texts = [
    "", " ", "  ", "\n", "\n\n\t ", "hello world", "Hello, World!", "  leading and trailing  ",
    "CamelCaseWordsAndHTTPServer", "numbers 1234567890 3.14159 -42 1e-05", "don't won't it's I'm",
    "Ünïcödé façade – naïve café", "日本語のテキストです。", "中文文本，标点。", "한국어 텍스트", "Привет, мир!",
    "emoji 🚀🔥👩‍👩‍👧‍👦 flags 🇮🇹", "tabs\tand\r\nwindows\rlines", "code: def f(x):\n    return x**2  # sq",
    '{"state": {"a": [1, 2, 3], "b": null}}', "<|im_start|>user\nhi<|im_end|>", "<s>[INST] x [/INST]</s>",
    "<think>reason</think><SPECIAL_100>", "a<SPECIAL_999>b<SPECIAL_1000>", "<<|im_start|>>", "\u00a0nbsp\u2028sep\u200bzw",
    "x" * 300, " " * 50 + "y", "!!!???...,,,;;;", "https://example.com/path?q=1&r=two#frag", "ﬁ ligature Ⅻ ² ½",
]
cases = [dict(text=t, ids=tok.encode(t, add_special_tokens=False),
              split=tok.encode(t, add_special_tokens=False, split_special_tokens=True),
              plain=tok._encode_without_added_tokens(t)) for t in texts]
values = [0.5, 1e-05, 0.0001, 0.00012345, 1.234e-07, 123.456, 0.1 + 0.2, -2.5e-05, 1.5e300, 2.5e-300, 1e22, 12345678901234.5,
          "quote\" back\\ nl\n tab\t cr\r bell\x07 del\x7f nul\x00 ü 🚀 \u2028", [], {}, [1, [2, {"k": None}]], True, False, None,
          {"b": 1, "a": {"nested": [0.25, "x"]}}]
dumps = [dict(value=v, text=json.dumps(v, ensure_ascii=False)) for v in values]
out.write_text(json.dumps(dict(tokenizer=cases, dumps=dumps), ensure_ascii=False))
print(f"wrote {out}: {len(cases)} texts, {len(dumps)} values")
