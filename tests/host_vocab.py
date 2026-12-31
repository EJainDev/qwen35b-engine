"""Build a zero-tensor, byte-level GGUF fixture for host_exchange.cpp."""
import pathlib
import struct
import sys


def u32(n):
    return struct.pack("<I", n)


def u64(n):
    return struct.pack("<Q", n)


def string(value):
    data = value.encode()
    return u64(len(data)) + data


def array(kind, items):
    encode = string if kind == 8 else u32
    return u32(9) + u32(kind) + u64(len(items)) + b"".join(map(encode, items))


tokens = []
next_char = 256
for byte in range(256):
    if 33 <= byte <= 126 or 161 <= byte <= 172 or byte >= 174:
        tokens.append(chr(byte))
    else:
        tokens.append(chr(next_char))
        next_char += 1

tokens.append("aa")
special = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|im_start|>",
           "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>"]
fields = {
    "pre": u32(8) + string("qwen4"),
    "tokens": array(8, tokens + special),
    "token_type": array(4, [1] * len(tokens) + [3] * len(special)),
    "merges": array(8, ["a a"]),
}
data = b"GGUF" + u32(3) + u64(0) + u64(len(fields))
for key, value in fields.items():
    data += string("tokenizer.ggml." + key) + value
pathlib.Path(sys.argv[1]).write_bytes(data + bytes(32))
