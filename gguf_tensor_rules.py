import argparse
import json
import os
import re
import struct
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32

# gguf_type enum values from ggml/include/gguf.h
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGUF_TYPE_SIZES = {
    GGUF_TYPE_UINT8: 1,
    GGUF_TYPE_INT8: 1,
    GGUF_TYPE_UINT16: 2,
    GGUF_TYPE_INT16: 2,
    GGUF_TYPE_UINT32: 4,
    GGUF_TYPE_INT32: 4,
    GGUF_TYPE_FLOAT32: 4,
    GGUF_TYPE_BOOL: 1,
    GGUF_TYPE_UINT64: 8,
    GGUF_TYPE_INT64: 8,
    GGUF_TYPE_FLOAT64: 8,
}

REGEX_SPECIAL = re.compile(r"([.^$*+?{}\[\]\\|()])")


class GGUFError(RuntimeError):
    pass


@dataclass(frozen=True)
class TensorInfo:
    name: str
    type_id: int
    dims: Tuple[int, ...]
    offset: int


@dataclass(frozen=True)
class TypeInfo:
    name: str
    supports_rules: bool


def eprint(msg: str) -> None:
    sys.stderr.write(msg + "\n")


def read_exact(f, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise GGUFError("unexpected end of file while reading GGUF")
    return data


def read_u32(f) -> int:
    return struct.unpack("<I", read_exact(f, 4))[0]


def read_u64(f) -> int:
    return struct.unpack("<Q", read_exact(f, 8))[0]


def read_i64(f) -> int:
    return struct.unpack("<q", read_exact(f, 8))[0]


def read_string(f) -> str:
    length = read_u64(f)
    if length == 0:
        return ""
    data = read_exact(f, length)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GGUFError("invalid UTF-8 in GGUF string") from exc


def skip_bytes(f, n: int) -> None:
    if n <= 0:
        return
    f.seek(n, os.SEEK_CUR)


def skip_array_elements(f, elem_type: int, count: int) -> None:
    if count == 0:
        return
    if elem_type == GGUF_TYPE_ARRAY:
        for _ in range(count):
            nested_elem_type = read_u32(f)
            nested_count = read_u64(f)
            skip_array_elements(f, nested_elem_type, nested_count)
        return
    if elem_type == GGUF_TYPE_STRING:
        for _ in range(count):
            strlen = read_u64(f)
            skip_bytes(f, strlen)
        return
    size = GGUF_TYPE_SIZES.get(elem_type)
    if size is None:
        raise GGUFError(f"unknown GGUF array element type {elem_type}")
    skip_bytes(f, size * count)


def skip_value(f, value_type: int) -> None:
    if value_type == GGUF_TYPE_ARRAY:
        elem_type = read_u32(f)
        count = read_u64(f)
        skip_array_elements(f, elem_type, count)
        return
    if value_type == GGUF_TYPE_STRING:
        strlen = read_u64(f)
        skip_bytes(f, strlen)
        return
    size = GGUF_TYPE_SIZES.get(value_type)
    if size is None:
        raise GGUFError(f"unknown GGUF value type {value_type}")
    skip_bytes(f, size)


def read_metadata(f) -> Optional[int]:
    key = read_string(f)
    value_type = read_u32(f)
    if key == "general.alignment" and value_type == GGUF_TYPE_UINT32:
        return read_u32(f)
    skip_value(f, value_type)
    return None


def read_tensors(f, tensor_count: int) -> List[TensorInfo]:
    tensors: List[TensorInfo] = []
    for _ in range(tensor_count):
        name = read_string(f)
        n_dims = read_u32(f)
        dims = tuple(read_i64(f) for _ in range(n_dims))
        type_id = read_u32(f)
        offset = read_u64(f)
        tensors.append(TensorInfo(name=name, type_id=type_id, dims=dims, offset=offset))
    return tensors


def read_gguf_tensors(path: str) -> Tuple[List[TensorInfo], int, int]:
    with open(path, "rb") as f:
        magic = read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise GGUFError("not a valid GGUF file (bad magic)")
        version = read_u32(f)
        tensor_count = read_u64(f)
        kv_count = read_u64(f)
        alignment = GGUF_DEFAULT_ALIGNMENT

        for _ in range(kv_count):
            maybe_alignment = read_metadata(f)
            if maybe_alignment is not None:
                alignment = maybe_alignment

        tensors = read_tensors(f, tensor_count)

        return tensors, version, alignment


def escape_regex(text: str) -> str:
    return REGEX_SPECIAL.sub(r"\\\1", text)


def find_repo_root(start_dir: str) -> Optional[str]:
    cur = os.path.abspath(start_dir)
    while True:
        ggml_c = os.path.join(cur, "ggml", "src", "ggml.c")
        ggml_h = os.path.join(cur, "ggml", "include", "ggml.h")
        if os.path.isfile(ggml_c) and os.path.isfile(ggml_h):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent


def parse_ggml_type_enum(ggml_h_path: str) -> Dict[str, int]:
    enum_map: Dict[str, int] = {}
    in_enum = False
    current_value = -1
    with open(ggml_h_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.split("//", 1)[0].strip()
            if not line:
                continue
            if line.startswith("enum ggml_type"):
                in_enum = True
                continue
            if in_enum and line.startswith("};"):
                break
            if not in_enum:
                continue
            if "GGML_TYPE_" not in line:
                continue
            m = re.match(r"(GGML_TYPE_[A-Z0-9_]+)\s*(?:=\s*([0-9]+))?,?", line)
            if not m:
                continue
            name = m.group(1)
            if m.group(2) is not None:
                current_value = int(m.group(2))
            else:
                current_value += 1
            enum_map[name] = current_value
    if not enum_map:
        raise GGUFError("failed to parse ggml type enum from ggml.h")
    return enum_map


def parse_ggml_type_traits(ggml_c_path: str, enum_map: Dict[str, int]) -> Dict[int, TypeInfo]:
    type_info: Dict[int, TypeInfo] = {}
    entry_key: Optional[str] = None
    entry_lines: List[str] = []

    def flush_entry() -> None:
        nonlocal entry_key, entry_lines
        if entry_key is None:
            return
        type_name = None
        has_to_float = False
        has_type_size = True

        for line in entry_lines:
            if type_name is None:
                m = re.search(r'\.type_name\s*=\s*"([^"]+)"', line)
                if m:
                    type_name = m.group(1)
            if ".to_float" in line:
                m = re.search(r"\.to_float\s*=\s*([^,]+)", line)
                if m:
                    value = m.group(1).strip()
                    has_to_float = value != "NULL"
            if ".type_size" in line:
                m = re.search(r"\.type_size\s*=\s*([^,]+)", line)
                if m:
                    value = m.group(1).strip()
                    has_type_size = value != "0"

        if type_name is None:
            entry_key = None
            entry_lines = []
            return

        if entry_key.isdigit():
            type_id = int(entry_key)
        else:
            type_id = enum_map.get(entry_key)
        if type_id is None:
            entry_key = None
            entry_lines = []
            return

        if "DEPRECATED" in type_name or "REMOVED" in type_name:
            entry_key = None
            entry_lines = []
            return

        supports_rules = type_name == "f32" or (has_to_float and has_type_size)
        type_info[type_id] = TypeInfo(name=type_name, supports_rules=supports_rules)

        entry_key = None
        entry_lines = []

    with open(ggml_c_path, "r", encoding="utf-8") as f:
        for line in f:
            if entry_key is None:
                m = re.match(r"\s*\[([A-Za-z0-9_]+)\]\s*=\s*{", line)
                if m:
                    entry_key = m.group(1)
                    entry_lines = []
                continue
            entry_lines.append(line)
            if line.strip().startswith("},"):
                flush_entry()

    return type_info


def load_type_info(repo_root: Optional[str]) -> Dict[int, TypeInfo]:
    if repo_root is None:
        return default_type_info()
    ggml_h = os.path.join(repo_root, "ggml", "include", "ggml.h")
    ggml_c = os.path.join(repo_root, "ggml", "src", "ggml.c")
    try:
        enum_map = parse_ggml_type_enum(ggml_h)
        type_info = parse_ggml_type_traits(ggml_c, enum_map)
        if not type_info:
            raise GGUFError("empty ggml type traits mapping")
        return type_info
    except (OSError, GGUFError) as exc:
        eprint(f"warning: failed to parse ggml type info ({exc}); using built-in mapping")
        return default_type_info()


def default_type_info() -> Dict[int, TypeInfo]:
    return {
        0: TypeInfo("f32", True),
        1: TypeInfo("f16", True),
        2: TypeInfo("q4_0", True),
        3: TypeInfo("q4_1", True),
        6: TypeInfo("q5_0", True),
        7: TypeInfo("q5_1", True),
        8: TypeInfo("q8_0", True),
        9: TypeInfo("q8_1", False),
        10: TypeInfo("q2_K", True),
        11: TypeInfo("q3_K", True),
        12: TypeInfo("q4_K", True),
        13: TypeInfo("q5_K", True),
        14: TypeInfo("q6_K", True),
        15: TypeInfo("q8_K", False),
        16: TypeInfo("iq2_xxs", True),
        17: TypeInfo("iq2_xs", True),
        18: TypeInfo("iq3_xxs", True),
        19: TypeInfo("iq1_s", True),
        20: TypeInfo("iq4_nl", True),
        21: TypeInfo("iq3_s", True),
        22: TypeInfo("iq2_s", True),
        23: TypeInfo("iq4_xs", True),
        24: TypeInfo("i8", False),
        25: TypeInfo("i16", False),
        26: TypeInfo("i32", False),
        27: TypeInfo("i64", False),
        28: TypeInfo("f64", False),
        29: TypeInfo("iq1_m", True),
        30: TypeInfo("bf16", True),
        34: TypeInfo("tq1_0", True),
        35: TypeInfo("tq2_0", True),
        39: TypeInfo("mxfp4", True),
    }


def check_tensor_names(tensors: Iterable[TensorInfo]) -> None:
    bad = []
    for tensor in tensors:
        name = tensor.name
        if any(ch in name for ch in [",", "=", "\n", "\r"]):
            bad.append(name)
            if len(bad) >= 5:
                break
    if bad:
        sample = ", ".join(bad)
        raise GGUFError(
            "tensor names contain ',', '=' or newlines; cannot encode safely in tensor-type-rules: "
            + sample
        )


def build_rules(tensors: List[TensorInfo], type_info: Dict[int, TypeInfo], sort_names: bool) -> str:
    check_tensor_names(tensors)
    if sort_names:
        tensors = sorted(tensors, key=lambda t: t.name)

    missing_types: Dict[int, int] = {}
    unsupported_types: Dict[int, int] = {}
    rules: List[str] = []

    for tensor in tensors:
        info = type_info.get(tensor.type_id)
        if info is None:
            missing_types[tensor.type_id] = missing_types.get(tensor.type_id, 0) + 1
            continue
        if not info.supports_rules:
            unsupported_types[tensor.type_id] = unsupported_types.get(tensor.type_id, 0) + 1
            continue
        pattern = "^" + escape_regex(tensor.name) + "$"
        rules.append(f"{pattern}={info.name}")

    if missing_types:
        missing_list = ", ".join(str(tid) for tid in sorted(missing_types.keys()))
        raise GGUFError(f"unknown ggml type ids in GGUF: {missing_list}")
    if unsupported_types:
        details = ", ".join(f"{type_info[t].name}({t})" for t in sorted(unsupported_types))
        raise GGUFError(
            "GGUF uses tensor types that sd.cpp tensor-type-rules cannot target: "
            + details
        )

    return ",".join(rules)


def summarize(tensors: List[TensorInfo], type_info: Dict[int, TypeInfo], version: int, alignment: int) -> None:
    counts: Dict[int, int] = {}
    for t in tensors:
        counts[t.type_id] = counts.get(t.type_id, 0) + 1
    eprint(f"GGUF v{version} | tensors: {len(tensors)} | alignment: {alignment}")
    for type_id in sorted(counts.keys()):
        info = type_info.get(type_id)
        if info is None:
            name = f"unknown({type_id})"
        else:
            name = info.name
        eprint(f"  {name}: {counts[type_id]}")


def shell_quote(value: str) -> str:
    if value == "":
        return "''"
    return "'" + value.replace("'", "'\"'\"'") + "'"


def write_output(output: Optional[str], text: str) -> None:
    if output:
        with open(output, "w", encoding="utf-8") as f:
            f.write(text)
            f.write("\n")
    else:
        sys.stdout.write(text + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate sd.cpp --tensor-type-rules from a GGUF file."
    )
    parser.add_argument("gguf", help="Path to the GGUF file")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--rules-only",
        action="store_true",
        help="Print only the rules string (no --tensor-type-rules flag).",
    )
    group.add_argument(
        "--json",
        action="store_true",
        help="Print a JSON-ready snippet: \"tensor_type_rules\": \"...\"",
    )
    parser.add_argument(
        "--no-sort",
        action="store_true",
        help="Preserve tensor order from the GGUF file.",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Suppress summary output to stderr.",
    )
    parser.add_argument(
        "--output",
        help="Write output to a file instead of stdout.",
    )
    parser.add_argument(
        "--no-shell-quote",
        action="store_true",
        help="Do not shell-quote the rules in the output.",
    )
    args = parser.parse_args()

    try:
        tensors, version, alignment = read_gguf_tensors(args.gguf)
        repo_root = find_repo_root(os.path.dirname(os.path.abspath(__file__)))
        type_info = load_type_info(repo_root)
        if not args.no_summary:
            summarize(tensors, type_info, version, alignment)
        rules = build_rules(tensors, type_info, sort_names=not args.no_sort)
        if args.json:
            output = f"\"tensor_type_rules\": {json.dumps(rules)}"
        elif args.rules_only:
            output = rules
        else:
            if args.no_shell_quote:
                output = f"--tensor-type-rules {rules}"
            else:
                output = f"--tensor-type-rules {shell_quote(rules)}"
        write_output(args.output, output)
    except GGUFError as exc:
        eprint(f"error: {exc}")
        return 2
    except OSError as exc:
        eprint(f"error: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
