# GGUF Tensor Type Rules Generator

Generate a `--tensor-type-rules` string from a GGUF file so sd.cpp can reproduce the exact per-tensor quantization layout.

## Usage

```
python gguf_tensor_rules.py /path/to/model.gguf
```

## Arguments

- `gguf` (positional): Path to the GGUF file.
- `--rules-only`: Print only the rules string (no `--tensor-type-rules` prefix).
- `--json`: Print a JSON-ready snippet: `"tensor_type_rules": "..."`.
- `--no-sort`: Preserve the tensor order from the GGUF file (default sorts by name).
- `--no-summary`: Suppress summary stats (version, tensor counts) on stderr.
- `--output <path>`: Write output to a file instead of stdout.
- `--no-shell-quote`: Do not shell-quote the rules in the output.
