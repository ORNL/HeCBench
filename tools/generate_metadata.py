#!/usr/bin/env python3
"""
generate_metadata.py - Generate benchmarks.yaml from existing metadata

This script reads the existing subset.json file and benchmark CMakeLists.txt
files to generate a comprehensive benchmarks.yaml metadata file.

Usage:
    python3 generate_metadata.py [--output benchmarks.yaml]

Note: categories come from each CMakeLists.txt when present, otherwise they are
inferred from the benchmark name. The checked-in benchmarks.yaml contains
hand-maintained categories and test blocks, so regenerating it over the
checked-in file will overwrite them. Write to a different file and compare, or
review the diff before committing.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from collections import defaultdict

# Constants
SCRIPT_DIR = Path(__file__).parent
HECBENCH_ROOT = SCRIPT_DIR.parent
SRC_DIR = HECBENCH_ROOT / "src"
SUBSET_JSON = SRC_DIR / "scripts" / "benchmarks" / "subset.json"

MODELS = ["cuda", "hip", "sycl", "omp", "acc"]

# Category mappings based on common benchmark patterns
CATEGORY_PATTERNS = {
    # Machine Learning
    r'(adam|adamw|attention|backprop|bn|crossEntropy|dense-embedding|dropout|'
    r'gelu|glu|groupnorm|knn|layernorm|logprob|lr|mnist|multinomial|nlll|'
    r'perplexity|rmsnorm|softmax|transformer)': ['ml'],

    # Imaging/Graphics
    r'(bilateral|boxfilter|dct|dxtc|entropy|gabor|gamma|gaussian|histogram|'
    r'mandelbrot|medianfilter|overlay|resize|srad|tonemapping)': ['imaging'],

    # Simulation
    r'(bh|cobahh|fdtd|heat|hotspot|ising|jacobi|laplace|lavaMD|lbm|md|'
    r'minimod|nbody|particlefilter|pathfinder|s3d|sheath|stencil)': ['simulation'],

    # Graph algorithms
    r'(bfs|floydwarshall|page-rank|sssp)': ['graph'],

    # Cryptography
    r'(aes|ecdh|md5|merkle|murmurhash|sha)': ['cryptography'],

    # Math/Linear Algebra
    r'(blas|cholesky|crs|eigenvalue|fft|fwt|gemm|gemv|lu|qr|svd|tridiagonal)': ['math'],

    # Compression
    r'(ans|bwt|huffman|lzss|rle)': ['compression'],

    # Bioinformatics
    r'(dna|epistasis|frna|hmm|nw|sw)': ['bioinformatics'],
}


# Keywords accepted by add_hecbench_benchmark() (see cmake/modules/BenchmarkMacros.cmake)
CMAKE_KEYWORDS = {
    "NAME", "MODEL", "TEST_REGEX", "TEST_TIMEOUT", "ENABLE_FASTMATH", "C_AS_CXX",
    "SOURCES", "CATEGORIES", "COMPILE_OPTIONS", "LINK_LIBRARIES", "INCLUDE_DIRS",
    "TEST_ARGS", "TEST_ALLOW_SKIP",
}


def parse_benchmark_call(text: str) -> dict:
    """Parse the first add_hecbench_benchmark(...) call into {KEYWORD: [values]}.

    Only the first call in the file is read (each benchmark directory registers
    one benchmark). Quoted arguments, bracket arguments ([[...]], [=[...]=]),
    line comments and bracket comments are handled.
    """
    benchmark_start = re.compile(r'add_hecbench_benchmark\s*\(', re.IGNORECASE)
    bracket_open = re.compile(r'\[(=*)\[')

    # Scan from the beginning so a call inside a comment or another command's
    # arguments cannot be mistaken for the benchmark registration.
    tokens = []
    i, depth = 0, 0
    in_benchmark = False
    while i < len(text):
        c = text[i]
        is_comment = c == '#'
        bracket = bracket_open.match(text, i + 1 if is_comment else i)
        if bracket:
            close = ']' + bracket.group(1) + ']'
            end = text.find(close, bracket.end())
            if end < 0:
                return {}
            if in_benchmark and not is_comment:
                tokens.append(text[bracket.end():end])
            i = end + len(close)
        elif is_comment:
            end = text.find('\n', i)
            i = len(text) if end < 0 else end + 1
        elif c == '"':
            j = i + 1
            while j < len(text) and text[j] != '"':
                j += 2 if text[j] == '\\' else 1
            if in_benchmark:
                tokens.append(text[i + 1:j])
            i = j + 1
        elif c == '(':
            depth += 1
            i += 1
        elif c == ')':
            depth -= 1
            if in_benchmark and depth == 0:
                break
            i += 1
        elif c.isspace():
            i += 1
        else:
            start = benchmark_start.match(text, i) if depth == 0 else None
            if start:
                in_benchmark = True
                i, depth = start.end(), 1
                continue
            j = i
            while j < len(text) and not text[j].isspace() and text[j] not in '()"#':
                j += 2 if text[j] == '\\' and j + 1 < len(text) else 1
            if in_benchmark:
                tokens.append(text[i:j])
            i = j

    if not in_benchmark or depth != 0:
        return {}

    args, key = {}, None
    for tok in tokens:
        if tok in CMAKE_KEYWORDS:
            key = tok
            args[key] = []
        elif key:
            args[key].append(tok)
    return args


def load_subset_json() -> dict:
    """Load the existing subset.json benchmark metadata."""
    if not SUBSET_JSON.exists():
        print(f"Warning: {SUBSET_JSON} not found")
        return {}

    with open(SUBSET_JSON) as f:
        return json.load(f)


def discover_benchmarks() -> dict:
    """Discover all benchmarks and their implementations."""
    benchmarks = defaultdict(lambda: {"models": [], "categories": set()})

    for entry in SRC_DIR.iterdir():
        if not entry.is_dir():
            continue

        name = entry.name
        model = None
        for m in MODELS:
            suffix = f"-{m}"
            if name.endswith(suffix):
                model = m
                name = name[:-len(suffix)]
                break

        if model is None:
            continue

        benchmarks[name]["models"].append(model)

        # Try to extract categories from CMakeLists.txt
        cmake_file = entry / "CMakeLists.txt"
        if cmake_file.exists():
            args = parse_benchmark_call(cmake_file.read_text())
            benchmarks[name]["categories"].update(args.get("CATEGORIES", []))

    return benchmarks


def infer_categories(name: str) -> list:
    """Infer categories based on benchmark name patterns."""
    categories = []
    name_lower = name.lower()

    for pattern, cats in CATEGORY_PATTERNS.items():
        if re.search(pattern, name_lower):
            categories.extend(cats)

    # Default to 'algorithms' if no category found
    if not categories:
        categories = ['algorithms']

    return list(set(categories))


def generate_yaml(benchmarks: dict, metadata: dict, output_path: Path):
    """Generate the benchmarks.yaml file."""

    lines = [
        "# HeCBench Benchmark Metadata",
        "#",
        "# Auto-generated from subset.json and CMakeLists.txt files",
        "# Manual edits may be required for accuracy",
        "#",
        "# Format:",
        "#   benchmark_name:",
        "#     categories: [list of categories]",
        "#     description: Brief description",
        "#     models: [available implementations]",
        "#     test:",
        "#       regex: Regular expression to match success output",
        "#       args: [list of command-line arguments for testing]",
        "#       timeout: Timeout in seconds (default: 300)",
        "#",
        "",
    ]

    # Sort benchmarks alphabetically
    for name in sorted(benchmarks.keys()):
        bench = benchmarks[name]

        # Get categories from CMake or infer
        categories = list(bench["categories"]) if bench["categories"] else infer_categories(name)

        # Get test metadata from subset.json
        test_info = metadata.get(name)

        lines.append(f"{name}:")
        lines.append(f"  categories: [{', '.join(sorted(categories))}]")
        lines.append(f"  models: [{', '.join(sorted(bench['models']))}]")

        if test_info:
            regex = test_info[0] if len(test_info) > 0 else ""
            args = test_info[1] if len(test_info) > 1 else []
            binary = test_info[2] if len(test_info) > 2 else "main"

            lines.append("  test:")
            # Escape single quotes in regex for YAML
            regex_escaped = regex.replace("'", "''")
            lines.append(f"    regex: '{regex_escaped}'")

            if args:
                # Format args as YAML list
                args_str = ", ".join(f'"{a}"' for a in args)
                lines.append(f"    args: [{args_str}]")
            else:
                lines.append("    args: []")

            if binary != "main":
                lines.append(f"    binary: {binary}")

            lines.append("    timeout: 300")
        else:
            lines.append("  # No test metadata available")

        lines.append("")

    # Write output
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    print(f"Generated {output_path}")
    print(f"  Total benchmarks: {len(benchmarks)}")
    print(f"  With test metadata: {sum(1 for n in benchmarks if n in metadata)}")
    print(f"  Without test metadata: {sum(1 for n in benchmarks if n not in metadata)}")


def main():
    parser = argparse.ArgumentParser(description='Generate benchmarks.yaml metadata')
    parser.add_argument('-o', '--output', default=str(HECBENCH_ROOT / 'benchmarks.yaml'),
                        help='Output file path')
    args = parser.parse_args()

    print("Loading existing metadata...")
    metadata = load_subset_json()
    print(f"  Found {len(metadata)} entries in subset.json")

    print("Discovering benchmarks...")
    benchmarks = discover_benchmarks()
    print(f"  Found {len(benchmarks)} unique benchmarks")

    print("Generating YAML...")
    generate_yaml(benchmarks, metadata, Path(args.output))

    return 0


if __name__ == '__main__':
    sys.exit(main())
