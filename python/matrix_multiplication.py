"""
SWE 204 - Homework 2
Matrix Multiplication in Python
- File reading with exception handling
- Benchmark 1: list of lists
- Benchmark 2: Direct computation vs function call
"""

import time
import random
import sys


# ─────────────────────────────────────────────
# Matrix File Reading with Exception Handling
# ─────────────────────────────────────────────

class MatrixError(Exception):
    pass


def read_matrix_from_lines(lines, start_index):
    """Read one matrix from lines starting at start_index. Returns (matrix, next_index)."""
    if start_index >= len(lines):
        raise MatrixError("Unexpected end of file while reading matrix dimensions.")

    dim_line = lines[start_index].strip()
    if not dim_line:
        raise MatrixError(f"Expected matrix dimensions at line {start_index + 1}, got empty line.")

    parts = dim_line.split()
    if len(parts) != 2:
        raise MatrixError(f"Line {start_index + 1}: Expected 2 dimension values, got: '{dim_line}'")

    try:
        n, m = int(parts[0]), int(parts[1])
    except ValueError:
        raise MatrixError(f"Line {start_index + 1}: Non-numeric dimension values: '{dim_line}'")

    matrix = []
    for i in range(n):
        row_index = start_index + 1 + i
        if row_index >= len(lines):
            raise MatrixError(f"Missing row {i + 1} of matrix (expected {n} rows).")
        row_line = lines[row_index].strip()
        row_parts = row_line.split()

        if len(row_parts) < m:
            raise MatrixError(
                f"Line {row_index + 1}: Missing elements in row {i + 1}. "
                f"Expected {m}, got {len(row_parts)}."
            )
        if len(row_parts) > m:
            raise MatrixError(
                f"Line {row_index + 1}: Extra elements in row {i + 1}. "
                f"Expected {m}, got {len(row_parts)}."
            )

        row = []
        for j, val in enumerate(row_parts):
            try:
                row.append(int(val))
            except ValueError:
                raise MatrixError(
                    f"Line {row_index + 1}: Non-numeric value '{val}' at column {j + 1}."
                )
        matrix.append(row)

    return matrix, start_index + 1 + n


def read_matrices_from_file(filepath):
    """Read two matrices from a file. Returns (A, B)."""
    with open(filepath, 'r') as f:
        lines = f.readlines()

    # Find the blank line separator
    blank_index = None
    for i, line in enumerate(lines):
        if line.strip() == "" and i > 0:
            blank_index = i
            break

    if blank_index is None:
        raise MatrixError("No blank line separator found between the two matrices.")

    A, _ = read_matrix_from_lines(lines, 0)
    B, _ = read_matrix_from_lines(lines, blank_index + 1)

    # Validate dimensions for multiplication
    n, m = len(A), len(A[0])
    p, q = len(B), len(B[0])

    if m != p:
        raise MatrixError(
            f"Incompatible matrix dimensions for multiplication: "
            f"A is {n}x{m}, B is {p}x{q}. Columns of A ({m}) must equal rows of B ({p})."
        )

    return A, B


# ─────────────────────────────────────────────
# Matrix Multiplication
# ─────────────────────────────────────────────

def multiply_matrices(A, B):
    """Standard matrix multiplication using list of lists."""
    n = len(A)
    m = len(A[0])
    q = len(B[0])
    C = [[0] * q for _ in range(n)]
    for i in range(n):
        for j in range(q):
            s = 0
            for k in range(m):
                s += A[i][k] * B[k][j]
            C[i][j] = s
    return C


# ─────────────────────────────────────────────
# Benchmark 1: list of lists (data structure)
# ─────────────────────────────────────────────

def benchmark_list_of_lists(n, m, p, q, runs=5):
    """Benchmark matrix multiplication using list of lists."""
    times = []
    for _ in range(runs):
        A = [[random.randint(0, 9) for _ in range(m)] for _ in range(n)]
        B = [[random.randint(0, 9) for _ in range(q)] for _ in range(p)]
        start = time.perf_counter()
        multiply_matrices(A, B)
        end = time.perf_counter()
        times.append((end - start) * 1000)
    return sum(times) / len(times)


# ─────────────────────────────────────────────
# Benchmark 2: Direct vs Function Call
# ─────────────────────────────────────────────

def element_multiply(a, b):
    return a * b


def elementwise_direct(A, B):
    """Element-wise multiplication: direct inline."""
    n, m = len(A), len(A[0])
    C = [[0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            C[i][j] = A[i][j] * B[i][j]
    return C


def elementwise_function_call(A, B):
    """Element-wise multiplication: via function call."""
    n, m = len(A), len(A[0])
    C = [[0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            C[i][j] = element_multiply(A[i][j], B[i][j])
    return C


def benchmark_direct_vs_function(n, m, runs=5):
    """Benchmark direct computation vs function call for element-wise multiply."""
    times_direct = []
    times_func = []
    for _ in range(runs):
        A = [[random.randint(0, 9) for _ in range(m)] for _ in range(n)]
        B = [[random.randint(0, 9) for _ in range(m)] for _ in range(n)]

        start = time.perf_counter()
        elementwise_direct(A, B)
        end = time.perf_counter()
        times_direct.append((end - start) * 1000)

        start = time.perf_counter()
        elementwise_function_call(A, B)
        end = time.perf_counter()
        times_func.append((end - start) * 1000)

    return sum(times_direct) / len(times_direct), sum(times_func) / len(times_func)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def print_matrix(M, label="Matrix"):
    print(f"\n{label} ({len(M)}x{len(M[0])}):")
    for row in M[:5]:  # print first 5 rows max
        print("  " + " ".join(f"{v:3}" for v in row[:10]))  # first 10 cols max
    if len(M) > 5:
        print("  ... (truncated)")


def main():
    import os

    print("=" * 60)
    print("  SWE 204 HW2 - Python Matrix Multiplication")
    print("=" * 60)

    # ── Demo: read from file ──
    input_dir = "../input_files"
    valid_file = os.path.join(input_dir, "matrix_50x80_80x60.txt")

    print(f"\n[1] Reading matrices from file: {valid_file}")
    try:
        A, B = read_matrices_from_file(valid_file)
        print(f"    Matrix A: {len(A)}x{len(A[0])}")
        print(f"    Matrix B: {len(B)}x{len(B[0])}")
        C = multiply_matrices(A, B)
        print(f"    Result C: {len(C)}x{len(C[0])}")
        print_matrix(C, "Result C (first 5 rows, 10 cols)")
    except (MatrixError, FileNotFoundError) as e:
        print(f"    ERROR: {e}")

    # ── Demo: error files ──
    print("\n[2] Exception Handling Tests:")
    error_files = [
        ("error_missing.txt",    "Missing elements"),
        ("error_extra.txt",      "Extra elements"),
        ("error_nonnumeric.txt", "Non-numeric values"),
        ("error_incompatible.txt", "Incompatible dimensions"),
    ]
    for fname, desc in error_files:
        path = os.path.join(input_dir, fname)
        print(f"\n    Testing [{desc}] -> {fname}")
        try:
            read_matrices_from_file(path)
            print("    No error detected (unexpected!)")
        except MatrixError as e:
            print(f"    Caught MatrixError: {e}")
        except FileNotFoundError:
            print(f"    File not found: {path}")

    # ── Benchmark 1: list of lists ──
    print("\n[3] Benchmark 1: Data Structure - list of lists")
    print(f"    {'Size':<20} {'Avg Time (ms)':>15}")
    print("    " + "-" * 37)
    bench_sizes = [(50, 80, 80, 60), (120, 150, 150, 100), (300, 400, 400, 200)]
    for n, m, p, q in bench_sizes:
        avg = benchmark_list_of_lists(n, m, p, q)
        print(f"    {n}x{m} @ {p}x{q:<10}  {avg:>14.2f}")

    # ── Benchmark 2: Direct vs Function ──
    print("\n[4] Benchmark 2: Direct Computation vs Function Call (element-wise)")
    print(f"    {'Size':<15} {'Direct (ms)':>14} {'Function (ms)':>15}")
    print("    " + "-" * 46)
    bench2_sizes = [(50, 80), (120, 150), (300, 400)]
    for n, m in bench2_sizes:
        avg_d, avg_f = benchmark_direct_vs_function(n, m)
        print(f"    {n}x{m:<12}  {avg_d:>13.2f}  {avg_f:>14.2f}")

    print("\nDone.\n")


if __name__ == "__main__":
    main()
