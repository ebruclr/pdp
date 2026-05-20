import random
import os

def generate_matrix_file(filename, n, m, p, q, inject_error=None):
    """Generate a matrix input file with two matrices A(n x m) and B(p x q)."""
    os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else ".", exist_ok=True)
    with open(filename, 'w') as f:
        # Matrix A
        f.write(f"{n} {m}\n")
        for i in range(n):
            row = [str(random.randint(0, 9)) for _ in range(m)]
            if inject_error == "missing_element" and i == 0:
                row = row[:-1]  # remove last element
            elif inject_error == "extra_element" and i == 0:
                row.append(str(random.randint(0, 9)))
            elif inject_error == "non_numeric" and i == 0:
                row[0] = "X"
            f.write(" ".join(row) + "\n")
        
        f.write("\n")
        
        # Matrix B
        if inject_error == "incompatible_dims":
            p = m + 1  # make incompatible
        f.write(f"{p} {q}\n")
        for i in range(p):
            row = [str(random.randint(0, 9)) for _ in range(q)]
            f.write(" ".join(row) + "\n")

# Valid matrix files of various sizes
sizes = [
    (50, 80, 80, 60),
    (120, 150, 150, 100),
    (300, 400, 400, 200),
    (900, 700, 700, 500),
]

for n, m, p, q in sizes:
    generate_matrix_file(f"input_files/matrix_{n}x{m}_{p}x{q}.txt", n, m, p, q)
    print(f"Generated: matrix_{n}x{m}_{p}x{q}.txt")

# Error files
generate_matrix_file("input_files/error_missing.txt", 5, 5, 5, 5, inject_error="missing_element")
generate_matrix_file("input_files/error_extra.txt", 5, 5, 5, 5, inject_error="extra_element")
generate_matrix_file("input_files/error_nonnumeric.txt", 5, 5, 5, 5, inject_error="non_numeric")
generate_matrix_file("input_files/error_incompatible.txt", 5, 5, 5, 5, inject_error="incompatible_dims")
print("Generated error input files.")
