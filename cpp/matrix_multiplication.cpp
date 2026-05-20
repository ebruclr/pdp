/*
 * SWE 204 - Homework 2
 * Matrix Multiplication in C++
 * - File reading with exception handling
 * - Benchmark 1: dynamic array (new/delete) vs vector<vector<int>>
 * - Benchmark 2: Direct computation vs function call
 */

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <chrono>
#include <random>
#include <iomanip>
#include <numeric>
#include <algorithm>

// ─────────────────────────────────────────────
// Custom Exception
// ─────────────────────────────────────────────

class MatrixError : public std::runtime_error {
public:
    explicit MatrixError(const std::string& msg) : std::runtime_error(msg) {}
};

// ─────────────────────────────────────────────
// Matrix struct (raw pointer version)
// ─────────────────────────────────────────────

struct RawMatrix {
    int rows, cols;
    int** data;

    RawMatrix(int r, int c) : rows(r), cols(c) {
        data = new int*[r];
        for (int i = 0; i < r; ++i)
            data[i] = new int[c]();
    }

    ~RawMatrix() {
        for (int i = 0; i < rows; ++i)
            delete[] data[i];
        delete[] data;
    }

    // Disable copy to avoid double-free
    RawMatrix(const RawMatrix&) = delete;
    RawMatrix& operator=(const RawMatrix&) = delete;
};

// ─────────────────────────────────────────────
// File Reading with Exception Handling
// ─────────────────────────────────────────────

void readMatrixVector(std::istream& in,
                      int lineOffset,
                      std::vector<std::vector<int>>& M,
                      int& outRows, int& outCols) {
    std::string line;
    // Read dimensions
    if (!std::getline(in, line))
        throw MatrixError("Unexpected end of file while reading matrix dimensions.");

    std::istringstream dimStream(line);
    int n, m;
    if (!(dimStream >> n >> m))
        throw MatrixError("Line " + std::to_string(lineOffset + 1) +
                          ": Non-numeric or missing dimension values: '" + line + "'");

    outRows = n; outCols = m;
    M.resize(n, std::vector<int>(m));

    for (int i = 0; i < n; ++i) {
        if (!std::getline(in, line))
            throw MatrixError("Missing row " + std::to_string(i + 1) +
                              " of matrix (expected " + std::to_string(n) + " rows).");

        std::istringstream rowStream(line);
        int count = 0;
        std::string token;
        while (rowStream >> token) {
            if (count >= m)
                throw MatrixError("Line " + std::to_string(lineOffset + 2 + i) +
                                  ": Extra elements in row " + std::to_string(i + 1) +
                                  ". Expected " + std::to_string(m) + ".");
            try {
                size_t pos;
                int val = std::stoi(token, &pos);
                if (pos != token.size())
                    throw MatrixError("Line " + std::to_string(lineOffset + 2 + i) +
                                      ": Non-numeric value '" + token + "'.");
                M[i][count] = val;
            } catch (const std::invalid_argument&) {
                throw MatrixError("Line " + std::to_string(lineOffset + 2 + i) +
                                  ": Non-numeric value '" + token + "'.");
            }
            ++count;
        }
        if (count < m)
            throw MatrixError("Line " + std::to_string(lineOffset + 2 + i) +
                              ": Missing elements in row " + std::to_string(i + 1) +
                              ". Expected " + std::to_string(m) +
                              ", got " + std::to_string(count) + ".");
    }
}

void readMatricesFromFile(const std::string& filepath,
                          std::vector<std::vector<int>>& A,
                          std::vector<std::vector<int>>& B) {
    std::ifstream fin(filepath);
    if (!fin.is_open())
        throw MatrixError("Cannot open file: " + filepath);

    int nA, mA, nB, mB;
    readMatrixVector(fin, 0, A, nA, mA);

    // Skip blank line
    std::string blank;
    while (std::getline(fin, blank) && blank.empty()) {}
    // blank now holds first line of B's dimensions
    std::istringstream reinsert(blank + "\n");

    // Re-read B starting from current position - put back the line
    // (simple approach: read all remaining lines)
    std::string rest;
    std::string remaining = blank + "\n";
    std::string tmp;
    while (std::getline(fin, tmp))
        remaining += tmp + "\n";

    std::istringstream Bstream(remaining);
    readMatrixVector(Bstream, nA + 1, B, nB, mB);

    if (mA != nB)
        throw MatrixError("Incompatible matrix dimensions for multiplication: A is " +
                          std::to_string(nA) + "x" + std::to_string(mA) +
                          ", B is " + std::to_string(nB) + "x" + std::to_string(mB) +
                          ". Columns of A (" + std::to_string(mA) +
                          ") must equal rows of B (" + std::to_string(nB) + ").");
}

// ─────────────────────────────────────────────
// Matrix Multiplication — Vector version
// ─────────────────────────────────────────────

std::vector<std::vector<int>> multiplyVector(
    const std::vector<std::vector<int>>& A,
    const std::vector<std::vector<int>>& B)
{
    int n = A.size(), m = A[0].size(), q = B[0].size();
    std::vector<std::vector<int>> C(n, std::vector<int>(q, 0));
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < m; ++k)
            for (int j = 0; j < q; ++j)
                C[i][j] += A[i][k] * B[k][j];
    return C;
}

// ─────────────────────────────────────────────
// Matrix Multiplication — Raw pointer version
// ─────────────────────────────────────────────

void multiplyRaw(int** A, int** B, int** C, int n, int m, int q) {
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < m; ++k)
            for (int j = 0; j < q; ++j)
                C[i][j] += A[i][k] * B[k][j];
}

// ─────────────────────────────────────────────
// Random matrix generators
// ─────────────────────────────────────────────

std::mt19937 rng(42);
std::uniform_int_distribution<int> dist(0, 9);

void fillRaw(int** M, int r, int c) {
    for (int i = 0; i < r; ++i)
        for (int j = 0; j < c; ++j)
            M[i][j] = dist(rng);
}

void fillVector(std::vector<std::vector<int>>& M) {
    for (auto& row : M)
        for (auto& v : row)
            v = dist(rng);
}

// ─────────────────────────────────────────────
// Benchmark helpers
// ─────────────────────────────────────────────

double benchmarkDynamicArray(int n, int m, int p, int q, int runs = 5) {
    std::vector<double> times;
    for (int r = 0; r < runs; ++r) {
        RawMatrix A(n, m), B(p, q), C(n, q);
        fillRaw(A.data, n, m);
        fillRaw(B.data, p, q);
        auto t0 = std::chrono::high_resolution_clock::now();
        multiplyRaw(A.data, B.data, C.data, n, m, q);
        auto t1 = std::chrono::high_resolution_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return std::accumulate(times.begin(), times.end(), 0.0) / runs;
}

double benchmarkVector(int n, int m, int p, int q, int runs = 5) {
    std::vector<double> times;
    for (int r = 0; r < runs; ++r) {
        std::vector<std::vector<int>> A(n, std::vector<int>(m));
        std::vector<std::vector<int>> B(p, std::vector<int>(q));
        fillVector(A); fillVector(B);
        auto t0 = std::chrono::high_resolution_clock::now();
        multiplyVector(A, B);
        auto t1 = std::chrono::high_resolution_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return std::accumulate(times.begin(), times.end(), 0.0) / runs;
}

// Benchmark 2: element-wise direct vs function call
inline int multiplyFn(int a, int b) { return a * b; }

double benchmarkElementwiseDirect(int n, int m, int runs = 5) {
    std::vector<double> times;
    for (int r = 0; r < runs; ++r) {
        std::vector<std::vector<int>> A(n, std::vector<int>(m));
        std::vector<std::vector<int>> B(n, std::vector<int>(m));
        std::vector<std::vector<int>> C(n, std::vector<int>(m, 0));
        fillVector(A); fillVector(B);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < m; ++j)
                C[i][j] = A[i][j] * B[i][j];
        auto t1 = std::chrono::high_resolution_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return std::accumulate(times.begin(), times.end(), 0.0) / runs;
}

double benchmarkElementwiseFunctionCall(int n, int m, int runs = 5) {
    std::vector<double> times;
    for (int r = 0; r < runs; ++r) {
        std::vector<std::vector<int>> A(n, std::vector<int>(m));
        std::vector<std::vector<int>> B(n, std::vector<int>(m));
        std::vector<std::vector<int>> C(n, std::vector<int>(m, 0));
        fillVector(A); fillVector(B);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < m; ++j)
                C[i][j] = multiplyFn(A[i][j], B[i][j]);
        auto t1 = std::chrono::high_resolution_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return std::accumulate(times.begin(), times.end(), 0.0) / runs;
}

// ─────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────

int main(int argc, char* argv[]) {
    std::cout << std::string(60, '=') << "\n";
    std::cout << "  SWE 204 HW2 - C++ Matrix Multiplication\n";
    std::cout << std::string(60, '=') << "\n\n";

    // ── Demo: read from file ──
    std::string inputFile = "../input_files/matrix_50x80_80x60.txt";
    if (argc > 1) inputFile = argv[1];

    std::cout << "[1] Reading matrices from file: " << inputFile << "\n";
    try {
        std::vector<std::vector<int>> A, B;
        readMatricesFromFile(inputFile, A, B);
        std::cout << "    Matrix A: " << A.size() << "x" << A[0].size() << "\n";
        std::cout << "    Matrix B: " << B.size() << "x" << B[0].size() << "\n";
        auto C = multiplyVector(A, B);
        std::cout << "    Result C: " << C.size() << "x" << C[0].size() << "\n";
        std::cout << "    First element C[0][0] = " << C[0][0] << "\n";
    } catch (const MatrixError& e) {
        std::cerr << "    ERROR: " << e.what() << "\n";
    }

    // ── Demo: error files ──
    std::cout << "\n[2] Exception Handling Tests:\n";
    std::vector<std::pair<std::string,std::string>> errorFiles = {
        {"../input_files/error_missing.txt",      "Missing elements"},
        {"../input_files/error_extra.txt",        "Extra elements"},
        {"../input_files/error_nonnumeric.txt",   "Non-numeric values"},
        {"../input_files/error_incompatible.txt", "Incompatible dimensions"},
    };
    for (auto& [fname, desc] : errorFiles) {
        std::cout << "\n    Testing [" << desc << "] -> " << fname << "\n";
        try {
            std::vector<std::vector<int>> A, B;
            readMatricesFromFile(fname, A, B);
            std::cout << "    No error detected (unexpected!)\n";
        } catch (const MatrixError& e) {
            std::cout << "    Caught MatrixError: " << e.what() << "\n";
        }
    }

    // ── Benchmark 1 ──
    std::cout << "\n[3] Benchmark 1: Dynamic Array vs Vector\n";
    std::cout << "    " << std::left << std::setw(22) << "Size"
              << std::right << std::setw(18) << "Dynamic Array (ms)"
              << std::setw(16) << "Vector (ms)" << "\n";
    std::cout << "    " << std::string(56, '-') << "\n";

    std::vector<std::tuple<int,int,int,int>> sizes = {
        {50,80,80,60}, {120,150,150,100}, {300,400,400,200}
    };
    for (auto& [n, m, p, q] : sizes) {
        double dyn = benchmarkDynamicArray(n, m, p, q);
        double vec = benchmarkVector(n, m, p, q);
        std::string sz = std::to_string(n)+"x"+std::to_string(m)+" @ "+
                         std::to_string(p)+"x"+std::to_string(q);
        std::cout << "    " << std::left << std::setw(22) << sz
                  << std::right << std::setw(17) << std::fixed << std::setprecision(2) << dyn
                  << std::setw(15) << vec << "\n";
    }

    // ── Benchmark 2 ──
    std::cout << "\n[4] Benchmark 2: Direct Computation vs Function Call (element-wise)\n";
    std::cout << "    " << std::left << std::setw(15) << "Size"
              << std::right << std::setw(16) << "Direct (ms)"
              << std::setw(16) << "Function (ms)" << "\n";
    std::cout << "    " << std::string(47, '-') << "\n";

    std::vector<std::pair<int,int>> sizes2 = {{50,80},{120,150},{300,400}};
    for (auto& [n, m] : sizes2) {
        double d = benchmarkElementwiseDirect(n, m);
        double f = benchmarkElementwiseFunctionCall(n, m);
        std::string sz = std::to_string(n)+"x"+std::to_string(m);
        std::cout << "    " << std::left << std::setw(15) << sz
                  << std::right << std::setw(14) << std::fixed << std::setprecision(4) << d
                  << std::setw(15) << f << "\n";
    }

    std::cout << "\nDone.\n";
    return 0;
}
