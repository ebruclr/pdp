/**
 * SWE 204 - Homework 2
 * Matrix Multiplication in Java
 * - File reading with exception handling
 * - Benchmark 1: int[][] vs ArrayList<ArrayList<Integer>>
 * - Benchmark 2: Direct computation vs function call
 */

import java.io.*;
import java.util.*;

public class MatrixMultiplication {

    // ─────────────────────────────────────────────
    // Custom Exception
    // ─────────────────────────────────────────────

    static class MatrixException extends Exception {
        MatrixException(String msg) {
            super(msg);
        }
    }

    // ─────────────────────────────────────────────
    // File Reading with Exception Handling
    // ─────────────────────────────────────────────

    static int[][] readMatrixArray(List<String> lines, int startIdx, int[] outDims)
            throws MatrixException {
        if (startIdx >= lines.size())
            throw new MatrixException("Unexpected end of file while reading matrix dimensions.");

        String dimLine = lines.get(startIdx).trim();
        String[] dimParts = dimLine.split("\\s+");
        if (dimParts.length != 2)
            throw new MatrixException("Line " + (startIdx + 1) +
                    ": Expected 2 dimension values, got: '" + dimLine + "'");

        int n, m;
        try {
            n = Integer.parseInt(dimParts[0]);
            m = Integer.parseInt(dimParts[1]);
        } catch (NumberFormatException e) {
            throw new MatrixException("Line " + (startIdx + 1) +
                    ": Non-numeric dimension values: '" + dimLine + "'");
        }

        outDims[0] = n;
        outDims[1] = m;
        int[][] matrix = new int[n][m];

        for (int i = 0; i < n; i++) {
            int rowIdx = startIdx + 1 + i;
            if (rowIdx >= lines.size())
                throw new MatrixException("Missing row " + (i + 1) +
                        " of matrix (expected " + n + " rows).");

            String[] parts = lines.get(rowIdx).trim().split("\\s+");

            if (parts.length < m)
                throw new MatrixException("Line " + (rowIdx + 1) +
                        ": Missing elements in row " + (i + 1) +
                        ". Expected " + m + ", got " + parts.length + ".");
            if (parts.length > m)
                throw new MatrixException("Line " + (rowIdx + 1) +
                        ": Extra elements in row " + (i + 1) +
                        ". Expected " + m + ", got " + parts.length + ".");

            for (int j = 0; j < m; j++) {
                try {
                    matrix[i][j] = Integer.parseInt(parts[j]);
                } catch (NumberFormatException e) {
                    throw new MatrixException("Line " + (rowIdx + 1) +
                            ": Non-numeric value '" + parts[j] + "' at column " + (j + 1) + ".");
                }
            }
        }
        return matrix;
    }

    static int[][][] readMatricesFromFile(String filepath) throws MatrixException, IOException {
        List<String> lines = new ArrayList<>();
        try (BufferedReader br = new BufferedReader(new FileReader(filepath))) {
            String line;
            while ((line = br.readLine()) != null)
                lines.add(line);
        }

        // Find blank line separator
        int blankIdx = -1;
        for (int i = 1; i < lines.size(); i++) {
            if (lines.get(i).trim().isEmpty()) {
                blankIdx = i;
                break;
            }
        }
        if (blankIdx == -1)
            throw new MatrixException("No blank line separator found between the two matrices.");

        int[] dimsA = new int[2];
        int[] dimsB = new int[2];
        int[][] A = readMatrixArray(lines, 0, dimsA);
        int[][] B = readMatrixArray(lines, blankIdx + 1, dimsB);

        int mA = dimsA[1], nB = dimsB[0];
        if (mA != nB)
            throw new MatrixException("Incompatible matrix dimensions for multiplication: A is " +
                    dimsA[0] + "x" + mA + ", B is " + nB + "x" + dimsB[1] +
                    ". Columns of A (" + mA + ") must equal rows of B (" + nB + ").");

        return new int[][][]{A, B};
    }

    // ─────────────────────────────────────────────
    // Matrix Multiplication — int[][]
    // ─────────────────────────────────────────────

    static int[][] multiplyArray(int[][] A, int[][] B) {
        int n = A.length, m = A[0].length, q = B[0].length;
        int[][] C = new int[n][q];
        for (int i = 0; i < n; i++)
            for (int k = 0; k < m; k++)
                for (int j = 0; j < q; j++)
                    C[i][j] += A[i][k] * B[k][j];
        return C;
    }

    // ─────────────────────────────────────────────
    // Matrix Multiplication — ArrayList
    // ─────────────────────────────────────────────

    static ArrayList<ArrayList<Integer>> multiplyArrayList(
            ArrayList<ArrayList<Integer>> A,
            ArrayList<ArrayList<Integer>> B) {
        int n = A.size(), m = A.get(0).size(), q = B.get(0).size();
        ArrayList<ArrayList<Integer>> C = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            ArrayList<Integer> row = new ArrayList<>(Collections.nCopies(q, 0));
            C.add(row);
        }
        for (int i = 0; i < n; i++)
            for (int k = 0; k < m; k++)
                for (int j = 0; j < q; j++)
                    C.get(i).set(j, C.get(i).get(j) + A.get(i).get(k) * B.get(k).get(j));
        return C;
    }

    // ─────────────────────────────────────────────
    // Random matrix generators
    // ─────────────────────────────────────────────

    static Random rng = new Random(42);

    static int[][] randomArray(int n, int m) {
        int[][] M = new int[n][m];
        for (int[] row : M)
            for (int j = 0; j < m; j++)
                row[j] = rng.nextInt(10);
        return M;
    }

    static ArrayList<ArrayList<Integer>> randomArrayList(int n, int m) {
        ArrayList<ArrayList<Integer>> M = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            ArrayList<Integer> row = new ArrayList<>();
            for (int j = 0; j < m; j++)
                row.add(rng.nextInt(10));
            M.add(row);
        }
        return M;
    }

    // ─────────────────────────────────────────────
    // Benchmark helpers
    // ─────────────────────────────────────────────

    static double benchmarkArray(int n, int m, int p, int q, int runs) {
        double total = 0;
        for (int r = 0; r < runs; r++) {
            int[][] A = randomArray(n, m);
            int[][] B = randomArray(p, q);
            long t0 = System.nanoTime();
            multiplyArray(A, B);
            long t1 = System.nanoTime();
            total += (t1 - t0) / 1_000_000.0;
        }
        return total / runs;
    }

    static double benchmarkArrayList(int n, int m, int p, int q, int runs) {
        double total = 0;
        for (int r = 0; r < runs; r++) {
            ArrayList<ArrayList<Integer>> A = randomArrayList(n, m);
            ArrayList<ArrayList<Integer>> B = randomArrayList(p, q);
            long t0 = System.nanoTime();
            multiplyArrayList(A, B);
            long t1 = System.nanoTime();
            total += (t1 - t0) / 1_000_000.0;
        }
        return total / runs;
    }

    // Benchmark 2
    static int multiplyFn(int a, int b) {
        return a * b;
    }

    static double benchmarkElementwiseDirect(int n, int m, int runs) {
        double total = 0;
        for (int r = 0; r < runs; r++) {
            int[][] A = randomArray(n, m);
            int[][] B = randomArray(n, m);
            int[][] C = new int[n][m];
            long t0 = System.nanoTime();
            for (int i = 0; i < n; i++)
                for (int j = 0; j < m; j++)
                    C[i][j] = A[i][j] * B[i][j];
            long t1 = System.nanoTime();
            total += (t1 - t0) / 1_000_000.0;
        }
        return total / runs;
    }

    static double benchmarkElementwiseFunctionCall(int n, int m, int runs) {
        double total = 0;
        for (int r = 0; r < runs; r++) {
            int[][] A = randomArray(n, m);
            int[][] B = randomArray(n, m);
            int[][] C = new int[n][m];
            long t0 = System.nanoTime();
            for (int i = 0; i < n; i++)
                for (int j = 0; j < m; j++)
                    C[i][j] = multiplyFn(A[i][j], B[i][j]);
            long t1 = System.nanoTime();
            total += (t1 - t0) / 1_000_000.0;
        }
        return total / runs;
    }

    // ─────────────────────────────────────────────
    // Main
    // ─────────────────────────────────────────────

    public static void main(String[] args) {
        System.out.println("=".repeat(60));
        System.out.println("  SWE 204 HW2 - Java Matrix Multiplication");
        System.out.println("=".repeat(60));

        String inputFile = "../input_files/matrix_50x80_80x60.txt";
        if (args.length > 0) inputFile = args[0];

        // ── Demo: read from file ──
        System.out.println("\n[1] Reading matrices from file: " + inputFile);
        try {
            int[][][] matrices = readMatricesFromFile(inputFile);
            int[][] A = matrices[0], B = matrices[1];
            System.out.println("    Matrix A: " + A.length + "x" + A[0].length);
            System.out.println("    Matrix B: " + B.length + "x" + B[0].length);
            int[][] C = multiplyArray(A, B);
            System.out.println("    Result C: " + C.length + "x" + C[0].length);
            System.out.println("    First element C[0][0] = " + C[0][0]);
        } catch (MatrixException | IOException e) {
            System.err.println("    ERROR: " + e.getMessage());
        }

        // ── Demo: error files ──
        System.out.println("\n[2] Exception Handling Tests:");
        String[][] errorFiles = {
            {"../input_files/error_missing.txt",      "Missing elements"},
            {"../input_files/error_extra.txt",        "Extra elements"},
            {"../input_files/error_nonnumeric.txt",   "Non-numeric values"},
            {"../input_files/error_incompatible.txt", "Incompatible dimensions"},
        };
        for (String[] ef : errorFiles) {
            System.out.println("\n    Testing [" + ef[1] + "] -> " + ef[0]);
            try {
                readMatricesFromFile(ef[0]);
                System.out.println("    No error detected (unexpected!)");
            } catch (MatrixException e) {
                System.out.println("    Caught MatrixException: " + e.getMessage());
            } catch (IOException e) {
                System.out.println("    IOException: " + e.getMessage());
            }
        }

        // ── Benchmark 1 ──
        System.out.println("\n[3] Benchmark 1: int[][] vs ArrayList<ArrayList<Integer>>");
        System.out.printf("    %-22s %18s %16s%n", "Size", "int[][] (ms)", "ArrayList (ms)");
        System.out.println("    " + "-".repeat(58));

        int[][] bench1 = {{50,80,80,60},{120,150,150,100},{300,400,400,200}};
        for (int[] s : bench1) {
            double arr = benchmarkArray(s[0], s[1], s[2], s[3], 5);
            double al  = benchmarkArrayList(s[0], s[1], s[2], s[3], 5);
            String sz  = s[0]+"x"+s[1]+" @ "+s[2]+"x"+s[3];
            System.out.printf("    %-22s %17.2f %15.2f%n", sz, arr, al);
        }

        // ── Benchmark 2 ──
        System.out.println("\n[4] Benchmark 2: Direct Computation vs Function Call (element-wise)");
        System.out.printf("    %-15s %16s %16s%n", "Size", "Direct (ms)", "Function (ms)");
        System.out.println("    " + "-".repeat(49));

        int[][] bench2 = {{50,80},{120,150},{300,400}};
        for (int[] s : bench2) {
            double d = benchmarkElementwiseDirect(s[0], s[1], 5);
            double f = benchmarkElementwiseFunctionCall(s[0], s[1], 5);
            String sz = s[0]+"x"+s[1];
            System.out.printf("    %-15s %15.4f %15.4f%n", sz, d, f);
        }

        System.out.println("\nDone.");
    }
}
