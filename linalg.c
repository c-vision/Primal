/*
 * PrimalSolver - a convex optimization solver in C99 (LP/QP/SOCP/SDP/exp-power/MIP).
 * Copyright 2026 Gaetano Minardi
 * SPDX-License-Identifier: Apache-2.0
 * 
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not
 * use this file except in compliance with the License.  A copy of the License
 * is in the repository root (LICENSE) and at
 * 
 *     http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.  See the
 * License for the specific language governing permissions and limitations
 * under the License.
 */

/* linalg.c - dense linear algebra for primal */
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "linalg.h"

/* sub-step callback hook (implemented in primal.c) */
extern int primal_cb_iter_on;
void primal_cb_iter(int code);

/**
 * Creates a new dense matrix (row-major).
 *
 * @param m [in] Number of rows.
 * @param n [in] Number of columns.
 *
 * @return Pointer to new DMat on success, NULL on allocation failure.
 *
 * @note Allocates a matrix of m rows, each row is a contiguous array of n doubles.
 *       All entries are zero-initialized. Rows are allocated separately for
 *       cache efficiency. Zero fill is intentional -- callers build matrices
 *       by writing known entries and read back the whole square.
 *
 * @example
 * DMat *A = dmat_new(3, 3);
 * if (!A) return ALLOC_FAILURE;
 * A->v[0][0] = 1.0; A->v[0][1] = 2.0;
 * // ...
 * dmat_free(A);
 */
DMat *dmat_new(int m, int n) {
    DMat *A = (DMat *)malloc(sizeof(DMat));
    if (!A) return NULL;
    A->m = m; A->n = n;
    A->v = (double **)calloc((size_t)(m > 0 ? m : 1), sizeof(double *));
    if (!A->v) { free(A); return NULL; }
    for (int i = 0; i < m; i++) {
        A->v[i] = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
        if (!A->v[i]) { dmat_free(A); return NULL; }
    }
    return A;
}

/**
 * Frees a dense matrix.
 *
 * @param A [in] Matrix to free.
 *
 * @note NULL-safe. Frees all rows and the matrix struct itself.
 */
void dmat_free(DMat *A) {
    if (!A) return;
    if (A->v) {
        for (int i = 0; i < A->m; i++) free(A->v[i]);
        free(A->v);
    }
    free(A);
}

/**
 * Solves a dense linear system A x = b via LU with partial pivoting (destroys A).
 *
 * @param A [in/out] Dense matrix (n x n, row-major). On output, L in strict lower
 *       triangle (unit diagonal implicit), U in upper triangle + diagonal.
 * @param b [in/out] RHS vector (size n). On output, solution x.
 * @param n [in]    Matrix dimension.
 *
 * @return 0 on success, 1 if pivot < 1e-14 (absolute threshold).
 *
 * @note Destroys the input matrix A (stores LU factorization in-place).
 *       Uses row pointer swaps for pivoting, applied to b too. Absolute pivot threshold 1e-14
 *       means matrices scaled around 1e-20 read as singular.
 *       For multiple RHS with same matrix, use dmat_lu_factor + dmat_lu_solve.
 *
 * @example
 * DMat *A = dmat_new(3, 3);
 * // fill A...
 * double b[3] = {1, 2, 3};
 * int rc = dmat_solve_lu(A, b, 3);
 * if (rc == 0) { // b now contains solution }
 */
int dmat_solve_lu(DMat *A, double *b, int n) {
    for (int k = 0; k < n; k++) {
        int piv = k;
        double maxv = fabs(A->v[k][k]);
        for (int i = k + 1; i < n; i++)
            if (fabs(A->v[i][k]) > maxv) { maxv = fabs(A->v[i][k]); piv = i; }
        if (maxv < 1e-14) return 1;
        if (piv != k) {
            double *t = A->v[piv]; A->v[piv] = A->v[k]; A->v[k] = t;
            double tb = b[piv]; b[piv] = b[k]; b[k] = tb;   /* b follows the row swap */
        }
        for (int i = k + 1; i < n; i++) {
            double f = A->v[i][k] / A->v[k][k];
            A->v[i][k] = f;
            for (int j = k + 1; j < n; j++) A->v[i][j] -= f * A->v[k][j];
        }
    }
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int j = 0; j < i; j++) s -= A->v[i][j] * b[j];
        b[i] = s;
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int j = i + 1; j < n; j++) s -= A->v[i][j] * b[j];
        b[i] = s / A->v[i][i];
    }
    return 0;
}

/**
 * Computes Cholesky factorization L L' of a symmetric positive definite matrix.
 *
 * @param A [in/out] Dense matrix (n x n, row-major). Lower triangle read,
 *       overwritten with L (strict lower = L, diagonal = diag(L)).
 *       Upper triangle zeroed on output.
 * @param n [in] Matrix dimension.
 *
 * @return 0 on success, 1 if diagonal <= 1e-300 (not numerically SPD).
 *
 * @note No pivoting, no permutation. Reads only lower triangle of A.
 *       Overwrites lower triangle with L, zeros upper triangle.
 *       On failure, A is left half-factored.
 *       Use dmat_chol_solve for solving with the factor.
 *
 * @example
 * DMat *A = dmat_new(3, 3);
 * // fill A with symmetric PD matrix...
 * int rc = dmat_cholesky(A, 3);
 * if (rc == 0) { double b[3] = {1,2,3}; dmat_chol_solve(A, b, 3); }
 */
int dmat_cholesky(DMat *A, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A->v[i][j];
            for (int k = 0; k < j; k++) s -= A->v[i][k] * A->v[j][k];
            if (i == j) {
                if (s <= 1e-300) return 1;
                A->v[i][i] = sqrt(s);
            } else {
                A->v[i][j] = s / A->v[j][j];
            }
        }
        for (int j = i + 1; j < n; j++) A->v[i][j] = 0.0;
    }
    return 0;
}

/**
 * Solves L L' x = b using a Cholesky factor from dmat_cholesky.
 *
 * @param L [in]    Cholesky factor (lower triangle from dmat_cholesky).
 * @param b [in/out] RHS vector (size n). Overwritten with solution x.
 * @param n [in]    Matrix dimension.
 *
 * @return 0 always (singularity checked in dmat_cholesky).
 *
 * @note Reads L's lower triangle (forward sweep L v = b) and upper triangle
 *       (backward sweep L' u = v). The upper triangle must be zero (as left
 *       by dmat_cholesky). Zero diagonal in L causes division by zero.
 *
 * @example
 * dmat_cholesky(A, n);
 * dmat_chol_solve(A, b, n); // b now contains solution
 */
int dmat_chol_solve(const DMat *L, double *b, int n) {
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int j = 0; j < i; j++) s -= L->v[i][j] * b[j];
        b[i] = s / L->v[i][i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int j = i + 1; j < n; j++) s -= L->v[j][i] * b[j];
        b[i] = s / L->v[i][i];
    }
    return 0;
}

/**
 * Computes y = a*x + y (BLAS-1 axpy).
 *
 * @param n [in]    Vector length.
 * @param a [in]    Scalar multiplier.
 * @param x [in]    Source vector (size n).
 * @param y [in/out] Destination vector (size n). Updated in-place.
 *
 * @note A length of 0 is a no-op that returns immediately.
 */
void dvec_axpy(int n, double a, const double *x, double *y) {
    for (int i = 0; i < n; i++) y[i] += a * x[i];
}

/**
 * Computes dot product x'y.
 *
 * @param n [in] Vector length.
 * @param x [in] First vector (size n).
 * @param y [in] Second vector (size n).
 *
 * @return x'y = sum_i x_i * y_i.
 *
 * @note A length of 0 returns 0.
 */
double dvec_dot(int n, const double *x, const double *y) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += x[i] * y[i];
    return s;
}

/**
 * Computes Euclidean (L2) norm of a vector.
 *
 * @param n [in] Vector length.
 * @param x [in] Vector (size n).
 *
 * @return sqrt(sum_i x_i^2).
 */
double dvec_norm2(int n, const double *x) {
    return sqrt(dvec_dot(n, x, x));
}

/**
 * Computes infinity (L-infinity) norm of a vector.
 *
 * @param n [in] Vector length.
 * @param x [in] Vector (size n).
 *
 * @return max_i |x_i|.
 */
double dvec_norm_inf(int n, const double *x) {
    double m = 0.0;
    for (int i = 0; i < n; i++) { double a = fabs(x[i]); if (a > m) m = a; }
    return m;
}

/* ---------------- LuFact ---------------- */

/**
 * Factors a dense matrix into LU with partial pivoting (copy-based).
 *
 * @param A [in] Dense matrix (n x n, row-major). Not modified.
 * @param n [in] Matrix dimension.
 *
 * @return LuFact* on success, NULL on singular or allocation failure.
 *
 * @note Creates a COPY of A and factors it. The original A is unchanged.
 *       Uses partial pivoting with absolute threshold 1e-300 (catches exact
 *       zero pivots; regularization is caller's responsibility).
 *       Returns NULL if any pivot < 1e-300 (singular).
 *       The factor can be used with dmat_lu_solve for multiple RHS.
 *
 * @example
 * LuFact *f = dmat_lu_factor(A_data, n);
 * if (f) { dmat_lu_solve(f, b, n); dmat_lu_free(f); }
 */
LuFact *dmat_lu_factor(const double *A, int n) {
    if (n <= 0) return NULL;
    if (primal_cb_iter_on) primal_cb_iter(79);
    LuFact *f = (LuFact *)malloc(sizeof(LuFact));
    if (!f) return NULL;
    f->n = n;
    f->lu = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    f->piv = (int *)malloc((size_t)n * sizeof(int));
    if (!f->lu || !f->piv) { dmat_lu_free(f); return NULL; }
    memcpy(f->lu, A, (size_t)n * (size_t)n * sizeof(double));
    f->ok = 1;
    for (int k = 0; k < n; k++) {
        int p = k;
        double maxv = fabs(f->lu[k * n + k]);
        for (int i = k + 1; i < n; i++) {
            double a = fabs(f->lu[i * n + k]);
            if (a > maxv) { maxv = a; p = i; }
        }
        if (maxv < 1e-300) { f->ok = 0; break; }
        f->piv[k] = p;
        if (p != k)
            for (int j = 0; j < n; j++) {
                double t = f->lu[k * n + j];
                f->lu[k * n + j] = f->lu[p * n + j];
                f->lu[p * n + j] = t;
            }
        double pivv = f->lu[k * n + k];
        for (int i = k + 1; i < n; i++) {
            double mlt = f->lu[i * n + k] / pivv;
            f->lu[i * n + k] = mlt;
            if (mlt != 0.0)
                for (int j = k + 1; j < n; j++)
                    f->lu[i * n + j] -= mlt * f->lu[k * n + j];
        }
    }
    if (!f->ok) { dmat_lu_free(f); return NULL; }
    return f;
}

/* Compensated dot product (Neumaier summation + FMA product residual), mirrored
 * from sdp.c's residual helper of the same name.  On a degenerate system the
 * triangular sweeps below mix terms of wildly different magnitude (a free
 * variable split into two nonnegatives that both drift to ~1e6 while their
 * difference stays O(1) puts both scales in every row of L/U) and plain
 * double summation loses exactly the digits the factorisation kept.  Two
 * doubles of precision for the price of a few FMA per entry. */
static double nsum_prod(const double *a, const double *b, int n) {
    double s = 0.0, c = 0.0;
    for (int i = 0; i < n; i++) {
        double p = a[i] * b[i];
        double e = fma(a[i], b[i], -p);
        double t = s + p;
        double bb = (fabs(s) >= fabs(p)) ? ((s - t) + p) : ((p - t) + s);
        c += bb + e;
        s = t;
    }
    return s + c;
}

/**
 * Solves A x = b using a precomputed LU factorization.
 *
 * @param f   [in]  LuFact from dmat_lu_factor.
 * @param rhs [in/out] RHS vector (size n). Overwritten with solution x.
 *
 * @return 0 on success, -1 if factor is NULL or singular.
 *
 * @note Reads rhs in ORIGINAL row ordering, writes solution in same ordering.
 *       Pivot swaps are applied internally. Factor is const (multiple RHS OK).
 *       Does NOT return error for near-singular systems -- returns large answer.
 *
 * @note For iterative refinement, use dmat_lu_solve_comp instead.
 *
 * @example
 * LuFact *f = dmat_lu_factor(A, n);
 * if (f) { dmat_lu_solve(f, b, n); // b now has solution }
 */
int dmat_lu_solve(const LuFact *f, double *rhs) {
    if (!f || !f->ok) return -1;
    int n = f->n;
    /* apply row swaps */
    for (int k = 0; k < n; k++) {
        int p = f->piv[k];
        if (p != k) { double t = rhs[k]; rhs[k] = rhs[p]; rhs[p] = t; }
    }
    /* forward: L y = P b (L unit lower) */
    for (int i = 0; i < n; i++) {
        double s = rhs[i];
        for (int j = 0; j < i; j++) s -= f->lu[i * n + j] * rhs[j];
        rhs[i] = s;
    }
    /* back: U x = y */
    for (int i = n - 1; i >= 0; i--) {
        double s = rhs[i];
        for (int j = i + 1; j < n; j++) s -= f->lu[i * n + j] * rhs[j];
        rhs[i] = s / f->lu[i * n + i];
    }
    return 0;
}

/* Same solve, triangular sweeps in compensated (Neumaier+FMA) arithmetic --
 * see nsum_prod above.  A plain dmat_lu_solve loses digits exactly where a
 * row mixes wildly different magnitudes, which is what a degenerate SDP's
 * augmented KKT does (a free variable split into two nonnegatives that both
 * drift to ~1e6 while their difference stays O(1) puts both scales in every
 * row of L/U).  Kept as a SEPARATE function rather than changed in place:
 * dmat_lu_solve is also the LP/QP simplex basis solve and the SOC/exp-power
 * conic path (socp.c, ipm.c, and sdp.c's own exp/power rows), all validated
 * as they stand, and the extra compensation there only pays for the flops --
 * measured on T36/T81 (DEXP), the changed rounding shifts a step ratio enough
 * to move the accepted point by 1.6e-4, outside those tests' tolerance. */
int dmat_lu_solve_comp(const LuFact *f, double *rhs) {
    if (!f || !f->ok) return -1;
    int n = f->n;
    for (int k = 0; k < n; k++) {
        int p = f->piv[k];
        if (p != k) { double t = rhs[k]; rhs[k] = rhs[p]; rhs[p] = t; }
    }
    for (int i = 0; i < n; i++)
        rhs[i] -= nsum_prod(f->lu + i * n, rhs, i);
    for (int i = n - 1; i >= 0; i--) {
        double t = nsum_prod(f->lu + i * n + i + 1, rhs + i + 1, n - i - 1);
        rhs[i] = (rhs[i] - t) / f->lu[i * n + i];
    }
    return 0;
}

/* Also the rollback inside dmat_lu_factor, which calls it after allocating one
 * of the two arrays -- hence the per-field freedom rather than one release. */
void dmat_lu_free(LuFact *f) {
    if (!f) return;
    free(f->lu);
    free(f->piv);
    free(f);
}

/* ---------------- Jacobi eigenvalue (symmetric) ---------------- */
/* Symmetric eigendecomposition with Jacobi rotations (cyclic, sweep).
 * Convergence: off-diagonal drops quadratically; tolerance 1e-14. */
static void dmat_eig_jacobi_core(int n, const double *A, double *eval, double *evec,
                                 int twosided) {
    int nn = n > 0 ? n : 1;
    double *W = (double *)calloc((size_t)nn * (size_t)nn, sizeof(double));
    double *V = (double *)calloc((size_t)nn * (size_t)nn, sizeof(double));
    if (!W || !V) { free(W); free(V); return; }
    for (int i = 0; i < n * n; i++) W[i] = A[i];
    for (int i = 0; i < n; i++) V[i * n + i] = 1.0;
    /* The convergence test is RELATIVE to ||A||_F. The old absolute 1e-30 was
     * reachable in a few sweeps only when ||A|| was ~1; for any larger matrix
     * the off-diagonal sum never gets below it and every call ran all 100
     * sweeps. 1e-28 * ||A||_F^2 drives the off-diagonal to ~1e-14 of the matrix
     * -- machine precision, so the eigenvalues keep the accuracy the solvers
     * need -- while letting the sweep stop as soon as it truly converges. */
    double fnorm2 = 0.0;
    for (int i = 0; i < n * n; i++) fnorm2 += A[i] * A[i];
    /* An overflowing squared norm must not make every iterate look converged. */
    double tol = isfinite(fnorm2) ? 1e-28 * fnorm2 : 1e-30;
    for (int sweep = 0; sweep < 100; sweep++) {
        double off = 0.0;
        for (int p = 0; p < n; p++)
            for (int q = p + 1; q < n; q++) off += W[p * n + q] * W[p * n + q];
        if (off <= tol) break;
        for (int p = 0; p < n; p++) {
            for (int q = p + 1; q < n; q++) {
                double apq = W[p * n + q];
                if (fabs(apq) < 1e-32) continue;
                double theta = (W[q * n + q] - W[p * n + p]) / (2.0 * apq);
                double t = (theta >= 0.0 ? 1.0 : -1.0) /
                           (fabs(theta) + sqrt(theta * theta + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0), sn = t * c;
                if (twosided) {
                    /* Legacy two-sided update: 2 row passes + 2 column passes.
                     * Reproduces the pre-2026-10-03 rounding exactly (the HSD
                     * path pins it). */
                    for (int k = 0; k < n; k++) {   /* rows (J^T W) */
                        double wp = W[p * n + k], wq = W[q * n + k];
                        W[p * n + k] = c * wp - sn * wq;
                        W[q * n + k] = sn * wp + c * wq;
                    }
                    for (int k = 0; k < n; k++) {   /* columns (W J) */
                        double wp = W[k * n + p], wq = W[k * n + q];
                        W[k * n + p] = c * wp - sn * wq;
                        W[k * n + q] = sn * wp + c * wq;
                    }
                    for (int k = 0; k < n; k++) {   /* V J */
                        double vp = V[k * n + p], vq = V[k * n + q];
                        V[k * n + p] = c * vp - sn * vq;
                        V[k * n + q] = sn * vp + c * vq;
                    }
                } else {
                    /* Symmetric one-sided W' = J^T W J: W stays symmetric, so the
                     * two off-diagonal half-updates are transposes -- write one and
                     * mirror (half the work).  Diagonal via h=t*a_pq; the pivot
                     * (p,q) is the element the rotation annihilates, set to 0. */
                    double app = W[p * n + p], aqq = W[q * n + q], h = t * apq;
                    W[p * n + p] = app - h;
                    W[q * n + q] = aqq + h;
                    W[p * n + q] = 0.0; W[q * n + p] = 0.0;
                    for (int k = 0; k < n; k++) {
                        if (k == p || k == q) continue;
                        double wp = W[k * n + p], wq = W[k * n + q];
                        double np = c * wp - sn * wq, nq = sn * wp + c * wq;
                        W[k * n + p] = np; W[p * n + k] = np;
                        W[k * n + q] = nq; W[q * n + k] = nq;
                    }
                    /* Store V transposed so each rotation traverses two rows. */
                    double *vp_row = V + p * n, *vq_row = V + q * n;
                    for (int k = 0; k < n; k++) {
                        double vp = vp_row[k], vq = vq_row[k];
                        vp_row[k] = c * vp - sn * vq;
                        vq_row[k] = sn * vp + c * vq;
                    }
                }
            }
        }
    }
    for (int i = 0; i < n; i++) eval[i] = W[i * n + i];
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) evec[i * n + j] = twosided ? V[i * n + j] : V[j * n + i];
    free(W); free(V);
}

/* Fast one-sided Jacobi (default) and the legacy two-sided form (HSD path). */
void dmat_eig_jacobi(int n, const double *A, double *eval, double *evec) {
    dmat_eig_jacobi_core(n, A, eval, evec, 0);
}
void dmat_eig_jacobi_twosided(int n, const double *A, double *eval, double *evec) {
    dmat_eig_jacobi_core(n, A, eval, evec, 1);
}

/* ---------------- sparse Cholesky (left-looking) ----------------
 * K = L L', K symmetric positive definite given in CSC (lower
 * triangle: column j with rows i >= j). For each column j:
 *   w = K(:,j) - sum_{k<j, L(j,k)!=0} L(j,k) * L(:,k)
 *   L(j,j) = sqrt(w_j),  L(i,j) = w_i / L(j,j)
 * The row adjacency of L (list of k<j with L(j,k) != 0) is maintained
 * incrementally: when column k completes, each (i,k) is
 * appended to row i's list. Cost ~ O(sum_k nnz(L(:,k))^2) with
 * dynamic fill-in. */
static int *sym_amd(int n, const int *Ap, const int *Ai);

/* Factor K in natural order with the left-looking column algorithm.
 * Returns NULL on bad input, alloc failure, or indefinite pivot. */
static SpChol *spchol_factor_nat_ex(int n, const int *Kp, const int *Ki, const double *Kx,
                                    double *fail_dj) {
    if (n <= 0 || !Kp || !Ki || !Kx) return NULL;
    int **ci = (int **)calloc((size_t)n, sizeof(int *));
    double **cv = (double **)calloc((size_t)n, sizeof(double *));
    int *cn = (int *)calloc((size_t)n, sizeof(int));
    int *cc = (int *)calloc((size_t)n, sizeof(int));
    int **ri = (int **)calloc((size_t)n, sizeof(int *));     /* L' row adjacency */
    double **rv = (double **)calloc((size_t)n, sizeof(double *));
    int *rn = (int *)calloc((size_t)n, sizeof(int));
    int *rc = (int *)calloc((size_t)n, sizeof(int));
    double *w = (double *)calloc((size_t)n, sizeof(double));
    int *mark = (int *)calloc((size_t)n, sizeof(int));
    int *touched = (int *)malloc((size_t)n * sizeof(int));
    if (!ci || !cv || !cn || !cc || !ri || !rv || !rn || !rc || !w || !mark || !touched) {
        /* A partially successful calloc set leaves some of these NULL: free each
         * row array only if its own vector was allocated. */
        for (int j = 0; j < n; j++) { if (ci) free(ci[j]); if (cv) free(cv[j]); if (ri) free(ri[j]); if (rv) free(rv[j]); }
        free(ci); free(cv); free(cn); free(cc);
        free(ri); free(rv); free(rn); free(rc);
        free(w); free(mark); free(touched);
        return NULL;
    }

    for (int j = 0; j < n; j++) {
        int nt = 0;
        /* scatter the lower triangle of K(:,j) */
        for (int p = Kp[j]; p < Kp[j + 1]; p++) {
            int i = Ki[p];
            if (i < j) continue;
            if (mark[i] != j + 1) { mark[i] = j + 1; touched[nt++] = i; w[i] = 0.0; }
            w[i] += Kx[p];
        }
        /* subtract the contributions of previous columns */
        for (int q = 0; q < rn[j]; q++) {
            int k = ri[j][q];
            double ljk = rv[j][q];
            for (int p = 0; p < cn[k]; p++) {
                int i = ci[k][p];
                if (i < j) continue;
                if (mark[i] != j + 1) { mark[i] = j + 1; touched[nt++] = i; w[i] = 0.0; }
                w[i] -= ljk * cv[k][p];
            }
        }
        double dj = w[j];
        if (!(dj > 1e-300)) {   /* not positive definite */
            /* Hand the failing pivot back: its magnitude is the smallest shift
             * that would repair the matrix, so a caller need not guess one. */
            if (fail_dj) *fail_dj = dj;
            for (int q = 0; q < n; q++) { free(ci[q]); free(cv[q]); free(ri[q]); free(rv[q]); }
            free(ci); free(cv); free(cn); free(cc);
            free(ri); free(rv); free(rn); free(rc);
            free(w); free(mark); free(touched);
            return NULL;
        }
        double ljj = sqrt(dj);
        if (cc[j] < nt + 1) {
            int cap = nt + 2;
            int *ti = (int *)realloc(ci[j], (size_t)cap * sizeof(int));
            /* Commit each realloc as it succeeds: a second that fails after the
             * first moved leaves ci[j]/cv[j] pointing at a freed block, and the
             * error handler below would free it a second time. */
            if (ti) ci[j] = ti;
            double *tv = ti ? (double *)realloc(cv[j], (size_t)cap * sizeof(double)) : NULL;
            if (tv) cv[j] = tv;
            if (!ti || !tv) {
                for (int q = 0; q < n; q++) { free(ci[q]); free(cv[q]); free(ri[q]); free(rv[q]); }
                free(ci); free(cv); free(cn); free(cc);
                free(ri); free(rv); free(rn); free(rc);
                free(w); free(mark); free(touched);
                return NULL; }
            cc[j] = cap;
        }
        ci[j][0] = j; cv[j][0] = ljj; cn[j] = 1;
        for (int q = 0; q < nt; q++) {
            int i = touched[q];
            double v = w[i];
            w[i] = 0.0;
            if (i == j) continue;
            v /= ljj;
            if (v == 0.0) continue;
            ci[j][cn[j]] = i; cv[j][cn[j]] = v; cn[j]++;
            if (rc[i] == rn[i]) {
                int cap = rc[i] ? rc[i] * 2 : 4;
                int *ti = (int *)realloc(ri[i], (size_t)cap * sizeof(int));
                if (ti) ri[i] = ti;
                double *tv = ti ? (double *)realloc(rv[i], (size_t)cap * sizeof(double)) : NULL;
                if (tv) rv[i] = tv;
                if (!ti || !tv) {
                    for (int q2 = 0; q2 < n; q2++) { free(ci[q2]); free(cv[q2]); free(ri[q2]); free(rv[q2]); }
                    free(ci); free(cv); free(cn); free(cc);
                    free(ri); free(rv); free(rn); free(rc);
                    free(w); free(mark); free(touched);
                    return NULL; }
                rc[i] = cap;
            }
            ri[i][rn[i]] = j; rv[i][rn[i]] = v; rn[i]++;
        }
        w[j] = 0.0;
    }

    /* pack into CSC */
    SpChol *L = (SpChol *)malloc(sizeof(SpChol));
    if (!L) {
        for (int q = 0; q < n; q++) { free(ci[q]); free(cv[q]); free(ri[q]); free(rv[q]); }
        free(ci); free(cv); free(cn); free(cc);
        free(ri); free(rv); free(rn); free(rc);
        free(w); free(mark); free(touched);
        return NULL;
    }
    int total = 0;
    for (int j = 0; j < n; j++) total += cn[j];
    if (getenv("GMB_DBG_SPCHOL")) fprintf(stderr,"spchol n=%d nnzK=%d nnzL=%d fill=%.2f\n",n,Kp[n],total,(double)total/(Kp[n]>0?Kp[n]:1));
    L->n = n; L->perm = NULL;
    L->Lp = (int *)malloc((size_t)(n + 1) * sizeof(int));
    L->Li = (int *)malloc((size_t)(total > 0 ? total : 1) * sizeof(int));
    L->Lx = (double *)malloc((size_t)(total > 0 ? total : 1) * sizeof(double));
    if (!L->Lp || !L->Li || !L->Lx) {
        free(L->Lp); free(L->Li); free(L->Lx); free(L);
        L = NULL;
    } else {
        int off = 0;
        for (int j = 0; j < n; j++) {
            L->Lp[j] = off;
            for (int p = 0; p < cn[j]; p++) { L->Li[off] = ci[j][p]; L->Lx[off] = cv[j][p]; off++; }
        }
        L->Lp[n] = off;
    }
    for (int q = 0; q < n; q++) { free(ci[q]); free(cv[q]); free(ri[q]); free(rv[q]); }
    free(ci); free(cv); free(cn); free(cc);
    free(ri); free(rv); free(rn); free(rc);
    free(w); free(mark); free(touched);
    return L;
}

/* K u = rhs through the two triangular sweeps, rhs overwritten.  The diagonal
 * is read by a scan of the column rather than assumed at slot 0: the factor
 * does write ci[j][0] = j, and the non-zero off-diagonal rows land after it in
 * the order the column was assembled (scatter, then one block per previously
 * completed column of L' that touches this row) -- which is NOT sorted by row
 * index.  Solve therefore depends on neither the slot convention nor the
 * ordering, and each sweep is O(nnz(L)) with a linear search inside it.
 * Returns -1 when a diagonal is missing or exactly zero; a factor that
 * spchol_factor accepted cannot normally reach that, and the test is there
 * because the alternative is dividing by zero and returning a number that looks
 * like an answer. */
static int spchol_solve_nat(const SpChol *L, double *rhs) {
    if (!L || !rhs) return -1;
    int n = L->n;
    /* forward: L v = rhs (ascending columns) */
    for (int k = 0; k < n; k++) {
        int p0 = L->Lp[k], p1 = L->Lp[k + 1];
        double lkk = 0.0;
        for (int p = p0; p < p1; p++)
            if (L->Li[p] == k) { lkk = L->Lx[p]; break; }
        if (lkk == 0.0) return -1;
        rhs[k] /= lkk;
        double vk = rhs[k];
        for (int p = p0; p < p1; p++) {
            int i = L->Li[p];
            if (i > k) rhs[i] -= L->Lx[p] * vk;
        }
    }
    /* backward: L' u = v (descending columns) */
    for (int k = n - 1; k >= 0; k--) {
        int p0 = L->Lp[k], p1 = L->Lp[k + 1];
        double lkk = 0.0, sum = 0.0;
        for (int p = p0; p < p1; p++) {
            if (L->Li[p] == k) lkk = L->Lx[p];
            else sum += L->Lx[p] * rhs[L->Li[p]];
        }
        if (lkk == 0.0) return -1;
        rhs[k] = (rhs[k] - sum) / lkk;
    }
    return 0;
}

static SpChol *spchol_factor_nat(int n, const int *Kp, const int *Ki, const double *Kx) {
    return spchol_factor_nat_ex(n, Kp, Ki, Kx, NULL);
}

/* Factor K in natural column order (no permutation wrapper).
 * Returns NULL on bad input, alloc failure, or indefinite pivot. */
SpChol *spchol_factor(int n, const int *Kp, const int *Ki, const double *Kx) {
    return spchol_factor_nat(n, Kp, Ki, Kx);
}

/* As spchol_factor, reporting the pivot that failed.  Allocation failure also
 * returns NULL but leaves *fail_dj at 0.0, which tells the two apart. */
SpChol *spchol_factor_fail(int n, const int *Kp, const int *Ki, const double *Kx,
                           double *fail_dj) {
    if (fail_dj) *fail_dj = 0.0;
    if (n <= 0 || !Kp || !Ki || !Kx) return NULL;
    return spchol_factor_nat_ex(n, Kp, Ki, Kx, fail_dj);
}

/* Solve K u = rhs in place through a natural-order factor.  An ordered factor
 * is refused: read in its own order it answers the permuted system, a wrong
 * vector with no error, so its solve is spchol_solve_ord.
 * Returns 0 ok, -1 on an ordered factor or a missing or zero diagonal. */
int spchol_solve(const SpChol *L, double *rhs) {
    if (L && L->perm) return -1;
    return spchol_solve_nat(L, rhs);
}

/* See linalg.h.  For a full lower triangle the factor is exactly the triangle,
 * so the CSC arrays are allocated once and filled column by column. */
SpChol *spchol_factor_dense(int n, const double *Kd) {
    if (n <= 0 || !Kd) return NULL;
    SpChol *L = (SpChol *)calloc(1, sizeof(SpChol));
    if (!L) return NULL;
    long long nnz = (long long)n * (n + 1) / 2;
    L->n = n; L->perm = NULL;
    L->Lp = (int *)malloc((size_t)(n + 1) * sizeof(int));
    L->Li = (int *)malloc((size_t)nnz * sizeof(int));
    L->Lx = (double *)malloc((size_t)nnz * sizeof(double));
    double *w = (double *)malloc((size_t)n * sizeof(double));
    if (!L->Lp || !L->Li || !L->Lx || !w) { free(w); spchol_free(L); return NULL; }
    int p = 0;
    for (int j = 0; j < n; j++) {
        L->Lp[j] = p;
        for (int i = j; i < n; i++) { L->Li[p] = i; L->Lx[p] = 0.0; p++; }
    }
    L->Lp[n] = p;
    for (int j = 0; j < n; j++) {
        for (int i = j; i < n; i++) w[i - j] = Kd[(size_t)i * n + j];
        for (int k = 0; k < j; k++) {
            double ljk = L->Lx[L->Lp[k] + (j - k)];   /* L(j,k): column k, row j */
            if (ljk == 0.0) continue;
            int pk = L->Lp[k];
            for (int i = j; i < n; i++) w[i - j] -= ljk * L->Lx[pk + (i - k)];
        }
        double dj = w[0];
        if (!(dj > 1e-300)) { free(w); spchol_free(L); return NULL; }
        double ljj = sqrt(dj);
        L->Lx[L->Lp[j]] = ljj;
        for (int i = j + 1; i < n; i++) L->Lx[L->Lp[j] + (i - j)] = w[i - j] / ljj;
    }
    free(w);
    return L;
}

/* Batched solve: K * B = R with B row-major (row*nrhs + col).  Same per-RHS
 * operation order as spchol_solve_nat (the backward sum is accumulated in the
 * same ascending-column order into one accumulator per RHS), so each column of
 * the result is bit-identical to solving it alone; the factor is traversed once
 * instead of nrhs times.  Natural-order factors only, as spchol_solve.
 * Returns 0 ok, -1 on NULL, an ordered factor or a zero diagonal. */
int spchol_solve_all(const SpChol *L, double *B, int nrhs) {
    if (!L || !B || nrhs < 1 || L->perm) return -1;
    int n = L->n;
    double *acc = (double *)calloc((size_t)nrhs, sizeof(double));
    if (!acc) return -1;
    for (int k = 0; k < n; k++) {
        int p0 = L->Lp[k], p1 = L->Lp[k + 1];
        double lkk = 0.0;
        for (int p = p0; p < p1; p++) if (L->Li[p] == k) { lkk = L->Lx[p]; break; }
        if (lkk == 0.0) { free(acc); return -1; }
        double *bk = B + (size_t)k * nrhs;
        for (int r = 0; r < nrhs; r++) bk[r] /= lkk;
        for (int p = p0; p < p1; p++) {
            int i = L->Li[p];
            if (i <= k) continue;
            double l = L->Lx[p];
            double *bi = B + (size_t)i * nrhs;
            for (int r = 0; r < nrhs; r++) bi[r] -= l * bk[r];
        }
    }
    for (int k = n - 1; k >= 0; k--) {
        int p0 = L->Lp[k], p1 = L->Lp[k + 1];
        double lkk = 0.0;
        for (int p = p0; p < p1; p++) if (L->Li[p] == k) { lkk = L->Lx[p]; break; }
        if (lkk == 0.0) { free(acc); return -1; }
        for (int r = 0; r < nrhs; r++) acc[r] = 0.0;
        for (int p = p0; p < p1; p++) {
            int i = L->Li[p];
            if (i <= k) continue;
            double l = L->Lx[p];
            const double *bi = B + (size_t)i * nrhs;
            for (int r = 0; r < nrhs; r++) acc[r] += l * bi[r];
        }
        double *bk = B + (size_t)k * nrhs;
        for (int r = 0; r < nrhs; r++) bk[r] = (bk[r] - acc[r]) / lkk;
    }
    free(acc);
    return 0;
}

/* Fill-reducing wrapper: apply AMD to K, factor the permuted matrix, and keep
 * the permutation so spchol_solve_ord can undo it.  A quasi-definite KKT factored
 * in natural order can carry orders-of-magnitude more fill than the same matrix
 * ordered (Clarabel/qdldl use exactly this: static AMD + sparse factor).
 * `perm` is owned by this call (freed here on failure), so the public wrappers
 * below decide whether it came from AMD or from the caller's cache. */
static SpChol *spchol_factor_ordered(int n, const int *Kp, const int *Ki,
                                     const double *Kx, int *perm) {
    if (n <= 0 || !Kp || !Ki || !Kx) { free(perm); return NULL; }
    if (!perm) return spchol_factor_nat(n, Kp, Ki, Kx);   /* natural order */
    int *iperm = (int *)malloc((size_t)n * sizeof(int));
    int *pKp = (int *)malloc((size_t)(n + 1) * sizeof(int));
    if (!iperm || !pKp) { free(iperm); free(pKp); free(perm); return NULL; }
    for (int k = 0; k < n; k++) iperm[perm[k]] = k;
    int nnz = Kp[n];
    int *pKi = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    double *pKx = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    if (!pKi || !pKx) { free(pKi); free(pKx); free(iperm); free(pKp); free(perm); return NULL; }
    /* count the permuted lower triangle */
    for (int k = 0; k <= n; k++) pKp[k] = 0;
    for (int j = 0; j < n; j++)
        for (int p = Kp[j]; p < Kp[j + 1]; p++) {
            int i = Ki[p];
            if (i < j) continue;
            int a = iperm[i], b = iperm[j];
            pKp[(a < b ? a : b) + 1]++;
        }
    for (int k = 0; k < n; k++) pKp[k + 1] += pKp[k];
    {   int *w = (int *)malloc((size_t)n * sizeof(int));
        if (!w) { free(pKi); free(pKx); free(iperm); free(pKp); free(perm); return NULL; }
        for (int k = 0; k < n; k++) w[k] = pKp[k];
        for (int j = 0; j < n; j++)
            for (int p = Kp[j]; p < Kp[j + 1]; p++) {
                int i = Ki[p];
                if (i < j) continue;
                int a = iperm[i], b = iperm[j];
                int col = a < b ? a : b, row = a < b ? b : a;
                pKi[w[col]] = row; pKx[w[col]] = Kx[p]; w[col]++;
            }
        free(w);
    }
    SpChol *L = spchol_factor_nat(n, pKp, pKi, pKx);
    free(pKi); free(pKx); free(iperm); free(pKp);
    if (L) L->perm = perm; else free(perm);
    return L;
}

/* AMD-order the pattern and factor; the permutation is computed here. */
SpChol *spchol_factor_ord(int n, const int *Kp, const int *Ki, const double *Kx) {
    if (n <= 0 || !Kp || !Ki || !Kx) return NULL;
    return spchol_factor_ordered(n, Kp, Ki, Kx, sym_amd(n, Kp, Ki));
}

/* The ordering alone, so a caller can cache it across value-only updates. */
int *spchol_order(int n, const int *Kp, const int *Ki) {
    if (n <= 0 || !Kp || !Ki) return NULL;
    return sym_amd(n, Kp, Ki);
}

/* Factor through a caller-supplied permutation (copied; the caller keeps theirs). */
SpChol *spchol_factor_perm(int n, const int *Kp, const int *Ki, const double *Kx,
                           const int *perm) {
    if (n <= 0 || !Kp || !Ki || !Kx || !perm) return NULL;
    int *p = (int *)malloc((size_t)n * sizeof(int));
    if (!p) return NULL;
    for (int k = 0; k < n; k++) p[k] = perm[k];
    return spchol_factor_ordered(n, Kp, Ki, Kx, p);
}

/* Solve through an ordered factor, permuting rhs forth and back.
 * Returns 0 ok, -1 on NULL input, alloc failure, or solve failure. */
int spchol_solve_ord(const SpChol *L, double *rhs) {
    if (!L || !rhs) return -1;
    if (!L->perm) return spchol_solve_nat(L, rhs);
    int n = L->n;
    double *t = (double *)malloc((size_t)n * sizeof(double));
    if (!t) return -1;
    for (int k = 0; k < n; k++) t[k] = rhs[L->perm[k]];
    int rc = spchol_solve_nat(L, t);
    for (int k = 0; k < n; k++) rhs[L->perm[k]] = t[k];
    free(t);
    return rc;
}

/* Release a sparse Cholesky factor and its ordering. NULL-safe. */
void spchol_free(SpChol *L) {
    if (!L) return;
    free(L->Lp); free(L->Li); free(L->Lx); free(L->perm);
    free(L);
}

/* ===================== sparse LU (partial pivoting) =====================
 * Right-looking Gaussian elimination on a sparse CSC matrix with partial
 * (row) pivoting. The working matrix is kept as sparse rows; L multipliers are
 * stored in-place in the strictly-lower positions so a row swap exchanges L and
 * U parts together. Fill-in is handled with a dense marker (w/stamp) per axpy.
 * Result: P A = L U with L unit-lower (CSC) and U upper (CSR by position-row). */
typedef struct {
    int nz, cap, active; /* [0,active) holds completed L columns */
    unsigned long long cols; /* modulo-64 presence filter for [active,nz) */
    int *ci;
    double *cv;
} SRow;

/* A row of the working matrix is an unordered list of (column, value) slots,
 * a single namespace for both halves of the factor: slots at a column already
 * passed hold the L multipliers, slots ahead hold the working U row, which is
 * what lets a pivot swap exchange L and U content together.
 * srow_get finds the FIRST slot with a given column, and that is a contract
 * rather than an accident of the loop: a row carrying the same column twice
 * would be read as its first copy by the pivot search while the axpy update
 * stages the row as w[col] = rows[i].cv[a], which keeps the LAST copy.  The
 * factorisation would then be of a matrix that is neither copy, and no error
 * would say so.  Rows are built from the input CSC one entry at a time with no
 * summation, so the distinct-positions requirement of the header is enforced by
 * the caller: the conic KKT comes through tri3_to_csc, which merges repeated
 * (row,column) triplets into their sum before handing the matrix over. */
/* Only unfinished columns are queried. A missing bit proves absence;
 * collisions merely fall through to the exact search. Rebuild the signature
 * after each row update, and move it with the row during pivoting. */
static int srow_get(const SRow *r, int col) {
    if (!(r->cols & (1ULL << (col & 63)))) return -1;
    for (int q = r->active; q < r->nz; q++) if (r->ci[q] == col) return q;
    return -1;
}

/* ---- fill-reducing ordering (minimum degree) ---- */
/* Set insert with a linear duplicate scan: returns 0 when x was already in the
 * list (so an adjacency list really is a set) and -1 only when the growth
 * failed.  The dedup is what lets the ORDERING tolerate a sparsity pattern that
 * repeats an edge -- the factorisation cannot, see srow_get.  A caller that
 * gets -1 abandons the ordering instead of truncating it, and sym_amd returns
 * NULL, which sends splu_factor back to the natural column order: a worse fill,
 * never a wrong answer. */
static int amd_add(int **a, int *cnt, int *cap, int x) {
    for (int q = 0; q < *cnt; q++) if ((*a)[q] == x) return 0;
    if (*cnt == *cap) {
        int nc = *cap ? *cap * 2 : 8;
        int *na = (int *)realloc(*a, (size_t)nc * sizeof(int));
        if (!na) return -1;
        *a = na; *cap = nc;
    }
    (*a)[(*cnt)++] = x;
    return 0;
}

/* Minimum-degree fill-reducing ordering of a symmetric sparsity pattern.
 * (Ap,Ai) is CSC; each entry (i,j) is treated as an undirected edge i-j.
 * Returns perm[n] (perm[k] = original index placed at position k), or NULL.
 * Explicit-fill minimum degree with a bounded index by degree; used to order the
 * augmented conic KKT system before the sparse LU (the natural order can give
 * 80x fill-in there). */
static int ctz64(unsigned long long x);

static int *sym_amd(int n, const int *Ap, const int *Ai) {
    if (n <= 0 || !Ap || !Ai) return NULL;
    if (primal_cb_iter_on) primal_cb_iter(84);
    int **adj = (int **)calloc((size_t)n, sizeof(int *));
    int *deg = (int *)calloc((size_t)n, sizeof(int));
    int *cap = (int *)calloc((size_t)n, sizeof(int));
    int *rem = (int *)calloc((size_t)n, sizeof(int));
    int *seen = (int *)calloc((size_t)n, sizeof(int));
    int *nbr = (int *)malloc((size_t)n * sizeof(int));
    int *perm = (int *)malloc((size_t)n * sizeof(int));
    if (!adj || !deg || !cap || !rem || !seen || !nbr || !perm) {
        if (adj) for (int i = 0; i < n; i++) free(adj[i]);
        free(adj); free(deg); free(cap); free(rem); free(seen); free(nbr); free(perm);
        return NULL;
    }
    int ok = 1;
    for (int j = 0; j < n && ok; j++)
        for (int p = Ap[j]; p < Ap[j + 1] && ok; p++) {
            int i = Ai[p];
            if (i == j || i < 0 || i >= n) continue;
            if (amd_add(&adj[i], &deg[i], &cap[i], j) || amd_add(&adj[j], &deg[j], &cap[j], i)) ok = 0;
        }
    /* One bit per node in its current degree bucket, capped at 512 KiB.
     * Scanning each bucket in index order preserves the old tie break. */
    size_t words = ((size_t)n + 63) / 64;
    unsigned long long *bucket = NULL;
    if ((size_t)n <= (512u * 1024u / sizeof(*bucket)) / words) {
        bucket = calloc((size_t)n * words, sizeof(*bucket));
        if (bucket) for (int i = 0; i < n; i++)
            bucket[(size_t)deg[i] * words + i / 64] |= 1ULL << (i & 63);
    }
    int sst = 0;
    for (int step = 0; step < n && ok; step++) {
        int v = -1;
        if (bucket) {
            for (int d = 0; d < n && v < 0; d++)
                for (size_t w = 0; w < words; w++) {
                    unsigned long long bits = bucket[(size_t)d * words + w];
                    if (bits) { v = (int)(64 * w) + ctz64(bits); break; }
                }
        } else {
            for (int i = 0; i < n; i++) if (!rem[i] && (v < 0 || deg[i] < deg[v])) v = i;
        }
        if (v < 0) { ok = 0; break; }
        perm[step] = v; rem[v] = 1;
        int nn = 0;
        for (int q = 0; q < deg[v]; q++) { int u = adj[v][q]; if (!rem[u]) nbr[nn++] = u; }
        if (bucket) {
            bucket[(size_t)deg[v] * words + v / 64] &= ~(1ULL << (v & 63));
            for (int a = 0; a < nn; a++) {
                int u = nbr[a];
                bucket[(size_t)deg[u] * words + u / 64] &= ~(1ULL << (u & 63));
            }
        }
        for (int a = 0; a < nn; a++) { int u = nbr[a];   /* detach v */
            for (int q = 0; q < deg[u]; q++) if (adj[u][q] == v) { adj[u][q] = adj[u][deg[u] - 1]; deg[u]--; break; } }
        for (int a = 0; a < nn && ok; a++) { int u = nbr[a];   /* fill: neighbourhood -> clique */
            sst++;
            for (int q = 0; q < deg[u]; q++) seen[adj[u][q]] = sst;
            for (int b = 0; b < nn; b++) { int w = nbr[b];
                if (w == u || seen[w] == sst) continue;
                if (amd_add(&adj[u], &deg[u], &cap[u], w) || amd_add(&adj[w], &deg[w], &cap[w], u)) { ok = 0; break; } }
        }
        if (bucket) for (int a = 0; a < nn; a++) {
            int u = nbr[a];
            bucket[(size_t)deg[u] * words + u / 64] |= 1ULL << (u & 63);
        }
    }
    free(bucket);
    for (int i = 0; i < n; i++) free(adj[i]);
    free(adj); free(deg); free(cap); free(rem); free(seen); free(nbr);
    if (!ok) { free(perm); return NULL; }
    return perm;
}

/* Public wrapper: the fill-reducing ordering alone, so a caller with a fixed
 * pattern (the sparse conic IPM, which rebuilds only the values each iteration)
 * computes it once and reuses it via splu_factor_ord. */
int *sym_amd_order(int n, const int *Ap, const int *Ai) { return sym_amd(n, Ap, Ai); }

/* Reverse Cuthill-McKee: a banded ordering in O(nnz), no dynamic fill model.
 * A cheap alternative to min-degree; any permutation is a valid column order,
 * so it trades fill for setup time without touching the solution. */
int *sym_rcm_order(int n, const int *Ap, const int *Ai) {
    if (n <= 0 || !Ap || !Ai) return NULL;
    if (primal_cb_iter_on) primal_cb_iter(84);
    int *deg = (int *)calloc((size_t)n, sizeof(int));
    int *off = (int *)malloc((size_t)(n + 1) * sizeof(int));
    int *adj = (int *)malloc((size_t)(Ai ? Ap[n] * 2 + n : 1) * sizeof(int));
    int *perm = (int *)malloc((size_t)n * sizeof(int));
    int *q = (int *)malloc((size_t)n * sizeof(int));
    char *done = (char *)calloc((size_t)n, 1);
    if (!deg || !off || !adj || !perm || !q || !done) { free(deg); free(off); free(adj); free(perm); free(q); free(done); return NULL; }
    for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) { int i = Ai[p]; if (i != j && i >= 0 && i < n) { deg[i]++; deg[j]++; } }
    off[0] = 0; for (int i = 0; i < n; i++) off[i + 1] = off[i] + deg[i];
    { int *cur = (int *)malloc((size_t)(n + 1) * sizeof(int));
      if (!cur) { free(deg); free(off); free(adj); free(perm); free(q); free(done); return NULL; }
      for (int i = 0; i <= n; i++) cur[i] = off[i];
      for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) { int i = Ai[p]; if (i != j && i >= 0 && i < n) { adj[cur[j]++] = i; adj[cur[i]++] = j; } }
      free(cur); }
    int np = 0;
    for (int root = 0; root < n; root++) {
        if (done[root]) continue;
        int head = 0, tail = 0; q[tail++] = root; done[root] = 1;
        while (head < tail) {
            int v = q[head++]; perm[np++] = v;
            /* neighbours of v not yet queued, by ascending degree (insertion sort) */
            int b = head;
            for (int p = off[v]; p < off[v + 1]; p++) { int u = adj[p]; if (!done[u]) { done[u] = 1; q[tail++] = u; } }
            for (int a = b + 1; a < tail; a++) { int u = q[a], du = deg[u], k = a - 1;
                while (k >= b && deg[q[k]] > du) { q[k + 1] = q[k]; k--; } q[k + 1] = u; }
        }
    }
    /* reverse */
    for (int i = 0; i < n / 2; i++) { int t = perm[i]; perm[i] = perm[n - 1 - i]; perm[n - 1 - i] = t; }
    free(deg); free(off); free(adj); free(q); free(done);
    return perm;
}

/* History-friendly entry point: ordering computed here, then factored. */
SpluFact *splu_factor(int n, const int *Ap, const int *Ai, const double *Ax) {
    int *q = sym_amd(n, Ap, Ai);
    SpluFact *F = splu_factor_ord(n, Ap, Ai, Ax, q);
    free(q);
    return F;
}


/* Factor A in CSC with partial (row) pivoting and a fill-reducing COLUMN
 * ordering.  The ordering is applied while the rows are scattered, not as a
 * later renumbering: the working matrix is already A with its columns
 * permuted, and the row swaps move whole SRow records, so the factor held on
 * return is of P A Q, with perm[] naming the rows and qperm[] the columns.
 * splu_solve is what undoes both, so a caller hands in an UNPERMUTED rhs and
 * reads an unpermuted solution -- the permutations are internal bookkeeping,
 * never a contract the caller has to remember.
 * Failure is always NULL and never a partial factor: either the column has no
 * pivot left above 1e-300 (singular, and the caller regularises and retries) or
 * a row could not grow to hold its fill.  The second mode is the one to know
 * about, because it breaks out with the working rows half updated -- an
 * inconsistent factor -- which is why every exit frees `rows` and why nothing
 * is published on that path.  On success the rows are scanned once more to
 * split the factor into L (CSC, unit diagonal implicit) and U (CSR by
 * position row), and from there the struct owns every array. */
/* Index of the lowest set bit of x != 0, portable C99 (De Bruijn multiply;
 * the library uses no compiler builtins).  Checked against a naive loop on
 * all 64 positions. */
/* Append row position i to the row list of column col (grown by doubling).
 * 0 ok, 1 out of memory (the list is left as it was). */
static int cl_push(int **cl, int *cln, int *clcap, int col, int i) {
    if (cln[col] == clcap[col]) {
        int nc = clcap[col] ? 2 * clcap[col] : 4;
        int *a = (int *)realloc(cl[col], (size_t)nc * sizeof(int));
        if (!a) return 1;
        cl[col] = a; clcap[col] = nc;
    }
    cl[col][cln[col]++] = i;
    return 0;
}
/* qsort order of row positions. */
static int cl_cmp(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }

static int ctz64(unsigned long long x) {
    static const int idx[64] = {
         0,  1, 48,  2, 57, 49, 28,  3, 61, 58, 50, 42, 38, 29, 17,  4,
        62, 55, 59, 36, 53, 51, 43, 22, 45, 39, 33, 30, 24, 18, 12,  5,
        63, 47, 56, 27, 60, 41, 37, 16, 54, 35, 52, 21, 44, 32, 23, 11,
        46, 26, 40, 15, 34, 20, 31, 10, 25, 14, 19,  9, 13,  8,  7,  6 };
    return idx[((x & (0ULL - x)) * 0x03f79d71b4cb0a89ULL) >> 58];
}
static SpluFact *splu_factor_impl(int n, const int *Ap, const int *Ai, const double *Ax, const int *qperm_in, int keep_zeros) {
    if (n < 0 || !Ap) return NULL;
    if (primal_cb_iter_on) primal_cb_iter(79);
    SpluFact *F = (SpluFact *)calloc(1, sizeof(SpluFact));
    SRow *rows = (SRow *)calloc((size_t)(n > 0 ? n : 1), sizeof(SRow));
    int *rc = (int *)calloc((size_t)(n > 0 ? n : 1), sizeof(int));
    if (!F || !rows || !rc) { free(F); free(rows); free(rc); return NULL; }
    F->n = n;
    /* column ordering: the caller's (fill-reducing, reused across calls) or the
     * natural one. Any permutation is valid; a stale one only costs fill, so a
     * cached ordering from a fixed pattern is safe. */
    int *qperm = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    int *iperm = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    if (!qperm || !iperm) { free(qperm); free(iperm); free(F); free(rows); free(rc); return NULL; }
    for (int k = 0; k < n; k++) { qperm[k] = qperm_in ? qperm_in[k] : k; iperm[qperm[k]] = k; }
    F->qperm = qperm;
    for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) rc[Ai[p]]++;
    for (int i = 0; i < n; i++) {
        rows[i].cap = rc[i] > 0 ? rc[i] : 1; rows[i].nz = 0;
        rows[i].ci = (int *)malloc((size_t)rows[i].cap * sizeof(int));
        rows[i].cv = (double *)malloc((size_t)rows[i].cap * sizeof(double));
        if (!rows[i].ci || !rows[i].cv) { free(rc); for (int q=0;q<=i;q++){free(rows[q].ci);free(rows[q].cv);} free(rows); free(F); return NULL; }
    }
    for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) {
        int i = Ai[p]; rows[i].ci[rows[i].nz] = iperm[j]; rows[i].cv[rows[i].nz] = Ax[p]; rows[i].nz++;
        rows[i].cols |= 1ULL << (iperm[j] & 63);
    }
    free(iperm); free(rc);
    F->perm = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    double *w = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    int *wst = (int *)calloc((size_t)(n > 0 ? n : 1), sizeof(int));
    int *touch = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    int *slot = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    if (!F->perm || !w || !wst || !touch || !slot) { free(slot);free(w);free(wst);free(touch); for(int i=0;i<n;i++){free(rows[i].ci);free(rows[i].cv);} free(rows); splu_free(F); return NULL; }
    for (int i = 0; i < n; i++) F->perm[i] = i;
    /* Exact column incidence. At most 8 MiB of optional acceleration;
     * allocation failure or a larger matrix retains the row-scan path.
     * Bits name physical row positions and follow every row swap. */
    size_t words=((size_t)n+63)/64;if(!words)words=1;
    unsigned long long *inc=NULL;
    int *cand=NULL;
    if((size_t)n<=((size_t)8*1024*1024)/(words*sizeof(*inc))) {
        inc=calloc((size_t)(n?n:1)*words,sizeof(*inc));
        cand=malloc((size_t)(n?n:1)*sizeof(int));
        if(!inc||!cand){free(inc);free(cand);inc=NULL;cand=NULL;}
    }
    if(inc)for(int i=0;i<n;i++)for(int a=0;a<rows[i].nz;a++)
        inc[(size_t)rows[i].ci[a]*words+(size_t)i/64]|=1ULL<<(i&63);
    /* Above the bitset's budget (n ~ 8192), per-column lists of row positions
     * instead of scanning every row at every pivot (that scan was 93% of a
     * 2000-exp-cone solve, attempts.md F83).  A list is a SUPERSET of the rows
     * holding the column: fill appends, a swap appends the new position, a stale
     * entry is rejected by srow_get.  At step k the list is deduplicated and
     * sorted, so the candidates -- and the pivot a tie picks -- are exactly those
     * of the scan, in its ascending order.  GMB_SPLU_SCAN forces the scan (the
     * parity test).  Allocation failure retains the scan. */
    int **cl=NULL,*cln=NULL,*clcap=NULL,*fst=NULL,*cmk=NULL;
    if(!inc&&n>0&&!getenv("GMB_SPLU_SCAN")) {
        cl=calloc((size_t)n,sizeof(*cl));cln=calloc((size_t)n,sizeof(int));clcap=calloc((size_t)n,sizeof(int));
        fst=calloc((size_t)n,sizeof(int));cmk=calloc((size_t)n,sizeof(int));cand=malloc((size_t)n*sizeof(int));
        int bad=!cl||!cln||!clcap||!fst||!cmk||!cand;
        for(int i=0;i<n&&!bad;i++)for(int a=0;a<rows[i].nz&&!bad;a++)
            if(cl_push(cl,cln,clcap,rows[i].ci[a],i))bad=1;
        if(bad){if(cl)for(int c=0;c<n;c++)free(cl[c]);free(cl);free(cln);free(clcap);free(fst);free(cmk);free(cand);
            cl=NULL;cln=clcap=fst=cmk=cand=NULL;}
    }
    int stamp = 0, singular = 0;
    for (int k = 0; k < n; k++) {
        /* Slots remain valid until their own row is eliminated. Row swaps
         * must move the cached slot too; no arithmetic order changes. */
        int pk = slot[k] = srow_get(&rows[k], k);
        int p = k; double best = pk >= 0 ? fabs(rows[k].cv[pk]) : 0.0;
        int ncand=0;
        if(inc) {
            for(size_t word=(size_t)k/64;word<words;word++) {
                unsigned long long bits=inc[(size_t)k*words+word];
                while(bits) {
                    int i=(int)(word*64)+ctz64(bits);bits&=bits-1;
                    if(i<=k)continue;
                    cand[ncand++]=i;
                    int q=slot[i]=srow_get(&rows[i],k);
                    double v=q>=0?fabs(rows[i].cv[q]):0;
                    if(v>best){best=v;p=i;}
                }
            }
        } else if(cl) {
            for(int t=0;t<cln[k];t++) {
                int i=cl[k][t];
                if(i<=k||cmk[i]==k+1)continue;
                cmk[i]=k+1;
                int q=slot[i]=srow_get(&rows[i],k);
                if(q>=0)cand[ncand++]=i;
            }
            free(cl[k]);cl[k]=NULL;cln[k]=clcap[k]=0;   /* column k is done */
            qsort(cand,(size_t)ncand,sizeof(int),cl_cmp);
            for(int c=0;c<ncand;c++) {
                int i=cand[c];double v=fabs(rows[i].cv[slot[i]]);
                if(v>best){best=v;p=i;}
            }
        } else {
            for(int i=k+1;i<n;i++) {
                int q=slot[i]=srow_get(&rows[i],k);
                double v=q>=0?fabs(rows[i].cv[q]):0;
                if(v>best){best=v;p=i;}
            }
        }
        if (best < 1e-300) { singular = 1; break; }
        if (p != k) { SRow tr = rows[k]; rows[k] = rows[p]; rows[p] = tr; int tp = F->perm[k]; F->perm[k] = F->perm[p]; F->perm[p] = tp; int ts = slot[k]; slot[k] = slot[p]; slot[p] = ts; }
        if(cl&&p!=k)   /* the former pivot row now sits at position p */
            for(int a=rows[p].active;a<rows[p].nz&&!singular;a++) {
                int col=rows[p].ci[a];
                if(col>k&&cl_push(cl,cln,clcap,col,p))singular=2;
            }
        if (singular) break;
        if(inc&&p!=k) {
            /* Clear the union first, then install both swapped row patterns. */
            for(int side=0;side<2;side++) {
                int row=side?p:k;
                for(int a=rows[row].active;a<rows[row].nz;a++) {
                    int col=rows[row].ci[a];if(col<k)continue;
                    inc[(size_t)col*words+(size_t)k/64]&=~(1ULL<<(k&63));
                    inc[(size_t)col*words+(size_t)p/64]&=~(1ULL<<(p&63));
                }
            }
            for(int side=0;side<2;side++) {
                int row=side?p:k;
                for(int a=rows[row].active;a<rows[row].nz;a++) {
                    int col=rows[row].ci[a];if(col<k)continue;
                    inc[(size_t)col*words+(size_t)row/64]|=1ULL<<(row&63);
                }
            }
        }
        int qk = slot[k];
        double piv = rows[k].cv[qk];
        for (int ci=0;ci<((inc||cl)?ncand:n-k-1);ci++) {
            int i=(inc||cl)?cand[ci]:k+1+ci;
            int qi = slot[i];
            if (qi < 0) continue;
            double aik = rows[i].cv[qi];
            if (aik == 0.0 && !keep_zeros) { continue; }
            double mult = aik / piv;
            rows[i].cv[qi] = mult;                 /* store L[i][k] in place */
            /* rows[i](cols>k) -= mult * rows[k](cols>k), with fill via marker */
            stamp++;
            int nt = 0;
            for (int a = rows[i].active; a < rows[i].nz; a++) { int col = rows[i].ci[a]; if (col > k) { if(inc)inc[(size_t)col*words+(size_t)i/64]&=~(1ULL<<(i&63)); w[col] = rows[i].cv[a]; wst[col] = stamp; touch[nt++] = col; } }
            for (int a = rows[k].active; a < rows[k].nz; a++) {
                int col = rows[k].ci[a]; if (col <= k) continue;
                double sub = mult * rows[k].cv[a];
                if (wst[col] != stamp) { wst[col] = stamp; w[col] = 0.0; touch[nt++] = col; if (cl) fst[col] = stamp; }
                w[col] -= sub;
            }
            /* rebuild rows[i]: keep cols<=k (L part + the mult at col k), then cols>k from w */
            int newnz = rows[i].active;
            for (int a = rows[i].active; a < rows[i].nz; a++) if (rows[i].ci[a] <= k) { rows[i].ci[newnz] = rows[i].ci[a]; rows[i].cv[newnz] = rows[i].cv[a]; newnz++; }
            rows[i].active = newnz;
            int need = newnz + nt;
            if (need > rows[i].cap) {
                int nc = need * 2 + 4;
                /* Commit each realloc as it succeeds: a second that fails after
                 * the first moved leaves rows[i].ci/cv pointing at a freed block
                 * that the caller's cleanup would free again. */
                int *ni = (int *)realloc(rows[i].ci, (size_t)nc * sizeof(int));
                if (ni) rows[i].ci = ni;
                double *nv = ni ? (double *)realloc(rows[i].cv, (size_t)nc * sizeof(double)) : NULL;
                if (nv) rows[i].cv = nv;
                if (!ni || !nv) { singular = 2; break; }
                rows[i].cap = nc;
            }
            rows[i].cols = 0;
            for (int a = 0; a < nt; a++) { int col = touch[a]; double v = w[col]; if (keep_zeros || v != 0.0) { if(inc)inc[(size_t)col*words+(size_t)i/64]|=1ULL<<(i&63);
                if (cl && fst[col] == stamp && cl_push(cl,cln,clcap,col,i)) singular = 2;   /* fill: a new column of row i */
                rows[i].cols |= 1ULL << (col & 63); rows[i].ci[newnz] = col; rows[i].cv[newnz] = v; newnz++; } }
            rows[i].nz = newnz;
        }
        if (singular) break;
    }
    free(w); free(wst); free(touch); free(slot);free(inc);free(cand);
    if(cl)for(int c=0;c<n;c++)free(cl[c]);
    free(cl);free(cln);free(clcap);free(fst);free(cmk);
    if (singular) {
        for (int i = 0; i < n; i++) { free(rows[i].ci); free(rows[i].cv); }
        free(rows); splu_free(F);
        return NULL;
    }
    /* extract L (CSC, unit diagonal implicit) and U (CSR by position-row) */
    int *lcnt = (int *)calloc((size_t)(n > 0 ? n : 1), sizeof(int));
    int *ucnt = (int *)calloc((size_t)(n > 0 ? n : 1), sizeof(int));
    if (!lcnt || !ucnt) { free(lcnt);free(ucnt); for(int i=0;i<n;i++){free(rows[i].ci);free(rows[i].cv);} free(rows); splu_free(F); return NULL; }
    for (int i = 0; i < n; i++)
        for (int a = 0; a < rows[i].nz; a++) { int col = rows[i].ci[a]; if (col < i) lcnt[col]++; else ucnt[i]++; }
    F->Lp = (int *)malloc((size_t)(n + 1) * sizeof(int));
    F->Up = (int *)malloc((size_t)(n + 1) * sizeof(int));
    if (!F->Lp || !F->Up) { free(lcnt);free(ucnt); for(int i=0;i<n;i++){free(rows[i].ci);free(rows[i].cv);} free(rows); splu_free(F); return NULL; }
    F->Lp[0] = 0; for (int j = 0; j < n; j++) F->Lp[j + 1] = F->Lp[j] + lcnt[j];
    F->Up[0] = 0; for (int i = 0; i < n; i++) F->Up[i + 1] = F->Up[i] + ucnt[i];
    int lnz = F->Lp[n], unz = F->Up[n];
    if (getenv("GMB_DBG_SPCHOL")) fprintf(stderr,"splu n=%d nnzA=%d nnzLU=%d fill=%.2f\n",n,Ap[n],lnz+unz,(double)(lnz+unz)/(Ap[n]>0?Ap[n]:1));
    F->Li = (int *)malloc((size_t)(lnz > 0 ? lnz : 1) * sizeof(int));
    F->Lx = (double *)malloc((size_t)(lnz > 0 ? lnz : 1) * sizeof(double));
    F->Ui = (int *)malloc((size_t)(unz > 0 ? unz : 1) * sizeof(int));
    F->Ux = (double *)malloc((size_t)(unz > 0 ? unz : 1) * sizeof(double));
    if (!F->Li || !F->Lx || !F->Ui || !F->Ux) { free(lcnt);free(ucnt); for(int i=0;i<n;i++){free(rows[i].ci);free(rows[i].cv);} free(rows); splu_free(F); return NULL; }
    int *lc = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    int *uc = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    if (!lc || !uc) { free(lc);free(uc);free(lcnt);free(ucnt); for(int i=0;i<n;i++){free(rows[i].ci);free(rows[i].cv);} free(rows); splu_free(F); return NULL; }
    for (int j = 0; j < n; j++) lc[j] = F->Lp[j];
    for (int i = 0; i < n; i++) uc[i] = F->Up[i];
    for (int i = 0; i < n; i++)
        for (int a = 0; a < rows[i].nz; a++) {
            int col = rows[i].ci[a]; double v = rows[i].cv[a];
            if (col < i) { F->Li[lc[col]] = i; F->Lx[lc[col]] = v; lc[col]++; }
            else { F->Ui[uc[i]] = col; F->Ux[uc[i]] = v; uc[i]++; }
        }
    free(lc); free(uc); free(lcnt); free(ucnt);
    for (int i = 0; i < n; i++) { free(rows[i].ci); free(rows[i].cv); }
    free(rows);
    return F;
}

SpluFact *splu_factor_ord(int n, const int *Ap, const int *Ai, const double *Ax, const int *qperm_in) {
    return splu_factor_impl(n, Ap, Ai, Ax, qperm_in, 0);
}

/* As splu_factor_ord, but entries that are exactly zero are KEPT in L and U (a zero multiplier, a zero
 * fill): the structure then depends only on the pattern and the pivot order, not on cancellations, which
 * is what splu_refactor needs to reuse it with other values. */
SpluFact *splu_factor_keep(int n, const int *Ap, const int *Ai, const double *Ax, const int *qperm_in) {
    return splu_factor_impl(n, Ap, Ai, Ax, qperm_in, 1);
}

/* Solves A x = rhs, rhs overwritten with x.  A scratch copy receives the row
 * permutation, so the caller's buffer is read once (through perm) and written
 * once (through qperm) and the factor stays const -- socp.c factors the
 * augmented sparse system once per Newton iteration and solves it twice, the
 * affine direction and the corrector.  The forward sweep updates
 * the scratch in place as it walks the columns of L, which is why the unit
 * diagonal is never stored.
 * Returns -1 if some row of U has no diagonal slot; the caller's rhs is then
 * UNTOUCHED, still holding the right-hand side, so a -1 must never be read as
 * an answer. */
int splu_solve(const SpluFact *F, double *rhs) {
    if (!F || !rhs) return -1;
    int n = F->n;
    double *pb = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    if (!pb) return -1;
    for (int k = 0; k < n; k++) pb[k] = rhs[F->perm[k]];
    /* forward: L y = pb (L unit-lower, CSC) */
    for (int j = 0; j < n; j++) {
        double yj = pb[j];
        for (int p = F->Lp[j]; p < F->Lp[j + 1]; p++) pb[F->Li[p]] -= F->Lx[p] * yj;
    }
    /* back: U x = y (U upper, CSR by position-row) */
    for (int i = n - 1; i >= 0; i--) {
        double diag = 0.0, sum = 0.0;
        for (int p = F->Up[i]; p < F->Up[i + 1]; p++) {
            if (F->Ui[p] == i) diag = F->Ux[p];
            else sum += F->Ux[p] * pb[F->Ui[p]];
        }
        if (diag == 0.0) { free(pb); return -1; }
        pb[i] = (pb[i] - sum) / diag;
    }
    for (int k = 0; k < n; k++) rhs[F->qperm[k]] = pb[k];
    free(pb);
    return 0;
}

static int degree_precedes(const int *degree, int a, int b) {
    return degree[a] < degree[b] || (degree[a] == degree[b] && a < b);
}

/* Restore the indexed heap after inserting a vertex, moving the last
 * vertex to the root, or changing one vertex's estimated degree. */
static void degree_heap_fix(int *heap, int *pos, const int *degree, int count, int v) {
    int from = pos[v], slot = from;
    while (slot > 0) {
        int parent = (slot - 1) / 2;
        if (!degree_precedes(degree, v, heap[parent])) break;
        heap[slot] = heap[parent];
        pos[heap[slot]] = slot;
        slot = parent;
    }
    if (slot == from) {
        while (slot < count / 2) {
            int child = 2 * slot + 1;
            if (child + 1 < count && degree_precedes(degree, heap[child + 1], heap[child]))
                child++;
            if (!degree_precedes(degree, heap[child], v)) break;
            heap[slot] = heap[child];
            pos[heap[slot]] = slot;
            slot = child;
        }
    }
    heap[slot] = v;
    pos[v] = slot;
}

/* A pivot's live neighbourhood becomes one clique in the quotient
 * graph. Store that neighbourhood once and keep references in each
 * adjacent column. Degrees are upper bounds from the active cliques.
 * This avoids explicit edge-by-edge fill during ordering. */
static int *sym_quotient_order(int n, const int *Ap, const int *Ai, int count_distinct)
{
    int **adj = calloc((size_t)n, sizeof(*adj));
    int *degree = calloc((size_t)n, sizeof(*degree));
    int *length = calloc((size_t)n, sizeof(*length));
    int *capacity = calloc((size_t)n, sizeof(*capacity));
    int *element_size = calloc((size_t)n, sizeof(*element_size));
    int *marked = calloc((size_t)n, sizeof(*marked));
    uint32_t *seen = count_distinct==1 ? calloc((size_t)n, sizeof(*seen)) : NULL;
    uint32_t tag=0;
    int *neighbors = malloc((size_t)n*sizeof(*neighbors));
    int *perm = malloc((size_t)n*sizeof(*perm));
    int *heap = n > 4096 ? malloc(2 * (size_t)n * sizeof(*heap)) : NULL;
    int *pos = heap ? heap + n : NULL;
    /* Mode 2: approximate minimum degree with exact external element sizes
     * (|Le \ Lp| in linear time), element absorption and dense-row postponement. */
    int amd = count_distinct == 2;
    int *ew = amd ? calloc((size_t)n, sizeof(*ew)) : NULL;
    int *etag = amd ? calloc((size_t)n, sizeof(*etag)) : NULL;
    int *dense = amd ? malloc((size_t)n*sizeof(*dense)) : NULL;
    int ndense = 0, live = n;
    int ok = adj && degree && length && capacity && element_size && marked && neighbors && perm && (count_distinct != 1 || seen) && (!amd || (ew && etag && dense));
    if (!ok) goto done;
    for (int j = 0; j < n && ok; j++) for (int p = Ap[j]; p < Ap[j+1]; p++) {
        int i = Ai[p];
        if (i == j) continue;
        if (amd_add(&adj[i], &length[i], &capacity[i], j) ||
            amd_add(&adj[j], &length[j], &capacity[j], i)) { ok = 0; break; }
    }
    memcpy(degree, length, (size_t)n*sizeof(*degree));
    if (amd) {
        double limit = 10.0*sqrt((double)n);
        if (limit < 16.0) limit = 16.0;
        for (int j = 0; j < n; j++) if (length[j] > limit) {
            dense[ndense++] = j; degree[j] = -1;
        }
        live = n - ndense;
    }
    if (heap) {
        int m = 0;
        for (int j = 0; j < n; j++) if (degree[j] >= 0) {
            heap[m] = j; pos[j] = m;
            degree_heap_fix(heap, pos, degree, m+1, j);
            m++;
        }
    }
    for (int step = 0; step < live && ok; step++) {
        int remaining = live-step-1;
        int v = -1;
        if (heap) {
            v = heap[0];
            if (remaining > 0) {
                int last = heap[remaining];
                heap[0] = last;
                pos[last] = 0;
                degree_heap_fix(heap, pos, degree, remaining, last);
            }
        } else {
            for (int j = 0; j < n; j++)
                if (degree[j] >= 0 && (v < 0 || degree[j] < degree[v])) v = j;
        }
        perm[step] = v;
        degree[v] = -1;
        int stamp = step + 1, count = 0;
        marked[v] = stamp;
        for (int p = 0; p < length[v]; p++) {
            int item = adj[v][p];
            if (item >= 0) {
                if (degree[item] >= 0 && marked[item] != stamp) {
                    marked[item] = stamp;
                    neighbors[count++] = item;
                }
                continue;
            }
            int e = -item - 1;
            for (int j = 0; j < element_size[e]; j++) {
                int u = adj[e][j];
                if (marked[u] != stamp) { marked[u] = stamp; neighbors[count++] = u; }
            }
            /* v belongs to this element, so its remaining members are
             * covered by the new clique and no longer need a reference. */
            element_size[e] = 0;
            free(adj[e]); adj[e] = NULL;
        }
        free(adj[v]);
        adj[v] = count ? malloc((size_t)count*sizeof(**adj)) : NULL;
        if (count && !adj[v]) { ok = 0; break; }
        if (count) memcpy(adj[v], neighbors, (size_t)count*sizeof(*neighbors));
        element_size[v] = count;
        if (amd) {
            /* ew[e] = |Le \ Lp| for every live element touching the new one. */
            for (int j = 0; j < count; j++) {
                int u = neighbors[j];
                for (int p = 0; p < length[u]; p++) {
                    int item = adj[u][p];
                    if (item >= 0) continue;
                    int e = -item - 1;
                    if (element_size[e] == 0) continue;
                    if (etag[e] != stamp) { etag[e] = stamp; ew[e] = element_size[e]; }
                    ew[e]--;
                }
            }
        }
        for (int j = 0; j < count; j++) {
            int u = neighbors[j], keep = 0;
            long long estimate = count - 1;
            int vars = 0;
            long long ext_sum = 0;
            int exact = count_distinct == 1 && count < 512;
            if(count_distinct == 1 && ++tag==0) {memset(seen,0,(size_t)n*sizeof(*seen)); tag=1;}
            for (int p = 0; p < length[u]; p++) {
                int item = adj[u][p];
                if (item >= 0) {
                    if (degree[item] < 0 || marked[item] == stamp) continue;
                    vars++;
                    if (count_distinct != 1) estimate++;
                    else if (seen[item] != tag) { seen[item] = tag; estimate++; }
                } else {
                    int e = -item - 1;
                    if (element_size[e] == 0) continue;
                    if (amd) {
                        if (ew[e] <= 0) {
                            element_size[e] = 0;
                            free(adj[e]); adj[e] = NULL;
                            continue;
                        }
                        ext_sum += ew[e];
                        adj[u][keep++] = item;
                        continue;
                    }
                    /* Small fronts can count distinct external neighbors.
                     * Large fronts retain the linear-cost degree estimate. */
                    if (exact && element_size[e] < 512) {
                        int external=0;
                        for(int v2=0;v2<element_size[e];v2++) {
                            int w=adj[e][v2];
                            if(marked[w]==stamp)continue;
                            external++;
                            if(seen[w]!=tag){seen[w]=tag;estimate++;}
                        }
                        if(!external) {
                            element_size[e]=0;
                            free(adj[e]);
                            adj[e]=NULL;
                            continue;
                        }
                    } else estimate += element_size[e] - 1;
                }
                adj[u][keep++] = item;
            }
            length[u] = keep;
            if (amd_add(&adj[u], &length[u], &capacity[u], -v-1)) { ok = 0; break; }
            if (amd) {
                estimate = (long long)vars + (count - 1) + ext_sum;
                long long old = (long long)degree[u] + count - 1;
                if (old < estimate) estimate = old;
            }
            int next_degree = estimate < remaining-1 ? (int)estimate : remaining-1;
            if (next_degree != degree[u]) {
                degree[u] = next_degree;
                if (heap) degree_heap_fix(heap, pos, degree, remaining, u);
            }
        }
    }
    if (ok && amd) for (int j = 0; j < ndense; j++) perm[live+j] = dense[j];
done:
    if (adj) for (int j = 0; j < n; j++) free(adj[j]);
    free(adj); free(degree); free(length); free(capacity);
    free(seen);free(ew);free(etag);free(dense);free(element_size); free(marked); free(neighbors); free(heap);
    if (!ok) { free(perm); return NULL; }
    return perm;
}

/* Reusable left-looking LDL on an elimination tree. Quasi-definiteness,
 * supplied by the caller's signed diagonal shift, allows fixed 1x1 pivots.
 * This is deliberately separate from the general static 2x2 LDL backend. */
struct SpSuper;
static void sn_free(struct SpSuper *S);
static int sn_numeric(SpQd *F, double regularization);
static int sn_solve(SpQd *F, double *rhs);
struct SpQd {
    int n, nz, ready;
    int *ap, *ai, *map, *perm, *parent, *lp, *li, *count, *mark, *path, *pattern;
    int *sign, *reachp, *reachi, *dense_start;
    double *ax, *lx, *d, *scale, *work;
    struct SpSuper *sn;   /* supernodal storage; when set, lp/li/lx are unused */
};

void spqd_free(SpQd *F) {
    if (!F) return;
    sn_free(F->sn);
    free(F->ap); free(F->ai); free(F->map); free(F->perm); free(F->parent);
    free(F->lp); free(F->li); free(F->count); free(F->mark); free(F->path);
    free(F->pattern); free(F->sign); free(F->ax); free(F->lx); free(F->d);
    free(F->scale); free(F->work); free(F->reachp); free(F->reachi); free(F->dense_start); free(F);
}

static SpQd *spqd_build(int n, const int *Ap, const int *Ai, const int *sign,
                        int large, int tail, int count_distinct) {
    if (n <= 0 || tail<0 || tail>=n || !Ap || !Ai || !sign || Ap[0] != 0) return NULL;
    for (int j = 0; j < n; j++) {
        if (Ap[j+1] < Ap[j] || (sign[j] != 1 && sign[j] != -1)) return NULL;
        int diagonal = 0;
        for (int p = Ap[j]; p < Ap[j+1]; p++) {
            if (Ai[p] < 0 || Ai[p] > j) return NULL;
            if (Ai[p] == j) diagonal++;
        }
        if (diagonal != 1) return NULL;
    }
    SpQd *F = (SpQd *)calloc(1, sizeof(*F));
    if (!F) return NULL;
    F->n = n; F->nz = Ap[n];
    F->perm = large ? sym_quotient_order(n-tail, Ap, Ai, count_distinct) : sym_amd_order(n, Ap, Ai);
    if(F->perm&&tail) {
        int *full=realloc(F->perm,(size_t)n*sizeof(*full));
        if(!full){spqd_free(F);return NULL;}
        F->perm=full;
        for(int j=n-tail;j<n;j++)F->perm[j]=j;
    }
    F->ap = (int *)calloc((size_t)n+1, sizeof(int));
    F->ai = (int *)malloc((size_t)F->nz*sizeof(int));
    F->map = (int *)malloc((size_t)F->nz*sizeof(int));
    F->ax = (double *)malloc((size_t)F->nz*sizeof(double));
    F->parent = (int *)malloc((size_t)n*sizeof(int));
    F->lp = (int *)malloc(((size_t)n+1)*sizeof(int));
    F->count = (int *)calloc((size_t)n, sizeof(int));
    F->mark = (int *)malloc((size_t)n*sizeof(int));
    F->path = (int *)malloc((size_t)n*sizeof(int));
    F->pattern = (int *)malloc((size_t)n*sizeof(int));
    F->sign = (int *)malloc((size_t)n*sizeof(int));
    F->d = (double *)malloc((size_t)n*sizeof(double));
    F->scale = (double *)malloc((size_t)n*sizeof(double));
    F->work = (double *)calloc((size_t)n, sizeof(double));
    if (!F->perm || !F->ap || !F->ai || !F->map || !F->ax || !F->parent ||
        !F->lp || !F->count || !F->mark || !F->path || !F->pattern ||
        !F->sign || !F->d || !F->scale || !F->work) { spqd_free(F); return NULL; }
    /* path is inverse permutation here, count is the insertion cursor. */
    for (int k = 0; k < n; k++) {
        F->path[F->perm[k]] = k; F->sign[k] = sign[F->perm[k]];
    }
    for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j+1]; p++) {
        int a = F->path[Ai[p]], b = F->path[j];
        F->ap[(a > b ? a : b)+1]++;
    }
    for (int j = 0; j < n; j++) { F->ap[j+1] += F->ap[j]; F->count[j] = F->ap[j]; }
    for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j+1]; p++) {
        int a = F->path[Ai[p]], b = F->path[j], col = a > b ? a : b;
        int q = F->count[col]++;
        F->ai[q] = a < b ? a : b; F->map[p] = q;
    }
    /* Symbolic reach counts the later rows of each column of L. */
    for (int j = 0; j < n; j++) { F->parent[j] = -1; F->mark[j] = -1; F->count[j] = 0; }
    for (int k = 0; k < n; k++) {
        F->mark[k] = k;
        for (int p = F->ap[k]; p < F->ap[k+1]; p++) {
            int i = F->ai[p];
            while (F->mark[i] != k) {
                if (F->parent[i] < 0) F->parent[i] = k;
                F->count[i]++; F->mark[i] = k; i = F->parent[i];
            }
        }
    }
    F->lp[0] = 0;
    for (int j = 0; j < n; j++) {
        if (F->count[j] > 2147483647-F->lp[j]) { spqd_free(F); return NULL; }
        F->lp[j+1] = F->lp[j]+F->count[j];
    }
    size_t lnz = (size_t)(F->lp[n] > 0 ? F->lp[n] : 1);
    if (getenv("GMB_DBG_NT")) {
        double flops = 0, widest = 0;
        for (int j = 0; j < n; j++) { flops += (double)F->count[j]*F->count[j]; if (F->count[j] > widest) widest = F->count[j]; }
        fprintf(stderr,"[ldl] n=%d nnz(A)=%d nnz(L)=%zu flops~%.3g widest column=%.0f\n",n,F->ap[n],lnz,flops,widest);
    }
    F->li = (int *)malloc(lnz*sizeof(int));
    F->lx = (double *)malloc(lnz*sizeof(double));
    F->reachp = (int *)malloc(((size_t)n + 1)*sizeof(int));
    F->reachi = (int *)malloc(lnz*sizeof(int));
    if (!F->li || !F->lx || !F->reachp || !F->reachi) { spqd_free(F); return NULL; }
    /* Cache the traversal in numerical update order and write the
     * row indices of L once, while its pattern is known. */
    for (int j = 0; j < n; j++) { F->mark[j] = -1; F->count[j] = 0; }
    int next = 0;
    for (int k = 0; k < n; k++) {
        int top = n;
        F->mark[k] = k;
        for (int p = F->ap[k]; p < F->ap[k+1]; p++) {
            int i = F->ai[p], len = 0;
            while (F->mark[i] != k) {
                F->path[len++] = i; F->mark[i] = k; i = F->parent[i];
            }
            while (len) F->pattern[--top] = F->path[--len];
        }
        F->reachp[k] = next;
        while (top < n) {
            int i = F->pattern[top++];
            F->reachi[next++] = i;
            F->li[F->lp[i]+F->count[i]++] = k;
        }
    }
    F->reachp[n] = next;
    if (large) {
        /* Row indices are generated in ascending order. Cache the first
         * index of each contiguous suffix for the dense numeric update. */
        F->dense_start = malloc((size_t)n*sizeof(*F->dense_start));
        if (!F->dense_start) { spqd_free(F); return NULL; }
        for (int j = 0; j < n; j++) {
            int p = F->lp[j+1] - 1;
            while (p > F->lp[j] && F->li[p-1]+1 == F->li[p]) p--;
            F->dense_start[j] = p < F->lp[j] ? F->lp[j] : p;
        }
    }
    free(F->parent); F->parent = NULL;
    free(F->mark); F->mark = NULL;
    free(F->path); F->path = NULL;
    free(F->pattern); F->pattern = NULL;
    return F;
}

SpQd *spqd_analyze(int n, const int *Ap, const int *Ai, const int *sign) {
    return spqd_build(n, Ap, Ai, sign, 0, 0, 0);
}

SpQd *spqd_analyze_large(int n, const int *Ap, const int *Ai, const int *sign) {
    return spqd_build(n, Ap, Ai, sign, 1, 0, 0);
}

SpQd *spqd_analyze_tail(int n,int tail,const int *Ap,const int *Ai,const int *sign) {
    return spqd_build(n,Ap,Ai,sign,1,tail,0);
}

SpQd *spqd_analyze_distinct(int n, const int *Ap, const int *Ai, const int *sign) {
    return spqd_build(n, Ap, Ai, sign, 1, 0, 1);
}

SpQd *spqd_analyze_amd(int n, const int *Ap, const int *Ai, const int *sign) {
    return spqd_build(n, Ap, Ai, sign, 1, 0, 2);
}

static int spqd_factor_impl(SpQd *F, const double *Ax, double regularization, int equilibrate) {
    if (!F) return -1;
    F->ready = 0;
    if (!Ax || !(regularization >= 0.0) || !isfinite(regularization)) return -1;
    int n = F->n;
    for (int p = 0; p < F->nz; p++) {
        if (!isfinite(Ax[p])) return -1;
        F->ax[F->map[p]] = Ax[p];
    }
    if (equilibrate) {
        for (int j = 0; j < n; j++) F->scale[j] = 0.0;
        for (int j = 0; j < n; j++) for (int p = F->ap[j]; p < F->ap[j+1]; p++) {
            int i = F->ai[p]; double a = fabs(F->ax[p]);
            if (a > F->scale[j]) F->scale[j] = a;
            if (a > F->scale[i]) F->scale[i] = a;
        }
        for (int j = 0; j < n; j++) {
            double a = F->scale[j];
            F->scale[j] = a > 0.0 ? 1.0/sqrt(a) : 1.0;
        }
    } else {
        for (int j = 0; j < n; j++) F->scale[j] = 1.0;
    }
    if (F->sn) {
        int rc = sn_numeric(F, regularization);
        F->ready = rc == 0;
        return rc;
    }
    memset(F->count,0,(size_t)n*sizeof(*F->count));
    memset(F->work,0,(size_t)n*sizeof(*F->work));
    for (int k = 0; k < n; k++) {
        if (equilibrate) {
            for (int p = F->ap[k]; p < F->ap[k+1]; p++) {
                int i = F->ai[p];
                F->work[i] += F->ax[p]*F->scale[i]*F->scale[k];
            }
        } else {
            for (int p = F->ap[k]; p < F->ap[k+1]; p++)
                F->work[F->ai[p]] += F->ax[p];
        }
        double dk = F->work[k]+F->sign[k]*regularization;
        F->work[k] = 0.0;
        for (int q = F->reachp[k]; q < F->reachp[k+1]; q++) {
            int i = F->reachi[q], end = F->lp[i]+F->count[i];
            double yi = F->work[i]; F->work[i] = 0.0;
            if (!F->dense_start) {
                for (int p = F->lp[i]; p < end; p++) F->work[F->li[p]] -= F->lx[p]*yi;
            } else if (yi != 0.0) {
                int p = F->lp[i];
                int contiguous = F->dense_start[i];
                if (contiguous > end) contiguous = end;
                for (; p < contiguous; p++) F->work[F->li[p]] -= F->lx[p]*yi;
                if (p < end) {
                    double *restrict dst = F->work + F->li[p];
                    const double *restrict src = F->lx + p;
                    for (int j = 0; j < end-p; j++) dst[j] -= src[j]*yi;
                }
            }
            double lki = yi/F->d[i]; dk -= lki*yi;
            F->lx[end] = lki; F->count[i]++;
        }
        if (!(F->sign[k]*dk > 1e-300) || !isfinite(dk)) return -1;
        F->d[k] = dk;
    }
    F->ready = 1;
    return 0;
}

int spqd_factor(SpQd *F, const double *Ax, double regularization) {
    return spqd_factor_impl(F,Ax,regularization,1);
}

int spqd_factor_unscaled(SpQd *F, const double *Ax) {
    return spqd_factor_impl(F,Ax,0.0,0);
}

int spqd_solve(SpQd *F, double *rhs) {
    if (!F || !F->ready || !rhs) return -1;
    if (F->sn) return sn_solve(F, rhs);
    int n = F->n;
    for (int k = 0; k < n; k++) F->work[k] = rhs[F->perm[k]]*F->scale[k];
    for (int j = 0; j < n; j++) for (int p = F->lp[j]; p < F->lp[j+1]; p++)
        F->work[F->li[p]] -= F->lx[p]*F->work[j];
    for (int j = 0; j < n; j++) F->work[j] /= F->d[j];
    for (int j = n-1; j >= 0; j--) for (int p = F->lp[j]; p < F->lp[j+1]; p++)
        F->work[j] -= F->lx[p]*F->work[F->li[p]];
    for (int j = 0; j < n; j++) if (!isfinite(F->work[j]*F->scale[j])) return -1;
    for (int j = 0; j < n; j++) rhs[F->perm[j]] = F->work[j]*F->scale[j];
    return 0;
}

/* ===================== supernodal sparse LDL' (quasi-definite) =====================
 * Same factorization as spqd_factor_impl (equilibration, shift sign*reg on the scaled
 * diagonal, fixed 1x1 pivots), computed on dense supernode panels so that the
 * updates run as small matrix products instead of scalar sparse updates.
 *
 * Symbolic: minimum-degree order, postorder of the elimination tree, fundamental
 * supernodes, relaxed amalgamation (a few explicit zeros for larger panels).
 * Numeric: left-looking.  A supernode s with columns f..l and row list R (the
 * columns first, then the rows below, ascending) owns a dense m x w panel.  Every
 * earlier supernode d whose next row falls in f..l updates it:
 *     C = L_d[rows >= f] * D_d * L_d[rows in f..l]'   (4x4 register tiles)
 * then the panel is factored in column chunks, the trailing part of each chunk
 * being a product of the same kind. */
typedef struct SpSuper {
    int ns, maxm;
    int *first, *rp, *ri, *super_of;
    size_t *xp;
    double *x;
    int *lap, *lai, *lsrc;
    int *head, *next, *pos, *rel, *relrow;
    double *cbuf, *lbuf, *tmp;
    size_t ccap, lcap;
} SpSuper;

static void sn_free(struct SpSuper *S) {
    if (!S) return;
    free(S->first); free(S->rp); free(S->ri); free(S->super_of); free(S->xp);
    free(S->x); free(S->lap); free(S->lai); free(S->lsrc); free(S->head);
    free(S->next); free(S->pos); free(S->rel); free(S->relrow);
    free(S->cbuf); free(S->lbuf); free(S->tmp); free(S);
}

static int sn_cmp_int(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

/* post[k] = the node visited k-th in a postorder of the forest. */
static int sn_postorder(int n, const int *parent, int *post) {
    int *head = malloc((size_t)n*sizeof(*head)), *next = malloc((size_t)n*sizeof(*next));
    int *stack = malloc((size_t)n*sizeof(*stack));
    if (!head || !next || !stack) { free(head); free(next); free(stack); return -1; }
    for (int j = 0; j < n; j++) head[j] = -1;
    for (int j = n-1; j >= 0; j--) if (parent[j] >= 0) { next[j] = head[parent[j]]; head[parent[j]] = j; }
    int k = 0;
    for (int r = 0; r < n; r++) if (parent[r] < 0) {
        int top = 0;
        stack[top++] = r;
        while (top) {
            int v = stack[top-1], c = head[v];
            if (c >= 0) { head[v] = next[c]; stack[top++] = c; }
            else { post[k++] = v; top--; }
        }
    }
    free(head); free(next); free(stack);
    return k == n ? 0 : -1;
}

/* Permuted upper-triangular CSC (ap, ai) -> parent and column counts of L. */
static void sn_etree(SpQd *F) {
    int n = F->n;
    for (int j = 0; j < n; j++) { F->parent[j] = -1; F->mark[j] = -1; F->count[j] = 0; }
    for (int k = 0; k < n; k++) {
        F->mark[k] = k;
        for (int p = F->ap[k]; p < F->ap[k+1]; p++) {
            int i = F->ai[p];
            while (F->mark[i] != k) {
                if (F->parent[i] < 0) F->parent[i] = k;
                F->count[i]++; F->mark[i] = k; i = F->parent[i];
            }
        }
    }
}

static void sn_permute(SpQd *F, const int *Ap, const int *Ai, const int *sign) {
    int n = F->n;
    for (int k = 0; k < n; k++) { F->path[F->perm[k]] = k; F->sign[k] = sign[F->perm[k]]; }
    for (int j = 0; j <= n; j++) F->ap[j] = 0;
    for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j+1]; p++) {
        int a = F->path[Ai[p]], b = F->path[j];
        F->ap[(a > b ? a : b)+1]++;
    }
    for (int j = 0; j < n; j++) { F->ap[j+1] += F->ap[j]; F->count[j] = F->ap[j]; }
    for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j+1]; p++) {
        int a = F->path[Ai[p]], b = F->path[j], col = a > b ? a : b;
        int q = F->count[col]++;
        F->ai[q] = a < b ? a : b; F->map[p] = q;
    }
}

static int sn_symbolic(SpQd *F) {
    const int n = F->n;
    SpSuper *S = F->sn;
    /* lower pattern by columns, each entry remembering its slot in F->ax */
    S->lap = calloc((size_t)n+1, sizeof(int));
    S->lai = malloc((size_t)(F->nz > 0 ? F->nz : 1)*sizeof(int));
    S->lsrc = malloc((size_t)(F->nz > 0 ? F->nz : 1)*sizeof(int));
    if (!S->lap || !S->lai || !S->lsrc) return -1;
    for (int q = 0; q < F->nz; q++) S->lap[F->ai[q]+1]++;
    for (int j = 0; j < n; j++) S->lap[j+1] += S->lap[j];
    {
        int *cur = F->mark;
        for (int j = 0; j < n; j++) cur[j] = S->lap[j];
        for (int j = 0; j < n; j++) for (int q = F->ap[j]; q < F->ap[j+1]; q++) {
            int i = F->ai[q], at = cur[i]++;
            S->lai[at] = j; S->lsrc[at] = q;
        }
    }
    /* fundamental supernodes */
    int *cf = malloc(((size_t)n+1)*sizeof(int)), *cw = malloc((size_t)n*sizeof(int));
    int *cm = malloc((size_t)n*sizeof(int));
    double *cz = malloc((size_t)n*sizeof(double));
    if (!cf || !cw || !cm || !cz) { free(cf); free(cw); free(cm); free(cz); return -1; }
    int top = 0;
    for (int j = 0; j < n; j++) {
        int start = !(j > 0 && F->parent[j-1] == j && F->count[j-1] == F->count[j]+1);
        if (start) {
            cf[top] = j; cw[top] = 1; cm[top] = F->count[j]+1; cz[top] = 0; top++;
            continue;
        }
        /* extend the current supernode, then try to absorb it into nothing yet */
        cw[top-1]++;
    }
    /* relaxed amalgamation: merge a supernode into the next one when it is its
     * child and the explicit zeros stay small */
    int ns = 0;
    int *of = malloc((size_t)n*sizeof(int));
    if (!of) { free(cf); free(cw); free(cm); free(cz); return -1; }
    {
        int base = top;
        /* pass over the fundamental list building the amalgamated list in place */
        int *nf = malloc(((size_t)base+1)*sizeof(int)), *nw = malloc((size_t)base*sizeof(int));
        int *nm = malloc((size_t)base*sizeof(int));
        double *nz = malloc((size_t)base*sizeof(double));
        if (!nf || !nw || !nm || !nz) { free(nf); free(nw); free(nm); free(nz); free(of); free(cf); free(cw); free(cm); free(cz); return -1; }
        for (int s = 0; s < base; s++) {
            int f = cf[s], w = cw[s], m = cm[s];
            double z = cz[s];
            for (int j = f; j < f+w; j++) of[j] = ns;
            nf[ns] = f; nw[ns] = w; nm[ns] = m; nz[ns] = z; ns++;
            while (ns >= 2) {
                int a = ns-2, b = ns-1;           /* a is the candidate child of b */
                int last = nf[a]+nw[a]-1;
                int par = F->parent[last];
                if (par < nf[b] || par >= nf[b]+nw[b]) break;
                int w2 = nw[a]+nw[b], m2 = nw[a]+nm[b];
                double dense_a = (double)nw[a]*nm[a]-(double)nw[a]*(nw[a]-1)/2;
                double dense_b = (double)nw[b]*nm[b]-(double)nw[b]*(nw[b]-1)/2;
                double dense = (double)w2*m2-(double)w2*(w2-1)/2;
                double zeros = dense-(dense_a-nz[a])-(dense_b-nz[b]);
                double frac = dense > 0 ? zeros/dense : 0;
                int ok = w2 <= 4 || (w2 <= 16 && frac < 0.8) || (w2 <= 48 && frac < 0.1) ||
                         (w2 <= 256 && frac < 0.05);
                if (!ok) break;
                nf[a] = nf[a]; nw[a] = w2; nm[a] = m2; nz[a] = zeros;
                for (int j = nf[b]; j < nf[b]+nw[b]; j++) of[j] = a;
                ns--;
            }
        }
        nf[ns] = n;
        free(cf); free(cw); free(cm); free(cz);
        cf = nf; cw = nw; cm = nm; cz = nz;
    }
    S->ns = ns;
    S->first = cf;            /* ns+1 entries; cw/cm/cz are no longer needed */
    S->super_of = of;
    free(cw); free(cm); free(cz);
    /* row lists */
    int *schead = malloc((size_t)ns*sizeof(int)), *scnext = malloc((size_t)ns*sizeof(int));
    int *below = malloc((size_t)n*sizeof(int));
    int *mk = F->mark;
    S->rp = malloc(((size_t)ns+1)*sizeof(int));
    S->xp = malloc(((size_t)ns+1)*sizeof(size_t));
    size_t ricap = (size_t)n+(size_t)F->nz/2+16, rilen = 0;
    S->ri = malloc(ricap*sizeof(int));
    if (!schead || !scnext || !below || !S->rp || !S->xp || !S->ri) { free(schead); free(scnext); free(below); return -1; }
    for (int s = 0; s < ns; s++) schead[s] = -1;
    for (int j = 0; j < n; j++) mk[j] = -1;
    for (int s = ns-1; s >= 0; s--) {   /* children lists, increasing order */
        int last = S->first[s+1]-1, par = F->parent[last];
        if (par >= 0) { int ps = S->super_of[par]; scnext[s] = schead[ps]; schead[ps] = s; }
    }
    S->rp[0] = 0; S->xp[0] = 0;
    S->maxm = 0;
    for (int s = 0; s < ns; s++) {
        int f = S->first[s], l = S->first[s+1]-1, cnt = 0;
        for (int c = f; c <= l; c++) for (int q = S->lap[c]; q < S->lap[c+1]; q++) {
            int r = S->lai[q];
            if (r > l && mk[r] != s) { mk[r] = s; below[cnt++] = r; }
        }
        for (int ch = schead[s]; ch >= 0; ch = scnext[ch]) {
            int cw0 = S->first[ch+1]-S->first[ch];
            for (int q = S->rp[ch]+cw0; q < S->rp[ch+1]; q++) {
                int r = S->ri[q];
                if (r > l && mk[r] != s) { mk[r] = s; below[cnt++] = r; }
            }
        }
        qsort(below, (size_t)cnt, sizeof(int), sn_cmp_int);
        size_t need = rilen+(size_t)(l-f+1)+(size_t)cnt;
        if (need > ricap) {
            while (ricap < need) ricap *= 2;
            int *grown = realloc(S->ri, ricap*sizeof(int));
            if (!grown) { free(schead); free(scnext); free(below); return -1; }
            S->ri = grown;
        }
        for (int c = f; c <= l; c++) S->ri[rilen++] = c;
        memcpy(S->ri+rilen, below, (size_t)cnt*sizeof(int)); rilen += (size_t)cnt;
        int m = (l-f+1)+cnt, w = l-f+1;
        S->rp[s+1] = (int)rilen;
        S->xp[s+1] = S->xp[s]+(size_t)m*(size_t)w;
        if (m > S->maxm) S->maxm = m;
    }
    free(schead); free(scnext); free(below);
    S->x = malloc((S->xp[ns] ? S->xp[ns] : 1)*sizeof(double));
    S->head = malloc((size_t)ns*sizeof(int)); S->next = malloc((size_t)ns*sizeof(int));
    S->pos = malloc((size_t)ns*sizeof(int)); S->rel = malloc((size_t)n*sizeof(int));
    S->relrow = malloc(((size_t)S->maxm+1)*sizeof(int));
    S->tmp = malloc(((size_t)S->maxm+1)*sizeof(double));
    if (!S->x || !S->head || !S->next || !S->pos || !S->rel || !S->relrow || !S->tmp) return -1;
    return 0;
}

/* C[i + j*nr], i >= j, = sum_k L[rb+i, k] * dv[k] * L[rb+j, k]  (L column-major, ld) */
static void sn_syrk(const double *L, int ld, const double *dv, int kdim, int rb, int nr, int jn,
                    double *C, double *LD) {
    for (int k = 0; k < kdim; k++) {
        const double *col = L+(size_t)k*ld+rb;
        double dk = dv[k];
        double *o = LD+(size_t)k*jn;
        for (int j = 0; j < jn; j++) o[j] = col[j]*dk;
    }
    for (int j0 = 0; j0 < jn; j0 += 4) {
        int jb = jn-j0 < 4 ? jn-j0 : 4;
        for (int i0 = j0; i0 < nr; i0 += 4) {
            int ib = nr-i0 < 4 ? nr-i0 : 4;
            double acc[4][4] = {{0}};
            if (ib == 4 && jb == 4) {
                for (int k = 0; k < kdim; k++) {
                    const double *a = L+(size_t)k*ld+rb+i0;
                    const double *b = LD+(size_t)k*jn+j0;
                    double b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
                    for (int i = 0; i < 4; i++) {
                        double ai = a[i];
                        acc[i][0] += ai*b0; acc[i][1] += ai*b1;
                        acc[i][2] += ai*b2; acc[i][3] += ai*b3;
                    }
                }
            } else {
                for (int k = 0; k < kdim; k++) {
                    const double *a = L+(size_t)k*ld+rb+i0;
                    const double *b = LD+(size_t)k*jn+j0;
                    for (int i = 0; i < ib; i++) for (int j = 0; j < jb; j++) acc[i][j] += a[i]*b[j];
                }
            }
            for (int j = 0; j < jb; j++) for (int i = 0; i < ib; i++)
                C[(size_t)(i0+i)+(size_t)(j0+j)*nr] = acc[i][j];
        }
    }
}

static int sn_reserve(double **buf, size_t *cap, size_t need) {
    if (*cap >= need) return 0;
    double *grown = realloc(*buf, need*sizeof(double));
    if (!grown) return -1;
    *buf = grown; *cap = need;
    return 0;
}

/* Columns per product chunk: bounds the temporary C to about 4M doubles. */
static int sn_chunk(int nr) {
    int jc = (int)((1<<22)/(nr > 1 ? nr : 1));
    jc &= ~3;
    return jc < 4 ? 4 : jc > 1024 ? 1024 : jc;
}

static int sn_numeric(SpQd *F, double reg) {
    SpSuper *S = F->sn;
    const int ns = S->ns;
    const double *ax = F->ax, *sc = F->scale;
    for (int s = 0; s < ns; s++) S->head[s] = -1;
    for (int s = 0; s < ns; s++) {
        const int f = S->first[s], l = S->first[s+1]-1, w = l-f+1;
        const int *R = S->ri+S->rp[s];
        const int m = S->rp[s+1]-S->rp[s];
        double *B = S->x+S->xp[s];
        memset(B, 0, (size_t)m*(size_t)w*sizeof(double));
        for (int t = 0; t < m; t++) S->rel[R[t]] = t;
        for (int c = f; c <= l; c++) {
            double *col = B+(size_t)(c-f)*m, sct = sc[c];
            for (int q = S->lap[c]; q < S->lap[c+1]; q++) {
                int r = S->lai[q];
                col[S->rel[r]] += ax[S->lsrc[q]]*sc[r]*sct;
            }
        }
        for (int d = S->head[s], dn; d >= 0; d = dn) {
            dn = S->next[d];
            const int wd = S->first[d+1]-S->first[d];
            const int *Rd = S->ri+S->rp[d];
            const int md = S->rp[d+1]-S->rp[d];
            const double *Bd = S->x+S->xp[d];
            const int p0 = S->pos[d], n2 = md-p0;
            int n1 = 0;
            while (p0+n1 < md && Rd[p0+n1] <= l) n1++;
            for (int t = 0; t < n2; t++) S->relrow[t] = S->rel[Rd[p0+t]];
            const double *dd = F->d+S->first[d];
            for (int j0 = 0; j0 < n1; ) {
                int nr = n2-j0, jc = sn_chunk(nr), jn = n1-j0 < jc ? n1-j0 : jc;
                if (sn_reserve(&S->cbuf, &S->ccap, (size_t)nr*(size_t)jn) ||
                    sn_reserve(&S->lbuf, &S->lcap, (size_t)wd*(size_t)jn)) return -1;
                sn_syrk(Bd, md, dd, wd, p0+j0, nr, jn, S->cbuf, S->lbuf);
                for (int j = 0; j < jn; j++) {
                    double *col = B+(size_t)(Rd[p0+j0+j]-f)*m;
                    const double *cc = S->cbuf+(size_t)j*nr;
                    for (int i = j; i < nr; i++) col[S->relrow[j0+i]] -= cc[i];
                }
                j0 += jn;
            }
            S->pos[d] = p0+n1;
            if (p0+n1 < md) {
                int target = S->super_of[Rd[p0+n1]];
                S->next[d] = S->head[target]; S->head[target] = d;
            }
        }
        /* factor the panel in column chunks */
        enum { NB = 32 };
        double yv[NB];
        for (int c0 = 0; c0 < w; c0 += NB) {
            int c1 = c0+NB < w ? c0+NB : w;
            for (int t = c0; t < c1; t++) {
                double *colt = B+(size_t)t*m;
                int sg = F->sign[f+t];
                double dk = colt[t]+sg*reg;
                if (!(sg*dk > 1e-300) || !isfinite(dk)) return -1;
                F->d[f+t] = dk;
                for (int t2 = t+1; t2 < c1; t2++) yv[t2-t-1] = colt[t2];
                double inv = 1.0/dk;
                for (int r = t+1; r < m; r++) colt[r] *= inv;
                for (int t2 = t+1; t2 < c1; t2++) {
                    double y2 = yv[t2-t-1];
                    double *c2 = B+(size_t)t2*m;
                    for (int r = t2; r < m; r++) c2[r] -= colt[r]*y2;
                }
            }
            if (c1 < w) {
                const int kdim = c1-c0;
                for (int j0 = c1; j0 < w; ) {
                    int nr = m-j0, jc = sn_chunk(nr), jn = w-j0 < jc ? w-j0 : jc;
                    if (sn_reserve(&S->cbuf, &S->ccap, (size_t)nr*(size_t)jn) ||
                        sn_reserve(&S->lbuf, &S->lcap, (size_t)kdim*(size_t)jn)) return -1;
                    sn_syrk(B+(size_t)c0*m, m, F->d+f+c0, kdim, j0, nr, jn, S->cbuf, S->lbuf);
                    for (int j = 0; j < jn; j++) {
                        double *col = B+(size_t)(j0+j)*m+j0;
                        const double *cc = S->cbuf+(size_t)j*nr;
                        for (int i = j; i < nr; i++) col[i] -= cc[i];
                    }
                    j0 += jn;
                }
            }
        }
        S->pos[s] = w;
        if (w < m) {
            int target = S->super_of[R[w]];
            S->next[s] = S->head[target]; S->head[target] = s;
        }
    }
    return 0;
}

static int sn_solve(SpQd *F, double *rhs) {
    SpSuper *S = F->sn;
    const int n = F->n, ns = S->ns;
    double *work = F->work;
    for (int k = 0; k < n; k++) work[k] = rhs[F->perm[k]]*F->scale[k];
    for (int s = 0; s < ns; s++) {
        const int f = S->first[s], w = S->first[s+1]-f;
        const int *R = S->ri+S->rp[s];
        const int m = S->rp[s+1]-S->rp[s];
        const double *B = S->x+S->xp[s];
        const int below = m-w;
        double *restrict tmp = S->tmp;
        for (int r = 0; r < below; r++) tmp[r] = 0.0;
        for (int t = 0; t < w; t++) {
            double xt = work[f+t];
            if (xt == 0.0) continue;
            const double *restrict col = B+(size_t)t*m;
            for (int r = t+1; r < w; r++) work[f+r] -= col[r]*xt;
            const double *restrict cb = col+w;
            for (int r = 0; r < below; r++) tmp[r] += cb[r]*xt;
        }
        for (int r = 0; r < below; r++) work[R[w+r]] -= tmp[r];
    }
    for (int j = 0; j < n; j++) work[j] /= F->d[j];
    for (int s = ns-1; s >= 0; s--) {
        const int f = S->first[s], w = S->first[s+1]-f;
        const int *R = S->ri+S->rp[s];
        const int m = S->rp[s+1]-S->rp[s];
        const double *B = S->x+S->xp[s];
        const int below = m-w;
        double *restrict tmp = S->tmp;
        for (int r = 0; r < below; r++) tmp[r] = work[R[w+r]];
        for (int t = w-1; t >= 0; t--) {
            const double *restrict col = B+(size_t)t*m;
            const double *restrict cb = col+w;
            double acc = work[f+t], low = 0.0, up = 0.0;
            for (int r = t+1; r < w; r++) low += col[r]*work[f+r];
            for (int r = 0; r < below; r++) up += cb[r]*tmp[r];
            work[f+t] = acc-low-up;
        }
    }
    for (int j = 0; j < n; j++) if (!isfinite(work[j]*F->scale[j])) return -1;
    for (int j = 0; j < n; j++) rhs[F->perm[j]] = work[j]*F->scale[j];
    return 0;
}

/* Supernodal analysis: minimum degree, postorder, supernodes. tail rows are not
 * supported (the fixed tail order is not kept by the postorder). */
static SpQd *spqd_build_super(int n, const int *Ap, const int *Ai, const int *sign) {
    if (n <= 0 || !Ap || !Ai || !sign || Ap[0] != 0) return NULL;
    for (int j = 0; j < n; j++) {
        if (Ap[j+1] < Ap[j] || (sign[j] != 1 && sign[j] != -1)) return NULL;
        int diagonal = 0;
        for (int p = Ap[j]; p < Ap[j+1]; p++) {
            if (Ai[p] < 0 || Ai[p] > j) return NULL;
            if (Ai[p] == j) diagonal++;
        }
        if (diagonal != 1) return NULL;
    }
    SpQd *F = calloc(1, sizeof(*F));
    if (!F) return NULL;
    F->n = n; F->nz = Ap[n];
    F->perm = sym_quotient_order(n, Ap, Ai, 2);
    F->ap = calloc((size_t)n+1, sizeof(int));
    F->ai = malloc((size_t)F->nz*sizeof(int));
    F->map = malloc((size_t)F->nz*sizeof(int));
    F->ax = malloc((size_t)F->nz*sizeof(double));
    F->parent = malloc((size_t)n*sizeof(int));
    F->count = calloc((size_t)n, sizeof(int));
    F->mark = malloc((size_t)n*sizeof(int));
    F->path = malloc((size_t)n*sizeof(int));
    F->sign = malloc((size_t)n*sizeof(int));
    F->d = malloc((size_t)n*sizeof(double));
    F->scale = malloc((size_t)n*sizeof(double));
    F->work = calloc((size_t)n, sizeof(double));
    F->sn = calloc(1, sizeof(*F->sn));
    if (!F->perm || !F->ap || !F->ai || !F->map || !F->ax || !F->parent || !F->count ||
        !F->mark || !F->path || !F->sign || !F->d || !F->scale || !F->work || !F->sn) {
        spqd_free(F); return NULL;
    }
    sn_permute(F, Ap, Ai, sign);
    sn_etree(F);
    {
        int *post = malloc((size_t)n*sizeof(int)), *np = malloc((size_t)n*sizeof(int));
        if (!post || !np || sn_postorder(n, F->parent, post)) { free(post); free(np); spqd_free(F); return NULL; }
        int identity = 1;
        for (int k = 0; k < n; k++) if (post[k] != k) { identity = 0; break; }
        if (!identity) {
            for (int k = 0; k < n; k++) np[k] = F->perm[post[k]];
            memcpy(F->perm, np, (size_t)n*sizeof(int));
            sn_permute(F, Ap, Ai, sign);
            sn_etree(F);
        }
        free(post); free(np);
    }
    if (sn_symbolic(F)) { spqd_free(F); return NULL; }
    if (getenv("GMB_DBG_NT")) {
        double flops = 0, entries = 0;
        for (int s = 0; s < F->sn->ns; s++) {
            double w = F->sn->first[s+1]-F->sn->first[s], m = F->sn->rp[s+1]-F->sn->rp[s];
            flops += w*m*m; entries += w*m;
        }
        double exact = (double)n;
        for (int j = 0; j < n; j++) exact += F->count[j];
        fprintf(stderr,"[ldl-super] n=%d supernodes=%d nnz(L)=%.4g panel entries=%.4g flops~%.3g widest row list=%d\n",
                n, F->sn->ns, exact, entries, flops, F->sn->maxm);
    }
    free(F->parent); F->parent = NULL;
    free(F->mark); F->mark = NULL;
    free(F->path); F->path = NULL;
    return F;
}

SpQd *spqd_analyze_super(int n, const int *Ap, const int *Ai, const int *sign) {
    return spqd_build_super(n, Ap, Ai, sign);
}

static void splu_ref_free(struct SpluRef *R);
/* NULL-safe, and safe on a HALF-BUILT struct: splu_factor calloc's the record
 * and calls this on its error paths, where only some of the arrays exist.  A
 * new field added to SpluFact has to be released here as well, or every one of
 * those paths leaks it. */
void splu_free(SpluFact *F) {
    if (!F) return;
    splu_ref_free(F->ref);
    free(F->perm); free(F->qperm); free(F->Lp); free(F->Li); free(F->Lx); free(F->Up); free(F->Ui); free(F->Ux);
    free(F);
}

/* ============================ sparse LDL' ============================
 * K = L D L', K symmetric (lower triangle in CSC).  L unit lower triangular,
 * D block-diagonal with 1x1 entries of mixed sign and 2x2 blocks that absorb a
 * (numerically) zero diagonal -- the case the conic/SDP KKT presents on its
 * equality rows.  The 2x2 pivots are chosen STATICALLY: a greedy matching pairs
 * each zero-diagonal node with an off-diagonal neighbour, then a permutation
 * (stored in L->perm) makes every pair adjacent; the left-looking elimination
 * treats pairs as rank-2 blocks.  Nodes with a nonzero diagonal stay 1x1 (a
 * quasi-definite K therefore factors exactly as the 1x1 version did).  No
 * dynamic pivoting.  K is the lower triangle of a symmetric matrix (strictly
 * upper entries are ignored, so a full symmetric CSC is accepted too).
 * For the algorithm see Duff-Pralet-style static 2x2 pivoting; the oracle is
 * the backward error ||Kx-b||/(||K|||x||+||b||) on random indefinite matrices
 * with structural zero diagonals (test_primal.c T253). */
SpLdl *spldl_factor(int n, const int *Kp, const int *Ki, const double *Kx) {
    /* All early buffers start NULL so a partial allocation can be released by
     * the done_early cleanup below (issue #20: a failing calloc used to be
     * written through). */
    int ok = 1;
    int *pair = NULL, *adjc = NULL, *arp = NULL, *ari = NULL, *cur = NULL;
    int *perm = NULL, *ip = NULL, *piv2 = NULL, *Pp = NULL, *Pi = NULL, *f = NULL;
    double *Pv = NULL;
#define CK(X) do { if (!(X)) { ok = 0; goto done_early; } } while (0)
    /* --- greedy symmetric matching on off-diagonal nonzeros --- */
    pair = (int *)malloc((size_t)n * sizeof(int));
    adjc = (int *)calloc((size_t)(n + 1), sizeof(int));
    CK(pair); CK(adjc);
    for (int j = 0; j < n; j++) for (int p = Kp[j]; p < Kp[j+1]; p++) { int i = Ki[p]; if (i > j) { adjc[j+1]++; adjc[i+1]++; } }
    /* adjacency CSR, fully symmetric (both directions of each edge) */
    arp = (int *)malloc((size_t)(n + 1) * sizeof(int)); CK(arp);
    arp[0] = 0; for (int j = 0; j < n; j++) arp[j+1] = arp[j] + adjc[j+1];
    ari = (int *)malloc((size_t)(arp[n] > 0 ? arp[n] : 1) * sizeof(int));
    cur = (int *)calloc((size_t)n, sizeof(int));
    CK(ari); CK(cur);
    for (int j = 0; j < n; j++) for (int p = Kp[j]; p < Kp[j+1]; p++) { int i = Ki[p]; if (i > j) { ari[arp[j] + cur[j]++] = i; ari[arp[i] + cur[i]++] = j; } }
    free(cur); cur = NULL;
    for (int k = 0; k < n; k++) pair[k] = -1;
    if (!getenv("NO2")) {
        double *diag = (double *)calloc((size_t)n, sizeof(double)), maxd = 0.0;
        if (!diag) { free(pair); free(adjc); free(arp); free(ari); return NULL; }
        for (int j = 0; j < n; j++) for (int p = Kp[j]; p < Kp[j+1]; p++) if (Ki[p] == j) { diag[j] = Kx[p]; if (fabs(Kx[p]) > maxd) maxd = fabs(Kx[p]); }
        double thr = 1e-12 * (maxd > 0 ? maxd : 1.0);
        for (int u = 0; u < n; u++) {
            if (pair[u] != -1) continue;
            if (fabs(diag[u]) > thr) continue;      /* nonzero diagonal -> 1x1 is fine */
            for (int q = arp[u]; q < arp[u+1]; q++) {
                int v = ari[q];
                if (v != u && pair[v] == -1) { pair[u] = v; pair[v] = u; break; }
            }
        }
        free(diag);
    }
    free(ari); free(arp); free(adjc); ari = NULL; arp = NULL; adjc = NULL;

    /* --- perm: pairs first (adjacent), then singletons --- */
    perm = (int *)malloc((size_t)n * sizeof(int));
    ip = (int *)malloc((size_t)n * sizeof(int));
    CK(perm); CK(ip);
    int pos = 0;
    for (int u = 0; u < n; u++) if (pair[u] != -1 && u < pair[u]) { perm[pos++] = u; perm[pos++] = pair[u]; }
    for (int u = 0; u < n; u++) if (pair[u] == -1) perm[pos++] = u;
    for (int k = 0; k < n; k++) ip[perm[k]] = k;
    /* static pair in permuted order: is k the first of a 2x2? */
    piv2 = (int *)calloc((size_t)n, sizeof(int)); CK(piv2);
    for (int k = 0; k + 1 < n; k++) {
        int u = perm[k], v = perm[k+1];
        if (pair[u] == v) { piv2[k] = 1; k++; }
    }

    /* --- permuted lower CSC of K --- */
    Pp = (int *)calloc((size_t)(n + 1), sizeof(int)); CK(Pp);
    for (int j = 0; j < n; j++) for (int p = Kp[j]; p < Kp[j+1]; p++) {
        int a = ip[Ki[p]], b = ip[j];      /* original (row=Ki[p]>=j) */
        int col = a < b ? a : b; Pp[col+1]++;
    }
    for (int j = 0; j < n; j++) Pp[j+1] += Pp[j];
    int pn = Pp[n];
    Pi = (int *)malloc((size_t)(pn > 0 ? pn : 1) * sizeof(int));
    Pv = (double *)malloc((size_t)(pn > 0 ? pn : 1) * sizeof(double));
    f = (int *)calloc((size_t)n, sizeof(int));
    CK(Pi); CK(Pv); CK(f);
    for (int j = 0; j < n; j++) for (int p = Kp[j]; p < Kp[j+1]; p++) {
        int a = ip[Ki[p]], b = ip[j];
        int col = a < b ? a : b, row = a < b ? b : a;
        int q = Pp[col] + f[col]++; Pi[q] = row; Pv[q] = Kx[p];
    }
    free(f);

done_early:
    if (!ok) {
        free(pair); free(adjc); free(arp); free(ari); free(cur);
        free(perm); free(ip); free(piv2); free(Pp); free(Pi); free(Pv); free(f);
        return NULL;
    }
    /* --- left-looking SpLdl with static 2x2 blocks --- */
    int **ci = (int **)calloc((size_t)n, sizeof(int *));
    double **cv = (double **)calloc((size_t)n, sizeof(double *));
    int *cn = (int *)calloc((size_t)n, sizeof(int));
    int *cc = (int *)calloc((size_t)n, sizeof(int));
    int **ri = (int **)calloc((size_t)n, sizeof(int *));
    double **rv = (double **)calloc((size_t)n, sizeof(double *));
    int *rn = (int *)calloc((size_t)n, sizeof(int));
    int *rc = (int *)calloc((size_t)n, sizeof(int));
    double *w = (double *)calloc((size_t)n, sizeof(double));
    double *w2 = (double *)calloc((size_t)n, sizeof(double));
    double *d = (double *)calloc((size_t)n, sizeof(double));
    double *Doff = (double *)calloc((size_t)n, sizeof(double));
    int *mark = (int *)calloc((size_t)n, sizeof(int));
    int *bseen = (int *)calloc((size_t)n, sizeof(int));
    int *touched = (int *)malloc((size_t)n * sizeof(int));
    int *touched2 = (int *)malloc((size_t)n * sizeof(int));
#define ENSURE(P,V,CAP,NEED) do { if ((CAP) < (int)(NEED)) { int nc=(CAP)?(CAP):4; while(nc<(int)(NEED)) nc*=2; \
    int *a=(int*)realloc(P,(size_t)nc*sizeof(int)); double *b=(double*)realloc(V,(size_t)nc*sizeof(double)); \
    if(!a||!b){free(a);free(b);FAIL();} (P)=a;(V)=b;(CAP)=nc; } } while(0)

#define FAIL() do { ok = 0; goto done; } while (0)
    int stamp = 0;
    if (!ci||!cv||!cn||!cc||!ri||!rv||!rn||!rc||!w||!w2||!d||!Doff||!mark||!bseen||!touched||!touched2) {
        for (int q = 0; q < n; q++) { if (ci) free(ci[q]); if (cv) free(cv[q]); if (ri) free(ri[q]); if (rv) free(rv[q]); }
        free(ci);free(cv);free(cn);free(cc);free(ri);free(rv);free(rn);free(rc);
        free(w);free(w2);free(d);free(Doff);free(mark);free(bseen);free(touched);free(touched2);
        free(Pp); free(Pi); free(Pv); free(perm); free(ip); free(piv2); free(pair); free(ari); free(arp); free(adjc);
        return NULL;
    }
    for (int c = 0; c < n && ok; ) {
        /* ---- updated column c ---- */
        stamp++;
        int nt = 0;
        for (int p = Pp[c]; p < Pp[c+1]; p++) { int i = Pi[p]; if (i < c) continue;
            if (mark[i] != stamp) { mark[i] = stamp; touched[nt++] = i; w[i] = 0.0; } w[i] += Pv[p]; }
        for (int q = 0; q < rn[c]; q++) {
            int m = ri[c][q];
            int isblk = piv2[m] || (m > 0 && piv2[m-1]);
            if (isblk) {
                int f = piv2[m] ? m : m - 1;
                if (bseen[f] == stamp) continue;
                bseen[f] = stamp;
                double lf = 0.0, lf1 = 0.0;
                for (int q2 = 0; q2 < rn[c]; q2++) { if (ri[c][q2] == f) lf = rv[c][q2]; else if (ri[c][q2] == f+1) lf1 = rv[c][q2]; }
                double a2 = d[f], b2 = Doff[f], c2 = d[f+1];
                double u1 = a2*lf + b2*lf1, u2 = b2*lf + c2*lf1;
                for (int p = 0; p < cn[f]; p++) { int i = ci[f][p]; if (i < c) continue;
                    if (mark[i] != stamp) { mark[i] = stamp; touched[nt++] = i; w[i] = 0.0; } w[i] -= cv[f][p]*u1; }
                for (int p = 0; p < cn[f+1]; p++) { int i = ci[f+1][p]; if (i < c) continue;
                    if (mark[i] != stamp) { mark[i] = stamp; touched[nt++] = i; w[i] = 0.0; } w[i] -= cv[f+1][p]*u2; }
            } else {
                double u = d[m]*rv[c][q];
                for (int p = 0; p < cn[m]; p++) { int i = ci[m][p]; if (i < c) continue;
                    if (mark[i] != stamp) { mark[i] = stamp; touched[nt++] = i; w[i] = 0.0; } w[i] -= cv[m][p]*u; }
            }
        }

        if (!piv2[c]) {
            double dj = w[c];
            if (!(fabs(dj) > 1e-300)) FAIL();
            d[c] = dj;
            /* column c of L */
            ENSURE(ci[c], cv[c], cc[c], nt + 1);
            ci[c][0] = c; cv[c][0] = 1.0; cn[c] = 1;
            for (int q = 0; q < nt; q++) { int i = touched[q]; double v = w[i]; w[i] = 0.0; if (i == c) continue; v /= dj; if (v == 0.0) continue;
                ci[c][cn[c]] = i; cv[c][cn[c]] = v; cn[c]++;
                ENSURE(ri[i], rv[i], rc[i], rn[i] + 1);
                ri[i][rn[i]] = c; rv[i][rn[i]] = v; rn[i]++; }
            c += 1;
        } else {
            /* ---- need updated column c+1 too (subtract prior blocks m < c) ---- */
            int k = c + 1;
            stamp++;
            int nt2 = 0;
            for (int p = Pp[k]; p < Pp[k+1]; p++) { int i = Pi[p]; if (i < k) continue;
                if (mark[i] != stamp) { mark[i] = stamp; touched2[nt2++] = i; w2[i] = 0.0; } w2[i] += Pv[p]; }
            for (int q = 0; q < rn[k]; q++) {
                int m = ri[k][q];
                if (m >= c) continue;                /* only blocks strictly before c */
                int isblk = piv2[m] || (m > 0 && piv2[m-1]);
                if (isblk) {
                    int f = piv2[m] ? m : m - 1;
                    if (bseen[f] == stamp) continue;
                    bseen[f] = stamp;
                    double lf = 0.0, lf1 = 0.0;
                    for (int q2 = 0; q2 < rn[k]; q2++) { if (ri[k][q2] == f) lf = rv[k][q2]; else if (ri[k][q2] == f+1) lf1 = rv[k][q2]; }
                    double a2 = d[f], b2 = Doff[f], c2 = d[f+1];
                    double u1 = a2*lf + b2*lf1, u2 = b2*lf + c2*lf1;
                    for (int p = 0; p < cn[f]; p++) { int i = ci[f][p]; if (i < k) continue;
                        if (mark[i] != stamp) { mark[i] = stamp; touched2[nt2++] = i; w2[i] = 0.0; } w2[i] -= cv[f][p]*u1; }
                    for (int p = 0; p < cn[f+1]; p++) { int i = ci[f+1][p]; if (i < k) continue;
                        if (mark[i] != stamp) { mark[i] = stamp; touched2[nt2++] = i; w2[i] = 0.0; } w2[i] -= cv[f+1][p]*u2; }
                } else {
                    double u = d[m]*rv[k][q];
                    for (int p = 0; p < cn[m]; p++) { int i = ci[m][p]; if (i < k) continue;
                        if (mark[i] != stamp) { mark[i] = stamp; touched2[nt2++] = i; w2[i] = 0.0; } w2[i] -= cv[m][p]*u; }
                }
            }
            double a = w[c], b = w[k], cdiag = w2[k];
            double det = a*cdiag - b*b;
            if (!(fabs(det) > 1e-300)) FAIL();
            d[c] = a; d[k] = cdiag; Doff[c] = b;
            /* columns c and k of L: below the pair only (i > k) */
            ENSURE(ci[c], cv[c], cc[c], nt + nt2 + 1);
            ENSURE(ci[k], cv[k], cc[k], nt + nt2 + 1);
            ci[c][0] = c; cv[c][0] = 1.0; cn[c] = 1;
            ci[k][0] = k; cv[k][0] = 1.0; cn[k] = 1;
            for (int i = k + 1; i < n; i++) {
                double wi = 0.0, w2i = 0.0;
                int found = 0;
                for (int q = 0; q < nt; q++) if (touched[q] == i) { wi = w[i]; found = 1; break; }
                int found2 = 0;
                for (int q = 0; q < nt2; q++) if (touched2[q] == i) { w2i = w2[i]; found2 = 1; break; }
                if (!found && !found2) continue;
                double lij = (wi*cdiag - w2i*b) / det;
                double lik = (w2i*a - wi*b) / det;
                if (lij != 0.0) { ci[c][cn[c]] = i; cv[c][cn[c]] = lij; cn[c]++;
                    ENSURE(ri[i], rv[i], rc[i], rn[i] + 1);
                    ri[i][rn[i]] = c; rv[i][rn[i]] = lij; rn[i]++; }
                if (lik != 0.0) { ci[k][cn[k]] = i; cv[k][cn[k]] = lik; cn[k]++;
                    ENSURE(ri[i], rv[i], rc[i], rn[i] + 1);
                    ri[i][rn[i]] = k; rv[i][rn[i]] = lik; rn[i]++; }
            }
            for (int q = 0; q < nt; q++) w[touched[q]] = 0.0;
            for (int q = 0; q < nt2; q++) w2[touched2[q]] = 0.0;
            c += 2;
        }
    }
done:
    if (!ok) {
        for (int q = 0; q < n; q++) { free(ci[q]); free(cv[q]); free(ri[q]); free(rv[q]); }
        free(ci); free(cv); free(cn); free(cc); free(ri); free(rv); free(rn); free(rc);
        free(w); free(w2); free(d); free(Doff); free(mark); free(bseen); free(touched); free(touched2);
        free(Pp); free(Pi); free(Pv); free(perm); free(ip); free(piv2); free(pair);
        return NULL;
    }
    SpLdl *L = (SpLdl *)calloc(1, sizeof(SpLdl));
    if (!L) return NULL;
    int total = 0; for (int j = 0; j < n; j++) total += cn[j];
    L->n = n;
    L->Lp = (int *)malloc((size_t)(n+1)*sizeof(int));
    L->Li = (int *)malloc((size_t)(total>0?total:1)*sizeof(int));
    L->Lx = (double *)malloc((size_t)(total>0?total:1)*sizeof(double));
    L->D = (double *)malloc((size_t)n*sizeof(double));
    L->piv2 = (int *)malloc((size_t)n*sizeof(int));
    L->Doff = (double *)malloc((size_t)n*sizeof(double));
    L->perm = (int *)malloc((size_t)n*sizeof(int));
    if (!L->Lp || !L->Li || !L->Lx || !L->D || !L->piv2 || !L->Doff || !L->perm) { spldl_free(L); return NULL; }
    int off = 0;
    for (int j = 0; j < n; j++) { L->Lp[j] = off; for (int p = 0; p < cn[j]; p++) { L->Li[off] = ci[j][p]; L->Lx[off] = cv[j][p]; off++; } }
    L->Lp[n] = off;
    for (int j = 0; j < n; j++) { L->D[j] = d[j]; L->piv2[j] = piv2[j]; L->Doff[j] = Doff[j]; L->perm[j] = perm[j]; }
    for (int q = 0; q < n; q++) { free(ci[q]); free(cv[q]); free(ri[q]); free(rv[q]); }
    free(ci); free(cv); free(cn); free(cc); free(ri); free(rv); free(rn); free(rc);
    free(w); free(w2); free(d); free(Doff); free(mark); free(bseen); free(touched); free(touched2);
    free(Pp); free(Pi); free(Pv); free(perm); free(ip); free(piv2); free(pair);
    return L;
#undef ENSURE
#undef FAIL
}

/* Solve K u = rhs in place through forward, block-diagonal, backward sweeps.
 * Applies the stored permutation forth and back. Returns 0 ok, -1 on failure. */
int spldl_solve(const SpLdl *L, double *rhs) {
    int n = L->n;
    double *buf = rhs;
    if (L->perm) { buf = (double *)malloc((size_t)n*sizeof(double)); for (int i = 0; i < n; i++) buf[i] = rhs[L->perm[i]]; }
    for (int k = 0; k < n; ) {
        if (L->piv2[k]) {
            double y0 = buf[k], y1 = buf[k+1];
            for (int p = L->Lp[k]; p < L->Lp[k+1]; p++) { int i = L->Li[p]; if (i > k+1) buf[i] -= L->Lx[p]*y0; }
            for (int p = L->Lp[k+1]; p < L->Lp[k+2]; p++) { int i = L->Li[p]; if (i > k+1) buf[i] -= L->Lx[p]*y1; }
            k += 2;
        } else {
            double yk = buf[k];
            for (int p = L->Lp[k]; p < L->Lp[k+1]; p++) { int i = L->Li[p]; if (i > k) buf[i] -= L->Lx[p]*yk; }
            k += 1;
        }
    }
    for (int k = 0; k < n; ) {
        if (L->piv2[k]) {
            double a = L->D[k], b = L->Doff[k], c = L->D[k+1];
            double det = a*c - b*b; if (!(fabs(det) > 0.0)) return -1;
            double inv = 1.0/det, y0 = buf[k], y1 = buf[k+1];
            buf[k] = (y0*c - y1*b)*inv; buf[k+1] = (y1*a - y0*b)*inv; k += 2;
        } else { if (L->D[k] == 0.0) return -1; buf[k] /= L->D[k]; k += 1; }
    }
    for (int k = n-1; k >= 0; ) {
        if (k > 0 && L->piv2[k-1]) {
            double s0 = buf[k-1], s1 = buf[k];
            for (int p = L->Lp[k-1]; p < L->Lp[k]; p++) { int i = L->Li[p]; if (i > k) s0 -= L->Lx[p]*buf[i]; }
            for (int p = L->Lp[k]; p < L->Lp[k+1]; p++) { int i = L->Li[p]; if (i > k) s1 -= L->Lx[p]*buf[i]; }
            buf[k-1] = s0; buf[k] = s1; k -= 2;
        } else {
            double s = buf[k];
            for (int p = L->Lp[k]; p < L->Lp[k+1]; p++) { int i = L->Li[p]; if (i > k) s -= L->Lx[p]*buf[i]; }
            buf[k] = s; k -= 1;
        }
    }
    if (L->perm) { for (int i = 0; i < n; i++) rhs[L->perm[i]] = buf[i]; free(buf); }
    return 0;
}

/* Release a sparse LDL' factor and its permutation. NULL-safe. */
void spldl_free(SpLdl *L) { if (!L) return; free(L->Lp); free(L->Li); free(L->Lx); free(L->D); free(L->piv2); free(L->Doff); free(L->perm); free(L); }

/* ================= dense LDL^T with Bunch-Kaufman pivoting =================
 * For a symmetric indefinite K with zero-diagonal rows (the conic KKT Esoc
 * block): a 1x1 LDL has no pivot there, a 2x2 block does.  Symmetric
 * permutations, so the solve is forward/block-diagonal/backward plus the
 * permutation. */
/* Factor a dense symmetric indefinite matrix with Bunch-Kaufman pivoting.
 * Copies A, builds L/D with 1x1 and 2x2 blocks. NULL on singular input. */
SpBK *dmat_ldl_bk(int n, const double *A) {
    if (n <= 0 || !A) return NULL;
    SpBK *F = (SpBK *)calloc(1, sizeof(SpBK));
    if (!F) return NULL;
    F->n = n;
    F->perm = (int *)malloc((size_t)n * sizeof(int));
    F->piv2 = (int *)calloc((size_t)n, sizeof(int));
    F->LU = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    if (!F->perm || !F->piv2 || !F->LU) { dmat_ldl_bk_free(F); return NULL; }
    memcpy(F->LU, A, (size_t)n * (size_t)n * sizeof(double));
    for (int k = 0; k < n; k++) F->perm[k] = k;
    const double alpha = (1.0 + sqrt(17.0)) / 8.0;
    double *L = F->LU;
    int k = 0;
    while (k < n) {
        double mu = 0.0; int r = -1;
        for (int i = k + 1; i < n; i++) { double a = fabs(L[(size_t)i * n + k]); if (a > mu) { mu = a; r = i; } }
        if (fabs(L[(size_t)k * n + k]) >= alpha * mu || r < 0) {
            double d = L[(size_t)k * n + k];
            if (fabs(d) < 1e-300) { dmat_ldl_bk_free(F); return NULL; }
            for (int i = k + 1; i < n; i++) L[(size_t)i * n + k] /= d;
            for (int i = k + 1; i < n; i++) { double li = L[(size_t)i * n + k];
                for (int j = k + 1; j <= i; j++) L[(size_t)i * n + j] -= li * d * L[(size_t)j * n + k]; }
            F->piv2[k] = 0; k += 1;
        } else {
            if (r != k + 1) {   /* symmetric swap k+1 <-> r */
                for (int j = 0; j < n; j++) { double t = L[(size_t)(k+1)*n+j]; L[(size_t)(k+1)*n+j] = L[(size_t)r*n+j]; L[(size_t)r*n+j] = t; }
                for (int i = 0; i < n; i++) { double t = L[(size_t)i*n+(k+1)]; L[(size_t)i*n+(k+1)] = L[(size_t)i*n+r]; L[(size_t)i*n+r] = t; }
                int t = F->perm[k+1]; F->perm[k+1] = F->perm[r]; F->perm[r] = t;
            }
            double a = L[(size_t)k*n+k], b = L[(size_t)(k+1)*n+k], c = L[(size_t)(k+1)*n+(k+1)];
            double det = a * c - b * b;
            if (fabs(det) < 1e-300) { dmat_ldl_bk_free(F); return NULL; }
            double inv = 1.0 / det;
            for (int i = k + 2; i < n; i++) {
                double u1 = L[(size_t)i*n+k], u2 = L[(size_t)i*n+(k+1)];
                L[(size_t)i*n+k]     = (u1*c - u2*b) * inv;
                L[(size_t)i*n+(k+1)] = (u2*a - u1*b) * inv;
            }
            for (int i = k + 2; i < n; i++) {
                double li1 = L[(size_t)i*n+k], li2 = L[(size_t)i*n+(k+1)];
                for (int j = k + 2; j <= i; j++) {
                    double lj1 = L[(size_t)j*n+k], lj2 = L[(size_t)j*n+(k+1)];
                    L[(size_t)i*n+j] -= li1*(a*lj1 + b*lj2) + li2*(b*lj1 + c*lj2);
                }
            }
            F->piv2[k] = 1; F->piv2[k+1] = 0; k += 2;
        }
    }
    return F;
}

/* Solve through a dense Bunch-Kaufman factor with block-atomic sweeps.
 * Permutes rhs forth and back. Returns 0 ok, -1 on singular block. */
int dmat_ldl_bk_solve(const SpBK *F, double *rhs) {
    if (!F || !rhs) return -1;
    int n = F->n; const double *L = F->LU;
    double *b = (double *)malloc((size_t)n * sizeof(double));
    if (!b) return -1;
    for (int k = 0; k < n; k++) b[k] = rhs[F->perm[k]];
    /* forward L y = b: a 2x2 pivot's two columns have NO internal L entry, so
     * the block is advanced/consumed together (L[k+1][k] is D's off-diagonal). */
    for (int k = 0; k < n; ) {
        if (F->piv2[k]) {
            double y0 = b[k], y1 = b[k+1];
            for (int i = k + 2; i < n; i++) b[i] -= L[(size_t)i*n+k]*y0 + L[(size_t)i*n+(k+1)]*y1;
            k += 2;
        } else { double yk = b[k]; for (int i = k + 1; i < n; i++) b[i] -= L[(size_t)i*n+k]*yk; k += 1; }
    }
    for (int k = 0; k < n; ) {
        if (F->piv2[k]) {
            double a = L[(size_t)k*n+k], bb = L[(size_t)(k+1)*n+k], c = L[(size_t)(k+1)*n+(k+1)];
            double det = a * c - bb * bb; if (fabs(det) < 1e-300) { free(b); return -1; }
            double inv = 1.0 / det, y0 = b[k], y1 = b[k+1];
            b[k] = (y0*c - y1*bb) * inv; b[k+1] = (y1*a - y0*bb) * inv; k += 2;
        } else {
            if (L[(size_t)k*n+k] == 0.0) { free(b); return -1; }
            b[k] /= L[(size_t)k*n+k]; k += 1;
        }
    }
    /* backward L' x = z, same block-atomic treatment */
    for (int k = n - 1; k >= 0; ) {
        if (k > 0 && F->piv2[k-1]) {
            double s0 = b[k-1], s1 = b[k];
            for (int i = k + 1; i < n; i++) { s0 -= L[(size_t)i*n+(k-1)]*b[i]; s1 -= L[(size_t)i*n+k]*b[i]; }
            b[k-1] = s0; b[k] = s1; k -= 2;
        } else { double s = b[k]; for (int i = k + 1; i < n; i++) s -= L[(size_t)i*n+k]*b[i]; b[k] = s; k -= 1; }
    }
    for (int k = 0; k < n; k++) rhs[F->perm[k]] = b[k];
    free(b);
    return 0;
}

/* Release a dense Bunch-Kaufman factor. NULL-safe. */
void dmat_ldl_bk_free(SpBK *F) {
    if (!F) return;
    free(F->perm); free(F->piv2); free(F->LU); free(F);
}

/* ===================== numerical refactorization (attempts.md F156) =====================
 * splu_factor_ord pays for its generality at every call: SRow records grown with realloc, a pivot
 * search, column incidence bitsets, the extraction of L and U.  Inside an interior point the
 * pattern is fixed and the values move a little, so the previous factor already holds what is
 * expensive to find: the permutations and the structure of L and U.  The refactorization is a
 * row-by-row (IKJ) elimination of B = P A Q in exactly those positions:
 *     for row i:  w <- B(i,:);  for k in L(i,:) ascending:  l = w[k]/U(k,k);  w[j] -= l U(k,j), j > k
 *                 L(i,k) <- l;  U(i,:) <- w
 * It does the same arithmetic as the elimination for the same pivots, only without the search.  The
 * structure is a SUPERSET of what the new values need except in one case, an entry the old
 * elimination dropped because it was exactly 0.0: an update that lands outside the stored pattern is
 * detected (stamped columns) and refused. */
struct SpluRef {
    int n;
    int *Bp, *Bj, *Bx;   /* B = P A Q by position rows: entries (position column, index into Ax) */
    int *Rp, *Rk, *Rx;   /* L by rows: row i -> (k, index into Lx), k ascending */
    int *dg;             /* index into Ux of the diagonal of row i */
    int *mark;           /* stamp per position column */
    double *w;
};

static void splu_ref_free(struct SpluRef *R) {
    if (!R) return;
    free(R->Bp); free(R->Bj); free(R->Bx); free(R->Rp); free(R->Rk); free(R->Rx);
    free(R->dg); free(R->mark); free(R->w); free(R);
}

static struct SpluRef *splu_ref_build(const SpluFact *F, const int *Ap, const int *Ai) {
    int n = F->n, nnz = Ap[n];
    struct SpluRef *R = (struct SpluRef *)calloc(1, sizeof *R);
    if (!R) return NULL;
    R->n = n;
    int *ipos = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));   /* original row -> position */
    int *iq = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));     /* original column -> position */
    R->Bp = (int *)calloc((size_t)n + 1, sizeof(int)); R->Rp = (int *)calloc((size_t)n + 1, sizeof(int));
    R->Bj = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int)); R->Bx = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    int lnz = F->Lp[n];
    R->Rk = (int *)malloc((size_t)(lnz > 0 ? lnz : 1) * sizeof(int)); R->Rx = (int *)malloc((size_t)(lnz > 0 ? lnz : 1) * sizeof(int));
    R->dg = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    R->mark = (int *)calloc((size_t)(n > 0 ? n : 1), sizeof(int)); R->w = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    int *cur = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    if (!ipos || !iq || !R->Bp || !R->Rp || !R->Bj || !R->Bx || !R->Rk || !R->Rx || !R->dg || !R->mark || !R->w || !cur) {
        free(ipos); free(iq); free(cur); splu_ref_free(R); return NULL; }
    for (int k = 0; k < n; k++) { ipos[F->perm[k]] = k; iq[F->qperm[k]] = k; }
    for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) R->Bp[ipos[Ai[p]] + 1]++;
    for (int i = 0; i < n; i++) R->Bp[i + 1] += R->Bp[i];
    for (int i = 0; i < n; i++) cur[i] = R->Bp[i];
    for (int j = 0; j < n; j++) for (int p = Ap[j]; p < Ap[j + 1]; p++) {
        int i = ipos[Ai[p]], q = cur[i]++; R->Bj[q] = iq[j]; R->Bx[q] = p; }
    for (int p = 0; p < lnz; p++) R->Rp[F->Li[p] + 1]++;
    for (int i = 0; i < n; i++) R->Rp[i + 1] += R->Rp[i];
    for (int i = 0; i < n; i++) cur[i] = R->Rp[i];
    for (int j = 0; j < n; j++) for (int p = F->Lp[j]; p < F->Lp[j + 1]; p++) {
        int i = F->Li[p], q = cur[i]++; R->Rk[q] = j; R->Rx[q] = p; }
    for (int i = 0; i < n; i++) {
        int d = -1;
        for (int q = F->Up[i]; q < F->Up[i + 1]; q++) if (F->Ui[q] == i) { d = q; break; }
        if (d < 0) { free(ipos); free(iq); free(cur); splu_ref_free(R); return NULL; }
        R->dg[i] = d;
    }
    free(ipos); free(iq); free(cur);
    return R;
}

int splu_refactor(SpluFact *F, const int *Ap, const int *Ai, const double *Ax) {
    if (!F || !Ap || !Ai || !Ax || !F->Lp || !F->Up) return -1;
    if (!F->ref) { F->ref = splu_ref_build(F, Ap, Ai); if (!F->ref) return -1; }
    struct SpluRef *R = F->ref;
    int n = F->n, stamp = 0;
    double *w = R->w;
    for (int i = 0; i < n; i++) {
        stamp++;
        for (int q = R->Rp[i]; q < R->Rp[i + 1]; q++) R->mark[R->Rk[q]] = stamp;
        for (int q = F->Up[i]; q < F->Up[i + 1]; q++) R->mark[F->Ui[q]] = stamp;
        for (int e = R->Bp[i]; e < R->Bp[i + 1]; e++) {
            if (R->mark[R->Bj[e]] != stamp) { if (getenv("GMB_REF_DBG")) fprintf(stderr, "  [refactor] A entry outside structure at row %d col %d\n", i, R->Bj[e]); return -1; }
            w[R->Bj[e]] = Ax[R->Bx[e]];
        }
        for (int q = R->Rp[i]; q < R->Rp[i + 1]; q++) {
            int k = R->Rk[q];
            double l = w[k] / F->Ux[R->dg[k]];
            w[k] = 0.0;
            F->Lx[R->Rx[q]] = l;
            if (l == 0.0) continue;
            for (int u = F->Up[k]; u < F->Up[k + 1]; u++) {
                int j = F->Ui[u];
                if (j <= k) continue;
                if (R->mark[j] != stamp) { if (getenv("GMB_REF_DBG")) fprintf(stderr, "  [refactor] fill outside structure at row %d (k=%d) col %d\n", i, k, j); return -1; }
                w[j] -= l * F->Ux[u];
            }
        }
        for (int q = F->Up[i]; q < F->Up[i + 1]; q++) { F->Ux[q] = w[F->Ui[q]]; w[F->Ui[q]] = 0.0; }
        double piv = F->Ux[R->dg[i]];
        if (!(fabs(piv) > 1e-300) || !isfinite(piv)) { if (getenv("GMB_REF_DBG")) fprintf(stderr, "  [refactor] bad pivot %g at row %d\n", piv, i); return -1; }
    }
    return 0;
}
