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

/* linalg.h - dense linear algebra for primal
 * (rewritten: adds reusable LU factorization used by the IPM; the old API
 *  is preserved for compatibility) */
#ifndef LINALG_H
#define LINALG_H

typedef struct { int m, n; double **v; } DMat;

/* Allocate an m x n dense matrix, zero-initialized.
 * Returns NULL on allocation failure; free with dmat_free. */
DMat *dmat_new(int m, int n);
/* Free a dense matrix created by dmat_new. NULL-safe. */
void  dmat_free(DMat *A);

/* solve A x = b by LU with partial pivoting (destroys A, b). returns 0 ok. */
int dmat_solve_lu(DMat *A, double *b, int n);
/* Cholesky factor of symmetric positive-definite A (in place, lower). 0 ok. */
int dmat_cholesky(DMat *A, int n);
/* solve using Cholesky factor L: A x = b. 0 ok. */
int dmat_chol_solve(const DMat *L, double *b, int n);

/* vector helpers */
void dvec_axpy(int n, double a, const double *x, double *y); /* y += a*x */
double dvec_dot(int n, const double *x, const double *y);
double dvec_norm2(int n, const double *x);
double dvec_norm_inf(int n, const double *x);

/* ---- reusable LU factorization (used by the interior-point solver) ---- */
typedef struct {
    int n;
    int ok;        /* 1 if factorization succeeded */
    double *lu;    /* n x n row-major, factored in place */
    int *piv;      /* pivot rows */
} LuFact;

/* factor a copy of A (n x n, row-major).  Returns NULL when A is singular
 * (pivot below 1e-300, i.e. exactly zero) and on allocation failure; a
 * non-NULL factor always has ok == 1, so the pointer test IS the singularity
 * test and ok is read only by dmat_lu_solve.  */
LuFact *dmat_lu_factor(const double *A, int n);
/* solve in place: rhs has length n. returns 0 ok, -1 singular. */
int dmat_lu_solve(const LuFact *f, double *rhs);
/* same, compensated (Neumaier+FMA) triangular sweeps -- for the degenerate
 * PSD/SOC path in sdp.c only, see linalg.c. */
int dmat_lu_solve_comp(const LuFact *f, double *rhs);
/* Release an LU factor created by dmat_lu_factor. NULL-safe. */
void dmat_lu_free(LuFact *f);

/* ---- symmetric eigenvalues (Jacobi rotations) ----
 * A: n x n row-major symmetric (modified? no: internal copy).
 * eval[n] = eigenvalues in order of interest (ascending NOT guaranteed,
 * call site finds the minimum), evec = n x n row-major column k = eigenvector k. */
void dmat_eig_jacobi(int n, const double *A, double *eval, double *evec);
/* The two-sided Jacobi update (2 row + 2 column passes per rotation), kept for
 * the one caller whose numerics are calibrated to it rather than to the
 * one-sided form: the experimental HSD path in sdp.c.  Same rotations, same
 * sweep order, same tolerance as dmat_eig_jacobi. */
void dmat_eig_jacobi_twosided(int n, const double *A, double *eval, double *evec);

/* ---- sparse Cholesky  K = L L'  (K symmetric positive definite) ----
 * K in CSC: only the LOWER triangle (Ki[p] >= column). L is lower
 * triangular in CSC (rows unsorted within the column). Left-looking
 * factorization column by column; fill-in is handled dynamically
 * (adjoint of L' maintained incrementally). Returns NULL when K is not
 * numerically positive definite (the caller regularizes and retries).
 * A repeated (row,column) position is merged, not dropped: the column is
 * scattered into the dense work vector with w[i] += Kx[p]. */
typedef struct {
    int n;
    int *Lp;      /* n+1 column pointers */
    int *Li;      /* row indices */
    double *Lx;   /* values */
    int *perm;    /* fill-reducing ordering perm[k] = original index at position k
                   * (NULL if the natural order was used); spchol_solve_ord undoes
                   * it, spchol_solve and spchol_solve_all refuse a factor that
                   * has one */
} SpChol;

/* Factor K in natural order (no fill-reducing permutation).
 * Returns NULL on allocation failure or non-positive-definite pivot. */
SpChol *spchol_factor(int n, const int *Kp, const int *Ki, const double *Kx);
/* Same, and on a non-positive pivot reports the pivot value that failed (the
 * negative dj of H_jj minus the contributions of the previous columns).  That
 * number is the smallest diagonal shift that would make the matrix positive
 * definite, so a caller can repair the matrix by exactly that much instead of
 * guessing a tolerance: socp.c uses it to keep the normal equations usable near
 * a degenerate scaling point.  fail_dj may be NULL.  A NULL return with
 * *fail_dj still 0.0 means allocation failure, not a bad pivot. */
SpChol *spchol_factor_fail(int n, const int *Kp, const int *Ki, const double *Kx,
                           double *fail_dj);
/* same, with a fill-reducing AMD ordering applied internally (undone by
 * spchol_solve_ord); used by the sparse interior points, where fill matters. */
SpChol *spchol_factor_ord(int n, const int *Kp, const int *Ki, const double *Kx);
/* The AMD ordering of a pattern, to hand back to spchol_factor_perm.  A caller
 * whose K pattern is fixed across iterations (an IPM whose normal-equation
 * matrix changes only in VALUES) computes this once instead of per iteration.
 * Caller frees; NULL on allocation failure. */
int *spchol_order(int n, const int *Kp, const int *Ki);
/* Same factor as spchol_factor_ord but through a CALLER-SUPPLIED permutation
 * (copied, any permutation of 0..n-1), skipping the AMD computation. */
SpChol *spchol_factor_perm(int n, const int *Kp, const int *Ki, const double *Kx,
                           const int *perm);
/* Solve through any factor, undoing its ordering when it has one.
 * Operates in place on rhs. 0 ok, -1 on NULL input or solve failure. */
int spchol_solve_ord(const SpChol *L, double *rhs);
/* solve K u = rhs in place through a natural-order factor. 0 ok, -1 singular
 * or an ordered factor (whose solve is spchol_solve_ord). */
int spchol_solve(const SpChol *L, double *rhs);
/* Cholesky of a matrix known to have a FULL lower triangle: the same
 * left-looking operations as spchol_factor_nat (same k and i order), writing the
 * dense triangle straight into the CSC arrays, with no per-column growth and no
 * row-adjacency indirection.  Kd is row-major (Kd[i*n+j]).  NULL on bad input,
 * alloc failure or a non-positive pivot. */
SpChol *spchol_factor_dense(int n, const double *Kd);
/* Solve K * B = R for `nrhs` right-hand sides at once, B laid out row-major as
 * B[row*nrhs + col] (i.e. each RHS is a contiguous nrhs-strided vector).  One
 * pass over the factor instead of nrhs, and per-RHS the same operation order as
 * spchol_solve, so the numbers are identical.  Natural-order factors only.
 * 0 ok, -1 on failure or an ordered factor. */
int spchol_solve_all(const SpChol *L, double *B, int nrhs);
/* Release a sparse Cholesky factor, including its ordering. NULL-safe. */
void spchol_free(SpChol *L);

/* ---- sparse LU with partial pivoting (non-symmetric A), P A = L U ----
 * A given in CSC (Ap[n+1], Ai, Ax).  L is CSC with the unit diagonal implicit;
 * U is CSR BY POSITION ROW (Up indexes rows, Ui holds column indices), which
 * is what the extraction loop and the back substitution both do.
 * perm[k] = original row placed at position k; qperm[k] = original column
 * placed at position k (the fill-reducing ordering; the natural order is kept
 * when sym_amd cannot run).  Returns NULL if singular (pivot below 1e-300) or
 * if a row cannot grow.
 * REQUIREMENT: within a column the row indices are DISTINCT.  The elimination
 * stages a row update with w[col] = rows[i].cv[a] and reads a pivot with
 * srow_get, which returns the FIRST match -- a repeated position therefore
 * contributes its last value to the update and its first value to the pivot
 * search, never their sum.  The caller must merge (tri3_to_csc in socp.c
 * assembles the conic KKT and does).
 * Solve applies P, then forward/back substitution, then maps back through q. */
typedef struct {
    int n;
    int *perm;     /* n: row permutation (position -> original row) */
    int *qperm;    /* n: column permutation (position -> original column), fill-reducing */
    int *Lp, *Li; double *Lx;   /* L in CSC, unit diagonal implicit */
    int *Up, *Ui; double *Ux;   /* U in CSR by position row: Up[i]..Up[i+1] are row i's columns */
    struct SpluRef *ref;        /* structure of splu_refactor, built on its first call and owned by the factor */
} SpluFact;

/* Numerical REFACTORIZATION: recompute L and U for new values Ax of the SAME pattern (Ap, Ai) the
 * factor was made from, keeping its row and column permutations and its sparsity structure (no pivot
 * search, no allocation after the first call).  Returns 0 on success and -1 when the new values do
 * not fit the old factor: a pivot that is zero or not finite, or an update that falls outside the
 * stored structure (a fill entry that was exactly zero when the factor was made and is not now).  On
 * -1 the factor is unusable and the caller must call splu_factor_ord again.  The fixed pivot order
 * can be less stable than a fresh one, so the caller is expected to check the residual. */
int splu_refactor(SpluFact *F, const int *Ap, const int *Ai, const double *Ax);

/* Factor a sparse non-symmetric A with row pivoting and column ordering.
 * Returns NULL when singular or on allocation failure. */
SpluFact *splu_factor(int n, const int *Ap, const int *Ai, const double *Ax);
SpluFact *splu_factor_ord(int n, const int *Ap, const int *Ai, const double *Ax, const int *qperm);
SpluFact *splu_factor_keep(int n, const int *Ap, const int *Ai, const double *Ax, const int *qperm);
int *sym_amd_order(int n, const int *Ap, const int *Ai);
int *sym_rcm_order(int n, const int *Ap, const int *Ai);
/* solves A x = rhs in place (rhs overwritten with x). 0 ok, -1 singular. */
int splu_solve(const SpluFact *F, double *rhs);
/* Release a sparse LU factor. NULL-safe, also safe on half-built structs. */
void splu_free(SpluFact *F);


/* ---- sparse LDL'  K = L D L'  (K symmetric) ----
 * Same input shape as spchol_factor (CSC of the LOWER triangle; entries
 * strictly above the diagonal are ignored, so a full symmetric CSC is
 * fine).  D is block diagonal: mixed-sign 1x1 entries plus 2x2 blocks that
 * absorb a (numerically) zero diagonal --
 * the case the conic/SDP KKT presents on its equality rows.  The
 * 2x2 pivots are chosen STATICALLY (greedy matching on off-diagonal nonzeros,
 * then a permutation making every pair adjacent): no dynamic pivoting.
 * L has an EXPLICIT unit diagonal.  Returns NULL when a block does not factor.
 * The factorization is of P K P' with P = L->perm (position -> original). */
typedef struct {
    int n;
    int *Lp, *Li; double *Lx;   /* L in CSC, explicit unit diagonal */
    double *D;                  /* diagonal of D (1x1) */
    int *piv2;                  /* piv2[k]=1 if a 2x2 block starts at k (partner k+1) */
    double *Doff;               /* off-diagonal b of the 2x2 block starting at k */
    int *perm;                  /* position -> original: L,D are of P K P' */
} SpLdl;

/* Factor symmetric K into sparse LDL' with static 1x1/2x2 pivots.
 * Returns NULL when a pivot block does not factor or on alloc failure. */
SpLdl *spldl_factor(int n, const int *Kp, const int *Ki, const double *Kx);
/* solve K u = rhs in place. 0 ok, -1 singular. */
int spldl_solve(const SpLdl *L, double *rhs);
/* Release a sparse LDL' factor. NULL-safe. */
void spldl_free(SpLdl *L);

/* Reusable sparse LDL for a quasi-definite symmetric matrix. Input is the
 * UPPER triangle, CSC, unique positions including every diagonal. Analyze
 * copies the pattern; sign[j] is +1 or -1 for diagonal regularization.
 * Numerical factorization equilibrates and shifts in scaled coordinates.
 * The pattern is fixed until free; factor must succeed before solve. */
typedef struct SpQd SpQd;
SpQd *spqd_analyze(int n, const int *Ap, const int *Ai, const int *sign);
/* Large sparse QP variant with quotient-graph ordering and vectorizable updates. */
SpQd *spqd_analyze_large(int n, const int *Ap, const int *Ai, const int *sign);
/* Quotient ordering with distinct neighbor counts on small fronts. */
SpQd *spqd_analyze_distinct(int n, const int *Ap, const int *Ai, const int *sign);
SpQd *spqd_analyze_amd(int n, const int *Ap, const int *Ai, const int *sign);
/* Supernodal variant: same factorization, dense panels, much faster on large fronts. */
SpQd *spqd_analyze_super(int n, const int *Ap, const int *Ai, const int *sign);
/* Preserve trailing border columns while ordering the sparse core. */
SpQd *spqd_analyze_tail(int n, int tail, const int *Ap, const int *Ai, const int *sign);
int spqd_factor(SpQd *F, const double *Ax, double regularization);
/* Numeric refactorization of an already regularized SPD matrix. */
int spqd_factor_unscaled(SpQd *F, const double *Ax);
int spqd_solve(SpQd *F, double *rhs);
void spqd_free(SpQd *F);


/* ---- dense LDL^T with Bunch-Kaufman pivoting (1x1 and 2x2 blocks) ----
 * For a symmetric INDEFINITE matrix with zero-diagonal rows (the conic KKT
 * Esoc block), where a 1x1 LDL cannot pivot.  A is n x n row-major and is
 * overwritten by the factors; perm[k] is the symmetric permutation applied
 * (P A P' = L D L').  D is stored in the factor's diagonal / 2x2 blocks, with
 * piv2[k]=1 marking the first column of a 2x2 block (its partner is k+1).
 * Returns 0 on success, -1 if the matrix is numerically singular. */
typedef struct {
    int n;
    int *perm;      /* symmetric permutation: position k held original perm[k] */
    int *piv2;      /* piv2[k]=1 if a 2x2 block starts at k (partner k+1) */
    double *LU;     /* n x n row-major: L below the diagonal, D (1x1/2x2) at it */
} SpBK;

/* Factor a dense symmetric indefinite matrix with Bunch-Kaufman pivoting.
 * Copies A, applies a symmetric permutation, stores L/D in LU. NULL on failure. */
SpBK *dmat_ldl_bk(int n, const double *A);
/* Solve through a Bunch-Kaufman factor, applying and undoing the permutation.
 * Operates in place on rhs. 0 ok, -1 on NULL input or singular block. */
int dmat_ldl_bk_solve(const SpBK *F, double *rhs);
/* Release a Bunch-Kaufman factor. NULL-safe. */
void dmat_ldl_bk_free(SpBK *F);

#endif /* LINALG_H */
