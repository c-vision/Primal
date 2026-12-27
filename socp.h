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

/* socp.h - primal-dual interior point for conic problems
 *   min  c'x   s.t.  E x = d,  G_k x + h_k in K_k  (K_k = R_+ or SOC)
 * Cone representation: cones[k] lists member variable indices for SOC cones
 * (dim = nmem, first member is t). R_+ cones are dim-1 cones given by the
 * single row of G (G row selects the affine expression; h its constant).
 * G is stacked (sum of cone dims) x n row-major; h stacked.
 * Duals: y (p), lambda (sum dims, in K*). Stationarity c + E'y - G'lam = 0.
 * statuses: 0 optimal, 1 no convergence, 2 memory, 3 singular */
#ifndef SOCP_H
#define SOCP_H

typedef struct {
    int type;   /* 0 = R_+ (dim from G rows), 1 = QUAD (socp), 2 = RQUAD */
    int nmem;   /* cone dimension */
    int *mem;   /* SOC: member variable indices (mem[0] = t) */
} SocpCone;

/* Internal row-compressed input. Columns within each row are strictly
 * increasing; the solver borrows these buffers for the duration of the call. */
typedef struct {
    int rows, cols;
    int *ptr, *idx;
    double *val;
} SocpCsr;

/* Shared by the dense and sparse attempts of a bounded rescue solve. */
typedef struct {
    double deadline;           /* Absolute clock() ticks, negative if unset. */
    int remaining;
} SocpBudget;

int socp_solve_sparse_csr(int n, int p, const SocpCsr *E,
               const double *d, const double *c, int ncones,
               const SocpCone *cones, const SocpCsr *G, const double *h,
               double tol_gap, double tol_feas, int max_iter,
               double *x, double *y, double *lambda, int allow_qd);
int socp_solve_sparse_csr_budget(int n, int p, const SocpCsr *E,
               const double *d, const double *c, int ncones,
               const SocpCone *cones, const SocpCsr *G, const double *h,
               double tol_gap, double tol_feas, int max_iter,
               double *x, double *y, double *lambda, int allow_qd, SocpBudget *budget);

/* Internal fixed-axis rotated epigraph reduction. Returns 1 with a checked
 * primal-dual point, or 0 without changing the output buffers. */
int socp_reduce_epigraphs(int n, int p, const SocpCsr *E, const double *d, const double *c,
                          int ncones, const SocpCone *cones, const SocpCsr *G, const double *h,
                          double tol_gap, double tol_feas, int max_iter,
                          double *x, double *y, double *lambda, SocpBudget *budget);

/* Internal path-following barrier for homogeneous models made of reflected
 * pairs of three-dimensional Lorentz cones (private columns, one cost column).
 * Returns OPT_OK with a point whose original residuals pass, OPT_SINGULAR
 * without touching the outputs when the structure is absent or the path
 * fails. */
int socp_solve_paired_csr(const SocpCsr *E, const double *d, const double *c, int nc,
                          const SocpCone *cones, const SocpCsr *G, const double *h,
                          double tg, double tf, int maxit, double *x, double *y, double *lm,
                          SocpBudget *budget);

/* Validate a lifted point in the unreduced sparse conic model. */
int socp_check_csr(const SocpCsr *E, const double *d, const double *c,
                   int nc, const SocpCone *cones, const SocpCsr *G, const double *h,
                   const double *x, const double *y, const double *lm,
                   double gap_tol, double feas_tol);

/* Internal cone ratio test, shared by both engines; exposed for exact
 * geometric regression tests. type 0 = R+, type 1 = SOC. */
double socp_step_len(const double *v, const double *dv, int type, int k);
/* Internal Mehrotra shift in dual NT coordinates; -1 means unavailable. */
int socp_nt_corrector(int type, int k, const double *w, const double *s,
                      const double *lambda, const double *ds_aff,
                      const double *dlambda_aff, double *shift);

int socp_solve(int n, int p,
               const double *E, const double *d, const double *c,
               int ncones, const SocpCone *cones,
               const double *G, const double *h,
               double tol_gap, double tol_feas, int max_iter,
               double *x /*n*/, double *y /*p*/, double *lam /*K*/);
int socp_solve_budget(int n, int p,
               const double *E, const double *d, const double *c,
               int ncones, const SocpCone *cones,
               const double *G, const double *h,
               double tol_gap, double tol_feas, int max_iter,
               double *x /*n*/, double *y /*p*/, double *lam /*K*/, SocpBudget *budget);

/* Same problem and SAME augmented KKT system as socp_solve, but M is assembled
 * sparsely and factored with the sparse LU (splu_factor) instead of a dense
 * N x N LU, so the O(N^3) factorization becomes O(fill). Results are identical
 * to socp_solve. Use for large sparse conic problems. */
int socp_solve_sparse(int n, int p,
                      const double *E, const double *d, const double *c,
                      int ncones, const SocpCone *cones,
                      const double *G, const double *h,
                      double tol_gap, double tol_feas, int max_iter,
                      double *x /*n*/, double *y /*p*/, double *lam /*K*/);
/* Same, with the production NT/LU engines only: the opt-in GMB_SOCP_LDL
 * backend is not used even when the variable is set.  For rescue solves,
 * which must not depend on an experimental engine. */
int socp_solve_sparse_production(int n, int p,
                      const double *E, const double *d, const double *c,
                      int ncones, const SocpCone *cones,
                      const double *G, const double *h,
                      double tol_gap, double tol_feas, int max_iter,
                      double *x /*n*/, double *y /*p*/, double *lam /*K*/);

/* Internal symmetric NT linear system, independent of IPM iteration policy.
 * [0 E' -G'; E 0 0; -G 0 -Q]. Q is block diagonal; each cone block starts
 * at offset*stride in blocks and is nmem x nmem row-major. R+ blocks use
 * only their diagonal. Pattern/ordering/workspace are retained by the handle.
 * Solve refines against the original unregularized matrix and rejects a
 * direction whose relative RHS residual exceeds 1e-8, leaving rhs untouched. */
typedef struct SocpKkt SocpKkt;
SocpKkt *socp_kkt_create(int n, int p, const double *E, int ncones,
                        const SocpCone *cones, const double *G);
int socp_kkt_update(SocpKkt *F, const double *blocks, int stride);
int socp_kkt_solve(SocpKkt *F, double *rhs);
void socp_kkt_free(SocpKkt *F);

#endif /* SOCP_H */
