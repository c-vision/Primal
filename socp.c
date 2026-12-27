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

#include <time.h>
#include <stdio.h>
/* socp.c - primal-dual interior point solver for conic problems
 *
 * Problem:  min c'x  s.t.  E x = d,  s_k = G_k x + h_k in K_k.
 * KKT:  r_d = c + E'y - G'lam = 0,  r_p = Ex - d = 0,  r_g = Gx + h - s = 0,
 *       s in K, lam in K*, complementarity per cone.
 *
 * SOC complementarity uses the arrow matrix A(v) = [[v0, vbar'],
 * [vbar, v0 I]]:  A(s) lam = 0.  Linearized:  A(s) dlam + A(lam) ds = -r_c.
 * For R_+ (dim-1) cones this reduces to the elementwise rule.
 *
 * Newton system in (dx, dy, dlam), with ds = -r_g - G dx eliminated:
 *   -A(lam) G dx + A(s) dlam = -r_c + A(lam) r_g     (K rows)
 *    E dx                    = -r_p                  (p rows)
 *    E dy - G' dlam          = -r_d                  (n rows)
 * Dense LU each iteration; Mehrotra predictor-corrector; fraction-to-
 * boundary via the spectral roots of the cone membership quadratic.
 */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdint.h>
#include <limits.h>
#include "socp.h"
#include "linalg.h"

/* per-iteration callback hook (implemented in primal.c) */
extern int primal_cb_iter_on;
void primal_cb_iter(int code);


enum { OPT_OK = 0, OPT_MAXITER, OPT_MEMORY, OPT_SINGULAR };

/* max step t in [0,1] keeping v + t*dv inside its cone.  type 0 is R_+ (the
 * elementwise ratio test, one coordinate at a time); type 1 is SOC, where the
 * boundary equation ||v + t dv||^2 - (v0 + t dv0)^2 = 0 is a quadratic in t --
 * the same A t^2 + B t + C that sdp.c's soc_step solves.  A discriminant below
 * zero, or a first crossing that is not positive, means the direction does not
 * meet the boundary inside the unit step, which is t = 1. */
double socp_step_len(const double *v, const double *dv, int type, int k) {
    if (type == 0) {
        double a = 1.0;
        for (int i = 0; i < k; i++)
            if (dv[i] < 0.0) { double t = -v[i] / dv[i]; if (t < a) a = t; }
        /* A coordinate already below zero (rounding, once mu has collapsed to
         * ~1e-19) makes -v/dv NEGATIVE: the caller would step BACKWARD, out of
         * the cone.  Measured on T286's 60 coupled cones without FMA
         * (-ffp-contract=off, i.e. gcc on plain x86-64): steps of -2, -32.6,
         * -538, and the legacy route diverged to feas_p=3.5e+260.  No step is
         * the only admissible answer there. */
        return a > 0.0 ? a : 0.0;
    }
    double n2 = 0.0, nd2 = 0.0, cross = 0.0;
    for (int i = 1; i < k; i++) {
        n2 += v[i] * v[i]; nd2 += dv[i] * dv[i]; cross += v[i] * dv[i];
    }
    double A = nd2 - dv[0] * dv[0];
    double B = 2.0 * (cross - v[0] * dv[0]);
    double C = n2 - v[0] * v[0];   /* < 0 strictly inside */
    if (fabs(A) < 1e-300) {
        /* B*a+C <= 0 has an UPPER bound only when B is positive.
         * For B <= 0 an interior point moves farther into the cone. */
        if (C > 0.0 || v[0] < 0.0) return 0.0;
        if (B > 1e-300) {
            double t = -C / B; if (t < 0.0) t = 0.0; return t < 1.0 ? t : 1.0;
        }
        return 1.0;
    }
    double disc = B * B - 4.0 * A * C;
    if (disc < 0.0) return 1.0;
    double sq = sqrt(disc);
    /* For a positive B the subtraction can round to zero even when the
     * first crossing is positive. Use the equivalent rationalized root. */
    double r2 = B > 0.0 ? -2.0 * C / (B + sq) : (sq - B) / (2.0 * A);
    /* C < 0 (strictly inside).  A > 0: the roots have opposite sign, so the
     * first crossing is r2.  A < 0: dividing by the negative leading coefficient
     * reverses the order of the two roots, and r2 is the crossing again.  The
     * two cases therefore read the same way: take r2 when it is ahead of us. */
    double t = (r2 > 0.0) ? r2 : 1.0;
    return t < 1.0 ? t : 1.0;
}

/* Jordan product A(v) w for one cone block, with the arrow matrix never
 * materialised: (v0 w0 + <vbar,wbar>, v0 wbar + w0 vbar).  This is the left side
 * of the linearised cone equation A(s) dlam + A(lam) ds = -r_c; the NT block
 * below spells the same map nt_amul because it also needs A(v) as a matrix. */
static void arrow_mul(const double *v, const double *w, int k, double *out) {
    double t = v[0] * w[0];
    for (int i = 1; i < k; i++) t += v[i] * w[i];
    out[0] = t;
    for (int i = 1; i < k; i++) out[i] = v[i] * w[0] + v[0] * w[i];
}

/* |v|_inf -- the normaliser every residual is judged against.  0 for an empty
 * vector (a block of size 0 has no residual, which is not the same as an
 * unknown one). */
static double maxabs(const double *v, int n) {
    double a = 0.0;
    for (int i = 0; i < n; i++) { double b = fabs(v[i]); if (b > a) a = b; }
    return a;
}

/**
 * Solves a conic problem using dense Mehrotra IPM.
 *
 * @param n       [in]  Number of variables.
 * @param p       [in]  Number of equality constraints.
 * @param E       [in]  Equality constraint matrix (p x n, row-major).
 * @param d       [in]  RHS for equality constraints (size p).
 * @param c       [in]  Linear objective coefficients (size n).
 * @param ncones  [in]  Number of cones.
 * @param cones   [in]  Array of cone descriptions (type, nmem, mem[]).
 * @param G       [in]  Cone constraint matrix (K x n, row-major, K = sum nmem).
 * @param h       [in]  RHS for cone constraints (size K).
 * @param tol_gap [in]  Relative gap tolerance.
 * @param tol_feas [in] Feasibility tolerance (primal/dual).
 * @param max_iter [in] Maximum iterations.
 * @param x       [out] Primal solution (size n). Must not be NULL.
 * @param y       [out] Dual for equalities (size p). Must not be NULL.
 * @param lam     [out] Dual for cones (size K). Must not be NULL.
 *
 * @return OPT_OK (0), OPT_MAXITER (1), OPT_MEMORY (2), OPT_SINGULAR (3).
 *
 * @note Solves: min c'x  s.t.  E x = d,  G x + h in K.
 *
 *       KKT system:
 *         r_d = c + E'y - G'lam = 0
 *         r_p = E x - d = 0
 *         r_g = G x + h - s = 0
 *         s in K, lam in K*, complementarity per cone.
 *
 *       Dense LU each iteration with Mehrotra predictor-corrector.
 *       Automatically drops unused variables and redundant equality rows.
 *       Fraction-to-boundary step lengths via spectral roots.
 *
 *       Returns best feasible point on divergence (gap degrades after 20 iters).
 *
 * @example
 * // 1 var, 1 eq, 1 SOC cone: min x0 s.t. x0 = 1, x0 >= 0
 * double E[] = {1}, d[] = {1}, c[] = {1};
 * SocpCone cone = {1, 1, {0}}; // SOC of dim 1 (non-negative)
 * double G[] = {1}, h[] = {0};
 * double x[1], y[1], lam[1];
 * int rc = socp_solve(1, 1, E, d, c, 1, &cone, G, h, 1e-8, 1e-8, 100, x, y, lam);
 */
int socp_solve(int n, int p,
               const double *E, const double *d, const double *c,
               int ncones, const SocpCone *cones,
               const double *G, const double *h,
               double tol_gap, double tol_feas, int max_iter,
               double *x, double *y, double *lam)
{
    return socp_solve_budget(n,p,E,d,c,ncones,cones,G,h,tol_gap,tol_feas,
                             max_iter,x,y,lam,NULL);
}

static int socp_take_iteration(SocpBudget *budget)
{
    if (!budget) return 1;
    if (budget->remaining <= 0 ||
        (budget->deadline >= 0.0 && (double)clock() >= budget->deadline)) return 0;
    budget->remaining--;
    return 1;
}

int socp_solve_budget(int n, int p,
               const double *E, const double *d, const double *c,
               int ncones, const SocpCone *cones,
               const double *G, const double *h,
               double tol_gap, double tol_feas, int max_iter,
               double *x, double *y, double *lam, SocpBudget *budget)
{
    if (n < 0 || p < 0 || ncones < 0) return OPT_MAXITER;
    int K = 0;
    for (int k = 0; k < ncones; k++) K += cones[k].nmem;
    int N = n + p + K;
    if (N == 0) return OPT_OK;

    /* Columns of E/G that are identically zero (a variable that appears in no
     * constraint and in no cone) make the KKT structurally SINGULAR: the LU
     * returns no factor, the diagonal regularisation opens it but the variable's
     * own unknown then divides by ~0 and the Newton step explodes, so the IPM
     * diverges (measured: an unused free variable, rc=1007; and the redundant
     * equality block of T222).  If the variable's cost is zero it is irrelevant
     * -- E, G and the cones carry every use -- so drop its column, solve the
     * reduced problem and recover x_j = 0.  A variable with c_j != 0 and no
     * constraint is unbounded and is left in so the caller still sees it. */
    {
        char *used = (char *)calloc((size_t)(n > 0 ? n : 1), 1);
        int *keep = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
        int drop = 0;
        if (used && keep) {
            for (int i = 0; i < p; i++)
                for (int j = 0; j < n; j++) if (E[(size_t)i * n + j] != 0.0) used[j] = 1;
            for (int k = 0; k < K; k++)
                for (int j = 0; j < n; j++) if (G[(size_t)k * n + j] != 0.0) used[j] = 1;
            for (int k = 0; k < ncones; k++)
                for (int i = 0; cones[k].mem && i < cones[k].nmem; i++)
                    if (cones[k].mem[i] >= 0 && cones[k].mem[i] < n) used[cones[k].mem[i]] = 1;
            for (int j = 0; j < n; j++) if (used[j] || (c && c[j] != 0.0)) used[j] = 1;
            for (int j = 0; j < n; j++) if (!used[j]) drop = 1;
        }
        if (drop) {
            int nk = 0;
            for (int j = 0; j < n; j++) keep[j] = used[j] ? nk++ : -1;
            double *E2 = (double *)calloc((size_t)(p > 0 ? p : 1) * (size_t)(nk > 0 ? nk : 1), sizeof(double));
            double *G2 = (double *)calloc((size_t)(K > 0 ? K : 1) * (size_t)(nk > 0 ? nk : 1), sizeof(double));
            double *c2 = (double *)malloc((size_t)(nk > 0 ? nk : 1) * sizeof(double));
            double *x2 = (double *)calloc((size_t)(nk > 0 ? nk : 1), sizeof(double));
            SocpCone *cn = (SocpCone *)malloc((size_t)(ncones > 0 ? ncones : 1) * sizeof(SocpCone));
            int **cnm = (int **)calloc((size_t)(ncones > 0 ? ncones : 1), sizeof(int *));
            int okc = E2 && G2 && c2 && x2 && cn && cnm;
            for (int k = 0; okc && k < ncones; k++) {
                cn[k] = cones[k];
                if (!cones[k].mem) continue;  /* positional slack rows */
                cnm[k] = (int *)malloc((size_t)(cones[k].nmem > 0 ? cones[k].nmem : 1) * sizeof(int));
                if (!cnm[k]) { okc = 0; break; }
                for (int i = 0; i < cones[k].nmem; i++) cnm[k][i] = keep[cones[k].mem[i]];
                cn[k].mem = cnm[k];
            }
            if (okc) {
                for (int i = 0; i < p; i++)
                    for (int j = 0; j < n; j++) if (keep[j] >= 0) E2[(size_t)i * nk + keep[j]] = E[(size_t)i * n + j];
                for (int k = 0; k < K; k++)
                    for (int j = 0; j < n; j++) if (keep[j] >= 0) G2[(size_t)k * nk + keep[j]] = G[(size_t)k * n + j];
                for (int j = 0; j < n; j++) if (keep[j] >= 0) c2[keep[j]] = c[j];
                int st = socp_solve_budget(nk, p, E2, d, c2, ncones, cn, G2, h,
                                    tol_gap, tol_feas, max_iter, x2, y, lam, budget);
                for (int j = 0; j < n; j++) x[j] = (keep[j] >= 0) ? x2[keep[j]] : 0.0;
                for (int k = 0; k < ncones; k++) free(cnm[k]);
                free(cn); free(cnm); free(E2); free(G2); free(c2); free(x2);
                free(used); free(keep);
                return st;
            }
            if (cnm) for (int k = 0; k < ncones; k++) free(cnm[k]);
            free(cn); free(cnm); free(E2); free(G2); free(c2); free(x2);
        }
        free(used); free(keep);
    }

    /* Redundant EQUALITY rows (a rank-deficient E) leave a null space in the
     * dual block and hit the SAME failure: the LU has no factor, the diagonal
     * regularisation opens it but the dual of a dependent row is then its own
     * residual over ~0, so the step explodes.  Drop the rows that are linear
     * combinations of the others -- their dual is zero -- with a conservative
     * relative tolerance so an independent row is never dropped.  Modified
     * Gram-Schmidt on the rows of E (p is small on the conic path). */
    if (p > 0) {
        double *Qb = (double *)calloc((size_t)p * (size_t)n, sizeof(double));
        double *tmp = (double *)malloc((size_t)n * sizeof(double));
        char *rowkeep = (char *)calloc((size_t)p, 1);
        int rank = 0, drop = 0;
        if (Qb && tmp && rowkeep) {
            for (int i = 0; i < p; i++) {
                memcpy(tmp, E + (size_t)i * n, (size_t)n * sizeof(double));
                for (int r2 = 0; r2 < rank; r2++) {
                    double pr = 0.0;
                    for (int j = 0; j < n; j++) pr += tmp[j] * Qb[(size_t)r2 * n + j];
                    if (pr != 0.0)
                        for (int j = 0; j < n; j++) tmp[j] -= pr * Qb[(size_t)r2 * n + j];
                }
                double nn = 0.0, oo = 0.0;
                for (int j = 0; j < n; j++) { nn += tmp[j] * tmp[j]; oo += E[(size_t)i * n + j] * E[(size_t)i * n + j]; }
                nn = sqrt(nn); oo = sqrt(oo);
                if (oo == 0.0 && d[i] == 0.0 && maxabs(E + (size_t)i * n, n) == 0.0) {
                    drop = 1;
                    continue;
                }
                if (oo == 0.0 || nn > 1e-10 * oo) {
                    if (nn > 0.0) { for (int j = 0; j < n; j++) Qb[(size_t)rank * n + j] = tmp[j] / nn; rank++; }
                    rowkeep[i] = 1;
                } else drop = 1;
            }
        }
        if (drop) {
            int pk = 0;
            int *rmap = (int *)malloc((size_t)p * sizeof(int));
            if (rmap)
                for (int i = 0; i < p; i++) rmap[i] = rowkeep[i] ? pk++ : -1;
            /* An inconsistent zero row must survive. It uses a slot even
             * though it contributes nothing to the matrix rank. */
            double *E3 = (double *)calloc((size_t)(pk > 0 ? pk : 1) * (size_t)(n > 0 ? n : 1), sizeof(double));
            double *d3 = (double *)calloc((size_t)(pk > 0 ? pk : 1), sizeof(double));
            double *y2 = (double *)calloc((size_t)(pk > 0 ? pk : 1), sizeof(double));
            if (rmap && E3 && d3 && y2) {
                for (int i = 0; i < p; i++) if (rowkeep[i]) {
                    memcpy(E3 + (size_t)rmap[i] * n, E + (size_t)i * n, (size_t)n * sizeof(double));
                    d3[rmap[i]] = d[i];
                }
                int st = socp_solve_budget(n, pk, E3, d3, c, ncones, cones, G, h,
                                    tol_gap, tol_feas, max_iter, x, y2, lam, budget);
                for (int i = 0; i < p; i++) y[i] = rowkeep[i] ? y2[rmap[i]] : 0.0;
                free(rmap); free(E3); free(d3); free(y2);
                free(Qb); free(tmp); free(rowkeep);
                return st;
            }
            free(rmap); free(E3); free(d3); free(y2);
        }
        free(Qb); free(tmp); free(rowkeep);
    }

    int *off = (int *)malloc((size_t)(ncones > 0 ? ncones : 1) * sizeof(int));
    int *typ = (int *)malloc((size_t)(ncones > 0 ? ncones : 1) * sizeof(int));
    double *xs = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    double *ys = (double *)calloc((size_t)(p > 0 ? p : 1), sizeof(double));
    double *s  = (double *)malloc((size_t)(K > 0 ? K : 1) * sizeof(double));
    double *lm = (double *)malloc((size_t)(K > 0 ? K : 1) * sizeof(double));
    double *rd = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    double *rp = (double *)malloc((size_t)(p > 0 ? p : 1) * sizeof(double));
    double *rg = (double *)malloc((size_t)(K > 0 ? K : 1) * sizeof(double));
    double *rc = (double *)malloc((size_t)(K > 0 ? K : 1) * sizeof(double));
    double *Asc = (double *)malloc((size_t)(K > 0 ? K : 1) * sizeof(double)); /* A(s)lam */
    double *Alr = (double *)malloc((size_t)(K > 0 ? K : 1) * sizeof(double)); /* A(lam)rg */
    double *M  = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
    double *rhs = (double *)malloc((size_t)N * sizeof(double));
    double *dx = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    double *dy = (double *)malloc((size_t)(p > 0 ? p : 1) * sizeof(double));
    double *ds = (double *)malloc((size_t)(K > 0 ? K : 1) * sizeof(double));
    double *dlm = (double *)malloc((size_t)(K > 0 ? K : 1) * sizeof(double));
    double *dx_aff = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    double *dy_aff = (double *)malloc((size_t)(p > 0 ? p : 1) * sizeof(double));
    double *ds_aff = (double *)malloc((size_t)(K > 0 ? K : 1) * sizeof(double));
    double *dlm_aff = (double *)malloc((size_t)(K > 0 ? K : 1) * sizeof(double));
    if (!off || !typ || !xs || !ys || !s || !lm || !rd || !rp || !rg || !rc ||
        !Asc || !Alr || !M || !rhs || !dx || !dy || !ds || !dlm ||
        !dx_aff || !dy_aff || !ds_aff || !dlm_aff) {
        free(off); free(typ); free(xs); free(ys); free(s); free(lm); free(rd);
        free(rp); free(rg); free(rc); free(Asc); free(Alr); free(M); free(rhs);
        free(dx); free(dy); free(ds); free(dlm); free(dx_aff); free(dy_aff); free(ds_aff); free(dlm_aff);
        return OPT_MEMORY;
    }

    /* per-cone offsets and types */
    {
        int o = 0;
        for (int k = 0; k < ncones; k++) { off[k] = o; typ[k] = cones[k].type; o += cones[k].nmem; }
    }

    /* strictly feasible cone start: R_+ -> all 1, SOC/arrow -> [1,0,...] */
    {
        int o = 0;
        for (int k = 0; k < ncones; k++) {
            if (cones[k].type == 0) {
                for (int i = 0; i < cones[k].nmem; i++) { s[o + i] = 1.0; lm[o + i] = 1.0; }
            } else {
                s[o] = 1.0; lm[o] = 1.0;
                for (int i = 1; i < cones[k].nmem; i++) { s[o + i] = 0.0; lm[o + i] = 0.0; }
            }
            o += cones[k].nmem;
        }
    }

    double dnorm = 1.0, hnorm = 1.0, cnorm = 1.0;
    for (int i = 0; i < p; i++) { double a = fabs(d[i]); if (a > dnorm) dnorm = a; }
    for (int k = 0; k < K; k++) { double a = fabs(h[k]); if (a > hnorm) hnorm = a; }
    for (int j = 0; j < n; j++) { double a = fabs(c[j]); if (a > cnorm) cnorm = a; }

    int status = OPT_MAXITER;
    int no_progress = 0;
    /* Best gap iterate (stack, no heap allocation: adding a malloc here
     * perturbed the arithmetic and changed the verdict of T82/T101 C).
     * The IPM on an accumulated-cut LP (ill-conditioned) can converge in mu
     * and then DIVERGE in gap; keep the point with the smallest gap and, when
     * the gap climbs back by many orders, return that one. */
    double bx[(n > 0) ? n : 1], by[(p > 0) ? p : 1];
    double bs[(K > 0) ? K : 1], blm[(K > 0) ? K : 1];
    int have_bp = 0; double best_gap = HUGE_VAL;

    for (int it = 0; it < max_iter; it++) {
        if (!socp_take_iteration(budget)) break;
        if (primal_cb_iter_on) primal_cb_iter(34);
        /* residuals */
        for (int i = 0; i < p; i++) {
            double t = -d[i];
            for (int j = 0; j < n; j++) t += E[i * n + j] * xs[j];
            rp[i] = t;
        }
        for (int k = 0; k < K; k++) {
            double t = h[k];
            for (int j = 0; j < n; j++) t += G[k * n + j] * xs[j];
            rg[k] = t - s[k];
        }
        for (int j = 0; j < n; j++) {
            double t = c[j];
            for (int i = 0; i < p; i++) t += E[i * n + j] * ys[i];
            for (int k = 0; k < K; k++) t -= G[k * n + j] * lm[k];
            rd[j] = t;
        }
        double mu = 0.0;
        for (int k = 0; k < K; k++) mu += s[k] * lm[k];
        mu /= (double)(K > 0 ? K : 1);

        /* A(s)lam per cone into Asc */
        {
            int o = 0;
            for (int k = 0; k < ncones; k++) {
                if (cones[k].type == 0)
                    for (int i = 0; i < cones[k].nmem; i++) Asc[o + i] = s[o + i] * lm[o + i];
                else arrow_mul(&s[o], &lm[o], cones[k].nmem, &Asc[o]);
                o += cones[k].nmem;
            }
        }

        double pobj = 0.0;
        for (int j = 0; j < n; j++) pobj += c[j] * xs[j];
        double dobj = 0.0;
        for (int i = 0; i < p; i++) dobj -= d[i] * ys[i];
        for (int k = 0; k < K; k++) dobj -= h[k] * lm[k];

        double feas_p = maxabs(rp, p) / dnorm;
        if (K) { double a = maxabs(rg, K) / hnorm; if (a > feas_p) feas_p = a; }
        double feas_d = maxabs(rd, n) / cnorm;
        double gap = fabs(pobj - dobj) / (1.0 + fabs(pobj));

        if (getenv("GMB_DBG") && (it % 10 == 0 || feas_p <= tol_feas))
            fprintf(stderr, "socp it=%d feas_p=%.3g feas_d=%.3g gap=%.3g mu=%.3g\n",
                    it, feas_p, feas_d, gap, mu);

        if (feas_p <= tol_feas && feas_d <= tol_feas && gap <= tol_gap) {
            status = OPT_OK;
            break;
        }
        /* Keep only a FEASIBLE point: an infeasible LP naturally has a large gap
         * and must not be "repaired" into an answer (T101 C, T82). */
        if (feas_p <= tol_feas && feas_d <= tol_feas &&
            (!have_bp || gap < best_gap)) {
            have_bp = 1; best_gap = gap;
            memcpy(bx, xs, (size_t)n * sizeof(double));
            memcpy(by, ys, (size_t)p * sizeof(double));
            memcpy(bs, s, (size_t)K * sizeof(double));
            memcpy(blm, lm, (size_t)K * sizeof(double));
        } else if (it > 20 && have_bp && best_gap < 1e-6 && gap > 1e-2) {
            memcpy(xs, bx, (size_t)n * sizeof(double));
            memcpy(ys, by, (size_t)p * sizeof(double));
            memcpy(s, bs, (size_t)K * sizeof(double));
            memcpy(lm, blm, (size_t)K * sizeof(double));
            if (getenv("GMB_DBG")) fprintf(stderr,
                "  [socp diverge] it=%d gap=%.3g best_gap=%.3g\n", it, gap, best_gap);
            status = OPT_OK;
            break;
        }

        /* build KKT matrix M (N x N row-major) */
        memset(M, 0, (size_t)N * (size_t)N * sizeof(double));
        {
            int o = 0;
            for (int k = 0; k < ncones; k++) {
                int kk = cones[k].nmem;
                if (cones[k].type == 0) {
                    for (int i = 0; i < kk; i++) {
                        for (int j = 0; j < n; j++)
                            M[o * N + j] += lm[o] * G[o * n + j];  /* +A(lam)G row */
                        M[o * N + n + p + o] = s[o];
                        o++;
                    }
                } else {
                    for (int i = 0; i < kk; i++)
                        for (int i2 = 0; i2 < kk; i2++) {
                            double as_, al;
                            if (i == 0)      { as_ = s[o + i2]; al = lm[o + i2]; }
                            else if (i2 == 0){ as_ = s[o + i];  al = lm[o + i];  }
                            else { as_ = (i == i2) ? s[o] : 0.0;
                                   al  = (i == i2) ? lm[o] : 0.0; }
                            if (as_ != 0.0) M[(o + i) * N + n + p + o + i2] += as_;
                            if (al != 0.0)
                                for (int j = 0; j < n; j++)
                                    M[(o + i) * N + j] += al * G[(o + i2) * n + j];
                        }
                    o += kk;
                }
            }
        }
        for (int i = 0; i < p; i++)
            for (int j = 0; j < n; j++) M[(K + i) * N + j] = E[i * n + j];
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < p; i++) M[(K + p + j) * N + n + i] = E[i * n + j];
            for (int k = 0; k < K; k++) M[(K + p + j) * N + n + p + k] = -G[k * n + j];
        }
        LuFact *f = dmat_lu_factor(M, N);
        double reg_used = 0.0;
        if (!f) {
            /* adaptive regularization for degenerate KKT systems (e.g. >= 2
             * free variables tied by one equality row): try increasing
             * diagonal shifts before giving up */
            static const double regs[] = { 1e-10, 1e-8, 1e-7, 1e-6, 1e-5 };
            for (size_t ri = 0; ri < sizeof regs / sizeof regs[0] && !f; ri++) {
                for (int i = 0; i < N; i++) M[i * N + i] += regs[ri] - reg_used;
                reg_used = regs[ri];
                f = dmat_lu_factor(M, N);
            }
            if (!f) {
                /* restore for the next iteration attempt */
                for (int i = 0; i < N; i++) M[i * N + i] -= reg_used;
            }
        }
        if (!f) { status = OPT_SINGULAR; break; }

        /* A(lam) * rg per cone */
        {
            int o = 0;
            for (int k = 0; k < ncones; k++) {
                if (cones[k].type == 0)
                    for (int i = 0; i < cones[k].nmem; i++) Alr[o + i] = lm[o + i] * rg[o + i];
                else arrow_mul(&lm[o], &rg[o], cones[k].nmem, &Alr[o]);
                o += cones[k].nmem;
            }
        }

        /* ---- affine predictor (sigma = 0): r_c = A(s)lam ---- */
        for (int k = 0; k < K; k++) rhs[k] = -Asc[k] - Alr[k];
        for (int i = 0; i < p; i++) rhs[K + i] = -rp[i];
        for (int j = 0; j < n; j++) rhs[K + p + j] = -rd[j];
        dmat_lu_solve(f, rhs);
        for (int j = 0; j < n; j++) dx_aff[j] = rhs[j];
        for (int i = 0; i < p; i++) dy_aff[i] = rhs[n + i];
        for (int k = 0; k < K; k++) dlm_aff[k] = rhs[n + p + k];
        {
            int o = 0;
            for (int k = 0; k < ncones; k++) {
                for (int i = 0; i < cones[k].nmem; i++) {
                    double t = rg[o + i];
                    for (int j = 0; j < n; j++) t += G[(o + i) * n + j] * dx_aff[j];
                    ds_aff[o + i] = t;
                }
                o += cones[k].nmem;
            }
        }

        /* affine step lengths + mu_aff */
        double ap = 1.0, ad = 1.0;
        {
            int o = 0;
            for (int k = 0; k < ncones; k++) {
                double a = socp_step_len(&s[o], &ds_aff[o], cones[k].type, cones[k].nmem);
                if (a < ap) ap = a;
                a = socp_step_len(&lm[o], &dlm_aff[o], cones[k].type, cones[k].nmem);
                if (a < ad) ad = a;
                o += cones[k].nmem;
            }
        }
        double mu_aff = 0.0;
        {
            int o = 0;
            for (int k = 0; k < ncones; k++) {
                for (int i = 0; i < cones[k].nmem; i++)
                    mu_aff += (s[o + i] + ap * ds_aff[o + i]) * (lm[o + i] + ad * dlm_aff[o + i]);
                o += cones[k].nmem;
            }
        }
        mu_aff /= (double)(K > 0 ? K : 1);
        double sigma = (mu > 0.0) ? (mu_aff / mu) : 0.0;
        sigma = sigma * sigma * sigma;
        if (!(sigma > 1e-8)) sigma = 1e-8;
        if (sigma > 1.0) sigma = 1.0;

        /* ---- corrector: r_c = A(s)lam - sigma*mu*e (e = 1 / e1 per cone) ---- */
        {
            /* rhs = -r_c - A(lam) rg,  r_c = A(s)lam - sigma*mu*e
             * (e = 1 for R_+, e1 for SOC) */
            int o = 0;
            for (int k = 0; k < ncones; k++) {
                if (cones[k].type == 0)
                    for (int i = 0; i < cones[k].nmem; i++)
                        rhs[o + i] = -Asc[o + i] + sigma * mu - Alr[o + i];
                else {
                    rhs[o] = -Asc[o] + sigma * mu - Alr[o];
                    for (int i = 1; i < cones[k].nmem; i++)
                        rhs[o + i] = -Asc[o + i] - Alr[o + i];
                }
                o += cones[k].nmem;
            }
        }
        for (int i = 0; i < p; i++) rhs[K + i] = -rp[i];
        for (int j = 0; j < n; j++) rhs[K + p + j] = -rd[j];
        dmat_lu_solve(f, rhs);
        dmat_lu_free(f);
        for (int j = 0; j < n; j++) dx[j] = rhs[j];
        for (int i = 0; i < p; i++) dy[i] = rhs[n + i];
        for (int k = 0; k < K; k++) dlm[k] = rhs[n + p + k];
        {
            int o = 0;
            for (int k = 0; k < ncones; k++) {
                for (int i = 0; i < cones[k].nmem; i++) {
                    double t = rg[o + i];
                    for (int j = 0; j < n; j++) t += G[(o + i) * n + j] * dx[j];
                    ds[o + i] = t;
                }
                o += cones[k].nmem;
            }
        }

        double apm = 1.0, adm = 1.0;
        {
            int o = 0;
            for (int k = 0; k < ncones; k++) {
                double a = socp_step_len(&s[o], &ds[o], cones[k].type, cones[k].nmem);
                if (a < apm) apm = a;
                a = socp_step_len(&lm[o], &dlm[o], cones[k].type, cones[k].nmem);
                if (a < adm) adm = a;
                o += cones[k].nmem;
            }
        }
        double tau = 1.0 - mu * 0.01;
        if (tau < 0.99) tau = 0.99;
        if (tau > 0.99995) tau = 0.99995;
        double apf = tau * apm, adf = tau * adm;
        if (apf > 1.0) apf = 1.0;
        if (adf > 1.0) adf = 1.0;
        if (apf < 0.1 * (tau * ap) || adf < 0.1 * (tau * ad)) {
            apf = tau * ap; if (apf > 1.0) apf = 1.0;
            adf = tau * ad; if (adf > 1.0) adf = 1.0;
            for (int j = 0; j < n; j++) dx[j] = dx_aff[j];
            for (int i = 0; i < p; i++) dy[i] = dy_aff[i];
            for (int k = 0; k < K; k++) { ds[k] = ds_aff[k]; dlm[k] = dlm_aff[k]; }
        }

        if (apf <= 1e-13 && adf <= 1e-13) {
            if (++no_progress > 5) break;
        } else no_progress = 0;

        for (int j = 0; j < n; j++) xs[j] += apf * dx[j];
        for (int i = 0; i < p; i++) ys[i] += adf * dy[i];
        for (int k = 0; k < K; k++) { s[k] += apf * ds[k]; lm[k] += adf * dlm[k]; }
    }

    if (status == OPT_OK) {
        for (int j = 0; j < n; j++) x[j] = xs[j];
        for (int i = 0; i < p; i++) y[i] = ys[i];
        for (int k = 0; k < K; k++) lam[k] = lm[k];
    }
    free(off); free(typ); free(xs); free(ys); free(s); free(lm); free(rd);
    free(rp); free(rg); free(rc); free(Asc); free(Alr); free(M); free(rhs);
    free(dx); free(dy); free(ds); free(dlm); free(dx_aff); free(dy_aff); free(ds_aff); free(dlm_aff);
    return status;
}

/* =====================================================================
 * Sparse conic IPM: SAME augmented KKT matrix M and SAME math as socp_solve,
 * but M is assembled SPARSELY (from CSR of E and G plus the per-cone arrow
 * blocks) and factored with the sparse LU (splu_factor, partial pivoting)
 * instead of a dense N x N LU. So the O(N^3) dense factorization becomes
 * O(fill); results are identical to socp_solve. Used for large sparse conic
 * problems; small ones keep the dense path.
 * ===================================================================== */
typedef struct { int *rp,*ri; double *rv; int *cp,*ci; double *cv; } SpMat;
/* Dense row-major -> CSR *and* CSC in one pass.  Both, because every Newton
 * iteration needs A x (a row scan) and A'y (a column scan) on the same matrix;
 * building the transpose separately would cost a second copy of the same data.
 * Exact zeros are counted out, so the nnz here is what multiplies -- a "-0.0" or
 * a structural zero in the dense input does not become an entry. */
static int spmat_init(SpMat *S, const double *D, int r, int q) {
    long nnz=0; for(long i=0;i<(long)r*q;i++) if(D[i]!=0.0) nnz++;
    S->rp=(int*)calloc((size_t)(r+1),sizeof(int)); S->cp=(int*)calloc((size_t)(q+1),sizeof(int));
    S->ri=(int*)malloc((size_t)(nnz>0?nnz:1)*sizeof(int)); S->rv=(double*)malloc((size_t)(nnz>0?nnz:1)*sizeof(double));
    S->ci=(int*)malloc((size_t)(nnz>0?nnz:1)*sizeof(int)); S->cv=(double*)malloc((size_t)(nnz>0?nnz:1)*sizeof(double));
    if(!S->rp||!S->cp||!S->ri||!S->rv||!S->ci||!S->cv) return -1;
    for(int i=0;i<r;i++)for(int j=0;j<q;j++) if(D[i*q+j]!=0.0){S->rp[i+1]++;S->cp[j+1]++;}
    for(int i=0;i<r;i++)S->rp[i+1]+=S->rp[i];
    for(int j=0;j<q;j++)S->cp[j+1]+=S->cp[j];
    int *fr=(int*)calloc((size_t)(r>0?r:1),sizeof(int)),*fc=(int*)calloc((size_t)(q>0?q:1),sizeof(int));
    if(!fr||!fc){free(fr);free(fc);return -1;}
    for(int i=0;i<r;i++)for(int j=0;j<q;j++){double v=D[i*q+j];if(v==0.0)continue;
        int a=S->rp[i]+fr[i]++;S->ri[a]=j;S->rv[a]=v; int b=S->cp[j]+fc[j]++;S->ci[b]=i;S->cv[b]=v;}
    free(fr);free(fc);return 0;
}
/* CSR -> the same CSR/CSC order as the dense initializer, without visiting
 * structural zeros. The input belongs to the master, not to this solve. */
static int spmat_init_csr(SpMat *S,const SocpCsr *A,int r,int n) {
    if(!A||A->rows!=r||A->cols!=n||!A->ptr||A->ptr[0]!=0)return -1;
    int nz=0;
    for(int i=0;i<r;i++) {
        if(A->ptr[i]<0||A->ptr[i+1]<A->ptr[i])return -1;
        int last=-1;
        for(int q=A->ptr[i];q<A->ptr[i+1];q++) {
            if(!A->idx||!A->val||A->idx[q]<=last||A->idx[q]>=n)return -1;
            last=A->idx[q];if(A->val[q]!=0)nz++;
        }
    }
    S->rp=calloc((size_t)r+1,sizeof(int));S->cp=calloc((size_t)n+1,sizeof(int));
    S->ri=malloc((size_t)(nz?nz:1)*sizeof(int));S->rv=malloc((size_t)(nz?nz:1)*sizeof(double));
    S->ci=malloc((size_t)(nz?nz:1)*sizeof(int));S->cv=malloc((size_t)(nz?nz:1)*sizeof(double));
    if(!S->rp||!S->cp||!S->ri||!S->rv||!S->ci||!S->cv)return -1;
    int used=0;
    for(int i=0;i<r;i++) {
        for(int q=A->ptr[i];q<A->ptr[i+1];q++)if(A->val[q]!=0) {
            S->ri[used]=A->idx[q];S->rv[used++]=A->val[q];S->cp[A->idx[q]+1]++;
        }
        S->rp[i+1]=used;
    }
    for(int j=0;j<n;j++)S->cp[j+1]+=S->cp[j];
    int *next=malloc((size_t)(n?n:1)*sizeof(int));
    if(!next)return -1;
    for(int j=0;j<n;j++)next[j]=S->cp[j];
    for(int i=0;i<r;i++)for(int q=S->rp[i];q<S->rp[i+1];q++) {
        int dest=next[S->ri[q]]++;S->ci[dest]=i;S->cv[dest]=S->rv[q];
    }
    free(next);return 0;
}
/* Nulls every pointer: the error paths here free the same struct more than once
 * (once in the failing step, once in the common tail) and a freed-again pointer
 * must not be a live address. */
static void spmat_free(SpMat*S){free(S->rp);free(S->cp);free(S->ri);free(S->rv);free(S->ci);free(S->cv);
    S->rp=S->cp=S->ri=S->ci=NULL;S->rv=S->cv=NULL;}
/* y = A x, by rows (r of them). */
static void sp_row(const SpMat*S,const double*x,double*y,int r){for(int i=0;i<r;i++){double t=0;for(int p=S->rp[i];p<S->rp[i+1];p++)t+=S->rv[p]*x[S->ri[p]];y[i]=t;}}
/* y = A' x, by columns -- the second half of the same struct, which is why
 * spmat_init builds both. */
static void sp_colT(const SpMat*S,const double*x,double*y,int q){for(int j=0;j<q;j++){double t=0;for(int p=S->cp[j];p<S->cp[j+1];p++)t+=S->cv[p]*x[S->ci[p]];y[j]=t;}}

/* growable triplet list */
typedef struct { int *r,*c; double *v; int n,cap; } Tri3;
/* Each grown array is adopted as soon as it exists: a successful realloc has
 * already invalidated t->r, so `free`ing the returned pointer on a later
 * failure would leave t->r dangling -- and every caller's OPT_MEMORY exit goes
 * through a tail that frees r, c and v.  On failure the capacity therefore stays
 * un-grown while whatever did grow is kept: the list is still valid, just not
 * larger, and nothing is written at index n because the caller stops assembling. */
static int tri3_add(Tri3*t,int r,int c,double v){ if(t->n==t->cap){int nc=t->cap?t->cap*2:512;
    int*a=(int*)realloc(t->r,(size_t)nc*sizeof(int)); if(a) t->r=a;
    int*b=(int*)realloc(t->c,(size_t)nc*sizeof(int)); if(b) t->c=b;
    double*e=(double*)realloc(t->v,(size_t)nc*sizeof(double)); if(e) t->v=e;
    if(!a||!b||!e) return -1;
    t->cap=nc;} t->r[t->n]=r;t->c[t->n]=c;t->v[t->n]=v;t->n++;return 0; }
/* triplets -> CSC, summing contributions that land on the same (row, column);
 * caller frees op/oi/ov.  Two triplets at one position are two contributions to
 * ONE entry, and the assembly does emit them: the regularisation bumps below add
 * `regs[ri] - reg`, the INCREMENT over the previous bump, which is a form
 * written for a representation that accumulates.  Left unmerged, the entry is
 * read by first slot in the pivot search (srow_get) and by LAST slot when a row
 * update is staged through the workspace, so a repeated column can be dropped
 * for one purpose and used for another.  Measured here: every repeated position
 * in the suite (123) and in logistic_large (2.7e6) is diagonal, and every one of
 * them is a bump landing on a diagonal entry that already exists -- so what the
 * unmerged list was doing is dropping the regularisation exactly where the
 * matrix already has a diagonal term.  The merge moves no published number today
 * (68 samples and the 267 `[route]`/`[cones]` lines of the suite are identical
 * before and after, timings aside); it is here because the entry of an assembled
 * matrix is its sum, and because a factorisation that reads one slot for the
 * pivot and another for the update is not a thing to keep relying on. */
static int tri3_to_csc(int ncol,const Tri3*t,int **op,int **oi,double **ov){
    int *cnt=(int*)calloc((size_t)(ncol+1),sizeof(int)); if(!cnt)return -1;
    int nr=0;
    for(int e=0;e<t->n;e++){ cnt[t->c[e]]++; if(t->r[e]>=nr) nr=t->r[e]+1; }
    int *ptr=(int*)malloc((size_t)(ncol+1)*sizeof(int)); if(!ptr){free(cnt);return -1;}
    ptr[0]=0; for(int j=0;j<ncol;j++)ptr[j+1]=ptr[j]+cnt[j];
    int nnz=ptr[ncol]; int *ri=(int*)malloc((size_t)(nnz>0?nnz:1)*sizeof(int));
    double *vv=(double*)malloc((size_t)(nnz>0?nnz:1)*sizeof(double));
    int *cur=(int*)malloc((size_t)(ncol>0?ncol:1)*sizeof(int));
    int *slot=(int*)malloc((size_t)(nr>0?nr:1)*sizeof(int));
    int *seen=(int*)malloc((size_t)(nr>0?nr:1)*sizeof(int));
    if(!ri||!vv||!cur||!slot||!seen){free(cnt);free(ptr);free(ri);free(vv);free(cur);free(slot);free(seen);return -1;}
    for(int j=0;j<ncol;j++)cur[j]=ptr[j];
    for(int e=0;e<t->n;e++){int j=t->c[e];ri[cur[j]]=t->r[e];vv[cur[j]]=t->v[e];cur[j]++;}
    free(cnt);free(cur);
    for(int i=0;i<nr;i++) slot[i]=-1;
    int k=0;
    for(int j=0;j<ncol;j++){
        int lo=ptr[j], hi=ptr[j+1], ns=0;
        ptr[j]=k;
        for(int p=lo;p<hi;p++){            /* k <= p: this only ever shrinks a column */
            int r=ri[p];
            if(slot[r]>=0){ vv[slot[r]]+=vv[p]; }
            else { slot[r]=k; seen[ns++]=r; ri[k]=r; vv[k]=vv[p]; k++; }
        }
        for(int a=0;a<ns;a++) slot[seen[a]]=-1;
    }
    ptr[ncol]=k;
    free(slot);free(seen);
    *op=ptr;*oi=ri;*ov=vv; return 0;
}

/* Cached symmetric NT KKT. The lower right block is -Q(w), so adding
 * +delta to primal variables and -delta elsewhere is quasi-definite when
 * Q(w) is positive definite. The solve gate measures the UNSHIFTED matrix. */
#define NT_MAXK 32

struct SocpKkt {
    int N, original_N, cone_base, ncones, ready;
    double regularization, forcing;   /* 0: the built-in factor shift / 1e-8 solve gate */
    double start_shift;   /* >0: starting-point margin as a fraction of the largest slack/multiplier */
    const SpMat *G;                   /* borrowed by the SOC3 spectral rows */
    double *frame;                    /* 5 numbers per SOC3: axis, eigenvalue weights, rho (NULL: no frame) */
    int *wide_aux;
    int *ap, *ai, *slotcone, *slotcol, *off, *dim;
    unsigned char *diagonal;
    double *ax, *b, *x, *res, *spill;
    SpQd *factor;
};

void socp_kkt_free(SocpKkt *F) {
    if (!F) return;
    free(F->ap); free(F->ai); free(F->slotcone); free(F->slotcol);
    free(F->off); free(F->dim); free(F->diagonal); free(F->wide_aux); free(F->ax); free(F->b); free(F->x); free(F->res);
    free(F->frame); free(F->spill); spqd_free(F->factor); free(F);
}

static SocpKkt *socp_kkt_create_sp(int n, int p, const SpMat *E, int ncones,
                                  const SocpCone *cones, const SpMat *G, int large, int spectral) {
    int K = 0;
    for (int k = 0; k < ncones; k++) K += cones[k].nmem;
    int original_N = n+p+K, extra = 0;
    if (large) for (int k=0;k<ncones;k++)
        if (cones[k].type != 0 && cones[k].nmem > NT_MAXK) extra+=2;
    if (original_N<=0 || extra>INT_MAX-original_N) return NULL;
    int N = original_N+extra;
    SocpKkt *F = (SocpKkt *)calloc(1, sizeof(*F));
    Tri3 tri = {0};
    int *sign = (int *)malloc((size_t)N*sizeof(int));
    if (!F || !sign) { free(F); free(sign); return NULL; }
    F->N = N; F->original_N = original_N; F->cone_base = n+p; F->ncones = ncones;
    F->G = G;
    F->wide_aux = malloc((size_t)(ncones>0?ncones:1)*sizeof(*F->wide_aux));
    F->off = (int *)malloc((size_t)(ncones > 0 ? ncones : 1)*sizeof(int));
    F->dim = (int *)malloc((size_t)(ncones > 0 ? ncones : 1)*sizeof(int));
    F->diagonal = malloc((size_t)(ncones > 0 ? ncones : 1));
    F->b = (double *)malloc((size_t)N*sizeof(double));
    F->x = (double *)malloc((size_t)N*sizeof(double));
    F->res = (double *)malloc((size_t)N*sizeof(double));
    F->spill = (double *)malloc((size_t)N*sizeof(double));
    if (!F->off || !F->dim || !F->diagonal || !F->wide_aux || !F->b || !F->x || !F->res || !F->spill) goto fail;
    for (int j = 0; j < N; j++) {
        sign[j] = (j<n || (j>=original_N && (j-original_N)%2==0)) ? 1 : -1;
        if (tri3_add(&tri, j, j, j>=original_N ? sign[j] : 0.0)) goto fail;
    }
    for (int i = 0; i < p; i++) for (int q = E->rp[i]; q < E->rp[i+1]; q++)
        if (tri3_add(&tri, E->ri[q], n+i, E->rv[q])) goto fail;
    if (spectral) {
        /* Every cone is a Lorentz cone of dimension three: its three rows are
         * coupled through the G columns of all three coordinates, and the cone
         * diagonal is rewritten in the Jordan frame at each factorization. */
        F->frame = calloc((size_t)5*ncones, sizeof(*F->frame));
        if (!F->frame) goto fail;
        for (int k = 0, o = 0; k < ncones; k++, o += 3) {
            F->frame[5*k] = 1;
            F->frame[5*k+2] = F->frame[5*k+3] = F->frame[5*k+4] = 1;
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    for (int q = G->rp[o+j]; q < G->rp[o+j+1]; q++)
                        if (tri3_add(&tri, G->ri[q], n+p+o+i, 0)) goto fail;
        }
    } else {
        for (int i = 0; i < K; i++) for (int q = G->rp[i]; q < G->rp[i+1]; q++)
            if (tri3_add(&tri, G->ri[q], n+p+i, -G->rv[q])) goto fail;
    }
    int off = 0, aux = original_N;
    for (int k = 0; k < ncones; k++) {
        int d = cones[k].nmem; F->off[k] = off; F->dim[k] = d;
        F->diagonal[k] = cones[k].type == 0;
        F->wide_aux[k]=-1;
        if (large && !F->diagonal[k] && d>NT_MAXK) {
            F->wide_aux[k]=aux;
            for(int j=0;j<2;j++)for(int i=0;i<d;i++)
                if(tri3_add(&tri,n+p+off+i,aux+j,0.0))goto fail;
            aux+=2;
        } else if (!F->diagonal[k] && !spectral)
            for (int j = 0; j < d; j++) for (int i = 0; i < j; i++)
                if (tri3_add(&tri, n+p+off+i, n+p+off+j, 0.0)) goto fail;
        off += d;
    }
    if (tri3_to_csc(N, &tri, &F->ap, &F->ai, &F->ax)) goto fail;
    free(tri.r); free(tri.c); free(tri.v);
    tri = (Tri3){0};
    int nz = F->ap[N];
    F->slotcone = (int *)malloc((size_t)nz*sizeof(int));
    F->slotcol = (int *)malloc((size_t)nz*sizeof(int));
    if (!F->slotcone || !F->slotcol) goto fail;
    int cone = 0;
    for (int j = 0; j < original_N; j++) {
        while (cone+1 < ncones && j >= n+p+F->off[cone]+F->dim[cone]) cone++;
        for (int q = F->ap[j]; q < F->ap[j+1]; q++) {
            F->slotcone[q] = -1; F->slotcol[q] = 0;
            if (F->ai[q] >= n+p) {
                int base = n+p+F->off[cone];
                F->slotcone[q] = cone;
                F->slotcol[q] = j-base;
                if (!F->diagonal[cone] && F->wide_aux[cone]<0) F->slotcol[q] += (F->ai[q]-base)*F->dim[cone];
            }
        }
    }
    for (int k=0;k<ncones;k++) if(F->wide_aux[k]>=0) {
        int base=n+p+F->off[k], d=F->dim[k];
        for(int j=0;j<2;j++) {
            int col=F->wide_aux[k]+j;
            for(int q=F->ap[col];q<F->ap[col+1];q++) {
                int i=F->ai[q];
                F->slotcone[q]=i==col ? -1 : k;
                F->slotcol[q]=i==col ? 0 : (j+1)*d+i-base;
            }
        }
    }
    F->factor = large ? (extra==0 ? (spectral ? spqd_analyze_amd(N, F->ap, F->ai, sign)
                                              : spqd_analyze_super(N, F->ap, F->ai, sign))
                                              : spqd_analyze_tail(N, extra, F->ap, F->ai, sign))
                      : spqd_analyze(N, F->ap, F->ai, sign);
    if (!F->factor) goto fail;
    free(sign); free(tri.r); free(tri.c); free(tri.v);
    return F;
fail:
    free(sign); free(tri.r); free(tri.c); free(tri.v); socp_kkt_free(F); return NULL;
}

SocpKkt *socp_kkt_create(int n, int p, const double *E, int ncones,
                        const SocpCone *cones, const double *G) {
    if (n < 0 || p < 0 || ncones < 0 || (ncones && !cones)) return NULL;
    int K = 0;
    for (int k = 0; k < ncones; k++) {
        if (cones[k].nmem <= 0) return NULL;
        K += cones[k].nmem;
    }
    if ((p && n && !E) || (K && n && !G)) return NULL;
    SpMat SE = {0}, SG = {0};
    if (spmat_init(&SE, E, p, n) || spmat_init(&SG, G, K, n)) {
        spmat_free(&SE); spmat_free(&SG); return NULL;
    }
    SocpKkt *F = socp_kkt_create_sp(n, p, &SE, ncones, cones, &SG, 0, 0);
    spmat_free(&SE); spmat_free(&SG); return F;
}

int socp_kkt_update(SocpKkt *F, const double *blocks, int stride) {
    if (!F) return -1;
    F->ready = 0;
    if (!blocks) return -1;
    for (int k = 0; k < F->ncones; k++) if (stride < F->dim[k]) return -1;
    for (int q = 0; q < F->ap[F->N]; q++) {
        int k = F->slotcone[q];
        if (k < 0) continue;
        size_t local = (size_t)F->slotcol[q];
        if (F->diagonal[k]) local *= (size_t)F->dim[k]+1;
        F->ax[q] = -blocks[(size_t)F->off[k]*stride + local];
    }
    F->ready = spqd_factor(F->factor, F->ax, 1e-10) == 0;
    return F->ready ? 0 : -1;
}

/* Jordan frame of a Lorentz cone of dimension three: the axis (f[0], f[1]) of
 * the scaling point turns the cone diagonal into three positive weights,
 * (w0+r)^2, (rho/(w0+r))^2 and rho, so that the KKT block of a cone is
 * diagonal in the frame and its coupling to the G columns is three
 * independent entries. */
static void qd_frame_forward(const double *f,double *v) {
    double head=v[0],u=f[0]*v[1]+f[1]*v[2];
    v[2]=f[0]*v[2]-f[1]*v[1];
    const double root=1/sqrt(2.);
    v[0]=(head+u)*root;
    v[1]=(head-u)*root;
}
static void qd_frame_back(const double *f,double *v) {
    const double root=1/sqrt(2.);
    double head=(v[0]+v[1])*root,u=(v[0]-v[1])*root;
    v[0]=head;
    v[1]=f[0]*u-f[1]*v[2];
    v[2]=f[1]*u+f[0]*v[2];
}
static void qd_update_frame(SocpKkt *F,const double *w,int k,double rho) {
    double *f=F->frame+5*k,r=hypot(w[1],w[2]);
    f[0]=r?w[1]/r:1; f[1]=r?w[2]/r:0;
    double big=w[0]+r;
    f[2]=big*big;
    double small=rho/big;
    f[3]=small*small;
    f[4]=rho;
}
static void qd_spectral_rows(SocpKkt *F) {
    for(int k=0;k<F->ncones;k++) {
        int o=F->off[k];
        const double *f=F->frame+5*k;
        for(int i=0;i<3;i++) {
            int column=F->cone_base+o+i;
            for(int p=F->ap[column];p<F->ap[column+1];p++) {
                int j=F->ai[p];
                if(j==column)F->ax[p]=-f[2+i];
                else {
                    double v[3]={0};
                    for(int l=0;l<3;l++)for(int q=F->G->rp[o+l];q<F->G->rp[o+l+1];q++)
                        if(F->G->ri[q]==j)v[l]-=F->G->rv[q];
                    qd_frame_forward(f,v);
                    F->ax[p]=v[i];
                }
            }
        }
    }
}

/* One entry per orthant coordinate, and a full small matrix per SOC. */
static int socp_kkt_update_packed(SocpKkt *F, const double *blocks, const size_t *offset) {
    for (int q = 0; q < F->ap[F->N]; q++) {
        int k = F->slotcone[q];
        if (k >= 0) F->ax[q] = -blocks[offset[k]+F->slotcol[q]];
    }
    if(F->frame)qd_spectral_rows(F);
    double reg=F->frame ? (F->regularization>0 ? F->regularization : 1e-9)
                        : F->regularization>0 ? F->regularization
                        : F->N>=100000 ? 1e-12 : 1e-10;
    F->ready=spqd_factor(F->factor,F->ax,reg)==0;
    if(!F->ready&&F->frame)F->ready=spqd_factor(F->factor,F->ax,1e-7)==0;
    else if(!F->ready&&F->regularization>0&&reg<1e-7)F->ready=spqd_factor(F->factor,F->ax,1e-7)==0;
    else if(!F->ready&&reg<1e-10)F->ready=spqd_factor(F->factor,F->ax,1e-10)==0;
    return F->ready ? 0 : -1;
}

/* B = b - A*x. Keep the rounded product and its FMA remainder,
 * as well as the spill from adding it to the running sum. */
static void qd_accumulate(double *sum, double *spill, double a, double x) {
    double product = a*x, old = *sum, updated = old+product;
    *spill += fabs(old)>=fabs(product)
        ? (old-updated)+product+fma(a,x,-product)
        : (product-updated)+old+fma(a,x,-product);
    *sum = updated;
}

static double qd_residual(SocpKkt *F, double *spill) {
    int n = F->N;
    memcpy(F->res,F->b,(size_t)n*sizeof(*F->res));
    memset(spill,0,(size_t)n*sizeof(*spill));
    for (int j=0;j<n;j++) for (int q=F->ap[j];q<F->ap[j+1];q++) {
        int i=F->ai[q]; double a=-F->ax[q];
        qd_accumulate(&F->res[i],&spill[i],a,F->x[j]);
        if(i!=j) qd_accumulate(&F->res[j],&spill[j],a,F->x[i]);
    }
    for (int i=0;i<n;i++) { F->res[i]+=spill[i]; if(!isfinite(F->res[i])) return INFINITY; }
    double err=maxabs(F->res,n);
    /* Schur-complement residual on the original Newton unknowns too.
     * Correcting the auxiliary equations changes the cone rows. */
    for (int k=0;k<F->ncones;k++) if(F->wide_aux[k]>=0) {
        int a=F->wide_aux[k], base=F->cone_base+F->off[k];
        int first=F->ap[a]+1, next=F->ap[a+1]+1;
        for(int j=0;j<F->dim[k];j++) {
            double r=F->res[base+j];
            r=fma(-F->ax[first+j],F->res[a],r);
            r=fma(F->ax[next+j],F->res[a+1],r);
            err=fmax(err,fabs(r));
        }
    }
    return err;
}

static void qd_multiply(const SocpKkt *F, const double *x, double *y) {
    memset(y,0,(size_t)F->N*sizeof(*y));
    for (int j=0;j<F->N;j++) for (int q=F->ap[j];q<F->ap[j+1];q++) {
        int i=F->ai[q]; double a=F->ax[q];
        y[i]=fma(a,x[j],y[i]);
        if(i!=j)y[j]=fma(a,x[i],y[j]);
    }
}

static double qd_dot(const double *a,const double *b,int n) {
    double ans=0;
    for(int i=0;i<n;i++)ans+=a[i]*b[i];
    return ans;
}

/* Right-preconditioned restarted GMRES on the unshifted KKT. Arnoldi
 * directions reuse the shifted LDL; a true residual decides acceptance. */
static double qd_gmres(SocpKkt *F, double *spill, double tolerance) {
    enum { STEPS=8, LEADING=STEPS+1 };
    int n=F->N;
    double *vectors=malloc((size_t)(2*STEPS+1)*n*sizeof(*vectors));
    if(!vectors)return INFINITY;
    double result=INFINITY;
    double *zbase=vectors+(size_t)(STEPS+1)*n;
    for(int cycle=0;cycle<4;cycle++) {
        double H[STEPS][LEADING]={{0}}, c[STEPS], sine[STEPS], g[LEADING]={0};
        double beta=sqrt(qd_dot(F->res,F->res,n));
        if(!(beta>0)||!isfinite(beta))break;
        g[0]=beta;
        for(int i=0;i<n;i++)vectors[i]=F->res[i]/beta;
        int used=0;
        for(int k=0;k<STEPS;k++) {
            double *v=vectors+(size_t)k*n;
            double *z=zbase+(size_t)k*n;
            double *w=v+n;
            memcpy(z,v,(size_t)n*sizeof(*z));
            if(spqd_solve(F->factor,z))break;
            qd_multiply(F,z,w);
            for(int pass=0;pass<2;pass++)for(int j=0;j<=k;j++) {
                const double *q=vectors+(size_t)j*n;
                double proj=qd_dot(q,w,n); H[k][j]+=proj;
                for(int i=0;i<n;i++)w[i]-=proj*q[i];
            }
            double next=sqrt(qd_dot(w,w,n));
            if(!isfinite(next))break;
            H[k][k+1]=next;
            if(next>0)for(int i=0;i<n;i++)w[i]/=next;
            for(int j=0;j<k;j++) {
                double a=H[k][j],b=H[k][j+1];
                H[k][j]=c[j]*a+sine[j]*b;
                H[k][j+1]=c[j]*b-sine[j]*a;
            }
            double diag=H[k][k], hyp=hypot(diag,next);
            if(!(hyp>0)||!isfinite(hyp))break;
            c[k]=diag/hyp; sine[k]=next/hyp; H[k][k]=hyp;
            g[k+1]=-sine[k]*g[k]; g[k]*=c[k]; used=k+1;
            if(fabs(g[k+1])<=tolerance || next==0)break;
        }
        if(!used)break;
        for(int j=used-1;j>=0;j--) {
            for(int k=j+1;k<used;k++)g[j]-=H[k][j]*g[k];
            g[j]/=H[j][j];
        }
        for(int j=0;j<used;j++) {
            const double *z=zbase+(size_t)j*n;
            for(int i=0;i<n;i++)F->x[i]+=g[j]*z[i];
        }
        result=qd_residual(F,spill);
        if(result<=tolerance)break;
    }
    free(vectors);
    return result;
}

/* Accumulate one residual term, retaining the rounding error of both
 * the product and the sum. Refinement uses the unshifted KKT entries. */
static void socp_residual_add(double *sum, double *spill, double a, double x) {
    double old = *sum, product = a*x, updated = old+product;
    double roundoff = fabs(old) >= fabs(product)
        ? (old-updated)+product : (product-updated)+old;
    *spill += roundoff + fma(a,x,-product);
    *sum = updated;
}

static int socp_kkt_solve_small(SocpKkt *F, double *rhs) {
    if (!F || !F->ready || !rhs) return -1;
    int N = F->N;
    for (int j = 0; j < N; j++) if (!isfinite(rhs[j])) return -1;
    memcpy(F->b, rhs, (size_t)N*sizeof(double));
    memcpy(F->x, rhs, (size_t)N*sizeof(double));
    if (spqd_solve(F->factor, F->x)) return -1;
    double norm = 1.0+maxabs(F->b, N), prev = INFINITY;
    for (int round = 0; round < 5; round++) {
        memcpy(F->res, F->b, (size_t)N*sizeof(double));
        memset(F->spill, 0, (size_t)N*sizeof(double));
        for (int j = 0; j < N; j++) for (int q = F->ap[j]; q < F->ap[j+1]; q++) {
            int i = F->ai[q]; double a = -F->ax[q];
            socp_residual_add(&F->res[i], &F->spill[i], a, F->x[j]);
            if (i != j) socp_residual_add(&F->res[j], &F->spill[j], a, F->x[i]);
        }
        for (int j = 0; j < N; j++) {
            F->res[j] += F->spill[j];
            if (!isfinite(F->res[j])) return -1;
        }
        double err = maxabs(F->res, N)/norm;
        if (!isfinite(err)) return -1;
        if (err <= 1e-8) { memcpy(rhs, F->x, (size_t)N*sizeof(double)); return 0; }
        if (!(err < prev) || round == 4) {
            if(getenv("GMB_DBG_NT")) fprintf(stderr,"socp QD residual=%.3g round=%d\n",err,round);
            return -1;
        }
        prev = err;
        if (spqd_solve(F->factor, F->res)) return -1;
        for (int j = 0; j < N; j++) F->x[j] += F->res[j];
    }
    return -1;
}

int socp_kkt_solve(SocpKkt *F, double *rhs) {
    if (!F || !F->ready || !rhs) return -1;
    int N = F->N;
    if (N == F->original_N && F->forcing == 0) return socp_kkt_solve_small(F,rhs);
    int core=F->original_N;
    for (int j = 0; j < core; j++) if (!isfinite(rhs[j])) return -1;
    memcpy(F->b, rhs, (size_t)core*sizeof(double));
    memset(F->b+core,0,(size_t)(N-core)*sizeof(double));
    if (F->frame)
        for (int k=0; k<F->ncones; k++) qd_frame_forward(F->frame+5*k,F->b+F->cone_base+F->off[k]);
    memcpy(F->x, F->b, (size_t)N*sizeof(double));
    if (spqd_solve(F->factor, F->x)) return -1;
    double norm = 1.0+maxabs(F->b, N), prev = INFINITY;
    double *spill = F->spill;
    int rc=-1;
    /* A caller that sets `forcing` states the accuracy its Newton steps need;
     * the default is the gate every other user of this solve has always had. */
    const double acc_gate=F->forcing ? F->forcing : 1e-8;
    const double acc_target=acc_gate>1e-8 ? 0.5*acc_gate : 1e-11;
    for (int round = 0; round < 5; round++) {
        double err=qd_residual(F,spill)/norm;
        rc=0;
        for(int j=0;j<N;j++)if(!isfinite(F->res[j])) {rc=-1;break;}
        if(rc<0 || !isfinite(err)) {rc=-1;break;}
        if(err<=acc_target)break;
        rc=-1;
        if(!(err<prev)||round==4||err<=acc_gate) {
            double corrected=qd_gmres(F,spill,acc_target*norm)/norm;
            if(getenv("GMB_DBG_NT"))fprintf(stderr,"socp QD Krylov %.6g -> %.6g\n",err,corrected);
            if(corrected<=acc_gate)rc=0;
            break;
        }
        prev=err;
        if(spqd_solve(F->factor,F->res))break;
        for(int j=0;j<N;j++)F->x[j]+=F->res[j];
    }
    if(!rc) {
        memcpy(rhs,F->x,(size_t)core*sizeof(*rhs));
        if (F->frame)
            for (int k=0; k<F->ncones; k++) qd_frame_back(F->frame+5*k,rhs+F->cone_base+F->off[k]);
    }
    return rc;
}

/* =====================================================================
 * Nesterov-Todd (NT) scaling for the second-order cone (SOC), used by the
 * sparse conic IPM below.
 *
 * For a cone block (s,lam) strictly inside K the NT scaling point w is
 * characterised by Q(w) lam = s (Q the Jordan quadratic representation,
 * Q(v) = 2 A(v)^2 - A(v^2)); it is computed as
 *     w = Q(s^{1/2}) (Q(s^{1/2}) lam)^{-1/2}.
 * Scaling by Q(w)^{+/-1/2} makes the primal/dual cone variables equal
 * (balanced), so the reduced system is SYMMETRIC:  H = G' Q(w)^{-1} G is
 * SPD and is solved by sparse Cholesky (normal equations, as MOSEK):
 *     H dx + E' dy = -rd - G'( lam - sigma*mu*s^{-1} + Q(w)^{-1} rg )
 *     E dx         = -rp
 *     ds = rg + G dx ,  dlam = -lam + sigma*mu*s^{-1} - Q(w)^{-1} ds .
 * Near the cone boundary Q(s^{1/2}) lam -> 0 and the scaling point does not
 * exist (at the exact optimum Q(w) lam = s is inconsistent), so nt_setup()
 * reports the block as degenerate and the iteration falls back to the
 * augmented sparse-LU direction (robust near the optimum).
 * ===================================================================== */

/* Largest diagonal shift, as a fraction of max|H|, that the NT path will accept
 * to repair a failed H factorization before handing the iteration to the
 * augmented LU.  Measured margins: legitimate near-singular retries need
 * <= 2.6e-6, a genuinely indefinite H needed 0.5. */
#define SOCP_H_SHIFT_REL 1e-4
/* Jordan product v o w = A(v) w, written out: (v0 w0 + <vbar,wbar>, v0 wbar +
 * w0 vbar).  o may NOT alias v or w. */
static void nt_amul(const double *v,const double *w,int k,double *o){
    double t=v[0]*w[0]; for(int i=1;i<k;i++) t+=v[i]*w[i];
    o[0]=t; for(int i=1;i<k;i++) o[i]=v[i]*w[0]+v[0]*w[i];
}
/* Quadratic representation Q(v) = 2 A(v)^2 - A(v o v), dense k x k row-major.
 * It is the map that carries a cone element to its scaling partner (Q(w) lam = s
 * defines w), and k is capped at NT_MAXK because the buffers here are stack
 * arrays of that size -- every caller tests k first and treats -1 as
 * "this block is not NT-solvable". */
static void nt_Qmat(const double *v,int k,double *Q){
    double vv[NT_MAXK];
    nt_amul(v,v,k,vv);
    /* A(v) is arrow-shaped. Keep the nonzero products in their original
     * z order, including the final subtraction (rather than simplifying it),
     * so finite cone data follow the same rounding as the dense product. */
    Q[0]=2*vv[0]-vv[0];
    for(int i=1;i<k;i++){
        double a=0.0; a+=v[0]*v[i]; a+=v[i]*v[0];
        Q[i]=2*a-vv[i];
        a=0.0; a+=v[i]*v[0]; a+=v[0]*v[i];
        Q[i*k]=2*a-vv[i];
        for(int j=1;j<k;j++){
            a=0.0; a+=v[i]*v[j];
            if(i==j) a+=v[0]*v[0];
            Q[i*k+j]=2*a-(i==j?vv[0]:0.0);
        }
    }
}
/* Applies Q(v) to w without forming Q (dense k x k row-major scratch).
 * Uses nt_Qmat internally; o holds the Jordan quadratic image. */
static void nt_Qapp(const double *v,const double *w,int k,double *o){
    double Q[NT_MAXK*NT_MAXK]; nt_Qmat(v,k,Q);
    for(int i=0;i<k;i++){double s=0;for(int z=0;z<k;z++)s+=Q[i*k+z]*w[z];o[i]=s;}
}
/* Cone square root: SOC is symmetric, so v has the two eigenvalues
 * v0 +/- |vbar| with eigen-directions (1, +/- vbar/|vbar|)/sqrt 2, and
 * sqrt(v) = (sqrt(l1)+sqrt(l2))/2 along the axis plus the same mixture times
 * vbar.  l2 is floored at 0: outside the cone the root is not real, and what
 * the callers want there is a usable number to detect degeneracy on, not NaN.
 * nb -> 0 (v along the axis) makes the transverse part vanish, hence the guard. */
static void nt_sqrt(const double *v,int k,double *r){
    double nb=0;for(int i=1;i<k;i++)nb+=v[i]*v[i];nb=sqrt(nb);
    double l1=v[0]+nb,l2=v[0]-nb;if(l2<0)l2=0;double s1=sqrt(l1),s2=sqrt(l2);r[0]=0.5*(s1+s2);
    double sc=(nb>1e-300)?0.5*(s1-s2)/nb:0;for(int i=1;i<k;i++)r[i]=sc*v[i];
}
/* Cone inverse: v^{-1} = (v0, -vbar) / (v0^2 - |vbar|^2), which exists exactly
 * when v is invertible -- i.e. off the boundary, where the determinant is 0.
 * That test IS the degeneracy report, so -1 here means "fall back to the
 * augmented LU", not "the model is wrong". */
static int nt_inv(const double *v,int k,double *r){
    double nb=0;for(int i=1;i<k;i++)nb+=v[i]*v[i];double D=v[0]*v[0]-nb;
    if(!(D>0))return -1;
    r[0]=v[0]/D;
    for(int i=1;i<k;i++)r[i]=-v[i]/D;
    return 0;
}
/* sqrt then inverse, through a private buffer: r may not alias v. */
static int nt_invsqrt(const double *v,int k,double *r){double q[NT_MAXK];nt_sqrt(v,k,q);return nt_inv(q,k,r);}
/* NT data for one cone block: w (scaling point), Qwi = Q(w)^{-1} (kk x kk
 * row-major), sinv = s^{-1}.  Returns -1 if the block is degenerate. */
static int nt_setup(const double *s,const double *lam,int k,double *w,double *Qwi,double *sinv){
    double a[NT_MAXK],Qal[NT_MAXK],bis[NT_MAXK],Q[NT_MAXK*NT_MAXK],A[2*NT_MAXK*NT_MAXK];
    if(k>NT_MAXK) return -1;
    nt_sqrt(s,k,a); nt_Qapp(a,lam,k,Qal);
    double n2=0; for(int i=1;i<k;i++) n2+=Qal[i]*Qal[i];
    double det=Qal[0]*Qal[0]-n2, nn=Qal[0]*Qal[0]+n2;
    if(!(det>1e-12*nn)) return -1;                 /* near cone boundary */
    if(nt_invsqrt(Qal,k,bis)) return -1;
    nt_Qapp(a,bis,k,w);
    if(!Qwi) return nt_inv(s,k,sinv);
    nt_Qmat(w,k,Q);
    /* Q(w)^{-1} by Gauss-Jordan on [Q | I] held in one 2k-wide array; the right
     * half ends up the inverse.  A zero pivot is the same degeneracy the det
     * test above reports (Q(w) is singular exactly when w is on the boundary),
     * and the caller falls back to the LU direction. */
    for(int i=0;i<k;i++)for(int j=0;j<k;j++){A[i*(2*k)+j]=Q[i*k+j];A[i*(2*k)+k+j]=(i==j)?1.0:0.0;}
    for(int c=0;c<k;c++){int pv=c;for(int r=c+1;r<k;r++)if(fabs(A[r*(2*k)+c])>fabs(A[pv*(2*k)+c]))pv=r;
        if(pv!=c)for(int j=0;j<2*k;j++){double t=A[c*(2*k)+j];A[c*(2*k)+j]=A[pv*(2*k)+j];A[pv*(2*k)+j]=t;}
        double dv=A[c*(2*k)+c]; if(!(fabs(dv)>1e-300)) return -1;
        for(int j=0;j<2*k;j++)A[c*(2*k)+j]/=dv;
        for(int r=0;r<k;r++)if(r!=c){double f=A[r*(2*k)+c];for(int j=0;j<2*k;j++)A[r*(2*k)+j]-=f*A[c*(2*k)+j];}}
    for(int i=0;i<k;i++)for(int j=0;j<k;j++)Qwi[i*k+j]=A[i*(2*k)+k+j];
    if(nt_inv(s,k,sinv)) return -1;
    return 0;
}

/* The head and tail squares nearly cancel at the cone boundary.
 * Use the same compensated product sums for the metric and the step. */
static double nt_det_stable(const double *v,int k) {
    double d=0,e=0;
    qd_accumulate(&d,&e,v[0],v[0]);
    for(int i=1;i<k;i++)qd_accumulate(&d,&e,-v[i],v[i]);
    return d+e;
}
static double nt_step_stable(const double *v,const double *dv,int kind,int k) {
    if(kind==0)return socp_step_len(v,dv,kind,k);
    double C=nt_det_stable(v,k), A=-nt_det_stable(dv,k);
    if(!(C>0)||!(v[0]>0))return 0;
    double B=0,e=0;
    qd_accumulate(&B,&e,-v[0],dv[0]);
    for(int i=1;i<k;i++)qd_accumulate(&B,&e,v[i],dv[i]);
    B=2*(B+e);
    if(fabs(A)<1e-300)return B>0 ? fmin(1,C/B) : 1;
    double disc=fma(4*A,C,B*B);
    if(disc<0)return 1;
    double sq=sqrt(disc), root=B>=0 ? 2*C/(B+sq) : (sq-B)/(2*A);
    return root>=0 ? fmin(root,1) : 1;
}
static double nt_inside_step(int nc,const SocpCone *cones,const double *x,
                             const double *dx,double alpha) {
    for(int retry=0;retry<16;retry++) {
        int off=0,ok=1;
        for(int k=0;k<nc&&ok;k++) {
            int kk=cones[k].nmem;
            if(cones[k].type==0) {
                for(int i=0;i<kk;i++)if(!(x[off+i]+alpha*dx[off+i]>0)){ok=0;break;}
            } else {
                double head=x[off]+alpha*dx[off], det=0, err=0;
                qd_accumulate(&det,&err,head,head);
                for(int i=1;i<kk;i++) {
                    double v=x[off+i]+alpha*dx[off+i];
                    qd_accumulate(&det,&err,-v,v);
                }
                ok=head>0 && det+err>0;
            }
            off+=kk;
        }
        if(ok)return alpha;
        alpha*=0.5;
    }
    return 0;
}

/* Direct Lorentz NT point. Normalizing s and lambda to unit
 * determinant gives w proportional to s + rho J lambda, with
 * rho = sqrt(det(s)/det(lambda)) and J reversing the tail.
 * Form the small determinants in extended precision near the boundary. */
static int nt_qd_metric(const double *s, const double *lam, int k,
                        double *w, double *Q, double *sinv) {
    long double ds=nt_det_stable(s,k), dl=nt_det_stable(lam,k);
    double inner=0, spill=0;
    for(int i=0;i<k;i++)qd_accumulate(&inner,&spill,s[i],lam[i]);
    long double dot=inner+spill;
    if (!(ds > 0 && dl > 0 && dot > 0 && s[0] > 0 && lam[0] > 0)) return -1;
    long double root_s = sqrtl(ds), root_l = sqrtl(dl);
    long double rho = root_s/root_l;
    long double denom = sqrtl(2*(dot+root_s*root_l));
    w[0] = (double)((s[0]+rho*lam[0])/denom);
    sinv[0] = (double)(s[0]/ds);
    for (int i = 1; i < k; i++) {
        w[i] = (double)((s[i]-rho*lam[i])/denom);
        sinv[i] = (double)(-s[i]/ds);
    }
    if(k>NT_MAXK) {
        double r=0;
        for(int i=1;i<k;i++)r=hypot(r,w[i]);
        double plus=w[0]+r, minus=(double)rho/plus;
        double u=sqrt(plus*r), v=sqrt(minus*r);
        Q[k]=-u; Q[2*k]=-v;
        Q[0]=(double)rho;
        for(int i=1;i<k;i++) {
            double direction=r>0 ? w[i]/r : 0;
            Q[i]=(double)rho; Q[k+i]=-u*direction; Q[2*k+i]=v*direction;
        }
        return 0;
    }
    for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) {
        double diag = i == j ? (i ? (double)rho : -(double)rho) : 0.0;
        Q[i*k+j] = fma(2*w[i],w[j],diag);
    }
    return 0;
}

/* Second-order complementarity correction in balanced NT coordinates.
 * W=Q(sqrt(w)), v=W*lambda=W^-1*s. The returned dual shift satisfies
 * A(v) W shift = -(W^-1 ds_aff) o (W dlambda_aff). */
int socp_nt_corrector(int type,int k,const double *w,const double *s,
                      const double *lam,const double *dsa,const double *dla,double *shift){
    if(type==0){
        for(int i=0;i<k;i++){
            if(!(s[i]>0))return -1;
            shift[i]=-dsa[i]*dla[i]/s[i];
            if(!isfinite(shift[i]))return -1;
        }
        return 0;
    }
    if(k<2||k>NT_MAXK)return -1;
    double root[NT_MAXK],invroot[NT_MAXK],v[NT_MAXK];
    double a[NT_MAXK],b[NT_MAXK],prod[NT_MAXK],q[NT_MAXK];
    nt_sqrt(w,k,root);
    if(nt_inv(root,k,invroot))return -1;
    nt_Qapp(root,lam,k,v);
    nt_Qapp(invroot,dsa,k,a);
    nt_Qapp(root,dla,k,b);
    nt_amul(a,b,k,prod);
    double det=v[0]*v[0],dot=0;
    for(int i=1;i<k;i++){det-=v[i]*v[i];dot+=v[i]*prod[i];}
    if(!(det>0)||!(v[0]>0))return -1;
    q[0]=(v[0]*prod[0]-dot)/det;
    for(int i=1;i<k;i++)q[i]=(prod[i]-v[i]*q[0])/v[0];
    nt_Qapp(invroot,q,k,shift);
    for(int i=0;i<k;i++){
        shift[i]=-shift[i];
        if(!isfinite(shift[i]))return -1;
    }
    return 0;
}
static void nt_Qapply_wide(const double *v,const double *z,int k,double *out) {
    double dot=v[0]*z[0], det=v[0]*v[0];
    for(int i=1;i<k;i++){dot+=v[i]*z[i];det-=v[i]*v[i];}
    out[0]=fma(2*dot,v[0],-det*z[0]);
    for(int i=1;i<k;i++)out[i]=fma(2*dot,v[i],det*z[i]);
}

static int nt_corrector_wide(const double *w,const double *lam,int k,
                             const double *ds,const double *dl,double *out) {
    double *work=malloc((size_t)7*k*sizeof(*work));
    if(!work)return -1;
    double *root=work,*inv=root+k,*v=inv+k,*a=v+k,*b=a+k,*prod=b+k,*q=prod+k;
    int rc=-1;
    nt_sqrt(w,k,root);
    if(nt_inv(root,k,inv))goto done;
    nt_Qapply_wide(root,lam,k,v);
    nt_Qapply_wide(inv,ds,k,a);
    nt_Qapply_wide(root,dl,k,b);
    nt_amul(a,b,k,prod);
    double det=nt_det_stable(v,k),num=0,nume=0;
    qd_accumulate(&num,&nume,v[0],prod[0]);
    for(int i=1;i<k;i++)qd_accumulate(&num,&nume,-v[i],prod[i]);
    if(!(det>0)||!(v[0]>0))goto done;
    q[0]=(num+nume)/det;
    for(int i=1;i<k;i++)q[i]=(prod[i]-v[i]*q[0])/v[0];
    nt_Qapply_wide(root,q,k,out);
    for(int i=0;i<k;i++) {
        if(!isfinite(out[i]))goto done;
        out[i]=-out[i];
    }
    rc=0;
done:
    free(work);
    return rc;
}

/* direction context: either the NT Cholesky factors or the sparse-LU factor */
typedef struct {
    int n,p,K,use_nt,ncones;
    const SocpCone *cones;
    const SpMat *SE,*SG;
    const double *Qwi,*sinv;          /* NT per-cone Q(w)^{-1} blocks / s^{-1} */
    const size_t *qoff;               /* block k of Qwi starts at qoff[k] (R_+: diagonal only) */
    SpChol *Hchol,*Schol; double *Z;  /* NT: H=L L', S=E H^{-1}E', Z=H^{-1}E' */
    SpluFact *lu;                     /* LU: augmented KKT */
    SocpKkt *qd; const double *Qw;    /* optional symmetric augmented NT KKT */
    const double *correction;
    double *b1,*b2,*tmp,*rhs;
} DirCtx;
/* One Newton step (dx, dy, ds, dlam) of the conic KKT at a given (sigma, mu).
 * The two branches are the SAME direction computed two ways: the NT branch
 * reduces to the symmetric normal equations H dx + E'dy = ... with H = G'Q(w)^-1 G
 * (sparse Cholesky, plus the Schur solve for dy), the LU branch keeps the
 * augmented KKT and factors it with partial pivoting.  Which one runs is decided
 * per iteration by whether every block survives nt_setup, and the two must agree
 * -- that agreement is what T72/T73 measure against the dense path.  ds is never
 * solved for: it is rg + G dx in both branches, which is the elimination written
 * in the file header. */
static int conic_dir(const DirCtx *c,double sigma,double mu,
                     const double *lm,const double *rg,const double *rd,const double *rp,
                     const double *Asc,const double *Alr,double *dx,double *dy,double *ds,double *dlm){
    int n=c->n,p=c->p,K=c->K;
    if(c->qd){
        for(int j=0;j<n;j++) c->rhs[j]=-rd[j];
        for(int i=0;i<p;i++) c->rhs[n+i]=-rp[i];
        int o=0;
        for(int k=0;k<c->ncones;k++){
            int kk=c->cones[k].nmem;
            const double *block=c->Qw+c->qoff[k];
            int diagonal=c->cones[k].type==0;
            if(!diagonal && kk>NT_MAXK) {
                double u=0,v=0;
                for(int i=0;i<kk;i++) {
                    double centering=lm[o+i]-sigma*mu*c->sinv[o+i];
                    u+=block[kk+i]*centering; v+=block[2*kk+i]*centering;
                }
                for(int i=0;i<kk;i++) {
                    double centering=lm[o+i]-sigma*mu*c->sinv[o+i];
                    c->rhs[n+p+o+i]=rg[o+i]+block[i]*centering+u*block[kk+i]-v*block[2*kk+i];
                    if(c->correction)c->rhs[n+p+o+i]-=c->correction[o+i];
                }
                o+=kk;
                continue;
            }
            for(int i=0;i<kk;i++){
                double t=rg[o+i];
                for(int j=diagonal?i:0;j<(diagonal?i+1:kk);j++){
                    double centering=lm[o+j]-sigma*mu*c->sinv[o+j];
                    if(c->correction) centering-=c->correction[o+j];
                    t+=block[diagonal?i:i*kk+j]*centering;
                }
                c->rhs[n+p+o+i]=t;
            }
            o+=kk;
        }
        if(socp_kkt_solve(c->qd,c->rhs)) return -1;
        for(int j=0;j<n;j++) dx[j]=c->rhs[j];
        for(int i=0;i<p;i++) dy[i]=c->rhs[n+i];
        for(int i=0;i<K;i++) dlm[i]=c->rhs[n+p+i];
        sp_row(c->SG,dx,ds,K);
        for(int i=0;i<K;i++) ds[i]+=rg[i];
        /* The direct NT formulation is certified in Q(w) coordinates by
         * socp_kkt_solve; it never forms the numerical inverse Qwi. */
    } else if(c->use_nt){
        for(int a=0;a<n;a++) c->b1[a]=-rd[a];
        {int o=0;for(int k=0;k<c->ncones;k++){int kk=c->cones[k].nmem;
          const double *qb=c->Qwi+c->qoff[k];
          for(int i=0;i<kk;i++){double t=lm[o+i]-sigma*mu*c->sinv[o+i]
              -(c->correction?c->correction[o+i]:0.0);
            if(c->cones[k].type==0) t+=qb[i]*rg[o+i];
            else for(int i2=0;i2<kk;i2++) t+=qb[i*kk+i2]*rg[o+i2];
            for(int q=c->SG->rp[o+i];q<c->SG->rp[o+i+1];q++) c->b1[c->SG->ri[q]]-=c->SG->rv[q]*t;}
          o+=kk;}}
        for(int j=0;j<n;j++) c->tmp[j]=c->b1[j];
        if(spchol_solve_ord(c->Hchol,c->tmp)) return -1;
        if(p>0){
            sp_row(c->SE,c->tmp,c->b2,p);
            for(int i=0;i<p;i++) c->b2[i]+=rp[i];
            if(spchol_solve_ord(c->Schol,c->b2)) return -1;
            for(int i=0;i<p;i++) dy[i]=c->b2[i];
        }
        for(int j=0;j<n;j++){double t=c->tmp[j];for(int i=0;i<p;i++)t-=c->Z[i*n+j]*dy[i];dx[j]=t;}
        sp_row(c->SG,dx,ds,K);
        for(int k=0;k<K;k++) ds[k]+=rg[k];
        {int o=0;for(int k=0;k<c->ncones;k++){int kk=c->cones[k].nmem;
          const double *qb=c->Qwi+c->qoff[k];
          for(int i=0;i<kk;i++){double t=-lm[o+i]+sigma*mu*c->sinv[o+i]
              +(c->correction?c->correction[o+i]:0.0);
            if(c->cones[k].type==0) t-=qb[i]*ds[o+i];
            else for(int i2=0;i2<kk;i2++) t-=qb[i*kk+i2]*ds[o+i2];
            dlm[o+i]=t;}
          o+=kk;}}
    } else {
        {int o=0;for(int k=0;k<c->ncones;k++){int kk=c->cones[k].nmem;
          /* sigma*mu scales the identity ELEMENT of the algebra, which for SOC is
           * e = (1,0,..,0): the centreing term enters the axis coordinate only.
           * A dim-1 R_+ block is its own identity, so it carries the term as is. */
          if(c->cones[k].type==0) for(int i=0;i<kk;i++) c->rhs[o+i]=-Asc[o+i]+sigma*mu-Alr[o+i];
          else { c->rhs[o]=-Asc[o]+sigma*mu-Alr[o]; for(int i=1;i<kk;i++) c->rhs[o+i]=-Asc[o+i]-Alr[o+i]; }
          o+=kk;}}
        if(c->correction)for(int i=0;i<K;i++)c->rhs[i]+=c->correction[i];
        for(int i=0;i<p;i++) c->rhs[K+i]=-rp[i];
        for(int j=0;j<n;j++) c->rhs[K+p+j]=-rd[j];
        if(splu_solve(c->lu,c->rhs)) return -1;
        for(int j=0;j<n;j++)dx[j]=c->rhs[j];
        for(int i=0;i<p;i++)dy[i]=c->rhs[n+i];
        for(int k=0;k<K;k++)dlm[k]=c->rhs[n+p+k];
        sp_row(c->SG,dx,ds,K);
        for(int k=0;k<K;k++) ds[k]+=rg[k];
    }
    return 0;
}

/* condition estimate of an SPD matrix from its Cholesky factor L: ratio of
 * the largest to smallest |diagonal| of L.  Used to decide whether the NT
 * normal equations are safe, or the robust augmented-LU path is needed. */
static double spchol_cond_diag(const SpChol *L){
    double lo=1e300, hi=0.0;
    for(int j=0;j<L->n;j++){
        for(int p=L->Lp[j];p<L->Lp[j+1];p++) if(L->Li[p]==j){double a=fabs(L->Lx[p]); if(a<lo)lo=a; if(a>hi)hi=a; break;}
    }
    return (lo>0.0)?hi/lo:1e300;
}

/**
 * Solves a conic problem using sparse Mehrotra IPM with NT scaling.
 *
 * @param n       [in]  Number of variables.
 * @param p       [in]  Number of equality constraints.
 * @param E       [in]  Equality constraint matrix (p x n, row-major).
 * @param d       [in]  RHS for equality constraints (size p).
 * @param c       [in]  Linear objective coefficients (size n).
 * @param ncones  [in]  Number of cones.
 * @param cones   [in]  Array of cone descriptions (type, nmem, mem[]).
 * @param G       [in]  Cone constraint matrix (K x n, row-major, K = sum nmem).
 * @param h       [in]  RHS for cone constraints (size K).
 * @param tol_gap [in]  Relative gap tolerance.
 * @param tol_feas [in] Feasibility tolerance (primal/dual).
 * @param max_iter [in] Maximum iterations.
 * @param x       [out] Primal solution (size n). Must not be NULL.
 * @param y       [out] Dual for equalities (size p). Must not be NULL.
 * @param lam     [out] Dual for cones (size K). Must not be NULL.
 *
 * @return OPT_OK (0), OPT_MAXITER (1), OPT_MEMORY (2), OPT_SINGULAR (3).
 *
 * @note Same mathematical formulation as socp_solve but uses sparse matrices:
 *       - Builds CSR/CSC of E and G for sparse matrix-vector products.
 *       - Nesterov-Todd (NT) scaling with sparse Cholesky on H = G' Q(w)^-1 G.
 *       - Falls back to sparse augmented LU near cone boundary.
 *       - Uses symmetric normal equations: H dx + E' dy = rhs.
 *       - Results identical to dense socp_solve (verified in T72/T73).
 *       - Falls back to LU if NT scaling ill-conditioned (det < 1e-12).
 *
 *       GMB_NO_NT environment variable forces the LU path.
 */
/* If cone rows expose each variable once, the whole stationarity residual
 * for that variable can be put in its SOC multiplier. Mixing that dual
 * with the interior dual at y=0 restores cone membership. Publish only
 * after checking stationarity, cone membership and the original gap. */
static int socp_restore_dual(const SpMat *E, const SpMat *G, const SocpCone *cones,
                            const int *off, int count, int n, int p, int K,
                            const double *c, const double *d, const double *h,
                            const double *rd, double pobj, double dual_tol,
                            double gap_tol, double *y, double *lam,
                            double *candidate, double *anchor, double *trial_y,
                            double *work, double *residual) {
    double beta = 0.0;
    memset(work, 0, (size_t)n * sizeof(*work));
    for (int k = 0; k < count; k++) {
        int o = off[k], dim = cones[k].nmem;
        if (cones[k].type == 0) {
            for (int i = o; i < o + dim; i++) {
                if (!(lam[i] >= 0.0) || !isfinite(lam[i])) return 0;
                candidate[i] = lam[i];
                anchor[i] = 0.0;
            }
            continue;
        }
        double nt = 0.0, na = 0.0;
        for (int i = o; i < o + dim; i++) {
            int q = G->rp[i];
            if (G->rp[i+1] - q != 1 || G->rv[q] == 0.0) return 0;
            int j = G->ri[q];
            if (work[j] != 0.0) return 0;
            work[j] = 1.0;
            candidate[i] = lam[i] + rd[j] / G->rv[q];
            anchor[i] = c[j] / G->rv[q];
            if (!isfinite(candidate[i]) || !isfinite(anchor[i])) return 0;
            if (i > o) {
                nt += candidate[i] * candidate[i];
                na += anchor[i] * anchor[i];
            }
        }
        nt = sqrt(nt);
        na = sqrt(na);
        double target_margin = candidate[o] - nt;
        double anchor_margin = anchor[o] - na;
        if (!(anchor_margin > 0.0) || !isfinite(target_margin)) return 0;
        /* Concavity of head minus tail norm gives the required mixture.
         * Leave enough margin for evaluating that mixture in double. */
        double roundoff = 8.0 * DBL_EPSILON *
                          fmax(fabs(candidate[o]) + nt, fabs(anchor[o]) + na);
        if (target_margin < roundoff) {
            if (!(anchor_margin > roundoff)) return 0;
            beta = fmax(beta, (roundoff - target_margin) /
                              (anchor_margin - target_margin));
        }
    }
    for (int j = 0; j < n; j++) if (work[j] == 0.0) return 0;
    double keep = 1.0 - beta;
    if (!(keep > 0.0)) return 0;
    for (int i = 0; i < p; i++) trial_y[i] = keep * y[i];
    for (int i = 0; i < K; i++) candidate[i] = keep * candidate[i] + beta * anchor[i];

    double dobj = 0.0;
    for (int i = 0; i < p; i++) dobj -= d[i] * trial_y[i];
    for (int i = 0; i < K; i++) dobj -= h[i] * candidate[i];
    double gap = fabs(pobj - dobj) / (1.0 + fabs(pobj));
    if (!isfinite(gap) || !(gap <= gap_tol)) return 0;

    for (int k = 0; k < count; k++) {
        if (cones[k].type == 0) continue;
        int o = off[k];
        double norm = 0.0;
        for (int i = 1; i < cones[k].nmem; i++)
            norm += candidate[o+i] * candidate[o+i];
        if (!(candidate[o] >= sqrt(norm))) return 0;
    }
    sp_colT(E, trial_y, work, n);
    sp_colT(G, candidate, residual, n);
    for (int j = 0; j < n; j++)
        if (!(fabs(c[j] + work[j] - residual[j]) <= dual_tol)) return 0;
    memcpy(y, trial_y, (size_t)p * sizeof(*y));
    memcpy(lam, candidate, (size_t)K * sizeof(*lam));
    return 1;
}

static int socp_solve_sparse_impl(int n,int p,const double *E,const double *d,const double *c,
                      int ncones,const SocpCone *cones,const double *G,const double *h,
                      double tol_gap,double tol_feas,int max_iter,double *x,double *y,double *lam,
                      int allow_qd,const SocpCsr *Ec,const SocpCsr *Gc,SocpBudget *budget);
int socp_solve_sparse(int n,int p,const double *E,const double *d,const double *c,
                      int ncones,const SocpCone *cones,const double *G,const double *h,
                      double tol_gap,double tol_feas,int max_iter,double *x,double *y,double *lam)
{
    return socp_solve_sparse_impl(n,p,E,d,c,ncones,cones,G,h,tol_gap,tol_feas,max_iter,x,y,lam,1,NULL,NULL,NULL);
}
int socp_solve_sparse_production(int n,int p,const double *E,const double *d,const double *c,
                      int ncones,const SocpCone *cones,const double *G,const double *h,
                      double tol_gap,double tol_feas,int max_iter,double *x,double *y,double *lam)
{
    return socp_solve_sparse_impl(n,p,E,d,c,ncones,cones,G,h,tol_gap,tol_feas,max_iter,x,y,lam,0,NULL,NULL,NULL);
}
int socp_solve_sparse_csr(int n,int p,const SocpCsr *E,const double *d,const double *c,
                      int ncones,const SocpCone *cones,const SocpCsr *G,const double *h,
                      double tol_gap,double tol_feas,int max_iter,double *x,double *y,double *lam,
                      int allow_qd) {
    return socp_solve_sparse_csr_budget(n,p,E,d,c,ncones,cones,G,h,
                                        tol_gap,tol_feas,max_iter,x,y,lam,allow_qd,NULL);
}
/* A private rotated epigraph with a fixed positive axis is a sum of
 * squared affine functions. A child epigraph used positively as one
 * tail of a root contributes the square of its own quadratic. For a
 * child with one tail this is a weighted fourth power. */
enum { EPI_AFFINE_MAX = 4 };
typedef struct {
    int row, alias_block, master;
} EpigraphColumn;
typedef struct {
    int offset, dim, fixed, epi, alias, child;
    double axis;
} EpigraphBlock;
typedef struct {
    int count, col[EPI_AFFINE_MAX], fourth;
    double coef[EPI_AFFINE_MAX], offset, weight;
} EpigraphTerm;
typedef struct {
    int lower_row, upper_row;
    double lower, upper;
} EpigraphBound;
typedef struct {
    const SpMat *E, *G;
    const double *d, *h, *c;
    int n, p, K, orthant, blocks, masters, count;
    double tolerance;
    EpigraphColumn *column;
    EpigraphBlock *block;
    EpigraphTerm *term;
    EpigraphBound *bound;
} EpigraphModel;

static int epigraph_member(EpigraphModel *m, unsigned char *claimed, int j) {
    const SpMat *E = m->E;
    EpigraphColumn *col = m->column+j;
    if (col->row >= 0 || m->c[j] != 0.0 || E->cp[j+1] != E->cp[j]+1 ||
        E->cv[E->cp[j]] != -1.0) return 0;
    int row = E->ci[E->cp[j]];
    if (claimed[row]) return 0;
    claimed[row] = 1;
    col->row = row;
    return 1;
}

static int epigraph_blocks(EpigraphModel *m, const SocpCone *cones) {
    const SpMat *G = m->G, *E = m->E;
    const double rotation = 1.0/sqrt(2.0);
    unsigned char *claimed = calloc((size_t)m->p, 1);
    if (!claimed) return 0;
    int ok = 0, off = m->orthant;
    for (int k = 0; k < m->blocks; k++) {
        int dim = cones[k].nmem;
        if (cones[k].type != 1 || dim < 3 || dim > m->K-off) goto done;
        int t = G->rp[off], r = G->rp[off+1];
        if (r-t != 2 ||
            G->rp[off+2]-r != 2 || m->h[off] != 0.0 || m->h[off+1] != 0.0 ||
            G->rv[t] != rotation || G->rv[t+1] != rotation ||
            G->ri[t] != G->ri[r] || G->ri[t+1] != G->ri[r+1] ||
            fabs(G->rv[r]) != rotation || G->rv[r+1] != -G->rv[r]) goto done;
        int a = G->ri[t], b = G->ri[t+1];
        if (!epigraph_member(m,claimed,a) || !epigraph_member(m,claimed,b)) goto done;
        int ra = m->column[a].row, rb = m->column[b].row;
        if (E->rp[ra+1]-E->rp[ra] != 1) {
            int swap = a; a = b; b = swap;
            swap = ra; ra = rb; rb = swap;
        }
        double axis = -m->d[ra];
        if (E->rp[ra+1]-E->rp[ra] != 1 || !(axis > 0.0) || !isfinite(axis) ||
            E->rp[rb+1]-E->rp[rb] != 2 || m->d[rb] != 0.0) goto done;
        int q = E->rp[rb] + (E->ri[E->rp[rb]] == b);
        int alias = E->ri[q];
        if (E->rv[q] != 1.0 || m->column[alias].alias_block >= 0 ||
            !(m->c[alias] >= 0.0) || !isfinite(m->c[alias])) goto done;
        m->column[alias].alias_block = k;
        m->block[k] = (EpigraphBlock){off,dim,a,b,alias,0,axis};
        for (int i = off+2; i < off+dim; i++) {
            int at = G->rp[i];
            if (G->rp[i+1] != at+1 || G->rv[at] != 1.0 || m->h[i] != 0.0 ||
                !epigraph_member(m,claimed,G->ri[at])) goto done;
        }
        off += dim;
    }
    if (off != m->K) goto done;
    for (int i = 0; i < m->p; i++) if (!claimed[i]) goto done;
    for (int j = 0; j < m->n; j++) {
        EpigraphColumn *v = m->column+j;
        if (v->alias_block >= 0 && v->row >= 0) goto done;
        if (v->row < 0 && v->alias_block < 0) {
            if (m->c[j] != 0.0) goto done;
            v->master = m->masters++;
        }
    }
    ok = m->masters > 0;
done:
    free(claimed);
    return ok;
}

static int epigraph_bounds(EpigraphModel *m) {
    const SpMat *G = m->G;
    for (int j = 0; j < m->masters; j++)
        m->bound[j] = (EpigraphBound){-1,-1,-INFINITY,INFINITY};
    for (int i = 0; i < m->orthant; i++) {
        int at = G->rp[i];
        if (G->rp[i+1] != at+1 || G->rv[at] == 0.0) return 0;
        int j = m->column[G->ri[at]].master;
        if (j < 0) return 0;
        EpigraphBound *b = m->bound+j;
        double value = -m->h[i]/G->rv[at];
        if (!isfinite(value)) return 0;
        if (G->rv[at] > 0.0) {
            if (b->lower_row >= 0) return 0;
            b->lower_row = i;
            b->lower = value;
        } else {
            if (b->upper_row >= 0) return 0;
            b->upper_row = i;
            b->upper = value;
        }
        if (b->lower > b->upper) return 0;
    }
    return 1;
}

/* Returns the private affine definition of a transverse cone coordinate. */
static int epigraph_tail_row(const EpigraphModel *m, int cone_row) {
    return m->column[m->G->ri[m->G->rp[cone_row]]].row;
}

static int epigraph_terms(EpigraphModel *m, EpigraphBlock *b, double weight, int fourth) {
    const SpMat *E = m->E;
    double divisor = 2*b->axis;
    weight /= fourth ? divisor*divisor : divisor;
    if (!(weight > 0.0) || !isfinite(weight)) return 0;
    for (int i = b->offset+2; i < b->offset+b->dim; i++) {
        int row = epigraph_tail_row(m,i);
        int tail = m->G->ri[m->G->rp[i]];
        EpigraphTerm term = {0};
        term.offset = -m->d[row];
        term.weight = weight;
        term.fourth = fourth;
        int child = -1;
        double link = 0.0;
        for (int at = E->rp[row]; at < E->rp[row+1]; at++) {
            int j = E->ri[at];
            if (j == tail) continue;
            EpigraphColumn col = m->column[j];
            if (col.alias_block >= 0) {
                if (E->rp[row+1]-E->rp[row] != 2 || fourth || term.offset != 0.0 ||
                    !(E->rv[at] > 0.0)) return 0;
                child = col.alias_block;
                link = E->rv[at];
            } else {
                if (col.master < 0 || term.count == EPI_AFFINE_MAX) return 0;
                term.col[term.count] = col.master;
                term.coef[term.count++] = E->rv[at];
            }
        }
        if (child < 0) {
            m->term[m->count++] = term;
        } else {
            EpigraphBlock *dep = m->block+child;
            if (dep->child || dep->dim != 3 || m->c[dep->alias] != 0.0) return 0;
            dep->child = 1;
            if (!epigraph_terms(m,dep,weight*link*link,1)) return 0;
        }
    }
    return 1;
}

static double epigraph_value(const EpigraphModel *m, const double *x, double *gradient,
                             double *curvature, double *diagonal) {
    double value = 0.0;
    if (gradient) {
        memset(gradient,0,(size_t)m->masters*sizeof(*gradient));
        memset(diagonal,0,(size_t)m->masters*sizeof(*diagonal));
    }
    for (int i = 0; i < m->count; i++) {
        const EpigraphTerm *t = m->term+i;
        double residual = t->offset;
        for (int j = 0; j < t->count; j++) residual += t->coef[j]*x[t->col[j]];
        double square = residual*residual;
        value += t->weight*square*(t->fourth ? square : 1.0);
        if (gradient) {
            double slope = t->weight*residual*(t->fourth ? 4*square : 2.0);
            double derivative = t->weight*(t->fourth ? 12*square : 2.0);
            curvature[i] = derivative;
            for (int j = 0; j < t->count; j++) {
                int col = t->col[j];
                gradient[col] += slope*t->coef[j];
                diagonal[col] += derivative*t->coef[j]*t->coef[j];
            }
        }
    }
    return value;
}

/* Diagonally preconditioned CG on the free coordinates. Each term updates
 * the Hessian by a nonnegative rank-one matrix. Keep it matrix-free. */
static int epigraph_newton(const EpigraphModel *m, const double *diag, const double *curv,
                           const double *g, const double *x, double *step,
                           double *r, double *s, double *Hs, unsigned char *free_col) {
    int n = m->masters;
    double energy = 0.0, norm = 0.0;
    for (int j = 0; j < n; j++) {
        const EpigraphBound *b = m->bound+j;
        free_col[j] = diag[j] > 0.0 && b->lower < b->upper &&
                      !(x[j] <= b->lower && g[j] >= 0.0) &&
                      !(x[j] >= b->upper && g[j] <= 0.0);
        step[j] = 0.0;
        r[j] = free_col[j] ? -g[j] : 0.0;
        s[j] = free_col[j] ? r[j]/diag[j] : 0.0;
        energy += r[j]*s[j];
        norm = fmax(norm,fabs(r[j]));
    }
    double target = fmax(1e-14,1e-9*norm);
    for (int k = 0; k < 80 && norm > target; k++) {
        memset(Hs,0,(size_t)n*sizeof(*Hs));
        for (int i = 0; i < m->count; i++) {
            const EpigraphTerm *t = m->term+i;
            double inner = 0.0;
            for (int j = 0; j < t->count; j++) inner += t->coef[j]*s[t->col[j]];
            inner *= curv[i];
            for (int j = 0; j < t->count; j++) Hs[t->col[j]] += t->coef[j]*inner;
        }
        double ss = qd_dot(s,Hs,n);
        if (!(ss > 0.0) || !isfinite(ss) || !(energy > 0.0)) return 0;
        double alpha = energy/ss, next = 0.0;
        norm = 0.0;
        for (int j = 0; j < n; j++) if (free_col[j]) {
            step[j] += alpha*s[j];
            r[j] -= alpha*Hs[j];
            norm = fmax(norm,fabs(r[j]));
            next += r[j]*(r[j]/diag[j]);
        }
        double beta = next/energy;
        for (int j = 0; j < n; j++) if (free_col[j]) s[j] = r[j]/diag[j]+beta*s[j];
        energy = next;
    }
    return norm <= target;
}

static double epigraph_clip(double x, const EpigraphBound *b) {
    return fmax(b->lower,fmin(b->upper,x));
}

static int epigraph_optimize(const EpigraphModel *m, double *x, SocpBudget *budget, int maxit) {
    int n = m->masters, ok = 0;
    double *work = malloc(((size_t)7*n+m->count)*sizeof(*work));
    unsigned char *free_col = malloc((size_t)n);
    if (!work || !free_col) goto done;
    double *g = work, *diag = g+n, *step = diag+n, *r = step+n, *s = r+n;
    double *Hs = s+n, *trial = Hs+n, *curv = trial+n;
    for (int j = 0; j < n; j++) x[j] = epigraph_clip(0.0,m->bound+j);
    for (int k = 0; k < maxit && k < 30 && socp_take_iteration(budget); k++) {
        if (primal_cb_iter_on) primal_cb_iter(34);
        double f = epigraph_value(m,x,g,curv,diag), error = 0.0;
        if (!isfinite(f)) break;
        for (int j = 0; j < n; j++) {
            if (!isfinite(g[j])) { error = INFINITY; break; }
            error = fmax(error,fabs(epigraph_clip(x[j]-g[j],m->bound+j)-x[j]));
        }
        if (error <= fmin(1e-12,0.1*m->tolerance)) { ok = 1; break; }
        if (!epigraph_newton(m,diag,curv,g,x,step,r,s,Hs,free_col)) break;
        int accepted = 0;
        for (double a = 1.0; a >= 0x1p-20; a *= .5) {
            double slope = 0.0;
            for (int j = 0; j < n; j++) {
                trial[j] = epigraph_clip(x[j]+a*step[j],m->bound+j);
                slope += g[j]*(trial[j]-x[j]);
            }
            double next = epigraph_value(m,trial,NULL,NULL,NULL);
            if (slope < 0.0 && next <= f+1e-4*slope+16*DBL_EPSILON*(1+fabs(f))) {
                memcpy(x,trial,(size_t)n*sizeof(*x));
                accepted = 1;
                break;
            }
        }
        if (!accepted) break;
    }
done:
    free(work);
    free(free_col);
    return ok;
}

static void epigraph_primal_block(const EpigraphModel *m, const EpigraphBlock *b, double *x) {
    x[b->fixed] = b->axis;
    double norm = 0.0;
    for (int i = b->offset+2; i < b->offset+b->dim; i++) {
        int j = m->G->ri[m->G->rp[i]], row = m->column[j].row;
        double value = -m->d[row];
        for (int q = m->E->rp[row]; q < m->E->rp[row+1]; q++)
            if (m->E->ri[q] != j) value += m->E->rv[q]*x[m->E->ri[q]];
        x[j] = value;
        norm += value*value;
    }
    x[b->alias] = x[b->epi] = norm/(2*b->axis);
}

static void epigraph_dual_block(const EpigraphModel *m, const EpigraphBlock *b,
                                const double *x, double *y, double *lambda, double *cost) {
    double g = cost[b->alias], ratio = g/b->axis;
    double axial = ratio*x[b->epi], rotation = 1.0/sqrt(2.0);
    y[m->column[b->epi].row] = -g;
    y[m->column[b->fixed].row] = -axial;
    lambda[b->offset] = rotation*(g+axial);
    int r = m->G->rp[b->offset+1];
    lambda[b->offset+1] = m->G->rv[r]*(m->G->ri[r] == b->fixed ? axial-g : g-axial);
    for (int i = b->offset+2; i < b->offset+b->dim; i++) {
        int j = m->G->ri[m->G->rp[i]], row = m->column[j].row;
        y[row] = ratio*x[j];
        lambda[i] = -y[row];
        for (int q = m->E->rp[row]; q < m->E->rp[row+1]; q++)
            if (m->E->ri[q] != j) cost[m->E->ri[q]] += m->E->rv[q]*y[row];
    }
}

static int epigraph_recover(const EpigraphModel *m, const double *base,
                            double *x, double *y, double *lambda, double gap_tol) {
    double *work = malloc(((size_t)4*m->n+2*(size_t)m->p+2*(size_t)m->K)*sizeof(*work));
    if (!work) return 0;
    double *primal = work, *dual = primal+m->n, *cone = dual+m->p;
    double *cost = cone+m->K, *et = cost+m->n, *gt = et+m->n;
    double *eq = gt+m->n, *slack = eq+m->p;
    memcpy(cost,m->c,(size_t)m->n*sizeof(*cost));
    memset(primal,0,(size_t)m->n*sizeof(*primal));
    memset(cone,0,(size_t)m->K*sizeof(*cone));
    for (int j = 0; j < m->n; j++)
        if (m->column[j].master >= 0) primal[j] = base[m->column[j].master];
    for (int child = 1; child >= 0; child--)
        for (int k = 0; k < m->blocks; k++) if (m->block[k].child == child)
            epigraph_primal_block(m,m->block+k,primal);
    for (int child = 0; child <= 1; child++)
        for (int k = 0; k < m->blocks; k++) if (m->block[k].child == child)
            epigraph_dual_block(m,m->block+k,primal,dual,cone,cost);
    for (int j = 0; j < m->n; j++) if (m->column[j].master >= 0) {
        const EpigraphBound *b = m->bound+m->column[j].master;
        int row = cost[j] >= 0.0 && primal[j] == b->lower ? b->lower_row :
                  cost[j] <= 0.0 && primal[j] == b->upper ? b->upper_row : -1;
        if (row >= 0) cone[row] = cost[j]/m->G->rv[m->G->rp[row]];
    }

    /* Check the reconstructed point in the unscaled affine system. The
     * projected gradient in the reduced model is used only to stop Newton. */
    sp_row(m->E,primal,eq,m->p);
    sp_row(m->G,primal,slack,m->K);
    sp_colT(m->E,dual,et,m->n);
    sp_colT(m->G,cone,gt,m->n);
    double tf = m->tolerance, pobj = 0.0, dobj = 0.0, row_product = 0.0;
    int ok = 1;
    for (int j = 0; j < m->n && ok; j++) {
        double scale = 1+fmax(fabs(et[j]),fabs(gt[j]));
        ok = isfinite(primal[j]) && isfinite(scale) &&
             fabs(m->c[j]+et[j]-gt[j]) <= tf*scale;
        pobj += m->c[j]*primal[j];
    }
    for (int i = 0; i < m->p && ok; i++) {
        double residual = eq[i]-m->d[i];
        ok = fabs(residual) <= tf*(1+fabs(m->d[i]));
        row_product -= residual*dual[i];
        dobj -= m->d[i]*dual[i];
    }
    for (int i = 0; i < m->K && ok; i++) {
        slack[i] += m->h[i];
        ok = isfinite(slack[i]) && isfinite(cone[i]);
        dobj -= m->h[i]*cone[i];
    }
    for (int i = 0; i < m->orthant && ok; i++) {
        ok = slack[i] >= -tf*(1+fabs(m->h[i])) && cone[i] >= 0.0;
        row_product += slack[i]*cone[i];
    }
    for (int k = 0; k < m->blocks && ok; k++) {
        const EpigraphBlock *b = m->block+k;
        int o = b->offset;
        double primal_tail = 0.0, dual_tail = 0.0;
        for (int i = o+1; i < o+b->dim; i++) {
            primal_tail = hypot(primal_tail,slack[i]);
            dual_tail = hypot(dual_tail,cone[i]);
        }
        ok = primal_tail-slack[o] <= tf*(1+primal_tail) &&
             dual_tail-cone[o] <= tf*(1+dual_tail);
    }
    double scale = 1+fmin(fabs(pobj),fabs(dobj)), gap = pobj-dobj;
    ok = ok && isfinite(gap) && fabs(gap) <= gap_tol*scale &&
         fmax(fabs(row_product),fabs(gap-row_product)) <= gap_tol*scale;
    if (ok) {
        memcpy(x,primal,(size_t)m->n*sizeof(*x));
        memcpy(y,dual,(size_t)m->p*sizeof(*y));
        memcpy(lambda,cone,(size_t)m->K*sizeof(*lambda));
    }
    free(work);
    return ok;
}

int socp_reduce_epigraphs(int n,int p,const SocpCsr *E,const double *d,const double *c,
                                 int nc,const SocpCone *cones,const SocpCsr *G,const double *h,
                                 double tg,double tf,int maxit,double *x,double *y,double *lm,
                                 SocpBudget *budget) {
    if (n < 1 || p < 1 || nc < 2 || maxit < 2 || cones[0].type != 0 ||
        cones[0].nmem < 0 || cones[0].nmem > G->rows ||
        p != G->rows-cones[0].nmem) return 0;
    SpMat es = {0}, gs = {0};
    EpigraphModel m = {.E=&es,.G=&gs,.d=d,.h=h,.c=c,.n=n,.p=p,.K=G->rows,
                       .orthant=cones[0].nmem,.blocks=nc-1,.tolerance=tf};
    double *master = NULL;
    int ok = 0;
    if (spmat_init_csr(&es,E,p,n) || spmat_init_csr(&gs,G,G->rows,n)) goto done;
    m.column = malloc((size_t)n*sizeof(*m.column));
    m.block = malloc((size_t)m.blocks*sizeof(*m.block));
    if (!m.column || !m.block) goto done;
    for (int j = 0; j < n; j++) m.column[j] = (EpigraphColumn){-1,-1,-1};
    if (!epigraph_blocks(&m,cones+1)) goto done;
    m.bound = malloc((size_t)m.masters*sizeof(*m.bound));
    m.term = malloc((size_t)m.K*sizeof(*m.term));
    master = malloc((size_t)m.masters*sizeof(*master));
    if (!m.bound || !m.term || !master || !epigraph_bounds(&m)) goto done;
    for (int k = 0; k < m.blocks; k++) {
        double cost = c[m.block[k].alias];
        if (cost > 0.0 && !epigraph_terms(&m,m.block+k,cost,0)) goto done;
    }
    for (int k = 0; k < m.blocks; k++)
        if (c[m.block[k].alias] == 0.0 && !m.block[k].child) goto done;
    ok = epigraph_optimize(&m,master,budget,maxit) &&
         epigraph_recover(&m,master,x,y,lm,tg);
    if (ok && getenv("GMB_DBG"))
        fprintf(stderr,"  [route] rotated epigraph reduction masters=%d terms=%d\n",m.masters,m.count);
done:
    free(master);
    free(m.column);
    free(m.block);
    free(m.term);
    free(m.bound);
    spmat_free(&es);
    spmat_free(&gs);
    return ok;
}

int socp_solve_sparse_csr_budget(int n,int p,const SocpCsr *E,const double *d,const double *c,
                      int ncones,const SocpCone *cones,const SocpCsr *G,const double *h,
                      double tol_gap,double tol_feas,int max_iter,double *x,double *y,double *lam,
                      int allow_qd, SocpBudget *budget) {
    if(!E||!G)return OPT_MAXITER;
    int experimental = allow_qd && getenv("GMB_SOCP_LDL_WIDE") != NULL;
    /* Fixed-axis epigraphs can be eliminated regardless of cone width.
     * Only the bordered KKT needs a large Lorentz block. */
    if(experimental && socp_reduce_epigraphs(n,p,E,d,c,ncones,cones,G,h,
                                            tol_gap,tol_feas,max_iter,x,y,lam,budget)) return OPT_OK;
    /* Homogeneous models made of reflected pairs of three-dimensional Lorentz
     * cones: a path-following barrier on a condensed Newton system, with the
     * dual rebuilt on the active face.  It declines (OPT_SINGULAR) at once
     * when the structure is absent and the generic path below takes over. */
    if(experimental && p>=1000 && (size_t)n+p+G->rows>=100000) {
        int paired=socp_solve_paired_csr(E,d,c,ncones,cones,G,h,tol_gap,tol_feas,max_iter,x,y,lam,budget);
        if(paired==OPT_OK)return OPT_OK;
    }
    int wide=0;
    if(experimental && p>=1000 && (size_t)n+p+G->rows>=100000) {
        for(int k=0;k<ncones;k++) if(cones[k].type!=0 && cones[k].nmem>NT_MAXK) wide++;
    }
    if(!wide) {
        /* Large models take the symmetric KKT with the large-matrix ordering
         * (the dense-row-safe quotient order) even without wide cones. */
        int mode=experimental&&p>=1000&&(size_t)n+p+G->rows>=100000?2:allow_qd;
        return socp_solve_sparse_impl(n,p,NULL,d,c,ncones,cones,NULL,h,
                                      tol_gap,tol_feas,max_iter,x,y,lam,mode,E,G,budget);
    }
    SocpCsr scaled=*G;
    const int nnz=G->ptr[G->rows];
    scaled.val=malloc((size_t)nnz*sizeof(*scaled.val));
    double *b=malloc((size_t)G->rows*sizeof(*b));
    if(!scaled.val||!b){free(scaled.val);free(b);return OPT_MEMORY;}
    for(int k=0,off=0;k<ncones;off+=cones[k++].nmem) {
        int dim=cones[k].nmem;
        double scale=cones[k].type!=0&&dim>NT_MAXK ? 1/sqrt((double)dim) : 1;
        for(int i=off;i<off+dim;i++) {
            b[i]=h[i]*scale;
            for(int j=G->ptr[i];j<G->ptr[i+1];j++)scaled.val[j]=G->val[j]*scale;
        }
    }
    int rc=socp_solve_sparse_impl(n,p,NULL,d,c,ncones,cones,NULL,b,
                                  tol_gap,tol_feas,max_iter,x,y,lam,2,E,&scaled,budget);
    if(rc==OPT_OK)for(int k=0,off=0;k<ncones;off+=cones[k++].nmem) {
        int dim=cones[k].nmem;
        if(cones[k].type!=0&&dim>NT_MAXK) {
            double scale=1/sqrt((double)dim);
            for(int i=off;i<off+dim;i++)lam[i]*=scale;
        }
    }
    free(scaled.val);free(b);return rc;
}
/* Polish an already solved model by projecting near-active singleton
 * sides and recovering their private zero-cost affine cone copies. */
static double qd_complementarity(const SpMat *E,const SpMat *G,const double *d,const double *h,
                                const double *x,const double *y,const double *lam,
                                int p,int K,int orthant,double pgap,double *eq,double *slack) {
    sp_row(E,x,eq,p);
    sp_row(G,x,slack,K);
    double dot=0,spill=0;
    for(int i=0;i<p;i++) qd_accumulate(&dot,&spill,-y[i],eq[i]-d[i]);
    for(int i=0;i<orthant;i++) qd_accumulate(&dot,&spill,lam[i],slack[i]+h[i]);
    dot+=spill;
    return fmax(fabs(dot),fabs(pgap-dot));
}

static int qd_polish_active(const SpMat *E,const SpMat *G,int n,int p,
                            const double *d,const double *h,const double *c,
                            int nc,const SocpCone *cones,double *x,const double *y,
                            const double *lam,double tf,double tg,double *trial,
                            double *eq,double *slack) {
    if(nc<=0)return 0;
    const int orthant=cones[0].type==0 ? cones[0].nmem : 0;
    int K=0;
    for(int k=0;k<nc;k++)K+=cones[k].nmem;
    double pobj=0,dobj=0;
    for(int j=0;j<n;j++)pobj+=c[j]*x[j];
    for(int i=0;i<p;i++)dobj-=d[i]*y[i];
    for(int i=0;i<K;i++)dobj-=h[i]*lam[i];
    double pgap=pobj-dobj, scale=1+fmax(fabs(pobj),fabs(dobj));
    double before=qd_complementarity(E,G,d,h,x,y,lam,p,K,orthant,pgap,eq,slack);
    if(before<=tg*scale)return 1;
    unsigned char *kind=calloc((size_t)n,1);
    if(!kind)return 0;
    memcpy(trial,x,(size_t)n*sizeof(*trial));
    int snapped=0;
    for(int i=0;i<orthant;i++) {
        int start=G->rp[i];
        if(G->rp[i+1]!=start+1||lam[i]<=1e-7)continue;
        int j=G->ri[start];
        if(c[j]!=0||fabs(slack[i]+h[i])>tf*(1+fabs(h[i])))continue;
        if(kind[j]){free(kind);return 0;}
        trial[j]=-h[i]/G->rv[start];
        kind[j]=1;
        snapped++;
    }
    if(!snapped){free(kind);return 0;}
    /* A copy may appear in several cone rows, as the two heads of a
     * rotated cone do, but must occur in only one equality. */
    for(int j=0;j<n;j++) {
        int at=E->cp[j];
        if(kind[j]||c[j]!=0||E->cp[j+1]!=at+1||G->cp[j]==G->cp[j+1])continue;
        int cone_only=1;
        for(int k=G->cp[j];k<G->cp[j+1];k++)if(G->ci[k]<orthant)cone_only=0;
        if(cone_only)kind[j]=2;
    }
    for(int i=0;i<p;i++) {
        int col=-1;
        double coef=0,sum=0;
        for(int at=E->rp[i];at<E->rp[i+1];at++) {
            int j=E->ri[at];
            if(kind[j]==2) {
                if(col>=0){col=-1;break;}
                col=j;coef=E->rv[at];
            } else sum+=E->rv[at]*trial[j];
        }
        if(col>=0)trial[col]=(d[i]-sum)/coef;
    }
    double after=qd_complementarity(E,G,d,h,trial,y,lam,p,K,orthant,pgap,eq,slack);
    int ok=isfinite(after)&&after<before&&after<=tg*scale;
    for(int i=0;i<p&&ok;i++)ok=isfinite(eq[i])&&fabs(eq[i]-d[i])<=tf*(1+fabs(d[i]));
    for(int k=0,off=0;k<nc&&ok;off+=cones[k++].nmem) {
        int dim=cones[k].nmem;
        if(cones[k].type==0) {
            for(int i=off;i<off+dim&&ok;i++)
                ok=isfinite(slack[i])&&slack[i]+h[i]>=-tf*(1+fabs(h[i]));
        } else {
            double radius=0;
            for(int i=1;i<dim;i++)radius=hypot(radius,slack[off+i]+h[off+i]);
            double head=slack[off]+h[off];
            ok=isfinite(radius)&&isfinite(head)&&radius-head<=tf*(1+fmax(radius,fabs(head)));
        }
    }
    if(ok)memcpy(x,trial,(size_t)n*sizeof(*x));
    if(getenv("GMB_DBG_NT"))fprintf(stderr,"socp QD active polish snapped=%d comp %.8g -> %.8g accepted=%d\n",
                                  snapped,before/scale,after/scale,ok);
    free(kind);
    return ok;
}

/* Project an affine starting point with an identity cone metric, then
 * move the two cone vectors into the interior. Reuse the symbolic factors. */
static int socp_qd_start(SocpKkt *qd, int n, int p, int K, const double *d,
                         const double *c, const SpMat *G, const double *h,
                         int nc, const SocpCone *cones, const size_t *offset, double *blocks,
                         double *rhs, double *x, double *y, double *s, double *lam,
                         double *trial_x, double *trial_s) {
    for (int k = 0; k < nc; k++) {
        int dim = cones[k].nmem, diagonal = cones[k].type == 0;
        double *block = blocks+offset[k];
        for (size_t i = 0; i < offset[k+1]-offset[k]; i++) block[i] = 0.0;
        for (int i = 0; i < dim; i++) block[diagonal||dim>NT_MAXK?i:i*(dim+1)] = 1.0;
    }
    if (socp_kkt_update_packed(qd,blocks,offset)) return 0;
    memset(rhs,0,(size_t)n*sizeof(*rhs));
    memcpy(rhs+n,d,(size_t)p*sizeof(*rhs));
    memcpy(rhs+n+p,h,(size_t)K*sizeof(*rhs));
    if (socp_kkt_solve(qd,rhs)) return 0;
    memcpy(trial_x,rhs,(size_t)n*sizeof(*rhs));
    sp_row(G,trial_x,trial_s,K);
    for (int i = 0; i < K; i++) trial_s[i] += h[i];
    for (int i = 0; i < n; i++) rhs[i] = -c[i];
    memset(rhs+n,0,(size_t)(p+K)*sizeof(*rhs));
    if (socp_kkt_solve(qd,rhs)) return 0;

    double margin[2] = {0.1,0.1};
    if (qd->start_shift > 0) {
        /* Data of very different scales: a fixed margin leaves blocks on the
         * boundary and the first ratio tests allow steps of about 1e-4. */
        margin[0] = fmax(0.1,qd->start_shift*maxabs(trial_s,K));
        margin[1] = fmax(0.1,qd->start_shift*maxabs(rhs+n+p,K));
    }
    for (int k = 0, off = 0; k < nc; off += cones[k++].nmem) {
        int dim = cones[k].nmem;
        for (int side = 0; side < 2; side++) {
            double *v = (side ? rhs+n+p : trial_s)+off;
            double m = margin[side];
            if (cones[k].type == 0) {
                for (int i = 0; i < dim; i++) v[i] = fmax(v[i],m);
            } else {
                double norm = 0.0;
                for (int i = 1; i < dim; i++) norm = hypot(norm,v[i]);
                v[0] = fmax(v[0],norm+m);
            }
        }
    }
    memcpy(x,trial_x,(size_t)n*sizeof(*x));
    memcpy(y,rhs+n,(size_t)p*sizeof(*y));
    memcpy(s,trial_s,(size_t)K*sizeof(*s));
    memcpy(lam,rhs+n+p,(size_t)K*sizeof(*lam));
    return 1;
}

static int socp_solve_sparse_impl(int n,int p,const double *E,const double *d,const double *c,
                      int ncones,const SocpCone *cones,const double *G,const double *h,
                      double tol_gap,double tol_feas,int max_iter,double *x,double *y,double *lam,
                      int allow_qd,const SocpCsr *Ec,const SocpCsr *Gc,SocpBudget *budget)
{
    if(n<0||p<0||ncones<0) return OPT_MAXITER;
    int K=0; for(int k=0;k<ncones;k++) K+=cones[k].nmem;
    int N=n+p+K; if(N==0) return OPT_OK;
    SpMat SE,SG; memset(&SE,0,sizeof(SE)); memset(&SG,0,sizeof(SG));
    if((Ec?spmat_init_csr(&SE,Ec,p,n):spmat_init(&SE,E,p,n))||
       (Gc?spmat_init_csr(&SG,Gc,K,n):spmat_init(&SG,G,K,n))) {
        spmat_free(&SE);spmat_free(&SG);return OPT_MEMORY;
    }
    int *off=(int*)malloc((size_t)(ncones>0?ncones:1)*sizeof(int));
    double *xs=(double*)calloc((size_t)(n>0?n:1),sizeof(double)),*ys=(double*)calloc((size_t)(p>0?p:1),sizeof(double));
    double *s=(double*)malloc((size_t)(K>0?K:1)*sizeof(double)),*lm=(double*)malloc((size_t)(K>0?K:1)*sizeof(double));
    double *rd=(double*)malloc((size_t)(n>0?n:1)*sizeof(double)),*rp=(double*)malloc((size_t)(p>0?p:1)*sizeof(double));
    double *rg=(double*)malloc((size_t)(K>0?K:1)*sizeof(double)),*Asc=(double*)malloc((size_t)(K>0?K:1)*sizeof(double));
    double *Alr=(double*)malloc((size_t)(K>0?K:1)*sizeof(double)),*rhs=(double*)malloc((size_t)(N>0?N:1)*sizeof(double));
    double *dx=(double*)malloc((size_t)(n>0?n:1)*sizeof(double)),*dy=(double*)malloc((size_t)(p>0?p:1)*sizeof(double));
    double *ds=(double*)malloc((size_t)(K>0?K:1)*sizeof(double)),*dlm=(double*)malloc((size_t)(K>0?K:1)*sizeof(double));
    double *dxa=(double*)malloc((size_t)(n>0?n:1)*sizeof(double)),*dya=(double*)malloc((size_t)(p>0?p:1)*sizeof(double));
    double *dsa=(double*)malloc((size_t)(K>0?K:1)*sizeof(double)),*dlma=(double*)malloc((size_t)(K>0?K:1)*sizeof(double));
    double *t1=(double*)malloc((size_t)(n>0?n:1)*sizeof(double));
    double *wacc=(double*)calloc((size_t)(n>0?n:1),sizeof(double));
    int *wst=(int*)calloc((size_t)(n>0?n:1),sizeof(int)); int *wtouch=(int*)malloc((size_t)(n>0?n:1)*sizeof(int));
    /* NT (Nesterov-Todd) scratch: per-cone Q(w)^{-1} blocks, s^{-1}, scaling
     * point, Z = H^{-1}E', dense solve buffers, plus a triplet list for S. */
    const int large_qd = allow_qd == 2;
    /* Q(w)^{-1} of an R_+ block is diagonal, so it keeps only its kk diagonal
     * entries; a SOC block is kk x kk.  A K x maxk array stored every R_+
     * block densely: the tangent cuts of primal_conicopt.c live in one R_+
     * block that grows by one row per cone per round, and with 120 exp cones
     * that array alone reached 346 MB, reallocated larger every round (8.8 GB
     * of peak RSS, attempts.md F85). */
    size_t *qoff=(size_t*)malloc((size_t)(ncones+1)*sizeof(size_t));
    if(qoff){qoff[0]=0;for(int k=0;k<ncones;k++){size_t kk=(size_t)cones[k].nmem;
        size_t size=cones[k].type==0 ? kk : large_qd&&kk>NT_MAXK ? 3*kk : kk*kk;
        qoff[k+1]=qoff[k]+size;}}
    double *Qwi=qoff?(double*)malloc((qoff[ncones]>0?qoff[ncones]:1)*sizeof(double)):NULL;
    double *sinv=(double*)malloc((size_t)(K>0?K:1)*sizeof(double));
    double *correction=(double*)malloc((size_t)(K>0?K:1)*sizeof(double));
    double *wnt=(double*)malloc((size_t)(K>0?K:1)*sizeof(double));
    double *Znt=NULL;   /* Only the normal equations use the dense equality workspace. */
    double *nb1=(double*)malloc((size_t)(n>0?n:1)*sizeof(double));
    double *nb2=(double*)malloc((size_t)(p>0?p:1)*sizeof(double));
    Tri3 stri={0};
    Tri3 tri={0};
    int memok=off&&xs&&ys&&s&&lm&&rd&&rp&&rg&&Asc&&Alr&&rhs&&dx&&dy&&ds&&dlm&&dxa&&dya&&dsa&&dlma&&t1&&wacc&&wst&&wtouch&&Qwi&&sinv&&wnt&&nb1&&nb2&&correction;
    /* The NT normal-equation matrix H = G'Q(w)^{-1}G changes with the iterate
     * only through the VALUES of Q(w) -- its sparsity is fixed (measured: the
     * ordered CSC of H is byte-identical from the second iteration on, on every
     * benchmark cone family).  So the AMD ordering is computed once and reused
     * while the pattern is unchanged, instead of once per iteration. */
    int status=OPT_MAXITER, stamp=1; int *luperm=NULL;
    int *Hperm=NULL,*Hpat=NULL; int Hpatn=-1;
    SocpKkt *qd=NULL;
    double *Qw=NULL;
    int qd_enabled=large_qd || (allow_qd&&getenv("GMB_SOCP_LDL")!=NULL);
    if(!memok){status=OPT_MEMORY;goto done;}
    for(int k=0;k<ncones;k++)
        if(!large_qd&&cones[k].type!=0&&cones[k].nmem>NT_MAXK) qd_enabled=0;
    if(qd_enabled){
        qd=socp_kkt_create_sp(n,p,&SE,ncones,cones,&SG,large_qd,0);
        if(qd&&large_qd) {
            /* Large models whose cones are all small: a shift the factor can
             * always take, a solve tolerance that keeps the dual residual
             * moving, and a starting point scaled to the data. */
            int small_cones=1;
            for(int k=0;k<ncones;k++) if(cones[k].type!=0&&cones[k].nmem>NT_MAXK) small_cones=0;
            if(small_cones){qd->regularization=1e-8;qd->forcing=2e-8;qd->start_shift=0.1;}
        }
        if(qd) Qw=malloc((qoff[ncones]>0?qoff[ncones]:1)*sizeof(*Qw));
        if(!qd||!Qw) qd_enabled=0; /* existing engine remains available */
    }
    {int o=0;for(int k=0;k<ncones;k++){off[k]=o;o+=cones[k].nmem;}}
    {int o=0;for(int k=0;k<ncones;k++){if(cones[k].type==0)for(int i=0;i<cones[k].nmem;i++){s[o+i]=1.0;lm[o+i]=1.0;}
        else{s[o]=1.0;lm[o]=1.0;for(int i=1;i<cones[k].nmem;i++){s[o+i]=0.0;lm[o+i]=0.0;}}o+=cones[k].nmem;}}
    double dnorm=1,hnorm=1,cnorm=1;
    for(int i=0;i<p;i++){double a=fabs(d[i]);if(a>dnorm)dnorm=a;}
    for(int k=0;k<K;k++){double a=fabs(h[k]);if(a>hnorm)hnorm=a;}
    for(int j=0;j<n;j++){double a=fabs(c[j]);if(a>cnorm)cnorm=a;}
    /* A rotated cone with one fixed axial member has two opposite
     * affine offsets and one shared free coordinate. Match that shape,
     * seed its free coordinate at the objective's scale, then require
     * strict feasibility of the complete slack before using the start. */
    if (p == 0 && ncones > 1) {
        int started = 0, interior = 1;
        for (int k = 0; k < ncones; k++) {
            int o = off[k], kk = cones[k].nmem;
            if (cones[k].type == 0 || kk < 3) continue;
            int a = SG.rp[o], b = SG.rp[o+1];
            if (b-a != 1 || SG.rp[o+2]-b != 1 || SG.ri[a] != SG.ri[b] ||
                SG.rv[a] != fabs(SG.rv[b]) || SG.rv[a] <= 0.0 ||
                h[o] <= 0.0 || h[o+1] != -copysign(h[o], SG.rv[b])) continue;
            double seed = h[o] / SG.rv[a];
            double transverse = 0.0;
            int axial = SG.ri[a];
            for (int i = 2; i < kk; i++) {
                int q = SG.rp[o+i];
                if (SG.rp[o+i+1]-q != 1 || SG.rv[q] == 0.0) continue;
                transverse = hypot(transverse,c[SG.ri[q]] / SG.rv[q]);
            }
            if (c[axial] > 0.0) {
                double ratio = transverse / c[axial];
                seed *= fmax(1.0,0.5*ratio*ratio);
            }
            if (isfinite(seed) && seed > 0.0) {
                xs[SG.ri[a]] = seed;
                started = 1;
            }
        }
        if (started) {
            sp_row(&SG,xs,rg,K);
            for (int i = 0; i < K; i++) rg[i] += h[i];
            for (int k = 0; interior && k < ncones; k++) {
                int o = off[k], kk = cones[k].nmem;
                if (cones[k].type == 0) {
                    for (int i = 0; interior && i < kk; i++)
                        interior = rg[o+i] > 0.0 && isfinite(rg[o+i]);
                } else {
                    double norm = 0.0;
                    for (int i = 1; i < kk; i++) norm = hypot(norm, rg[o+i]);
                    interior = rg[o] > norm && isfinite(rg[o]);
                }
            }
            if (interior) memcpy(s,rg,(size_t)K*sizeof(*s));
            else memset(xs,0,(size_t)n*sizeof(*xs));
        }
    }
    if (large_qd && qd_enabled) {
        int started = socp_qd_start(qd,n,p,K,d,c,&SG,h,ncones,cones,qoff,Qw,
                                    rhs,xs,ys,s,lm,dxa,rg);
        if(getenv("GMB_DBG_NT")) fprintf(stderr,"socp QD start: %d\n",started);
    }
    int barrier_terms = K;
    if (large_qd && qd_enabled) {
        barrier_terms = 0;
        for (int k = 0; k < ncones; k++)
            barrier_terms += cones[k].type == 0 ? cones[k].nmem : 1;
    }
    int no_progress=0, blocked=0, recoveries=0;
    for(int it=0;it<max_iter;it++){
        if (!socp_take_iteration(budget)) break;
        if(primal_cb_iter_on) primal_cb_iter(34);
        if(p>0){sp_row(&SE,xs,rp,p);for(int i=0;i<p;i++)rp[i]-=d[i];}
        sp_row(&SG,xs,rg,K);for(int k=0;k<K;k++)rg[k]+=h[k]-s[k];
        for(int j=0;j<n;j++)rd[j]=c[j];
        sp_colT(&SE,ys,t1,n);for(int j=0;j<n;j++)rd[j]+=t1[j];
        sp_colT(&SG,lm,t1,n);for(int j=0;j<n;j++)rd[j]-=t1[j];
        double mu=0;for(int k=0;k<K;k++)mu+=s[k]*lm[k];mu/=(double)(barrier_terms>0?barrier_terms:1);
        {int o=0;for(int k=0;k<ncones;k++){if(cones[k].type==0)for(int i=0;i<cones[k].nmem;i++)Asc[o+i]=s[o+i]*lm[o+i];
            else arrow_mul(&s[o],&lm[o],cones[k].nmem,&Asc[o]);
            o+=cones[k].nmem;}}
        {int o=0;for(int k=0;k<ncones;k++){if(cones[k].type==0)for(int i=0;i<cones[k].nmem;i++)Alr[o+i]=lm[o+i]*rg[o+i];
            else arrow_mul(&lm[o],&rg[o],cones[k].nmem,&Alr[o]);
            o+=cones[k].nmem;}}
        double pobj=0;for(int j=0;j<n;j++)pobj+=c[j]*xs[j];
        double dobj=0;for(int i=0;i<p;i++)dobj-=d[i]*ys[i];for(int k=0;k<K;k++)dobj-=h[k]*lm[k];
        double feas_p=maxabs(rp,p)/dnorm;if(K){double a=maxabs(rg,K)/hnorm;if(a>feas_p)feas_p=a;}
        double feas_d=maxabs(rd,n)/cnorm;double gap=fabs(pobj-dobj)/(1.0+fabs(pobj));
        if(getenv("GMB_DBG")&&(large_qd||it%10==0||feas_p<=tol_feas))
            fprintf(stderr,"socp_sp it=%d feas_p=%.3g feas_d=%.3g gap=%.3g mu=%.3g\n",it,feas_p,feas_d,gap,mu);
        if(feas_p<=tol_feas&&feas_d<=tol_feas&&gap<=tol_gap) {
            /* A gap alone can hide cancellation between the two
             * complementary products. Keep iterating if the isolated
             * postsolve scratch point cannot meet the same tolerance. */
            if(!large_qd || !qd_enabled ||
               qd_polish_active(&SE,&SG,n,p,d,h,c,ncones,cones,xs,ys,lm,
                                tol_feas,tol_gap,dxa,dya,dsa)) {
                status=OPT_OK;
                break;
            }
        }
        if (!qd_enabled && it > 0 && p > 0 && feas_p <= tol_feas &&
            feas_d <= 8.0 * tol_feas && gap <= tol_gap &&
            socp_restore_dual(&SE, &SG, cones, off, ncones, n, p, K, c, d, h,
                              rd, pobj, tol_feas * cnorm, tol_gap, ys, lm,
                              dlm, ds, dy, t1, dx)) {
            if (getenv("GMB_DBG")) fprintf(stderr,"socp_sp it=%d restored dual\n",it);
            status = OPT_OK;
            break;
        }

        /* ---- choose direction: NT (symmetric, sparse Cholesky) with an
         * augmented sparse-LU fallback near the cone boundary ---- */
        int use_nt = (n>0) && !getenv("GMB_NO_NT");
        int use_qd=0;
        if(use_nt&&qd_enabled){
            int ok=1, o=0;
            for(int k=0;k<ncones&&ok;k++){
                int kk=cones[k].nmem; double *block=Qw+qoff[k];
                if(cones[k].type==0){
                    for(int i=0;i<kk;i++){
                        if(!(s[o+i]>1e-300)||!(lm[o+i]>1e-300)){ok=0;break;}
                        block[i]=s[o+i]/lm[o+i];sinv[o+i]=1.0/s[o+i];
                        if(large_qd) wnt[o+i]=sqrt(block[i]);
                    }
                } else {
                    if(large_qd) ok=nt_qd_metric(s+o,lm+o,kk,wnt+o,block,sinv+o)==0;
                    else {
                        ok=nt_setup(s+o,lm+o,kk,wnt+o,NULL,sinv+o)==0;
                        if(ok) nt_Qmat(wnt+o,kk,block);
                    }
                }
                if(!ok) break;
                for(size_t i=0;i<qoff[k+1]-qoff[k];i++)if(!isfinite(block[i]))ok=0;
                for(int i=0;i<kk;i++)if(!isfinite(sinv[o+i]))ok=0;
                o+=kk;
            }
            if(ok)use_qd=socp_kkt_update_packed(qd,Qw,qoff)==0;
            if(!use_qd && getenv("GMB_DBG_NT")) fprintf(stderr,"socp QD %s refused iteration %d\n",ok?"factor":"metric",it);
        }
        if(large_qd&&qd_enabled&&!use_qd){status=OPT_SINGULAR;goto done;}
        if(use_nt&&!use_qd&&p>0&&!Znt){
            if(n>0 && (size_t)p<=SIZE_MAX/sizeof(*Znt)/(size_t)n)
                Znt=malloc((size_t)n*p*sizeof(*Znt));
            if(!Znt) use_nt=0;
        }
        if(use_nt&&!use_qd){
            int o=0;
            for(int k=0;k<ncones&&use_nt;k++){int kk=cones[k].nmem;
                double amax=0.0;
                if(cones[k].type==0){
                    double *blk=Qwi+qoff[k];
                    for(int i=0;i<kk;i++){
                        if(s[o+i]<=1e-300||lm[o+i]<=1e-300){use_nt=0;break;}
                        wnt[o+i]=sqrt(s[o+i]/lm[o+i]);
                        double q=lm[o+i]/s[o+i]; blk[i]=q;
                        sinv[o+i]=1.0/s[o+i];
                        if(fabs(q)>amax)amax=fabs(q);
                        if(fabs(sinv[o+i])>amax)amax=fabs(sinv[o+i]);
                    }
                } else {
                    if(nt_setup(&s[o],&lm[o],kk,&wnt[o],Qwi+qoff[k],&sinv[o])){use_nt=0;break;}
                    for(int z=0;z<kk*kk;z++){double q=fabs(Qwi[qoff[k]+z]); if(!isfinite(q)||q>amax)amax=q;}
                    for(int i=0;i<kk;i++){double q=fabs(sinv[o+i]); if(!isfinite(q)||q>amax)amax=q;}
                }
                if(amax>1e16){use_nt=0;break;}   /* scaling ill-conditioned -> fall back */
                o+=kk;
            }
        }
        SpChol *Hchol=NULL,*Schol=NULL; SpluFact *f=NULL; int *Mp=NULL,*Mi=NULL; double *Mv=NULL;
        if(use_nt&&!use_qd){
            /* H = G' Q(w)^{-1} G  (SPD; upper triangle in CSC) */
            tri.n=0;
            {int o=0;for(int k=0;k<ncones;k++){int kk=cones[k].nmem,diag=cones[k].type==0;
              const double *qw=Qwi+qoff[k];
              for(int i=0;i<kk;i++){
                stamp++; int nt=0;
                for(int i2=diag?i:0;i2<(diag?i+1:kk);i2++){double q=diag?qw[i]:qw[i*kk+i2]; if(q==0.0) continue;
                  for(int qb=SG.rp[o+i2];qb<SG.rp[o+i2+1];qb++){int col=SG.ri[qb];
                    if(wst[col]!=stamp){wst[col]=stamp;wacc[col]=0.0;wtouch[nt++]=col;} wacc[col]+=q*SG.rv[qb];}}
                for(int qa=SG.rp[o+i];qa<SG.rp[o+i+1];qa++){int a=SG.ri[qa]; double ga=SG.rv[qa];
                  for(int z=0;z<nt;z++){int col=wtouch[z]; if(a>=col) if(tri3_add(&tri,a,col,ga*wacc[col])){status=OPT_MEMORY;goto done;}}}
              }
              o+=kk;}}
            int *Hp,*Hi; double *Hv;
            if(tri3_to_csc(n,&tri,&Hp,&Hi,&Hv)){status=OPT_MEMORY;goto done;}
            /* H = G'Q(w)^{-1}G stops being numerically positive definite near a
             * degenerate scaling point, and the Cholesky then refuses it.  What it
             * refuses by is tiny: measured on the 100-cone SOCP benchmark the
             * failing pivot is 1e-10..1e-7 of the matrix scale, because Q(w)^{-1}
             * diverges while mu -> 0 and H's entries reach 1e12.  The old absolute
             * retry ladder (1e-10..1e-8) was 11 orders of magnitude too small to
             * repair that, so every one of those iterations fell back to the
             * augmented LU, which costs ~65x an NT iteration and was 96% of the
             * solve.  So ask the factorizer how much it needs and shift by that
             * much: |dj| is exactly the smallest diagonal shift that makes the
             * pivot positive.  A shift that is NOT small against the matrix scale
             * means H is genuinely indefinite rather than nearly singular, and
             * that is the augmented LU's job -- measured separator: the legitimate
             * retries are <= 2.6e-6 of the scale, the indefinite one was 0.5. */
            { double fail_dj = 0.0;
              /* Fill-reducing ordering first: on the many-cone benchmarks H is
               * block-sparse and the natural order builds fill in the factor.
               * The same lever the sparse LP IPM already uses (e073930); the
               * pivot-based shift repair below is unchanged and still runs when
               * the ordered factorization refuses the matrix. */
              {   int same = Hperm && Hpat && Hpatn==Hp[n] &&
                             memcmp(Hpat,Hi,(size_t)Hp[n]*sizeof(int))==0;
                  if(!same){
                      free(Hperm); Hperm=NULL; free(Hpat); Hpat=NULL;
                      Hperm=spchol_order(n,Hp,Hi);
                      if(Hperm){
                          Hpat=(int*)malloc((size_t)(Hp[n]>0?Hp[n]:1)*sizeof(int));
                          if(Hpat){ memcpy(Hpat,Hi,(size_t)Hp[n]*sizeof(int)); Hpatn=Hp[n]; }
                          else { free(Hperm); Hperm=NULL; }
                      }
                  }
                  Hchol=Hperm?spchol_factor_perm(n,Hp,Hi,Hv,Hperm)
                             :spchol_factor_ord(n,Hp,Hi,Hv); }
              if(!Hchol) Hchol=spchol_factor_fail(n,Hp,Hi,Hv,&fail_dj);
              if(!Hchol&&fail_dj!=0.0){
                double hscale=0.0;
                for(int p=0;p<Hp[n];p++){double a=Hv[p]<0.0?-Hv[p]:Hv[p]; if(a>hscale)hscale=a;}
                double need=fabs(fail_dj);
                if(hscale>0.0 && need<=SOCP_H_SHIFT_REL*hscale){
                    for(int i=0;i<n;i++) tri3_add(&tri,i,i,need*(1.0+1e-9));
                    free(Hp);free(Hi);free(Hv);
                    if(tri3_to_csc(n,&tri,&Hp,&Hi,&Hv)){status=OPT_MEMORY;goto done;}
                    Hchol=spchol_factor(n,Hp,Hi,Hv); } }
              free(Hp);free(Hi);free(Hv); Hp=Hi=NULL; Hv=NULL; }
            if(Hchol&&spchol_cond_diag(Hchol)>1e10){spchol_free(Hchol);Hchol=NULL;}  /* ill-conditioned */
            if(!Hchol){use_nt=0;}
        }
        if(use_nt&&!use_qd&&p>0){
            /* Z = H^{-1} E' (n x p),  S = E H^{-1} E' (p x p, SPD) */
            int okz=1;
            for(int i=0;i<p;i++){
                for(int j=0;j<n;j++) nb1[j]=0.0;
                for(int q=SE.rp[i];q<SE.rp[i+1];q++) nb1[SE.ri[q]]=SE.rv[q];
                if(spchol_solve_ord(Hchol,nb1)){okz=0;break;}
                for(int j=0;j<n;j++) Znt[(size_t)i*n+j]=nb1[j];
            }
            if(okz){
                stri.n=0;
                for(int i=0;i<p;i++)for(int i2=0;i2<=i;i2++){double sv=0;
                    for(int q=SE.rp[i];q<SE.rp[i+1];q++){int j=SE.ri[q]; sv+=SE.rv[q]*Znt[(size_t)i2*n+j];}
                    if(sv!=0.0) if(tri3_add(&stri,i,i2,sv)){status=OPT_MEMORY;goto done;}}
                int *Sp,*Si; double *Sv;
                if(tri3_to_csc(p,&stri,&Sp,&Si,&Sv)){status=OPT_MEMORY;goto done;}
                Schol=spchol_factor_ord(p,Sp,Si,Sv);
                /* S = E H^{-1} E' must be SPD (E full row rank); if it is
                 * singular the normal equations are invalid -> fall back. */
                free(Sp);free(Si);free(Sv);
                if(Schol&&spchol_cond_diag(Schol)>1e10){spchol_free(Schol);Schol=NULL;}  /* ill-conditioned */
            }
            if(!okz||!Schol) use_nt=0;
        }
        if(!use_nt){
            /* ---- augmented KKT M assembled sparse, sparse LU (robust) ---- */
            if(Hchol){spchol_free(Hchol);Hchol=NULL;}
            if(Schol){spchol_free(Schol);Schol=NULL;}
            tri.n=0;
            {int o=0;for(int k=0;k<ncones;k++){int kk=cones[k].nmem;
              if(cones[k].type==0){
                for(int i=0;i<kk;i++){ int row=o+i;
                  for(int q=SG.rp[row];q<SG.rp[row+1];q++){ if(tri3_add(&tri,row,SG.ri[q],lm[row]*SG.rv[q])){status=OPT_MEMORY;goto done;} }
                  if(tri3_add(&tri,row,n+p+row,s[row])){status=OPT_MEMORY;goto done;} }
              } else {
                /* A(s) block: arrow */
                for(int i2=0;i2<kk;i2++) if(tri3_add(&tri,o+0,n+p+o+i2,s[o+i2])){status=OPT_MEMORY;goto done;}
                for(int i=1;i<kk;i++){ if(tri3_add(&tri,o+i,n+p+o+0,s[o+i])){status=OPT_MEMORY;goto done;}
                                       if(tri3_add(&tri,o+i,n+p+o+i,s[o+0])){status=OPT_MEMORY;goto done;} }
                /* A(lam)G block: row 0 = sum_i2 lam[i2]*G[o+i2]; row i>0 = lam[i]*G[o]+lam[0]*G[o+i] */
                stamp++; int nt=0;
                for(int i2=0;i2<kk;i2++) for(int q=SG.rp[o+i2];q<SG.rp[o+i2+1];q++){int col=SG.ri[q];
                    if(wst[col]!=stamp){wst[col]=stamp;wacc[col]=0;wtouch[nt++]=col;} wacc[col]+=lm[o+i2]*SG.rv[q];}
                for(int a=0;a<nt;a++){int col=wtouch[a]; if(wacc[col]!=0.0) if(tri3_add(&tri,o+0,col,wacc[col])){status=OPT_MEMORY;goto done;}}
                for(int i=1;i<kk;i++){ stamp++; nt=0;
                    for(int q=SG.rp[o+0];q<SG.rp[o+0+1];q++){int col=SG.ri[q]; if(wst[col]!=stamp){wst[col]=stamp;wacc[col]=0;wtouch[nt++]=col;} wacc[col]+=lm[o+i]*SG.rv[q];}
                    for(int q=SG.rp[o+i];q<SG.rp[o+i+1];q++){int col=SG.ri[q]; if(wst[col]!=stamp){wst[col]=stamp;wacc[col]=0;wtouch[nt++]=col;} wacc[col]+=lm[o+0]*SG.rv[q];}
                    for(int a=0;a<nt;a++){int col=wtouch[a]; if(wacc[col]!=0.0) if(tri3_add(&tri,o+i,col,wacc[col])){status=OPT_MEMORY;goto done;}} }
              }
              o+=kk;}}
            for(int i=0;i<p;i++) for(int q=SE.rp[i];q<SE.rp[i+1];q++){ int j=SE.ri[q]; double v=SE.rv[q];
                if(tri3_add(&tri,K+i,j,v)){status=OPT_MEMORY;goto done;}
                if(tri3_add(&tri,K+p+j,n+i,v)){status=OPT_MEMORY;goto done;} }
            for(int k2=0;k2<K;k2++) for(int q=SG.rp[k2];q<SG.rp[k2+1];q++){ int j=SG.ri[q];
                if(tri3_add(&tri,K+p+j,n+p+k2,-SG.rv[q])){status=OPT_MEMORY;goto done;} }
            if(tri3_to_csc(N,&tri,&Mp,&Mi,&Mv)){status=OPT_MEMORY;goto done;}
            if(!luperm) {
                luperm=malloc((size_t)N*sizeof(int));
                if(luperm) {
                    int q=0;
                    for(int i=0;i<K;i++)luperm[q++]=n+p+i;
                    for(int i=0;i<n;i++)luperm[q++]=i;
                    for(int i=0;i<p;i++)luperm[q++]=n+i;
                }
            }
            f=splu_factor_ord(N,Mp,Mi,Mv,luperm);
            double reg=0.0;
            if(!f){ static const double regs[]={1e-10,1e-8,1e-7,1e-6,1e-5};
                for(size_t ri=0;ri<sizeof regs/sizeof regs[0]&&!f;ri++){
                    for(int i=0;i<N;i++) tri3_add(&tri,i,i,regs[ri]-reg);   /* append diag bump */
                    reg=regs[ri];
                    free(Mp);free(Mi);free(Mv);
                    if(tri3_to_csc(N,&tri,&Mp,&Mi,&Mv)){status=OPT_MEMORY;goto done;}
                    f=splu_factor_ord(N,Mp,Mi,Mv,luperm); } }
            if(!f){free(Mp);free(Mi);free(Mv);status=OPT_SINGULAR;goto done;}
        }
        DirCtx dctx; memset(&dctx,0,sizeof(dctx));
        if(getenv("GMB_DBG_NT")) fprintf(stderr,"socp_sp it=%d dir=%s n=%d p=%d K=%d nc=%d\n",it,use_qd?"QD":use_nt?"NT":"LU",n,p,K,ncones);
        dctx.n=n; dctx.p=p; dctx.K=K; dctx.use_nt=use_nt; dctx.ncones=ncones;
        dctx.cones=cones; dctx.SE=&SE; dctx.SG=&SG; dctx.Qwi=Qwi; dctx.qoff=qoff; dctx.sinv=sinv;
        dctx.Hchol=Hchol; dctx.Schol=Schol; dctx.Z=Znt; dctx.lu=f;
        dctx.qd=use_qd?qd:NULL; dctx.Qw=Qw;
        dctx.b1=nb1; dctx.b2=nb2; dctx.tmp=t1; dctx.rhs=rhs;
        /* affine predictor */
        if(conic_dir(&dctx,0.0,mu,lm,rg,rd,rp,Asc,Alr,dxa,dya,dsa,dlma)){
            if(use_qd){if(large_qd){status=OPT_SINGULAR;goto done;}qd_enabled=0;it--;continue;}
            if(Hchol)spchol_free(Hchol);
            if(Schol)spchol_free(Schol);
            if(f)splu_free(f);
            free(Mp);free(Mi);free(Mv);status=OPT_SINGULAR;goto done;
        }
        double ap=1,ad=1;{int o=0;for(int k=0;k<ncones;k++){double a=(use_qd&&large_qd?nt_step_stable:socp_step_len)(&s[o],&dsa[o],cones[k].type,cones[k].nmem);if(a<ap)ap=a;
            a=(use_qd&&large_qd?nt_step_stable:socp_step_len)(&lm[o],&dlma[o],cones[k].type,cones[k].nmem);if(a<ad)ad=a;o+=cones[k].nmem;}}
        if(use_qd&&large_qd) ap=ad=fmin(ap,ad);
        double mu_aff=0;{int o=0;for(int k=0;k<ncones;k++){for(int i=0;i<cones[k].nmem;i++)mu_aff+=(s[o+i]+ap*dsa[o+i])*(lm[o+i]+ad*dlma[o+i]);o+=cones[k].nmem;}}
        mu_aff/=(double)(barrier_terms>0?barrier_terms:1);
        double sigma=use_qd&&large_qd ? 1-ap : mu>0?mu_aff/mu:0;
        sigma=sigma*sigma*sigma;if(!(sigma>1e-8))sigma=1e-8;if(sigma>1)sigma=1;
        if(use_qd&&large_qd)sigma=fmin(0.5,fmax(0.3,sigma));
        /* corrector: same factors, only the cone rhs changes (sigma > 0) */
        /* Small-block QD retains its centering-only corrector. The balanced
         * second-order step can stagnate there without FMA (T72 at 1e-10). */
        {int o=0,ok=(!use_qd||large_qd);
         for(int k=0;k<ncones&&ok;k++){
            int kk=cones[k].nmem;
            if(use_qd && cones[k].type!=0 && kk>NT_MAXK) {
                ok=nt_corrector_wide(wnt+o,lm+o,kk,dsa+o,dlma+o,correction+o)==0;
            }
            else if(use_nt) ok=socp_nt_corrector(cones[k].type,kk,wnt+o,s+o,lm+o,dsa+o,dlma+o,correction+o)==0;
            else if(cones[k].type==0)
                for(int i=0;i<kk;i++)correction[o+i]=-dsa[o+i]*dlma[o+i];
            else {arrow_mul(dsa+o,dlma+o,kk,correction+o);for(int i=0;i<kk;i++)correction[o+i]=-correction[o+i];}
            o+=kk;
         }
         if(ok)dctx.correction=correction;}
        int cfail=conic_dir(&dctx,sigma,mu,lm,rg,rd,rp,Asc,Alr,dx,dy,ds,dlm);
        if(cfail&&use_qd&&large_qd){
            /* F422: a rejected corrector solve is not fatal: retry the same factor with the centering-only
             * right-hand side, then fall back to the predictor direction already accepted. */
            if(getenv("GMB_DBG_NT"))fprintf(stderr,"socp QD it=%d corrector rejected: retry without second-order term\n",it);
            dctx.correction=NULL;
            cfail=conic_dir(&dctx,sigma,mu,lm,rg,rd,rp,Asc,Alr,dx,dy,ds,dlm);
            if(cfail){
                if(getenv("GMB_DBG_NT"))fprintf(stderr,"socp QD it=%d centering rejected: predictor direction\n",it);
                for(int j=0;j<n;j++)dx[j]=dxa[j];
                for(int i=0;i<p;i++)dy[i]=dya[i];
                for(int k2=0;k2<K;k2++){ds[k2]=dsa[k2];dlm[k2]=dlma[k2];}
                cfail=0;
            }
        }
        if(cfail){
            if(use_qd){if(large_qd){status=OPT_SINGULAR;goto done;}qd_enabled=0;it--;continue;}
            if(Hchol)spchol_free(Hchol);
            if(Schol)spchol_free(Schol);
            if(f)splu_free(f);
            free(Mp);free(Mi);free(Mv); status=OPT_SINGULAR;goto done; }
        if(Hchol){spchol_free(Hchol);Hchol=NULL;}
        if(Schol){spchol_free(Schol);Schol=NULL;}
        if(f){splu_free(f);f=NULL;}
        free(Mp);free(Mi);free(Mv); Mp=Mi=NULL;Mv=NULL;
        double apm=1,adm=1;{int o=0;for(int k=0;k<ncones;k++){double a=(use_qd&&large_qd?nt_step_stable:socp_step_len)(&s[o],&ds[o],cones[k].type,cones[k].nmem);if(a<apm)apm=a;
            a=(use_qd&&large_qd?nt_step_stable:socp_step_len)(&lm[o],&dlm[o],cones[k].type,cones[k].nmem);if(a<adm)adm=a;o+=cones[k].nmem;}}
        /* Boundary recovery.  Once mu is ~1e-17 a cone block can sit on its
         * boundary to within rounding (det = v0^2 - |v|^2 below the error of
         * computing it), and then no direction -- not even pure centering --
         * moves it: the ratio test returns 0.  Measured on T286's 60 coupled
         * cones without FMA (gcc on plain x86-64): the LU direction took mu
         * from 1e-12 to 5e-17 in one step, from it=7 the primal step was 0,
         * and the solve stalled at feas_p=1e-8, gap=2e-7 until MAX_ITER.
         * Two consecutive blocked steps without convergence push the flattened
         * blocks back inside by about ten times the current residual (relative
         * floor 1e-9) and re-solve from there.  A solve that is never blocked
         * twice in a row -- every one in the suite with FMA -- is unchanged. */
        if(apm<=1e-13||adm<=1e-13) blocked++; else blocked=0;
        if(blocked>=2&&recoveries<5){
            double bp=10.0*maxabs(rg,K), bd=10.0*maxabs(rd,n);
            int o=0, pushed=0;
            for(int k=0;k<ncones;k++){int kk=cones[k].nmem;
                for(int side=0;side<2;side++){double *v=side?&lm[o]:&s[o], br=side?bd:bp;
                    if(cones[k].type==0){
                        for(int i=0;i<kk;i++){double b=br+1e-9*(1.0+fabs(v[i])); if(v[i]<=b){v[i]+=b;pushed++;}}
                    } else {
                        double nv=0; for(int i=1;i<kk;i++) nv+=v[i]*v[i]; nv=sqrt(nv);
                        double b=br+1e-9*(1.0+fabs(v[0])); if(v[0]-nv<=b){v[0]=nv+b;pushed++;}
                    }}
                o+=kk;}
            if(getenv("GMB_DBG")) fprintf(stderr,"socp_sp it=%d boundary recovery: %d blocks pushed (bp=%.3g bd=%.3g)\n",it,pushed,bp,bd);
            blocked=0; recoveries++; continue;
        }
        double tau=1.0-mu*0.01;if(tau<0.99)tau=0.99;if(tau>0.99995)tau=0.99995;
        double apf=tau*apm,adf=tau*adm;if(apf>1)apf=1;if(adf>1)adf=1;
        if(apf<0.1*(tau*ap)||adf<0.1*(tau*ad)){apf=tau*ap;if(apf>1)apf=1;adf=tau*ad;if(adf>1)adf=1;
            for(int j=0;j<n;j++)dx[j]=dxa[j];
            for(int i=0;i<p;i++)dy[i]=dya[i];
            for(int k2=0;k2<K;k2++){ds[k2]=dsa[k2];dlm[k2]=dlma[k2];}}
        if(use_qd&&large_qd) {
            apf=adf=0.99*fmin(apf,adf)/tau;
            apf=nt_inside_step(ncones,cones,s,ds,apf);
            adf=nt_inside_step(ncones,cones,lm,dlm,adf);
            apf=adf=fmin(apf,adf);
            {const double rho=0.2;
             if(rho>0&&apf>0&&barrier_terms>0){
                double b=0,c=0,be=0,ce=0,T=(double)barrier_terms;
                for(int k2=0;k2<K;k2++){
                    qd_accumulate(&b,&be,s[k2],dlm[k2]);qd_accumulate(&b,&be,ds[k2],lm[k2]);
                    qd_accumulate(&c,&ce,ds[k2],dlm[k2]);}
                b=(b+be)/T;c=(c+ce)/T;
                double a1=apf,mt=mu+a1*b+a1*a1*c;
                if(mt<rho*mu){
                    /* largest alpha in (0,a1] with mu+alpha*b+alpha^2*c >= rho*mu: bisect on the quadratic */
                    double lo=0,hi=a1;
                    for(int bi=0;bi<60;bi++){double m=0.5*(lo+hi),v=mu+m*b+m*m*c;if(v>=rho*mu)lo=m;else hi=m;}
                    apf=adf=lo;}}}
        }
        if(apf<=1e-13&&adf<=1e-13){if(++no_progress>5)break;}else no_progress=0;
        for(int j=0;j<n;j++)xs[j]+=apf*dx[j];
        for(int i=0;i<p;i++)ys[i]+=adf*dy[i];
        for(int k2=0;k2<K;k2++){s[k2]+=apf*ds[k2];lm[k2]+=adf*dlm[k2];}
        /* Keep the factored cone metrics away from the rounding floor.
         * The shifts are applied to the independent slack/dual vectors;
         * their residuals must still pass the original stopping tests. */
        if(use_qd&&large_qd&&feas_d<=1e-9) {
            int offset=0;
            for(int k=0;k<ncones;k++) {
                int dim=cones[k].nmem;
                if(cones[k].type!=0)for(int side=0;side<2;side++) {
                    double margin=dim>1000 ? (side?1e-13:1e-11) : (side?0:5e-9);
                    double *v=(side?lm:s)+offset;
                    if(margin>0&&v[0]>0&&nt_det_stable(v,dim)<margin*v[0]*v[0]) {
                        double norm2=0,spill2=0;
                        for(int i=1;i<dim;i++)qd_accumulate(&norm2,&spill2,v[i],v[i]);
                        double head=sqrt(norm2+spill2)/sqrt(1.0-margin);
                        if(head>v[0])v[0]=head;
                    }
                }
                offset+=dim;
            }
        }
    }

    if(status==OPT_OK){for(int j=0;j<n;j++)x[j]=xs[j];for(int i=0;i<p;i++)y[i]=ys[i];for(int k=0;k<K;k++)lam[k]=lm[k];}
done:
    socp_kkt_free(qd);free(Qw);
    free(luperm);
    free(Hperm); free(Hpat);
    free(off);free(xs);free(ys);free(s);free(lm);free(rd);free(rp);free(rg);free(Asc);free(Alr);free(rhs);
    free(dx);free(dy);free(ds);free(dlm);free(dxa);free(dya);free(dsa);free(dlma);free(t1);
    free(wacc);free(wst);free(wtouch); free(tri.r);free(tri.c);free(tri.v);
    free(qoff);free(Qwi);free(sinv);free(wnt);free(Znt);free(nb1);free(nb2);free(correction);
    free(stri.r);free(stri.c);free(stri.v);
    spmat_free(&SE);spmat_free(&SG);
    return status;
}

/* ---- Barrier path for reflected pairs of Lorentz cones of dimension three ----
 * (the plate yield-line models of the Mittelmann large SOCP set).  Opt-in,
 * together with the rest of the wide-KKT route. */
static double barrier_delta(const SpMat *G,const double *h,const double *old,
      const double *trial,const double *c,int n,int K,int nc,const SocpCone *cones,
      double mu,const double *s,double *out) {
    double f=0,e=0;
    for(int j=0;j<n;j++)qd_accumulate(&f,&e,c[j],trial[j]-old[j]);
    for(int i=0;i<K;i++){
        double value=h[i],spill=0;
        for(int q=G->rp[i];q<G->rp[i+1];q++)
            qd_accumulate(&value,&spill,G->rv[q],trial[G->ri[q]]);
        out[i]=value+spill;
    }
    double logs=0;
    for(int k=0,o=0;k<nc;o+=cones[k++].nmem){
        int m=cones[k].nmem;
        if(cones[k].type==0){
            for(int i=o;i<o+m;i++){
                if(!(out[i]>0.0))return INFINITY;
                double ratio=(out[i]-s[i])/s[i];
                logs-=ratio>-.9 ? log1p(ratio) : log(out[i])-log(s[i]);
            }
        } else {
            double before=nt_det_stable(s+o,m),after=nt_det_stable(out+o,m);
            if(!(out[o]>0.0 && after>0.0 && before>0.0))return INFINITY;
            double delta=0,spill=0;
            for(int i=0;i<m;i++)
                qd_accumulate(&delta,&spill,(i?-1:1)*(out[o+i]-s[o+i]),out[o+i]+s[o+i]);
            double ratio=(delta+spill)/before;
            logs-=.5*(ratio>-.9 ? log1p(ratio) : log(after)-log(before));
        }
    }
    return fma(mu,logs,f+e);
}

static double barrier_eval(const SpMat *G,const double *h,const double *x,const double *c,
                           int n,int K,int nc,const SocpCone *cones,double mu,double *s) {
    sp_row(G,x,s,K);
    for(int i=0;i<K;i++)s[i]+=h[i];
    double value=qd_dot(c,x,n), f=0;
    for(int k=0,o=0;k<nc;o+=cones[k++].nmem){
        int m=cones[k].nmem;
        if(!cones[k].type){
            for(int i=o;i<o+m;i++){
                if(!(s[i]>0))return INFINITY;
                f-=log(s[i]);
            }
        } else {
            double det=nt_det_stable(s+o,m);
            if(!(s[o]>0 && det>0))return INFINITY;
            f-=.5*log(det);
        }
    }
    return value+mu*f;
}


static double dual_coeff(const SpMat *G,int row,int col) {
    for(int k=G->rp[row];k<G->rp[row+1];k++)if(G->ri[k]==col)return G->rv[k];
    return 0.0;
}

static int dual_same(double a,double b) {
    return fabs(a-b)<=32*DBL_EPSILON*(1+fabs(a)+fabs(b));
}

/* Does the model consist of pairs of Lorentz cones of dimension three whose
 * rows act on private columns (a, b, w), the second cone being a positive
 * multiple of the first reflected through the plane of its head and first
 * axis, with exactly one further column, the load, that has a nonzero cost?
 * That is the structure of a plate yield-line model after substituting the
 * affine equalities: the barrier below needs it for its dual reconstruction
 * and for its condensed Newton system. */
static int paired_cone_pattern(const SpMat *G,int n,int nc,const SocpCone *cones,
                               const double *c) {
    if(nc<2||nc%2)return 0;
    unsigned char *use=calloc((size_t)n,1);
    if(!use)return 0;
    for(int k=0;k<nc;k++)if(cones[k].type==0||cones[k].nmem!=3)goto fail;
    for(int j=0;j<nc/2;j++){
        int o=6*j;
        if(G->rp[o+1]-G->rp[o]!=2||G->rp[o+2]-G->rp[o+1]!=2||
           G->rp[o+3]-G->rp[o+2]!=1)goto fail;
        for(int i=0;i<3;i++)
            if(G->rp[o+i+1]-G->rp[o+i]!=G->rp[o+i+4]-G->rp[o+i+3])goto fail;
        int a=G->ri[G->rp[o]],b=G->ri[G->rp[o]+1],w=G->ri[G->rp[o+2]];
        if(a==b||a==w||b==w||use[a]||use[b]||use[w])goto fail;
        use[a]=use[b]=use[w]=1;
        double u=dual_coeff(G,o,a),v=dual_coeff(G,o,b);
        double u1=dual_coeff(G,o+1,a),v1=dual_coeff(G,o+1,b);
        double q=dual_coeff(G,o+2,w),ratio=-dual_coeff(G,o+3,a)/u;
        if(!(ratio>0)||!isfinite(ratio)||!q||!u1||!v1||u*v1==v*u1)goto fail;
        if(!dual_same(dual_coeff(G,o+3,b),-ratio*v)||
           !dual_same(dual_coeff(G,o+4,a),-ratio*u1)||
           !dual_same(dual_coeff(G,o+4,b),-ratio*v1)||
           !dual_same(dual_coeff(G,o+5,w),ratio*q))goto fail;
    }
    {
        int load=-1;
        for(int j=0;j<n;j++)if(!use[j]){
            if(load>=0||c[j]==0.0)goto fail;
            load=j;
        }
        if(load<0)goto fail;
    }
    free(use);return 1;
fail:
    free(use);return 0;
}

enum { COND_COLS=8, COND_NZ=36 };
typedef struct {
    int cols, at[COND_NZ], column[COND_COLS];
    double v[3][COND_COLS];
} CondensedBlock;

static int condensed_slot(const SocpKkt *F,int i,int j) {
    for(int k=F->ap[j];k<F->ap[j+1];k++)if(F->ai[k]==i)return k;
    return -1;
}

static SocpKkt *barrier_condensed_create(int n,int p,const SpMat *E,const SpMat *G,
             int nc,const SocpCone *cones,CondensedBlock *data) {
    const int N=n+p;
    SocpKkt *F=calloc(1,sizeof(*F));
    int *sign=malloc((size_t)N*sizeof(*sign));
    Tri3 tr={0};
    if(!F||!sign)goto fail;
    F->N=F->original_N=N;
    F->b=malloc((size_t)N*sizeof(*F->b));
    F->x=malloc((size_t)N*sizeof(*F->x));
    F->res=malloc((size_t)N*sizeof(*F->res));
    F->spill=malloc((size_t)N*sizeof(*F->spill));
    if(!F->b||!F->x||!F->res||!F->spill)goto fail;
    for(int i=0;i<N;i++){
        sign[i]=i<n?1:-1;
        if(tri3_add(&tr,i,i,0))goto fail;
    }
    for(int i=0;i<p;i++)for(int q=E->rp[i];q<E->rp[i+1];q++)
        if(tri3_add(&tr,E->ri[q],n+i,E->rv[q]))goto fail;
    for(int k=0,o=0;k<nc;o+=cones[k++].nmem){
        if(cones[k].type==0||cones[k].nmem!=3)goto fail;
        CondensedBlock *b=data+k;
        for(int i=0;i<3;i++)for(int q=G->rp[o+i];q<G->rp[o+i+1];q++){
            int j=G->ri[q],r=0;
            while(r<b->cols&&b->column[r]!=j)r++;
            if(r==COND_COLS)goto fail;
            if(r==b->cols){b->column[r]=j;b->cols++;}
            b->v[i][r]+=G->rv[q];
        }
        for(int j=0;j<b->cols;j++)for(int i=0;i<=j;i++){
            int u=b->column[i],v=b->column[j];
            if(tri3_add(&tr,u<v?u:v,u<v?v:u,0))goto fail;
        }
    }
    if(tri3_to_csc(N,&tr,&F->ap,&F->ai,&F->ax))goto fail;
    for(int k=0;k<nc;k++){
        CondensedBlock *b=data+k;
        for(int j=0,pos=0;j<b->cols;j++)for(int i=0;i<=j;i++){
            int u=b->column[i],v=b->column[j];
            int slot=condensed_slot(F,u<v?u:v,u<v?v:u);
            if(slot<0)goto fail;
            b->at[pos++]=slot;
        }
    }
    F->factor=spqd_analyze_amd(N,F->ap,F->ai,sign);
    if(!F->factor)goto fail;
    if(getenv("GMB_DBG_NT"))fprintf(stderr,"[cond] n=%d p=%d KKT=%d nnz=%d blocks=%d\n",n,p,N,F->ap[N],nc);
    free(sign);free(tr.r);free(tr.c);free(tr.v);return F;
fail:
    free(sign);free(tr.r);free(tr.c);free(tr.v);socp_kkt_free(F);return NULL;
}

static int barrier_condensed_factor(SocpKkt *F,int n,int nc,CondensedBlock *data,
                                  const double *s,double mu) {
    clock_t tick=clock();
    memset(F->ax,0,(size_t)F->ap[n]*sizeof(*F->ax));
    for(int k=0;k<nc;k++){
        const double *v=s+3*k;
        double radi=hypot(v[1],v[2]),det=nt_det_stable(v,3),plus=v[0]+radi;
        if(!(det>0&&plus>0))return -1;
        double f[2]={radi?v[1]/radi:1,radi?v[2]/radi:0};
        double w[COND_COLS][3];
        double w0=sqrt(mu)/plus,w1=(sqrt(mu)/det)*plus,w2=sqrt(mu/det);
        CondensedBlock *b=data+k;
        for(int j=0;j<b->cols;j++) {
            double y[3]={b->v[0][j],b->v[1][j],b->v[2][j]};
            qd_frame_forward(f,y);
            w[j][0]=w0*y[0];w[j][1]=w1*y[1];w[j][2]=w2*y[2];
        }
        for(int j=0,pos=0;j<b->cols;j++)for(int i=0;i<=j;i++)
            F->ax[b->at[pos++]]+=w[i][0]*w[j][0]+w[i][1]*w[j][1]+w[i][2]*w[j][2];
    }
    double reg=fmax(1e-12,fmin(1e-8,.01*mu));
    F->ready=spqd_factor(F->factor,F->ax,reg)==0;
    if(!F->ready){
        if(getenv("GMB_DBG_NT"))fprintf(stderr,"[cond] retry %.3g\n",reg);
        F->ready=spqd_factor(F->factor,F->ax,1e-7)==0;
        reg=1e-7;
    }
    if(getenv("GMB_DBG_NT"))fprintf(stderr,"[cond] factor %.4g reg=%.3g ready=%d\n",
          (double)(clock()-tick)/CLOCKS_PER_SEC,reg,F->ready);
    return F->ready?0:-1;
}

static int path_factor(SocpKkt *F,int n,int p,int nc,int K,
                             CondensedBlock *data,const double *s,double mu,
                             double *packed,const size_t *off) {
    if(F->N==n+p)return barrier_condensed_factor(F,n,nc,data,s,mu);
    double div=sqrt(mu);
    for(int k=0;k<nc;k++){
        const double *v=s+3*k;
        double w[3]={v[0]/div,v[1]/div,v[2]/div};
        nt_Qmat(w,3,packed+off[k]);
        if(F->frame)qd_update_frame(F,w,k,nt_det_stable(v,3)/mu);
    }
    F->regularization=mu<1e-11?1e-10+.001*sqrt(mu):
                                      fmax(1e-10,fmin(1e-7,0.01*sqrt(mu)));
    (void)K;
    return socp_kkt_update_packed(F,packed,off);
}
/* Remove multipliers away from their active face, preserving the dual
 * objective by distributing that mass over nearly complementary rays.
 * The caller still measures all unperturbed KKT equations. */
static int polish_support(const SpMat *E,const SpMat *G,int n,int p,int K,
       const double *c,const double *d,const double *h,const double *s,
       const double *x,const double *y,const double *z,double mu,
       double tol,double tg,double *trial,double *work,double *et) {
    const double original=qd_dot(h,z,K),po=qd_dot(c,x,n);
    const double dual_eq=qd_dot(d,y,p);
    const double den=1+fmax(fabs(po),fabs(original+dual_eq));
    sp_colT(E,y,et,n);
    for(int sweep=0;sweep<3;sweep++){
        double kept=0,capacity=0;
        int active=0;
        double margin=4*sqrt(mu),budget=(.05+.04*sweep)*tol;
        for(int o=0;o<K;o+=3){
            double r=hypot(s[o+1],s[o+2]),u=r?s[o+1]/r:1,v=r?s[o+2]/r:0;
            double high=s[o]+r,low=nt_det_stable(s+o,3)/high;
            double a=.5*mu/high,b=.5*mu/low,norm=0;
            for(int j=o;j<o+3;j++)for(int k=G->rp[j];k<G->rp[j+1];k++)
                norm=fmax(norm,fabs(G->rv[k]));
            double clip=budget/fmax(norm,1e-15);
            a=fmax(0,a-clip);b=fmax(0,b-clip);
            trial[o]=a+b;trial[o+1]=(a-b)*u;trial[o+2]=(a-b)*v;
            kept+=h[o]*trial[o]+h[o+1]*trial[o+1]+h[o+2]*trial[o+2];
            if(low<=margin){
                capacity+=h[o]-h[o+1]*u-h[o+2]*v;
                active++;
            }
        }
        if(!(capacity>0))continue;
        double add=(original-kept)/capacity;
        if(!(add>=0)||!isfinite(add))continue;
        for(int o=0;o<K;o+=3){
            double r=hypot(s[o+1],s[o+2]),low=nt_det_stable(s+o,3)/(s[o]+r);
            if(low<=margin){
                double u=r?s[o+1]/r:1,v=r?s[o+2]/r:0;
                trial[o]+=add;trial[o+1]-=add*u;trial[o+2]-=add*v;
            }
        }
        sp_colT(G,trial,work,n);
        double dual=0;
        for(int j=0;j<n;j++)dual=fmax(dual,fabs(c[j]+et[j]-work[j]));
        double comp=fabs(qd_dot(s,trial,K))/den;
        double gap=fabs(po+dual_eq+qd_dot(h,trial,K))/den;
        if(getenv("GMB_DBG_NT"))fprintf(stderr,"[support-polish] sweep=%d active=%d gap=%.9g comp=%.9g dual=%.9g\n",
                sweep,active,gap,comp,dual);
        if(dual<=.75*tol && comp<=.85*tg && gap<=.85*tg)return 1;
    }
    return 0;
}


int socp_check_csr(const SocpCsr *E, const double *d, const double *c,
                   int nc, const SocpCone *cones, const SocpCsr *G, const double *h,
                   const double *x, const double *y, const double *lm,
                   double gap_tol, double feas_tol) {
    int n = E->cols;
    double *work = calloc((size_t)2 * n, sizeof(*work));
    if (!work) return 0;
    double *et = work, *gt = et + n;
    double primal = 0.0, primal_error = 0.0, dual = 0.0, dual_error = 0.0;
    double cone_product = 0.0, cone_spill = 0.0, row_product = 0.0;
    int ok = 0;
    for (int j = 0; j < n; j++) {
        if (!isfinite(x[j])) goto done;
        primal = fma(c[j], x[j], primal);
    }
    for (int i = 0; i < E->rows; i++) {
        double activity = 0.0;
        if (!isfinite(y[i])) goto done;
        for (int q = E->ptr[i]; q < E->ptr[i+1]; q++) {
            int j = E->idx[q];
            activity = fma(E->val[q], x[j], activity);
            et[j] = fma(E->val[q], y[i], et[j]);
        }
        if (!isfinite(activity)) goto done;
        double residual = activity - d[i];
        primal_error = fmax(primal_error, fabs(residual) / (1 + fmax(fabs(activity), fabs(d[i]))));
        row_product = fma(-residual, y[i], row_product);
        dual = fma(-d[i], y[i], dual);
    }
    for (int k = 0, o = 0; k < nc; k++) {
        int m = cones[k].nmem;
        if (cones[k].type != 0 && cones[k].type != 1) goto done;
        double head = 0.0, tail = 0.0, dual_tail = 0.0;
        for (int j = 0; j < m; j++) {
            int i = o+j;
            double activity = h[i];
            if (!isfinite(lm[i])) goto done;
            for (int q = G->ptr[i]; q < G->ptr[i+1]; q++) {
                int col = G->idx[q];
                activity = fma(G->val[q], x[col], activity);
                gt[col] = fma(G->val[q], lm[i], gt[col]);
            }
            if (!isfinite(activity)) goto done;
            qd_accumulate(&cone_product, &cone_spill, activity, lm[i]);
            dual = fma(-h[i], lm[i], dual);
            if (cones[k].type == 0) {
                primal_error = fmax(primal_error, -activity / (1 + fabs(h[i])));
                dual_error = fmax(dual_error, -lm[i] / (1 + fabs(lm[i])));
            } else if (j == 0) {
                head = activity;
            } else {
                tail = hypot(tail, activity);
                dual_tail = hypot(dual_tail, lm[i]);
            }
        }
        if (cones[k].type == 1) {
            if (!isfinite(tail) || !isfinite(dual_tail)) goto done;
            primal_error = fmax(primal_error, (tail-head) / (1 + fmax(tail, fabs(head))));
            dual_error = fmax(dual_error, (dual_tail-lm[o]) / (1 + fmax(dual_tail, fabs(lm[o]))));
        }
        o += m;
    }
    double norm = 0.0, stationarity = 0.0;
    for (int j = 0; j < n; j++) {
        double residual = c[j]+et[j]-gt[j];
        if (!isfinite(residual)) goto done;
        norm = fmax(norm, fmax(fabs(c[j]), fmax(fabs(et[j]), fabs(gt[j]))));
        stationarity = fmax(stationarity, fabs(residual));
    }
    dual_error = fmax(dual_error, stationarity / (1 + norm));
    double gap = primal-dual, scale = 1 + fmax(fabs(primal), fabs(dual));
    double product = cone_product + cone_spill + row_product;
    ok = isfinite(gap) && isfinite(product) && primal_error <= feas_tol && dual_error <= feas_tol &&
         fabs(gap) <= gap_tol*scale &&
         fmax(fabs(product), fabs(gap-product)) <= gap_tol*scale;
    if (!ok && getenv("GMB_DBG_NT"))
        fprintf(stderr, "[lifted KKT] primal %.3g dual %.3g gap %.3g comp %.3g\n",
                primal_error, dual_error, fabs(gap)/scale,
                fmax(fabs(product), fabs(gap-product))/scale);
done:
    free(work);
    return ok;
}

int socp_solve_paired_csr(const SocpCsr *E,const double *d,const double *c,int nc,
    const SocpCone *cones,const SocpCsr *G,const double *h,double tg,double tf,int maxit,
    double *x,double *y,double *lm,SocpBudget *budget) {
    const int n=E->cols,p=E->rows,K=G->rows,N=n+p+K;
    if(n<1||p<1||nc<2||nc>K/3||K!=3*nc){
        if(getenv("GMB_DBG_NT"))fprintf(stderr,"[paired] shape n=%d p=%d K=%d nc=%d: declined\n",n,p,K,nc);
        return OPT_SINGULAR;
    }
    for(int i=0;i<p;i++)if(d[i]!=0){
        if(getenv("GMB_DBG_NT"))fprintf(stderr,"[paired] affine equalities: declined\n");
        return OPT_SINGULAR;
    }
    SpMat SE={0},SG={0};
    SocpKkt *qd=NULL;
    size_t *off=NULL;double *packed=NULL;
    double *rec=NULL,*save=NULL;
    double *work=NULL;
    CondensedBlock *data=calloc((size_t)nc,sizeof(*data));
    int status=OPT_SINGULAR,terms=0;
    if(!data)goto done;
    terms=nc;
    if(spmat_init_csr(&SE,E,p,n)||spmat_init_csr(&SG,G,K,n))goto done;
    work=calloc((size_t)2*N+(size_t)2*n+2*(size_t)K,sizeof(*work));
    if(!work)goto done;
    double *xs=work,*ys=xs+n,*z=ys+p,*rhs=z+K,*tmp=rhs+N;
    double *trial=tmp+n,*s=trial+n,*slack=s+K;
    save=malloc((size_t)N*sizeof(*save));
    if(!save)goto done;
    const int chord_max=2;
    int chord_left=0;
    if(!paired_cone_pattern(&SG,n,nc,cones,c)){
        if(getenv("GMB_DBG_NT"))fprintf(stderr,"[paired] no reflected pairs: declined\n");
        goto done;
    }
    rec=malloc(((size_t)K+2*(size_t)n)*sizeof(*rec));
    if(!rec)goto done;
    double mu=1.0/terms;
    double final_mu=0.05*tg/terms;
    double f=barrier_eval(&SG,h,xs,c,n,K,nc,cones,mu,s);
    if(!isfinite(f)){
        if(getenv("GMB_DBG_NT"))fprintf(stderr,"[paired] the origin is not interior: declined\n");
        goto done;
    }
    qd=barrier_condensed_create(n,p,&SE,&SG,nc,cones,data);
    if(!qd)goto done;
    /* iter_cap uses INT_MAX when the public iteration limit is disabled. */
    const int limit = maxit > INT_MAX / 4 ? INT_MAX : maxit > 0 ? 4 * maxit : 0;
    for(int it=0;it<limit && socp_take_iteration(budget);it++){
        for(int o=0;o<K;o+=3) {
            double det=nt_det_stable(s+o,3);
            if(!(det>0))goto done;
            z[o]=mu*s[o]/det;z[o+1]=-mu*s[o+1]/det;z[o+2]=-mu*s[o+2]/det;
        }
        sp_colT(&SG,z,tmp,n);
        sp_colT(&SE,ys,rhs,n);
        for(int j=0;j<n;j++)rhs[j]=tmp[j]-rhs[j]-c[j];
        double dual=maxabs(rhs,n);
        sp_row(&SE,xs,rhs+n,p);
        double pri=maxabs(rhs+n,p), pobj=qd_dot(c,xs,n),dobj=-qd_dot(h,z,K);
        double gap=fabs(pobj-dobj)/(1+fmax(fabs(pobj),fabs(dobj)));
        if(getenv("GMB_DBG_NT"))fprintf(stderr,"[bar] it=%d mu=%.4g pri=%.3g dual=%.3g gap=%.4g\n",it,mu,pri,dual,gap);
        double comp=mu*terms/(1+fmax(fabs(pobj),fabs(dobj)));
        if(mu<2e-12&&gap<=tg*.85&&pri<=tf*.3&&dual<=tf*.5){
            if(polish_support(&SE,&SG,n,p,K,c,d,h,s,xs,ys,z,mu,tf,tg,
                              rec,rec+K,rec+K+n)){
                memcpy(x,xs,(size_t)n*sizeof(*x));
                memcpy(y,ys,(size_t)p*sizeof(*y));
                memcpy(lm,rec,(size_t)K*sizeof(*lm));status=OPT_OK;break;
            }
        }

        if (dual<=tf*.45 && pri<=tf*.3 && gap<=tg*.6 && comp<=tg*.6) {
            memcpy(x,xs,(size_t)n*sizeof(*x));memcpy(y,ys,(size_t)p*sizeof(*y));
            memcpy(lm,z,(size_t)K*sizeof(*lm));status=OPT_OK;break;
        }
        if(mu<=1.5e-10&&qd->N==n+p){
            socp_kkt_free(qd);
            qd=socp_kkt_create_sp(n,p,&SE,nc,cones,&SG,1,1);
            off=malloc(((size_t)nc+1)*sizeof(*off));
            packed=malloc((size_t)9*nc*sizeof(*packed));
            if(!qd||!off||!packed)goto done;
            for(int k=0;k<=nc;k++)off[k]=(size_t)9*k;
            if(getenv("GMB_DBG_NT"))fprintf(stderr,"[path-augmented] mu=%.4g\n",mu);
        }
        double center=mu<1e-12?2e-9:fmin(1e-5,0.1*sqrt(mu));
        if (mu>final_mu && dual<=center && pri<=tf*.1) {
            double next=fmax(final_mu,.1*mu),fraction=next/mu-1;
            for(int j=0;j<n;j++)rhs[j]+=fraction*tmp[j];
            for(int i=0;i<p;i++)rhs[n+i]=-rhs[n+i];
            memset(rhs+n+p,0,(size_t)K*sizeof(*rhs));
            qd->forcing=1e-8;
            if(!path_factor(qd,n,p,nc,K,data,s,mu,packed,off)&&!socp_kkt_solve(qd,rhs)){
                int moved=0;
                for(double a=1;a>=(mu<1e-12?.0078125:.125);a*=.5){
                    for(int j=0;j<n;j++)trial[j]=fma(a,rhs[j],xs[j]);
                    double target=fma(a,next-mu,mu);
                    if(!isfinite(barrier_eval(&SG,h,trial,c,n,K,nc,cones,target,slack)))continue;
                    memcpy(xs,trial,(size_t)n*sizeof(*xs));
                    memcpy(s,slack,(size_t)K*sizeof(*s));
                    for(int i=0;i<p;i++)ys[i]=fma(a,rhs[n+i],ys[i]);
                    mu=target;moved=1;
                    chord_left=chord_max;
                    if(getenv("GMB_DBG_NT"))fprintf(stderr,"[path-tangent] a=%.3g mu=%.4g\n",a,mu);
                    break;
                }
                if(moved)continue;
            }
            if(mu>=1e-12){
                for(int i=0;i<p;i++)ys[i]*=next/mu;
                mu=next;
                continue;
            }
            sp_colT(&SE,ys,rhs,n);
            for(int j=0;j<n;j++)rhs[j]=tmp[j]-rhs[j]-c[j];
            sp_row(&SE,xs,rhs+n,p);
        }
        for(int i=0;i<p;i++)rhs[n+i]=-rhs[n+i];
        memset(rhs+n+p,0,(size_t)K*sizeof(*rhs));
        for(int j=0;j<n;j++)tmp[j]=rhs[j]+c[j]; /* G'z - E'y */
        qd->regularization=fmax(1e-11,fmin(1e-7,0.1*mu*terms));
        qd->forcing=mu>final_mu?1e-7:1e-8;
        /* Chord corrector: right after a predictor the Hessian has barely moved,
         * so the previous factorization drives the next recentering steps and
         * only a failed line search pays for a new one. */
        memcpy(save,rhs,(size_t)N*sizeof(*save));
        int reused=0;
        if(chord_left>0&&qd->ready&&!socp_kkt_solve(qd,rhs))reused=1;
        else memcpy(rhs,save,(size_t)N*sizeof(*rhs));
        int accepted=0;
        for(int attempt=0;attempt<2&&!accepted;attempt++){
            if(!reused){
                if(path_factor(qd,n,p,nc,K,data,s,mu,packed,off)||socp_kkt_solve(qd,rhs))goto done;
                chord_left=chord_max;
            } else chord_left--;
            double slope=qd_dot(c,rhs,n)-qd_dot(tmp,rhs,n);
            for(double a=1;a>0x1p-30;a*=.5) {
                for(int j=0;j<n;j++)trial[j]=xs[j]+a*rhs[j];
                double change=barrier_delta(&SG,h,xs,trial,c,n,K,nc,cones,mu,s,slack);
                if(isfinite(change)&&change<=1e-4*a*fmin(0,slope)) {
                    memcpy(xs,trial,(size_t)n*sizeof(*xs));memcpy(s,slack,(size_t)K*sizeof(*s));
                    for(int i=0;i<p;i++)ys[i]+=a*rhs[n+i];
                    accepted=1;if(getenv("GMB_DBG_NT"))fprintf(stderr,"[logstep] a=%.4g slope=%.4g change=%.4g%s\n",a,slope,change,reused?" chord":"");break;
                }
            }
            if(!accepted&&reused){memcpy(rhs,save,(size_t)N*sizeof(*rhs));reused=0;chord_left=0;}
        }
        if(!accepted)break;
    }
done:
    free(off);free(packed);free(rec);free(save);free(data);free(work);socp_kkt_free(qd);spmat_free(&SE);spmat_free(&SG);
    return status;
}
