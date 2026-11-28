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
/* primal_sdptask.c - conic/SDP conversion, unified IPM leg, SDP outer approximation.
 * Verbatim split of primal.c: no logic change. Shares primal_priv.h.
 */
#include "primal_priv.h"
#include "sdp_corrected.h"
#include <stdint.h>

/* =====================================================================
 * SDP path: outer approximation with tangent cuts on lambda_min
 * =====================================================================
 * Standard form: min c'x + sum_j <C_j, X_j>
 *                s.t. linear rows over x (+ terms <A^k, X_j>), X_j >= 0.
 * Each X_j is represented by its upper-triangle entries
 * (p <= q) as free variables; the PSD cone is approximated from outside
 * with linear cuts tangent to the convex function -lambda_min:
 *   -lambda_min(X) >= -lambda_min(X0) - <U U', X - X0>   (U eigenvector)
 * i.e.  <U U', X> >= <U U', X0> - lambda_min(X0).
 * Each round solves an LP (stdform + simplex); cuts are added at the
 * violated points until lambda_min(X_j) >= -tol. */


/* Pack upper-triangle position (p <= q) of a d x d symmetric matrix
 * into a flat index. Used by the bar-variable conversions. */
int bar_pack(int d, int p, int q) { return p * d - p * (p - 1) / 2 + (q - p); }

/* Per PSD block, the converted rows that touch it (ascending: rows are built in
 * increasing order) and their d x d matrices. */
typedef struct { int n, cap; int *row; double **val; } SdpBarList;

/* add the bar terms of original row k into converted row r (dense symmetric).
 * The terms of row k are bkb[bkp[k]] .. bkb[bkp[k+1]-1], in the order they
 * were stored; a block gets an entry for row r when r first touches it.
 * Returns 0, or 1 when an allocation fails. */
static int sdp_bar_row(PRIMALtask_t t, int k, int r, double **symPq, SdpBarList *BL,
                       const int *bkp, const int *bkb) {
    for (int e = bkp[k]; e < bkp[k + 1]; e++) {
        int kb = bkb[e];
        int b = t->barA_bar[kb], m = t->barA_sym[kb], d = t->barDim[b];
        double coef = t->barA_coef[kb];
        SdpBarList *L = &BL[b];
        if (L->n == 0 || L->row[L->n - 1] != r) {
            if (L->n == L->cap) {
                int nc = L->cap ? 2 * L->cap : 8;
                int *a = (int *)realloc(L->row, (size_t)nc * sizeof(int));
                if (!a) return 1;
                L->row = a;
                double **w = (double **)realloc(L->val, (size_t)nc * sizeof(double *));
                if (!w) return 1;
                L->val = w; L->cap = nc;
            }
            if (!(L->val[L->n] = (double *)calloc((size_t)d * d, sizeof(double)))) return 1;
            L->row[L->n++] = r;
        }
        double *M = L->val[L->n - 1];
        for (int p = 0; p < d; p++) for (int q = p; q < d; q++) {
            double sv = (p == q) ? symPq[m][bar_pack(d, p, q)] : 0.5 * symPq[m][bar_pack(d, p, q)];
            double v = coef * sv;
            M[p * d + q] += v; M[q * d + p] = M[p * d + q];
        }
    }
    return 0;
}

/* Free the block data of the conversion: the PSD lists (BL, each matrix and
 * the list arrays) and the SOC and exp/power vectors.  NULL-safe. */
static void sdp_blocks_free(int nb, SdpBarList *BL, int nsv, double **Sval, int nev, double **Eval) {
    if (BL) for (int b = 0; b < nb; b++) {
        for (int e = 0; e < BL[b].n; e++) free(BL[b].val[e]);
        free(BL[b].row); free(BL[b].val); }
    free(BL);
    if (Sval) for (int q = 0; q < nsv; q++) free(Sval[q]);
    free(Sval);
    if (Eval) for (int q = 0; q < nev; q++) free(Eval[q]);
    free(Eval);
}

/* The scalar rows of the converted problem as triplets (row, column, value),
 * in the order the conversion produces them.  sdp_tri_csr merges a repeated
 * position by adding its values in that order, starting from 0.0 -- the sums
 * the dense E2 used to accumulate with +=, -= and = on a fresh zero. */
typedef struct { int n, cap; int *r, *c; double *v; } SdpTri;

/* Append one triplet. 0 ok, 1 out of memory. */
static int sdp_tri_add(SdpTri *T, int r, int c, double v) {
    if (T->n == T->cap) {
        int nc = T->cap ? 2 * T->cap : 1024;
        int *a = (int *)realloc(T->r, (size_t)nc * sizeof(int));
        if (!a) return 1;
        T->r = a;
        a = (int *)realloc(T->c, (size_t)nc * sizeof(int));
        if (!a) return 1;
        T->c = a;
        double *w = (double *)realloc(T->v, (size_t)nc * sizeof(double));
        if (!w) return 1;
        T->v = w;
        T->cap = nc;
    }
    T->r[T->n] = r; T->c[T->n] = c; T->v[T->n] = v; T->n++;
    return 0;
}

/* Order an index list by column (insertion sort for the short rows, a merge
 * sort through `tmp` for the long ones); columns are distinct here. */
static void sdp_sort_cols(int *idx, int len, const int *col, int *tmp) {
    if (len < 32) {
        for (int a = 1; a < len; a++) { int x = idx[a], b = a - 1;
            while (b >= 0 && col[idx[b]] > col[x]) { idx[b + 1] = idx[b]; b--; }
            idx[b + 1] = x; }
        return;
    }
    int h = len / 2;
    sdp_sort_cols(idx, h, col, tmp);
    sdp_sort_cols(idx + h, len - h, col, tmp);
    int a = 0, b = h, o = 0;
    while (a < h && b < len) tmp[o++] = (col[idx[a]] <= col[idx[b]]) ? idx[a++] : idx[b++];
    while (a < h) tmp[o++] = idx[a++];
    while (b < len) tmp[o++] = idx[b++];
    memcpy(idx, tmp, (size_t)len * sizeof(int));
}

/* Compressed rows of m rows and n columns from the triplets: repeated
 * positions summed in emission order, columns strictly ascending, exact
 * zeros dropped.  0 ok, 1 out of memory. */
static int sdp_tri_csr(const SdpTri *T, int m, int n, int **orp, int **oci, double **ov) {
    int nt = T->n;
    int *cnt = (int *)calloc((size_t)m + 1, sizeof(int));
    int *ord = (int *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(int));
    int *pos = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    int *uc = (int *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(int));
    double *uv = (double *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(double));
    int *idx = (int *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(int));
    int *tmp = (int *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(int));
    int *rp = (int *)malloc(((size_t)m + 1) * sizeof(int));
    int *ci = (int *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(int));
    double *v = (double *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(double));
    if (!cnt || !ord || !pos || !uc || !uv || !idx || !tmp || !rp || !ci || !v) {
        free(cnt); free(ord); free(pos); free(uc); free(uv); free(idx); free(tmp);
        free(rp); free(ci); free(v); return 1;
    }
    for (int q = 0; q < nt; q++) cnt[T->r[q] + 1]++;
    for (int k = 0; k < m; k++) cnt[k + 1] += cnt[k];
    for (int q = 0; q < nt; q++) ord[cnt[T->r[q]]++] = q;   /* stable: emission order kept */
    for (int k = m; k > 0; k--) cnt[k] = cnt[k - 1];
    cnt[0] = 0;
    for (int i = 0; i < n; i++) pos[i] = -1;
    int nz = 0;
    for (int k = 0; k < m; k++) {
        int nu = 0;
        for (int q = cnt[k]; q < cnt[k + 1]; q++) { int e = ord[q], c = T->c[e];
            if (pos[c] < 0) { pos[c] = nu; uc[nu] = c; uv[nu] = 0.0 + T->v[e]; nu++; }
            else uv[pos[c]] += T->v[e]; }
        for (int a = 0; a < nu; a++) { pos[uc[a]] = -1; idx[a] = a; }
        sdp_sort_cols(idx, nu, uc, tmp);
        rp[k] = nz;
        for (int a = 0; a < nu; a++) { double x = uv[idx[a]];
            if (x != 0.0) { ci[nz] = uc[idx[a]]; v[nz] = x; nz++; } }
    }
    rp[m] = nz;
    free(cnt); free(ord); free(pos); free(uc); free(uv); free(idx); free(tmp);
    *orp = rp; *oci = ci; *ov = v;
    return 0;
}

/* SDP/conic via primal-dual interior point (Nesterov-Todd).  Converts the task
 * (scalar bounds + ranged rows + PSD bar vars + every cone: QUAD/RQUAD as SOC
 * blocks, PEXP/DEXP/PPOW/RPOW as barrier blocks) to the standard form handled
 * by sdp_ipm(): nonneg scalar slacks + equalities + PSD/SOC/exp blocks.  Ranged
 * rows are split into >= and <=; ranged scalar variables into a nonneg shift
 * plus a cap row.  Used instead of the tangent-cut outer approximation (which
 * is limited by its dense LP master). */
static PRIMALrescodee optimize_sdp_ipm_impl(PRIMALtask_t t, int s);

typedef struct {
    int block, p, q;
    double left, right;
} SdpAffineRow;

typedef struct {
    const double *x, *y;
    double *activity;
    double **barx, **barsj;
} SdpAffinePoint;

/* Recognize complete entrywise links A_i x - X[p,q] = b_i. */
static SdpAffineRow *sdp_affine_rows(PRIMALtask_t t, int scale) {
    int nb = t->numbarvar, nr = t->numcon;
    if (!nb || !nr || !t->numvar || t->numcones || t->nbarC ||
        t->nbarA != nr || t->has_qobj || t->has_qcon || t->has_warm ||
        !t->scaling || t->cbfn || t->progcb || t->optimizer_max_time >= 0.0 ||
        t->lower_obj_cut > -0.5 * DBL_MAX || t->upper_obj_cut < 0.5 * DBL_MAX ||
        iter_cap(t->max_iter_intpnt) <= 1 || getenv("GMB_SDP_HSD")) return NULL;
    for (int j = 0; j < t->numvar; j++)
        if (t->bkx[j] != PRIMAL_BK_FR || t->vartype[j] != PRIMAL_VAR_TYPE_CONT)
            return NULL;
    size_t *offset = calloc((size_t)nb + 1, sizeof(*offset));
    SdpAffineRow *rows = calloc((size_t)nr, sizeof(*rows));
    unsigned char *seen = calloc((size_t)nr, sizeof(*seen));
    double *largest = scale ? calloc((size_t)nr, sizeof(*largest)) : NULL;
    double *mag = scale ? malloc((size_t)nr * sizeof(*mag)) : NULL;
    int imbalanced = 0, use = 0;
    if (!offset || !rows || !seen || (scale && (!largest || !mag))) goto done;
    for (int b = 0; b < nb; b++) {
        size_t d = (size_t)t->barDim[b];
        offset[b+1] = offset[b] + d * (d + 1) / 2;
    }
    if (offset[nb] != (size_t)nr) goto done;
    for (int i = 0; i < nr; i++) {
        if (t->bkc[i] != PRIMAL_BK_FX || !isfinite(t->blc[i])) goto done;
        rows[i].block = -1;
        if (scale) mag[i] = fabs(t->blc[i]);
    }
    for (int k = 0; k < nr; k++) {
        int i = t->barA_con[k], b = t->barA_bar[k], m = t->barA_sym[k];
        if (rows[i].block >= 0 || t->sym_nnz[m] != 1) goto done;
        int p = t->sym_subi[m][0], q = t->sym_subj[m][0];
        double entry = t->barA_coef[k] * t->sym_val[m][0];
        if (entry != (p == q ? -1.0 : -0.5)) goto done;
        int d = t->barDim[b];
        size_t index = offset[b] + (size_t)bar_pack(d, p < q ? p : q, p < q ? q : p);
        if (seen[index]) goto done;
        seen[index] = 1;
        rows[i] = (SdpAffineRow){b, p, q, 0.0, 0.0};
    }
    if (!scale) {
        use = 1;
        goto done;
    }
    for (int j = 0; j < t->numvar; j++) {
        const Col *col = &t->cols[j];
        for (int k = 0; k < col->nz; k++) {
            int i = col->sub[k];
            if (!isfinite(col->val[k])) goto done;
            mag[i] = fmax(mag[i], fabs(col->val[k]));
        }
    }
    for (int i = 0; i < nr; i++) {
        const SdpAffineRow *a = &rows[i];
        double *block_mag = largest + offset[a->block];
        block_mag[a->p] = fmax(block_mag[a->p], mag[i]);
        block_mag[a->q] = fmax(block_mag[a->q], mag[i]);
    }
    for (int b = 0; b < nb; b++) {
        double lo = HUGE_VAL, hi = 0.0;
        for (int p = 0; p < t->barDim[b]; p++) {
            double *v = &largest[offset[b] + p];
            if (*v < 1e-16 || *v > 1e16) goto done;
            lo = fmin(lo, *v);
            hi = fmax(hi, *v);
            *v = 1.0 / sqrt(*v);
        }
        if (hi >= 64.0 * lo) imbalanced = 1;
    }
    for (int i = 0; i < nr; i++) {
        SdpAffineRow *a = &rows[i];
        a->left = largest[offset[a->block] + a->p];
        a->right = largest[offset[a->block] + a->q];
    }
    use = imbalanced;
done:
    free(offset); free(seen); free(largest); free(mag);
    if (!use) { free(rows); return NULL; }
    return rows;
}

/* The auxiliary task owns all work buffers until the original KKT checks
 * pass. Rebuilding X from the original equalities avoids magnifying a
 * scaled equality residual by the inverse congruence. */
static int sdp_affine_lift(PRIMALtask_t t, int s, const SdpAffineRow *rows,
                           const SdpAffinePoint *point) {
    double *activity = point->activity;
    memset(activity, 0, (size_t)t->numcon * sizeof(*activity));
    double primal = t->cfix, dual = t->cfix;
    for (int j = 0; j < t->numvar; j++) {
        const Col *col = &t->cols[j];
        for (int k = 0; k < col->nz; k++)
            activity[col->sub[k]] += col->val[k] * point->x[j];
        primal += t->c[j] * point->x[j];
    }
    for (int i = 0; i < t->numcon; i++) {
        const SdpAffineRow *a = &rows[i];
        int d = t->barDim[a->block];
        size_t p = (size_t)a->p * d + a->q, q = (size_t)a->q * d + a->p;
        double x = activity[i] - t->blc[i];
        double y = point->y[i];
        if (!isfinite(x) || !isfinite(y) ||
            !(fabs((activity[i] - x) - t->blc[i]) <= t->tol_co_pfeas)) return 0;
        point->barx[a->block][p] = point->barx[a->block][q] = x;
        point->barsj[a->block][p] = point->barsj[a->block][q] = -s * y * (p == q ? 1.0 : 0.5);
        dual -= t->blc[i] * y;
    }
    if (!isfinite(primal) || !isfinite(dual) ||
        !(fabs(primal - dual) <= t->tol_co_gap * (1.0 + fabs(primal) + fabs(dual))))
        return 0;
    for (int j = 0; j < t->numvar; j++) {
        const Col *col = &t->cols[j];
        double residual = t->c[j];
        for (int k = 0; k < col->nz; k++) residual += col->val[k] * point->y[col->sub[k]];
        if (!(fabs(residual) <= t->tol_co_dfeas)) return 0;
    }
    for (int b = 0; b < t->numbarvar; b++) {
        int d = t->barDim[b];
        double p = bar_min_eig(d, point->barx[b], NULL);
        double q = bar_min_eig(d, point->barsj[b], NULL);
        if (!isfinite(p) || !isfinite(q) || p < -t->tol_co_pfeas || q < -t->tol_co_dfeas)
            return 0;
    }
    memcpy(t->x, point->x, (size_t)t->numvar * sizeof(*t->x));
    for (int i = 0; i < t->numcon; i++) {
        t->y[i] = point->y[i];
        t->slc[i] = fmin(0.0, t->y[i]);
        t->suc[i] = fmax(0.0, t->y[i]);
    }
    for (int b = 0; b < t->numbarvar; b++) {
        size_t d = (size_t)t->barDim[b], bytes = d * d * sizeof(double);
        memcpy(t->barx[b], point->barx[b], bytes);
        memcpy(t->barsj[b], point->barsj[b], bytes);
    }
    t->pobj = primal;
    t->dobj = dual;
    t->has_sol = 1;
    t->solsta = PRIMAL_SOL_STA_OPTIMAL;
    return 1;
}

enum { SDP_DIAGONAL_DIM = 128, SDP_DIAGONAL_STEPS = 120 };

static double sdp_diagonal_barrier(int d, const double *x, const double *weight,
                                   double mu, DMat *factor) {
    for (int i = 0; i < d; i++)
        memcpy(factor->v[i], x + (size_t)i * d, (size_t)(i+1) * sizeof(*x));
    if (dmat_cholesky(factor, d)) return INFINITY;
    double value = 0.0;
    for (int i = 0; i < d; i++)
        value += weight[i] * x[(size_t)i * d + i] - 2.0 * mu * log(factor->v[i][i]);
    return value;
}

/* X has fixed off-diagonals. Its free diagonal has positive cost w, so
 * the log-det barrier Hessian is mu * (X^-1 .* X^-1). For any X > 0 the
 * inverse also gives a feasible dual block: scale it to diagonal w. */
static int sdp_affine_diagonal_solve(PRIMALtask_t t, int sense) {
    int nr = t->numcon, d = t->numvar;
    if (t->numbarvar != 1 || d < 4 || d > SDP_DIAGONAL_DIM || t->barDim[0] != d ||
        nr != d * (d+1) / 2 || getenv("GMB_SDP_DENSE") || getenv("GMB_SDP_SPARSE"))
        return 0;
    SdpAffineRow *rows = sdp_affine_rows(t, 0);
    if (!rows) return 0;
    int solved = 0, column[SDP_DIAGONAL_DIM];
    double weight[SDP_DIAGONAL_DIM];
    for (int i = 0; i < d; i++) column[i] = -1;
    size_t square = (size_t)d * d;
    double *buffer = malloc((4 * square + 2 * (size_t)nr) * sizeof(*buffer));
    if (!buffer) goto done;
    double *x = buffer, *z = x + square, *inverse = z + square, *hess = inverse + square;
    double *y = hess + square, *activity = y + nr;
    for (int j = 0; j < d; j++) {
        const Col *c = &t->cols[j];
        if (c->nz != 1 || !isfinite(c->val[0]) || c->val[0] == 0.0) goto done;
        const SdpAffineRow *a = &rows[c->sub[0]];
        if (a->p != a->q || column[a->p] >= 0) goto done;
        double w = sense * t->c[j] / c->val[0];
        if (!(w > 0.0) || !isfinite(w) || !isfinite(1.0 / w)) goto done;
        column[a->p] = j;
        weight[a->p] = w;
    }
    for (int r = 0; r < nr; r++) {
        const SdpAffineRow *a = &rows[r];
        double v = a->p == a->q ? 0.0 : -t->blc[r];
        x[(size_t)a->p * d + a->q] = x[(size_t)a->q * d + a->p] = v;
    }
    double *factor_rows[SDP_DIAGONAL_DIM], *hessian_rows[SDP_DIAGONAL_DIM];
    DMat factor = {d, d, factor_rows}, hessian = {d, d, hessian_rows};
    for (int i = 0; i < d; i++) {
        double sum = 1.0 / weight[i];
        for (int j = 0; j < d; j++) sum += fabs(x[(size_t)i * d + j]);
        x[(size_t)i * d + i] = sum;
        factor_rows[i] = z + (size_t)i * d;
        hessian_rows[i] = hess + (size_t)i * d;
    }

    int limit = iter_cap(t->max_iter_intpnt);
    if (limit > SDP_DIAGONAL_STEPS) limit = SDP_DIAGONAL_STEPS;
    double mu = 1.0;
    int iterations = 0;
    for (int stage = 0; stage < 12 && iterations < limit; stage++, mu *= 0.1) {
        for (int it = 0; it < 20 && iterations < limit; it++) {
            iterations++;
            double value = sdp_diagonal_barrier(d, x, weight, mu, &factor);
            if (!isfinite(value)) goto done;
            double step[SDP_DIAGONAL_DIM], old[SDP_DIAGONAL_DIM], scale[SDP_DIAGONAL_DIM];
            double variables[SDP_DIAGONAL_DIM];
            for (int j = 0; j < d; j++) {
                memset(step, 0, (size_t)d * sizeof(*step));
                step[j] = 1.0;
                dmat_chol_solve(&factor, step, d);
                for (int i = 0; i <= j; i++)
                    inverse[(size_t)i * d + j] = inverse[(size_t)j * d + i] = step[i];
                if (!(step[j] > 0.0) || !isfinite(step[j])) goto done;
                scale[j] = sqrt(weight[j] / step[j]);
                old[j] = x[(size_t)j * d + j];
                const Col *c = &t->cols[column[j]];
                variables[column[j]] = (old[j] + t->blc[c->sub[0]]) / c->val[0];
            }
            double primal = t->cfix, dual = t->cfix;
            for (int j = 0; j < d; j++) primal += t->c[j] * variables[j];
            for (int r = 0; r < nr; r++) {
                const SdpAffineRow *a = &rows[r];
                double entry = inverse[(size_t)a->p * d + a->q] * scale[a->p] * scale[a->q];
                y[r] = -sense * (a->p == a->q ? 1.0 : 2.0) * entry;
                dual -= t->blc[r] * y[r];
            }
            if (isfinite(primal) && isfinite(dual) &&
                fabs(primal - dual) <= 0.75 * t->tol_co_gap * (1.0 + fabs(primal) + fabs(dual))) {
                const SdpAffinePoint point = {variables, y, activity, &x, &z};
                if (sdp_affine_lift(t, sense, rows, &point)) {
                    solved = 1;
                    goto done;
                }
                /* The original checks can reject this feasible-barrier point.
                 * Leave the original task to its usual solver in that case. */
                goto done;
            }
            double minus_grad[SDP_DIAGONAL_DIM];
            for (int i = 0; i < d; i++) {
                step[i] = minus_grad[i] = mu * inverse[(size_t)i * d + i] - weight[i];
                for (int j = 0; j <= i; j++) {
                    double v = inverse[(size_t)i * d + j];
                    hessian_rows[i][j] = mu * v * v;
                }
            }
            if (dmat_cholesky(&hessian, d)) goto done;
            dmat_chol_solve(&hessian, step, d);
            double decrement = 0.0;
            for (int i = 0; i < d; i++) decrement += minus_grad[i] * step[i];
            if (!isfinite(decrement)) goto done;
            if (decrement <= 1e-8 * mu) break;
            double alpha = 1.0;
            int accepted = 0;
            for (int bt = 0; bt < 30; bt++, alpha *= 0.5) {
                for (int i = 0; i < d; i++) x[(size_t)i * d + i] = old[i] + alpha * step[i];
                double next = sdp_diagonal_barrier(d, x, weight, mu, &factor);
                if (next <= value - 0.01 * alpha * decrement) {
                    accepted = 1;
                    break;
                }
            }
            if (!accepted) {
                for (int i = 0; i < d; i++) x[(size_t)i * d + i] = old[i];
                break;
            }
        }
    }
done:
    free(buffer);
    free(rows);
    if (solved) tlog(t, "optimal solution found (diagonal affine SDP)\n");
    return solved;
}

enum {
    SDP_AFFINE_BARRIER_ORDER = 32, SDP_AFFINE_BARRIER_VARS = 160,
    SDP_AFFINE_BARRIER_ROWS = SDP_AFFINE_BARRIER_ORDER * (SDP_AFFINE_BARRIER_ORDER + 1) / 2
};

static double sdp_affine_trace(const SdpAffineRow *rows, const Col *col,
                               int d, const double *matrix) {
    double value = 0.0;
    for (int k = 0; k < col->nz; k++) {
        const SdpAffineRow *a = &rows[col->sub[k]];
        double v = matrix[(size_t)a->p * d + a->q];
        value += col->val[k] * (a->p == a->q ? v : 2.0*v);
    }
    return value;
}

static void sdp_affine_matrix(PRIMALtask_t t, const SdpAffineRow *rows,
                              const double *x, double *matrix, int d, int constant) {
    memset(matrix, 0, (size_t)d * d * sizeof(*matrix));
    for (int j = 0; j < t->numvar; j++) {
        const Col *c = &t->cols[j];
        for (int k = 0; k < c->nz; k++) {
            const SdpAffineRow *a = &rows[c->sub[k]];
            matrix[(size_t)a->p * d + a->q] += c->val[k] * x[j];
        }
    }
    for (int i = 0; i < t->numcon; i++) {
        const SdpAffineRow *a = &rows[i];
        double *v = &matrix[(size_t)a->p * d + a->q];
        if (constant) *v -= t->blc[i];
        matrix[(size_t)a->q * d + a->p] = *v;
    }
}

static double sdp_affine_barrier_value(PRIMALtask_t t, const SdpAffineRow *rows,
                                       const double *x, int sense, double mu, double trace_cost, int phase,
                                       double *matrix, DMat *factor) {
    int d = factor->n, n = t->numvar;
    sdp_affine_matrix(t, rows, x, matrix, d, 1);
    if (phase)
        for (int i = 0; i < d; i++) matrix[(size_t)i*d+i] += x[n];
    for (int i = 0; i < d; i++)
        memcpy(factor->v[i], matrix + (size_t)i * d, (size_t)(i+1) * sizeof(*matrix));
    if (dmat_cholesky(factor, d)) return INFINITY;
    double value = phase ? x[n] : 0.0;
    if (!phase)
        for (int j = 0; j < n; j++) value += sense * t->c[j] * x[j];
    for (int i = 0; i < d; i++)
        value += trace_cost * matrix[(size_t)i*d+i] - 2.0 * mu * log(factor->v[i][i]);
    return value;
}

/* Solve the LMI with a log-det barrier in the original scalar variables.
 * A combination A*x = I supplies an interior start when available.
 * Small block-diagonal problems can instead drive a shift tau*I below zero.
 * A cost on the trace
 * that vanishes with mu controls growth in flat directions. For the
 * dual correction, solve the Newton system with the original cost:
 * Z = mu*(W - W*(A*dx)*W), W = X^-1. */
static int sdp_affine_barrier_solve(PRIMALtask_t t, int sense) {
    int n = t->numvar, nr = t->numcon, nb = t->numbarvar;
    if (!nb || nb > SDP_AFFINE_BARRIER_ORDER || !n || n > SDP_AFFINE_BARRIER_VARS ||
        (nb == 1 && n/2 < t->barDim[0]) || (nb > 1 && n > 32) ||
        getenv("GMB_SDP_DENSE") || getenv("GMB_SDP_SPARSE")) return 0;
    int d = 0, offset[SDP_AFFINE_BARRIER_ORDER];
    for (int b = 0; b < nb; b++) {
        if (t->barDim[b] > SDP_AFFINE_BARRIER_ORDER - d) return 0;
        offset[b] = d;
        d += t->barDim[b];
    }
    int packed_size = d * (d+1) / 2;
    if (nr > packed_size) return 0;
    SdpAffineRow *local_rows = sdp_affine_rows(t, 0);
    if (!local_rows) return 0;
    SdpAffineRow rows[SDP_AFFINE_BARRIER_ROWS];
    for (int i = 0; i < nr; i++) {
        rows[i] = local_rows[i];
        rows[i].p += offset[rows[i].block];
        rows[i].q += offset[rows[i].block];
    }
    int solved = 0;
    size_t sq = (size_t)d * d;
    int variables = n + (nb > 1);
    double *storage = malloc((5 * sq + (size_t)variables*variables +
                              (size_t)(variables+1)*packed_size + (size_t)nr) * sizeof(*storage));
    if (!storage) goto done;
    double *xbar = storage, *zbar = xbar + sq, *w = zbar + sq;
    double *product = w + sq, *transform = product + sq;
    double *hbuf = transform + sq, *q = hbuf + (size_t)variables*variables;
    double *y = q + (size_t)variables*packed_size, *activity = y + nr;
    double *lp[SDP_AFFINE_BARRIER_ORDER], *hp[SDP_AFFINE_BARRIER_VARS+1];
    double *primal_blocks[SDP_AFFINE_BARRIER_ORDER], *dual_blocks[SDP_AFFINE_BARRIER_ORDER];
    size_t block_start = 0;
    for (int b = 0; b < nb; b++) {
        primal_blocks[b] = xbar + block_start;
        dual_blocks[b] = zbar + block_start;
        block_start += (size_t)t->barDim[b] * t->barDim[b];
    }
    DMat factor = {d, d, lp}, hessian = {n, n, hp};
    for (int j = 0; j < d; j++) lp[j] = zbar + (size_t)j * d;
    for (int j = 0; j < variables; j++) hp[j] = hbuf + (size_t)j * variables;

    double x[SDP_AFFINE_BARRIER_VARS+1] = {0}, direction[SDP_AFFINE_BARRIER_VARS+1];
    double step[SDP_AFFINE_BARRIER_VARS+1], gradient[SDP_AFFINE_BARRIER_VARS+1];
    const double root_two = sqrt(2.0);
    double trace[SDP_AFFINE_BARRIER_VARS+1];
    trace[n] = d;
    for (int i = 0; i < n; i++) {
        const Col *col = &t->cols[i];
        if (!col->nz || !isfinite(t->c[i])) goto done;
        for (int k = 0; k < col->nz; k++)
            if (!isfinite(col->val[k])) goto done;
        x[i] = 1.0;
        sdp_affine_matrix(t, rows, x, xbar, d, 0);
        x[i] = 0.0;
        for (int j = 0; j <= i; j++) hp[i][j] = sdp_affine_trace(rows, &t->cols[j], d, xbar);
        trace[i] = 0.0;
        for (int j = 0; j < d; j++) trace[i] += xbar[(size_t)j*d+j];
        direction[i] = trace[i];
    }
    if (dmat_cholesky(&hessian, n)) goto done;
    dmat_chol_solve(&hessian, direction, n);
    sdp_affine_matrix(t, rows, direction, xbar, d, 0);
    double row_norm[SDP_AFFINE_BARRIER_ORDER] = {0};
    int identity = 1;
    for (int r = 0; r < nr; r++) {
        const SdpAffineRow *a = &rows[r];
        row_norm[a->p] += fabs(t->blc[r]);
        if (a->p != a->q) row_norm[a->q] += fabs(t->blc[r]);
        double want = a->p == a->q ? 1.0 : 0.0;
        if (!(fabs(xbar[(size_t)a->p*d+a->q] - want) <= 1e-10)) identity = 0;
    }
    double scale = 1.0;
    for (int j = 0; j < d; j++) scale = fmax(scale, 1.0 + row_norm[j]);
    if (identity) {
        for (int j = 0; j < n; j++) x[j] = scale * direction[j];
    } else {
        if (nb == 1) goto done;
        x[n] = scale;
    }
    int limit = iter_cap(t->max_iter_intpnt);
    int cap = nb == 1 ? SDP_DIAGONAL_STEPS : 240;
    if (limit > cap) limit = cap;

    int iterations = 0;
    int phase = !identity;
restart_barrier:;
    int system = n + phase;
    double mu = phase ? 0.1 : 1.0;
    for (int stage = 0; stage < 12 && iterations < limit; stage++, mu *= 0.1) {
        double trace_cost = phase ? 0.0 : mu / (nb == 1 ? scale : fmax(scale, 1e4));
        for (int it = 0; it < 28 && iterations < limit; it++) {
            iterations++;
            double value = sdp_affine_barrier_value(t, rows, x, sense, mu, trace_cost,
                                                    phase, xbar, &factor);
            if (!isfinite(value)) goto done;
            memset(w, 0, sq * sizeof(*w));
            for (int j = 0; j < d; j++) for (int i = j; i < d; i++) {
                double v = i == j ? 1.0 : 0.0;
                for (int k = j; k < i; k++) v -= lp[i][k] * w[(size_t)k*d+j];
                w[(size_t)i*d+j] = v / lp[i][i];
            }
            for (int j = 0; j < system; j++) {
                if (j == n) {
                    for (int i = 0; i < d; i++) for (int k = 0; k < d; k++)
                        product[(size_t)i*d+k] = w[(size_t)k*d+i];
                } else {
                    const Col *col = &t->cols[j];
                    memset(product, 0, sq * sizeof(*product));
                    for (int k = 0; k < col->nz; k++) {
                        const SdpAffineRow *a = &rows[col->sub[k]];
                        double v = col->val[k];
                        for (int i = a->q; i < d; i++)
                            product[(size_t)a->p*d+i] += v * w[(size_t)i*d+a->q];
                        if (a->p != a->q)
                            for (int i = a->p; i < d; i++)
                                product[(size_t)a->q*d+i] += v * w[(size_t)i*d+a->p];
                    }
                }
                double *feature = q + (size_t)j*packed_size;
                double tr = 0.0;
                int packed = 0;
                for (int i = 0; i < d; i++) for (int l = i; l < d; l++) {
                    double v = 0.0;
                    for (int k = 0; k <= i; k++) v += w[(size_t)i*d+k] * product[(size_t)k*d+l];
                    feature[packed++] = i == l ? v : root_two * v;
                    if (i == l) tr += v;
                }
                double cost = phase ? (j == n ? 1.0 : 0.0) : sense * t->c[j];
                gradient[j] = mu * tr - cost;
                direction[j] = (gradient[j] - trace_cost * trace[j]) / mu;
                for (int k = 0; k < j; k++) hp[k][j] = 0.0;
                /* Modified Gram-Schmidt with a second pass. Working with
                 * the whitened matrices avoids factoring a Gram matrix. */
                for (int pass = 0; pass < 2; pass++) for (int k = 0; k < j; k++) {
                    const double *previous = q + (size_t)k*packed_size;
                    double projection = dvec_dot(packed_size, feature, previous);
                    dvec_axpy(packed_size, -projection, previous, feature);
                    hp[k][j] += projection;
                }
                double norm = dvec_norm2(packed_size, feature);
                if (!(norm > 0.0) || !isfinite(norm)) goto done;
                hp[j][j] = norm;
                for (int k = 0; k < packed_size; k++) feature[k] /= norm;
            }
            for (int i = 0; i < system; i++) {
                double v = direction[i];
                for (int j = 0; j < i; j++) v -= hp[j][i] * direction[j];
                direction[i] = v / hp[i][i];
            }
            for (int i = system-1; i >= 0; i--) {
                double v = direction[i];
                for (int j = i+1; j < system; j++) v -= hp[i][j] * direction[j];
                direction[i] = v / hp[i][i];
            }

            if (!phase && stage > 0) {
                for (int i = 0; i < n; i++) {
                    double v = gradient[i] / mu;
                    for (int j = 0; j < i; j++) v -= hp[j][i] * step[j];
                    step[i] = v / hp[i][i];
                }
                memset(activity, 0, (size_t)packed_size * sizeof(*activity));
                for (int i = 0; i < n; i++)
                    dvec_axpy(packed_size, -step[i], q + (size_t)i*packed_size, activity);
                int packed = 0;
                for (int i = 0; i < d; i++) for (int j = i; j < d; j++) {
                    double v = activity[packed++];
                    v = i == j ? 1.0 + v : v / root_two;
                    transform[(size_t)i*d+j] = transform[(size_t)j*d+i] = v;
                }
                memset(product, 0, sq * sizeof(*product));
                for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) {
                    double v = transform[(size_t)i*d+j];
                    for (int k = 0; k <= j; k++) product[(size_t)i*d+k] += v * w[(size_t)j*d+k];
                }
                double primal = t->cfix, dual = t->cfix;
                for (int j = 0; j < n; j++) primal += t->c[j] * x[j];
                for (int r = 0; r < nr; r++) {
                    const SdpAffineRow *a = &rows[r];
                    double p = 0.0;
                    for (int k = a->p; k < d; k++) p += w[(size_t)k*d+a->p] * product[(size_t)k*d+a->q];
                    y[r] = -sense * mu * (a->p == a->q ? p : 2.0*p);
                    dual -= t->blc[r] * y[r];
                }
                const SdpAffinePoint point = {x, y, activity, primal_blocks, dual_blocks};
                if (isfinite(primal) && isfinite(dual) &&
                    fabs(primal - dual) <= t->tol_co_gap * (1.0 + fabs(primal) + fabs(dual)) &&
                    sdp_affine_lift(t, sense, local_rows, &point)) {
                    solved = 1;
                    goto done;
                }
            }
            double decrement = 0.0;
            for (int j = 0; j < system; j++)
                decrement += (gradient[j] - trace_cost * trace[j]) * direction[j];
            if (!isfinite(decrement)) goto done;
            if (decrement <= 1e-8 * mu) break;
            double alpha = 1.0;
            int accepted = 0;
            for (int bt = 0; bt < 42; bt++, alpha *= 0.5) {
                for (int j = 0; j < system; j++) step[j] = x[j] + alpha * direction[j];
                double f = sdp_affine_barrier_value(t, rows, step, sense, mu, trace_cost,
                                                    phase, xbar, &factor);
                if (f <= value - 0.01 * alpha * decrement) {
                    memcpy(x, step, (size_t)system * sizeof(*x));
                    if (phase && x[n] < -1e-5) {
                        phase = 0;
                        goto restart_barrier;
                    }
                    accepted = 1;
                    break;
                }
            }
            if (!accepted) break;
        }
    }
done:
    free(storage);
    free(local_rows);
    if (solved) tlog(t, "optimal solution found (affine SDP log-det barrier)\n");
    return solved;
}

enum { THETA_DIM = 64, THETA_SEARCH_NODES = 4096 };

typedef struct {
    int dim, size, budget;
    uint64_t edge[THETA_DIM], independent;
} ThetaGraph;

static int sdp_vertex_count(uint64_t vertices) {
    int count = 0;
    for (; vertices; vertices &= vertices-1) count++;
    return count;
}

static void theta_independent(ThetaGraph *g, uint64_t open, uint64_t chosen, int count) {
    if (g->budget <= 0 || count + sdp_vertex_count(open) <= g->size) return;
    g->budget--;
    if (!open) {
        g->size = count;
        g->independent = chosen;
        return;
    }
    int vertex = -1, degree = -1;
    for (int i = 0; i < g->dim; i++) {
        if (!(open & (UINT64_C(1) << i))) continue;
        int d = sdp_vertex_count(open & g->edge[i]);
        if (d > degree || d <= 1) { vertex = i; degree = d; }
        if (d <= 1) break;
    }
    uint64_t bit = UINT64_C(1) << vertex;
    open &= ~bit;
    theta_independent(g, open & ~g->edge[vertex], chosen | bit, count+1);
    /* An independent set can include a leaf by replacing its neighbor. */
    if (degree > 1) theta_independent(g, open, chosen, count);
}

/* A partition matching the independent set has one selected vertex per
 * clique. Assign every other vertex to an adjacent clique anchor. */
static int theta_partition(ThetaGraph *g, uint64_t open, const uint64_t *domain,
                           int *anchor) {
    if (!open) return 1;
    if (g->budget <= 0) return 0;
    g->budget--;
    int vertex = -1, smallest = g->dim+1;
    for (int i = 0; i < g->dim; i++) {
        if (!(open & (UINT64_C(1) << i))) continue;
        int choices = sdp_vertex_count(domain[i]);
        if (choices == 0) return 0;
        if (choices < smallest) { vertex = i; smallest = choices; }
    }
    open &= ~(UINT64_C(1) << vertex);
    for (int k = 0; k < g->dim; k++) {
        uint64_t bit = UINT64_C(1) << k;
        if (!(domain[vertex] & bit)) continue;
        uint64_t next[THETA_DIM];
        memcpy(next, domain, (size_t)g->dim * sizeof(*next));
        uint64_t conflicts = open & ~g->edge[vertex];
        for (int i = 0; i < g->dim; i++)
            if (conflicts & (UINT64_C(1) << i)) next[i] &= ~bit;
        if (theta_partition(g, open, next, anchor)) {
            anchor[vertex] = k;
            return 1;
        }
    }
    return 0;
}

/* min t with t I plus free edge entries minus ee' positive semidefinite.
 * Matching independent and clique partition sizes give both KKT points. */
static int sdp_affine_theta_solve(PRIMALtask_t t, int s) {
    int nr = t->numcon, nx = t->numvar;
    if (s != 1 || t->numbarvar != 1 || t->barDim[0] < 2 || t->barDim[0] > THETA_DIM ||
        getenv("GMB_NO_SDP_THETA") || getenv("GMB_SDP_DENSE") || getenv("GMB_SDP_SPARSE"))
        return 0;
    int d = t->barDim[0], diagonal = -1;
    for (int j = 0; j < nx; j++) {
        if (t->c[j] == 0.0) {
            if (t->cols[j].nz != 1) return 0;
        } else {
            if (t->c[j] != 1.0 || diagonal >= 0 || t->cols[j].nz != d) return 0;
            diagonal = j;
        }
    }
    if (diagonal < 0 || nr != d*(d+1)/2) return 0;
    for (int i = 0; i < nr; i++) if (t->blc[i] != 1.0) return 0;
    SdpAffineRow *rows = sdp_affine_rows(t, 0);
    if (!rows) return 0;

    int solved = 0;
    double *work = NULL;
    ThetaGraph g = {.dim = d, .budget = THETA_SEARCH_NODES};
    const Col *trace = &t->cols[diagonal];
    for (int k = 0; k < d; k++) {
        const SdpAffineRow *a = &rows[trace->sub[k]];
        if (a->p != a->q || trace->val[k] != 1.0) goto done;
    }
    for (int j = 0; j < nx; j++) {
        if (j == diagonal) continue;
        const Col *col = &t->cols[j];
        const SdpAffineRow *a = &rows[col->sub[0]];
        uint64_t bit = UINT64_C(1) << a->q;
        if (a->p == a->q || (g.edge[a->p] & bit) ||
            !isfinite(col->val[0]) || col->val[0] == 0.0)
            goto done;
        g.edge[a->p] |= bit;
        g.edge[a->q] |= UINT64_C(1) << a->p;
    }
    uint64_t vertices = UINT64_MAX >> (THETA_DIM-d);
    theta_independent(&g, vertices, 0, 0);
    if (!g.independent) goto done;
    uint64_t domain[THETA_DIM];
    int anchor[THETA_DIM];
    for (int i = 0; i < d; i++) {
        domain[i] = g.edge[i] & g.independent;
        anchor[i] = i;
    }
    g.budget = THETA_SEARCH_NODES;
    if (!theta_partition(&g, vertices & ~g.independent, domain, anchor)) goto done;

    work = calloc((size_t)nx+2*(size_t)(nr+d*d), sizeof(*work));
    if (!work) goto done;
    double *x = work, *y = x+nx, *activity = y+nr;
    double *barx[] = {activity+nr}, *barsj[] = {barx[0]+d*d};
    x[diagonal] = g.size;
    for (int j = 0; j < nx; j++) {
        if (j == diagonal) continue;
        const Col *col = &t->cols[j];
        const SdpAffineRow *a = &rows[col->sub[0]];
        if (anchor[a->p] == anchor[a->q]) x[j] = g.size / col->val[0];
    }
    for (int r = 0; r < nr; r++) {
        const SdpAffineRow *a = &rows[r];
        if ((g.independent & (UINT64_C(1) << a->p)) &&
            (g.independent & (UINT64_C(1) << a->q)))
            y[r] = -(a->p == a->q ? 1.0 : 2.0)/g.size;
    }
    const SdpAffinePoint point = {x, y, activity, barx, barsj};
    solved = sdp_affine_lift(t, s, rows, &point);
done:
    free(work);
    free(rows);
    if (solved) tlog(t,"optimal solution found (theta clique certificate)\n");
    return solved;
}

enum { MOMENT_SEARCH_NODES = 32768, MOMENT_PROJECTIONS = 64 };

typedef struct {
    PRIMALtask_t task;
    const SdpAffineRow *rows;
    int dim, budget;
    uint64_t conflict[SDP_AFFINE_BARRIER_ORDER], best;
    double value;
} SdpMomentSearch;

static int moment_selected(uint64_t mask, int i) {
    return (mask & (UINT64_C(1) << i)) != 0;
}

static int moment_pair_selected(uint64_t mask, const SdpAffineRow *row) {
    uint64_t pair = (UINT64_C(1) << row->p) | (UINT64_C(1) << row->q);
    return (mask & pair) == pair;
}

static void moment_consider(SdpMomentSearch *search, uint64_t mask) {
    PRIMALtask_t t = search->task;
    double value = 0.0;
    for (int r = 0; r < t->numcon; r++) {
        const SdpAffineRow *a = &search->rows[r];
        if (moment_pair_selected(mask, a)) value += (a->p == a->q ? 1.0 : 2.0)*t->blc[r];
    }
    if (!isfinite(value) || value <= search->value) return;
    for (int j = 0; j < t->numvar; j++) {
        const Col *col = &t->cols[j];
        double dot = 0.0;
        for (int k = 0; k < col->nz; k++) {
            const SdpAffineRow *a = &search->rows[col->sub[k]];
            if (moment_pair_selected(mask, a)) dot += (a->p == a->q ? 1.0 : 2.0)*col->val[k];
        }
        if (!(fabs(dot-t->c[j]) <= fmin(1e-9,t->tol_co_dfeas))) return;
    }
    search->value = value;
    search->best = mask;
}

static void moment_enumerate(SdpMomentSearch *search, uint64_t pool, uint64_t mask,
                            int remaining) {
    if (search->budget <= 0 || sdp_vertex_count(pool) < remaining) return;
    search->budget--;
    if (!remaining) { moment_consider(search, mask); return; }
    for (int i = 0; i < search->dim && search->budget > 0; i++) {
        uint64_t bit = UINT64_C(1) << i;
        if (!(pool & bit)) continue;
        pool &= ~bit;
        moment_enumerate(search, pool & ~search->conflict[i], mask | bit, remaining-1);
    }
}

/* The relations Z_ii = Z_ia allow Boolean rank-one candidates anchored
 * at v_a = 1. A sum over the trailing square fixes the cardinality. */
static uint64_t sdp_moment_support(PRIMALtask_t t, const SdpAffineRow *rows, int d) {
    uint64_t links[SDP_AFFINE_BARRIER_ORDER] = {0};
    SdpMomentSearch search = {t, rows, d, MOMENT_SEARCH_NODES, {0}, 0, -INFINITY};
    for (int j = 0; j < t->numvar; j++) {
        const Col *col = &t->cols[j];
        if (t->c[j] != 0.0 || col->nz == 0 || col->nz > 2) continue;
        const SdpAffineRow *a = &rows[col->sub[0]];
        if (col->nz == 1) {
            if (a->p != a->q && col->val[0] != 0.0) {
                search.conflict[a->p] |= UINT64_C(1) << a->q;
                search.conflict[a->q] |= UINT64_C(1) << a->p;
            }
            continue;
        }
        const SdpAffineRow *b = &rows[col->sub[1]];
        const SdpAffineRow *diag = a->p == a->q ? a : b;
        const SdpAffineRow *off = diag == a ? b : a;
        int k = diag == a ? 0 : 1;
        if (diag->p != diag->q || off->p == off->q || col->val[k] == 0.0 ||
            col->val[k] != -2.0*col->val[1-k]) continue;
        int pivot = off->p == diag->p ? off->q : off->q == diag->p ? off->p : -1;
        if (pivot >= 0) links[pivot] |= UINT64_C(1) << diag->p;
    }
    int anchor = 0;
    while (anchor < d && sdp_vertex_count(links[anchor]) != d-1) anchor++;
    if (anchor == d) return 0;
    for (int j = 0; j < t->numvar; j++) {
        const Col *col = &t->cols[j];
        if (col->nz != (d-1)*d/2 || !(t->c[j] > 0.0) || !(col->val[0] > 0.0)) continue;
        int same = 1;
        for (int k = 0; k < col->nz; k++) {
            const SdpAffineRow *a = &rows[col->sub[k]];
            if (a->p == anchor || a->q == anchor || col->val[k] != col->val[0]) same = 0;
        }
        double count = sqrt(t->c[j]/col->val[0]);
        if (!same || !(count >= 1.0 && count <= d-1) || count != floor(count)) continue;
        uint64_t pool = links[anchor] & ~search.conflict[anchor];
        moment_enumerate(&search, pool, UINT64_C(1) << anchor, (int)count);
        return search.best;
    }
    return 0;
}

/* Project a symmetric matrix onto the PSD cone in v's orthogonal complement. */
static int moment_psd_projection(int d, const double *v, double norm, double *matrix,
                                 double *projected) {
    double mv[d], values[d], vectors[d*d];
    for (int i = 0; i < d; i++) mv[i] = dvec_dot(d, matrix+i*d, v)/norm;
    double center = dvec_dot(d, mv, v)/norm;
    for (int i = 0; i < d; i++) {
        values[i] = NAN;
        for (int j = 0; j < d; j++)
            matrix[i*d+j] += center*v[i]*v[j] - mv[i]*v[j] - v[i]*mv[j];
    }
    dmat_eig_jacobi(d, matrix, values, vectors);
    for (int i = 0; i < d; i++) if (!isfinite(values[i])) return 0;
    for (int i = 0; i < d; i++) for (int j = 0; j <= i; j++) {
        double z = 0.0;
        for (int k = 0; k < d; k++)
            z += fmax(values[k], 0.0)*vectors[i*d+k]*vectors[j*d+k];
        projected[i*d+j] = projected[j*d+i] = z;
    }
    return 1;
}

/* Douglas–Rachford on the affine space X = A(x)-B, Xv=0 and the
 * complementary PSD face. Factor the two affine projection systems once. */
static int sdp_moment_project(PRIMALtask_t t, const SdpAffineRow *rows, int d,
                              uint64_t mask) {
    int n = t->numvar, nr = t->numcon;
    size_t dn = (size_t)d*n;
    double *storage = calloc((size_t)nr*n + (size_t)n*n + 2*dn, sizeof(*storage));
    if (!storage) return 0;
    double *a = storage, *gram = a+(size_t)nr*n, *kernel = gram+(size_t)n*n;
    double *right_inverse = kernel+dn;
    double x[n], y[nr], activity[nr], v[d], bv[d], mat[d*d], w[d*d], tmp[d*d], psd[d*d];
    double *grows[n], *srows[d], *xrows[d], schur[d*d];
    DMat G = {n,n,grows}, S = {d,d,srows}, lifted = {d,d,xrows};
    for (int j = 0; j < n; j++) grows[j] = gram+(size_t)j*n;
    for (int i = 0; i < d; i++) {
        srows[i] = schur+i*d;
        xrows[i] = tmp+i*d;
        v[i] = moment_selected(mask, i);
        bv[i] = 0.0;
    }
    double norm = sdp_vertex_count(mask), scale = 1.0;
    for (int r = 0; r < nr; r++) {
        const SdpAffineRow *p = &rows[r];
        double b = t->blc[r];
        bv[p->p] += b*v[p->q];
        if (p->p != p->q) bv[p->q] += b*v[p->p];
        y[r] = moment_pair_selected(mask, p) ? (p->p == p->q ? -1.0 : -2.0) : 0.0;
        scale = fmax(scale, 2.0*fabs(b));
    }
    if (!isfinite(scale)) { free(storage); return 0; }
    for (int j = 0; j < n; j++) {
        const Col *col = &t->cols[j];
        for (int i = 0; i < col->nz; i++) {
            int row = col->sub[i];
            const SdpAffineRow *p = &rows[row];
            double b = col->val[i];
            a[(size_t)row*n+j] = b;
            kernel[(size_t)p->p*n+j] += b*v[p->q];
            if (p->p != p->q) kernel[(size_t)p->q*n+j] += b*v[p->p];
        }
    }
    for (int j = 0; j < n; j++) {
        const Col *col = &t->cols[j];
        for (int i = 0; i < col->nz; i++) {
            int row = col->sub[i];
            double b = col->val[i]*(rows[row].p == rows[row].q ? 1.0 : 2.0);
            dvec_axpy(j+1, b, a+(size_t)row*n, grows[j]);
        }
    }
    int solved = 0;
    if (dmat_cholesky(&G, n)) goto done;
    for (int i = 0; i < d; i++) {
        double *dst = right_inverse+(size_t)i*n;
        memcpy(dst, kernel+(size_t)i*n, (size_t)n*sizeof(*dst));
        dmat_chol_solve(&G, dst, n);
    }
    for (int i = 0; i < d; i++) for (int j = 0; j <= i; j++)
        srows[i][j] = dvec_dot(n, kernel+(size_t)i*n, right_inverse+(size_t)j*n);
    if (dmat_cholesky(&S, d)) goto done;
    for (int i = 0; i < d; i++) for (int j = 0; j < d; j++)
        w[i*d+j] = scale*((i == j ? 1.0 : 0.0)-v[i]*v[j]/norm);

    int limit = iter_cap(t->max_iter_intpnt);
    if (limit > MOMENT_PROJECTIONS) limit = MOMENT_PROJECTIONS;
    for (int it = 0; it < limit; it++) {
        for (int r = 0; r < nr; r++) {
            const SdpAffineRow *p = &rows[r];
            mat[p->p*d+p->q] = mat[p->q*d+p->p] = w[p->p*d+p->q]+t->blc[r];
        }
        for (int j = 0; j < n; j++) x[j] = sdp_affine_trace(rows, &t->cols[j], d, mat);
        dmat_chol_solve(&G, x, n);
        double rhs[d];
        for (int i = 0; i < d; i++) rhs[i] = bv[i]-dvec_dot(n, kernel+(size_t)i*n, x);
        dmat_chol_solve(&S, rhs, d);
        for (int i = 0; i < d; i++) dvec_axpy(n, rhs[i], right_inverse+(size_t)i*n, x);
        sdp_affine_matrix(t, rows, x, mat, d, 1);
        for (int i = 0; i < d; i++) for (int j = 0; j < d; j++)
            tmp[i*d+j] = mat[i*d+j]+v[i]*v[j]/norm;
        if (dmat_cholesky(&lifted, d) == 0) {
            double *primal[] = {mat}, *dual[] = {psd};
            const SdpAffinePoint point = {x, y, activity, primal, dual};
            if (sdp_affine_lift(t, 1, rows, &point)) { solved = 1; break; }
        }
        for (int i = 0; i < d*d; i++) {
            tmp[i] = 2.0*mat[i]-w[i];
            if (!isfinite(tmp[i])) goto done;
        }
        if (!moment_psd_projection(d, v, norm, tmp, psd)) goto done;
        for (int i = 0; i < d*d; i++) w[i] += 1.9*(psd[i]-mat[i]);
    }
done:
    free(storage);
    return solved;
}

static int sdp_affine_moment_solve(PRIMALtask_t t, int s) {
    if (s != 1 || t->numbarvar != 1 || t->barDim[0] < 4 ||
        t->barDim[0] > SDP_AFFINE_BARRIER_ORDER || t->numvar > SDP_AFFINE_BARRIER_VARS ||
        getenv("GMB_NO_SDP_MOMENT") || getenv("GMB_SDP_DENSE") || getenv("GMB_SDP_SPARSE"))
        return 0;
    int d = t->barDim[0];
    if (t->numcon != d*(d+1)/2) return 0;
    int links = 0, cardinality = 0;
    for (int j = 0; j < t->numvar; j++) {
        if (t->cols[j].nz == 2 && t->c[j] == 0.0) links++;
        if (t->cols[j].nz == (d-1)*d/2 && t->c[j] > 0.0) cardinality = 1;
    }
    if (links < d-1 || !cardinality) return 0;
    SdpAffineRow *rows = sdp_affine_rows(t, 0);
    if (!rows) return 0;
    uint64_t mask = sdp_moment_support(t, rows, d);
    int solved = mask && sdp_moment_project(t, rows, d, mask);
    free(rows);
    if (solved) tlog(t, "optimal solution found (rank-one moment certificate)\n");
    return solved;
}

enum { SHARED_PSD_SCALARS = 24, SHARED_PSD_BLOCKS = 24 };

/* Solve min a*u + c'z with shared diagonals 0 <= v <= V, u >= 0
 * and |A_i z| <= sqrt(u*v), using an LP at unit radius. */
static int sdp_shared_diagonal_solve(PRIMALtask_t t, int s) {
    int nx = t->numvar, nr = t->numcon, nb = t->numbarvar, cap_block = -1;
    if (nx < 3 || nx > SHARED_PSD_SCALARS || nb < 3 || nb > SHARED_PSD_BLOCKS ||
        getenv("GMB_NO_SDP_SHARED_DIAGONAL") || getenv("GMB_SDP_DENSE") || getenv("GMB_SDP_SPARSE"))
        return 0;
    for (int b = 0; b < nb; b++) {
        if (t->barDim[b] == 1 && cap_block < 0) cap_block = b;
        else if (t->barDim[b] != 2) return 0;
    }
    if (cap_block < 0 || nr != 3*(nb-1)+1) return 0;
    SdpAffineRow *rows = sdp_affine_rows(t, 0);
    if (!rows) return 0;

    int row_col[nr], count[nr], diag[2] = {-1,-1}, solved = 0, cap_row = -1;
    double row_coefficient[nr], diagonal_scale[2] = {0.0,0.0};
    memset(count,0,sizeof(count));
    StdForm *sf = NULL;
    double *storage = NULL;
    for (int j = 0; j < nx; j++) {
        const Col *col = &t->cols[j];
        if (!isfinite(t->c[j])) goto done;
        for (int k = 0; k < col->nz; k++) {
            int r = col->sub[k];
            if (!isfinite(col->val[k]) || col->val[k] == 0.0) goto done;
            row_col[r] = j;
            row_coefficient[r] = col->val[k];
            count[r]++;
        }
    }
    for (int r = 0; r < nr; r++) {
        const SdpAffineRow *a = &rows[r];
        if (a->block == cap_block) {
            if (count[r] != 1) goto done;
            cap_row = r;
        } else {
            if (t->blc[r] != 0.0) goto done;
            if (a->p != a->q) continue;
            if (count[r] != 1) goto done;
            int p = a->p;
            if (diag[p] < 0) {
                diag[p] = row_col[r];
                diagonal_scale[p] = row_coefficient[r];
            } else if (diag[p] != row_col[r] || diagonal_scale[p] != row_coefficient[r]) goto done;
        }
    }
    if (diag[0] < 0 || diag[1] < 0 || diag[0] == diag[1] || cap_row < 0) goto done;
    int vslot = row_col[cap_row] == diag[0] ? 0 : 1;
    int vvar = diag[vslot], uvar = diag[1-vslot];
    double cap_scale = row_coefficient[cap_row]/diagonal_scale[vslot];
    double cap = t->blc[cap_row]/cap_scale;
    double unit_cost = s*t->c[uvar]/diagonal_scale[1-vslot];
    if (row_col[cap_row] != vvar || !(cap_scale < 0.0) ||
        !(cap > 0.0 && isfinite(cap) && unit_cost > 0.0 && isfinite(unit_cost)) ||
        t->c[vvar] != 0.0)
        goto done;

    /* Build the small LP in its two-sided form and reuse the simplex route. */
    int n = nx-2, m = nb-1;
    int ptr[SHARED_PSD_SCALARS+1], sub[SHARED_PSD_SCALARS*SHARED_PSD_BLOCKS];
    double val[SHARED_PSD_SCALARS*SHARED_PSD_BLOCKS];
    double lo[SHARED_PSD_SCALARS], hi[SHARED_PSD_SCALARS], cost[SHARED_PSD_SCALARS];
    double lower[SHARED_PSD_BLOCKS], upper[SHARED_PSD_BLOCKS];
    for (int i = 0; i < m; i++) { lower[i] = -1.0; upper[i] = 1.0; }
    int nz = 0, lp_col = 0;
    for (int j = 0; j < nx; j++) {
        const Col *col = &t->cols[j];
        int diagonal = j == uvar || j == vvar;
        if (!diagonal) {
            ptr[lp_col] = nz;
            lo[lp_col] = -INF;
            hi[lp_col] = INF;
            cost[lp_col] = s*t->c[j];
        }
        for (int k = 0; k < col->nz; k++) {
            const SdpAffineRow *a = &rows[col->sub[k]];
            if ((a->p == a->q) != diagonal) goto done;
            if (diagonal) continue;
            sub[nz] = a->block-(a->block > cap_block);
            val[nz++] = col->val[k];
        }
        if (!diagonal) lp_col++;
    }
    ptr[n] = nz;
    sf = stdform_build(n,m,cost,NULL,NULL,NULL,0,lo,hi,lower,upper,ptr,sub,val);
    if (!sf) goto done;
    storage = calloc(2*(size_t)sf->n + (size_t)sf->m, sizeof(*storage));
    if (!storage) goto done;
    double *xt = storage, *ystd = xt+sf->n, *zstd = ystd+sf->m;
    if (solve_std_routed(sf->Aptr,sf->Arow,sf->Aval,NULL,NULL,NULL,sf->m,sf->n,sf->b,sf->c,t,
                         xt,ystd,zstd,NULL,NULL,STD_METHOD_MIP_SLACK,NULL,NULL) != STD_OPT)
        goto done;
    double unit[SHARED_PSD_SCALARS], lp_y[SHARED_PSD_BLOCKS];
    stdform_map_x(sf,xt,unit);
    stdform_map_y(sf,ystd,lp_y);
    double support = -dvec_dot(n,cost,unit);
    double radius = 0.5*support*cap/unit_cost;
    double u = radius*(radius/cap);
    if (!(radius > 0.0 && isfinite(u))) goto done;

    double x[SHARED_PSD_SCALARS], y[3*SHARED_PSD_BLOCKS], activity[3*SHARED_PSD_BLOCKS];
    double primal[4*SHARED_PSD_BLOCKS], dual[4*SHARED_PSD_BLOCKS];
    double *pblocks[SHARED_PSD_BLOCKS], *dblocks[SHARED_PSD_BLOCKS];
    double weight = 0.0;
    for (int i = 0; i < m; i++) weight += fabs(lp_y[i]);
    lp_col = 0;
    for (int j = 0; j < nx; j++) {
        if (j == uvar) x[j] = u/diagonal_scale[1-vslot];
        else if (j == vvar) x[j] = cap/diagonal_scale[vslot];
        else x[j] = radius*unit[lp_col++];
    }
    int offset = 0;
    for (int b = 0; b < nb; b++) {
        pblocks[b] = primal+offset;
        dblocks[b] = dual+offset;
        offset += t->barDim[b]*t->barDim[b];
    }
    for (int r = 0; r < nr; r++) {
        const SdpAffineRow *a = &rows[r];
        if (r == cap_row) {
            y[r] = s*weight*(u/(2.0*radius))/cap_scale;
        } else {
            double lambda = lp_y[a->block-(a->block > cap_block)];
            if (a->p != a->q) y[r] = s*lambda;
            else y[r] = -s*fabs(lambda)*((a->p == vslot ? u : cap)/(2.0*radius));
        }
    }
    const SdpAffinePoint point = {x, y, activity, pblocks, dblocks};
    solved = sdp_affine_lift(t, s, rows, &point);
done:
    free(storage);
    stdform_free(sf);
    free(rows);
    if (solved) tlog(t,"optimal solution found (shared diagonal SDP)\n");
    return solved;
}

/* Dual of min s*c'x with A_i x - X[p,q] = b_i and X PSD. The
 * original scalar coefficients are the entries of symmetric matrices. */
static int sdp_affine_dual_solve(PRIMALtask_t t, int s) {
    int nr = t->numcon, nx = t->numvar, nb = t->numbarvar;
    int scaled = nb == 2;
    if (scaled) {
        if (t->barDim[0] > 16 || t->barDim[1] > 16 || nx > 32 || nx > nr/2 ||
            getenv("GMB_NO_SDP_SCALED_DUAL") || getenv("GMB_SDP_DENSE") || getenv("GMB_SDP_SPARSE"))
            return 0;
    } else if (nb != 1 || t->barDim[0] > 64 || nr < 512 || nx > nr/8) return 0;
    SdpAffineRow *rows = sdp_affine_rows(t, scaled);
    if (!rows) return 0;
    int solved = 0;
    PRIMALtask_t sh = NULL;
    int *p = malloc((size_t)nr * sizeof(*p));
    int *q = malloc((size_t)nr * sizeof(*q));
    double *v = malloc((size_t)nr * sizeof(*v));
    double *x = malloc(((size_t)nx + 2 * (size_t)nr) * sizeof(*x));
    if (!p || !q || !v || !x ||
        PRIMAL_maketask(t->env, nx, 0, &sh) != PRIMAL_RES_OK ||
        PRIMAL_appendcons(sh, nx) != PRIMAL_RES_OK ||
        PRIMAL_appendbarvars(sh, nb, t->barDim) != PRIMAL_RES_OK ||
        PRIMAL_putobjsense(sh, PRIMAL_OBJECTIVE_SENSE_MAXIMIZE) != PRIMAL_RES_OK)
        goto done;
    param_copy(sh, t);
    sh->tol_near_rel = 1.0;
    if (scaled && iter_cap(sh->max_iter_intpnt) > 40) sh->max_iter_intpnt = 40;
    const double one = 1.0;
    for (int j = 0; j < nx; j++) {
        const Col *col = &t->cols[j];
        if (col->nz == 0 || col->nz > nr || !isfinite(t->c[j])) goto done;
        for (int b = 0; b < nb; b++) {
            int nz = 0, m;
            for (int k = 0; k < col->nz; k++) {
                const SdpAffineRow *a = &rows[col->sub[k]];
                if (a->block != b) continue;
                if (!isfinite(col->val[k])) goto done;
                p[nz] = a->p;
                q[nz] = a->q;
                v[nz++] = scaled ? (col->val[k]*a->left)*a->right : col->val[k];
            }
            if (nz &&
                (PRIMAL_appendsparsesymmat(sh,t->barDim[b],nz,p,q,v,&m) != PRIMAL_RES_OK ||
                 PRIMAL_putbaraij(sh,j,b,1,&m,&one) != PRIMAL_RES_OK)) goto done;
        }
        double rhs = s * t->c[j];
        if (PRIMAL_putconbound(sh,j,PRIMAL_BK_FX,rhs,rhs) != PRIMAL_RES_OK)
            goto done;
    }
    for (int b = 0; b < nb; b++) {
        int nz = 0, m;
        for (int i = 0; i < nr; i++) {
            const SdpAffineRow *a = &rows[i];
            if (a->block != b || t->blc[i] == 0.0) continue;
            p[nz] = a->p;
            q[nz] = a->q;
            v[nz++] = scaled ? (t->blc[i]*a->left)*a->right : t->blc[i];
        }
        if (nz &&
            (PRIMAL_appendsparsesymmat(sh,t->barDim[b],nz,p,q,v,&m) != PRIMAL_RES_OK ||
             PRIMAL_putbarcj(sh,b,1,&m,&one) != PRIMAL_RES_OK)) goto done;
    }
    if (opt_prepare(sh) != PRIMAL_RES_OK ||
        optimize_sdp_ipm_impl(sh, -1) != PRIMAL_RES_OK ||
        !sh->has_sol || sh->solsta != PRIMAL_SOL_STA_OPTIMAL)
        goto done;
    double *y = x + nx;
    for (int j = 0; j < nx; j++) x[j] = -sh->y[j];
    /* Each off-diagonal entry contributes twice to the trace product. */
    for (int i = 0; i < nr; i++) {
        const SdpAffineRow *a = &rows[i];
        int d = t->barDim[a->block];
        double z = sh->barx[a->block][(size_t)a->p*d+a->q];
        if (scaled) z = (z*a->left)*a->right;
        y[i] = -s * (a->p == a->q ? 1.0 : 2.0) * z;
    }
    const SdpAffinePoint point = {x, y, y + nr, sh->barx, sh->barsj};
    solved = sdp_affine_lift(t, s, rows, &point);
done:
    PRIMAL_deletetask(&sh);
    free(rows);
    free(p); free(q); free(v); free(x);
    if (solved) tlog(t, scaled ? "optimal solution found (equilibrated dual affine SDP)\n"
                              : "optimal solution found (dual affine SDP)\n");
    return solved;
}

static int sdp_affine_solve(PRIMALtask_t t, int s) {
    SdpAffineRow *rows = sdp_affine_rows(t, 1);
    if (!rows) return 0;
    PRIMALtask_t sh = NULL;
    int solved = 0;
    if (PRIMAL_clonetask(t, &sh) != PRIMAL_RES_OK) goto done;
    param_copy(sh, t);
    sh->tol_near_rel = 1.0;
    for (int i = 0; i < sh->numcon; i++)
        sh->blc[i] = sh->buc[i] = (sh->blc[i] * rows[i].left) * rows[i].right;
    for (int j = 0; j < sh->numvar; j++) {
        Col *col = &sh->cols[j];
        for (int k = 0; k < col->nz; k++) {
            const SdpAffineRow *a = &rows[col->sub[k]];
            col->val[k] = (col->val[k] * a->left) * a->right;
        }
    }
    if (opt_prepare(sh) == PRIMAL_RES_OK &&
        optimize_sdp_ipm_impl(sh, s) == PRIMAL_RES_OK &&
        sh->has_sol && sh->solsta == PRIMAL_SOL_STA_OPTIMAL) {
        for (int i = 0; i < sh->numcon; i++)
            sh->y[i] = (sh->y[i] * rows[i].left) * rows[i].right;
        const SdpAffinePoint point = {sh->x, sh->y, sh->xc, sh->barx, sh->barsj};
        solved = sdp_affine_lift(t, s, rows, &point);
    }
done:
    PRIMAL_deletetask(&sh);
    free(rows);
    if (solved) tlog(t, "optimal solution found (equilibrated affine SDP)\n");
    return solved;
}

/* A nonnegative weighted sum of PSD diagonal entries can be zero only
 * if each participating row and column vanishes. Apply this on successive
 * coordinate faces until a sign contradicts an equality or no face shrinks. */
static int sdp_coordinate_infeasible(PRIMALtask_t t) {
    int nr = t->numcon;
    if (t->numbarvar != 1 || t->numvar || t->numcones || !nr || t->nbarA != nr ||
        t->barDim[0] > 64 || !t->scaling || t->cbfn || t->progcb ||
        t->optimizer_max_time >= 0.0 || getenv("GMB_SDP_HSD")) return 0;
    int *term = calloc((size_t)nr, sizeof(*term));
    if (!term) return 0;
    int infeasible = 0;
    for (int k = 0; k < nr; k++) {
        int i = t->barA_con[k], m = t->barA_sym[k];
        if (term[i] || t->bkc[i] != PRIMAL_BK_FX || !isfinite(t->blc[i]) ||
            !isfinite(t->barA_coef[k])) goto done;
        for (int e = 0; e < t->sym_nnz[m]; e++)
            if (!isfinite(t->sym_val[m][e])) goto done;
        term[i] = k + 1;
    }
    uint64_t live = UINT64_MAX;
    uint64_t before;
    do {
        before = live;
        for (int i = 0; i < nr; i++) {
            int k = term[i] - 1, m = t->barA_sym[k];
            double coef = t->barA_coef[k], rhs = t->blc[i];
            int sign = 0, diagonal = 1;
            uint64_t support = 0;
            for (int e = 0; coef != 0.0 && e < t->sym_nnz[m]; e++) {
                int p = t->sym_subi[m][e], q = t->sym_subj[m][e];
                uint64_t pp = UINT64_C(1) << p, qq = UINT64_C(1) << q;
                double v = t->sym_val[m][e];
                if (!(live & pp) || !(live & qq) || v == 0.0) continue;
                int entry_sign = ((v < 0.0) == (coef < 0.0)) ? 1 : -1;
                if (p != q || (sign && sign != entry_sign)) {
                    diagonal = 0;
                    break;
                }
                sign = entry_sign;
                support |= pp;
            }
            if (!diagonal) continue;
            if (rhs == 0.0) live &= ~support;
            else if ((!sign || sign * rhs < 0.0) && fabs(rhs) > t->tol_co_pfeas) {
                infeasible = 1;
                goto done;
            }
        }
    } while (live != before);
done:
    free(term);
    return infeasible;
}

/* Run the native SDP/conic interior-point route with conic begin/end
 * callbacks around the implementation. Returns its result code. */
PRIMALrescodee optimize_sdp_ipm(PRIMALtask_t t, int s) {
    iter_cb_begin(t);
    cb_fire(t, PRIMAL_CALLBACK_BEGIN_CONIC);
    PRIMALrescodee r;
    if (sdp_coordinate_infeasible(t)) {
        t->prosta = PRIMAL_PRO_STA_PRIM_INFEAS;
        tlog(t, "primal infeasible (SDP coordinate faces)\n");
        r = PRIMAL_RES_ERR_INFEASIBLE;
    } else if (sdp_affine_theta_solve(t, s) || sdp_affine_moment_solve(t, s) ||
               sdp_shared_diagonal_solve(t, s) ||
               sdp_affine_diagonal_solve(t, s) ||
               sdp_affine_dual_solve(t, s) ||
               (t->numbarvar == 1 && sdp_affine_barrier_solve(t, s)) ||
               sdp_affine_solve(t, s) ||
               (t->numbarvar > 1 && sdp_affine_barrier_solve(t, s))) r = PRIMAL_RES_OK;
    else r = optimize_sdp_ipm_impl(t, s);
    cb_fire(t, PRIMAL_CALLBACK_END_CONIC);
    iter_cb_end();
    return r;
}
enum { EXP_REDUCED_INLINE = 16, EXP_REDUCED_DIM = 64, EXP_REDUCED_STEPS = 24 };

typedef struct {
    int head, scale_var, arg, row;
    double scale, link, bias, weight;
    double a[EXP_REDUCED_INLINE];
    double argument, epigraph, dual, activity;
} ExpReducedTerm;

static double exp_reduced_norm2(const double *x, int d) {
    double norm2 = 0.0;
    for (int j = 0; j < d; j++) norm2 += x[j] * x[j];
    return norm2;
}

static double exp_reduced_eval(ExpReducedTerm *term, int n, const double *wide,
                               const double *x, int d, double quadratic, int save) {
    double obj = quadratic > 0.0 ? (0.5 * quadratic) * exp_reduced_norm2(x, d) : 0.0;
    for (int i = 0; i < n; i++) {
        ExpReducedTerm *p = &term[i];
        const double *a = wide ? wide + (size_t)i * d : p->a;
        double argument = p->bias;
        for (int j = 0; j < d; j++) argument += a[j] * x[j];
        double epigraph = p->scale * exp(argument / p->scale);
        obj += p->weight * epigraph;
        if (save) {
            p->argument = argument;
            p->epigraph = epigraph;
        }
    }
    return obj;
}

/* Near the minimizer, subtracting two objective values can lose the whole
 * Armijo decrement. Evaluate the change in each term using expm1. */
static double exp_reduced_change(const ExpReducedTerm *term, int n, const double *wide,
                                 const double *x, const double *trial, int d,
                                 double quadratic) {
    double delta[EXP_REDUCED_DIM], change = 0.0;
    for (int j = 0; j < d; j++) {
        delta[j] = trial[j] - x[j];
        change += quadratic * delta[j] * (x[j] + 0.5 * delta[j]);
    }
    for (int i = 0; i < n; i++) {
        const ExpReducedTerm *p = &term[i];
        const double *a = wide + (size_t)i * d;
        double dv = 0.0;
        for (int j = 0; j < d; j++) dv += a[j] * delta[j];
        change += (p->weight * p->epigraph) * expm1(dv / p->scale);
    }
    return change;
}

/* For t >= u*exp(v/u) with u fixed and v affine in free x, minimizing
 * positive costs on t gives a smooth sum of exponentials in x alone.
 * One rotated epigraph with a fixed positive head adds a quadratic in x.
 * Reconstruct both solutions and accept only a measured conic point. */
static int exp_reduced_solve(PRIMALtask_t t, int sense) {
    int n = t->numcon, nv = t->numvar;
    int d = 0, ok = 0, rq = -1, qhead = -1, qfixed = -1;
    double qscale = 0.0, qweight = 0.0, quadratic = 0.0;
    double qdual[EXP_REDUCED_DIM + 2];
    int limit = iter_cap(t->max_iter_intpnt);
    double fixed_cost = t->cfix;
    if (t->numcones < n || t->numcones - n > 1 || n == 0 ||
        2 * (size_t)n >= (size_t)nv ||
        t->numbarvar || t->has_warm || t->cbfn || t->progcb ||
        t->optimizer_max_time >= 0.0 || limit <= 1 ||
        t->lower_obj_cut > -0.5 * DBL_MAX || t->upper_obj_cut < 0.5 * DBL_MAX ||
        getenv("GMB_NO_EXP_REDUCED") || getenv("GMB_NO_EXP_ABSORB") ||
        getenv("GMB_EXP_DA") || getenv("GMB_NO_EXP_HIGHER")) return 0;
    for (int k = 0; k < t->numcones; k++) {
        if (t->cone_type[k] == PRIMAL_CT_PEXP) continue;
        if (rq >= 0 || t->numcones == n || t->cone_type[k] != PRIMAL_CT_RQUAD) return 0;
        rq = k;
    }
    if (t->numcones != n + (rq >= 0)) return 0;
    if (rq >= 0 && (getenv("GMB_NO_SOC_ABSORB") || getenv("GMB_NO_KKT_PIN") ||
                    getenv("GMB_SDP_DENSE"))) return 0;
    ExpReducedTerm *term = (ExpReducedTerm *)calloc((size_t)n, sizeof(*term));
    int *member = (int *)calloc((size_t)nv, sizeof(*member));
    int *by_row = (int *)calloc((size_t)n, sizeof(*by_row));
    double *wide = NULL;
    int free_var[EXP_REDUCED_DIM];
    if (!term || !member || !by_row) goto done;
    enum { HEAD = 1, FIXED_SCALE, ARGUMENT, QUAD_TAIL };
    for (int k = 0, i = 0; k < t->numcones; k++) {
        if (k == rq) continue;
        const int *m = t->cone_mem[k];
        int head = m[0], scale = m[1], arg = m[2];
        const Col *col = &t->cols[arg];
        if (head == arg || head == scale || arg == scale || member[head] || member[arg] ||
            (member[scale] && member[scale] != FIXED_SCALE) ||
            t->bkx[scale] != PRIMAL_BK_FX || !(t->blx[scale] > 0.0) ||
            !isfinite(t->blx[scale]) || t->cols[scale].nz ||
            (t->bkx[head] != PRIMAL_BK_FR &&
             !(t->bkx[head] == PRIMAL_BK_LO && t->blx[head] <= 0.0)) ||
            t->cols[head].nz || t->bkx[arg] != PRIMAL_BK_FR ||
            t->c[arg] != 0.0 || col->nz != 1 ||
            !isfinite(col->val[0]) || col->val[0] == 0.0 ||
            !(sense * t->c[head] > 0.0) || !isfinite(t->c[head])) goto done;
        int row = col->sub[0];
        if (by_row[row] || t->bkc[row] != PRIMAL_BK_FX) goto done;
        member[head] = HEAD;
        member[scale] = FIXED_SCALE;
        member[arg] = ARGUMENT;
        by_row[row] = i + 1;
        term[i].head = head;
        term[i].scale_var = scale;
        term[i].arg = arg;
        term[i].row = row;
        term[i].link = col->val[0];
        term[i].scale = t->blx[scale];
        term[i].weight = sense * t->c[head];
        term[i].bias = t->blc[row] / col->val[0];
        i++;
    }
    if (rq >= 0) {
        const int *mem = t->cone_mem[rq];
        int dim = t->cone_nmem[rq];
        if (dim <= 2 || dim > EXP_REDUCED_DIM + 2) goto done;
        int fixed = t->bkx[mem[0]] == PRIMAL_BK_FX ? 0 : 1;
        qfixed = mem[fixed];
        qhead = mem[1 - fixed];
        qscale = t->blx[qfixed];
        qweight = sense * t->c[qhead];
        if (member[qhead] || (member[qfixed] && member[qfixed] != FIXED_SCALE) ||
            t->bkx[qfixed] != PRIMAL_BK_FX || !(qscale > 0.0) || !isfinite(qscale) ||
            t->cols[qfixed].nz || t->cols[qhead].nz ||
            (t->bkx[qhead] != PRIMAL_BK_FR &&
             !(t->bkx[qhead] == PRIMAL_BK_LO && t->blx[qhead] <= 0.0)) ||
            !(qweight > 0.0) || !isfinite(qweight)) goto done;
        quadratic = qweight / qscale;
        if (!(quadratic > 0.0) || !isfinite(quadratic)) goto done;
        member[qhead] = HEAD;
        member[qfixed] = FIXED_SCALE;
        for (int j = 2; j < dim; j++) {
            if (member[mem[j]]) goto done;
            member[mem[j]] = QUAD_TAIL;
        }
    }
    for (int j = 0; j < nv; j++) {
        if (t->vartype[j] != PRIMAL_VAR_TYPE_CONT) goto done;
        if (member[j] == FIXED_SCALE) fixed_cost += t->c[j] * t->blx[j];
        if (member[j] && member[j] != QUAD_TAIL) continue;
        if (d == EXP_REDUCED_DIM || t->bkx[j] != PRIMAL_BK_FR || t->c[j] != 0.0 ||
            (rq >= 0 && member[j] != QUAD_TAIL))
            goto done;
        free_var[d++] = j;
    }
    if (d == 0 || !isfinite(fixed_cost)) goto done;
    if (d > EXP_REDUCED_INLINE) {
        wide = (double *)calloc((size_t)n, (size_t)d * sizeof(*wide));
        if (!wide) goto done;
    }
    for (int j = 0; j < d; j++) {
        const Col *col = &t->cols[free_var[j]];
        for (int k = 0; k < col->nz; k++) {
            int i = by_row[col->sub[k]] - 1;
            double *a = wide ? wide + (size_t)i * d : term[i].a;
            a[j] -= col->val[k] / term[i].link;
        }
    }

    double x[EXP_REDUCED_DIM] = {0}, trial[EXP_REDUCED_DIM];
    double storage[EXP_REDUCED_DIM * EXP_REDUCED_DIM], *rows[EXP_REDUCED_DIM];
    for (int j = 0; j < d; j++) rows[j] = storage + (size_t)j * d;
    DMat hessian = { d, d, rows };
    int steps = limit < EXP_REDUCED_STEPS ? limit : EXP_REDUCED_STEPS;
    for (int it = 0; it < steps; it++) {
        double obj = exp_reduced_eval(term, n, wide, x, d, quadratic, 1);
        if (!isfinite(obj)) goto done;
        double primal = sense * fixed_cost + obj;
        double dual_obj = 0.0;
        double gap_bound = t->tol_co_gap * (1.0 + fmin(obj, fabs(primal)));
        if (!isfinite(primal) || !isfinite(gap_bound)) goto done;
        /* Zero argument multipliers give the dual lower bound fixed_cost
         * and also cover an infimum reached only along a recession direction. */
        int zero_dual = obj <= gap_bound;
        for (int i = 0; i < n; i++) {
            ExpReducedTerm *p = &term[i];
            double lambda = p->weight * (p->epigraph / p->scale);
            p->dual = zero_dual ? 0.0 : -lambda / p->link;
            lambda = -p->link * p->dual;
            if (!isfinite(lambda) || (!zero_dual && !(lambda > 0.0)) ||
                !(p->epigraph > 0.0)) goto done;
            if (!zero_dual) {
                double s1 = lambda * (log(lambda / p->weight) - 1.0);
                /* D = -b*y-u*s1. Round s1 into the dual cone. */
                if (!isfinite(s1)) goto done;
                s1 += 4.0 * DBL_EPSILON * (fabs(s1) + lambda);
                double cone_dual[3] = { p->weight, s1, -lambda };
                if (!(cone_dual_signed_slack(PRIMAL_CT_PEXP, 0.0, cone_dual, 3)
                      >= -t->tol_co_dfeas)) goto done;
                dual_obj -= p->dual * t->blc[p->row] + p->scale * s1;
            }
        }
        double step[EXP_REDUCED_DIM];
        int stationary = 1;
        for (int j = 0; j < d; j++) {
            const Col *col = &t->cols[free_var[j]];
            double g = 0.0, scale = 0.0;
            for (int k = 0; k < col->nz; k++) {
                double entry = col->val[k] * term[by_row[col->sub[k]] - 1].dual;
                g += entry;
                scale = fmax(scale, fabs(entry));
            }
            if (rq >= 0) {
                qdual[j+2] = g;
                double penalty_grad = quadratic * x[j];
                g += penalty_grad;
                scale = fmax(scale, fabs(penalty_grad));
            }
            if (!isfinite(g)) goto done;
            /* A tiny column must still cancel: changing the units of a free
             * variable does not bring a nonstationary point to the optimum. */
            if (fabs(g) > t->tol_co_dfeas * fmin(1.0, scale)) stationary = 0;
            step[j] = -g;
        }
        if (rq >= 0) {
            /* RQUAD is self-dual. Its tail is A'y, so the smallest dual
             * fixed-head coordinate is ||A'y||^2/(2*qweight).
             * Subtracting qscale times that coordinate gives the quadratic's
             * exact conjugate contribution. The tail order can be permuted
             * for the norm and cone checks. */
            qdual[0] = qweight;
            qdual[1] = (0.5 * exp_reduced_norm2(qdual + 2, d) / qweight) *
                       (1.0 + 16.0 * DBL_EPSILON);
            dual_obj -= qscale * qdual[1];
        }
        double dual = sense * fixed_cost + dual_obj;
        if (stationary && isfinite(dual) &&
            fabs(obj - dual_obj) <= gap_bound && fabs(primal - dual) <= gap_bound) {
            double qepigraph = 0.0;
            if (rq >= 0) {
                double qpoint[EXP_REDUCED_DIM + 2];
                qepigraph = 0.5 * exp_reduced_norm2(x, d) / qscale;
                qpoint[0] = qepigraph;
                qpoint[1] = qscale;
                memcpy(qpoint + 2, x, (size_t)d * sizeof(*x));
                double pslack = cone_signed_slack(PRIMAL_CT_RQUAD, 0.0, qpoint, d+2);
                double dslack = cone_dual_signed_slack(PRIMAL_CT_RQUAD, 0.0, qdual, d+2);
                if (!isfinite(pslack) || !(pslack >= -t->tol_co_pfeas) ||
                    !isfinite(dslack) || !(dslack >= -t->tol_co_dfeas)) goto done;
            }
            /* Evaluate all rows in original column order before publishing. */
            for (int i = 0; i < n; i++) term[i].activity = 0.0;
            for (int j = 0, k = 0; j < nv; j++) {
                const Col *col = &t->cols[j];
                if (member[j] == ARGUMENT) {
                    ExpReducedTerm *p = &term[by_row[col->sub[0]] - 1];
                    p->activity += p->link * p->argument;
                } else if (!member[j] || member[j] == QUAD_TAIL) {
                    double value = x[k++];
                    for (int q = 0; q < col->nz; q++)
                        term[by_row[col->sub[q]] - 1].activity += col->val[q] * value;
                }
            }
            for (int i = 0; i < n; i++)
                if (!(fabs(term[i].activity - t->blc[term[i].row]) <= t->tol_co_pfeas))
                    goto done;
            for (int j = 0; j < d; j++) t->x[free_var[j]] = x[j];
            for (int i = 0; i < n; i++) {
                const ExpReducedTerm *p = &term[i];
                t->x[p->head] = p->epigraph;
                t->x[p->scale_var] = p->scale;
                t->x[p->arg] = p->argument;
                t->y[p->row] = sense * p->dual;
                t->slc[p->row] = fmin(0.0, t->y[p->row]);
                t->suc[p->row] = fmax(0.0, t->y[p->row]);
            }
            if (rq >= 0) {
                t->x[qhead] = qepigraph;
                t->x[qfixed] = qscale;
            }
            t->pobj = sense * primal;
            t->dobj = sense * dual;
            t->has_sol = 1;
            t->solsta = PRIMAL_SOL_STA_OPTIMAL;
            if (getenv("GMB_DBG")) fprintf(stderr, "  [route] reduced %s Newton it=%d n=%d\n",
                                          rq >= 0 ? "EXP/RQUAD" : "EXP", it, d);
            tlog(t, "optimal solution found (reduced exponential epigraphs)\n");
            ok = 1;
            goto done;
        }
        if (zero_dual) goto done;
        memset(storage, 0, (size_t)d * d * sizeof(*storage));
        for (int j = 0; j < d; j++) rows[j][j] = quadratic;
        for (int i = 0; i < n; i++) {
            const ExpReducedTerm *p = &term[i];
            const double *a = wide ? wide + (size_t)i * d : p->a;
            double curvature = (-p->link * p->dual) / (p->scale * p->scale);
            for (int j = 0; j < d; j++) {
                if (wide && a[j] == 0.0) continue;
                double entry = curvature * a[j];
                for (int k = 0; k <= j; k++) rows[j][k] += entry * a[k];
            }
        }
        double grad[EXP_REDUCED_DIM];
        memcpy(grad, step, (size_t)d * sizeof(*grad));
        if (dmat_cholesky(&hessian, d)) goto done;
        dmat_chol_solve(&hessian, step, d);
        double descent = 0.0;
        for (int j = 0; j < d; j++) descent += grad[j] * step[j];
        if (!(descent > 0.0) || !isfinite(descent)) goto done;
        double alpha = descent >= 0.8 * obj ? 4.0 : 1.0;
        int accepted = 0;
        for (int bt = 0; bt < 16; bt++, alpha *= 0.5) {
            for (int j = 0; j < d; j++) trial[j] = x[j] + alpha * step[j];
            double decrease = 0.01 * alpha * descent;
            int sufficient;
            if (wide && decrease <= 32.0 * DBL_EPSILON * obj) {
                double change = exp_reduced_change(term, n, wide, x, trial, d, quadratic);
                sufficient = isfinite(change) && change <= -decrease;
            } else {
                double v = exp_reduced_eval(term, n, wide, trial, d, quadratic, 0);
                sufficient = isfinite(v) && v <= obj - decrease;
            }
            if (sufficient) {
                memcpy(x, trial, (size_t)d * sizeof(*x));
                accepted = 1;
                break;
            }
        }
        if (!accepted) goto done;
    }
done:
    free(wide);
    free(by_row);
    free(member);
    free(term);
    return ok;
}

/* Convert the task to conic standard form and solve it with the
 * unified interior-point method. Builds SOC/exp blocks and maps
 * the solution back to the user space. */
static PRIMALrescodee optimize_sdp_ipm_impl(PRIMALtask_t t, int s) {
    int nvar = t->numvar, ncon = t->numcon, nb = t->numbarvar;
    /* A quadratic objective or a quadratic row is not representable here: the
     * conversion would drop it and answer on a model that no longer has it.
     * Measured on a bar + x'x<=2 task, which used to come back UNBOUNDED.  This
     * is an invariant, not an unsupported shape: the dispatcher sends those
     * models to quad_encode_task, which carries the bar blocks with it (T86). */
    if (t->has_qobj || t->has_qcon > 0) return PRIMAL_RES_ERR_ARG;
    if (exp_reduced_solve(t, s)) return PRIMAL_RES_OK;
    if (s > 0 && (exp_sum_constraints_solve(t) || exp_hinge_solve(t))) return PRIMAL_RES_OK;
    if (s > 0 && power_zero_risk_solve(t)) return PRIMAL_RES_OK;

    /* ---- conic blocks: one per cone, its components are new variables z_i
     * linked to the member variables by equality rows (the scalar conversion
     * below keeps x_{mem}):
     *   QUAD  z_a = x_{mem[a]};
     *   RQUAD z_0=(u+v)/sqrt2, z_1=(u-v)/sqrt2, z_{2+j}=w_j;
     *   PEXP/PPOW/RPOW  z_a = x_{mem[a]}  (barrier block, expcone.c);
     *   DEXP            z_a = -x_{mem[a]} (DEXP = -PEXP). ---- */
    int nsoc = 0, nSocVar = 0, nep = 0;
    int *socdim = (int *)malloc((size_t)(t->numcones > 0 ? t->numcones : 1) * sizeof(int));
    int *socOf  = (int *)malloc((size_t)(t->numcones > 0 ? t->numcones : 1) * sizeof(int));
    int *socCone = (int *)malloc((size_t)(t->numcones > 0 ? t->numcones : 1) * sizeof(int));
    int *ekind  = (int *)malloc((size_t)(t->numcones > 0 ? t->numcones : 1) * sizeof(int));
    double *ealpha = (double *)malloc((size_t)(t->numcones > 0 ? t->numcones : 1) * sizeof(double));
    int *eOf  = (int *)malloc((size_t)(t->numcones > 0 ? t->numcones : 1) * sizeof(int));
    int *eSgn = (int *)malloc((size_t)(t->numcones > 0 ? t->numcones : 1) * sizeof(int));
    if (!socdim || !socOf || !socCone || !ekind || !ealpha || !eOf || !eSgn) {
        free(socdim); free(socOf); free(socCone); free(ekind); free(ealpha); free(eOf); free(eSgn);
        return PRIMAL_RES_ERR_ALLOC;
    }
    for (int k = 0; k < t->numcones; k++) {
        int ct = t->cone_type[k];
        if (ct == PRIMAL_CT_QUAD || ct == PRIMAL_CT_RQUAD) {
            socOf[nsoc] = nSocVar; socdim[nsoc] = t->cone_nmem[k];
            socCone[nsoc] = k; nSocVar += t->cone_nmem[k]; nsoc++;
        } else if (ct == PRIMAL_CT_PEXP || ct == PRIMAL_CT_DEXP ||
                   ct == PRIMAL_CT_PPOW || ct == PRIMAL_CT_RPOW) {
            eOf[nep] = k;
            ekind[nep] = (ct == PRIMAL_CT_PPOW) ? EXPCONE_PPOW :
                         (ct == PRIMAL_CT_RPOW) ? EXPCONE_RPOW : EXPCONE_PEXP;
            ealpha[nep] = t->cone_param[k];
            eSgn[nep] = (ct == PRIMAL_CT_DEXP) ? -1 : 1;
            nep++;
        } else { free(socdim); free(socOf); free(socCone); free(ekind); free(ealpha); free(eOf); free(eSgn);
            return PRIMAL_RES_ERR_ARG; }
    }

    /* ---- compressed upper-triangle coefficients of the matrix store ---- */
    double **symPq = (double **)malloc((size_t)(t->nsym > 0 ? t->nsym : 1) * sizeof(double *));
    if (!symPq) { free(socdim); free(socOf); free(socCone); free(ekind); free(ealpha); free(eOf); free(eSgn);
        return PRIMAL_RES_ERR_ALLOC; }
    for (int m = 0; m < t->nsym; m++) symPq[m] = NULL;
    for (int m = 0; m < t->nsym; m++) {
        int d = t->sym_dim[m];
        double *M = (double *)calloc((size_t)d * d, sizeof(double));
        if (!M) goto fail_sym;
        for (int e = 0; e < t->sym_nnz[m]; e++) {
            int si = t->sym_subi[m][e], sj = t->sym_subj[m][e]; double v = t->sym_val[m][e];
            M[si * d + sj] += v; if (si != sj) M[sj * d + si] += v;
        }
        int pq = d * (d + 1) / 2;
        symPq[m] = (double *)malloc((size_t)pq * sizeof(double));
        if (!symPq[m]) { free(M); goto fail_sym; }
        for (int p = 0; p < d; p++) for (int q = p; q < d; q++)
            symPq[m][bar_pack(d, p, q)] = (p == q) ? M[p * d + q] : 2.0 * M[p * d + q];
        free(M);
    }

    /* ---- objective matrices Cbar[j] (sign applied) ---- */
    double **Cbar = (double **)calloc((size_t)(nb > 0 ? nb : 1), sizeof(double *));
    if (!Cbar) goto fail_sym;
    for (int j = 0; j < nb; j++) {
        int d = t->barDim[j];
        Cbar[j] = (double *)calloc((size_t)d * d, sizeof(double));
        if (!Cbar[j]) goto fail_cbar;
    }
    for (int k = 0; k < t->nbarC; k++) {
        int b = t->barC_bar[k], m = t->barC_sym[k], d = t->barDim[b]; double coef = s * t->barC_coef[k];
        double *M = Cbar[b];
        for (int p = 0; p < d; p++) for (int q = p; q < d; q++) {
            double sv = (p == q) ? symPq[m][bar_pack(d, p, q)] : 0.5 * symPq[m][bar_pack(d, p, q)];
            double v = coef * sv; M[p * d + q] += v; M[q * d + p] = M[p * d + q];
        }
    }

    /* ---- scalar rows of A by row: row k holds arj[arp[k]..arp[k+1]) with
     * columns ascending and a repeated (row, column) summed in the order the
     * column stores it (the dense ncon x nvar matrix this replaces did +=).
     * Then the bar terms of every row, bkb[bkp[k]..bkp[k+1]) in stored order. ---- */
    int *arp = (int *)calloc((size_t)ncon + 1, sizeof(int));
    int *bkp = (int *)calloc((size_t)ncon + 1, sizeof(int));
    int *arj = NULL, *bkb = NULL; double *arv = NULL;
    if (!arp || !bkp) { free(arp); free(bkp); goto fail_cbar; }
    {
        size_t tot = 0;
        for (int j = 0; j < nvar; j++) tot += (size_t)t->cols[j].nz;
        arj = (int *)malloc((tot > 0 ? tot : 1) * sizeof(int));
        arv = (double *)malloc((tot > 0 ? tot : 1) * sizeof(double));
        bkb = (int *)malloc((size_t)(t->nbarA > 0 ? t->nbarA : 1) * sizeof(int));
        int *fill = (int *)malloc((size_t)(ncon > 0 ? ncon : 1) * sizeof(int));
        if (!arj || !arv || !bkb || !fill) { free(fill); free(arp); free(bkp); free(arj); free(arv); free(bkb); goto fail_cbar; }
        for (int j = 0; j < nvar; j++) { const Col *col = &t->cols[j];
            for (int e = 0; e < col->nz; e++) arp[col->sub[e] + 1]++; }
        for (int k = 0; k < ncon; k++) arp[k + 1] += arp[k];
        for (int k = 0; k < ncon; k++) fill[k] = arp[k];
        for (int j = 0; j < nvar; j++) { const Col *col = &t->cols[j];   /* columns ascending */
            for (int e = 0; e < col->nz; e++) { int k = col->sub[e];
                if (fill[k] > arp[k] && arj[fill[k] - 1] == j) arv[fill[k] - 1] += col->val[e];
                else { arj[fill[k]] = j; arv[fill[k]] = 0.0 + col->val[e]; fill[k]++; } } }
        /* close the gaps a merged repeat left: compact every row in place */
        int o = 0;
        for (int k = 0; k < ncon; k++) { int s0 = arp[k], s1 = fill[k];
            arp[k] = o;
            for (int p = s0; p < s1; p++) { arj[o] = arj[p]; arv[o] = arv[p]; o++; } }
        arp[ncon] = o;
        for (int kb = 0; kb < t->nbarA; kb++) bkp[t->barA_con[kb] + 1]++;
        for (int k = 0; k < ncon; k++) bkp[k + 1] += bkp[k];
        for (int k = 0; k < ncon; k++) fill[k] = bkp[k];
        for (int kb = 0; kb < t->nbarA; kb++) bkb[fill[t->barA_con[kb]]++] = kb;
        free(fill);
    }

    /* ---- represent each scalar var as const + sum coef * newvar (>= 0) ---- */
    int *absBlk = NULL, *absPos = NULL, *memCnt = NULL;   /* absorbed cone members, see below */
    SdpTri TE = { 0, 0, NULL, NULL, NULL };               /* exp-block entries: r = row, c = 3*block + coordinate */
    int nElink = 0, nEval = 0;
    int *sBlk = NULL, *sPos = NULL;                       /* absorbed SOC members: block and member position */
    SdpTri TS = { 0, 0, NULL, NULL, NULL };               /* SOC-block entries: r = row, c = socOf[block] + coordinate */
    int nSlink = 0, nSval = 0;
    const double rsq2 = sqrt(0.5);
    int nv2 = 0, m2 = 0;
    int *vN = (int *)calloc((size_t)(nvar > 0 ? nvar : 1), sizeof(int));
    int *vIdx = (int *)calloc((size_t)(nvar > 0 ? nvar : 1) * 2, sizeof(int));
    double *vCoef = (double *)calloc((size_t)(nvar > 0 ? nvar : 1) * 2, sizeof(double));
    double *vConst = (double *)calloc((size_t)(nvar > 0 ? nvar : 1), sizeof(double));
    int *varRow = (int *)malloc((size_t)(nvar > 0 ? nvar : 1) * sizeof(int));
    int *varSlack = (int *)malloc((size_t)(nvar > 0 ? nvar : 1) * sizeof(int));
    double *varCap = (double *)malloc((size_t)(nvar > 0 ? nvar : 1) * sizeof(double));
    int *rowOf = (int *)malloc((size_t)(ncon > 0 ? ncon : 1) * sizeof(int));
    int *rowSlack = (int *)malloc((size_t)(ncon > 0 ? ncon : 1) * 2 * sizeof(int));
    if (!vN || !vIdx || !vCoef || !vConst || !varRow || !varSlack || !varCap || !rowOf || !rowSlack) goto fail_row;
    for (int i = 0; i < nvar; i++) { varRow[i] = -1; varSlack[i] = -1; varCap[i] = 0.0; }
    /* ---- cone members that ARE the cone coordinate (attempts.md F201) ----
     * A member of an exp/power cone normally becomes a new coordinate z_a tied to its variable by a
     * linking row z_a - sg*x = 0, and the variable stays as a scalar column (two when it is free).
     * When the variable sits in exactly one position of one cone and is free -- or carries only a
     * bound the cone already implies (the t and u coordinates are nonnegative) -- it is absorbed:
     * no scalar column, no linking row; its coefficients in the data rows act on the block directly
     * and its cost goes to the block.  The model is the same, the KKT system is smaller. */
    absBlk = (int *)malloc((size_t)(nvar > 0 ? nvar : 1) * sizeof(int));
    absPos = (int *)calloc((size_t)(nvar > 0 ? nvar : 1), sizeof(int));
    memCnt = (int *)calloc((size_t)(nvar > 0 ? nvar : 1), sizeof(int));
    if (!absBlk || !absPos || !memCnt) goto fail_row;
    for (int i = 0; i < nvar; i++) absBlk[i] = -1;
    for (int k = 0; k < t->numcones; k++)
        for (int a = 0; a < t->cone_nmem[k]; a++) memCnt[t->cone_mem[k][a]]++;
    if (!getenv("GMB_NO_EXP_ABSORB"))
        for (int i = 0; i < nep; i++) {
            const int *mem = t->cone_mem[eOf[i]];
            for (int a = 0; a < 3; a++) {
                int v = mem[a], bk = t->bkx[v];
                double lo = t->blx[v], up = t->bux[v];
                if (memCnt[v] != 1 || t->vartype[v] != PRIMAL_VAR_TYPE_CONT) continue;
                if (bk == PRIMAL_BK_RA) {
                    if (!isfinite(lo) && !isfinite(up)) bk = PRIMAL_BK_FR;
                    else if (!isfinite(lo)) bk = PRIMAL_BK_UP;
                    else if (!isfinite(up)) bk = PRIMAL_BK_LO;
                }
                int ok = bk == PRIMAL_BK_FR;
                /* z_0 and z_1 are nonnegative in PEXP, PPOW and RPOW; x = sg*z */
                if (a < 2 && eSgn[i] > 0 && bk == PRIMAL_BK_LO && lo <= 0.0) ok = 1;
                if (a < 2 && eSgn[i] < 0 && bk == PRIMAL_BK_UP && up >= 0.0) ok = 1;
                if (ok) { absBlk[v] = i; absPos[v] = a; }
            }
        }
    for (int i = 0; i < nep; i++) for (int a = 0; a < 3; a++) if (absBlk[t->cone_mem[eOf[i]][a]] != i || absPos[t->cone_mem[eOf[i]][a]] != a) nElink++;
    /* ---- the same for QUAD/RQUAD members (attempts.md F219) ----
     * A free single-use member of a quadratic cone is the cone coordinate itself; for the first two
     * members of a rotated cone, u = (z_0 + z_1)/sqrt2 and v = (z_0 - z_1)/sqrt2.  A lower bound the
     * cone already implies (the head of QUAD, u and v of RQUAD are nonnegative) does not prevent it.
     * A member that is not absorbed keeps its linking row. */
    sBlk = (int *)malloc((size_t)(nvar > 0 ? nvar : 1) * sizeof(int));
    sPos = (int *)calloc((size_t)(nvar > 0 ? nvar : 1), sizeof(int));
    if (!sBlk || !sPos) goto fail_row;
    for (int i = 0; i < nvar; i++) sBlk[i] = -1;
    if (!getenv("GMB_NO_SOC_ABSORB"))
        for (int i = 0; i < nsoc; i++) {
            const int *mem = t->cone_mem[socCone[i]];
            int rq = t->cone_type[socCone[i]] == PRIMAL_CT_RQUAD;
            for (int a = 0; a < socdim[i]; a++) {
                int v = mem[a], bk = t->bkx[v];
                double lo = t->blx[v], up = t->bux[v];
                if (memCnt[v] != 1 || t->vartype[v] != PRIMAL_VAR_TYPE_CONT) continue;
                if (bk == PRIMAL_BK_RA) {
                    if (!isfinite(lo) && !isfinite(up)) bk = PRIMAL_BK_FR;
                    else if (!isfinite(lo)) bk = PRIMAL_BK_UP;
                    else if (!isfinite(up)) bk = PRIMAL_BK_LO;
                }
                int ok = bk == PRIMAL_BK_FR;
                if (a < (rq ? 2 : 1) && bk == PRIMAL_BK_LO && lo <= 0.0) ok = 1;
                if (ok) { sBlk[v] = i; sPos[v] = a; }
            }
        }
    for (int i = 0; i < nsoc; i++) for (int a = 0; a < socdim[i]; a++) if (sBlk[t->cone_mem[socCone[i]][a]] != i) nSlink++;
/* coefficient cf_ of the absorbed variable v_ in row r_, written on the coordinates of its block */
#define SOCABS(r_, v_, cf_) do { int bi_ = sBlk[v_], ap_ = sPos[v_], c0_ = socOf[bi_]; double w_ = (cf_); \
        if (t->cone_type[socCone[bi_]] == PRIMAL_CT_RQUAD && ap_ < 2) { w_ *= rsq2; \
            if (sdp_tri_add(&TS, (r_), c0_, w_) || sdp_tri_add(&TS, (r_), c0_ + 1, ap_ == 0 ? w_ : -w_)) goto fail_abar; } \
        else if (sdp_tri_add(&TS, (r_), c0_ + ap_, w_)) goto fail_abar; } while (0)
    for (int i = 0; i < nvar; i++) {
        int bk = t->bkx[i];
        double lo = t->blx[i], up = t->bux[i];
        if (bk == PRIMAL_BK_RA) {   /* an infinite side degenerates to FR/LO/UP */
            if (!isfinite(lo) && !isfinite(up)) bk = PRIMAL_BK_FR;
            else if (!isfinite(lo)) bk = PRIMAL_BK_UP;
            else if (!isfinite(up)) bk = PRIMAL_BK_LO;
        }
        if (absBlk[i] >= 0 || sBlk[i] >= 0) { vN[i] = 0; vConst[i] = 0.0; continue; }
        if (bk == PRIMAL_BK_FR) { vN[i] = 2; vIdx[2*i] = nv2++; vIdx[2*i+1] = nv2++; vCoef[2*i] = 1.0; vCoef[2*i+1] = -1.0; }
        else if (bk == PRIMAL_BK_LO) { vN[i] = 1; vIdx[2*i] = nv2++; vCoef[2*i] = 1.0; vConst[i] = lo; }
        else if (bk == PRIMAL_BK_UP) { vN[i] = 1; vIdx[2*i] = nv2++; vCoef[2*i] = -1.0; vConst[i] = up; }
        else if (bk == PRIMAL_BK_RA) {
            /* x = lo + u, u >= 0 capped by the equality row u + s = up - lo. */
            vN[i] = 1; vIdx[2*i] = nv2++; vCoef[2*i] = 1.0; vConst[i] = lo;
            varSlack[i] = nv2++; varRow[i] = m2++; varCap[i] = up - lo;
        }
        else { vN[i] = 0; vConst[i] = lo; }
    }
    for (int k = 0; k < ncon; k++) {
        int bk = t->bkc[k];
        if (bk == PRIMAL_BK_FR) { rowOf[k] = -1; rowSlack[2*k] = rowSlack[2*k+1] = -1; continue; }
        rowOf[k] = m2;
        if (bk == PRIMAL_BK_RA) { m2 += 2; rowSlack[2*k] = nv2++; rowSlack[2*k+1] = nv2++; }
        else if (bk == PRIMAL_BK_FX) { m2 += 1; rowSlack[2*k] = rowSlack[2*k+1] = -1; }
        else { m2 += 1; rowSlack[2*k] = nv2++; rowSlack[2*k+1] = -1; }
    }
    int mTot = m2 + nSlink + nElink;
    /* E2 (mTot x nv2) is built as triplets, never as an array: see SdpTri.
     * The block data are lists (SdpBlk): PSD blocks per block (BL), SOC and
     * exp/power blocks by their linking rows, consecutive per cone. */
    SdpTri T2 = { 0, 0, NULL, NULL, NULL };
    int *E2p = NULL, *E2i = NULL; double *E2v = NULL;
    double *b2 = (double *)calloc((size_t)(mTot > 0 ? mTot : 1), sizeof(double));
    double *c2 = (double *)calloc((size_t)(nv2 > 0 ? nv2 : 1), sizeof(double));
    SdpBarList *BL = (SdpBarList *)calloc((size_t)(nb > 0 ? nb : 1), sizeof(SdpBarList));
    int *Bp = NULL, *Brow = NULL; const double **Bval = NULL;
    double **Csoc = (double **)calloc((size_t)(nsoc > 0 ? nsoc : 1), sizeof(double *));
    int *Sp = (int *)malloc(((size_t)nsoc + 1) * sizeof(int));
    int *Srow = NULL;
    double **Sval = NULL;
    double **Cexp = (double **)calloc((size_t)(nep > 0 ? nep : 1), sizeof(double *));
    int *Ep = (int *)malloc(((size_t)nep + 1) * sizeof(int));
    int *Erow = NULL;
    double **Eval = NULL;
    if (!b2 || !c2 || !BL || !Csoc || !Sp || !Cexp || !Ep) goto fail_exp;
    for (int i = 0; i < nsoc; i++) {
        Csoc[i] = (double *)calloc((size_t)socdim[i], sizeof(double));
        if (!Csoc[i]) goto fail_abar;
    }
    for (int i = 0; i < nep; i++) {
        Cexp[i] = (double *)calloc(3, sizeof(double));
        if (!Cexp[i]) goto fail_abar;
    }
#define E2ADD(r_, c_, v_) do { if (sdp_tri_add(&T2, (r_), (c_), (v_))) goto fail_abar; } while (0)
    for (int i = 0; i < nvar; i++) { double ci = s * t->c[i];
        if (absBlk[i] >= 0) Cexp[absBlk[i]][absPos[i]] += ci * (double)eSgn[absBlk[i]];
        if (sBlk[i] >= 0) { double *cs = Csoc[sBlk[i]]; int a = sPos[i];
            if (t->cone_type[socCone[sBlk[i]]] == PRIMAL_CT_RQUAD && a < 2) { cs[0] += ci * rsq2; cs[1] += (a == 0 ? ci : -ci) * rsq2; }
            else cs[a] += ci; }
        for (int p = 0; p < vN[i]; p++) c2[vIdx[2*i+p]] += ci * vCoef[2*i+p]; }
    for (int k = 0; k < ncon; k++) {
        if (rowOf[k] < 0) continue;
        int r = rowOf[k], bk = t->bkc[k];
        double bb = 0.0;
        for (int e = arp[k]; e < arp[k + 1]; e++) { int i = arj[e]; double a = arv[e]; if (a == 0.0) continue;
            if (absBlk[i] >= 0) { if (sdp_tri_add(&TE, r, 3 * absBlk[i] + absPos[i], a * (double)eSgn[absBlk[i]])) goto fail_abar; continue; }
            if (sBlk[i] >= 0) { SOCABS(r, i, a); continue; }
            bb += a * vConst[i];
            for (int p = 0; p < vN[i]; p++) E2ADD(r, vIdx[2*i+p], a * vCoef[2*i+p]); }
        if (sdp_bar_row(t, k, r, symPq, BL, bkp, bkb)) goto fail_abar;
        if (bk == PRIMAL_BK_RA) {
            int r2 = r + 1;
            for (int e = arp[k]; e < arp[k + 1]; e++) { int i = arj[e]; double a = arv[e]; if (a == 0.0) continue;
                if (absBlk[i] >= 0) { if (sdp_tri_add(&TE, r2, 3 * absBlk[i] + absPos[i], a * (double)eSgn[absBlk[i]])) goto fail_abar; continue; }
                if (sBlk[i] >= 0) { SOCABS(r2, i, a); continue; }
                for (int p = 0; p < vN[i]; p++) E2ADD(r2, vIdx[2*i+p], a * vCoef[2*i+p]); }
            if (sdp_bar_row(t, k, r2, symPq, BL, bkp, bkb)) goto fail_abar;
            E2ADD(r, rowSlack[2*k], -1.0); b2[r] = t->blc[k] - bb;
            E2ADD(r2, rowSlack[2*k+1], 1.0); b2[r2] = t->buc[k] - bb;
        } else if (bk == PRIMAL_BK_LO) { E2ADD(r, rowSlack[2*k], -1.0); b2[r] = t->blc[k] - bb; }
        else if (bk == PRIMAL_BK_UP) { E2ADD(r, rowSlack[2*k], 1.0); b2[r] = t->buc[k] - bb; }
        else { b2[r] = t->blc[k] - bb; }   /* FX */
    }
    /* ---- cap rows of the ranged scalar variables (see the variable loop) ---- */
    for (int i = 0; i < nvar; i++) {
        if (varRow[i] < 0) continue;
        int r = varRow[i];
        E2ADD(r, vIdx[2*i], 1.0);
        E2ADD(r, varSlack[i], 1.0);
        b2[r] = varCap[i];
    }
    /* ---- SOC linking rows, only for the members that were not absorbed ----
     * QUAD  (t, x...): z_a = x_{mem[a]}            -> z_a - x = 0
     * RQUAD (u, v, w...): z_0=(u+v)/sqrt2, z_1=(u-v)/sqrt2, z_{2+j}=w_j
     *   neither of u, v absorbed: sqrt2*z_0 - u - v = 0, sqrt2*z_1 - u + v = 0
     *   only u absorbed:          (z_0 - z_1)/sqrt2 - v = 0
     *   only v absorbed:          (z_0 + z_1)/sqrt2 - u = 0
     *   z_{2+j} - w_j = 0
     * The constant part of a member variable goes to the right-hand side with
     * the OPPOSITE sign, as in every other row here. */
    for (int i = 0, ls = 0; i < nsoc; i++) {
        const int *mem = t->cone_mem[socCone[i]];   /* block i <-> cone socCone[i]:
                                                       exp blocks are not SOC ones */
        int mm = socdim[i], c0 = socOf[i];
        int rq = t->cone_type[socCone[i]] == PRIMAL_CT_RQUAD;
        const double sq2 = sqrt(2.0);
        for (int a = 0; a < mm; a++) {
            int v = mem[a];
            if (sBlk[v] == i) continue;
            int r = m2 + ls++;
            if (rq && a < 2) {
                int o = mem[1 - a];                 /* the other member of the pair */
                if (sBlk[o] == i) {                 /* (z_0 +- z_1)/sqrt2 - x_v = 0 */
                    if (sdp_tri_add(&TS, r, c0, rsq2) || sdp_tri_add(&TS, r, c0 + 1, a == 0 ? rsq2 : -rsq2)) goto fail_abar;
                    b2[r] = vConst[v];
                    for (int p = 0; p < vN[v]; p++) E2ADD(r, vIdx[2*v+p], -vCoef[2*v+p]);
                } else {
                    int vs[2] = { mem[0], mem[1] };
                    double cs[2] = { -1.0, (a == 0) ? -1.0 : 1.0 };
                    double lhsC = 0.0;
                    if (sdp_tri_add(&TS, r, c0 + a, sq2)) goto fail_abar;
                    for (int t2 = 0; t2 < 2; t2++) { int w = vs[t2];
                        lhsC += cs[t2] * vConst[w];
                        for (int p = 0; p < vN[w]; p++) E2ADD(r, vIdx[2*w+p], cs[t2] * vCoef[2*w+p]); }
                    b2[r] = -lhsC;
                }
            } else {
                if (sdp_tri_add(&TS, r, c0 + a, 1.0)) goto fail_abar;
                b2[r] = vConst[v];
                for (int p = 0; p < vN[v]; p++) E2ADD(r, vIdx[2*v+p], -vCoef[2*v+p]);
            }
        }
    }
    /* ---- exp/power linking rows: z_a = sg * x_{mem[a]}, sg = -1 for DEXP
     * (DEXP = -PEXP) and +1 for PEXP/PPOW/RPOW ---- */
    for (int i = 0, lr = 0; i < nep; i++) {
        const int *mem = t->cone_mem[eOf[i]];
        const double sg = (double)eSgn[i];
        for (int a = 0; a < 3; a++) {
            int v = mem[a];
            if (absBlk[v] == i && absPos[v] == a) continue;
            int r = m2 + nSlink + lr++;
            if (sdp_tri_add(&TE, r, 3 * i + a, 1.0)) goto fail_abar;
            b2[r] = sg * vConst[v];
            for (int p = 0; p < vN[v]; p++) E2ADD(r, vIdx[2*v+p], -(sg * vCoef[2*v+p]));
        }
    }
#undef E2ADD
#undef SOCABS
    {   /* exp/power block lists from the triplets: per block the rows ascending, one entry per row */
        int *bc = (int *)calloc((size_t)nep + 2, sizeof(int));
        int *ord = (int *)malloc((size_t)(TE.n > 0 ? TE.n : 1) * sizeof(int));
        if (!bc || !ord) { free(bc); free(ord); goto fail_abar; }
        for (int q = 0; q < TE.n; q++) bc[TE.c[q] / 3 + 1]++;
        for (int i = 0; i < nep; i++) bc[i + 1] += bc[i];
        {   int *cur = (int *)malloc((size_t)(nep > 0 ? nep : 1) * sizeof(int));
            if (!cur) { free(bc); free(ord); goto fail_abar; }
            for (int i = 0; i < nep; i++) cur[i] = bc[i];
            for (int q = 0; q < TE.n; q++) ord[cur[TE.c[q] / 3]++] = q;
            free(cur); }
        for (int i = 0; i < nep; i++)          /* rows ascending inside a block (stable insertion sort) */
            for (int a = bc[i] + 1; a < bc[i + 1]; a++) {
                int q = ord[a], b = a - 1;
                while (b >= bc[i] && TE.r[ord[b]] > TE.r[q]) { ord[b + 1] = ord[b]; b--; }
                ord[b + 1] = q;
            }
        for (int i = 0; i < nep; i++)
            for (int a = bc[i]; a < bc[i + 1]; a++)
                if (a == bc[i] || TE.r[ord[a]] != TE.r[ord[a - 1]]) nEval++;
        Erow = (int *)malloc((size_t)(nEval > 0 ? nEval : 1) * sizeof(int));
        Eval = (double **)calloc((size_t)(nEval > 0 ? nEval : 1), sizeof(double *));
        if (!Erow || !Eval) { free(bc); free(ord); goto fail_abar; }
        int w = 0;
        for (int i = 0; i < nep; i++) {
            Ep[i] = w;
            for (int a = bc[i]; a < bc[i + 1]; a++) {
                int q = ord[a];
                if (a == bc[i] || TE.r[q] != TE.r[ord[a - 1]]) {
                    Erow[w] = TE.r[q];
                    Eval[w] = (double *)calloc(3, sizeof(double));
                    if (!Eval[w]) { free(bc); free(ord); goto fail_abar; }
                    w++;
                }
                Eval[w - 1][TE.c[q] % 3] += TE.v[q];
            }
        }
        Ep[nep] = w;
        free(bc); free(ord);
        free(TE.r); free(TE.c); free(TE.v); TE.r = TE.c = NULL; TE.v = NULL; TE.n = TE.cap = 0;
    }
    {   /* SOC block lists from the triplets: per block the rows ascending, one dense vector per row */
        int *cb = (int *)malloc((size_t)(nSocVar > 0 ? nSocVar : 1) * sizeof(int));
        int *bc = (int *)calloc((size_t)nsoc + 2, sizeof(int));
        int *ord = (int *)malloc((size_t)(TS.n > 0 ? TS.n : 1) * sizeof(int));
        int *cur = (int *)malloc((size_t)(nsoc > 0 ? nsoc : 1) * sizeof(int));
        if (!cb || !bc || !ord || !cur) { free(cb); free(bc); free(ord); free(cur); goto fail_abar; }
        for (int i = 0; i < nsoc; i++) for (int a = 0; a < socdim[i]; a++) cb[socOf[i] + a] = i;
        for (int q = 0; q < TS.n; q++) bc[cb[TS.c[q]] + 1]++;
        for (int i = 0; i < nsoc; i++) bc[i + 1] += bc[i];
        for (int i = 0; i < nsoc; i++) cur[i] = bc[i];
        for (int q = 0; q < TS.n; q++) ord[cur[cb[TS.c[q]]]++] = q;
        free(cur);
        for (int i = 0; i < nsoc; i++)         /* rows ascending inside a block (stable insertion sort) */
            for (int a = bc[i] + 1; a < bc[i + 1]; a++) {
                int q = ord[a], b = a - 1;
                while (b >= bc[i] && TS.r[ord[b]] > TS.r[q]) { ord[b + 1] = ord[b]; b--; }
                ord[b + 1] = q;
            }
        int cnt = 0;
        for (int i = 0; i < nsoc; i++)
            for (int a = bc[i]; a < bc[i + 1]; a++)
                if (a == bc[i] || TS.r[ord[a]] != TS.r[ord[a - 1]]) cnt++;
        Srow = (int *)malloc((size_t)(cnt > 0 ? cnt : 1) * sizeof(int));
        Sval = (double **)calloc((size_t)(cnt > 0 ? cnt : 1), sizeof(double *));
        if (!Srow || !Sval) { free(cb); free(bc); free(ord); goto fail_abar; }
        nSval = cnt;
        int w = 0;
        for (int i = 0; i < nsoc; i++) {
            Sp[i] = w;
            for (int a = bc[i]; a < bc[i + 1]; a++) {
                int q = ord[a];
                if (a == bc[i] || TS.r[q] != TS.r[ord[a - 1]]) {
                    Srow[w] = TS.r[q];
                    Sval[w] = (double *)calloc((size_t)socdim[i], sizeof(double));
                    if (!Sval[w]) { free(cb); free(bc); free(ord); goto fail_abar; }
                    w++;
                }
                Sval[w - 1][TS.c[q] - socOf[i]] += TS.v[q];
            }
        }
        Sp[nsoc] = w;
        free(cb); free(bc); free(ord);
        free(TS.r); free(TS.c); free(TS.v); TS.r = TS.c = NULL; TS.v = NULL; TS.n = TS.cap = 0;
    }
    if (sdp_tri_csr(&T2, mTot, nv2, &E2p, &E2i, &E2v)) goto fail_abar;
    {   /* the PSD block lists, flattened block by block */
        int tot = 0;
        for (int b = 0; b < nb; b++) tot += BL[b].n;
        Bp = (int *)malloc(((size_t)nb + 1) * sizeof(int));
        Brow = (int *)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int));
        Bval = (const double **)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(double *));
        if (!Bp || !Brow || !Bval) goto fail_abar;
        int q = 0;
        for (int b = 0; b < nb; b++) { Bp[b] = q;
            for (int e = 0; e < BL[b].n; e++) { Brow[q] = BL[b].row[e]; Bval[q] = BL[b].val[e]; q++; } }
        Bp[nb] = q;
    }
    free(T2.r); free(T2.c); free(T2.v); T2.r = T2.c = NULL; T2.v = NULL;
    if (getenv("GMB_DBG")) {
        fprintf(stderr, "  [phase] sdp_ipm conv=%.4fs\n", (double)(clock() - g_phase_t0) / (double)CLOCKS_PER_SEC);
        g_phase_t0 = clock();
    }

    /* ---- solve ---- */
    double *x2 = (double *)calloc((size_t)(nv2 > 0 ? nv2 : 1), sizeof(double));
    double *y2 = (double *)calloc((size_t)(mTot > 0 ? mTot : 1), sizeof(double));
    double **Xb = (double **)calloc((size_t)(nb > 0 ? nb : 1), sizeof(double *));
    double **Sb = (double **)calloc((size_t)(nb > 0 ? nb : 1), sizeof(double *));
    double **Zsoc = (double **)calloc((size_t)(nsoc > 0 ? nsoc : 1), sizeof(double *));
    double **Ssoc = (double **)calloc((size_t)(nsoc > 0 ? nsoc : 1), sizeof(double *));
    double **Zexp = (double **)calloc((size_t)(nep > 0 ? nep : 1), sizeof(double *));
    double **Sexp = (double **)calloc((size_t)(nep > 0 ? nep : 1), sizeof(double *));
    int alloc_ok = x2 && y2 && Xb && Sb && Zsoc && Ssoc && Zexp && Sexp;
    for (int j = 0; j < nb && alloc_ok; j++) {
        int d = t->barDim[j];
        Xb[j] = (double *)calloc((size_t)d * d, sizeof(double));
        Sb[j] = (double *)calloc((size_t)d * d, sizeof(double));
        if (!Xb[j] || !Sb[j]) alloc_ok = 0;
    }
    for (int i = 0; i < nsoc && alloc_ok; i++) {
        Zsoc[i] = (double *)calloc((size_t)socdim[i], sizeof(double));
        Ssoc[i] = (double *)calloc((size_t)socdim[i], sizeof(double));
        if (!Zsoc[i] || !Ssoc[i]) alloc_ok = 0;
    }
    for (int i = 0; i < nep && alloc_ok; i++) {
        Zexp[i] = (double *)calloc(3, sizeof(double));
        Sexp[i] = (double *)calloc(3, sizeof(double));
        if (!Zexp[i] || !Sexp[i]) alloc_ok = 0;
    }
    /* primal warm start: map `warm_x` into the converted space (NaN =
     * unset; a boundary value gives 0, which the IPM ignores to stay
     * inside the nonnegative cone). The dual (`puty`) is not yet
     * threaded through: it is the declared open half of this warm start. */
    double *xwarm2 = NULL;
    if (t->has_warm && t->warm_x && nv2 > 0) {
        xwarm2 = (double *)malloc((size_t)nv2 * sizeof(double));
        if (xwarm2) {
            for (int i = 0; i < nv2; i++) xwarm2[i] = NAN;
            for (int i = 0; i < nvar; i++) {
                if (t->warm_x[i] != t->warm_x[i]) continue;
                for (int p = 0; p < vN[i]; p++) {
                    double v = vCoef[2*i+p] * (t->warm_x[i] - vConst[i]);
                    xwarm2[vIdx[2*i+p]] = v > 0.0 ? v : 0.0;
                }
            }
        }
    }
    double *ywarm2 = NULL;
    if (t->has_warm && t->warm_y && mTot > 0) {
        ywarm2 = (double *)malloc((size_t)mTot * sizeof(double));
        if (ywarm2) {
            for (int k = 0; k < mTot; k++) ywarm2[k] = NAN;
            for (int k = 0; k < ncon; k++)
                if (rowOf[k] >= 0 && t->bkc[k] != PRIMAL_BK_RA &&
                    t->warm_y[k] == t->warm_y[k])
                    ywarm2[rowOf[k]] = -s * t->warm_y[k];
        }
    }
    PRIMALrescodee rc = PRIMAL_RES_OK;
    if (!alloc_ok) rc = PRIMAL_RES_ERR_ALLOC;
    else {
        int fb = 0;
        SdpCsr A2 = { E2p, E2i, E2v };
        SdpBlk BA = { Bp, Brow, Bval };
        SdpBlk BS = { Sp, Srow, (const double *const *)Sval };
        SdpBlk BE = { Ep, Erow, (const double *const *)Eval };
        /* Try the corrected engine on mixed SOC/PEXP and larger pure PEXP
         * models. If the pure PEXP trial cannot certify its point, let the
         * original engine run before the dispatcher considers cuts. */
        int higher = 0;
        int pure_pexp = nsoc == 0 && nep >= SDP_PEXP_PURE_MIN_BLOCKS;
        for (int i = 0; pure_pexp && i < nep; i++)
            pure_pexp = t->cone_type[eOf[i]] == PRIMAL_CT_PEXP;
        if ((nsoc > 0 || pure_pexp) && nb == 0 && !getenv("GMB_NO_EXP_HIGHER"))
            for (int i = 0; i < nep; i++) if (ekind[i] == EXPCONE_PEXP) higher = 1;
        int st;
        do {
            st = (higher ? sdp_ipm_csr_corrected : sdp_ipm_csr)(mTot, nv2, &A2, b2, c2, nb, t->barDim,
                         (const double *const *)Cbar, &BA,
                         nsoc, socdim, (const double *const *)Csoc, &BS,
                         nep, ekind, ealpha, (const double *const *)Cexp, &BE,
                         iter_cap(t->max_iter_intpnt), 1e-7, t->tol_co_pfeas, t->tol_co_dfeas, t->tol_co_gap,
                         t->tol_near_rel,
                         x2, Xb, y2, Sb, Zsoc, Ssoc, Zexp, Sexp, xwarm2, ywarm2, &fb);
            if (st == 0 || !higher || !pure_pexp || getenv("GMB_EXP_DA") ||
                getenv("GMB_NO_EXP_RETRY")) break;
            higher = 0;
        } while (1);
        if (getenv("GMB_DBG")) {
                fprintf(stderr, "  [phase] sdp_ipm solve=%.4fs\n",
                    (double)(clock() - g_phase_t0) / (double)CLOCKS_PER_SEC);
            g_phase_t0 = clock();
        }
        /* Retain SOC duals only for a successful native answer. A subsequent
         * fallback must not inherit the certificate of a different point. */
        if (st == 0 && nsoc == t->numcones && nsoc > 0) {
            int shared = 0;
            for (int k = 0; k < nsoc && !shared; k++)
                for (int a = 0; a < socdim[k] && !shared; a++)
                    for (int q = 0; q < k && !shared; q++)
                        for (int b = 0; b < socdim[q]; b++)
                            if (t->cone_mem[k][a] == t->cone_mem[q][b]) shared = 1;
            if (shared) {
                t->soc_dual = (SocDual *)malloc((size_t)nSocVar * sizeof(SocDual));
                if (!t->soc_dual) { st = 2; fb = 0; }
                else {
                    int p = 0;
                    for (int k = 0; k < nsoc; k++) for (int a = 0; a < socdim[k]; a++) {
                        SocDual *v = &t->soc_dual[p++];
                        v->cone = k; v->pos = a; v->var = t->cone_mem[k][a];
                        v->value = Ssoc[k][a];
                        if (t->cone_type[k] == PRIMAL_CT_RQUAD && a < 2)
                            v->value = (Ssoc[k][0] + (a == 0 ? Ssoc[k][1] : -Ssoc[k][1])) / sqrt(2.0);
                    }
                    t->nsoc_dual = nSocVar;
                }
            }
        }
        if (st == 0 || fb) {
            for (int i = 0; i < nvar; i++) { double v = vConst[i];
                for (int p = 0; p < vN[i]; p++) v += vCoef[2*i+p] * x2[vIdx[2*i+p]];
                t->x[i] = v; }
            for (int i = 0; i < nvar; i++)
                if (absBlk[i] >= 0) t->x[i] = (double)eSgn[absBlk[i]] * Zexp[absBlk[i]][absPos[i]];
            for (int i = 0; i < nvar; i++)
                if (sBlk[i] >= 0) { const double *zs = Zsoc[sBlk[i]]; int a = sPos[i];
                    if (t->cone_type[socCone[sBlk[i]]] == PRIMAL_CT_RQUAD && a < 2) t->x[i] = (zs[0] + (a == 0 ? zs[1] : -zs[1])) * rsq2;
                    else t->x[i] = zs[a]; }
            for (int j = 0; j < nb; j++) { int d = t->barDim[j];
                for (int a = 0; a < d * d; a++) t->barx[j][a] = Xb[j][a]; }
            for (int k = 0; k < ncon; k++) t->y[k] = (rowOf[k] >= 0) ? -s * y2[rowOf[k]] : 0.0;
            for (int j = 0; j < nb; j++) { int d = t->barDim[j];
                for (int a = 0; a < d * d; a++) t->barsj[j][a] = Sb[j][a]; }
            /* Publish the scalar reduced costs as well as the matrix duals.
             * The public stationarity convention is c + A'y + z = 0 in the
             * task's original sense. A cone member's dual stays in its cone,
             * so it has no separate scalar reduced cost here. */
            for (int k = 0; k < ncon; k++) {
                t->slc[k] = t->y[k] < 0.0 ? t->y[k] : 0.0;
                t->suc[k] = t->y[k] > 0.0 ? t->y[k] : 0.0;
            }
            for (int i = 0; i < nvar; i++) {
                double z = 0.0;
                if (memCnt[i] == 0) {
                    z = -t->c[i];
                    const Col *col = &t->cols[i];
                    for (int k = 0; k < col->nz; k++) z -= col->val[k] * t->y[col->sub[k]];
                }
                t->slx[i] = z < 0.0 ? z : 0.0;
                t->sux[i] = z > 0.0 ? z : 0.0;
            }
            double pobj = t->cfix;
            for (int i = 0; i < nvar; i++) pobj += t->c[i] * t->x[i];
            for (int k = 0; k < t->nbarC; k++) {
                int b = t->barC_bar[k], m = t->barC_sym[k], d = t->barDim[b]; double tr = 0.0;
                for (int p = 0; p < d; p++) for (int q = p; q < d; q++)
                    tr += symPq[m][bar_pack(d, p, q)] * t->barx[b][p * d + q];
                pobj += t->barC_coef[k] * tr;
            }
            double dob = 0.0;
            for (int k = 0; k < mTot; k++) dob += b2[k] * y2[k];
            /* b2'y2 is the dual of the SHIFTED problem: a variable written as
             * x_i = vConst_i + coef*x2 loses its c_i*vConst_i from the
             * converted objective, and the fixed term cfix is not in it at all.
             * Both must come back for dobj to be the dual of the user's model. */
            double kfix = t->cfix;
            for (int i = 0; i < nvar; i++) kfix += t->c[i] * vConst[i];
            t->pobj = pobj; t->dobj = s * dob + kfix;
            t->has_sol = 1; t->solsta = PRIMAL_SOL_STA_OPTIMAL;
            /* fb: the point is published as a fallback, but the native verdict
             * stays "unresolved" -- the dispatcher tries the cuts and delivers
             * this only if they do not answer either. */
            rc = (st == 0) ? PRIMAL_RES_OK : PRIMAL_RES_TRM_MAX_ITER;
            if (st == 0) tlog(t, "optimal solution found (SDP IPM)\n");
        } else {
            rc = (st == 2) ? PRIMAL_RES_ERR_ALLOC : PRIMAL_RES_TRM_MAX_ITER;
            /* No solution is published here: opt_prepare zeroed x/pobj/dobj and
             * this route filled none of them, so has_sol=1 would hand the
             * getters an all-zero vector and an objective of 0 as if they were
             * the solver's answer -- the policy T87 set for getprimalobj. */
            t->solsta = PRIMAL_SOL_STA_UNKNOWN;
        }
    }
    for (int j = 0; j < nb; j++) { free(Xb ? Xb[j] : NULL); free(Sb ? Sb[j] : NULL); }
    for (int i = 0; i < nsoc; i++) { free(Zsoc ? Zsoc[i] : NULL); free(Ssoc ? Ssoc[i] : NULL); }
    for (int i = 0; i < nep; i++) { free(Zexp ? Zexp[i] : NULL); free(Sexp ? Sexp[i] : NULL); }
    free(Xb); free(Sb); free(Zsoc); free(Ssoc); free(Zexp); free(Sexp); free(x2); free(y2);
    free(xwarm2); free(ywarm2);
    sdp_blocks_free(nb, BL, nSval, Sval, nEval, Eval);
    free(Bp); free(Brow); free(Bval); free(Sp); free(Srow); free(Ep); free(Erow);
    free(E2p); free(E2i); free(E2v); free(b2); free(c2);
    free(absBlk); free(absPos); free(memCnt); free(sBlk); free(sPos);
    for (int i = 0; i < nsoc; i++) free(Csoc[i]);
    for (int i = 0; i < nep; i++) free(Cexp[i]);
    free(Csoc); free(Cexp);
    free(socdim); free(socOf); free(socCone); free(ekind); free(ealpha); free(eOf); free(eSgn);
    free(vN); free(vIdx); free(vCoef); free(vConst);
    free(arp); free(arj); free(arv); free(bkp); free(bkb);
    free(varRow); free(varSlack); free(varCap);
    free(rowOf); free(rowSlack);
    for (int j = 0; j < nb; j++) free(Cbar[j]);
    free(Cbar);
    for (int m = 0; m < t->nsym; m++) free(symPq[m]);
    free(symPq);
    return rc;

fail_abar:
    if (Csoc) for (int i = 0; i < nsoc; i++) free(Csoc[i]);
    if (Cexp) for (int i = 0; i < nep; i++) free(Cexp[i]);
fail_exp:
    sdp_blocks_free(nb, BL, nSval, Sval, nEval, Eval);
    free(Bp); free(Brow); free(Bval); free(Sp); free(Srow); free(Ep); free(Erow);
    free(Csoc); free(Cexp);
    free(T2.r); free(T2.c); free(T2.v); free(E2p); free(E2i); free(E2v);
    free(b2); free(c2);
fail_row:
    free(absBlk); free(absPos); free(memCnt); free(TE.r); free(TE.c); free(TE.v);
    free(sBlk); free(sPos); free(TS.r); free(TS.c); free(TS.v);
    free(vN); free(vIdx); free(vCoef); free(vConst);
    free(arp); free(arj); free(arv); free(bkp); free(bkb);
    free(varRow); free(varSlack); free(varCap);
    free(rowOf); free(rowSlack);
fail_cbar:
    for (int j = 0; j < nb; j++) free(Cbar[j]);
    free(Cbar);
fail_sym:
    for (int m = 0; m < t->nsym; m++) free(symPq[m]);
    free(symPq);
    free(socdim); free(socOf); free(socCone); free(ekind); free(ealpha); free(eOf); free(eSgn);
    return PRIMAL_RES_ERR_ALLOC;
}

/* Dense row-major -> the column-major triplets stdform_build takes. Returns 0
 * on allocation failure, leaving the three outputs NULL. */
static int dense_to_csc(const double *A, int nrow, int ntot,
                        int **pptr, int **psub, double **pval) {
    int nz = 0;
    *pptr = NULL; *psub = NULL; *pval = NULL;
    for (int rr = 0; rr < nrow; rr++)
        for (int jj = 0; jj < ntot; jj++)
            if (A[(size_t)rr * ntot + jj] != 0.0) nz++;
    int *ptr = (int *)malloc((size_t)(ntot + 1) * sizeof(int));
    int *sub = (int *)malloc((size_t)(nz > 0 ? nz : 1) * sizeof(int));
    double *val = (double *)malloc((size_t)(nz > 0 ? nz : 1) * sizeof(double));
    if (!ptr || !sub || !val) { free(ptr); free(sub); free(val); return 0; }
    int w = 0;
    for (int jj = 0; jj < ntot; jj++) {
        ptr[jj] = w;
        for (int rr = 0; rr < nrow; rr++)
            if (A[(size_t)rr * ntot + jj] != 0.0) {
                sub[w] = rr; val[w] = A[(size_t)rr * ntot + jj]; w++;
            }
    }
    ptr[ntot] = w;
    *pptr = ptr; *psub = sub; *pval = val;
    return 1;
}


/* The outer approximation caps the bar entries (SDP_BIGM) so that its very
 * first LP -- which has no cuts yet -- has a finite answer. A solution sitting
 * ON that cap is the answer of the capped problem, and nothing about it is a
 * statement on the model. This is where such a point is settled: the direction
 * is measured where it has to hold, on the model as written,
 *   a_i' rho = 0 on an equality row, <= 0 on a row capped above, >= 0 on a row
 *     bounded below -- so x + t rho keeps every row satisfied for every t >= 0;
 *   rho_j >= 0 under a lower bound, <= 0 under an upper one, 0 under both;
 *   rho_bar PSD, so x + t rho keeps every bar inside the cone;
 *   rho in K for every cone of the task -- the recession cone of a convex cone
 *     is the cone itself -- which is why an untestable cone type fails here;
 *   c' rho < 0, so the objective runs to -infinity along it.
 * Those five are what a primal ray of the model means. The LP is only where a
 * candidate comes from: a candidate that does not measure proves nothing, and
 * 0 is returned so that no status at all is claimed for the model. rho is
 * normalized here to max |.| = 1, which is what makes the tolerances below
 * relative to the model's own coefficients instead of to the cap. */
static int sdp_ray_measures(PRIMALtask_t t, int nvar, int nb, int ntot,
                            const int *barOff, const double *Arow, int nrowmodel,
                            const double *c, double *rho) {
    double mx = 0.0, scale = 1.0;
    for (int j = 0; j < ntot; j++) if (isfinite(rho[j]) && fabs(rho[j]) > mx) mx = fabs(rho[j]);
    if (!(mx > 0.0)) return 0;
    for (int j = 0; j < ntot; j++) rho[j] /= mx;
    for (int rr = 0; rr < nrowmodel; rr++)
        for (int j = 0; j < ntot; j++) {
            double a = fabs(Arow[(size_t)rr * ntot + j]);
            if (a > scale) scale = a;
        }
    double tol = 1e-8 * scale;
    int ii = 0;
    for (int rr = 0; rr < nrowmodel; rr++) {
        while (ii < t->numcon && t->bkc[ii] == PRIMAL_BK_FR) ii++;  /* the row loop skipped these */
        if (ii >= t->numcon) return 0;
        double v = 0.0;
        for (int j = 0; j < ntot; j++) v += Arow[(size_t)rr * ntot + j] * rho[j];
        if (t->bkc[ii] != PRIMAL_BK_LO && v >  tol) return 0;   /* the row has an upper side */
        if (t->bkc[ii] != PRIMAL_BK_UP && v < -tol) return 0;   /* ... or a lower one */
        ii++;
    }
    for (int j = 0; j < nvar; j++) {
        double lo, up;
        bound_range(t->bkx[j], t->blx[j], t->bux[j], &lo, &up);
        if (isfinite(up) && rho[j] >  tol) return 0;
        if (isfinite(lo) && rho[j] < -tol) return 0;
    }
    for (int j = 0; j < nb; j++) {
        int d = t->barDim[j];
        double *R = (double *)malloc((size_t)d * (size_t)d * sizeof(double));
        if (!R) return 0;
        for (int p = 0; p < d; p++)
            for (int q = p; q < d; q++) {
                double v = rho[barOff[j] + bar_pack(d, p, q)];
                R[p * d + q] = v; R[q * d + p] = v;
            }
        double emax = 0.0, e = bar_min_eig(d, R, &emax);
        free(R);
        if (!(e >= -t->semi_tol_approx * (1.0 + emax))) return 0;
    }
    /* The cones of the model, which the candidate LP does not carry: an LP
     * cannot write them. Each is a closed convex cone, so its recession cone is
     * the cone itself and the direction has to lie inside it. The block is
     * normalised by its own largest entry because membership is scale invariant
     * while rho is normalised as a whole -- otherwise a cone sitting on small
     * coordinates of a big vector would be judged against the wrong scale. */
    for (int k = 0; k < t->numcones; k++) {
        int ct = t->cone_type[k], nk = t->cone_nmem[k];
        if (ct != PRIMAL_CT_QUAD && ct != PRIMAL_CT_RQUAD && ct != PRIMAL_CT_PEXP &&
            ct != PRIMAL_CT_DEXP && ct != PRIMAL_CT_PPOW && ct != PRIMAL_CT_RPOW)
            return 0;                  /* not testable here: claim nothing */
        if (nk <= 0 || !t->cone_mem[k]) return 0;
        double *cv = (double *)malloc((size_t)nk * sizeof(double));
        if (!cv) return 0;
        double sc = 0.0;
        for (int i = 0; i < nk; i++) {
            cv[i] = rho[t->cone_mem[k][i]];
            if (fabs(cv[i]) > sc) sc = fabs(cv[i]);
        }
        if (sc > 0.0) for (int i = 0; i < nk; i++) cv[i] /= sc;
        int in = cone_signed_slack(ct, t->cone_param[k], cv, nk) >= -1e-8;
        free(cv);
        if (!in) return 0;
    }
    double cr = 0.0, cs = 1.0;
    for (int j = 0; j < ntot; j++) { cr += c[j] * rho[j]; cs += fabs(c[j]); }
    return cr < -1e-8 * cs;
}

/* Where a verdict about a model is settled when the route's own numbers cannot
 * give one: an answer sitting on a bound WE put there, or a conic run that ran
 * out of iterations. Either way the candidate is asked from the MODEL as
 * written -- its rows, its bounds, its cost, one compressed block of columns per
 * bar -- never from the rows a route accumulated on the way, because those bind
 * the escape directions too and would tie the verdict to a trajectory.
 * The cones cannot be written by an LP, so the candidate carries a POLYHEDRAL
 * INNER approximation of each quad/rotated block (t >= sum |u_i| for QUAD,
 * (t+u) >= |t-u| + sqrt(2) sum |v_i| for RQUAD: 2^(nk-1) sign rows, each a
 * subset of the cone because the 1-norm dominates the 2-norm). A narrower
 * candidate set can only MISS a recession direction, never invent one, and what
 * decides is still the measurement. An exponential or power block has no
 * polyhedral inner approximation worth writing -- a finite set of its rays
 * generates a cone strictly inside it -- so such a block is simply absent from
 * the candidate and can only make the answer "no verdict".
 * mode 1 asks whether the model is INFEASIBLE, and that needs the OPPOSITE
 * relaxation: a set that CONTAINS each cone, because an LP found infeasible on a
 * subset of the model says nothing about the model. Only the LINEAR CONSEQUENCES
 * of membership are written -- the domain faces (t >= 0 and u >= 0, negated for
 * DEXP) and, for QUAD, t >= |u_i| for each free member. Infeasibility of that
 * relaxation is infeasibility of the model; feasibility of it is not feasibility
 * of the model, so a "no" stays silent, as it does for mode 0.
 * 1 = the witness the mode asks about measured, 0 = none measured (nothing is
 * claimed about the model), -1 = out of memory. */
int model_lp_witness(PRIMALtask_t t, int s, double **symPq, int mode,
                            const char *tag, double *rayout, double *dualout) {
    int nvar = t->numvar, ncon = t->numcon, nb = t->numbarvar;
    int ntot = nvar, nrowmodel = 0, nrowcone = 0, nrowlp;
    for (int j = 0; j < nb; j++) ntot += t->barDim[j] * (t->barDim[j] + 1) / 2;
    for (int i = 0; i < ncon; i++) if (t->bkc[i] != PRIMAL_BK_FR) nrowmodel++;
    for (int k = 0; k < t->numcones; k++) {
        int ct = t->cone_type[k], nk = t->cone_nmem[k];
        if (nk < 2) continue;
        if (mode == 0) {
            if ((ct == PRIMAL_CT_QUAD || ct == PRIMAL_CT_RQUAD) && nk - 1 <= 8)
                nrowcone += 1 << (nk - 1);
        } else if (ct == PRIMAL_CT_QUAD) {
            nrowcone += 1 + 2 * (nk - 1);
        } else if (ct == PRIMAL_CT_RQUAD || ct == PRIMAL_CT_PEXP ||
                   ct == PRIMAL_CT_DEXP   || ct == PRIMAL_CT_PPOW ||
                   ct == PRIMAL_CT_RPOW) {
            nrowcone += 2;
        }
    }
    nrowlp = nrowmodel + nrowcone;
    if (nrowlp <= 0 || ntot <= 0) return 0;

    int *barOff = (int *)malloc((size_t)(nb > 0 ? nb : 1) * sizeof(int));
    double *A = (double *)calloc((size_t)nrowlp * (size_t)ntot, sizeof(double));
    double *c = (double *)calloc((size_t)ntot, sizeof(double));
    double *lx = (double *)malloc((size_t)ntot * sizeof(double));
    double *ux = (double *)malloc((size_t)ntot * sizeof(double));
    double *lc = (double *)malloc((size_t)nrowlp * sizeof(double));
    double *uc = (double *)malloc((size_t)nrowlp * sizeof(double));
    if (!barOff || !A || !c || !lx || !ux || !lc || !uc) {
        free(barOff); free(A); free(c); free(lx); free(ux); free(lc); free(uc);
        return -1;
    }
    {
        int bo = nvar;
        for (int j = 0; j < nb; j++) {
            int d = t->barDim[j];
            barOff[j] = bo;
            bo += d * (d + 1) / 2;
        }
    }
    for (int j = 0; j < nvar; j++) {
        if (mode == 0) c[j] = s * t->c[j];   /* mode 1 asks feasibility: cost 0 */
        switch (t->bkx[j]) {
            case PRIMAL_BK_FR: lx[j] = -INF; ux[j] = INF; break;
            case PRIMAL_BK_LO: lx[j] = t->blx[j]; ux[j] = INF; break;
            case PRIMAL_BK_UP: lx[j] = -INF; ux[j] = t->bux[j]; break;
            case PRIMAL_BK_RA: lx[j] = t->blx[j]; ux[j] = t->bux[j]; break;
            default:        lx[j] = ux[j] = t->blx[j]; break;
        }
    }
    /* The cap is what this function exists to question: here the bar entries are
     * free, except that a PSD matrix has a nonnegative diagonal. */
    for (int j = nvar; j < ntot; j++) { lx[j] = -INF; ux[j] = INF; }
    for (int j = 0; j < nb; j++) {
        int d = t->barDim[j];
        for (int p = 0; p < d; p++) lx[barOff[j] + bar_pack(d, p, p)] = 0.0;
    }
    for (int k = 0; k < t->nbarC; k++) {
        int b = t->barC_bar[k], m = t->barC_sym[k], d = t->barDim[b];
        int pq = d * (d + 1) / 2;
        for (int e = 0; e < pq; e++)
            c[barOff[b] + e] += s * t->barC_coef[k] * symPq[m][e];
    }
    {
        int r = 0;
        for (int i = 0; i < ncon; i++) {
            if (t->bkc[i] == PRIMAL_BK_FR) continue;   /* the row loop has no content */
            for (int j = 0; j < nvar; j++) {
                const Col *col = &t->cols[j];
                for (int k = 0; k < col->nz; k++)
                    if (col->sub[k] == i) A[(size_t)r * ntot + j] += col->val[k];
            }
            for (int k = 0; k < t->nbarA; k++) {
                if (t->barA_con[k] != i) continue;
                int b = t->barA_bar[k], m = t->barA_sym[k], d = t->barDim[b];
                int pq = d * (d + 1) / 2;
                for (int e = 0; e < pq; e++)
                    A[(size_t)r * ntot + barOff[b] + e] += t->barA_coef[k] * symPq[m][e];
            }
            lc[r] = (t->bkc[i] == PRIMAL_BK_UP) ? -INF : t->blc[i];
            uc[r] = (t->bkc[i] == PRIMAL_BK_LO) ? INF : t->buc[i];
            if (t->bkc[i] == PRIMAL_BK_FX) { lc[r] = uc[r] = t->blc[i]; }
            r++;
        }
    }

    /* The rows each mode asks about: mode 0 the INNER set of each quad block
     * (one row per sign pattern, homogeneous, so that a direction satisfying
     * them all is inside K and K's recession cone -- which for a cone is K
     * itself -- is not approximated up); mode 1 the consequences that membership
     * IMPLIES, which is the other direction and the only one that can prove an
     * infeasibility. */
    {
        int r = nrowmodel;
        for (int k = 0; k < t->numcones && r < nrowlp; k++) {
            int ct = t->cone_type[k], nk = t->cone_nmem[k];
            const int *mi = t->cone_mem[k];
            if (nk < 2 || !mi) continue;
            for (int p = 0; p < nk; p++)
                if (mi[p] < 0 || mi[p] >= nvar) { nk = 0; break; }
            if (nk == 0) continue;
            if (mode == 1) {
                /* What membership IMPLIES, linearly. QUAD: t >= 0 and t >= |u_i|,
                 * one row per sign. The other kinds have nothing beyond their
                 * domain faces t >= 0, u >= 0 (and PEXP adds none on v), and
                 * DEXP = -PEXP, so its faces are those two negated -- which is
                 * all `g` carries. A superset of each cone: infeasible here is
                 * infeasible in the model. */
                double g = (ct == PRIMAL_CT_DEXP) ? -1.0 : 1.0;
                if (ct == PRIMAL_CT_QUAD) {
                    for (int i = 1; i < nk && r < nrowlp; i++) {
                        for (int sg = 0; sg < 2 && r < nrowlp; sg++, r++) {
                            double *row = A + (size_t)r * (size_t)ntot;
                            row[mi[0]] += 1.0;
                            row[mi[i]] += sg ? -1.0 : 1.0;
                            lc[r] = 0.0; uc[r] = INF;
                        }
                    }
                    if (r < nrowlp) {
                        A[(size_t)r * ntot + mi[0]] += 1.0;
                        lc[r] = 0.0; uc[r] = INF; r++;
                    }
                } else if (ct == PRIMAL_CT_RQUAD || ct == PRIMAL_CT_PEXP ||
                           ct == PRIMAL_CT_DEXP   || ct == PRIMAL_CT_PPOW ||
                           ct == PRIMAL_CT_RPOW) {
                    for (int i = 0; i < 2 && r < nrowlp; i++, r++) {
                        A[(size_t)r * ntot + mi[i]] += g;
                        lc[r] = 0.0; uc[r] = INF;
                    }
                }
                continue;
            }
            if ((ct != PRIMAL_CT_QUAD && ct != PRIMAL_CT_RQUAD) || nk - 1 > 8)
                continue;      /* one row per sign pattern: this is a DENSE LP, and
                                * 2^(nk-1) is the cost of the inner set */
            int nsign = 1 << (nk - 1);
            for (int q = 0; q < nsign && r < nrowlp; q++, r++) {
                double *row = A + (size_t)r * (size_t)ntot;
                if (ct == PRIMAL_CT_QUAD) {
                    /* t >= |u_i| for every sign pattern at once is t >= sum|u_i|,
                     * and that is a subset of QUAD by the 1-norm dominating the
                     * 2-norm. */
                    row[mi[0]] += 1.0;
                    for (int i = 1; i < nk; i++)
                        row[mi[i]] += (q & (1 << (i - 1))) ? -1.0 : 1.0;
                } else {
                    /* RQUAD's inner set is (t+u) >= |t-u| + sqrt(2) sum|v_i|: the
                     * two signs of s0 pick which of t/u the left side collapses
                     * onto (2u >= ... or 2t >= ...), so the 2^(nk-1) rows together
                     * ask both. */
                    double s0 = (q & 1) ? -1.0 : 1.0;
                    row[mi[0]] += 1.0 - s0; row[mi[1]] += 1.0 + s0;
                    for (int i = 2; i < nk; i++)
                        row[mi[i]] += (q & (1 << (i - 1))) ? -sqrt(2.0) : sqrt(2.0);
                }
                lc[r] = 0.0; uc[r] = INF;      /* row >= 0 */
            }
        }
    }

    int rayed = 0, oom = 0;
    int *ptr = NULL, *sub = NULL;
    double *val = NULL;
    StdForm *sf = NULL;
    if (dense_to_csc(A, nrowlp, ntot, &ptr, &sub, &val))
        sf = stdform_build(ntot, nrowlp, c, NULL, NULL, NULL, 0,
                           lx, ux, lc, uc, ptr, sub, val);
    else oom = 1;
    free(ptr); free(sub); free(val);
    if (sf) {
        double *dA = stdform_dense_A(sf);
        double *xt = (double *)calloc((size_t)(sf->n > 0 ? sf->n : 1), sizeof(double));
        double *yd = (double *)calloc((size_t)(sf->m > 0 ? sf->m : 1), sizeof(double));
        double *dray = (double *)calloc((size_t)(sf->m > 0 ? sf->m : 1), sizeof(double));
        double *pr = (double *)calloc((size_t)(sf->n > 0 ? sf->n : 1), sizeof(double));
        double *rho = (double *)malloc((size_t)ntot * sizeof(double));
        if (!dA || !xt || !yd || !dray || !pr || !rho) oom = 1;
        else {
            int st = simplex_solve_std(dA, sf->m, sf->n, sf->b, sf->c,
                                       iter_cap(t->max_iter_simplex), xt, yd, dray, pr);
            char cb[96];
            snprintf(cb, sizeof cb, "%s: candidate LP status %d\n", tag, st);
            tlog(t, cb);
            if (mode == 1) {
                if (st == 1) {
                    rayed = 1;               /* the relaxation IS the verdict */
                    /* The candidate dual vector over the constructed LP's rows,
                     * the first nrowmodel of which are the model's own rows. The
                     * caller measures it against the model's cones; the
                     * cone-consequence rows are simply not part of the model and
                     * are dropped here (their multipliers have no model image). */
                    if (dualout) {
                        double *ymin = (double *)calloc((size_t)(sf->ncon > 0 ? sf->ncon : 1), sizeof(double));
                        if (ymin) {
                            stdform_map_y(sf, dray, ymin);
                            for (int r = 0; r < nrowmodel; r++) dualout[r] = ymin[r];
                            free(ymin);
                        }
                    }
                }
            } else if (st == 2) {
                stdform_map_dir(sf, pr, rho);
                if (sdp_ray_measures(t, nvar, nb, ntot, barOff, A, nrowmodel, c, rho)) {
                    rayed = 1;
                    /* The direction measured in the model's own space. For a
                     * bar-free model ntot == numvar and this is a primal ray the
                     * user can read; with bars the compressed block has no image
                     * as `numvar` scalars (the T85 deviation), so the caller
                     * publishes nothing and the vector stays internal. */
                    /* `rayout` holds `numvar` entries: with bars `ntot > numvar` and
                     * the compressed block has no image in that space (T85),
                     * so only the scalar part is copied -- and for a model
                     * with bars `conic_publish_pray` refuses it anyway. */
                    if (rayout && ntot == nvar)
                        for (int j = 0; j < nvar; j++) rayout[j] = rho[j];
                }
            }
        }
        free(dA); free(xt); free(yd); free(dray); free(pr); free(rho);
        stdform_free(sf);
    } else if (!oom) {
        char cb[96];
        snprintf(cb, sizeof cb, "%s: the candidate LP could not be built\n", tag);
        tlog(t, cb);
        oom = 1;
    }
    free(barOff); free(A); free(c); free(lx); free(ux); free(lc); free(uc);
    return oom ? -1 : rayed;
}

/* An answer that touches the SDP_BIGM cap is the answer of a problem this solver
 * invented to have a first iterate at all, not of the model, and nothing about
 * it is a statement on the model. Both routes that cap the bar entries -- the
 * tangent-cut outer approximation and the conic build -- settle such a point
 * here, so that the VERDICT does not depend on which of them answered.
 * `z` is the route's solution vector in the compressed bar space. Returns
 * PRIMAL_RES_OK when no entry is on the cap, which means there is nothing to
 * settle and the route publishes what it has. */
PRIMALrescodee bar_cap_verdict(PRIMALtask_t t, int s, double **symPq,
                                      int nb, const int *barOff, const int *barPq,
                                      const double *z) {
    int capped = 0;
    for (int j = 0; j < nb && !capped; j++)
        for (int p = 0; p < barPq[j] && !capped; p++)
            if (fabs(z[barOff[j] + p]) >= SDP_BIGM * (1.0 - 1e-9)) capped = 1;
    if (!capped) return PRIMAL_RES_OK;

    int rayed = model_lp_witness(t, s, symPq, 0, "bar cap", NULL, NULL);
    t->solsta = PRIMAL_SOL_STA_UNKNOWN;
    if (rayed < 0) return PRIMAL_RES_ERR_ALLOC;
    if (rayed > 0) {
        /* A ray of the model, measured on its own rows: the objective has no
         * finite value here. The direction is not handed out -- it lives partly
         * inside a bar, and PRIMAL_getprimalray has numvar scalars as its object
         * (the same deviation T85 declared for the conic paths). */
        t->prosta = PRIMAL_PRO_STA_DUAL_INFEAS;
        tlog(t, "dual infeasible (unbounded): recession direction measured\n");
        return PRIMAL_RES_ERR_UNBOUNDED;
    }
    /* No direction of the model measures, so nothing is claimed. Note what this
     * also means: a model whose infimum is merely not ATTAINED inside a bar --
     * max -x0 under [[x0,1],[1,x1]] >= 0 needs x1 -> infinity, so its diagonal
     * parks on the cap while no recession direction exists -- is answered "no
     * verdict", not with a value. Declared limitation. */
    tlog(t, "answer sits on the bar cap: not an answer of the model\n");
    return PRIMAL_RES_TRM_MAX_ITER;
}

static PRIMALrescodee optimize_sdp_impl(PRIMALtask_t t, int s);
/* Run the tangent-cut SDP outer-approximation route with conic begin/end
 * callbacks around the implementation. Returns its result code. */
PRIMALrescodee optimize_sdp(PRIMALtask_t t, int s) {
    iter_cb_begin(t);
    cb_fire(t, PRIMAL_CALLBACK_BEGIN_CONIC);
    PRIMALrescodee r = optimize_sdp_impl(t, s);
    cb_fire(t, PRIMAL_CALLBACK_END_CONIC);
    iter_cb_end();
    return r;
}
/* Solve the SDP outer approximation by tangent cuts on lambda_min.
 * Builds the compressed bar space, iterates the LP master with new
 * cuts, and publishes the primal/dual point on convergence. */
static PRIMALrescodee optimize_sdp_impl(PRIMALtask_t t, int s) {
    int nvar = t->numvar, ncon = t->numcon;
    int nb = t->numbarvar;
    PRIMALrescodee rc = PRIMAL_RES_OK;

    if (t->has_qobj || t->has_qcon > 0)
        return PRIMAL_RES_ERR_ARG;   /* documented deviation */

    /* ---------- map of the compressed bar variables (p <= q) ---------- */
    int *barOff = (int *)malloc((size_t)(nb > 0 ? nb : 1) * sizeof(int));
    int *barPq  = (int *)malloc((size_t)(nb > 0 ? nb : 1) * sizeof(int));
    if (!barOff || !barPq) { free(barOff); free(barPq); return PRIMAL_RES_ERR_ALLOC; }
    int ntot = nvar;
    for (int j = 0; j < nb; j++) {
        int d = t->barDim[j];
        barOff[j] = ntot;
        barPq[j] = d * (d + 1) / 2;
        ntot += barPq[j];
    }
    int maxdim = 1;
    for (int j = 0; j < nb; j++) if (t->barDim[j] > maxdim) maxdim = t->barDim[j];

    /* compressed coefficient of a store entry (si,sj):
     * symmetry -> off-diagonal counts twice in <M, X> */
    /* precompute the compressed form for every matrix of the store */
    double **symPq = (double **)malloc((size_t)(t->nsym > 0 ? t->nsym : 1) * sizeof(double *));
    if (!symPq) { free(barOff); free(barPq); return PRIMAL_RES_ERR_ALLOC; }
    int symPqOk = 1;
    for (int m = 0; m < t->nsym && symPqOk; m++) {
        int d = t->sym_dim[m];
        double *M = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
        if (!M) { symPqOk = 0; break; }
        for (int e = 0; e < t->sym_nnz[m]; e++) {
            int si = t->sym_subi[m][e], sj = t->sym_subj[m][e];
            double v = t->sym_val[m][e];
            M[si * d + sj] += v;
            if (si != sj) M[sj * d + si] += v;   /* implicit symmetry */
        }
        int pq = d * (d + 1) / 2;
        symPq[m] = (double *)malloc((size_t)pq * sizeof(double));
        if (!symPq[m]) { free(M); symPqOk = 0; break; }
        for (int p = 0; p < d; p++)
            for (int q = p; q < d; q++)
                symPq[m][bar_pack(d, p, q)] =
                    (p == q) ? M[p * d + q] : 2.0 * M[p * d + q];
        free(M);
    }
    if (!symPqOk) {
        for (int m = 0; m < t->nsym; m++) free(symPq[m]);
        free(symPq); free(barOff); free(barPq);
        return PRIMAL_RES_ERR_ALLOC;
    }

    /* ---------- cuts: seed ----------
     * No seed cut: the initial LP is still bounded by the big-M
     * bounds on the bar entries (SDP_BIGM), and an initial cut of the form
     * <I,X> >= d-1 is NOT valid for the PSD cone (it would exclude
     * legitimate PSD points, e.g. X = J/4 with tr = 0.5 < 1). */
    typedef struct { int bar; int n; int *sub; double *val; double rhs; } CutRow;
    int ncuts = 0, cutcap = nb + 4;
    CutRow *cuts = (CutRow *)calloc((size_t)cutcap, sizeof(CutRow));
    if (!cuts) {
        for (int m = 0; m < t->nsym; m++) free(symPq[m]);
        free(symPq); free(barOff); free(barPq);
        return PRIMAL_RES_ERR_ALLOC;
    }


    {
        double *eval = (double *)malloc((size_t)maxdim * sizeof(double));
        double *evec = (double *)malloc((size_t)maxdim * (size_t)maxdim * sizeof(double));
        double *Xf = (double *)malloc((size_t)maxdim * (size_t)maxdim * sizeof(double));
        double *zsol = (double *)malloc((size_t)ntot * sizeof(double));
        double *yb = (double *)calloc((size_t)(ncon + nb * (SDP_MAXROUND + 1) + 1), sizeof(double));
        double tolv = 1e-9 * (1.0 + (double)maxdim);
        int solved = 0, status = 0;
        double pobj = t->cfix;
        /* Stagnation of the cut loop. A tangent cut is a FIRST-ORDER separator:
         * when the iterate sits on a face where -lambda_min has no descent
         * direction, every new cut is nearly parallel to the last one and the
         * violation stops shrinking. Measured on lyapunov_roa (28 rows, two
         * bars): the FEASIBLE levels finish at round 0 in 0.02 s, and every
         * INFEASIBLE one burns all 200 rounds in ~20 s without ever getting
         * close -- half the bisection steps were spent proving a negative that
         * the cuts cannot reach. So the loop also watches the violation: when
         * it fails to improve for a number of consecutive rounds, the cuts are
         * not converging and spending the remaining budget is arithmetic, not
         * progress. Same verdict as running out of rounds (TRM_MAX_ITER, no
         * solution claimed), two orders of magnitude earlier. */


        if (!eval || !evec || !Xf || !zsol || !yb) { rc = PRIMAL_RES_ERR_ALLOC; }
        else {
            for (int round = 0; round <= SDP_MAXROUND && rc == PRIMAL_RES_OK; round++) {
                {
                    char pb[96];
                    snprintf(pb, sizeof pb, "sdp round %d, cuts %d", round, ncuts);
                    tprog(t, pb);
                    cb_fire(t, PRIMAL_CALLBACK_CONIC);
                }
                int nrow = ncon + ncuts;

                /* ---------- LP: dense rows -> CSC ---------- */
                double *Arow = (double *)calloc((size_t)nrow * (size_t)ntot, sizeof(double));
                double *c = (double *)calloc((size_t)ntot, sizeof(double));
                double *lx = (double *)malloc((size_t)ntot * sizeof(double));
                double *ux = (double *)malloc((size_t)ntot * sizeof(double));
                double *lc = (double *)malloc((size_t)nrow * sizeof(double));
                double *uc = (double *)malloc((size_t)nrow * sizeof(double));
                if (!Arow || !c || !lx || !ux || !lc || !uc) {
                    free(Arow); free(c); free(lx); free(ux); free(lc); free(uc);
                    rc = PRIMAL_RES_ERR_ALLOC; break;
                }
                for (int jj = 0; jj < nvar; jj++) {
                    c[jj] = s * t->c[jj];
                    switch (t->bkx[jj]) {
                        case PRIMAL_BK_FR: lx[jj] = -INF; ux[jj] = INF; break;
                        case PRIMAL_BK_LO: lx[jj] = t->blx[jj]; ux[jj] = INF; break;
                        case PRIMAL_BK_UP: lx[jj] = -INF; ux[jj] = t->bux[jj]; break;
                        case PRIMAL_BK_RA: lx[jj] = t->blx[jj]; ux[jj] = t->bux[jj]; break;
                        default:        lx[jj] = ux[jj] = t->blx[jj]; break;
                    }
                }
                /* documented big-M: bar entries limited to +-1e6 so that
         * the initial relaxation is bounded; the cuts restore it */
        for (int jj = nvar; jj < ntot; jj++) { lx[jj] = -SDP_BIGM; ux[jj] = SDP_BIGM; }
                for (int k = 0; k < t->nbarC; k++) {
                    int b = t->barC_bar[k], m = t->barC_sym[k], d = t->barDim[b];
                    int pq = d * (d + 1) / 2;
                    for (int e = 0; e < pq; e++)
                        c[barOff[b] + e] += s * t->barC_coef[k] * symPq[m][e];
                }
                int r = 0;
                for (int i = 0; i < ncon; i++) {
                    if (t->bkc[i] == PRIMAL_BK_FR) continue;   /* row without content */
                    for (int jj = 0; jj < nvar; jj++) {
                        const Col *col = &t->cols[jj];
                        for (int k = 0; k < col->nz; k++)
                            if (col->sub[k] == i) Arow[r * ntot + jj] += col->val[k];
                    }
                    for (int k = 0; k < t->nbarA; k++) {
                        if (t->barA_con[k] != i) continue;
                        int b = t->barA_bar[k], m = t->barA_sym[k], d = t->barDim[b];
                        int pq = d * (d + 1) / 2;
                        for (int e = 0; e < pq; e++)
                            Arow[r * ntot + barOff[b] + e] +=
                                t->barA_coef[k] * symPq[m][e];
                    }
                    lc[r] = (t->bkc[i] == PRIMAL_BK_UP) ? -INF : t->blc[i];
                    uc[r] = (t->bkc[i] == PRIMAL_BK_LO) ? INF : t->buc[i];
                    if (t->bkc[i] == PRIMAL_BK_FX) { lc[r] = uc[r] = t->blc[i]; }
                    r++;
                }
                /* the model's own rows are the ones written so far; the cuts are
                 * appended after them, and the cut space is not the model. */
                for (int k = 0; k < ncuts; k++) {
                    for (int e = 0; e < cuts[k].n; e++)
                        Arow[r * ntot + cuts[k].sub[e]] += cuts[k].val[e];
                    lc[r] = cuts[k].rhs; uc[r] = INF;
                    r++;
                }
                nrow = r;

                int *ptr = NULL, *sub = NULL;
                double *val = NULL;
                if (!dense_to_csc(Arow, nrow, ntot, &ptr, &sub, &val)) {
                    free(Arow); free(c); free(lx); free(ux); free(lc); free(uc);
                    rc = PRIMAL_RES_ERR_ALLOC; break;
                }
                /* If the answer turns out to sit on the bar cap, the candidate is
                 * NOT asked from these rows: they are the cut space, and its
                 * tangents bind the escape directions. bar_cap_ray rebuilds the
                 * model's own rows from the task. */

                /* ---------- solve LP ---------- */
                StdForm *sf = stdform_build(ntot, nrow, c, NULL, NULL, NULL, 0, lx, ux, lc, uc, ptr, sub, val);
                if (!sf) {
                    free(Arow); free(ptr); free(sub); free(val);
                    free(c); free(lx); free(ux); free(lc); free(uc);
                    rc = PRIMAL_RES_ERR_ARG; break;
                }
                double *xt = (double *)calloc((size_t)(sf->n > 0 ? sf->n : 1), sizeof(double));
                double *ystd = (double *)calloc((size_t)(sf->m > 0 ? sf->m : 1), sizeof(double));
                double *dA = stdform_dense_A(sf);
                if (!xt || !ystd || !dA) {
                    free(xt); free(ystd); free(dA); stdform_free(sf);
                    free(Arow); free(ptr); free(sub); free(val);
                    free(c); free(lx); free(ux); free(lc); free(uc);
                    rc = PRIMAL_RES_ERR_ALLOC; break;
                }
                /* no rays here: this solve is in cut space, whose rows are the
                 * tangents, not the model's — a witness of it is not one of it */
                status = simplex_solve_std(dA, sf->m, sf->n, sf->b, sf->c,
                                           iter_cap(t->max_iter_simplex), xt, ystd, NULL, NULL);
                free(dA);
                stdform_map_x(sf, xt, zsol);
                stdform_map_y(sf, ystd, yb);

                if (status != 0) {
                    /* Neither a certificate nor a point comes out of this
                     * route: no *_CER member (T98), and no x either -- the
                     * buffer would read as an answer of all zeros. The verdict
                     * is carried by prosta, which no longer needs has_sol. */
                    t->solsta = PRIMAL_SOL_STA_UNKNOWN;
                    t->prosta = (status == 1) ? PRIMAL_PRO_STA_PRIM_INFEAS
                                : (status == 2) ? PRIMAL_PRO_STA_DUAL_INFEAS
                                : PRIMAL_PRO_STA_UNKNOWN;
                    for (int jj = 0; jj < nvar; jj++) t->x[jj] = 0.0;
                    tlog(t, status == 1 ? "primal infeasible\n" :
                          status == 2 ? "dual infeasible (unbounded)\n" : "iteration limit\n");
                    free(xt); free(ystd); stdform_free(sf);
                    free(Arow); free(ptr); free(sub); free(val);
                    free(c); free(lx); free(ux); free(lc); free(uc);
                    rc = (status == 1) ? PRIMAL_RES_ERR_INFEASIBLE
                         : (status == 2) ? PRIMAL_RES_ERR_UNBOUNDED
                         : PRIMAL_RES_TRM_MAX_ITER;
                    break;
                }

                /* ---------- PSD violation ---------- */
                int anycut = 0;
                double viol = 0.0;
                for (int j = 0; j < nb; j++) {
                    int d = t->barDim[j];
                    for (int p = 0; p < d; p++)
                        for (int q = 0; q < d; q++)
                            Xf[p * d + q] = zsol[barOff[j] + bar_pack(d, (p < q ? p : q), (p < q ? q : p))];
                    dmat_eig_jacobi(d, Xf, eval, evec);
                    int imin = 0;
                    for (int k = 1; k < d; k++) if (eval[k] < eval[imin]) imin = k;
                    double lam = eval[imin];
                    { double vj = tolv - lam; if (vj > viol) viol = vj; }
                    if (lam < -tolv) {
                        /* tangent cut: <UU', X> >= <UU', X0> - lam */
                        if (ncuts >= cutcap) {
                            int nc = cutcap * 2;
                            CutRow *cn = (CutRow *)realloc(cuts, (size_t)nc * sizeof(CutRow));
                            if (!cn) { rc = PRIMAL_RES_ERR_ALLOC; break; }
                            cuts = cn; cutcap = nc;
                        }
                        CutRow *cw = &cuts[ncuts];
                        cw->bar = j; cw->n = barPq[j];
                        cw->sub = (int *)malloc((size_t)cw->n * sizeof(int));
                        cw->val = (double *)calloc((size_t)cw->n, sizeof(double));
                        if (!cw->sub || !cw->val) { rc = PRIMAL_RES_ERR_ALLOC; break; }
                        for (int e = 0; e < cw->n; e++) cw->sub[e] = barOff[j] + e;
                        double proj0 = 0.0;
                        for (int p = 0; p < d; p++)
                            for (int q = p; q < d; q++) {
                                double u = evec[p * d + imin], v = evec[q * d + imin];
                                double cval = (p == q) ? u * v : 2.0 * u * v;
                                cw->val[bar_pack(d, p, q)] = cval;
                                proj0 += cval * zsol[barOff[j] + bar_pack(d, p, q)];
                            }
                        cw->rhs = proj0 - lam;
                        ncuts++;
                        anycut = 1;
                    }
                }

                /* ---------- does the cut loop still make progress? ----------
                 * viol is the worst (tolv - lambda_min) over the bars -- a margin
                 * to the boundary, so a tangent cut that does not push it down
                 * measurably is not separating the iterate.
                 * Count the rounds without a real improvement and leave early:
                 * the verdict is the same one running out of rounds produces
                 * (TRM_MAX_ITER, no solution claimed), reached in a fraction of
                 * the budget. */
                /* Per-round progress measure: how far the worst bar is from the
                 * cone boundary, and how it moved. The loop itself is NOT
                 * stopped by this -- it runs to SDP_MAXROUND and reports
                 * TRM_MAX_ITER when the cuts cannot separate the iterate.
                 *
                 * viol is tolv - lambda_min, a MARGIN to the boundary, not a
                 * violation: it is about tolv when the block sits just outside,
                 * about tolv again when it is well inside, and it only falls as
                 * lambda_min rises. So "progress" means "this number is going
                 * down", and its absolute value says nothing about how far the
                 * block is from feasible. Do not read it as a residual.
                 *
                 * Why there is no early stop here: a tangent cut on
                 * -lambda_min is not monotone. On maxcut_sdp through this route
                 * the violation goes 1e6 -> 2.2e6 -> 2.56e6 over eight rounds
                 * and then collapses to 5.7 and to 0.28 by round 20, where the
                 * cut route solves the model in 0.06 s. A counter of stalled
                 * rounds shorter than that plateau kills a legitimate
                 * convergence and returns TRM_MAX_ITER on a solvable model
                 * (measured: 8 rounds -> obj=0.0 rc=1007 FAIL, 20 rounds ->
                 * obj=-4.0 rc=0 OK); a longer one does not fix the premise, it
                 * only moves the failure (lyapunov_roa: 1.0 s at 8, 239 s at
                 * 20, 191 s once the comparison is fixed round over round).
                 * Worth ~17% on the single sample that reaches this route, so
                 * it is not worth a stopping rule whose premise is wrong. This
                 * line and GMB_NO_SDP_IPM are what is left of that attempt,
                 * and they are the parts with value: the loop used to be a
                 * black box. */
                if (getenv("GMB_DBG")) fprintf(stderr,
                    "  [cut] round=%d ncuts=%d viol=%.4g\n", round, ncuts, viol);

                /* ---------- the cap is not a constraint of the model ----------
                 * The LP caps every bar entry at +-SDP_BIGM so that the very first
                 * one -- with no cuts yet -- has an answer. A "converged" point
                 * that sits on that cap is not converged: the LP stopped on a
                 * bound the model does not have. */
                PRIMALrescodee caprc = PRIMAL_RES_OK;
                if (status == 0 && !anycut)
                    caprc = bar_cap_verdict(t, s, symPq, nb, barOff, barPq, zsol);
                free(xt); free(ystd); stdform_free(sf);
                free(c); free(lx); free(ux); free(lc); free(uc);
                free(Arow); free(ptr); free(sub); free(val);
                if (caprc != PRIMAL_RES_OK) { rc = caprc; break; }

                if (anycut) continue;

                /* ---------- solution ---------- */
                solved = 1;
                for (int jj = 0; jj < nvar; jj++) t->x[jj] = zsol[jj];
                for (int j = 0; j < nb; j++) {
                    int d = t->barDim[j];
                    for (int p = 0; p < d; p++)
                        for (int q = 0; q < d; q++)
                            t->barx[j][p * d + q] =
                                zsol[barOff[j] + bar_pack(d, (p < q ? p : q), (p < q ? q : p))];
                }
                for (int i = 0; i < ncon; i++) t->y[i] = s * yb[i];
                for (int i = 0; i < ncon; i++) {
                    t->slc[i] = t->y[i] < 0.0 ? t->y[i] : 0.0;
                    t->suc[i] = t->y[i] > 0.0 ? t->y[i] : 0.0;
                }
                for (int jj = 0; jj < nvar; jj++) {
                    double zz = 0.0;
                    for (int i = 0; i < ncon; i++) {
                        const Col *col = &t->cols[jj];
                        for (int k = 0; k < col->nz; k++)
                            if (col->sub[k] == i) zz += col->val[k] * t->y[i];
                    }
                    zz = -(s * t->c[jj] + zz);
                    t->slx[jj] = zz < 0.0 ? zz : 0.0;
                    t->sux[jj] = zz > 0.0 ? zz : 0.0;
                }
                pobj = t->cfix;
                for (int jj = 0; jj < nvar; jj++) pobj += t->c[jj] * t->x[jj];
                for (int k = 0; k < t->nbarC; k++) {
                    int b = t->barC_bar[k], m = t->barC_sym[k], d = t->barDim[b];
                    double tr = 0.0;
                    for (int p = 0; p < d; p++)
                        for (int q = p; q < d; q++)
                            tr += symPq[m][bar_pack(d, p, q)] *
                                  t->barx[b][p * d + q];
                    pobj += t->barC_coef[k] * tr;
                }
                /* approximate bar dual: Z_j = C_j - sum_i y_i A^i.
                 * For the LP relaxation C_j - sum_i y_i A^i =
                 * sum_k lambda_k U_k U_k' (LP dual feasibility over the free
                 * variables) => Z_j is PSD by construction. */
                for (int j = 0; j < nb; j++) {
                    int d = t->barDim[j];
                    double *Z = t->barsj[j];
                    for (int k = 0; k < t->nbarC; k++) {
                        if (t->barC_bar[k] != j) continue;
                        int m = t->barC_sym[k];
                        double cf = t->barC_coef[k];
                        for (int e = 0; e < t->sym_nnz[m]; e++) {
                            int si = t->sym_subi[m][e], sj2 = t->sym_subj[m][e];
                            double v = cf * t->sym_val[m][e];
                            Z[si * d + sj2] += v;
                            if (si != sj2) Z[sj2 * d + si] += v;
                        }
                    }
                    for (int k = 0; k < t->nbarA; k++) {
                        if (t->barA_bar[k] != j) continue;
                        int m = t->barA_sym[k];
                        double cf = t->y[t->barA_con[k]] * t->barA_coef[k];
                        for (int e = 0; e < t->sym_nnz[m]; e++) {
                            int si = t->sym_subi[m][e], sj2 = t->sym_subj[m][e];
                            double v = cf * t->sym_val[m][e];
                            Z[si * d + sj2] += v;
                            if (si != sj2) Z[sj2 * d + si] += v;
                        }
                    }
                }
                t->pobj = pobj;
                t->dobj = pobj;   /* documented deviation: approximate bar dual */
                t->has_sol = 1;
                t->solsta = PRIMAL_SOL_STA_OPTIMAL;
                tlog(t, "optimal solution found\n");
                break;
            }
            if (rc == PRIMAL_RES_OK && !solved) {
                /* The cut loop ran out of rounds: what t->x holds is not a
                 * solution of the model but of an outer approximation that is
                 * still missing the cone, and here it never even reached one --
                 * measured on the 20x20 rank-one face model, which answered
                 * rc=1007 with getxx OK and x=0, pobj=0 against an optimum of
                 * -1.  Same rule as the conic IPM refusal above: no solution is
                 * claimed when there is none (PRIMAL_getsolsta answers UNKNOWN
                 * on its own), and the getters refuse. */
                tlog(t, "iteration limit (tagli PSD)\n");
                rc = PRIMAL_RES_TRM_MAX_ITER;
            }
        }
        free(eval); free(evec); free(Xf); free(zsol); free(yb);
    }

    for (int k = 0; k < ncuts; k++) { free(cuts[k].sub); free(cuts[k].val); }
    free(cuts);
    for (int m = 0; m < t->nsym; m++) free(symPq[m]);
    free(symPq);
    free(barOff); free(barPq);
    return rc;
}

/* =====================================================================
 * MIP path: depth-first branch & bound over LP relaxations (simplex).
 * Branching: most fractional integer variable.  The integrality threshold is
 * PRIMAL_DPAR_MIP_TOL_INTHER and the node cap PRIMAL_IPAR_MIP_MAX_NODES
 * (relaxations solved); hitting the cap returns PRIMAL_RES_TRM_MAX_ITER with
 * the incumbent (if any) stored.  A node is pruned when its relaxation bound
 * reaches the incumbent within the gap tolerance, the larger of
 * PRIMAL_DPAR_MIP_TOL_ABS_GAP and PRIMAL_DPAR_MIP_TOL_REL_GAP*(1+|incumbent|)
 * (the relative one is off at 0 by default, see README).  QP + integers and
 * cones + integers are documented deviations: PRIMAL_RES_ERR_ARG.
 * Duals are not reported for MIP solutions (y=z=0, dobj=pobj), matching
 * the practical use of PRIMAL's MIP solver.
 * ===================================================================== */


/* LP/QP relaxation of the task with bounds (lx,ux)/(lc,uc); min-space
 * objective (sum s*c*x) returned in *pmin (linear part only: the QP
 * objective is added by the caller for the incumbent comparison? no —
 * for QP relaxations pmin includes the quadratic term of the ORIGINAL
 * variables). Status: 0 ok, 1 infeas, 2 unbounded, 3 iter limit. */

/* The LP routing (crash basis + revised simplex, tableau fallback) is
 * defined further below; the MIP relaxation must use the SAME engine as
 * the LP path, otherwise the tableau (which gives a suboptimal optimum
 * on some forms) makes the B&B diverge. */

int mip_relax(PRIMALtask_t t, int s, const double *lx, const double *ux,
                     const double *lc, const double *uc,
                     double *xout, double *pmin) {
    int nvar = t->numvar, ncon = t->numcon;
    double *ci = (double *)malloc((size_t)(nvar > 0 ? nvar : 1) * sizeof(double));
    if (!ci) return 3;
    for (int j = 0; j < nvar; j++) ci[j] = s * t->c[j];

    /* min-form Q (only the objective; QP relaxations use the IPM) */
    double *qv = t->has_qobj ? scaled_qvals(t, s, NULL) : NULL;
    if (t->has_qobj && !qv) { free(ci); return 3; }

    int *ptr = NULL, *sub = NULL;
    double *aval = NULL;
    if (!build_csc(t, &ptr, &sub, &aval)) { free(ci); free(qv); return 3; }

    /* Node bound tightening: the MIP publishes no duals, so tightening the
     * implied bounds is sound. An empty interval closes the node. */
    double *tlx = (double *)malloc((size_t)(nvar > 0 ? nvar : 1) * sizeof(double));
    double *tux = (double *)malloc((size_t)(nvar > 0 ? nvar : 1) * sizeof(double));
    if (!tlx || !tux) { free(tlx); free(tux); free(ci); free(qv); free(ptr); free(sub); free(aval); return 3; }
    memcpy(tlx, lx, (size_t)nvar * sizeof(double));
    memcpy(tux, ux, (size_t)nvar * sizeof(double));
    if (!getenv("GMB_NO_BOUND_TIGHTEN"))
        bound_tighten(t, nvar, ncon, tlx, tux, lc, uc, NULL, NULL, NULL, NULL);
    for (int j = 0; j < nvar; j++)
        if (tlx[j] > tux[j] + 1e-12 * (1.0 + fabs(tlx[j]))) {
            free(tlx); free(tux); free(ci); free(qv); free(ptr); free(sub); free(aval);
            return 1;
        }
    /* Row/column equilibration as in the LP path: the simplex on the unscaled
     * problem can stop at a suboptimal optimum (reproducible bug: a binary
     * knapsack with [0,1] bounds gave -8.5 instead of -9). Copies because
     * scale_equilibrate modifies in place; the solution is descaled via x = D x'. */
    int nnz = ptr[nvar];
    double *lc_s = (double *)malloc((size_t)(ncon > 0 ? ncon : 1) * sizeof(double));
    double *uc_s = (double *)malloc((size_t)(ncon > 0 ? ncon : 1) * sizeof(double));
    double *av_s = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    double *ds   = (double *)malloc((size_t)(nvar > 0 ? nvar : 1) * sizeof(double));
    if (!lc_s || !uc_s || !av_s || !ds) {
        free(lc_s); free(uc_s); free(av_s); free(ds);
        free(tlx); free(tux); free(ci); free(qv); free(ptr); free(sub); free(aval);
        return 3;
    }
    for (int i = 0; i < ncon; i++) { lc_s[i] = lc[i]; uc_s[i] = uc[i]; }
    for (int q = 0; q < nnz; q++) av_s[q] = aval[q];
    if (t->scaling && !t->has_qobj) {
        double *rs = (double *)malloc((size_t)(ncon > 0 ? ncon : 1) * sizeof(double));
        if (!rs) { free(lc_s); free(uc_s); free(av_s); free(ds);
                   free(tlx); free(tux); free(ci); free(qv); free(ptr); free(sub); free(aval); return 3; }
        scale_equilibrate(nvar, ncon, ptr, sub, av_s, lc_s, uc_s, tlx, tux, ci, NULL, rs, ds);
        free(rs);
    } else {
        for (int j = 0; j < nvar; j++) ds[j] = 1.0;
    }

    StdForm *sf = stdform_build(nvar, ncon, ci, t->qt_i, t->qt_j, qv,
                                t->has_qobj ? t->qt_n : 0, tlx, tux, lc_s, uc_s, ptr, sub, av_s);
    free(lc_s); free(uc_s); free(av_s);
    free(tlx); free(tux);
    free(ptr); free(sub); free(aval); free(qv);
    if (!sf) { free(ci); free(ds); return 3; }

    double *xt   = (double *)calloc((size_t)(sf->n > 0 ? sf->n : 1), sizeof(double));
    double *ystd = (double *)calloc((size_t)(sf->m > 0 ? sf->m : 1), sizeof(double));
    double *zst  = (double *)calloc((size_t)(sf->n > 0 ? sf->n : 1), sizeof(double));
    if (!xt || !ystd || !zst) {
        free(xt); free(ystd); free(zst); stdform_free(sf); free(ci); return 3;
    }

    int status;
    if (t->has_qobj) {
        double *dA = stdform_dense_A(sf), *dQ = stdform_dense_Q(sf);
        if (!dA || !dQ) { free(dA); free(dQ); free(xt); free(ystd); free(zst); stdform_free(sf); free(ci); return 3; }
        status = ipm_solve_std(dA, dQ, sf->m, sf->n, sf->b, sf->c,
                               t->tol_qo_gap, t->tol_qo_pfeas, t->tol_qo_dfeas, iter_cap(t->max_iter_intpnt),
                               xt, ystd, zst, NULL, NULL);
        free(dA); free(dQ);
    } else {
        /* Same engine as the LP path (method 0): crash basis + revised, with
         * tableau fallback. The tableau alone can stop at a suboptimal
         * optimum (see the forward-declaration comment). */
        status = solve_std_routed(sf->Aptr, sf->Arow, sf->Aval, NULL, NULL, NULL,
                                  sf->m, sf->n, sf->b, sf->c, t, xt, ystd, zst,
                                  NULL, NULL, STD_METHOD_MIP_SLACK, NULL, NULL);
    }
    if (status == 0 || status == 2) {
        /* On an unbounded relaxation the simplex still fills its current
         * feasible basic solution, so the MIP can round it (status 2 means the
         * LP is feasible and has a recession direction; the point is feasible). */
        stdform_map_x(sf, xt, xout);
        for (int j = 0; j < nvar; j++) xout[j] *= ds[j];   /* descale the columns */
        double p = 0.0;
        for (int j = 0; j < nvar; j++) p += (s * t->c[j]) * xout[j];
        if (t->has_qobj) {
            double qq = task_xQx(t, xout);
            p += 0.5 * s * qq;   /* min-form quadratic term (s on 1/2 x'Qx) */
        }
        *pmin = (status == 2) ? -INF : p;
    }
    free(xt); free(ystd); free(zst); stdform_free(sf); free(ci); free(ds);
    return status;
}

