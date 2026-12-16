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
/* primal_quad.c - opt_prepare, bar_copy, quad_encode_task, optimize_quad.
 * Verbatim split of primal.c: no logic change. Shares primal_priv.h.
 */
#include "primal_priv.h"

/* Clears the previous solve's point, statuses and objective before a new run;
 * also (re)allocates the solution vectors the engines write into. */
PRIMALrescodee opt_prepare(PRIMALtask_t t) {
    int nvar = t->numvar, ncon = t->numcon;
    t->has_sol = 0;
    t->solsta = PRIMAL_SOL_STA_UNKNOWN;
    t->prosta = PRIMAL_PRO_STA_UNKNOWN;
    t->pobj = 0.0;
    t->dobj = 0.0;
    free(t->x); free(t->y); free(t->slc); free(t->suc); free(t->slx); free(t->sux);
    free(t->soc_dual); t->soc_dual = NULL; t->nsoc_dual = 0;
    free(t->snx); free(t->xc);
    free(t->pray); free(t->dray);
    t->has_pray = 0; t->has_dray = 0;
    t->has_xc = 0;
    t->x   = (double *)calloc((size_t)(nvar > 0 ? nvar : 1), sizeof(double));
    t->y   = (double *)calloc((size_t)(ncon > 0 ? ncon : 1), sizeof(double));
    t->slc = (double *)calloc((size_t)(ncon > 0 ? ncon : 1), sizeof(double));
    t->suc = (double *)calloc((size_t)(ncon > 0 ? ncon : 1), sizeof(double));
    t->slx = (double *)calloc((size_t)(nvar > 0 ? nvar : 1), sizeof(double));
    t->sux = (double *)calloc((size_t)(nvar > 0 ? nvar : 1), sizeof(double));
    t->snx = (double *)calloc((size_t)(nvar > 0 ? nvar : 1), sizeof(double));
    t->xc  = (double *)calloc((size_t)(ncon > 0 ? ncon : 1), sizeof(double));
    t->pray = (double *)calloc((size_t)(nvar > 0 ? nvar : 1), sizeof(double));
    t->dray = (double *)calloc((size_t)(ncon > 0 ? ncon : 1), sizeof(double));
    if (!t->x || !t->y || !t->slc || !t->suc || !t->slx || !t->sux ||
        !t->snx || !t->xc || !t->pray || !t->dray)
        return PRIMAL_RES_ERR_ALLOC;
    return ensure_size(t);
}

/* Copy the bar store of src into dst: the matrix registry, the bar variables
 * and every bar A / bar C term.  Public getters only, and the symmat ids are
 * the ones dst hands back rather than the ones src used, so dst's registry may
 * be ordered differently.  Both term stores are append-only, so one call per
 * term is the same list the caller built. */
PRIMALrescodee bar_copy(PRIMALtask_t src, PRIMALtask_t dst) {
    int nsym = 0, nb = 0, nba = 0, NBC = 0;
    PRIMALrescodee rc;
    PRIMAL_getnumsymmat(src, &nsym);
    PRIMAL_getnumbarvar(src, &nb);
    if (nb == 0) return PRIMAL_RES_OK;

    int *symmap = (int *)malloc((size_t)(nsym > 0 ? nsym : 1) * sizeof(int));
    int *dims = (int *)malloc((size_t)nb * sizeof(int));
    if (!symmap || !dims) { free(symmap); free(dims); return PRIMAL_RES_ERR_ALLOC; }
    for (int m = 0; m < nsym; m++) {
        int d = 0, nz = 0, nid = -1;
        rc = PRIMAL_getsymmatinfo(src, m, &d, &nz);
        if (rc != PRIMAL_RES_OK) { free(symmap); free(dims); return rc; }
        int *si = (int *)malloc((size_t)(nz > 0 ? nz : 1) * sizeof(int));
        int *sj = (int *)malloc((size_t)(nz > 0 ? nz : 1) * sizeof(int));
        double *sv = (double *)malloc((size_t)(nz > 0 ? nz : 1) * sizeof(double));
        if (!si || !sj || !sv) {
            free(si); free(sj); free(sv); free(symmap); free(dims);
            return PRIMAL_RES_ERR_ALLOC;
        }
        for (int e = 0; e < nz; e++) {
            int ii = 0, jj = 0; double vv = 0.0;
            PRIMAL_getsymmatentry(src, m, e, &ii, &jj, &vv);
            si[e] = ii; sj[e] = jj; sv[e] = vv;
        }
        rc = PRIMAL_appendsparsesymmat(dst, d, nz, si, sj, sv, &nid);
        free(si); free(sj); free(sv);
        if (rc != PRIMAL_RES_OK) { free(symmap); free(dims); return rc; }
        symmap[m] = nid;
    }
    for (int j = 0; j < nb; j++) PRIMAL_getbarsize(src, j, &dims[j]);
    rc = PRIMAL_appendbarvars(dst, nb, dims);
    free(dims);
    if (rc != PRIMAL_RES_OK) { free(symmap); return rc; }

    PRIMAL_getnumbaraterm(src, &nba);
    for (int k = 0; k < nba; k++) {
        int i = 0, j = 0, m = 0; double cf = 0.0;
        PRIMAL_getbaraitem(src, k, &i, &j, &m, &cf);
        if (i < 0 || i >= dst->numcon || j < 0 || j >= dst->numbarvar) continue;
        rc = PRIMAL_putbaraij(dst, i, j, 1, &symmap[m], &cf);
        if (rc != PRIMAL_RES_OK) { free(symmap); return rc; }
    }
    PRIMAL_getnumbarcterm(src, &NBC);
    for (int k = 0; k < NBC; k++) {
        int j = 0, m = 0; double cf = 0.0;
        PRIMAL_getbarcitem(src, k, &j, &m, &cf);
        if (j < 0 || j >= dst->numbarvar) continue;
        rc = PRIMAL_putbarcj(dst, j, 1, &symmap[m], &cf);
        if (rc != PRIMAL_RES_OK) { free(symmap); return rc; }
    }
    free(symmap);
    return PRIMAL_RES_OK;
}

/* =====================================================================
 * Quadratic encoding: QCQP -> conic shadow task.
 * Every row with Q_i != 0 (and the objective Q when cones are present)
 * is rewritten with an exact RQUAD encoding via eigen-decomposition:
 *   Q = sum_r lam_r v_r v_r'  =>  1/2 x'Qx = 1/2 sum_r z_r^2,
 *   z_r = sqrt(lam_r) v_r'x   (aux equality row, lam_r > 0)
 * cone RQUAD(u, one, z_1..z_R) => u >= 1/2 sum z_r^2 = 1/2 x'Qx.
 * - UP row  (a'x <= uc): add +u to the row and u >= 1/2 x'Qx with Q PSD
 * - LO row  (a'x >= lc): add -u to the row and u >= 1/2 x'(-Q)x with -Q PSD
 * - objective Q (conic path): obj 1/2 x'Qx becomes +w in the objective with
 *   w >= 1/2 x'Qx (Q PSD; NSD => maximize ... not supported, deviation).
 * The shadow task is solved by optimize_conic and the solution (x and the
 * row duals of the ORIGINAL rows) is copied back.
 * Domain: the cone represents the convex side only, so an entity with an
 * eigenvalue on the wrong side beyond 1e-9*max(1,max|lam|) makes the whole
 * model come back PRIMAL_RES_ERR_ARG: the alternative is answering, with
 * PRIMAL_RES_OK, on a model whose feasible set (or objective) is not the one
 * the user wrote.  Eigenvalues below that threshold stay rank deficiency.
 * ===================================================================== */
static int quad_budget_expired(const SocpBudget *budget)
{
    return budget && budget->deadline >= 0.0 && (double)clock() >= budget->deadline;
}

static PRIMALrescodee quad_encode_task(PRIMALtask_t t, PRIMALtask_t *shadow_out,
                                      const SocpBudget *budget) {
    int nvar = t->numvar, ncon = t->numcon;
    PRIMALrescodee rc;

    /* count aux: eigenrows per quadratic row + objective */
    int nquad_row = 0;
    /* A quadratic objective is encoded (rather than dropped) whenever the task
     * also has cones or bar variables: those are the shapes the LP/QP route
     * cannot take, so the RQUAD epigraph is the only faithful representation. */
    int nquad_obj = t->has_qobj ? 1 : 0;
    for (int i = 0; i < ncon; i++) {
        if (!t->qcon || !t->qcon[i]) continue;
        int nz = 0;
        for (int e = 0; e < nvar * nvar && !nz; e++) if (t->qcon[i][e] != 0.0) nz = 1;
        if (nz) nquad_row++;
    }
    if (nquad_row == 0 && nquad_obj == 0) return PRIMAL_RES_ERR_ARG;

    /* which rows keep their identity: ALL original rows are kept;
     * quadratic rows get u added to their linear part and become
     * linear-only; each contributes 1 new aux var u + R z-vars +
     * (R equalities z_r = sqrt(lam) v_r'x). We need one "one" var
     * shared by all cones (fixed 1). */
    /* total aux computation requires eigenvalues first; do rows one by one
     * into a fresh task assembled incrementally via putarow on extended rows
     * is complex; simpler: build a full shadow matrix description here. */

    /* ---- pass 1: eigen-decompose each quadratic row and the objective ---- */
    int maxdim = nvar > 0 ? nvar : 1;
    double *eval = (double *)malloc((size_t)maxdim * sizeof(double));
    double *evec = (double *)malloc((size_t)maxdim * (size_t)maxdim * sizeof(double));
    double *Q = (double *)malloc((size_t)maxdim * (size_t)maxdim * sizeof(double));
    if (!eval || !evec || !Q) { free(eval); free(evec); free(Q); return PRIMAL_RES_ERR_ALLOC; }

    /* structure of the shadow problem (built in one pass below):
     * vars: [0..nvar) original | aux block
     * aux layout per quadratic entity: u (1) + z_1..z_R (R) ... then a
     * shared "one" variable at the very end.
     * rows: original ncon rows (with linear part extended) + aux equalities
     *       z_r - sqrt(lam) v_r'x = 0
     * cones: one RQUAD per entity over (u, one, z_1..z_R). */

    /* first pass: copy Q, eig, count usable eigenvalues
     * objective: MIN needs Q PSD (lam>0, +u in obj); MAX needs Q NSD
     * (uses -Q, lam<0 of Q, -u in obj). Rows: UP -> PSD, LO -> NSD. */
    int *R = (int *)calloc((size_t)(ncon + 1), sizeof(int));   /* per row + obj */
    int nent = 0;
    int obj_need = (t->sense == PRIMAL_OPTIMIZE_MAXIMIZE) ? -1 : 1;
    int bad_curv = 0;
    int bad_i = -1;
    double bad_lam = 0.0;
    for (int i = 0; i <= ncon; i++) {   /* i == ncon => objective */
        const double *Qi = (i == ncon) ? (t->has_qobj ? ensure_dense_qobj(t) : NULL)
                                       : (t->qcon ? t->qcon[i] : NULL);
        if (!Qi) continue;
        int nz = 0;
        for (int e = 0; e < nvar * nvar && !nz; e++) if (Qi[e] != 0.0) nz = 1;
        if (!nz) continue;
        memcpy(Q, Qi, (size_t)nvar * (size_t)nvar * sizeof(double));
        if (quad_budget_expired(budget)) {
            free(R); free(eval); free(evec); free(Q);
            return PRIMAL_RES_TRM_MAX_ITER;
        }
        dmat_eig_jacobi(nvar, Q, eval, evec);
        int need = (i == ncon) ? obj_need
                               : ((t->bkc[i] == PRIMAL_BK_UP) ? 1 : -1);
        /* Curvature on the wrong side of the required sign is not a rounding
         * artefact: the RQUAD cone can only represent the convex part, so
         * encoding this entity would answer on a model with a bigger feasible
         * set (or a flat objective) and still report PRIMAL_RES_OK.  The
         * threshold is relative to the entity's own spectrum so a numerically
         * flat direction stays rank deficiency, not a refusal. */
        double lmax = 0.0;
        for (int r = 0; r < nvar; r++) if (fabs(eval[r]) > lmax) lmax = fabs(eval[r]);
        double bad_thr = t->semi_tol_approx * (lmax > 1.0 ? lmax : 1.0);
        int cnt = 0;
        for (int r = 0; r < nvar; r++) {
            if (need == 1 && eval[r] > 1e-10) cnt++;
            if (need == -1 && eval[r] < -1e-10) cnt++;
            if (need == 1 && eval[r] < -bad_thr && !bad_curv) { bad_curv = 1; bad_i = i; bad_lam = eval[r]; }
            if (need == -1 && eval[r] > bad_thr && !bad_curv) { bad_curv = 1; bad_i = i; bad_lam = eval[r]; }
        }
        if (cnt == 0) {   /* Q PSD/NSD with tiny eigenvalues: rank 0, nothing to do */
            continue;
        }
        R[i] = cnt;
        nent++;
    }
    if (bad_curv || nent == 0) {
        if (bad_curv && getenv("GMB_DBG")) {
            if (bad_i == ncon) fprintf(stderr,
                "  [route] model refused: the quadratic objective has eigenvalue %.3g on the wrong side (domain not convex)\n", bad_lam);
            else fprintf(stderr,
                "  [route] model refused: quadratic row %d has eigenvalue %.3g on the wrong side (domain not convex)\n", bad_i, bad_lam);
        }
        free(R); free(eval); free(evec); free(Q);
        /* bad_curv: the model is not convex on the side the encoding needs.
         * nent == 0: every quadratic part is ~0. */
        return PRIMAL_RES_ERR_ARG;
    }

    /* ---- build shadow task ---- */
    PRIMALenv_t env2 = NULL;
    PRIMALtask_t sh = NULL;
    /* env reuse: create a private env (cheap struct) */
    rc = PRIMAL_makeenv(&env2, NULL);
    if (rc != PRIMAL_RES_OK) { free(R); free(eval); free(evec); free(Q); return rc; }
    /* layout: nvar originals + per-entity [u + R z] + one "one" var */
    int naux = 0;
    for (int i = 0; i <= ncon; i++) naux += R[i] > 0 ? 1 + R[i] : 0;
    int ntot_var = nvar + naux + 1;
    int nrow_eq = 0;
    for (int i = 0; i <= ncon; i++) nrow_eq += R[i];
    rc = PRIMAL_maketask(env2, 0, 0, &sh);
    if (rc != PRIMAL_RES_OK) {
        PRIMAL_deleteenv(&env2); free(R); free(eval); free(evec); free(Q); return rc;
    }
    PRIMAL_appendvars(sh, ntot_var);
    PRIMAL_appendcons(sh, ncon + nrow_eq);
    PRIMAL_putobjsense(sh, t->sense);
    PRIMAL_putcfix(sh, t->cfix);
    for (int j = 0; j < nvar; j++) {
        PRIMAL_putvarbound(sh, j, t->bkx[j], t->blx[j], t->bux[j]);
        PRIMAL_putcj(sh, j, t->c[j]);
    }
    /* "one" variable: last */
    int one = ntot_var - 1;
    PRIMAL_putvarbound(sh, one, PRIMAL_BK_FX, 1.0, 1.0);

    int auxv = nvar;      /* cursor over aux vars */
    int row2 = ncon;      /* cursor over new equality rows */
    for (int i = 0; i <= ncon; i++) {
        if (R[i] <= 0) continue;
        if (quad_budget_expired(budget)) { rc = PRIMAL_RES_TRM_MAX_ITER; goto sh_fail; }
        const double *Qi = (i == ncon) ? ensure_dense_qobj(t) : t->qcon[i];
        memcpy(Q, Qi, (size_t)nvar * (size_t)nvar * sizeof(double));
        dmat_eig_jacobi(nvar, Q, eval, evec);
        int isobj = (i == ncon);
        /* objective: MIN -> Q PSD side (+u in obj); MAX -> Q NSD side
         * (uses -Q: u >= 1/2 x'(-Q)x, obj -= u). Rows: UP -> PSD, LO -> NSD. */
        int psd_side = isobj ? (t->sense != PRIMAL_OPTIMIZE_MAXIMIZE)
                             : (t->bkc[i] == PRIMAL_BK_UP);
        int u = auxv; auxv++;
        PRIMAL_putvarbound(sh, u, PRIMAL_BK_LO, 0.0, INFINITY);
        int zbase = auxv;
        auxv += R[i];
        for (int r = 0, done = 0; r < nvar && done < R[i]; r++) {
            int keep = psd_side ? (eval[r] > 1e-10) : (eval[r] < -1e-10);
            if (!keep) continue;
            double sq = sqrt(psd_side ? eval[r] : -eval[r]);
            /* equality: z - sqrt(lam) * v_r'x = 0 on row row2 */
            int z = zbase + done;
            PRIMAL_putvarbound(sh, z, PRIMAL_BK_FR, -INFINITY, INFINITY);
            /* dmat_eig_jacobi returns eigenvector k in COLUMN k of a
             * row-major buffer: component j of eigenvector r is
             * evec[j*nvar+r]. Read by row, every lambda paired with the wrong
             * direction and the quadratic row with the cross term was answered
             * for another quadratic form. */
            int nzc = 0;
            for (int j = 0; j < nvar; j++) if (fabs(evec[j * nvar + r]) > 1e-14) nzc++;
            if (nzc == 0) nzc = 1;
            int *sub = (int *)malloc((size_t)(nzc + 1) * sizeof(int));
            double *val = (double *)malloc((size_t)(nzc + 1) * sizeof(double));
            if (!sub || !val) { free(sub); free(val); rc = PRIMAL_RES_ERR_ALLOC; goto sh_fail; }
            int w = 0;
            for (int j = 0; j < nvar; j++) {
                if (fabs(evec[j * nvar + r]) > 1e-14) {
                    sub[w] = j; val[w] = -sq * evec[j * nvar + r]; w++;
                }
            }
            sub[w] = z; val[w] = 1.0; w++;
            PRIMAL_putarow(sh, row2, w, sub, val);
            PRIMAL_putconbound(sh, row2, PRIMAL_BK_FX, 0.0, 0.0);
            free(sub); free(val);
            row2++; done++;
        }
        /* cone RQUAD(u, one, z_1..z_R): u >= 1/2 sum z^2 => sgn * 1/2 x'Qx */
        {
            int cm[256];
            int nmem = 2 + R[i];
            if (nmem > 256) { rc = PRIMAL_RES_ERR_ARG; goto sh_fail; }
            cm[0] = u; cm[1] = one;
            for (int r = 0; R[i] > 0 && r < R[i]; r++) cm[2 + r] = zbase + r;
            PRIMAL_appendcone(sh, PRIMAL_CT_RQUAD, 0.0, nmem, cm);
        }
        /* objective handling: 1/2 x'Qx term via u:
         * MIN + Q PSD:  obj += u;   MAX + Q NSD: obj -= u
         * (u >= 1/2 x'Qx in the first case, u >= 1/2 x'(-Q)x in the second,
         *  so the objective bounds the quadratic term from the correct side) */
        if (isobj) {
            double co = psd_side ? +1.0 : -1.0;
            PRIMAL_putcj(sh, u, co);
        }
    }

    /* ---- row fixup: original rows (linear part + quadratic sgn*u term) ---- */
    {
        /* map entity -> u var: rebuilt by scanning the same order */
        int auxv2 = nvar;
        int *uof = (int *)malloc((size_t)(ncon + 1) * sizeof(int));
        int *R2 = (int *)calloc((size_t)(ncon + 1), sizeof(int));
        if (!uof || !R2) { free(uof); free(R2); rc = PRIMAL_RES_ERR_ALLOC; goto sh_fail; }
        for (int i = 0; i <= ncon; i++) R2[i] = R[i];
        for (int i = 0; i <= ncon; i++) {
            if (R2[i] <= 0) { uof[i] = -1; continue; }
            uof[i] = auxv2;
            auxv2 += 1 + R2[i];
        }
        for (int i = 0; i < ncon; i++) {
            if (quad_budget_expired(budget)) {
                free(uof); free(R2); rc = PRIMAL_RES_TRM_MAX_ITER; goto sh_fail;
            }
            /* re-put original row i with the u term added */
            int nu = uof[i];
            int nzmax = 1;
            for (int j = 0; j < nvar; j++) nzmax += t->cols[j].nz + 1;
            int *sub = (int *)malloc((size_t)nzmax * sizeof(int));
            double *val = (double *)malloc((size_t)nzmax * sizeof(double));
            if (!sub || !val) { free(sub); free(val); free(uof); free(R2); rc = PRIMAL_RES_ERR_ALLOC; goto sh_fail; }
            int w = 0;
            for (int j = 0; j < nvar; j++) {
                const Col *c = &t->cols[j];
                for (int k = 0; k < c->nz; k++)
                    if (c->sub[k] == i) { sub[w] = j; val[w] = c->val[k]; w++; }
            }
            if (nu >= 0) {
                double sgn = (t->bkc[i] == PRIMAL_BK_UP) ? +1.0 : -1.0;
                sub[w] = nu; val[w] = sgn; w++;
            }
            PRIMAL_putarow(sh, i, w, sub, val);
            PRIMAL_putconbound(sh, i, t->bkc[i], t->blc[i], t->buc[i]);
            free(sub); free(val);
        }
        free(uof); free(R2);
    }

    /* carry the model's other structures over: the PSD blocks (rows and bar
     * variables, both of which exist in sh by now) and the user cones */
    rc = bar_copy(t, sh);
    if (rc != PRIMAL_RES_OK) goto sh_fail;
    for (int k = 0; k < t->numcones; k++)
        PRIMAL_appendcone(sh, (PRIMALconetypee)t->cone_type[k], t->cone_param[k],
                       t->cone_nmem[k], t->cone_mem[k]);

    free(R); free(eval); free(evec); free(Q);
    *shadow_out = sh;
    return PRIMAL_RES_OK;
sh_fail:
    free(R); free(eval); free(evec); free(Q);
    if (sh) PRIMAL_deletetask(&sh);
    PRIMAL_deleteenv(&env2);
    return rc;
}

/* solve t through the quadratic encoding; maps the shadow solution back */
PRIMALrescodee optimize_quad_budget(PRIMALtask_t t, int s, SocpBudget *budget) {
    PRIMALtask_t sh = NULL;
    PRIMALrescodee rc = quad_encode_task(t, &sh, budget);
    if (rc != PRIMAL_RES_OK) return rc;
    PRIMALenv_t shenv = sh->env;
    /* copy progress callback + params */
    sh->progcb = t->progcb; sh->proghandle = t->proghandle;
    memcpy(sh->infoname, t->infoname, sizeof sh->infoname);
    param_copy(sh, t);
    if (t->has_qobj && t->numcones == 0 && t->numbarvar == 0) {   /* pure QP: its QO triple governs (T173) */
        sh->tol_co_pfeas = t->tol_qo_pfeas;
        sh->tol_co_dfeas = t->tol_qo_dfeas;
        sh->tol_co_gap   = t->tol_qo_gap;
    }
    sh->logcb = t->logcb; sh->loghandle = t->loghandle;

    PRIMALrescodee rcp = opt_prepare(sh);
    if (rcp != PRIMAL_RES_OK) {
        PRIMAL_deletetask(&sh);
        PRIMAL_deleteenv(&shenv);
        return rcp;
    }
    PRIMALrescodee rcs;
    int nexpp = 0;
    for (int k = 0; k < sh->numcones; k++)
        if (sh->cone_type[k] != PRIMAL_CT_QUAD && sh->cone_type[k] != PRIMAL_CT_RQUAD)
            nexpp = 1;
    if (sh->numbarvar > 0 || (nexpp && !getenv("GMB_NO_EXP_IPM"))) {
        /* The encoded shadow has no quadratic part left, which is the shape the
         * unified conic IPM solves natively; the extended-variable route is its
         * outer-approximation fallback.  This is the same ladder PRIMAL_optimize
         * runs on the model itself: bars AND exp/power cones are native blocks
         * there, and the encoder copies the user's cones into the shadow — so a
         * bar-free shadow holding a PPOW block is still a model the native route
         * exists for.  Asking it of the cuts alone was one decision written
         * twice, with two policies. */
        rcs = optimize_sdp_ipm(sh, s);
        if (rcs != PRIMAL_RES_OK && rcs != PRIMAL_RES_ERR_INFEASIBLE &&
            rcs != PRIMAL_RES_ERR_UNBOUNDED) rcs = optimize_conic_budget(sh, s, budget);
    } else {
        rcs = optimize_conic_budget(sh, s, budget);
    }
    /* map solution back: x, and y of the ORIGINAL rows only (aux equalities
     * and cones are an internal encoding) */
    if (rcs == PRIMAL_RES_OK && sh->has_sol) {
        int nvar = t->numvar;
        memcpy(t->x, sh->x, (size_t)t->numvar * sizeof(double));
        memcpy(t->y, sh->y, (size_t)t->numcon * sizeof(double));
        /* The row duals in the LP/QP convention (same split as the dense
         * route): y >= 0 on an upper side, y <= 0 on a lower side.  The conic
         * route leaves slc/suc unset, so getdviolcon read |y| as a violation. */
        for (int i = 0; i < t->numcon; i++) {
            double yy = t->y[i];
            t->slc[i] = yy < 0.0 ? yy : 0.0;
            t->suc[i] = yy > 0.0 ? yy : 0.0;
        }
        for (int j = 0; j < t->numbarvar; j++) {
            int d = t->barDim[j];
            memcpy(t->barx[j], sh->barx[j], (size_t)d * (size_t)d * sizeof(double));
            memcpy(t->barsj[j], sh->barsj[j], (size_t)d * (size_t)d * sizeof(double));
        }
        /* z (var duals) from KKT on the ORIGINAL quadratic problem:
         * c + Qx + A'y + z = 0 with Q = sum of row quadratics? No: z is the
         * var-bound multiplier; recompute z = -(c + A'y) for the linear
         * part; the quadratic row terms contribute to ROW duals only. */
        double *qxv = NULL;
        if (t->has_qobj && t->qt_n > 0) {
            qxv = (double *)calloc((size_t)(nvar > 0 ? nvar : 1), sizeof(double));
            if (qxv) task_Qx(t, t->x, qxv);
        }
        for (int j = 0; j < nvar; j++) {
            double av = 0.0;
            const Col *c = &t->cols[j];
            for (int k = 0; k < c->nz; k++) av += c->val[k] * t->y[c->sub[k]];
            double zz = -(s * t->c[j] + s * (qxv ? qxv[j] : 0.0) + av);
            t->slx[j] = zz < 0.0 ? zz : 0.0;
            t->sux[j] = zz > 0.0 ? zz : 0.0;
        }
        free(qxv);
        /* pobj: original objective (linear + 1/2 x'Qx + the bar terms, which
         * the encoding carries in the shadow and would otherwise vanish here) */
        double po = t->cfix;
        for (int j = 0; j < nvar; j++) po += t->c[j] * t->x[j];
        if (t->has_qobj) po += 0.5 * task_xQx(t, t->x);
        for (int k = 0; k < t->nbarC; k++) {
            int b = t->barC_bar[k], m = t->barC_sym[k], d = t->barDim[b]; double tr = 0.0;
            for (int e = 0; e < t->sym_nnz[m]; e++) {
                int p = t->sym_subi[m][e], q = t->sym_subj[m][e];
                double av = t->sym_val[m][e];
                tr += av * t->barx[b][p * d + q];
                if (p != q) tr += av * t->barx[b][q * d + p];
            }
            po += t->barC_coef[k] * tr;
        }
        t->pobj = po;
        t->dobj = po;   /* deviation: no meaningful dobj for the QCQP path */
        t->has_sol = 1;
        t->solsta = sh->solsta;
    } else if (sh->has_sol) {
        t->has_sol = 1;
        t->solsta = sh->solsta;
    }
    PRIMAL_deletetask(&sh);
    PRIMAL_deleteenv(&shenv);
    return rcs;
}

PRIMALrescodee optimize_quad(PRIMALtask_t t, int s) {
    return optimize_quad_budget(t,s,NULL);
}

/* =====================================================================
 * Basis solve (PRIMAL_solvebasis): evaluates the basis given by skx/skc.
 * SK_LOW/SK_UPR variables are fixed at their bounds; rows with skc BAS have
 * a nonbasic slack... PRIMAL convention: skc[i]=BAS means the slack of row i
 * is basic (row NOT active); skc[i]=LOW/UPR = row active at the bound
 * (constraint satisfied with equality). skx[j]=BAS = basic variable. It solves
 * the system: A_B x_B = b - A_N x_N with A_B = active rows x basic variables;
 * then duals: y = (A_B')^{-1} c_B on the active constraints, z = c - A'y on
 * the variables; optimality check (z>=0 at lower, z<=0 at upper for min). If
 * not optimal: solve from scratch with PRIMAL_optimize.
 * ===================================================================== */
/* Builds a basis of the standard form (`sf->m` column indices) from the basis
 * in general form given by skx (variables) and skc (constraints): every basic
 * variable enters with its std columns (`vars[j].col/tau`), every basic
 * constraint with its slack (`SFCK_SLACK` of row r). EQ rows have no slack and
 * VARUB are not constraints: they are skipped. Returns 1 if it obtains exactly
 * sf->m distinct columns, 0 otherwise (the caller falls back on optimize).
 * Foundation of the warm-start of PRIMAL_solvebasis. */
static int stdform_basis_from_keys(const StdForm *sf, const int *skx, const int *skc,
                                   int nvar, int ncon, int *basis)
{
    int m = sf->m, n = sf->n, nb = 0;
    char *taken = (char *)calloc((size_t)(n > 0 ? n : 1), 1);
    if (!taken) return 0;
    for (int j = 0; j < nvar && nb < m; j++) {
        if (skx[j] != PRIMAL_SK_BAS) continue;
        const SfrVar *v = &sf->vars[j];
        if (v->fixed) continue;
        for (int t = 0; t < v->ncols && nb < m; t++) {
            int c = v->col[t];
            if (c >= 0 && c < n && !taken[c]) { basis[nb++] = c; taken[c] = 1; }
        }
    }
    for (int i = 0; i < ncon && nb < m; i++) {
        if (skc[i] != PRIMAL_SK_BAS) continue;
        for (int r = 0; r < m; r++) {
            if (sf->rows[r].kind == SFRK_EQ || sf->rows[r].kind == SFRK_VARUB) continue;
            if (sf->rows[r].orig != i) continue;
            for (int k = 0; k < n; k++)
                if (sf->cols[k].kind == SFCK_SLACK && sf->cols[k].idx == r && !taken[k]) {
                    basis[nb++] = k; taken[k] = 1; break;
                }
            break;
        }
    }
    free(taken);
    return nb == m;
}

/* Solves from a user-provided basis (LP only): builds the standard form, checks
 * the basis, and either optimizes from it or re-solves the model when it does
 * not measure (documented deviation: no basis certificate). */
PRIMALrescodee PRIMAL_solvebasis(PRIMALtask_t t) {
    if (!t) return PRIMAL_RES_ERR_NULL;
    int nvar = t->numvar, ncon = t->numcon;
    if (t->has_qobj || t->has_qcon > 0 || t->numcones > 0 || t->numbarvar > 0)
        return PRIMAL_RES_ERR_ARG;   /* documented deviation: LP only */
    if (!t->skc || !t->skx) return PRIMAL_RES_ERR_ARG;   /* no basis given */

    int s = (t->sense == PRIMAL_OPTIMIZE_MAXIMIZE) ? -1 : 1;

    /* effective bounds */
    double *lx = (double *)malloc((size_t)(nvar > 0 ? nvar : 1) * sizeof(double));
    double *ux = (double *)malloc((size_t)(nvar > 0 ? nvar : 1) * sizeof(double));
    double *lc = (double *)malloc((size_t)(ncon > 0 ? ncon : 1) * sizeof(double));
    double *uc = (double *)malloc((size_t)(ncon > 0 ? ncon : 1) * sizeof(double));
    double *x = (double *)malloc((size_t)(nvar > 0 ? nvar : 1) * sizeof(double));
    int *bvi = (int *)malloc((size_t)(nvar > 0 ? nvar : 1) * sizeof(int));
    int *bri = (int *)malloc((size_t)(ncon > 0 ? ncon : 1) * sizeof(int));
    if (!lx || !ux || !lc || !uc || !x || !bvi || !bri) {
        free(lx); free(ux); free(lc); free(uc); free(x); free(bvi); free(bri);
        return PRIMAL_RES_ERR_ALLOC;
    }
    for (int j = 0; j < nvar; j++) bound_range(t->bkx[j], t->blx[j], t->bux[j], &lx[j], &ux[j]);
    for (int i = 0; i < ncon; i++) bound_range(t->bkc[i], t->blc[i], t->buc[i], &lc[i], &uc[i]);

    /* x_N: nonbasic variables at their bounds */
    int nbas = 0;
    for (int j = 0; j < nvar; j++) {
        switch (t->skx[j]) {
            case PRIMAL_SK_LOW: x[j] = lx[j]; break;
            case PRIMAL_SK_UPR: x[j] = ux[j]; break;
            case PRIMAL_SK_BAS: bvi[nbas++] = j; x[j] = 0.0; break;
            default: free(lx); free(ux); free(lc); free(uc); free(x); free(bvi); free(bri);
                     return PRIMAL_RES_ERR_ARG;   /* SUPBAS/UNDEF not supported */
        }
    }
    /* active rows: those with skc LOW/UPR (constraint anchored at its bound, nonbasic slack) */
    int nact = 0;
    for (int i = 0; i < ncon; i++) {
        if (t->skc[i] == PRIMAL_SK_LOW) bri[nact++] = i;
        else if (t->skc[i] == PRIMAL_SK_UPR) bri[nact++] = i;
        else if (t->skc[i] != PRIMAL_SK_BAS) {
            free(lx); free(ux); free(lc); free(uc); free(x); free(bvi); free(bri);
            return PRIMAL_RES_ERR_ARG;
        }
    }
    /* the basis must be square: |BAS vars| == |active rows| (otherwise the
     * basis is overdetermined: we solve anyway in the min-norm sense only if
     * nbas == nact) */
    if (nbas != nact) {
        free(lx); free(ux); free(lc); free(uc); free(x); free(bvi); free(bri);
        return PRIMAL_RES_ERR_ARG;
    }

    /* solve A_B x_B = rhs - A_N x_N */
    if (nbas > 0) {
        double *B = (double *)malloc((size_t)nbas * (size_t)nbas * sizeof(double));
        double *rhs = (double *)malloc((size_t)nbas * sizeof(double));
        if (!B || !rhs) { free(B); free(rhs); free(lx); free(ux); free(lc); free(uc);
                           free(x); free(bvi); free(bri); return PRIMAL_RES_ERR_ALLOC; }
        for (int r = 0; r < nact; r++) {
            int i = bri[r];
            /* target: active bound of the row (LOW -> lc, UPR -> uc) */
            double target = (t->skc[i] == PRIMAL_SK_UPR) ? uc[i] : lc[i];
            /* rhs = target - sum_j A_ij x_j (nonbasic only) */
            double acc = target;
            for (int j = 0; j < nvar; j++) {
                if (t->skx[j] == PRIMAL_SK_BAS) continue;
                double aij;
                PRIMAL_getaij(t, i, j, &aij);
                acc -= aij * x[j];
            }
            rhs[r] = acc;
            for (int c = 0; c < nbas; c++)
                PRIMAL_getaij(t, i, bvi[c], &B[r * nbas + c]);
        }
        LuFact *f = dmat_lu_factor(B, nbas);
        int singular = 0;
        if (!f) singular = 1;
        else if (dmat_lu_solve(f, rhs) != 0) { singular = 1; dmat_lu_free(f); f = NULL; }
        if (singular) {
            /* minimal regularization: the basis is degenerate but the solution
             * may exist; fallback: least-squares resolution not implemented ->
             * explicit error */
            free(B); free(rhs); free(lx); free(ux); free(lc); free(uc);
            free(x); free(bvi); free(bri);
            return PRIMAL_RES_ERR_ARG;
        }
        dmat_lu_free(f);
        for (int c = 0; c < nbas; c++) x[bvi[c]] = rhs[c];
        free(B); free(rhs);
    }

    /* duals: y in ORIGINAL form (clone convention: c + A'y + z = 0 with the
     * costs as written). Stationarity of the basic variables:
     *   c_B + A_B' y_act = 0  ->  A_B' y_act = -c_B
     * (non-basic variables do not contribute: z absorbs them) */
    double *y = (double *)calloc((size_t)(ncon > 0 ? ncon : 1), sizeof(double));
    if (!y) { free(lx); free(ux); free(lc); free(uc); free(x); free(bvi); free(bri);
              return PRIMAL_RES_ERR_ALLOC; }
    if (nbas > 0) {
        double *Bt = (double *)malloc((size_t)nbas * (size_t)nbas * sizeof(double));
        double *cb = (double *)malloc((size_t)nbas * sizeof(double));
        if (!Bt || !cb) { free(Bt); free(cb); free(y); free(lx); free(ux); free(lc);
                          free(uc); free(x); free(bvi); free(bri); return PRIMAL_RES_ERR_ALLOC; }
        for (int c = 0; c < nbas; c++) cb[c] = -t->c[bvi[c]];
        for (int r = 0; r < nact; r++)
            for (int c = 0; c < nbas; c++) {
                double aij;
                PRIMAL_getaij(t, bri[r], bvi[c], &aij);
                Bt[c * nbas + r] = aij;   /* B transposed: row c = column r */
            }
        LuFact *f = dmat_lu_factor(Bt, nbas);
        if (f && dmat_lu_solve(f, cb) == 0) {
            for (int r = 0; r < nact; r++) y[bri[r]] = cb[r];
            dmat_lu_free(f);
        } else {
            if (f) dmat_lu_free(f);
            /* degenerate dual basis: y=0 on the active (fallback) */
        }
        free(Bt); free(cb);
    }
    /* z = -(c + A'y) on the nonbasic, 0 on the basic (original form) */
    double *z = (double *)calloc((size_t)(nvar > 0 ? nvar : 1), sizeof(double));
    if (!z) { free(y); free(lx); free(ux); free(lc); free(uc); free(x); free(bvi); free(bri);
              return PRIMAL_RES_ERR_ALLOC; }
    for (int j = 0; j < nvar; j++) {
        if (t->skx[j] == PRIMAL_SK_BAS) { z[j] = 0.0; continue; }
        double av = 0.0;
        const Col *c = &t->cols[j];
        for (int k = 0; k < c->nz; k++) av += c->val[k] * y[c->sub[k]];
        z[j] = -(t->c[j] + av);
    }

    /* check primal feasibility of the basic variables */
    int pfeas = 1;
    for (int c = 0; c < nbas && pfeas; c++) {
        int j = bvi[c];
        if (x[j] < lx[j] - 1e-7 * (1.0 + fabs(lx[j]))) pfeas = 0;
        if (x[j] > ux[j] + 1e-7 * (1.0 + fabs(ux[j]))) pfeas = 0;
    }
    /* check dual feasibility: reduced r_j = -z_j (from the system c+A'y+z=0).
     * lower optimal <=> r <= 0 (max) / r >= 0 (min)  <=> s*z <= 0;
     * upper  optimal <=> s*z >= 0. (verified on an optimal/non-optimal basis) */
    int dfeas = 1;
    for (int j = 0; j < nvar && dfeas; j++) {
        if (t->skx[j] == PRIMAL_SK_BAS) continue;
        if (t->skx[j] == PRIMAL_SK_LOW) { if (s * z[j] > 1e-7) dfeas = 0; }
        if (t->skx[j] == PRIMAL_SK_UPR) { if (s * z[j] < -1e-7) dfeas = 0; }
    }

    PRIMALrescodee rc = PRIMAL_RES_OK;
    if (!pfeas || !dfeas) {
        /* The basis is not a certificate: the reference answers by
         * RE-OPTIMIZING from it. We build the standard form, map the basis from
         * skx/skc and run the revised simplex from that basis; if it succeeds
         * we publish the re-optimized point, otherwise we solve from scratch
         * (declared deviation: no basis repair). */
        int warm_ok = 0;
        {
            int nv = nvar;
            size_t nnz = 0;
            for (int j = 0; j < nv; j++) nnz += (size_t)t->cols[j].nz;
            int *cp = (int *)malloc((size_t)(nv + 1) * sizeof(int));
            int *sub = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
            double *val = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
            double *cint = (double *)malloc((size_t)(nv > 0 ? nv : 1) * sizeof(double));
            if (cp && sub && val && cint) {
                int p = 0; cp[0] = 0;
                for (int j = 0; j < nv; j++) {
                    for (int k = 0; k < t->cols[j].nz; k++) { sub[p] = t->cols[j].sub[k]; val[p] = t->cols[j].val[k]; p++; }
                    cp[j + 1] = p;
                    cint[j] = s * t->c[j];
                }
                StdForm *sf = stdform_build(nv, ncon, cint, NULL, NULL, NULL, 0,
                                            lx, ux, lc, uc, cp, sub, val);
                if (sf) {
                    int *sb = (int *)malloc((size_t)(sf->m > 0 ? sf->m : 1) * sizeof(int));
                    if (sb && stdform_basis_from_keys(sf, (const int *)t->skx, (const int *)t->skc, nv, ncon, sb)) {
                        double *dA = stdform_dense_A(sf);
                        double *xt = (double *)calloc((size_t)(sf->n > 0 ? sf->n : 1), sizeof(double));
                        double *ystd = (double *)calloc((size_t)(sf->m > 0 ? sf->m : 1), sizeof(double));
                        double *ymin = (double *)calloc((size_t)(ncon > 0 ? ncon : 1), sizeof(double));
                        if (dA && xt && ystd && ymin) {
                            /* primal-feasible basis -> revised (primal); basis
                             * dual-feasible but primal-infeasible -> dual. */
                            int st = 0;
                            if (pfeas)
                                st = simplex_revised_solve_std(dA, sf->m, sf->n, sf->b, sf->c, sb,
                                                               iter_cap(t->max_iter_simplex), xt, ystd);
                            if (st != 0 && dfeas)
                                st = simplex_dual_solve_std(dA, sf->m, sf->n, sf->b, sf->c, sb,
                                                            iter_cap(t->max_iter_simplex), xt, sb, ystd);
                            if (st == 0) {
                                stdform_map_x(sf, xt, x);
                                stdform_map_y(sf, ystd, ymin);
                                for (int i = 0; i < ncon; i++) y[i] = s * ymin[i];
                                for (int j = 0; j < nvar; j++) {
                                    if (t->skx[j] == PRIMAL_SK_BAS) { z[j] = 0.0; continue; }
                                    double av = 0.0;
                                    const Col *cc = &t->cols[j];
                                    for (int k = 0; k < cc->nz; k++) av += cc->val[k] * y[cc->sub[k]];
                                    z[j] = -(t->c[j] + av);
                                }
                                warm_ok = 1;
                            }
                        }
                        free(dA); free(xt); free(ystd); free(ymin);
                    }
                    free(sb);
                    stdform_free(sf);
                }
            }
            free(cp); free(sub); free(val); free(cint);
        }
        if (!warm_ok) {
            rc = PRIMAL_optimize(t);
            free(y); free(z); free(lx); free(ux); free(lc); free(uc);
            free(x); free(bvi); free(bri);
            return rc;
        }
        /* warm_ok: falls through to publication */
    }
    {
        /* store the basic solution */
        PRIMALrescodee rp = opt_prepare(t);
        if (rp != PRIMAL_RES_OK) {
            free(y); free(z); free(lx); free(ux); free(lc); free(uc);
            free(x); free(bvi); free(bri);
            return rp;
        }
        memcpy(t->x, x, (size_t)nvar * sizeof(double));
        for (int i = 0; i < ncon; i++) {
            double yy = y[i];
            t->y[i] = yy;
            t->slc[i] = yy < 0.0 ? yy : 0.0;
            t->suc[i] = yy > 0.0 ? yy : 0.0;
        }
        for (int j = 0; j < nvar; j++) {
            double zz = z[j];
            t->slx[j] = zz < 0.0 ? zz : 0.0;
            t->sux[j] = zz > 0.0 ? zz : 0.0;
        }
        double po = t->cfix;
        for (int j = 0; j < nvar; j++) po += t->c[j] * x[j];
        t->pobj = po;
        t->dobj = po;
        t->has_sol = 1;
        t->solsta = PRIMAL_SOL_STA_OPTIMAL;
        {
            char pb[64];
            snprintf(pb, sizeof pb, "basis solved (%d basic)", nbas);
            tprog(t, pb);
            cb_fire(t, PRIMAL_CALLBACK_PRIMAL_SIMPLEX);
        }
    }
    free(y); free(z); free(lx); free(ux); free(lc); free(uc);
    free(x); free(bvi); free(bri);
    return rc;
}

/* ---- solution I/O (reference writesolution/readsolution and variants) ----
 * Declared deviation: the reference FORMAT was not read, so here there is a
 * text format of our own ("PRIMAL-SOLUTION 1", one line per vector
 * `tag n v1 ... vn`) that round-trips, and a binary dump of our own for
 * `writebsolution`/`readbsolution`. `writesolutionfile`/`readsolutionfile` are
 * the same calls (a single format). */

/* Feasible working set for a convex QP on a simplex or the nonnegative
 * orthant. A zero radius selects the orthant. */
enum { QP_DIAGONAL_MAX = 32, QP_FACE_MAX = 128 };

static int qp_face_append(DMat *factor, const double *h, int n,
                          const int *support, int k)
{
    int j = support[k];
    double *row = factor->v[k];
    for (int i = 0; i < k; i++) {
        double value = h[(size_t)j*n+support[i]];
        for (int p = 0; p < i; p++) value -= row[p]*factor->v[i][p];
        row[i] = value/factor->v[i][i];
    }
    double pivot = h[(size_t)j*n+j];
    for (int p = 0; p < k; p++) pivot -= row[p]*row[p];
    if (!(pivot > 1e-13*fmax(1.0, fabs(h[(size_t)j*n+j]))) || !isfinite(pivot)) return 0;
    row[k] = sqrt(pivot);
    return 1;
}

/* A dependent entering row creates a null direction in the Gram
 * matrix. Verify the dependence and go to the first zero multiplier. */
static int qp_face_exchange(DMat *factor, const double *h, const double *g,
                            int n, int entering,
                            int *ids, int *used, int count, double *x, double *v)
{
    const double *row = h+(size_t)entering*n;
    for (int k = 0; k < count; k++) v[k] = row[ids[k]];
    dmat_chol_solve(factor, v, count);
    for (int j = 0; j < n; j++) {
        double r = row[j], scale = 1.0+fabs(r);
        for (int k = 0; k < count; k++) {
            double p = v[k]*h[(size_t)ids[k]*n+j];
            r -= p;
            scale += fabs(p);
        }
        if (!(fabs(r) <= 1e-11*scale) || !isfinite(scale)) return 0;
    }
    double slope = g[entering];
    for (int k = 0; k < count; k++) slope -= v[k]*g[ids[k]];
    if (!(slope < 0.0) || !isfinite(slope)) return 0;
    int leaving = -1;
    double step = INFINITY;
    for (int k = 0; k < count; k++) if (v[k] > 0.0) {
        double limit = x[ids[k]]/v[k];
        if (limit < step) { step = limit; leaving = k; }
    }
    if (leaving < 0 || !isfinite(step)) return 0;
    for (int k = 0; k < count; k++) {
        double value = x[ids[k]]-step*v[k];
        if (!isfinite(value)) return 0;
        x[ids[k]] = fmax(0.0, value);
    }
    x[ids[leaving]] = 0.0;
    used[ids[leaving]] = 0;
    x[entering] = step;
    for (int k = leaving; k < count-1; k++) ids[k] = ids[k+1];
    ids[count-1] = entering;
    used[entering] = 1;
    for (int k = leaving; k < count; k++)
        if (!qp_face_append(factor, h, n, ids, k)) return 0;
    return 1;
}

static int qp_face_solve(int n, const double *h, const double *g, double radius,
                         int budget, int check_convex, double *x, double *lambda)
{
    DMat *factor = dmat_new(n, n);
    if (!factor) return 0;
    int ids[QP_FACE_MAX], used[QP_FACE_MAX] = {0};
    double u[QP_FACE_MAX], v[QP_FACE_MAX];
    int solved = 0, first = 0;
    if (check_convex) {
        for (int j = 0; j < n; j++) {
            ids[j] = j;
            if (!qp_face_append(factor, h, n, ids, j)) goto done;
        }
    }
    double best = INFINITY;
    for (int j = 0; j < n; j++) {
        double value = g[j] + 0.5*radius*h[(size_t)j*n+j];
        if (!isfinite(value)) goto done;
        if (value < best) { best = value; first = j; }
        x[j] = 0.0;
    }
    int simplex = radius > 0.0, count = 0;
    if (simplex) {
        x[first] = radius;
        ids[0] = first;
        used[first] = 1;
        if (!qp_face_append(factor, h, n, ids, 0)) goto done;
        count = 1;
    }
    for (int it = 0; it < budget; it++) {
        /* Restricted minimizer: H_FF x_F = -g_F + lambda*1. */
        for (int i = 0; i < count; i++) {
            u[i] = -g[ids[i]];
            v[i] = 1.0;
        }
        dmat_chol_solve(factor, u, count);
        double lam = 0.0, step = 1.0;
        int exiting = -1;
        if (simplex) {
            dmat_chol_solve(factor, v, count);
            double num = radius, den = 0.0;
            for (int i = 0; i < count; i++) { num -= u[i]; den += v[i]; }
            if (!(den > 0.0) || !isfinite(den)) goto done;
            lam = num/den;
        }
        if (!isfinite(lam)) goto done;
        for (int i = 0; i < count; i++) {
            u[i] += lam*v[i];
            if (!isfinite(u[i])) goto done;
            if (u[i] < 0.0) {
                double t = x[ids[i]]/(x[ids[i]]-u[i]);
                if (t <= step) { step = t; exiting = i; }
            }
        }
        if (exiting >= 0) {
            /* Stay feasible and rebuild only the trailing factor rows. */
            for (int i = 0; i < count; i++)
                x[ids[i]] = fmax(0.0, x[ids[i]] + step*(u[i]-x[ids[i]]));
            x[ids[exiting]] = 0.0;
            used[ids[exiting]] = 0;
            if (--count == 0 && simplex) goto done;
            for (int i = exiting; i < count; i++) {
                ids[i] = ids[i+1];
                if (!qp_face_append(factor, h, n, ids, i)) goto done;
            }
            continue;
        }
        for (int i = 0; i < count; i++) x[ids[i]] = u[i];
        int entering = -1;
        double smallest = lam - 1e-10;
        for (int j = 0; j < n; j++) {
            if (used[j]) continue;
            double gradient = g[j];
            const double *row = h+(size_t)j*n;
            for (int i = 0; i < count; i++) gradient += row[ids[i]]*u[i];
            if (!isfinite(gradient)) goto done;
            if (gradient < smallest) { entering = j; smallest = gradient; }
        }
        if (entering < 0) {
            *lambda = lam;
            solved = 1;
            break;
        }
        ids[count] = entering;
        if (qp_face_append(factor, h, n, ids, count)) {
            used[entering] = 1;
            count++;
        } else if (simplex || !qp_face_exchange(factor, h, g, n, entering,
                                                 ids, used, count, x, v)) {
            goto done;
        }
    }
done:
    dmat_free(factor);
    return solved;
}

/* Certify in the task's units before changing any published solution. */
static int qp_face_publish(PRIMALtask_t t, int sense, const double *x, const double *y)
{
    int n = t->numvar, m = t->numcon;
    double *work = calloc((size_t)n + m, sizeof(*work));
    if (!work) return 0;
    double *z = work, *activity = work+n;
    double p = t->cfix, dual = 0.0;
    double ptol = fmin(1e-8, t->tol_qo_pfeas), dtol = fmin(1e-8, t->tol_qo_dfeas);
    int solved = 0;
    task_Qx(t, x, z);
    for (int j = 0; j < n; j++) {
        double a = x[j], lo, up;
        bound_range(t->bkx[j], t->blx[j], t->bux[j], &lo, &up);
        if (!isfinite(a) || !(a >= lo-ptol && a <= up+ptol)) goto done;
        p += a*(t->c[j]+0.5*z[j]);
        dual -= 0.5*sense*a*z[j];
        double gradient = sense*(t->c[j]+z[j]);
        const Col *col = &t->cols[j];
        for (int k = 0; k < col->nz; k++) {
            int i = col->sub[k];
            activity[i] += col->val[k]*a;
            gradient += col->val[k]*y[i];
        }
        if (!isfinite(gradient)) goto done;
        if (gradient > 0.0 && isfinite(lo) && fabs(a-lo) <= ptol) {
            z[j] = -gradient;
            dual += lo*gradient;
        } else if (gradient < 0.0 && isfinite(up) && fabs(a-up) <= ptol) {
            z[j] = -gradient;
            dual += up*gradient;
        } else {
            if (fabs(gradient) > dtol) goto done;
            z[j] = 0.0;
        }
    }
    for (int i = 0; i < m; i++) {
        double lo, up, a = activity[i];
        bound_range(t->bkc[i], t->blc[i], t->buc[i], &lo, &up);
        if (!isfinite(a) || !(a >= lo-ptol && a <= up+ptol)) goto done;
        if (y[i] != 0.0) {
            double b = y[i] > 0.0 ? up : lo;
            if (!isfinite(b)) goto done;
            dual -= b*y[i];
        }
    }
    dual = t->cfix+sense*dual;
    if (!isfinite(p) || !isfinite(dual) ||
        !(fabs(p-dual) <= fmin(1e-8, t->tol_qo_gap)*(1.0+fabs(p)+fabs(dual)))) goto done;
    memcpy(t->x, x, (size_t)n * sizeof(*x));
    for (int j = 0; j < n; j++) {
        t->slx[j] = fmin(0.0,sense*z[j]);
        t->sux[j] = fmax(0.0,sense*z[j]);
    }
    for (int i = 0; i < m; i++) {
        t->y[i] = sense*y[i];
        t->slc[i] = fmin(0.0,t->y[i]);
        t->suc[i] = fmax(0.0,t->y[i]);
    }
    t->pobj = p;
    t->dobj = dual;
    t->has_sol = 1;
    t->solsta = PRIMAL_SOL_STA_OPTIMAL;
    solved = 1;
done:
    free(work);
    return solved;
}

static int qp_simplex_primal(PRIMALtask_t t, int sense, int eq, int budget)
{
    int n = t->numvar, m = t->numcon;
    double radius = t->buc[eq];
    if (n > QP_FACE_MAX || !(radius > 0.0) || !isfinite(radius)) return 0;
    double a[QP_FACE_MAX], g[QP_FACE_MAX], x[QP_FACE_MAX], lam;
    for (int j = 0; j < n; j++) {
        if ((t->bkx[j] != PRIMAL_BK_LO && t->bkx[j] != PRIMAL_BK_RA) ||
            t->blx[j] != 0.0) return 0;
        const Col *col = &t->cols[j];
        double v = 0.0;
        for (int k = 0; k < col->nz; k++) if (col->sub[k] == eq) v += col->val[k];
        if (!(v > 0.0) || !isfinite(v)) return 0;
        if (t->bkx[j] == PRIMAL_BK_RA && !(v*t->bux[j] >= radius)) return 0;
        a[j] = v;
        g[j] = sense*t->c[j]/v;
        if (!isfinite(g[j])) return 0;
    }
    double *h = calloc((size_t)n*n, sizeof(*h));
    double *y = calloc((size_t)m, sizeof(*y));
    int solved = 0;
    if (!h || !y) goto done;
    for (int k = 0; k < t->qt_n; k++) {
        int i = t->qt_i[k], j = t->qt_j[k];
        double v = (sense*t->qt_v[k]/a[i])/a[j];
        if (!isfinite(v)) goto done;
        h[(size_t)i*n+j] += v;
        if (i != j) h[(size_t)j*n+i] += v;
    }
    if (qp_face_solve(n, h, g, radius, budget, 1, x, &lam)) {
        for (int j = 0; j < n; j++) x[j] /= a[j];
        y[eq] = -lam;
        solved = qp_face_publish(t, sense, x, y);
    }
done:
    free(h); free(y);
    return solved;
}

/* For free x with positive diagonal Q and z >= 0, reduce
 * a_i*z + G_i*x <= b_i to a simplex in the upper row multipliers.
 * The equality sum(a_i*y_i) = -c_z assumes z is active above zero. */
static int qp_simplex_dual(PRIMALtask_t t, int sense, int m, int budget)
{
    int n = t->numvar, nr = t->numcon;
    if (m > QP_FACE_MAX || n < 2*m || n > 2048 || t->qt_n != n-1) return 0;
    int flat = -1;
    for (int j = 0; j < n; j++) {
        if (t->bkx[j] == PRIMAL_BK_FR) continue;
        if (flat >= 0 || t->bkx[j] != PRIMAL_BK_LO || t->blx[j] != 0.0 ||
            !(sense*t->c[j] < 0.0) || !isfinite(t->c[j])) return 0;
        flat = j;
    }
    if (flat < 0) return 0;
    int map[2*QP_FACE_MAX], original[QP_FACE_MAX], rows = 0;
    double a[QP_FACE_MAX] = {0}, g[QP_FACE_MAX], u[QP_FACE_MAX], lam;
    for (int i = 0; i < nr; i++) {
        map[i] = -1;
        if (t->bkc[i] == PRIMAL_BK_UP) {
            map[i] = rows;
            original[rows++] = i;
        }
    }
    const Col *col = &t->cols[flat];
    for (int k = 0; k < col->nz; k++) {
        int i = map[col->sub[k]];
        if (i >= 0) a[i] += col->val[k];
    }
    for (int i = 0; i < m; i++) {
        if (!(a[i] > 0.0) || !isfinite(a[i])) return 0;
        g[i] = t->buc[original[i]]/a[i];
        if (!isfinite(g[i])) return 0;
    }
    double *inv = calloc((size_t)n, sizeof(*inv));
    double *h = calloc((size_t)m*m, sizeof(*h));
    double *x = calloc((size_t)n + nr, sizeof(*x));
    int solved = 0;
    if (!inv || !h || !x) goto done;
    for (int k = 0; k < t->qt_n; k++) {
        int j = t->qt_j[k];
        double q = sense*t->qt_v[k];
        if (j != t->qt_i[k] || j == flat || inv[j] || !(q > 0.0) || !isfinite(q)) goto done;
        inv[j] = 1.0/q;
        if (!isfinite(inv[j])) goto done;
    }
    for (int j = 0; j < n; j++) {
        if (j == flat) continue;
        if (!(inv[j] > 0.0) || !isfinite(t->c[j])) goto done;
        const Col *c = &t->cols[j];
        double coeff[QP_FACE_MAX] = {0};
        int ids[QP_FACE_MAX], nz = 0;
        for (int k = 0; k < c->nz; k++) {
            int i = map[c->sub[k]];
            if (i < 0) continue;
            if (coeff[i] || nz == m || !isfinite(c->val[k])) goto done;
            if (c->val[k] == 0.0) continue;
            ids[nz++] = i;
            coeff[i] = c->val[k]/a[i];
            if (coeff[i] == 0.0 || !isfinite(coeff[i])) goto done;
            g[i] += (sense*t->c[j]*inv[j])*coeff[i];
        }
        for (int k = 0; k < nz; k++) {
            int i = ids[k];
            double term = coeff[i]*inv[j];
            for (int q = 0; q <= k; q++) {
                int r = ids[q];
                double v = term*coeff[r];
                h[(size_t)i*m+r] += v;
                if (i != r) h[(size_t)r*m+i] += v;
            }
        }
    }
    if (!qp_face_solve(m, h, g, -sense*t->c[flat], budget, 0, u, &lam) || lam < 0.0) goto done;
    double *y = x+n;
    x[flat] = lam;
    for (int i = 0; i < m; i++) y[original[i]] = u[i]/a[i];
    for (int j = 0; j < n; j++) {
        if (j == flat) continue;
        const Col *c = &t->cols[j];
        double grad = sense*t->c[j];
        for (int k = 0; k < c->nz; k++) grad += c->val[k]*y[c->sub[k]];
        x[j] = -inv[j]*grad;
    }
    solved = qp_face_publish(t, sense, x, y);
done:
    free(inv); free(h); free(x);
    return solved;
}

static int qp_positive_diagonal(PRIMALtask_t t, int sense, double *inverse)
{
    int n = t->numvar;
    if (t->qt_n != n) return 0;
    for (int k = 0; k < n; k++) {
        int j = t->qt_j[k];
        double q = sense*t->qt_v[k];
        if (t->qt_i[k] != j || inverse[j] != 0.0 || !(q > 0.0) || !isfinite(q)) return 0;
        inverse[j] = 1.0/q;
        if (!(inverse[j] > 0.0) || !isfinite(inverse[j])) return 0;
    }
    return 1;
}

enum { QP_MIN_NORM_ROWS = 8, QP_LAZY_ROW_MAX = 32768 };

/* Opposite of the dual for x >= 0, A x = b, and diagonal Q. */
/* Curvature remainder relative to the directional derivative. This keeps
 * Armijo's test meaningful when the dual objective rounds to the same value. */
static double qp_min_norm_remainder(int m, int n, const double *A,
                                    const double *inv, const double *y,
                                    const double *dy, double step)
{
    double remainder = 0.0;
    for (int j = 0; j < n; j++) {
        const double *a = A+(size_t)j*m;
        double old = dvec_dot(m,a,y), delta = step*dvec_dot(m,a,dy);
        double next = old+delta;
        if (old > 0.0)
            remainder += inv[j]*(next >= 0.0 ? 0.5*delta*delta : old*(0.5*old-next));
        else if (next > 0.0)
            remainder += 0.5*inv[j]*next*next;
    }
    return remainder;
}

static int qp_min_norm_equalities(PRIMALtask_t t, int sense, int limit)
{
    int n = t->numvar, nr = t->numcon, m = 0, solved = 0;
    if (n < 16 || nr > 2*QP_MIN_NORM_ROWS || t->qt_n != n) return 0;
    int map[2*QP_MIN_NORM_ROWS], row[QP_MIN_NORM_ROWS];
    double b[QP_MIN_NORM_ROWS], scale[QP_MIN_NORM_ROWS] = {0};
    double y[QP_MIN_NORM_ROWS] = {0}, dy[QP_MIN_NORM_ROWS];
    for (int i = 0; i < nr; i++) {
        map[i] = -1;
        if (t->bkc[i] == PRIMAL_BK_FR) continue;
        if (m == QP_MIN_NORM_ROWS || t->bkc[i] != PRIMAL_BK_FX || !isfinite(t->blc[i])) return 0;
        map[i] = m;
        row[m++] = i;
    }
    if (!m) return 0;
    for (int j = 0; j < n; j++)
        if (t->bkx[j] != PRIMAL_BK_LO || t->blx[j] != 0.0 || t->c[j] != 0.0) return 0;
    double *work = calloc((size_t)n*(m+2)+nr,sizeof(*work));
    DMat *H = dmat_new(m,m);
    if (!work || !H) goto done;
    double *A = work, *inv = A+(size_t)n*m, *x = inv+n, *dual = x+n;
    if (!qp_positive_diagonal(t,sense,inv)) goto done;
    for (int j = 0; j < n; j++) {
        const Col *col = &t->cols[j];
        double *a = A+(size_t)j*m;
        for (int k = 0; k < col->nz; k++) {
            int i = map[col->sub[k]];
            if (i >= 0) a[i] += col->val[k];
        }
        for (int i = 0; i < m; i++) scale[i] = fmax(scale[i],fabs(a[i]));
    }
    for (int i = 0; i < m; i++) {
        if (!(scale[i] > 0.0) || !isfinite(scale[i])) goto done;
        b[i] = t->blc[row[i]]/scale[i];
    }
    for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++) A[(size_t)j*m+i] /= scale[i];
    double tol = fmin(1e-8,t->tol_qo_pfeas);
    for (int it = 0; it < limit; it++) {
        if (t->opt_deadline >= 0.0 && (double)clock() >= t->opt_deadline) break;
        for (int i = 0; i < m; i++) {
            dy[i] = b[i];
            memset(H->v[i],0,(size_t)(i+1)*sizeof(double));
        }
        for (int j = 0; j < n; j++) {
            const double *a = A+(size_t)j*m;
            double aTy = dvec_dot(m,a,y);
            x[j] = fmax(0.0,aTy)*inv[j];
            if (aTy < 0.0) continue;
            for (int i = 0; i < m; i++) {
                dy[i] -= a[i]*x[j];
                double ia = a[i]*inv[j];
                for (int k = 0; k <= i; k++) H->v[i][k] += ia*a[k];
            }
        }
        int feasible = 1;
        for (int i = 0; i < m; i++)
            if (!(fabs(dy[i]*scale[i]) <= 0.25*tol)) feasible = 0;
        if (feasible) {
            for (int i = 0; i < m; i++) dual[row[i]] = -y[i]/scale[i];
            solved = qp_face_publish(t,sense,x,dual);
            break;
        }
        double descent[QP_MIN_NORM_ROWS];
        memcpy(descent,dy,(size_t)m*sizeof(double));
        if (dmat_cholesky(H,m)) break;
        dmat_chol_solve(H,dy,m);
        double decrease = dvec_dot(m,descent,dy);
        if (!(decrease > 0.0) || !isfinite(decrease)) break;
        double step = 1.0;
        while (step >= 1e-8) {
            if (qp_min_norm_remainder(m,n,A,inv,y,dy,step) <= (1.0-1e-4)*step*decrease) break;
            step *= 0.5;
        }
        if (step < 1e-8) break;
        for (int i = 0; i < m; i++) y[i] += step*dy[i];
    }
done:
    dmat_free(H);
    free(work);
    return solved;
}

/* A large pool of one-sided rows on a small free diagonal QP. Keep only
 * the binding rows in the dual factor and separate in the original model. */
static int qp_free_diagonal_rows(PRIMALtask_t t, int sense, int budget)
{
    int n = t->numvar, m = t->numcon, solved = 0;
    if (n > QP_DIAGONAL_MAX || m <= QP_FACE_MAX || m > QP_LAZY_ROW_MAX || t->qt_n != n) return 0;
    double inv[QP_DIAGONAL_MAX] = {0}, base[QP_DIAGONAL_MAX], x[QP_DIAGONAL_MAX];
    if (!qp_positive_diagonal(t,sense,inv)) return 0;
    for (int j = 0; j < n; j++) {
        if (t->bkx[j] != PRIMAL_BK_FR) return 0;
        base[j] = -sense*t->c[j]*inv[j];
    }
    for (int i = 0; i < m; i++)
        if (t->bkc[i] != PRIMAL_BK_LO && t->bkc[i] != PRIMAL_BK_UP &&
            t->bkc[i] != PRIMAL_BK_FR) return 0;

    double *G = calloc((size_t)m*n,sizeof(*G)), *dual = calloc((size_t)m,sizeof(*dual));
    DMat *H = dmat_new(n+1,n+1);
    if (!G || !dual || !H) goto done;
    for (int j = 0; j < n; j++) {
        const Col *col = &t->cols[j];
        for (int k = 0; k < col->nz; k++) {
            int i = col->sub[k];
            double sign = t->bkc[i] == PRIMAL_BK_UP ? -1.0 : 1.0;
            G[(size_t)i*n+j] += sign*col->val[k];
        }
    }
    int rows[QP_DIAGONAL_MAX+1], count = 0;
    double u[QP_DIAGONAL_MAX+1] = {0}, v[QP_DIAGONAL_MAX+1];
    double tol = fmin(1e-10, t->tol_qo_pfeas);
    for (int it = 0; it < budget; it++) {
        if (t->opt_deadline >= 0.0 && (double)clock() >= t->opt_deadline) break;
        for (int k = 0; k < count; k++) {
            int i = rows[k];
            const double *a = G+(size_t)i*n;
            double b = t->bkc[i] == PRIMAL_BK_UP ? -t->buc[i] : t->blc[i];
            v[k] = b-dvec_dot(n,a,base);
            for (int l = 0; l <= k; l++) {
                const double *g = G+(size_t)rows[l]*n;
                double h = 0.0;
                for (int j = 0; j < n; j++) h += a[j]*inv[j]*g[j];
                H->v[k][l] = h;
            }
        }
        if (dmat_cholesky(H,count)) break;
        dmat_chol_solve(H,v,count);
        int leaving = -1;
        double step = 1.0;
        for (int k = 0; k < count; k++) if (v[k] < 0.0) {
            double a = u[k]/(u[k]-v[k]);
            if (a <= step) { step = a; leaving = k; }
        }
        if (leaving >= 0) {
            for (int k = 0; k < count; k++) u[k] = fmax(0.0,u[k]+step*(v[k]-u[k]));
            for (int k = leaving; k+1 < count; k++) { rows[k] = rows[k+1]; u[k] = u[k+1]; }
            count--;
            continue;
        }
        memcpy(u,v,(size_t)count*sizeof(*u));
        for (int j = 0; j < n; j++) {
            double q = 0.0;
            for (int k = 0; k < count; k++) q += G[(size_t)rows[k]*n+j]*u[k];
            x[j] = base[j]+inv[j]*q;
        }
        int entering = -1;
        double worst = tol;
        for (int i = 0; i < m; i++) {
            if (t->bkc[i] == PRIMAL_BK_FR) continue;
            double b = t->bkc[i] == PRIMAL_BK_UP ? -t->buc[i] : t->blc[i];
            double infeas = b-dvec_dot(n,G+(size_t)i*n,x);
            if (infeas > worst) { worst = infeas; entering = i; }
        }
        if (entering < 0) {
            for (int k = 0; k < count; k++) {
                int i = rows[k];
                dual[i] = t->bkc[i] == PRIMAL_BK_UP ? u[k] : -u[k];
            }
            solved = qp_face_publish(t,sense,x,dual);
            break;
        }
        if (count >= n) break;
        int duplicate = 0;
        for (int k = 0; k < count; k++) if (rows[k] == entering) duplicate = 1;
        if (duplicate) break;
        rows[count] = entering;
        u[count++] = 0.0;
    }
done:
    dmat_free(H);
    free(G);
    free(dual);
    return solved;
}

/* Dual of a small diagonal QP after expressing finite sides as rows. */
static int qp_diagonal_inequalities(PRIMALtask_t t, int sense, int limit)
{
    int n = t->numvar, nr = t->numcon;
    double inverse[QP_DIAGONAL_MAX] = {0};
    if (!qp_positive_diagonal(t,sense,inverse)) return 0;
    int lower[2*QP_FACE_MAX], upper[2*QP_FACE_MAX];
    double rhs[QP_FACE_MAX];
    int m = 0;
    for (int i = 0; i < nr+n; i++) {
        double lo, up;
        if (i < nr) bound_range(t->bkc[i], t->blc[i], t->buc[i], &lo, &up);
        else bound_range(t->bkx[i-nr], t->blx[i-nr], t->bux[i-nr], &lo, &up);
        lower[i] = upper[i] = -1;
        if (!(lo < up)) return 0;
        if (isfinite(lo)) {
            if (m == QP_FACE_MAX) return 0;
            lower[i] = m;
            rhs[m++] = -lo;
        }
        if (isfinite(up)) {
            if (m == QP_FACE_MAX) return 0;
            upper[i] = m;
            rhs[m++] = up;
        }
    }
    if (!m) return 0;
    double *G = calloc((size_t)n*m, sizeof(*G));
    double *H = calloc((size_t)m*m, sizeof(*H));
    double *y = calloc((size_t)(nr > 0 ? nr : 1), sizeof(*y));
    double u[QP_FACE_MAX], x[QP_DIAGONAL_MAX], lambda;
    int solved = 0;
    if (!G || !H || !y) goto done;
    for (int j = 0; j < n; j++) {
        double *g = G+(size_t)j*m;
        const Col *c = &t->cols[j];
        for (int k = 0; k < c->nz; k++) {
            int i = c->sub[k];
            if (lower[i] >= 0) g[lower[i]] -= c->val[k];
            if (upper[i] >= 0) g[upper[i]] += c->val[k];
        }
        if (lower[nr+j] >= 0) g[lower[nr+j]] = -1.0;
        if (upper[nr+j] >= 0) g[upper[nr+j]] = 1.0;
        int nz = 0, ids[QP_FACE_MAX];
        for (int i = 0; i < m; i++) {
            if (g[i] == 0.0) continue;
            ids[nz++] = i;
            rhs[i] += (sense*t->c[j]*inverse[j])*g[i];
        }
        for (int p = 0; p < nz; p++) {
            int i = ids[p];
            double term = g[i]*inverse[j];
            for (int q = 0; q <= p; q++) {
                int r = ids[q];
                double v = term*g[r];
                H[(size_t)i*m+r] += v;
                if (i != r) H[(size_t)r*m+i] += v;
            }
        }
    }
    int budget = limit < 4*m ? limit : 4*m;
    if (!qp_face_solve(m, H, rhs, 0.0, budget, 0, u, &lambda)) goto done;
    for (int j = 0; j < n; j++) {
        double gradient = sense*t->c[j];
        const double *col = G+(size_t)j*m;
        for (int i = 0; i < m; i++) gradient += col[i]*u[i];
        x[j] = -inverse[j]*gradient;
    }
    for (int i = 0; i < nr; i++) {
        if (lower[i] >= 0) y[i] -= u[lower[i]];
        if (upper[i] >= 0) y[i] += u[upper[i]];
    }
    solved = qp_face_publish(t, sense, x, y);
done:
    free(G); free(H); free(y);
    return solved;
}

typedef struct {
    int variable, auxiliary, row[2];
    double coef[2], slope, weight;
} QpAbsolute;

/* Refit the smooth free coordinates of the face identified by splitting.
 * The other coordinates are exactly zero or at an original bound. */
static int qp_absolute_polish(PRIMALtask_t t, int sense, int eq, int n,
                              const QpAbsolute *pair, const DMat *H, const double *a,
                              const double *x, int *free_id, double *work)
{
    double *u = work, *v = u+n, *p = v+n, *y = p+t->numvar;
    double rhs = t->blc[eq];
    int nf = 0;
    for (int j = 0; j < n; j++) {
        int var = pair[j].variable;
        p[var] = x[j];
        if (x[j] != 0.0 && x[j] > t->blx[var] && x[j] < t->bux[var]) {
            free_id[nf++] = j;
            p[var] = 0.0;
        } else {
            rhs -= a[j]*x[j];
        }
    }
    DMat *L = dmat_new(nf, nf);
    if (!L) return 0;
    for (int i = 0; i < nf; i++) {
        int j = free_id[i];
        u[i] = -sense*t->c[pair[j].variable] - copysign(pair[j].weight, x[j]);
        v[i] = a[j];
        for (int k = 0; k < n; k++) u[i] -= H->v[j][k]*p[pair[k].variable];
        for (int k = 0; k <= i; k++) L->v[i][k] = H->v[j][free_id[k]];
    }
    if (dmat_cholesky(L, nf)) { dmat_free(L); return 0; }
    dmat_chol_solve(L, u, nf);
    dmat_chol_solve(L, v, nf);
    dmat_free(L);
    double denom = 0.0, residual = -rhs;
    for (int i = 0; i < nf; i++) {
        denom += a[free_id[i]]*v[i];
        residual += a[free_id[i]]*u[i];
    }
    double lambda = denom > 0.0 ? residual/denom : 0.0;
    if (!isfinite(lambda)) return 0;
    for (int i = 0; i < nf; i++) {
        int j = free_id[i], var = pair[j].variable;
        double z = u[i]-lambda*v[i];
        if (!(z*x[j] > 0.0 && z >= t->blx[var] && z <= t->bux[var])) return 0;
        p[var] = z;
    }
    y[eq] = lambda;
    for (int j = 0; j < n; j++) {
        const QpAbsolute *b = &pair[j];
        double z = p[b->variable];
        double grad = sense*t->c[b->variable] + lambda*a[j];
        for (int k = 0; k < n; k++) grad += H->v[j][k]*p[pair[k].variable];
        double cost = sense*t->c[b->auxiliary];
        double share = z != 0.0 ? copysign(cost, z) :
            fmax(-cost, fmin(cost, -grad/b->slope));
        p[b->auxiliary] = b->slope*fabs(z);
        y[b->row[0]] = (-0.5*cost-0.5*share)/b->coef[0];
        y[b->row[1]] = (-0.5*cost+0.5*share)/b->coef[1];
    }
    if (t->opt_deadline >= 0.0 && (double)clock() >= t->opt_deadline) return 0;
    return qp_face_publish(t, sense, p, y);
}

/* Eliminate each positive-cost epigraph t >= k|x|. Split the smooth QP
 * with one equality from the box and absolute-value term. A single
 * Cholesky factor handles the equality-constrained ADMM steps. */
static int qp_absolute_epigraph(PRIMALtask_t t, int sense, int budget)
{
    int full = t->numvar, m = t->numcon, n = full/2;
    if (n < 16 || n > 2048 || full != 2*n || m < full+1 ||
        t->qt_n < 8*n) return 0;
    int eq = -1, rows = 0;
    for (int i = 0; i < m; i++) {
        if (t->bkc[i] == PRIMAL_BK_FR) continue;
        rows++;
        if (eq < 0 && t->bkc[i] == PRIMAL_BK_FX) eq = i;
        else if (t->bkc[i] != PRIMAL_BK_LO || t->blc[i] != 0.0) return 0;
    }
    if (eq < 0 || rows != full+1) return 0;
    QpAbsolute *pair = calloc((size_t)n, sizeof(*pair));
    int *idx = malloc(((size_t)full + m+n)*sizeof(*idx));
    double *work = calloc((size_t)7*n+full+2*(size_t)m, sizeof(*work));
    DMat *H = NULL, *L = NULL;
    int nc = 0, solved = 0;
    if (!pair || !idx || !work) goto done;
    int *owner = idx+full, *used = owner+m;
    double *rowcoef = work, *a = rowcoef+m, *x = a+n, *dual = x+n;
    double *v = dual+n, *w = v+n, *polish = w+n;
    for (int i = 0; i < m; i++) owner[i] = -1;
    for (int j = 0; j < full; j++) {
        idx[j] = -1;
        if (t->bkx[j] == PRIMAL_BK_LO && t->blx[j] == 0.0 &&
            sense*t->c[j] > 0.0 && t->cols[j].nz == 2) continue;
        if (nc >= n || t->bkx[j] != PRIMAL_BK_RA ||
            !(isfinite(t->blx[j]) && isfinite(t->bux[j]) &&
              t->blx[j] < 0.0 && t->bux[j] > 0.0)) goto done;
        const Col *col = &t->cols[j];
        int count = 0;
        for (int k = 0; k < col->nz; k++) {
            int i = col->sub[k];
            if (i == eq) { a[nc] += col->val[k]; continue; }
            if (owner[i] >= 0 || col->val[k] == 0.0) goto done;
            owner[i] = nc;
            rowcoef[i] = col->val[k];
            count++;
        }
        if (count != 2) goto done;
        idx[j] = nc;
        pair[nc++].variable = j;
    }
    if (nc != n) goto done;
    for (int j = 0; j < full; j++) if (idx[j] < 0) {
        const Col *c = &t->cols[j];
        int i = c->sub[0], k = c->sub[1];
        int p = owner[i];
        if (p < 0 || p != owner[k] || i == k || pair[p].weight != 0.0 ||
            !(c->val[0] > 0.0 && c->val[1] > 0.0)) goto done;
        int plus = rowcoef[i] < 0.0 ? 0 : 1;
        i = c->sub[plus]; k = c->sub[1-plus];
        double ci = c->val[plus], ck = c->val[1-plus];
        double slope = -rowcoef[i]/ci;
        if (!(slope > 0.0 && isfinite(slope) && rowcoef[k]/ck == slope &&
              -rowcoef[i]*ck == rowcoef[k]*ci)) goto done;
        pair[p].auxiliary = j;
        pair[p].row[0] = i; pair[p].row[1] = k;
        pair[p].coef[0] = ci; pair[p].coef[1] = ck;
        pair[p].slope = slope;
        pair[p].weight = (sense*t->c[j])*slope;
        if (!(pair[p].weight > 0.0 && isfinite(pair[p].weight))) goto done;
    }
    H = dmat_new(n, n);
    L = dmat_new(n, n);
    if (!H || !L) goto done;
    for (int q = 0; q < t->qt_n; q++) {
        int i = idx[t->qt_i[q]], j = idx[t->qt_j[q]];
        if (i < 0 || j < 0 || !isfinite(t->qt_v[q])) goto done;
        H->v[i][j] += sense*t->qt_v[q];
        if (i != j) H->v[j][i] += sense*t->qt_v[q];
    }
    double rho = 0.0;
    for (int j = 0; j < n; j++) {
        memcpy(L->v[j], H->v[j], (size_t)(j+1)*sizeof(double));
        rho += H->v[j][j];
    }
    rho /= 32.0*n;
    /* Check positive definiteness before adding the splitting penalty. */
    if (!(rho > 0.0 && isfinite(rho)) || dmat_cholesky(L, n)) goto done;
    for (int j = 0; j < n; j++) {
        memcpy(L->v[j], H->v[j], (size_t)(j+1)*sizeof(double));
        L->v[j][j] += rho;
        w[j] = a[j];
    }
    if (dmat_cholesky(L, n)) goto done;
    dmat_chol_solve(L, w, n);
    double scale = dvec_dot(n, a, w);
    if (!(scale > 0.0 && isfinite(scale))) goto done;
    for (int it = 1; it <= budget; it++) {
        if (t->opt_deadline >= 0.0 && (double)clock() >= t->opt_deadline) break;
        for (int j = 0; j < n; j++) v[j] = rho*(x[j]-dual[j])-sense*t->c[pair[j].variable];
        dmat_chol_solve(L, v, n);
        double lambda = (dvec_dot(n, a, v)-t->blc[eq])/scale;
        for (int j = 0; j < n; j++) {
            int var = pair[j].variable;
            double s = 1.6*(v[j]-lambda*w[j])-0.6*x[j]+dual[j];
            double soft = copysign(fmax(0.0, fabs(s)-pair[j].weight/rho), s);
            x[j] = fmax(t->blx[var], fmin(t->bux[var], soft));
            dual[j] = s-x[j];
        }
        if (it % 32 == 0 || it == budget) {
            solved = qp_absolute_polish(t, sense, eq, n, pair, H, a, x, used, polish);
            if (solved) break;
        }
    }
done:
    dmat_free(H); dmat_free(L);
    free(pair); free(idx); free(work);
    return solved;
}

/* Fit consecutive coordinates with nonnegative second differences. */
static double qp_second_diff(const double *x, int i)
{
    return (x[i+2]-x[i+1])-(x[i+1]-x[i]);
}

/* The dual Hessian is B diag(inv) B', where B takes second differences. */
static void qp_fit_seed(PRIMALtask_t t, int n, int budget, const double *target,
                        const double *inv, double *x, double *u, double *z)
{
    int m = n-2;
    int *pattern = malloc(((size_t)4*m+1)*sizeof(*pattern));
    double *work = malloc((size_t)7*m*sizeof(*work));
    if (!pattern || !work) { free(pattern); free(work); return; }
    int *row = pattern+m+1, nz = 0;
    double *a = work, *r = a+3*m, *du = r+m, *dz = du+m, *cross = dz+m;
    for (int i = 0; i < m; i++) {
        pattern[i] = nz;
        for (int j = i; j < m && j <= i+2; j++) row[nz++] = j;
        u[i] = z[i] = 1.0;
    }
    pattern[m] = nz;
    for (int it = 0; it < budget; it++) {
        if (t->opt_deadline >= 0.0 && (double)clock() >= t->opt_deadline) break;
        for (int j = 0; j < n; j++) {
            double q = j < m ? u[j] : 0.0;
            if (j > 0 && j <= m) q -= 2.0*u[j-1];
            if (j > 1) q += u[j-2];
            x[j] = target[j]+inv[j]*q;
        }
        double mu = dvec_dot(m,u,z)/m, largest = 0.0;
        for (int i = 0; i < m; i++) {
            r[i] = qp_second_diff(x,i)-z[i];
            largest = fmax(largest,fabs(r[i]));
            int p = pattern[i];
            a[p++] = inv[i]+4.0*inv[i+1]+inv[i+2]+z[i]/u[i];
            if (i+1 < m) a[p++] = -2.0*(inv[i+1]+inv[i+2]);
            if (i+2 < m) a[p] = inv[i+2];
            du[i] = -z[i]-r[i];
        }
        if (mu < 1e-14 && largest < 1e-9) break;
        SpChol *factor = spchol_factor(m,pattern,row,a);
        if (!factor) break;
        int ok = spchol_solve(factor,du) == 0;
        double ap = 1.0, ad = 1.0;
        if (ok) {
            for (int i = 0; i < m; i++) {
                dz[i] = -z[i]*(1.0+du[i]/u[i]);
                if (du[i] < 0.0) ap = fmin(ap,-u[i]/du[i]);
                if (dz[i] < 0.0) ad = fmin(ad,-z[i]/dz[i]);
            }
            double aff = 0.0;
            for (int i = 0; i < m; i++) aff += (u[i]+ap*du[i])*(z[i]+ad*dz[i]);
            double s = fmin(1.0,fmax(0.0,aff/(m*mu)));
            double centered = s*s*s*mu;
            for (int i = 0; i < m; i++) {
                cross[i] = (centered-du[i]*dz[i])/u[i]-z[i];
                du[i] = cross[i]-r[i];
            }
            ok = spchol_solve(factor,du) == 0;
        }
        spchol_free(factor);
        if (!ok) break;
        ap = ad = 1.0;
        for (int i = 0; i < m; i++) {
            dz[i] = cross[i]-z[i]*du[i]/u[i];
            if (du[i] < 0.0) ap = fmin(ap,-u[i]/du[i]);
            if (dz[i] < 0.0) ad = fmin(ad,-z[i]/dz[i]);
        }
        if (!(ap > 0.0 && ad > 0.0)) break;
        for (int i = 0; i < m; i++) {
            u[i] += (0.995*ap)*du[i];
            z[i] += (0.995*ad)*dz[i];
        }
    }
    free(pattern); free(work);
}

/* Inactive rows are knots. Between knots the active second differences
 * force a straight line. The weighted fit at the knots is tridiagonal. */
static int qp_fit_face(int n, const unsigned char *active, const double *target,
                       const double *inv, int *knots, double *x, double *price,
                       double *diag, double *off, double *rhs, int anchored)
{
    int count = 0;
    knots[count++] = 0;
    for (int i = 0; i < n-2; i++) if (!active[i]) knots[count++] = i+1;
    if (!anchored) knots[count++] = n-1;
    int last = knots[count-1];
    memset(diag,0,(size_t)count*sizeof(*diag));
    memset(off,0,(size_t)count*sizeof(*off));
    memset(rhs,0,(size_t)count*sizeof(*rhs));
    for (int j = 0; j+1 < count; j++) {
        int l = knots[j], r = knots[j+1];
        for (int k = l; k < r; k++) {
            double b = (double)(k-l)/(r-l), a = 1.0-b;
            double w = 1.0/inv[k], wt = w*target[k];
            diag[j] += w*a*a; off[j] += w*a*b; diag[j+1] += w*b*b;
            rhs[j] += a*wt; rhs[j+1] += b*wt;
        }
    }
    if (anchored) {
        /* Two fixed final coordinates determine the whole last segment. */
        double slope = target[n-1]-target[n-2];
        double value = last == n-2 ? target[last] : target[n-1]-(n-1-last)*slope;
        if (count > 1) {
            rhs[count-2] -= off[count-2]*value;
            off[count-2] = 0.0;
        }
        diag[count-1] = 1.0;
        rhs[count-1] = value;
        for (int j = last; j < n-2; j++) x[j] = target[n-1]-(n-1-j)*slope;
        x[n-2] = target[n-2];
        x[n-1] = target[n-1];
    } else {
        diag[count-1] += 1.0/inv[n-1];
        rhs[count-1] += target[n-1]/inv[n-1];
    }
    for (int i = 0; i < count; i++) {
        if (!(diag[i] > 0.0) || !isfinite(diag[i])) return 0;
        if (i+1 < count) {
            double l = off[i]/diag[i];
            diag[i+1] -= l*off[i];
            rhs[i+1] -= l*rhs[i];
        }
    }
    for (int i = count-1; i >= 0; i--)
        rhs[i] = (rhs[i]-(i+1 < count ? off[i]*rhs[i+1] : 0.0))/diag[i];

    memset(price,0,(size_t)(n-2)*sizeof(*price));
    x[last] = rhs[count-1];
    for (int j = 0; j+1 < count; j++) {
        int l = knots[j], r = knots[j+1];
        for (int k = l; k < r; k++) {
            double b = (double)(k-l)/(r-l);
            x[k] = (1.0-b)*rhs[j]+b*rhs[j+1];
        }
        /* Dirichlet solve for the row prices. The diagonal pivots of
         * tridiag(-1,2,-1) are (s+2)/(s+1), counting from s=0. */
        for (int k = l; k+1 < r; k++) {
            double f = (double)(k-l)/(k-l+1);
            price[k] = (target[k+1]-x[k+1])/inv[k+1] +
                (k > l ? f*price[k-1] : 0.0);
        }
        for (int k = r-2; k >= l; k--) {
            double f = (double)(k-l+1)/(k-l+2);
            price[k] = f*(price[k]+(k+2 < r ? price[k+1] : 0.0));
        }
    }
    if (anchored && last < n-2) {
        /* At the last free knot the preceding interval contributes
         * price[last-2]. Integrate stationarity up to the fixed endpoints. */
        long double slope = (x[last]-target[last])/inv[last];
        if (last >= 2) slope -= price[last-2];
        long double value = slope;
        price[last] = (double)value;
        for (int j = last+1; j < n-2; j++) {
            slope += (x[j]-target[j])/inv[j];
            value += slope;
            price[j] = (double)value;
        }
    }
    return 1;
}

static int qp_convex_fit(PRIMALtask_t t, int sense, int budget)
{
    int n = t->numvar, nr = t->numcon, m = n-2, solved = 0;
    if (n < 8 || nr < m || t->qt_n != n || budget < 4) return 0;
    int anchored = t->bkx[m] == PRIMAL_BK_FX && t->bkx[m+1] == PRIMAL_BK_FX;
    for (int j = 0; j < (anchored ? m : n); j++) {
        if (t->bkx[j] == PRIMAL_BK_FR) continue;
        /* A left lower bound can only pass the final check if the fit
         * without that bound also satisfies it. */
        if (!(anchored && j == 0 && t->bkx[j] == PRIMAL_BK_LO)) return 0;
    }
    for (int i = 0; i < nr; i++) {
        if (t->bkc[i] == PRIMAL_BK_FR) continue;
        if (!((t->bkc[i] == PRIMAL_BK_LO && t->blc[i] == 0.0) ||
              (t->bkc[i] == PRIMAL_BK_UP && t->buc[i] == 0.0))) return 0;
    }
    int *ids = malloc(((size_t)2*nr+2*(size_t)n)*sizeof(*ids));
    double *work = calloc((size_t)9*n+2*(size_t)nr,sizeof(*work));
    unsigned char *active = malloc((size_t)m*sizeof(*active));
    if (!ids || !work || !active) goto done;
    int *first = ids, *width = first+nr, *rows = width+nr, *knots = rows+n;
    double *coef = work, *dual = coef+nr, *inv = dual+nr, *target = inv+n;
    double *x = target+n, *u = x+n, *z = u+n, *price = z+n;
    double *diag = price+n, *off = diag+n, *rhs = off+n;
    memset(width,0,(size_t)nr*sizeof(*width));
    for (int i = 0; i < m; i++) rows[i] = -1;
    for (int k = 0; k < n; k++) {
        int j = t->qt_j[k];
        double d = sense*t->qt_v[k];
        if (t->qt_i[k] != j || inv[j] != 0.0 || !(d > 0.0) || !isfinite(d)) goto done;
        inv[j] = 1.0/d;
        target[j] = -sense*t->c[j]*inv[j];
        if (!(inv[j] > 0.0) || !isfinite(inv[j]) || !isfinite(target[j])) goto done;
    }
    for (int j = 0; j < n; j++) {
        const Col *col = &t->cols[j];
        for (int k = 0; k < col->nz; k++) {
            int i = col->sub[k];
            if (t->bkc[i] == PRIMAL_BK_FR) continue;
            double a = col->val[k];
            if (width[i] == 0) {
                if (j >= m || rows[j] >= 0 ||
                    !(t->bkc[i] == PRIMAL_BK_LO ? a > 0.0 : a < 0.0)) goto done;
                rows[j] = i;
                first[i] = j;
                coef[i] = a;
            } else if (width[i] >= 3 || j != first[i]+width[i] ||
                       a != (width[i] == 1 ? -2.0*coef[i] : coef[i])) goto done;
            width[i]++;
        }
    }
    for (int i = 0; i < m; i++) if (rows[i] < 0 || width[rows[i]] != 3) goto done;
    int seed = budget/2 < 60 ? budget/2 : 60;
    const double *seed_inv = inv;
    if (anchored) {
        memcpy(diag,inv,(size_t)n*sizeof(*diag));
        diag[m] = diag[m+1] = 0.0;
        target[m] = t->blx[m];
        target[m+1] = t->blx[m+1];
        seed_inv = diag;
    }
    qp_fit_seed(t,n,seed,target,seed_inv,x,u,z);
    for (int i = 0; i < m; i++) {
        active[i] = u[i] > z[i];
        if (!active[i]) u[i] = 0.0;
    }
    double tol = fmin(1e-9, fmin(t->tol_qo_pfeas,t->tol_qo_dfeas));
    for (int it = seed; it < budget; it++) {
        if (t->opt_deadline >= 0.0 && (double)clock() >= t->opt_deadline) break;
        if (!qp_fit_face(n,active,target,inv,knots,x,price,diag,off,rhs,anchored)) break;
        int leaving = -1;
        double step = 1.0;
        for (int i = 0; i < m; i++) if (active[i] && price[i] < -tol) {
            double a = u[i]/(u[i]-price[i]);
            if (a <= step) { step = a; leaving = i; }
        }
        if (leaving >= 0) {
            for (int i = 0; i < m; i++) u[i] = fmax(0.0,u[i]+step*(price[i]-u[i]));
            active[leaving] = 0;
            u[leaving] = 0.0;
            continue;
        }
        int entering = -1;
        double violation = tol;
        for (int i = 0; i < m; i++) {
            double value = -qp_second_diff(x,i)*fabs(coef[rows[i]]);
            if (!active[i] && value > violation) { violation = value; entering = i; }
            u[i] = fmax(0.0,price[i]);
        }
        if (entering >= 0) {
            active[entering] = 1;
            continue;
        }
        /* All row bounds are zero. Only fixed coordinates can add a
         * bound-price contribution to the dual objective on this face. */
        double p = 0.0, half_q = 0.0, comp = 0.0;
        for (int j = 0; j < n; j++) {
            double q = 0.5*x[j]/inv[j];
            p += x[j]*(sense*t->c[j]+q);
            half_q += x[j]*q;
        }
        for (int i = 0; i < m; i++) {
            comp = fmax(comp,fabs(u[i]*qp_second_diff(x,i)));
            dual[rows[i]] = -u[i]/coef[rows[i]];
        }
        double d = -half_q;
        if (anchored) {
            d += x[m]*(sense*t->c[m]+x[m]/inv[m]-u[m-2]+2.0*u[m-1]);
            d += x[m+1]*(sense*t->c[m+1]+x[m+1]/inv[m+1]-u[m-1]);
        }
        double gap_tol = fmin(1e-8,t->tol_qo_gap)*(1.0+fmax(fabs(p),fabs(d)));
        if (!(fabs(p-d) <= gap_tol && comp <= gap_tol) || !isfinite(gap_tol)) break;
        solved = qp_face_publish(t,sense,x,dual);
        break;
    }
done:
    free(ids); free(work); free(active);
    return solved;
}

/* The ordinary QP path handles any unrecognized shape or failed certificate. */
int qp_working_set(PRIMALtask_t t, int sense)
{
    int n = t->numvar, nr = t->numcon, eq = -1, upper = 0, other = 0;
    if (n < 2 || !t->presolve || t->presolve_level < 1 ||
        t->optimizer != PRIMAL_OPTIMIZER_FREE || t->has_warm || t->cbfn || t->progcb ||
        t->lower_obj_cut > -0.5*DBL_MAX ||
        t->upper_obj_cut < 0.5*DBL_MAX || t->intpnt_max_cor >= 0) return 0;
    int limit = iter_cap(t->max_iter_intpnt);
    if (limit <= 1) return 0;
    if (qp_convex_fit(t, sense, limit < 400 ? limit : 400)) {
        tlog(t, "optimal solution found (convex regression working set)\n");
        return 1;
    }
    if (qp_absolute_epigraph(t, sense, limit < 128 ? limit : 128)) {
        tlog(t, "optimal solution found (absolute-value QP splitting)\n");
        return 1;
    }
    if (qp_min_norm_equalities(t, sense, limit < 32 ? limit : 32)) {
        tlog(t, "optimal solution found (diagonal equality QP)\n");
        return 1;
    }
    if (qp_free_diagonal_rows(t, sense, limit < 128 ? limit : 128)) {
        tlog(t, "optimal solution found (diagonal QP with row separation)\n");
        return 1;
    }
    if (nr > 2*QP_FACE_MAX || t->optimizer_max_time >= 0.0) return 0;
    for (int i = 0; i < nr; i++) {
        if (t->bkc[i] == PRIMAL_BK_FR) continue;
        if (t->bkc[i] == PRIMAL_BK_FX && eq < 0) eq = i;
        else if (t->bkc[i] == PRIMAL_BK_UP) upper++;
        else other++;
    }
    int size = eq >= 0 ? n : upper;
    int ok = 0;
    if (n >= 8 && !other && size > 0 && size <= QP_FACE_MAX) {
        int budget = limit < 4*size ? limit : 4*size;
        if (eq >= 0 && !upper) ok = qp_simplex_primal(t, sense, eq, budget);
        else if (eq < 0) ok = qp_simplex_dual(t, sense, upper, budget);
    }
    if (ok) tlog(t, "optimal solution found (QP simplex working set)\n");
    else if (eq < 0 && n <= QP_DIAGONAL_MAX && nr <= 2*QP_FACE_MAX-n) {
        ok = qp_diagonal_inequalities(t, sense, limit);
        if (ok) tlog(t, "optimal solution found (diagonal QP working set)\n");
    }
    return ok;
}
