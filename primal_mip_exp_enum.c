/*
 * PrimalSolver - a convex optimization solver in C99.
 * Copyright 2026 Gaetano Minardi
 * SPDX-License-Identifier: Apache-2.0
 */
#include "primal_priv.h"

enum { ENUM_VARS = 64, ENUM_ROWS = 128, ENUM_NNZ = 24, ENUM_CONES = 8, ENUM_BITS = 10 };
enum { ENUM_REFINEMENTS = 18 };

typedef struct {
    int nz, col[ENUM_NNZ];
    double a[ENUM_NNZ], lo, hi;
} EnumRow;

typedef struct {
    EnumRow row[ENUM_ROWS];
    double lx[ENUM_VARS], ux[ENUM_VARS], lc[ENUM_ROWS], uc[ENUM_ROWS];
    int bit[ENUM_BITS], nbits;
} ExpEnum;

typedef struct {
    double lo[ENUM_VARS], hi[ENUM_VARS];
} EnumBox;

static double enum_overflow(double a, double b, double v, int up) {
    if (isfinite(a) && isfinite(b) && (up ? v == -INFINITY : v == INFINITY))
        return copysign(DBL_MAX,v);
    return v;
}

/* Outward-rounded interval endpoints. Exact unit coefficients and sums
 * preserve singleton values implied by equalities. */
static double enum_add(double a, double b, int up) {
    double v = a+b;
    if (!isfinite(v)) return enum_overflow(a,b,v,up);
    double z = v-a;
    double err = (a-(v-z))+(b-z);
    return (up ? err > 0.0 : err < 0.0) ? nextafter(v,up ? INFINITY : -INFINITY) : v;
}

static double enum_mul(double a, double b, int up) {
    if (a == 0.0 || b == 0.0) return 0.0;
    double v = a*b;
    if (!isfinite(v)) return enum_overflow(a,b,v,up);
    if (fabs(a) == 1.0 || fabs(b) == 1.0) return v;
    double err = fma(a,b,-v);
    return (fabs(v) < DBL_MIN || (up ? err > 0.0 : err < 0.0))
        ? nextafter(v,up ? INFINITY : -INFINITY) : v;
}

static double enum_div(double a, double b, int up) {
    double v = a/b;
    if (!isfinite(v)) return enum_overflow(a,b,v,up);
    if (a == 0.0 || fabs(b) == 1.0) return v;
    double err = fma(-v,b,a);
    if (b < 0.0) err = -err;
    return (fabs(v) < DBL_MIN || (up ? err > 0.0 : err < 0.0))
        ? nextafter(v,up ? INFINITY : -INFINITY) : v;
}

static void enum_range(const EnumRow *r, const EnumBox *b, int skip, double *lo, double *hi) {
    *lo = *hi = 0.0;
    for (int k = 0; k < r->nz; k++) if (k != skip) {
        int j = r->col[k]; double a = r->a[k];
        double l = enum_mul(a,a > 0.0 ? b->lo[j] : b->hi[j],0);
        double h = enum_mul(a,a > 0.0 ? b->hi[j] : b->lo[j],1);
        *lo = enum_add(*lo,l,0); *hi = enum_add(*hi,h,1);
    }
}

/* A positive exp head bounds its argument above. Widen transcendental
 * endpoints to cover rounding in libm. */
static double enum_transcend(double v, int up) {
    if (!isfinite(v)) return !up && v == INFINITY ? DBL_MAX : v;
    double delta = 16.0*DBL_EPSILON*fabs(v)+DBL_MIN;
    return nextafter(v+(up ? delta : -delta),up ? INFINITY : -INFINITY);
}

static int enum_box(PRIMALtask_t t, const ExpEnum *p, EnumBox *b) {
    for (int pass = 0; pass < 12; pass++) {
        int changed = 0;
        for (int i = 0; i < t->numcon; i++) {
            const EnumRow *r = &p->row[i];
            double lo, hi;
            enum_range(r,b,-1,&lo,&hi);
            if (lo > r->hi || hi < r->lo) return 0;
            for (int k = 0; k < r->nz; k++) {
                int j = r->col[k]; double a = r->a[k];
                if (b->lo[j] == b->hi[j]) continue;
                enum_range(r,b,k,&lo,&hi);
                double l = isfinite(r->lo) ? enum_add(r->lo,-hi,0) : -INFINITY;
                double u = isfinite(r->hi) ? enum_add(r->hi,-lo,1) : INFINITY;
                double nl = fmax(b->lo[j],enum_div(a > 0.0 ? l : u,a,0));
                double nu = fmin(b->hi[j],enum_div(a > 0.0 ? u : l,a,1));
                if (nl > nu) return 0;
                changed |= nl > b->lo[j] || nu < b->hi[j];
                b->lo[j] = nl; b->hi[j] = nu;
            }
        }
        for (int k = 0; k < t->numcones; k++) {
            const int *m = t->cone_mem[k];
            int h = m[0], u = m[1], v = m[2];
            if (b->lo[u] != 1.0 || b->hi[u] != 1.0) continue;
            if (b->hi[h] <= 0.0) return 0;
            double l = b->lo[v] == 0.0 ? 1.0 : enum_transcend(exp(b->lo[v]),0);
            double a = b->hi[h] == 1.0 ? 0.0 : enum_transcend(log(b->hi[h]),1);
            if (l > b->hi[h] || a < b->lo[v]) return 0;
            if (l > b->lo[h]) { b->lo[h] = l; changed = 1; }
            if (a < b->hi[v]) { b->hi[v] = a; changed = 1; }
        }
        if (!changed) break;
    }
    return 1;
}

static int enum_read(PRIMALtask_t t, ExpEnum *p, EnumBox *b) {
    for (int i = 0; i < t->numcon; i++) {
        EnumRow *r = &p->row[i];
        bound_range(t->bkc[i],t->blc[i],t->buc[i],&r->lo,&r->hi);
        p->lc[i] = r->lo; p->uc[i] = r->hi;
        if (!(r->lo <= r->hi) || r->lo > 1e9 || r->hi < -1e9) return 0;
    }
    for (int j = 0; j < t->numvar; j++) {
        int vt = t->vartype[j];
        if (!isfinite(t->c[j]) || fabs(t->c[j]) > 1e6) return 0;
        bound_range(t->bkx[j],t->blx[j],t->bux[j],&p->lx[j],&p->ux[j]);
        if (vt == PRIMAL_VAR_TYPE_INT || vt == PRIMAL_VAR_TYPE_INT_BIN) {
            if (p->nbits == ENUM_BITS) return 0;
            p->bit[p->nbits++] = j;
            if (vt == PRIMAL_VAR_TYPE_INT_BIN) {
                p->lx[j] = fmax(p->lx[j],0.0);
                p->ux[j] = fmin(p->ux[j],1.0);
            }
        } else if (vt != PRIMAL_VAR_TYPE_CONT) return 0;
        if (!(p->lx[j] <= p->ux[j]) || p->lx[j] > 1e9 || p->ux[j] < -1e9) return 0;
        const Col *col = &t->cols[j];
        for (int k = 0; k < col->nz; k++) {
            EnumRow *r = &p->row[col->sub[k]];
            double a = col->val[k];
            if (a == 0.0) continue;
            if (r->nz == ENUM_NNZ || !isfinite(a) || fabs(a) > 1e6 || fabs(a) < 1e-12 ||
                (r->nz && r->col[r->nz-1] == j)) return 0;
            r->col[r->nz] = j; r->a[r->nz++] = a;
        }
    }
    for (int k = 0; k < t->numcones; k++)
        if (t->cone_type[k] != PRIMAL_CT_PEXP || t->cone_nmem[k] != 3) return 0;
    memcpy(b->lo,p->lx,sizeof(b->lo)); memcpy(b->hi,p->ux,sizeof(b->hi));
    if (!p->nbits || !enum_box(t,p,b)) return 0;
    for (int k = 0; k < t->numcones; k++) {
        int u = t->cone_mem[k][1];
        if (b->lo[u] != 1.0 || b->hi[u] != 1.0) return 0;
    }
    for (int k = 0; k < p->nbits; k++) {
        int j = p->bit[k];
        if (!(b->lo[j] > -1.0 && b->hi[j] < 2.0)) return 0;
    }
    return 1;
}

/* Any row multipliers with finite support give a valid lower bound, even
 * with a nonzero reduced-cost residual. Minimize that residual over the
 * propagated box, using outward endpoints in both terms. */
static double enum_bound(PRIMALtask_t lp, const EnumBox *b, const double *y, int ray) {
    double bound = ray ? 0.0 : lp->cfix;
    double weight[ENUM_ROWS+(3+ENUM_REFINEMENTS)*ENUM_CONES];
    for (int i = 0; i < lp->numcon; i++) {
        double lo, hi;
        bound_range(lp->bkc[i],lp->blc[i],lp->buc[i],&lo,&hi);
        double yi = ray ? -y[i] : y[i], end = yi > 0.0 ? hi : lo;
        if (!isfinite(yi) || !isfinite(end)) yi = 0.0;
        weight[i] = yi;
        bound = enum_add(bound,enum_mul(-yi,end,0),0);
    }
    for (int j = 0; j < lp->numvar; j++) {
        double lo = ray ? 0.0 : lp->c[j], hi = lo;
        const Col *col = &lp->cols[j];
        for (int k = 0; k < col->nz; k++) {
            double yi = weight[col->sub[k]], a = col->val[k];
            lo = enum_add(lo,enum_mul(a,yi,0),0);
            hi = enum_add(hi,enum_mul(a,yi,1),1);
        }
        bound = enum_add(bound,fmin(enum_mul(lo,lo > 0.0 ? b->lo[j] : b->hi[j],0),
                                    enum_mul(hi,hi > 0.0 ? b->lo[j] : b->hi[j],0)),0);
    }
    return isfinite(bound) ? bound : -INFINITY;
}

static int enum_tangent(PRIMALtask_t lp, int h, int v, double z) {
    double d = exp(z);
    /* Define the tangent from the rounded positive slope d, then round
     * down its intercept d(1-log(d)) before adding it. */
    double c = enum_mul(d,enum_add(1.0,-enum_transcend(log(d),1),0),0);
    int r = lp->numcon;
    return isfinite(c) && PRIMAL_appendcons(lp,1) == 0 &&
           PRIMAL_putarow(lp,r,2,(int[]){h,v},(double[]){1.0,-d}) == 0 &&
           PRIMAL_putconbound(lp,r,PRIMAL_BK_LO,c,0.0) == 0;
}

static int enum_master(PRIMALtask_t t, const ExpEnum *p, const EnumBox *b, PRIMALtask_t lp,
                       int *active) {
    lp->optimizer = PRIMAL_OPTIMIZER_PRIMAL_SIMPLEX;
    lp->num_threads = 1;
    lp->scaling = 0;
    if (PRIMAL_appendvars(lp,t->numvar) || PRIMAL_putcslice(lp,0,t->numvar,t->c) ||
        PRIMAL_putcfix(lp,t->cfix)) return 0;
    for (int j = 0; j < t->numvar; j++) {
        double l = b->lo[j], u = b->hi[j];
        if (!(l >= -1e9 && u <= 1e9)) return 0;
        PRIMALboundkeye key = l == u ? PRIMAL_BK_FX : PRIMAL_BK_RA;
        if (PRIMAL_putvarbound(lp,j,key,l,u)) return 0;
    }
    for (int i = 0; i < t->numcon; i++) {
        const EnumRow *r = &p->row[i];
        double lo, hi;
        enum_range(r,b,-1,&lo,&hi);
        if (lo >= r->lo-1e-12 && hi <= r->hi+1e-12) continue;
        int k = lp->numcon;
        if (PRIMAL_appendcons(lp,1) || PRIMAL_putarow(lp,k,r->nz,r->col,r->a) ||
            PRIMAL_putconbound(lp,k,t->bkc[i],t->blc[i],t->buc[i])) return 0;
    }
    for (int k = 0; k < t->numcones; k++) {
        const int *m = t->cone_mem[k];
        int h = m[0], v = m[2];
        if (b->hi[h]-b->lo[h] <= 1e-12 || b->hi[v]-b->lo[v] <= 1e-12) continue;
        double l = b->lo[v], u = b->hi[v];
        if (!(l >= -32.0 && u <= 32.0)) return 0;
        active[k] = 1;
        if (!enum_tangent(lp,h,v,l) || !enum_tangent(lp,h,v,u) ||
            !enum_tangent(lp,h,v,l+0.5*(u-l))) return 0;
    }
    return 1;
}

static int enum_feasible(PRIMALtask_t t,const ExpEnum *p,const double *x,double tol) {
    for (int j = 0; j < t->numvar; j++) if (!isfinite(x[j])) return 0;
    for (int k = 0; k < t->numcones; k++) {
        const int *m = t->cone_mem[k];
        double u = x[m[1]];
        if (!(u > 0.0) || !(u*exp(x[m[2]]/u)-x[m[0]] <= tol)) return 0;
    }
    return mip_point_measures(t,p->lx,p->ux,p->lc,p->uc,x,tol,tol);
}

static int enum_live(PRIMALtask_t t, clock_t stop) {
    clock_t now = clock();
    return now < stop && (t->mip_deadline < 0.0 || (double)now < t->mip_deadline);
}

static int enum_prune(double lower, double best, double tol) {
    return isfinite(best) && lower >= best-tol*(1.0+fabs(best));
}

/* Try a bounded sublevel when interval propagation leaves free variables.
 * The cutoff is also a lower bound for every point omitted by the sublevel. */
static double enum_cutoff(PRIMALtask_t t, EnumBox *b, double best) {
    int obj = -1, finite_box = 1;
    for (int j = 0; j < t->numvar; j++) {
        finite_box &= isfinite(b->lo[j]) && isfinite(b->hi[j]);
        if (t->c[j] != 0.0) {
            if (obj >= 0 || t->c[j] != 1.0) return INFINITY;
            obj = j;
        }
    }
    if (finite_box || obj < 0 || !isfinite(b->lo[obj])) return INFINITY;
    double u = isfinite(best) ? enum_add(best,-t->cfix,1) : 2.0*(1.0+fabs(b->lo[obj]));
    if (!(u <= 1e9 && u < b->hi[obj])) return INFINITY;
    b->hi[obj] = u;
    return enum_add(t->cfix,u,0);
}

static double enum_leaf(PRIMALtask_t t, PRIMALenv_t env, const ExpEnum *p, const EnumBox *b,
                        double *best, double *point, double ftol, double gtol,
                        double lower, int iters, clock_t stop) {
    PRIMALtask_t lp = NULL;
    int active[ENUM_CONES] = {0};
    if (PRIMAL_maketask(env,0,t->numvar,&lp)) return lower;
    if (enum_master(t,p,b,lp,active)) for (int it = 0; it < iters && enum_live(t,stop); it++) {
        int rc = PRIMAL_optimize(lp);
        if (rc == PRIMAL_RES_ERR_INFEASIBLE && lp->has_dray) {
            if (enum_bound(lp,b,lp->dray,1) > 0.0) lower = INFINITY;
            break;
        }
        if (rc != PRIMAL_RES_OK || lp->solsta != PRIMAL_SOL_STA_OPTIMAL) break;
        lower = fmax(lower,enum_bound(lp,b,lp->y,0));
        if (isfinite(lp->pobj) && lp->pobj < *best && enum_feasible(t,p,lp->x,ftol)) {
            *best = lp->pobj;
            memcpy(point,lp->x,(size_t)t->numvar*sizeof(*point));
        }
        if (enum_prune(lower,*best,gtol) || it+1 == iters) break;
        int cuts = 0, ok = 1;
        for (int k = 0; k < t->numcones; k++) if (active[k]) {
            const int *m = t->cone_mem[k]; double z = lp->x[m[2]];
            if (exp(z)-lp->x[m[0]] > 0.25*ftol) {
                ok &= enum_tangent(lp,m[0],m[2],z);
                cuts++;
            }
        }
        if (!ok || !cuts) break;
    }
    PRIMAL_deletetask(&lp);
    return lower;
}

int mip_exp_enum_solve(PRIMALtask_t t) {
    if (t->numcones < 2 || t->numcones > ENUM_CONES || t->numvar <= 0 ||
        t->numvar > ENUM_VARS || t->numcon > ENUM_ROWS || t->numbarvar ||
        t->has_qobj || t->has_qcon || t->numsos || t->cbfn || t->progcb ||
        t->has_warm || !isfinite(t->cfix)) return 0;
    clock_t stop = clock() + CLOCKS_PER_SEC/20;
    ExpEnum p = {0}; EnumBox root;
    if (!enum_read(t,&p,&root)) return 0;
    PRIMALenv_t env = NULL;
    if (PRIMAL_makeenv(&env,NULL)) return 0;
    double best = INFINITY, point[ENUM_VARS], bounds[1 << ENUM_BITS];
    double ftol = fmin(1e-8,fmin(t->mip_tol_feas,t->tol_co_pfeas));
    double gtol = fmin(1e-8,fmin(t->mip_tol_rel_gap,t->tol_co_gap));
    int count = 1 << p.nbits, work = 0;
    for (int mask = 0; mask < count; mask++) bounds[mask] = -INFINITY;
    for (int pass = 0; pass < 2; pass++) for (int mask = count-1; mask >= 0; mask--) {
        if (!enum_live(t,stop)) goto done;
        if (bounds[mask] == INFINITY || enum_prune(bounds[mask],best,gtol)) continue;
        EnumBox b = root; int valid = 1;
        for (int k = 0; k < p.nbits; k++) {
            int j = p.bit[k]; double v = (mask >> k) & 1;
            valid &= v >= b.lo[j] && v <= b.hi[j];
            b.lo[j] = b.hi[j] = v;
        }
        if (!valid || !enum_box(t,&p,&b)) { bounds[mask] = INFINITY; continue; }
        if (++work > t->mip_max_nodes) goto done;
        double lower = t->cfix;
        for (int j = 0; j < t->numvar; j++)
            lower = enum_add(lower,enum_mul(t->c[j],t->c[j] > 0.0 ? b.lo[j] : b.hi[j],0),0);
        bounds[mask] = fmax(bounds[mask],lower);
        if (!enum_prune(bounds[mask],best,gtol)) {
            double cap = enum_cutoff(t,&b,best);
            double sublevel = INFINITY;
            if (!isfinite(cap) || enum_box(t,&p,&b))
                sublevel = enum_leaf(t,env,&p,&b,&best,point,ftol,gtol,bounds[mask],
                                     pass ? ENUM_REFINEMENTS : 1,stop);
            bounds[mask] = fmax(bounds[mask],fmin(cap,sublevel));
        }
    }
done:
    PRIMAL_deleteenv(&env);
    double bound = INFINITY;
    for (int mask = 0; mask < count; mask++) bound = fmin(bound,bounds[mask]);
    if (!isfinite(best) || !isfinite(bound) ||
        (t->mip_deadline >= 0.0 && (double)clock() >= t->mip_deadline) ||
        !enum_prune(bound,best,gtol) || bound > best+gtol*(1.0+fabs(best))) return 0;
    memcpy(t->x,point,(size_t)t->numvar*sizeof(*point));
    t->pobj = best; t->dobj = bound; t->has_sol = 1;
    t->solsta = PRIMAL_SOL_STA_INTEGER_OPTIMAL;
    tlog(t,"MIP: unit exponential enumeration certified\n");
    return 1;
}
