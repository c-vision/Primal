/*
 * PrimalSolver - a convex optimization solver in C99.
 * Copyright 2026 Gaetano Minardi
 * SPDX-License-Identifier: Apache-2.0
 */
#include "primal_priv.h"

enum { BATCH_VARS = 72, BATCH_ROWS = 160, BATCH_COSTS = 6, BATCH_BITS = 12 };

typedef struct {
    int head, scale, arg, first, second;
    double a, b, weight;
} BatchExp;

typedef struct {
    BatchExp cone;
    int fixed_row;
    double lag[2], offset[2];
} BatchCost;

typedef struct {
    int n, m, nbits, costs, obj, bits[BATCH_BITS], root[BATCH_VARS];
    double a[BATCH_ROWS][BATCH_VARS], lc[BATCH_ROWS], uc[BATCH_ROWS];
    double lx[BATCH_VARS], ux[BATCH_VARS], lo[BATCH_VARS], hi[BATCH_VARS];
    BatchCost cost[BATCH_COSTS];
    BatchExp time[2];
    double budget;
} BatchModel;

static int batch_live(PRIMALtask_t t) {
    return t->mip_deadline < 0.0 || (double)clock() < t->mip_deadline;
}

static int batch_root(BatchModel *p,int j) {
    while (j != p->root[j]) j = p->root[j];
    return j;
}

static int batch_row_cols(const BatchModel *p,int r,int *ids,int cap) {
    int count = 0;
    for (int j = 0; j < p->n; j++) if (p->a[r][j] != 0.0) {
        if (count == cap) return -1;
        ids[count++] = j;
    }
    return count;
}

static int batch_read(PRIMALtask_t t,BatchModel *p) {
    p->n = t->numvar; p->m = t->numcon; p->obj = -1;
    for (int j = 0; j < p->n; j++) {
        p->root[j] = j;
        p->lo[j] = -INFINITY; p->hi[j] = INFINITY;
        bound_range(t->bkx[j],t->blx[j],t->bux[j],&p->lx[j],&p->ux[j]);
        const Col *col = &t->cols[j];
        for (int k = 0; k < col->nz; k++) {
            double v = col->val[k], *a = &p->a[col->sub[k]][j];
            if (!isfinite(v) || fabs(v) > 1e9 || *a != 0.0) return 0;
            *a = v;
        }
        if (t->vartype[j] == PRIMAL_VAR_TYPE_INT || t->vartype[j] == PRIMAL_VAR_TYPE_INT_BIN) {
            if (p->nbits == BATCH_BITS) return 0;
            p->bits[p->nbits++] = j;
            if (t->vartype[j] == PRIMAL_VAR_TYPE_INT_BIN) {
                p->lx[j] = fmax(0.0,p->lx[j]);
                p->ux[j] = fmin(1.0,p->ux[j]);
            }
        } else if (t->vartype[j] != PRIMAL_VAR_TYPE_CONT) return 0;
        if (t->c[j] != 0.0) {
            if (p->obj >= 0 || t->c[j] != 1.0 || t->vartype[j] != PRIMAL_VAR_TYPE_CONT) return 0;
            p->obj = j;
        }
    }
    for (int r = 0; r < p->m; r++) {
        bound_range(t->bkc[r],t->blc[r],t->buc[r],&p->lc[r],&p->uc[r]);
        if (!(p->lc[r] <= p->uc[r])) return 0;
        int ids[2];
        if (p->lc[r] != 0.0 || p->uc[r] != 0.0 || batch_row_cols(p,r,ids,2) != 2)
            continue;
        int a = ids[0], b = ids[1];
        if (fabs(p->a[r][a]) == 1.0 && p->a[r][a] == -p->a[r][b] &&
            t->vartype[a] == PRIMAL_VAR_TYPE_CONT && t->vartype[b] == PRIMAL_VAR_TYPE_CONT)
            p->root[batch_root(p,b)] = batch_root(p,a);
    }
    if (p->obj < 0 || p->nbits == 0) return 0;
    for (int j = 0; j < p->n; j++) {
        int a = p->root[j] = batch_root(p,j);
        p->lo[a] = fmax(p->lo[a],p->lx[j]); p->hi[a] = fmin(p->hi[a],p->ux[j]);
    }
    p->obj = p->root[p->obj];
    for (int r = 0; r < p->m; r++) {
        double row[BATCH_VARS] = {0};
        for (int j = 0; j < p->n; j++) if (p->a[r][j] != 0.0) {
            double *v = &row[p->root[j]];
            if (*v != 0.0 && *v != -p->a[r][j]) return 0;
            *v += p->a[r][j];
        }
        memcpy(p->a[r],row,(size_t)p->n*sizeof(*row));
        int ids[1];
        if (batch_row_cols(p,r,ids,1) != 1 || fabs(row[ids[0]]) != 1.0) continue;
        int j = ids[0];
        double lo = row[j] > 0.0 ? p->lc[r] : -p->uc[r];
        double hi = row[j] > 0.0 ? p->uc[r] : -p->lc[r];
        p->lo[j] = fmax(lo,p->lo[j]); p->hi[j] = fmin(hi,p->hi[j]);
    }
    for (int k = 0; k < p->nbits; k++) {
        int j = p->bits[k];
        if (!(p->lo[j] >= 0.0 && p->hi[j] <= 1.0)) return 0;
    }
    return 1;
}

/* Return the exact equality arg = a*first + b*second. */
static int batch_arg(const BatchModel *p,BatchExp *q) {
    for (int r = 0; r < p->m; r++) {
        int ids[3];
        const double *row = p->a[r];
        if (p->lc[r] != 0.0 || p->uc[r] != 0.0 || fabs(row[q->arg]) != 1.0 ||
            batch_row_cols(p,r,ids,3) != 3) continue;
        int k = 0;
        for (int i = 0; i < 3; i++) if (ids[i] != q->arg) ids[k++] = ids[i];
        q->first = ids[0]; q->second = ids[1];
        q->a = -row[ids[0]]*row[q->arg]; q->b = -row[ids[1]]*row[q->arg];
        return 1;
    }
    return 0;
}

static void batch_swap(BatchExp *q) {
    int j = q->first; q->first = q->second; q->second = j;
    double v = q->a; q->a = q->b; q->b = v;
}

static int batch_choice_row(PRIMALtask_t t,const BatchModel *p,int choice) {
    for (int r = 0; r < p->m; r++) if (p->lc[r] == p->uc[r] && isfinite(p->lc[r]) &&
        fabs(p->a[r][choice]) == 1.0) {
        int other = 0, ok = 1;
        for (int j = 0; j < p->n; j++) if (j != choice && p->a[r][j] != 0.0) {
            if (t->vartype[j] != PRIMAL_VAR_TYPE_INT && t->vartype[j] != PRIMAL_VAR_TYPE_INT_BIN)
                ok = 0;
            else other++;
        }
        if (ok && other) return r;
    }
    return -1;
}

/* Tightest matching x - y >= b, or x + y >= b when sign is positive. */
static double batch_difference(const BatchModel *p,int x,int y,double sign) {
    double b = -INFINITY;
    for (int r = 0; r < p->m; r++) {
        const double *row = p->a[r];
        int ids[2];
        if (fabs(row[x]) != 1.0 || row[y] != sign*row[x] ||
            batch_row_cols(p,r,ids,2) != 2) continue;
        b = fmax(b,row[x] > 0.0 ? p->lc[r] : -p->uc[r]);
    }
    return b;
}

static int batch_pattern(PRIMALtask_t t,BatchModel *p) {
    int n = t->numcones;
    BatchExp cone[BATCH_COSTS+2] = {{0}};
    int head[BATCH_VARS] = {0};
    for (int k = 0; k < n; k++) {
        const int *m = t->cone_mem[k];
        if (t->cone_type[k] != PRIMAL_CT_PEXP || t->cone_nmem[k] != 3) return 0;
        BatchExp *q = &cone[k];
        q->head = p->root[m[0]]; q->scale = p->root[m[1]]; q->arg = p->root[m[2]];
        if (p->lo[q->scale] != 1.0 || p->hi[q->scale] != 1.0 || head[q->head] ||
            q->head == p->obj || !batch_arg(p,q)) return 0;
        head[q->head] = k+1;
    }
    int objrow = -1;
    for (int r = 0; r < p->m; r++) {
        const double *row = p->a[r];
        if (p->lc[r] != 0.0 || p->uc[r] != 0.0 || fabs(row[p->obj]) != 1.0) continue;
        int k = 0, count = 0;
        for (; k < p->n; k++) if (k != p->obj && row[k] != 0.0) {
            if (!head[k] || !(row[k]*row[p->obj] < 0.0)) break;
            count++;
        }
        if (k == p->n && count == n-2) { objrow = r; break; }
    }
    if (objrow < 0) return 0;
    int resources = 0;
    for (int k = 0; k < n; k++) {
        BatchExp *q = &cone[k];
        q->weight = -p->a[objrow][q->head]*p->a[objrow][p->obj];
        if (q->weight > 0.0) {
            BatchCost *cost = &p->cost[p->costs++];
            int r = batch_choice_row(t,p,q->second);
            if (r < 0) { batch_swap(q); r = batch_choice_row(t,p,q->second); }
            if (r < 0 || !(q->a > 0.0) || !(q->b > 0.0) ||
                !isfinite(p->lo[q->first]) || !isfinite(p->hi[q->first])) return 0;
            cost->fixed_row = r; cost->cone = *q;
        } else {
            if (q->a < 0.0) batch_swap(q);
            if (!(q->a > 0.0 && q->b < 0.0) || !isfinite(p->lo[q->second]) ||
                !isfinite(p->hi[q->second])) return 0;
            p->time[resources++] = *q;
        }
    }
    int h0 = p->time[0].head, h1 = p->time[1].head;
    for (int r = 0; r < p->m; r++) {
        int ids[2];
        double a = p->a[r][h0], b = p->a[r][h1];
        if (a*b <= 0.0 || batch_row_cols(p,r,ids,2) != 2) continue;
        double cap = a > 0.0 ? p->uc[r] : -p->lc[r];
        if (!(cap > 0.0 && isfinite(cap))) continue;
        p->time[0].weight = fabs(a); p->time[1].weight = fabs(b); p->budget = cap;
        break;
    }
    if (!(p->budget > 0.0)) return 0;
    unsigned char role[BATCH_VARS] = {0};
    role[p->obj] = 1;
    for (int k = 0; k < n; k++) {
        const BatchExp *q = &cone[k];
        int ids[4] = {q->head,q->arg,q->first,q->second};
        for (int i = 0; i < 4; i++) {
            int j = ids[i];
            if (role[j] || t->vartype[j] != PRIMAL_VAR_TYPE_CONT) return 0;
            role[j] = 1;
        }
    }
    for (int k = 0; k < n; k++)
        if (role[cone[k].scale] || t->vartype[cone[k].scale] != PRIMAL_VAR_TYPE_CONT) return 0;
    for (int k = 0; k < p->costs; k++) for (int l = 0; l < 2; l++) {
        BatchCost *cost = &p->cost[k];
        cost->lag[l] = batch_difference(p,cost->cone.first,p->time[l].second,-1.0);
        cost->offset[l] = batch_difference(p,p->time[l].first,cost->cone.second,1.0);
        if (!isfinite(cost->lag[l]) || !isfinite(cost->offset[l])) return 0;
    }
    return 1;
}

typedef struct {
    double value[BATCH_VARS], origin[2], budget, lo, hi;
} BatchChoice;

static int batch_binary_rows(PRIMALtask_t t,const BatchModel *p,const BatchChoice *w) {
    for (int r = 0; r < p->m; r++) {
        const double *row = p->a[r];
        double sum = 0.0, scale = 1.0;
        int j = 0;
        for (; j < p->n; j++) if (row[j] != 0.0) {
            if (t->vartype[j] == PRIMAL_VAR_TYPE_CONT) break;
            sum += row[j]*w->value[j]; scale += fabs(row[j]);
        }
        double err = 128.0*DBL_EPSILON*scale;
        if (j == p->n && (sum < p->lc[r]-err || sum > p->uc[r]+err)) return 0;
    }
    return 1;
}

/* Returns -1 for numerical uncertainty, 0 for an empty allocation and
 * 1 when the resource allocation is a closed interval. */
static int batch_interval(const BatchModel *p,BatchChoice *w) {
    double lo[2], hi[2];
    for (int k = 0; k < p->costs; k++) {
        const BatchCost *c = &p->cost[k];
        int r = c->fixed_row, j = c->cone.second;
        double value = p->lc[r];
        for (int i = 0; i < p->nbits; i++) {
            int bit = p->bits[i]; value -= p->a[r][bit]*w->value[bit];
        }
        value *= p->a[r][j];
        if (!isfinite(value) || fabs(value) > 32.0) return -1;
        if (value < p->lo[j]-1e-10 || value > p->hi[j]+1e-10) return 0;
        w->value[j] = value;
    }
    for (int l = 0; l < 2; l++) {
        const BatchExp *r = &p->time[l];
        double u = p->lo[r->first], upper = p->hi[r->second];
        for (int k = 0; k < p->costs; k++) {
            const BatchCost *c = &p->cost[k];
            u = fmax(u,c->offset[l]-w->value[c->cone.second]);
            upper = fmin(upper,p->hi[c->cone.first]-c->lag[l]);
        }
        if (!isfinite(u) || fabs(u) > 32.0 || fabs(upper) > 32.0 ||
            fabs(p->lo[r->second]) > 32.0) return -1;
        if (u > p->hi[r->first]+1e-10 || upper < p->lo[r->second]-1e-10) return 0;
        w->value[r->first] = u;
        w->origin[l] = r->a*u+log(r->weight);
        if (fabs(w->origin[l]+r->b*upper) > 32.0 ||
            fabs(w->origin[l]+r->b*p->lo[r->second]) > 32.0) return -1;
        lo[l] = exp(w->origin[l]+r->b*upper);
        hi[l] = exp(w->origin[l]+r->b*p->lo[r->second]);
        if (!(lo[l] > 0.0 && isfinite(hi[l]))) return -1;
    }
    w->budget = fmin(p->budget,hi[0]+hi[1]);
    w->lo = fmax(lo[0],w->budget-hi[1]);
    w->hi = fmin(hi[0],w->budget-lo[1]);
    double margin = 1024.0*DBL_EPSILON*(1.0+fabs(w->budget)+fabs(w->lo)+fabs(w->hi));
    if (w->lo > w->hi) return w->lo > w->hi+margin ? 0 : -1;
    if (!(w->lo > 0.0 && w->hi < w->budget)) return -1;
    return 1;
}

static double batch_eval(const BatchModel *p,BatchChoice *w,double y,double *slope,int lift) {
    double v[2], av[2] = {y,w->budget-y};
    for (int l = 0; l < 2; l++) {
        const BatchExp *e = &p->time[l];
        v[l] = (log(av[l])-w->origin[l])/e->b;
        if (lift) {
            w->value[e->second] = v[l];
            w->value[e->arg] = e->a*w->value[e->first]+e->b*v[l];
            w->value[e->scale] = 1.0;
            w->value[e->head] = exp(w->value[e->arg]);
        }
    }
    double objective = 0.0;
    *slope = 0.0;
    for (int k = 0; k < p->costs; k++) {
        const BatchCost *c = &p->cost[k]; const BatchExp *e = &c->cone;
        double x = p->lo[e->first], dx = 0.0;
        for (int l = 0; l < 2; l++) if (v[l]+c->lag[l] > x) {
            x = v[l]+c->lag[l];
            dx = (l == 0 ? 1.0 : -1.0)/(p->time[l].b*av[l]);
        }
        double arg = e->a*x+e->b*w->value[e->second];
        if (!isfinite(arg) || fabs(arg) > 32.0) return INFINITY;
        double h = exp(arg);
        objective += e->weight*h;
        *slope += e->weight*h*e->a*dx;
        if (lift) {
            w->value[e->first] = x; w->value[e->arg] = arg;
            w->value[e->scale] = 1.0; w->value[e->head] = h;
        }
    }
    if (lift) w->value[p->obj] = objective;
    return objective;
}

static int batch_optimize_choice(const BatchModel *p,BatchChoice *w,double *lower,double *value) {
    double a = w->lo, b = w->hi, fa, ga, fb, gb;
    fa = batch_eval(p,w,a,&ga,0);
    fb = batch_eval(p,w,b,&gb,0);
    if (!isfinite(fa) || !isfinite(fb) || !isfinite(ga) || !isfinite(gb)) return 0;
    if (ga >= 0.0) b = a;
    else if (gb <= 0.0) a = b;
    else for (int it = 0; it < 60; it++) {
        double mid = a+0.5*(b-a), g;
        if (mid == a || mid == b) break;
        double f = batch_eval(p,w,mid,&g,0);
        if (!isfinite(f) || !isfinite(g)) return 0;
        if (g > 0.0) { b = mid; fb = f; gb = g; }
        else { a = mid; fa = f; ga = g; }
    }
    /* Each tangent is a lower bound over the full interval, even at
     * an active-volume switch. Their upper envelope is piecewise linear. */
    double L = w->lo, U = w->hi;
    double low = fmin(fmax(fa+ga*(L-a),fb+gb*(L-b)),
                      fmax(fa+ga*(U-a),fb+gb*(U-b)));
    if (a == b) {
        double g;
        double f = batch_eval(p,w,a,&g,0);
        low = f+fmin(g*(L-a),g*(U-a));
    } else if (ga != gb) {
        double z = (fb-fa+ga*a-gb*b)/(ga-gb);
        if (z > L && z < U) low = fmin(low,fmax(fa+ga*(z-a),fb+gb*(z-b)));
    }
    double margin = 1024.0*DBL_EPSILON*(1.0+fabs(fa)+fabs(fb)+(fabs(ga)+fabs(gb))*(U-L));
    *lower = low-margin;
    double g;
    *value = batch_eval(p,w,a+0.5*(b-a),&g,1);
    return isfinite(*lower) && isfinite(*value);
}

int mip_batch_solve(PRIMALtask_t t) {
    if (t->numcones < 3 || t->numcones > BATCH_COSTS+2 ||
        t->numvar <= 0 || t->numvar > BATCH_VARS || t->numcon > BATCH_ROWS ||
        t->numbarvar || t->has_qobj || t->has_qcon || t->numsos ||
        t->cbfn || t->progcb || t->has_warm || !batch_live(t)) return 0;
    BatchModel p = {0};
    if (!batch_read(t,&p) || !batch_pattern(t,&p)) return 0;
    double best = INFINITY, bound = INFINITY, point[BATCH_VARS];
    unsigned count = 1u << p.nbits, work = 0;
    double tol = fmin(1e-8,fmin(t->mip_tol_feas,t->tol_co_pfeas));
    for (unsigned mask = 0; mask < count; mask++) {
        if (!batch_live(t)) return 0;
        BatchChoice w = {0};
        for (int i = 0; i < p.n; i++)
            if (p.lo[i] == p.hi[i] && isfinite(p.lo[i])) w.value[i] = p.lo[i];
        int ok = 1;
        for (int i = 0; i < p.nbits; i++) {
            int j = p.bits[i];
            double v = (mask >> i)&1u;
            if (v < p.lo[j] || v > p.hi[j]) { ok = 0; break; }
            w.value[j] = v;
        }
        if (!ok || !batch_binary_rows(t,&p,&w)) continue;
        if (++work > (unsigned)t->mip_max_nodes) return 0;
        int status = batch_interval(&p,&w);
        if (status < 0) return 0;
        if (!status) continue;
        double lower, value;
        if (!batch_optimize_choice(&p,&w,&lower,&value)) return 0;
        bound = fmin(bound,lower);
        if (value >= best) continue;
        double x[BATCH_VARS];
        for (int j = 0; j < p.n; j++) x[j] = w.value[p.root[j]];
        if (!mip_point_measures(t,p.lx,p.ux,p.lc,p.uc,x,tol,tol)) continue;
        best = value;
        memcpy(point,x,(size_t)p.n*sizeof(*point));
    }
    double tolerance = fmin(1e-8,fmin(t->mip_tol_rel_gap,t->tol_co_gap));
    if (!isfinite(best) || !isfinite(bound) || !isfinite(t->cfix+best) ||
        !isfinite(t->cfix+bound) || !batch_live(t) ||
        fabs(best-bound) > tolerance*(1.0+fabs(t->cfix+best))) return 0;
    memcpy(t->x,point,(size_t)p.n*sizeof(*point));
    t->pobj = t->cfix+best;
    t->dobj = t->cfix+bound;
    t->has_sol = 1;
    t->solsta = PRIMAL_SOL_STA_INTEGER_OPTIMAL;
    tlog(t,"MIP: two-resource exponential allocation certified\n");
    return 1;
}
