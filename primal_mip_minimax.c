/*
 * PrimalSolver - a convex optimization solver in C99.
 * Copyright 2026 Gaetano Minardi
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdint.h>
#include "primal_priv.h"

enum { MINIMAX_ROWS = 32, MINIMAX_BINARIES = 63, MINIMAX_INPUT_ROWS = 3*MINIMAX_ROWS+1 };

typedef struct {
    int m, n, epigraph, max_weight;
    int binary[MINIMAX_BINARIES];
    int weight[MINIMAX_BINARIES][MINIMAX_ROWS];
    int rhs[MINIMAX_ROWS], positive[MINIMAX_ROWS], negative[MINIMAX_ROWS];
} MinimaxModel;

static int zero_lower(PRIMALtask_t t, int j) {
    return t->bkx[j] == PRIMAL_BK_LO && t->blx[j] == 0.0;
}

/* Recognize t >= p_i,q_i and A_i x - p_i + q_i = b_i, where
 * p_i and q_i are private nonnegative slacks and x is binary. */
static int minimax_extract(PRIMALtask_t t, MinimaxModel *m) {
    int nr = t->numcon, nv = t->numvar;
    if (nr < 12 || nr > MINIMAX_INPUT_ROWS ||
        nv > MINIMAX_BINARIES + 2*MINIMAX_ROWS + 1)
        return 0;

    int equation[MINIMAX_INPUT_ROWS], abs_sum[MINIMAX_ROWS], caps_count = 0;
    for (int i = 0; i < nr; i++) {
        equation[i] = -1;
        if (t->bkc[i] == PRIMAL_BK_FX) {
            double rhs = t->blc[i];
            if (m->m >= MINIMAX_ROWS || !(rhs > 0.0 && rhs <= 8191.0) || rhs != floor(rhs))
                return 0;
            equation[i] = m->m;
            m->positive[m->m] = m->negative[m->m] = -1;
            abs_sum[m->m] = m->rhs[m->m] = (int)rhs;
            m->m++;
        } else if (t->bkc[i] != PRIMAL_BK_FR) {
            if (t->bkc[i] != PRIMAL_BK_LO || t->blc[i] != 0.0) return 0;
            caps_count++;
        }
    }
    if (m->m < 4 || caps_count != 2*m->m) return 0;

    m->epigraph = -1;
    unsigned char caps[MINIMAX_INPUT_ROWS] = {0};
    for (int j = 0; j < nv; j++) {
        const Col *col = &t->cols[j];
        if (t->c[j] != 0.0) {
            if (m->epigraph >= 0 || !(t->c[j] > 0.0) || !isfinite(t->c[j]) ||
                t->vartype[j] != PRIMAL_VAR_TYPE_CONT || !zero_lower(t,j) ||
                col->nz != 2*m->m)
                return 0;
            m->epigraph = j;
            for (int k = 0; k < col->nz; k++) {
                int i = col->sub[k];
                if (equation[i] >= 0 || col->val[k] != 1.0) return 0;
                caps[i] |= 1;
            }
        } else if (t->vartype[j] == PRIMAL_VAR_TYPE_INT ||
                   t->vartype[j] == PRIMAL_VAR_TYPE_INT_BIN) {
            double lo, hi;
            bound_range(t->bkx[j],t->blx[j],t->bux[j],&lo,&hi);
            if (lo != 0.0 || hi != 1.0 || col->nz != m->m || m->n >= MINIMAX_BINARIES)
                return 0;
            m->binary[m->n] = j;
            for (int k = 0; k < col->nz; k++) {
                int i = equation[col->sub[k]];
                double value = col->val[k];
                if (i < 0 || !(value > 0.0 && value <= 8191.0) || value != floor(value))
                    return 0;
                int a = (int)value;
                m->weight[m->n][i] = a;
                abs_sum[i] += a;
                if (abs_sum[i] > 8191) return 0;
                if (a > m->max_weight) m->max_weight = a;
            }
            m->n++;
        } else {
            if (t->vartype[j] != PRIMAL_VAR_TYPE_CONT || !zero_lower(t,j) || col->nz != 2)
                return 0;
            int k = equation[col->sub[0]] >= 0 ? 0 : 1;
            int i = equation[col->sub[k]], cap = col->sub[1-k];
            if (i < 0 || equation[cap] >= 0 || col->val[1-k] != -1.0 || (caps[cap] & 2))
                return 0;
            int *slack = col->val[k] == -1.0 ? m->positive : m->negative;
            if (fabs(col->val[k]) != 1.0 || slack[i] >= 0) return 0;
            slack[i] = j;
            caps[cap] |= 2;
        }
    }
    if (m->epigraph < 0 || m->n < 32) return 0;
    for (int i = 0; i < nr; i++)
        if (t->bkc[i] == PRIMAL_BK_LO && caps[i] != 3) return 0;
    for (int i = 0; i < m->m; i++)
        if (m->positive[i] < 0 || m->negative[i] < 0) return 0;
    return 1;
}

static uint32_t minimax_random(uint32_t *rng) {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 17;
    *rng ^= *rng << 5;
    return *rng;
}

static int minimax_loss(const int *residual, int m, int radius) {
    int loss = 0;
    for (int i = 0; i < m; i++) {
        int excess = abs(residual[i]) - radius;
        if (excess > 0) loss += excess*excess;
    }
    return loss;
}

static int minimax_radius(const int *residual, int m) {
    int radius = 0;
    for (int i = 0; i < m; i++)
        if (abs(residual[i]) > radius) radius = abs(residual[i]);
    return radius;
}

/* Exchanges one selected and one unselected binary at a time. Restart at
 * nearby cardinalities estimated from the average weight and right-hand side. */
static uint64_t minimax_search(const MinimaxModel *m, double deadline) {
    int weight_sum = 0, rhs_sum = 0;
    for (int i = 0; i < m->m; i++) rhs_sum += m->rhs[i];
    for (int j = 0; j < m->n; j++)
        for (int i = 0; i < m->m; i++) weight_sum += m->weight[j][i];
    int cardinality = (int)floor((double)m->n*rhs_sum/weight_sum + 0.5);
    if (cardinality <= 1 || cardinality >= m->n-1) return 0;

    uint32_t rng = 27012026;
    uint64_t best = 0;
    int radius = 8192, aim = (m->max_weight+2)/4;
    double start_temperature = 2.0*(aim+1)*(aim+1);
    for (int restart = 0; restart < 750 && (double)clock() < deadline; restart++) {
        int count = cardinality - 1 + restart%3;
        int residual[MINIMAX_ROWS], trial[MINIMAX_ROWS];
        uint64_t selected = 0;
        for (int i = 0; i < m->m; i++) residual[i] = -m->rhs[i];
        for (int k = 0; k < count; k++) {
            int j;
            do { j = (int)(minimax_random(&rng) % (unsigned)m->n); }
            while (selected & (UINT64_C(1) << j));
            selected |= UINT64_C(1) << j;
            for (int i = 0; i < m->m; i++) residual[i] += m->weight[j][i];
        }

        int score = minimax_loss(residual,m->m,aim);
        double temperature = start_temperature;
        for (int step = 0; step < 75000; step++) {
            int j, k;
            do { j = (int)(minimax_random(&rng) % (unsigned)m->n); }
            while (!(selected & (UINT64_C(1) << j)));
            do { k = (int)(minimax_random(&rng) % (unsigned)m->n); }
            while (selected & (UINT64_C(1) << k));
            for (int i = 0; i < m->m; i++)
                trial[i] = residual[i] - m->weight[j][i] + m->weight[k][i];
            int candidate = minimax_loss(trial,m->m,aim);
            if (candidate < score ||
                (minimax_random(&rng)+1.0)/4294967296.0 < exp((score-candidate)/temperature)) {
                score = candidate;
                selected ^= (UINT64_C(1) << j) | (UINT64_C(1) << k);
                memcpy(residual,trial,(size_t)m->m*sizeof(*residual));
                int actual = minimax_radius(residual,m->m);
                if (actual < radius) {
                    best = selected;
                    radius = actual;
                    if (radius == 0) return best;
                    if (radius <= aim) {
                        aim = radius - 1;
                        score = minimax_loss(residual,m->m,aim);
                    }
                }
            }
            temperature *= 0.9999;
            if (temperature < start_temperature/90.0) temperature = start_temperature/90.0;
        }
    }
    return best;
}

enum {
    MINIMAX_LP_ROWS = 2*(MINIMAX_ROWS+1+MINIMAX_BINARIES),
    MINIMAX_LP_COLS = MINIMAX_BINARIES+MINIMAX_LP_ROWS,
    MINIMAX_PROBES = 5
};

typedef struct {
    double value[(MINIMAX_LP_ROWS+1)*(MINIMAX_BINARIES+1)];
    int basic[MINIMAX_LP_ROWS], nonbasic[MINIMAX_BINARIES];
} MinimaxDictionary;

typedef struct {
    PRIMALtask_t task;
    const MinimaxModel *model;
    int rows, cols, stride, radius, cardinality, nodes;
    double rhs[MINIMAX_LP_ROWS];
    double *a, *tableau;
    MinimaxDictionary *path;
    double deadline;
} MinimaxProof;

/* The rows have private slacks. Even rows are upper bounds and odd
 * rows are lower bounds, represented by A*x-s=rhs. Changing a binary
 * bound changes only its RHS, so the parent basis stays dual feasible. */
static void minimax_proof_matrix(MinimaxProof *p) {
    const MinimaxModel *m = p->model;
    int rows = p->rows, cols = p->cols;
    memset(p->a,0,(size_t)rows*cols*sizeof(*p->a));
    memset(p->rhs,0,(size_t)rows*sizeof(*p->rhs));
    for (int i = 0; i <= m->m; i++) {
        int upper = 2*i, lower = upper+1;
        p->rhs[upper] = i < m->m ? m->rhs[i]+p->radius : m->n;
        p->rhs[lower] = i < m->m ? fmax(0,m->rhs[i]-p->radius) : 0;
        for (int j = 0; j < m->n; j++) {
            double weight = i < m->m ? m->weight[j][i] : 1;
            p->a[(size_t)upper*cols+j] = p->a[(size_t)lower*cols+j] = weight;
        }
        p->a[(size_t)upper*cols+m->n+upper] = 1.0;
        p->a[(size_t)lower*cols+m->n+lower] = -1.0;
    }
    for (int j = 0; j < m->n; j++) {
        int upper = 2*(m->m+1+j), lower = upper+1;
        p->rhs[upper] = 1.0;
        p->a[(size_t)upper*cols+j] = 1.0;
        p->a[(size_t)lower*cols+j] = -1.0;
        p->a[(size_t)upper*cols+m->n+upper] = 1.0;
        p->a[(size_t)lower*cols+m->n+lower] = 1.0;
    }
}

/* Support-function certificate from the original integer residual sums.
 * Project the multiplier signs onto their valid sides. Account for all
 * reduced costs by minimizing them over the current binary box. */
static double minimax_support(const MinimaxProof *p, const double *y,
                              uint64_t ones, uint64_t zeros, const double *cost) {
    const MinimaxModel *m = p->model;
    double weights[MINIMAX_ROWS+1], magnitude = 1.0, sum = 0.0;
    for (int i = 0; i <= m->m; i++) {
        double upper = fmin(0.0,y[2*i]), lower = fmax(0.0,y[2*i+1]);
        if (!isfinite(y[2*i]) || !isfinite(y[2*i+1])) return -INFINITY;
        weights[i] = upper+lower;
        double a = upper*p->rhs[2*i], b = lower*p->rhs[2*i+1];
        sum += a+b;
        magnitude += fabs(a)+fabs(b);
    }
    for (int j = 0; j < m->n; j++) {
        double c = cost ? cost[j] : 0.0, reduced = c-weights[m->m];
        double scale = fabs(c)+fabs(weights[m->m]);
        for (int i = 0; i < m->m; i++) {
            double term = weights[i]*m->weight[j][i];
            reduced -= term;
            scale += fabs(term);
        }
        uint64_t bit = UINT64_C(1)<<j;
        if ((ones&bit) || (!(zeros&bit) && reduced < 0.0)) sum += reduced;
        magnitude += scale;
    }
    return sum-512.0*DBL_EPSILON*magnitude;
}

/* A tableau row is a combination of the initial equality rows. Its
 * coefficients on their private slacks give the combination directly. */
static int minimax_separates(const MinimaxProof *p, const MinimaxDictionary *d,
                             int row, uint64_t ones, uint64_t zeros) {
    int n = p->model->n, limit = 2*(p->model->m+1);
    double y[2*(MINIMAX_ROWS+1)] = {0};
    int j = d->basic[row]-n;
    if (j >= 0 && j < limit) y[j] = j%2 ? 1.0 : -1.0;
    for (int k = 0; k < n; k++) {
        j = d->nonbasic[k]-n;
        if (j >= 0 && j < limit) {
            double coefficient = d->value[(size_t)row*p->stride+k];
            y[j] = j%2 ? coefficient : -coefficient;
        }
    }
    return minimax_support(p,y,ones,zeros,NULL) > 0.0;
}

static int minimax_root(MinimaxProof *p, const double *cost, double *dual) {
    int rows = p->rows, cols = p->cols, n = p->model->n;
    int basis[MINIMAX_LP_ROWS], used[MINIMAX_LP_COLS] = {0};
    double x[MINIMAX_LP_COLS];
    if (simplex_solve_std_tab(p->a,rows,cols,p->rhs,cost,10000,x,dual,NULL,NULL,
                              basis,p->tableau)) return 0;
    MinimaxDictionary *d = p->path;
    for (int i = 0; i < rows; i++) {
        if (basis[i] >= cols || basis[i] < 0) return 0;
        d->basic[i] = basis[i];
        used[basis[i]] = 1;
    }
    int count = 0, wide = cols+rows+1;
    for (int j = 0; j < cols; j++) if (!used[j]) d->nonbasic[count++] = j;
    if (count != n) return 0;
    for (int i = 0; i <= rows; i++) {
        double *dst = d->value+(size_t)i*p->stride;
        const double *src = p->tableau+(size_t)i*wide;
        for (int j = 0; j < n; j++) dst[j] = src[d->nonbasic[j]];
        dst[n] = src[wide-1];
    }
    return 1;
}

static void minimax_branch_rhs(const MinimaxProof *p, const MinimaxDictionary *s,
                               MinimaxDictionary *d, int variable, int value) {
    int n = p->model->n, stride = p->stride;
    int slack = n+2*(p->model->m+1+variable)+value;
    memcpy(d->value,s->value,(size_t)(p->rows+1)*stride*sizeof(*d->value));
    memcpy(d->basic,s->basic,(size_t)p->rows*sizeof(*d->basic));
    memcpy(d->nonbasic,s->nonbasic,(size_t)n*sizeof(*d->nonbasic));
    for (int i = 0; i < p->rows; i++) if (d->basic[i] == slack) {
        d->value[(size_t)i*stride+n] -= 1.0;
        return;
    }
    for (int j = 0; j < n; j++) if (d->nonbasic[j] == slack) {
        for (int i = 0; i <= p->rows; i++) {
            double *row = d->value+(size_t)i*stride;
            row[n] -= row[j];
        }
        return;
    }
}

/* Dual simplex on the nonbasic columns of the current dictionary.
 * 0 means a usable relaxation, 1 means a measured certificate, and
 * -1 returns the solve to the general MIP path. */
static int minimax_reoptimize(const MinimaxProof *p, MinimaxDictionary *d,
                              uint64_t ones, uint64_t zeros) {
    int n = p->model->n, stride = p->stride;
    for (int step = 0; step < 300; step++) {
        int leaving = -1;
        double lowest = -1e-8;
        for (int i = 0; i < p->rows; i++) {
            double rhs = d->value[(size_t)i*stride+n];
            if (rhs < lowest) { lowest = rhs; leaving = i; }
        }
        if (leaving < 0) return 0;
        double *row = d->value+(size_t)leaving*stride;
        const double *red = d->value+(size_t)p->rows*stride;
        int entering = -1;
        double ratio = INFINITY;
        for (int j = 0; j < n; j++) if (row[j] < -1e-9) {
            double q = fmax(0.0,red[j])/-row[j];
            if (q < ratio-1e-12 ||
                (entering >= 0 && q <= ratio+1e-12 && row[j] < row[entering])) {
                ratio = q; entering = j;
            }
        }
        if (entering < 0) return minimax_separates(p,d,leaving,ones,zeros) ? 1 : -1;
        double inverse = 1.0/row[entering];
        for (int j = 0; j < stride; j++) row[j] *= inverse;
        row[entering] = inverse;
        for (int i = 0; i <= p->rows; i++) if (i != leaving) {
            double *target = d->value+(size_t)i*stride;
            double factor = target[entering];
            if (factor != 0.0) {
                for (int j = 0; j < stride; j++) target[j] -= factor*row[j];
                target[entering] = -factor*inverse;
            }
        }
        int j = d->basic[leaving];
        d->basic[leaving] = d->nonbasic[entering];
        d->nonbasic[entering] = j;
    }
    return -1;
}

static int minimax_prove_node(MinimaxProof *p, int depth, int selected,
                              uint64_t ones, uint64_t zeros) {
    if (++p->nodes > p->task->mip_max_nodes ||
        ((p->nodes & 255) == 0 && (double)clock() >= p->deadline)) return 0;
    MinimaxDictionary *d = &p->path[depth];
    int status = minimax_reoptimize(p,d,ones,zeros);
    if (status) return status == 1;
    int n = p->model->n, stride = p->stride;
    if (depth == n) return 0;
    double x[MINIMAX_BINARIES] = {0};
    for (int i = 0; i < p->rows; i++)
        if (d->basic[i] < n) x[d->basic[i]] = d->value[(size_t)i*stride+n];
    int candidate[MINIMAX_PROBES];
    double fractional[MINIMAX_PROBES];
    for (int k = 0; k < MINIMAX_PROBES; k++) {
        candidate[k] = -1; fractional[k] = 1e-7;
    }
    for (int j = 0; j < n; j++) {
        if ((ones|zeros)&(UINT64_C(1)<<j)) continue;
        double f = fmin(x[j],1.0-x[j]);
        for (int k = 0; k < MINIMAX_PROBES; k++) if (f > fractional[k]) {
            for (int l = MINIMAX_PROBES-1; l > k; l--) {
                fractional[l] = fractional[l-1]; candidate[l] = candidate[l-1];
            }
            fractional[k] = f; candidate[k] = j;
            break;
        }
    }
    int branch = candidate[0], force = -1;
    if (branch < 0) return 0;
    double best_score = -1.0;
    MinimaxDictionary *child = &p->path[depth+1];
    for (int k = 0; k < MINIMAX_PROBES && candidate[k] >= 0; k++) {
        int j = candidate[k];
        double increase[2];
        uint64_t bit = UINT64_C(1)<<j;
        for (int value = 0; value < 2; value++) {
            if (!(value ? selected < p->cardinality : depth-selected < n-p->cardinality)) {
                branch = j; force = !value; break;
            }
            minimax_branch_rhs(p,d,child,j,value);
            int st = minimax_reoptimize(p,child,ones|(value ? bit : 0),zeros|(value ? 0 : bit));
            if (st < 0) return 0;
            if (st == 1) { branch = j; force = !value; break; }
            double parent = d->value[(size_t)p->rows*stride+n];
            double next = child->value[(size_t)p->rows*stride+n];
            increase[value] = fmax(0.0,parent-next);
        }
        if (force >= 0) break;
        double score = fmin(increase[0],increase[1])+0.1*fmax(increase[0],increase[1]);
        if (score > best_score) { best_score = score; branch = j; }
    }

    uint64_t bit = UINT64_C(1)<<branch;
    int first = x[branch] > 0.5;
    for (int k = 0; k < 2; k++) {
        int value = first^k;
        if (force >= 0 && value != force) continue;
        if (!(value ? selected < p->cardinality : depth-selected < n-p->cardinality)) continue;
        minimax_branch_rhs(p,d,child,branch,value);
        if (!minimax_prove_node(p,depth+1,selected+value,
                                ones|(value ? bit : 0),zeros|(value ? 0 : bit))) return 0;
    }
    return 1;
}

static int minimax_prove(PRIMALtask_t t, const MinimaxModel *m, int radius) {
    if (radius < 0) return 1;
    MinimaxProof p = {0};
    p.task = t; p.model = m; p.radius = radius;
    p.rows = 2*(m->m+1+m->n); p.cols = m->n+p.rows; p.stride = m->n+1;
    p.deadline = (double)clock()+45.0*CLOCKS_PER_SEC;
    if (t->mip_deadline >= 0.0) p.deadline = fmin(p.deadline,t->mip_deadline);
    p.a = malloc((size_t)p.rows*p.cols*sizeof(*p.a));
    p.tableau = malloc((size_t)(p.rows+1)*(p.cols+p.rows+1)*sizeof(*p.tableau));
    p.path = malloc((size_t)(m->n+1)*sizeof(*p.path));
    int result = 0;
    if (!p.a || !p.tableau || !p.path) goto done;
    minimax_proof_matrix(&p);
    double cost[MINIMAX_LP_COLS] = {0}, dual[MINIMAX_LP_ROWS];
    int low = 0, high = m->n;
    for (int sign = 1; sign >= -1; sign -= 2) {
        for (int j = 0; j < m->n; j++) cost[j] = (double)sign;
        if (!minimax_root(&p,cost,dual)) goto done;
        double bound = minimax_support(&p,dual,0,0,cost);
        if (!isfinite(bound) || bound > m->n || bound < -m->n-1.0) goto done;
        if (sign > 0) low = (int)fmax(0,ceil(bound));
        else high = (int)fmin(m->n,floor(-bound));
    }
    /* A fixed bounded objective supplies reduced costs for dual pricing.
     * Feasibility certificates use the residual equations alone. */
    for (int j = 0; j < m->n; j++) cost[j] = ((j*104729+31)%109)/109.0;
    for (int k = low; k <= high; k++) {
        if ((double)clock() >= p.deadline) goto done;
        p.rhs[2*m->m] = p.rhs[2*m->m+1] = p.cardinality = k;
        if (!minimax_root(&p,cost,dual) || !minimax_prove_node(&p,0,0,0,0)) goto done;
    }
    result = (double)clock() < p.deadline;
done:
    free(p.a); free(p.tableau); free(p.path);
    return result;
}

int mip_minimax_incumbent(PRIMALtask_t t, const double *lx, const double *ux,
                            const double *lc, const double *uc, double *x,
                            double *best) {
    if (t->numcones || t->numbarvar || t->has_qobj || t->has_qcon || t->numsos ||
        t->mip_max_nodes <= 1 || t->num_threads > 1 || t->progcb || t->cbfn ||
        getenv("GMB_NO_MIP_MINIMAX"))
        return 0;
    MinimaxModel m = {0};
    if (!minimax_extract(t,&m)) return 0;

    double now = (double)clock();
    double deadline = now + 2.0*CLOCKS_PER_SEC;
    if (t->mip_deadline >= 0.0 && t->mip_deadline <= deadline) return 0;
    uint64_t selected = minimax_search(&m,deadline);
    if (!selected) return 0;

    int residual[MINIMAX_ROWS];
    for (int i = 0; i < m.m; i++) residual[i] = -m.rhs[i];
    memset(x,0,(size_t)t->numvar*sizeof(*x));
    for (int j = 0; j < m.n; j++) {
        if (!(selected & (UINT64_C(1) << j))) continue;
        x[m.binary[j]] = 1.0;
        for (int i = 0; i < m.m; i++) residual[i] += m.weight[j][i];
    }
    int radius = minimax_radius(residual,m.m);
    x[m.epigraph] = radius;
    for (int i = 0; i < m.m; i++) {
        x[m.positive[i]] = fmax(0,residual[i]);
        x[m.negative[i]] = fmax(0,-residual[i]);
    }
    if (mip_point_measures(t,lx,ux,lc,uc,x,t->mip_tol_feas,t->mip_tol_inther)) {
        *best = t->cfix + t->c[m.epigraph]*x[m.epigraph];
        tlog(t,"MIP: binary minimax incumbent\n");
        if (minimax_prove(t,&m,radius-1)) {
            tlog(t,"MIP: binary minimax cutoff certified\n");
            return 1;
        }
    }
    return 0;
}
