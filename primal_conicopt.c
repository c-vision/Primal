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
/* primal_conicopt.c - exp/power tangent cuts, optimize_conic.
 * Verbatim split of primal.c: no logic change. Shares primal_priv.h.
 */
#include "primal_priv.h"
#include "conic_matrix.h"

/* kinds of R_+ rows / equalities (for dual mapping) */
enum { CR_ROWLO = 0, CR_ROWUP = 1, CR_VARLO = 2, CR_VARUP = 3,
       CR_VARNEG = 4, CR_CUT = 5, CR_UNUSED = 6, CR_PSDCUT = 7,
       /* RQUAD head rows on the members, rowIdx = the user cone k:
        * T = (u+v)/sqrt2, R = (u-v)/sqrt2 */
       CR_RQUAD_T = 8, CR_RQUAD_R = 9,
       EQ_FXROW = 0, EQ_FXVAR = 1, EQ_LINK = 7 };

/* Map each task row to its equality and/or inequality destination,
 * then scatter the stored coefficients, including repeated coordinates. */
static int conic_scalar_rows(PRIMALtask_t t, ConicMatrix *E, ConicMatrix *G,
                            int neq, const int *eqIdx,
                            int nineq, const int *rowKind, const int *rowIdx) {
    if (t->numcon == 0) return 1;
    typedef struct { int eq, lower, upper; } RowMap;
    RowMap *map = malloc((size_t)t->numcon * sizeof(*map));
    if (!map) return 0;
    for (int i = 0; i < t->numcon; i++) map[i] = (RowMap){-1, -1, -1};
    for (int i = 0; i < neq; i++) map[eqIdx[i]].eq = i;
    for (int i = 0; i < nineq; i++) {
        if (rowKind[i] == CR_ROWLO) map[rowIdx[i]].lower = i;
        if (rowKind[i] == CR_ROWUP) map[rowIdx[i]].upper = i;
    }
    for (int j = 0; j < t->numvar; j++) {
        const Col *col = &t->cols[j];
        for (int k = 0; k < col->nz; k++) {
            RowMap row = map[col->sub[k]];
            double value = col->val[k];
            if (row.eq >= 0) conic_matrix_add(E, row.eq, j, value);
            if (row.lower >= 0) conic_matrix_add(G, row.lower, j, value);
            if (row.upper >= 0) conic_matrix_add(G, row.upper, j, -value);
        }
    }
    free(map);
    return !E->failed && !G->failed;
}

/* Exact substitution of fixed scalar variables. Removing their opposite
 * R+ rows restores a strict interior; retaining them makes the IPM approach
 * two incompatible interiors. Only successful reduced solves are used. */
static int conic_sparse_direct(int n,int p,ConicMatrix *E,const double *d,const double *c,
    int nc,const SocpCone *cones,ConicMatrix *G,const double *h,
    double tg,double tf,int maxit,double *x,double *y,double *lm,int allow_qd,SocpBudget *budget) {
    SocpCsr er={0},gr={0};int K=0,rc=2;
    for(int k=0;k<nc;k++)K+=cones[k].nmem;
    if(!conic_matrix_csr(E,p,&er)&&!conic_matrix_csr(G,K,&gr))
        rc=socp_solve_sparse_csr_budget(n,p,&er,d,c,nc,cones,&gr,h,tg,tf,maxit,x,y,lm,allow_qd,budget);
    conic_csr_free(&er);conic_csr_free(&gr);return rc;
}
typedef struct {
    int row, keep, index;
    double coefficient, intercept, pivot;
} ConicAlias;

static int conic_aliases(int n,int p,const ConicMatrix *E,const double *d,const double *c,
                         ConicAlias *map) {
    int *degree = calloc((size_t)n,sizeof(*degree));
    if (!degree) return 0;
    int count = 0;
    for (int j=0;j<n;j++) map[j].row = -1;
    for (int i=0;i<p;i++) {
        const ConicRow *r=E->row+i;
        for (int q=0;q<r->nz;q++) degree[r->entry[q].col]++;
    }
    for (int i=0;i<p;i++) {
        const ConicRow *r=E->row+i;
        if (r->nz!=2) continue;
        for (int q=1;q>=0;q--) {
            ConicEntry take=r->entry[q], keep=r->entry[1-q];
            if (degree[take.col]!=1 || c[take.col]!=0.0 || fabs(take.value)<1e-12) continue;
            double coefficient=-keep.value/take.value, intercept=d[i]/take.value;
            if (!isfinite(coefficient) || fabs(coefficient)>16 || !isfinite(intercept)) continue;
            map[take.col]=(ConicAlias){i,keep.col,-1,coefficient,intercept,take.value};
            count++;
            break;
        }
    }
    free(degree);
    return count;
}

/* Prove coordinate nonnegativity from the first Lorentz row or from
 * its sum/difference with the second (rotated coordinate pair). */
static int conic_prune_signs(ConicMatrix *G,double *h,int nc,const SocpCone *cones,
                            int K,int *rowmap) {
    int orthant=cones[0].type==0 ? cones[0].nmem : 0;
    if(!orthant)return 0;
    unsigned char *positive=calloc((size_t)G->cols,1);
    if(!positive)return 0;
    for(int k=1,off=orthant;k<nc;off+=cones[k++].nmem) {
        if(cones[k].type!=1||h[off]!=0.0)continue;
        ConicRow *head=G->row+off;
        if(head->nz==1 && head->entry[0].value>0.0)
            positive[head->entry[0].col]=1;
        else if(cones[k].nmem>=2&&head->nz==2&&h[off+1]==0.0) {
            ConicRow *side=head+1;
            if(side->nz!=2||head->entry[0].value<=0||head->entry[1].value<=0)continue;
            int a=side->entry[0].col==head->entry[0].col?0:1;
            int b=1-a;
            if(head->entry[0].col==side->entry[a].col&&head->entry[1].col==side->entry[b].col&&
               fabs(side->entry[a].value)==head->entry[0].value&&
               fabs(side->entry[b].value)==head->entry[1].value&&
               signbit(side->entry[a].value)!=signbit(side->entry[b].value)) {
                positive[head->entry[0].col]=positive[head->entry[1].col]=1;
            }
        }
    }
    int keep=0;
    for(int i=0;i<K;i++) {
        ConicRow *r=G->row+i;
        if(i<orthant&&r->nz==1&&r->entry[0].value>0.0&&h[i]>=0.0&&positive[r->entry[0].col]) {
            rowmap[i]=-1;
            free(r->entry);
            *r=(ConicRow){0};
        } else {
            rowmap[i]=keep;
            if(keep<i) {
                G->row[keep]=*r;
                *r=(ConicRow){0};
                h[keep]=h[i];
            }
            keep++;
        }
    }
    free(positive);
    return K-keep;
}
/* Leaf of the alias elimination: only the paired Lorentz barrier is tried on
 * the reduced model. It declines without side effects when the structure is
 * absent, and the caller then solves the original model as before. */
static int conic_sparse_paired(int n,int p,ConicMatrix *E,const double *d,const double *c,
    int nc,const SocpCone *cones,ConicMatrix *G,const double *h,
    double tg,double tf,int maxit,double *x,double *y,double *lm,SocpBudget *budget) {
    SocpCsr er={0},gr={0};int K=0,rc=2;
    for(int k=0;k<nc;k++)K+=cones[k].nmem;
    if((size_t)n+p+K>=100000&&!conic_matrix_csr(E,p,&er)&&!conic_matrix_csr(G,K,&gr))
        rc=socp_solve_paired_csr(&er,d,c,nc,cones,&gr,h,tg,tf,maxit,x,y,lm,budget);
    conic_csr_free(&er);conic_csr_free(&gr);return rc;
}
static int conic_alias_sparse(int n,int p,ConicMatrix *E,const double *d,const double *c,
    int nc,const SocpCone *cones,ConicMatrix *G,const double *h,
    double tg,double tf,int maxit,double *x,double *y,double *lm,int allow_qd,SocpBudget *budget,int depth) {
    if (!depth || !allow_qd || p<1000 || !getenv("GMB_SOCP_LDL_WIDE"))
        return conic_sparse_paired(n,p,E,d,c,nc,cones,G,h,tg,tf,maxit,x,y,lm,budget);
    ConicAlias *map = malloc((size_t)n*sizeof(*map));
    int count = map ? conic_aliases(n,p,E,d,c,map) : 0;
    if (count<1000 || n==count) {
        free(map);
        return conic_sparse_paired(n,p,E,d,c,nc,cones,G,h,tg,tf,maxit,x,y,lm,budget);
    }
    int K=0,nr=n-count,pr=p-count;
    for (int k=0;k<nc;k++) K+=cones[k].nmem;
    int *eq=malloc((size_t)p*sizeof(*eq));
    ConicMatrix *Er=conic_matrix_new(pr,nr),*Gr=conic_matrix_new(K,nr);
    double *dr=malloc((size_t)(pr?pr:1)*sizeof(*dr)),*hr=malloc((size_t)K*sizeof(*hr));
    double *cr=malloc((size_t)nr*sizeof(*cr)),*xr=malloc((size_t)nr*sizeof(*xr));
    double *yr=malloc((size_t)(pr?pr:1)*sizeof(*yr));
    int *rowmap=NULL;
    SocpCone *cc=NULL;
    int rc=2;
    if (!eq||!Er||!Gr||!dr||!hr||!cr||!xr||!yr) goto done;
    int col=0;
    for (int j=0;j<n;j++) {
        if (map[j].row>=0) eq[map[j].row]=-1;
        else {
            cr[col]=c[j];
            map[j].index=col++;
        }
    }
    /* A private pivot occurs only in its own removed row. */
    int row=0;
    for (int i=0;i<p;i++) {
        const ConicRow *r=E->row+i;
        int removed=0;
        for (int q=0;q<r->nz;q++) if (map[r->entry[q].col].row>=0) removed=1;
        if (removed) continue;
        for (int q=0;q<r->nz;q++) {
            ConicEntry e=r->entry[q];
            conic_matrix_set(Er,row,map[e.col].index,e.value);
        }
        eq[i]=row;
        dr[row++]=d[i];
    }
    for (int i=0;i<K;i++) {
        const ConicRow *r=G->row+i;
        hr[i]=h[i];
        for (int q=0;q<r->nz;q++) {
            ConicEntry e=r->entry[q];
            ConicAlias a=map[e.col];
            if (a.row>=0) {
                hr[i]+=e.value*a.intercept;
                conic_matrix_add(Gr,i,map[a.keep].index,e.value*a.coefficient);
            } else conic_matrix_add(Gr,i,a.index,e.value);
        }
    }
    if (getenv("GMB_DBG_NT")) fprintf(stderr,"[alias] %d eliminated, n=%d p=%d K=%d\n",count,nr,pr,K);
    rowmap=malloc((size_t)K*sizeof(*rowmap));
    cc=malloc((size_t)nc*sizeof(*cc));
    if(!rowmap||!cc)goto done;
    memcpy(cc,cones,(size_t)nc*sizeof(*cc));
    for(int i=0;i<K;i++)rowmap[i]=i;
    int dropped=conic_prune_signs(Gr,hr,nc,cones,K,rowmap);
    cc[0].nmem-=dropped;
    int first=dropped&&cc[0].nmem==0;
    if(getenv("GMB_DBG_NT"))fprintf(stderr,"[alias] dropped %d implied signs\n",dropped);
    rc=conic_alias_sparse(nr,pr,Er,dr,cr,nc-first,cc+first,Gr,hr,tg,tf,maxit,xr,yr,lm,allow_qd,budget,depth-1);
    if (rc==0) {
        if(dropped)for(int i=K-1;i>=0;i--)lm[i]=rowmap[i]<0?0.0:lm[rowmap[i]];
        for (int j=0;j<n;j++) {
            ConicAlias a=map[j];
            x[j]=a.row>=0 ? a.intercept+a.coefficient*xr[map[a.keep].index] : xr[a.index];
        }
        for (int i=0;i<p;i++) y[i]=eq[i]>=0 ? yr[eq[i]] : 0.0;
        for (int i=0;i<K;i++) {
            const ConicRow *r=G->row+i;
            for (int q=0;q<r->nz;q++) {
                ConicEntry e=r->entry[q];
                ConicAlias a=map[e.col];
                if (a.row>=0) y[a.row]+=(e.value*lm[i])/a.pivot;
            }
        }
    }
done:
    free(cc);free(rowmap);free(eq);free(map);free(dr);free(hr);free(cr);free(xr);free(yr);
    conic_matrix_free(Er);conic_matrix_free(Gr);
    return rc;
}
static int conic_sparse_run(int n,int p,ConicMatrix *E,const double *d,const double *c,
    int nc,const SocpCone *cones,ConicMatrix *G,const double *h,
    double tg,double tf,int maxit,double *x,double *y,double *lm,int allow_qd,SocpBudget *budget) {
    if(!allow_qd||p<1000||!getenv("GMB_SOCP_LDL_WIDE"))
        return conic_sparse_direct(n,p,E,d,c,nc,cones,G,h,tg,tf,maxit,x,y,lm,allow_qd,budget);
    int rc=conic_alias_sparse(n,p,E,d,c,nc,cones,G,h,tg,tf,maxit,x,y,lm,allow_qd,budget,3);
    if(rc==0) {
        /* Substitution can magnify errors during dual recovery. Check the
         * lifted point on the original rows before publishing it. */
        SocpCsr er={0}, gr={0};
        int K=0;
        for(int k=0;k<nc;k++)K+=cones[k].nmem;
        int verified=!conic_matrix_csr(E,p,&er)&&!conic_matrix_csr(G,K,&gr)&&
            socp_check_csr(&er,d,c,nc,cones,&gr,h,x,y,lm,tg,tf);
        conic_csr_free(&er);conic_csr_free(&gr);
        if(verified)return 0;
    }
    return conic_sparse_direct(n,p,E,d,c,nc,cones,G,h,tg,tf,maxit,x,y,lm,allow_qd,budget);
}
static int conic_dense_run(int n,int p,ConicMatrix *E,const double *d,const double *c,
    int nc,const SocpCone *cones,ConicMatrix *G,const double *h,
    double tg,double tf,int maxit,double *x,double *y,double *lm,SocpBudget *budget) {
    int K=0;for(int k=0;k<nc;k++)K+=cones[k].nmem;
    /* Only the already-selected small dense route materializes a rectangle,
     * and only its active rows, never the future tangent-cut capacity. */
    double *ed=conic_matrix_dense(E,p),*gd=conic_matrix_dense(G,K);
    int rc=ed&&gd?socp_solve_budget(n,p,ed,d,c,nc,cones,gd,h,tg,tf,maxit,x,y,lm,budget):2;
    free(ed);free(gd);return rc;
}
/* A rotated cone with one fixed positive member is a quadratic epigraph.
 * In SOC coordinates its slack is (a*w+h, sign*(a*w-h), v).
 * For scaled objective p*a*w + d'v, v=-2*h*d/p at the minimum. */
static int conic_fixed_epigraphs(int n, int nc, const SocpCone *cones,
    const ConicMatrix *G, const double *h, const double *c, double tg,
    double tf, double *x, double *lm) {
    int o = 0;
    double pobj = 0.0, dobj = 0.0;
    for (int j = 0; j < n; j++) x[j] = NAN;
    for (int k = 0; k < nc; o += cones[k++].nmem) {
        int dim = cones[k].nmem;
        if (cones[k].type == 0) continue;
        const ConicRow *row = G->row + o;
        if (dim < 2 || row[0].nz != 1 || row[1].nz != 1 ||
            row[0].entry[0].col != row[1].entry[0].col) return 0;
        int axis = row[0].entry[0].col;
        double a = row[0].entry[0].value, a1 = row[1].entry[0].value, b = h[o];
        double sign = a1 > 0.0 ? 1.0 : -1.0;
        if (!isnan(x[axis]) || !(a > 0.0) || fabs(a1) != a ||
            !(b > 0.0) || h[o+1] != -sign*b) return 0;
        double p = c[axis] / a;
        if (!(p > 0.0) || !isfinite(p)) return 0;
        x[axis] = 0.0; /* Claim the coordinate before scanning the tail. */
        double dn = 0.0, vn = 0.0;
        for (int j = 2; j < dim; j++) {
            if (row[j].nz != 1 || h[o+j] != 0.0) return 0;
            int col = row[j].entry[0].col;
            double g = row[j].entry[0].value;
            if (!isnan(x[col]) || g == 0.0) return 0;
            double d = c[col] / g;
            double v = -2.0*b*(d/p);
            x[col] = v / g;
            lm[o+j] = d;
            if (!isfinite(x[col]) || !(fabs(c[col]-g*d) <= tf)) return 0;
            dn += d*d;
            double slack = g*x[col];
            vn += slack*slack;
        }
        double w = (vn / b) * 0.25;
        x[axis] = w / a;
        double q = dn/p;
        lm[o] = 0.5*p + 0.5*q;
        lm[o+1] = sign*(0.5*p - 0.5*q);
        if (!isfinite(x[axis]) || !isfinite(lm[o]) ||
            !(fabs(c[axis] - (a*lm[o] + a1*lm[o+1])) <= tf)) return 0;
        double head = a*x[axis] + b, side = a1*x[axis] + h[o+1];
        double primal_norm = sqrt(side*side + vn);
        double dual_norm = sqrt(lm[o+1]*lm[o+1] + dn);
        if (!isfinite(head) || !isfinite(primal_norm) || !isfinite(dual_norm) ||
            !(head >= primal_norm - tf) || !(lm[o] >= dual_norm - tf)) return 0;
    }
    o = 0;
    for (int k = 0; k < nc; o += cones[k++].nmem) {
        if (cones[k].type != 0) continue;
        for (int j = 0; j < cones[k].nmem; j++) {
            const ConicRow *r = G->row + o + j;
            double slack = h[o+j];
            for (int q = 0; q < r->nz; q++)
                slack += r->entry[q].value * x[r->entry[q].col];
            if (!(slack >= 0.0) || !isfinite(slack)) return 0;
            lm[o+j] = 0.0;
        }
    }
    for (int j = 0; j < n; j++) {
        if (!isfinite(x[j])) return 0;
        pobj += c[j]*x[j];
    }
    for (int j = 0; j < o; j++) dobj -= h[j]*lm[j];
    return isfinite(pobj) && isfinite(dobj) &&
           fabs(pobj-dobj)/(1.0+fabs(pobj)) <= tg;
}

enum { CONIC_EPIGRAPH_MAX_EQ = 4 };

/* Eliminating the epigraphs leaves a diagonal positive Hessian D on
 * the cone tails. Solve (E D^-1 E') y = E x_unconstrained - d.
 * The original closed-form solver then verifies the cone certificate for
 * cost c + E'y. Equalities touching any epigraph stay on the IPM route. */
static int conic_fixed_epigraph_equalities(int n, int p, const ConicMatrix *E,
    const double *d, int nc, const SocpCone *cones, const ConicMatrix *G,
    const double *h, const double *c, double tg, double tf,
    double *x, double *y, double *lm) {
    if (p < 1 || p > CONIC_EPIGRAPH_MAX_EQ) return 0;
    double *inverse = calloc((size_t)n, 2 * sizeof(*inverse));
    double *ed = NULL;
    int ok = 0, offset = 0;
    if (!inverse) return 0;
    double *adjusted = inverse + n;
    for (int k = 0; k < nc; offset += cones[k++].nmem) {
        if (cones[k].type == 0) continue;
        const ConicRow *rows = G->row + offset;
        if (cones[k].nmem < 2 || rows[0].nz != 1) goto done;
        int axis = rows[0].entry[0].col;
        if (inverse[axis] != 0.0) goto done;
        inverse[axis] = -1.0;
        double curvature = (c[axis] / rows[0].entry[0].value) / (2.0 * h[offset]);
        if (!(curvature > 0.0) || !isfinite(curvature)) goto done;
        for (int j = 2; j < cones[k].nmem; j++) {
            if (rows[j].nz != 1) goto done;
            int col = rows[j].entry[0].col;
            if (inverse[col] != 0.0) goto done;
            double coeff = rows[j].entry[0].value;
            inverse[col] = (1.0 / curvature) / (coeff * coeff);
            if (!(inverse[col] > 0.0) || !isfinite(inverse[col])) goto done;
        }
    }
    for (int i = 0; i < p; i++)
        for (int k = 0; k < E->row[i].nz; k++)
            if (!(inverse[E->row[i].entry[k].col] > 0.0)) goto done;

    ed = conic_matrix_dense(E, p);
    if (!ed) goto done;
    double normal[CONIC_EPIGRAPH_MAX_EQ][CONIC_EPIGRAPH_MAX_EQ] = {{0}};
    double *rows[CONIC_EPIGRAPH_MAX_EQ];
    for (int i = 0; i < p; i++) {
        rows[i] = normal[i];
        y[i] = -d[i];
        const double *ei = ed + (size_t)i * n;
        for (int j = 0; j < n; j++) {
            if (ei[j] == 0.0) continue;
            double a = ei[j] * inverse[j];
            y[i] -= a * c[j];
            for (int k = 0; k <= i; k++) normal[i][k] += a * ed[(size_t)k * n + j];
        }
    }
    DMat H = {p, p, rows};
    if (dmat_cholesky(&H, p) || dmat_chol_solve(&H, y, p)) goto done;
    memcpy(adjusted, c, (size_t)n * sizeof(*adjusted));
    for (int i = 0; i < p; i++) {
        if (!isfinite(y[i])) goto done;
        const ConicRow *row = E->row + i;
        for (int q = 0; q < row->nz; q++)
            adjusted[row->entry[q].col] += y[i] * row->entry[q].value;
    }
    if (!conic_fixed_epigraphs(n, nc, cones, G, h, adjusted, tg, tf, x, lm)) goto done;

    double pobj = 0.0, dobj = 0.0;
    for (int i = 0; i < p; i++) {
        double activity = 0.0;
        const ConicRow *row = E->row + i;
        for (int q = 0; q < row->nz; q++)
            activity += row->entry[q].value * x[row->entry[q].col];
        if (!(fabs(activity - d[i]) <= tf)) goto done;
        dobj -= d[i] * y[i];
    }
    for (int j = 0; j < n; j++) pobj += c[j] * x[j];
    for (int j = 0; j < offset; j++) dobj -= h[j] * lm[j];
    double gap = fabs(pobj - dobj) / (1.0 + fabs(pobj));
    ok = isfinite(gap) && gap <= tg;
done:
    free(ed);
    free(inverse);
    return ok;
}

static int conic_solve_fixed(PRIMALtask_t t,
    int n,int p,ConicMatrix *E,const double *d,const double *c,
    int nc,const SocpCone *cones,ConicMatrix *G,const double *h,
    const int *kind,const int *idx,double tg,double tf,int maxit,
    double *x,double *y,double *lm,int direct_only,SocpBudget *budget) {
    int nf=0,K=0;
    for(int j=0;j<t->numvar;j++)if(t->bkx[j]==PRIMAL_BK_FX)nf++;
    for(int k=0;k<nc;k++)K+=cones[k].nmem;
    if(!nf||nf>=n)
        return direct_only ? 1 : conic_sparse_run(n,p,E,d,c,nc,cones,G,h,tg,tf,maxit,x,y,lm,1,budget);
    conic_matrix_sort(E);conic_matrix_sort(G);
    int nr=n-nf,pr=0,kr=0,ncr=0,rc=-1;
    int *cols=malloc((size_t)nr*sizeof(int)),*rows=malloc((size_t)(p?p:1)*sizeof(int));
    int *crow=malloc((size_t)K*sizeof(int));
    ConicMatrix *Er=conic_matrix_new(p,nr),*Gr=conic_matrix_new(K,nr);
    double *dr=malloc((size_t)(p?p:1)*sizeof(double)),*hr=malloc((size_t)K*sizeof(double));
    double *cr=malloc((size_t)nr*sizeof(double)),*xr=malloc((size_t)nr*sizeof(double));
    double *yr=malloc((size_t)(p?p:1)*sizeof(double)),*lr=malloc((size_t)K*sizeof(double));
    int *map=malloc((size_t)n*sizeof(int));double *station=malloc((size_t)n*sizeof(double));
    SocpCone *cc=calloc((size_t)nc,sizeof(SocpCone));
    if(!cols||!rows||!crow||!Er||!dr||!Gr||!hr||!cr||!xr||!yr||!lr||!cc||!map||!station)goto done;
    int q=0;double offset=0,do_=0,drn=0,ho=0,hrn=0;
    for(int j=0;j<n;j++) {
        if(j<t->numvar&&t->bkx[j]==PRIMAL_BK_FX){offset+=c[j]*t->blx[j];map[j]=-1;}
        else {map[j]=q;cols[q]=j;cr[q++]=c[j];}
    }
    for(int i=0;i<p;i++) {
        double b=d[i];int nz=0;
        if(fabs(b)>do_)do_=fabs(b);
        const ConicRow *row=E->row+i;
        for(int j=0;j<row->nz;j++) {
            int col=row->entry[j].col;double a=row->entry[j].value;
            if(map[col]<0)b-=a*t->blx[col];
            else {conic_matrix_set(Er,pr,map[col],a);nz=1;}
        }
        if(!nz){if(b!=0)goto done;continue;}
        rows[pr]=i;dr[pr++]=b;if(fabs(b)>drn)drn=fabs(b);
    }
    int o=0;
    for(int k=0;k<nc;k++) {
        int start=kr;
        for(int i=0;i<cones[k].nmem;i++,o++) {
            if(fabs(h[o])>ho)ho=fabs(h[o]);
            if(cones[k].type==0&&(kind[o]==CR_VARLO||kind[o]==CR_VARUP)
               &&idx[o]>=0&&idx[o]<t->numvar&&t->bkx[idx[o]]==PRIMAL_BK_FX)continue;
            double b=h[o];
            const ConicRow *row=G->row+o;
            for(int j=0;j<row->nz;j++) {
                int col=row->entry[j].col;double a=row->entry[j].value;
                if(map[col]<0)b+=a*t->blx[col];
                else conic_matrix_set(Gr,kr,map[col],a);
            }
            crow[kr]=o;hr[kr++]=b;if(fabs(b)>hrn)hrn=fabs(b);
        }
        if(kr>start){cc[ncr].type=cones[k].type;cc[ncr++].nmem=kr-start;}
    }
    if(!ncr||Er->failed||Gr->failed||!isfinite(offset)||!isfinite(drn)||!isfinite(hrn))goto done;
    /* A translation can increase a relative residual's denominator. Tighten
     * the reduced tolerances so success implies the original criteria. */
    double fr=fmin(1.0,fmin((1+do_)/(1+drn),(1+ho)/(1+hrn)));
    double gap_limit = tg / (1 + fabs(offset)), feas_limit = tf * fr;
    int direct = 0;
    if (maxit > 1) {
        if (pr == 0)
            direct = conic_fixed_epigraphs(nr,ncr,cc,Gr,hr,cr,gap_limit,feas_limit,xr,lr);
        else if (!getenv("GMB_SOCP_LDL"))
            direct = conic_fixed_epigraph_equalities(nr,pr,Er,dr,ncr,cc,Gr,hr,cr,
                                                     gap_limit,feas_limit,xr,yr,lr);
    }
    if (direct) {
        if (getenv("GMB_DBG")) fprintf(stderr, "  [route] fixed rotated SOC epigraphs\n");
        rc = 0;
    } else if (!direct_only) {
        rc=conic_sparse_run(nr,pr,Er,dr,cr,ncr,cc,Gr,hr,gap_limit,feas_limit,maxit,xr,yr,lr,1,budget);
    }
    if(rc==0) {
        for(int j=0;j<t->numvar;j++)if(t->bkx[j]==PRIMAL_BK_FX)x[j]=t->blx[j];
        for(int j=0;j<nr;j++)x[cols[j]]=xr[j];
        for(int i=0;i<p;i++)y[i]=0;
        for(int i=0;i<pr;i++)y[rows[i]]=yr[i];
        for(int i=0;i<K;i++)lm[i]=0;
        for(int i=0;i<kr;i++)lm[crow[i]]=lr[i];
        /* Fixed-coordinate stationarity determines the difference of the
         * bound multipliers. Their common nonnegative part is immaterial. */
        for(int j=0;j<n;j++)station[j]=c[j];
        for(int i=0;i<p;i++)for(int j=0;j<E->row[i].nz;j++) {
            ConicEntry a=E->row[i].entry[j];
            if(map[a.col]<0)station[a.col]+=a.value*y[i];
        }
        for(int i=0;i<K;i++)for(int j=0;j<G->row[i].nz;j++) {
            ConicEntry a=G->row[i].entry[j];
            if(map[a.col]<0)station[a.col]-=a.value*lm[i];
        }
        o=0;
        for(int k=0;k<nc;k++)for(int i=0;i<cones[k].nmem;i++,o++) {
            int j=idx[o];
            if(cones[k].type!=0||j<0||j>=t->numvar||map[j]>=0)continue;
            if(kind[o]==CR_VARLO)lm[o]=fmax(station[j],0);
            if(kind[o]==CR_VARUP)lm[o]=fmax(-station[j],0);
        }
    }
done:
    free(cols);free(rows);free(crow);conic_matrix_free(Er);free(dr);conic_matrix_free(Gr);free(hr);
    free(cr);free(xr);free(yr);free(lr);free(cc);free(map);free(station);
    if (rc == 0) return 0;
    return direct_only ? 1 : conic_sparse_run(n,p,E,d,c,nc,cones,G,h,tg,tf,maxit,x,y,lm,1,budget);
}

/* ---- nonlinear cones (PEXP/DEXP/PPOW/RPOW): tangent cuts ----
 * The PEXP/DEXP/PPOW/RPOW branch is not handled by a native conic solver:
 * their set is {phi(x) <= 0} with phi convex (hypograph), so it is
 * outer-approximated by tangent cuts (linearization of phi at the current
 * point) and re-solving the SOCP: monotone convergence to the optimum (outer
 * approximation of a convex set).
 * Conventions:
 *   PEXP(m0,m1,m2): m0 >= m1*exp(m2/m1), m1 >= 0
 *   DEXP(m0,m1,m2): (−m0,−m1,−m2) ∈ PEXP  (dual: m0 <= m1*exp(m2/m1), m1<=0)
 *   PPOW(m0,m1,m2;a): m0^a*m1^(1-a) >= |m2|, m0,m1 >= 0, a=coneparam
 *   RPOW(m0,m1,m2;a): sqrt2*m0^a*m1^(1-a) >= |m2|  (a=1/2 -> 2*m0*m1 >= m2^2,
 *                      coincides with RQUAD) */
#define EXPP_MAXROUND 60
#define EXPP_WCAP     10.0   /* cap on v/u in exp cuts (avoids overflow) */
#define EXPP_FCAP     50.0   /* cap on ln(f0) in pow cuts */
static double expp_fval(int type, double alpha, double u, double v) {
    switch (type) {
        case PRIMAL_CT_PEXP: {
            if (u > 1e-12) { double w = v / u; if (w > EXPP_WCAP) w = EXPP_WCAP; return u * exp(w); }
            return (v <= 0.0) ? 0.0 : INFINITY;
        }
        case PRIMAL_CT_DEXP: {  /* (−m0,−m1,−m2) ∈ PEXP: t=−m0, u=−m1, v=−m2 */
            if (u > 1e-12) { double w = v / u; if (w > EXPP_WCAP) w = EXPP_WCAP; return u * exp(w); }
            return (v <= 0.0) ? 0.0 : INFINITY;
        }
        case PRIMAL_CT_PPOW: {
            double p = 1.0 / alpha;
            if (u <= 1e-12) return (fabs(v) < 1e-12) ? 0.0 : INFINITY;
            double l = p * log(fabs(v) > 1e-300 ? fabs(v) : 1e-300)
                     + (1.0 - p) * log(u);
            if (l > EXPP_FCAP) l = EXPP_FCAP;
            return exp(l);
        }
        default: return 0.0;
    }
}

/* adds a tangent cut for a nonlinear cone at the current point.
 * returns the number of rows written (1 or 2) at position rr of G/h. */
int expp_add_cut(int type, double alpha, const int *mem,
                        const double *xs,
                        int *cutcol, double *cuta, double *cuth) {
    int nc = 0;
    if (type == PRIMAL_CT_PEXP || type == PRIMAL_CT_DEXP) {
        int sg = (type == PRIMAL_CT_PEXP) ? 1 : -1;   /* DEXP: negated variables */
        double u = sg * xs[mem[1]], v = sg * xs[mem[2]];
        if (u < 1e-2) u = 1e-2;          /* clamp: well-conditioned tangents */
        double w = v / u; if (w > EXPP_WCAP) { w = EXPP_WCAP; v = w * u; }
        double f0 = u * exp(w);
        double fu = exp(w) * (1.0 - w);
        double fv = exp(w);
        double k = f0 - fu * u - fv * v;
        /* row: sg*m0 - fu*(sg*m1) - fv*(sg*m2) - k >= 0 */
        cutcol[0] = mem[0]; cuta[0] = (double)sg;
        cutcol[1] = mem[1]; cuta[1] = -fu * (double)sg;
        cutcol[2] = mem[2]; cuta[2] = -fv * (double)sg;
        cuth[0] = -k;
        nc = 1;
    } else if (type == PRIMAL_CT_PPOW) {
        double p = 1.0 / alpha;
        double u = xs[mem[1]], v = xs[mem[2]];
        if (u < 1e-2) u = 1e-2;
        double f0 = expp_fval(PRIMAL_CT_PPOW, alpha, u, v);
        double fu = (1.0 - p) * f0 / u;
        double fv = (v != 0.0) ? p * f0 / v : 0.0;
        double k = f0 - fu * u - fv * v;
        /* t - fu*u - fv*v - k >= 0 */
        cutcol[0] = mem[0]; cuta[0] = 1.0;
        cutcol[1] = mem[1]; cuta[1] = -fu;
        cutcol[2] = mem[2]; cuta[2] = -fv;
        cuth[0] = -k;
        nc = 1;
    } else { /* RPOW: |m2| <= sqrt2*m0^a*m1^(1-a), cut of the concave function g */
        double m0 = xs[mem[0]], m1 = xs[mem[1]];
        if (m0 < 1e-2) m0 = 1e-2;
        if (m1 < 1e-2) m1 = 1e-2;
        double g0 = sqrt(2.0) * pow(m0, alpha) * pow(m1, 1.0 - alpha);
        double gx = alpha * g0 / m0, gy = (1.0 - alpha) * g0 / m1;
        double cT = g0 - gx * m0 - gy * m1;   /* T(x) = gx*m0 + gy*m1 + cT */
        cutcol[0] = mem[0]; cuta[0] = gx;
        cutcol[1] = mem[1]; cuta[1] = gy;
        cutcol[2] = mem[2]; cuta[2] = -1.0;
        cutcol[3] = mem[0]; cuta[3] = gx;
        cutcol[4] = mem[1]; cuta[4] = gy;
        cutcol[5] = mem[2]; cuta[5] = 1.0;
        cuth[0] = cT; cuth[1] = cT;
        nc = 2;
    }
    /* normalize each row so the cut LP is not ill-conditioned by the exp scale */
    for (int rr = 0; rr < nc; rr++) {
        double nrm = 0.0;
        for (int e = 0; e < 3; e++) { double a = fabs(cuta[3*rr+e]); if (a > nrm) nrm = a; }
        if (nrm > 0.0) { for (int e = 0; e < 3; e++) cuta[3*rr+e] /= nrm; cuth[rr] /= nrm; }
    }
    return nc;
}

static PRIMALrescodee optimize_conic_impl(PRIMALtask_t t, int s, SocpBudget *budget);
/* Wrapper: fires the BEGIN/END conic callbacks around the implementation. */
PRIMALrescodee optimize_conic_budget(PRIMALtask_t t, int s, SocpBudget *budget) {
    iter_cb_begin(t);
    cb_fire(t, PRIMAL_CALLBACK_BEGIN_CONIC);
    PRIMALrescodee r = optimize_conic_impl(t, s, budget);
    cb_fire(t, PRIMAL_CALLBACK_END_CONIC);
    iter_cb_end();
    return r;
}
PRIMALrescodee optimize_conic(PRIMALtask_t t, int s) {
    return optimize_conic_budget(t,s,NULL);
}
/* Builds the conic outer approximation (tangent cuts for nonlinear cones,
 * big-M rows for PSD bars) and iterates until the stopping test holds. */
static PRIMALrescodee optimize_conic_impl(PRIMALtask_t t, int s, SocpBudget *budget) {
    int nvar = t->numvar, ncon = t->numcon;

    if (t->has_qobj)
        return PRIMAL_RES_ERR_ARG;   /* documented deviation: QP + cones unsupported */

    /* ---------- SDP bars: extended variables for the upper triangles ----
     * X_j entries (p<=q) become free variables with big-M bounds; the PSD
     * cone is outer-approximated by tangent cuts on -lambda_min added in
     * the outer loop (like the nonlinear-cone cuts). */
    int nb = t->numbarvar;
    int *barOff = NULL, *barPq = NULL;
    int nbarvar = 0;   /* total bar entries */
    int maxbardim = 1;
    if (nb > 0) {
        barOff = (int *)malloc((size_t)nb * sizeof(int));
        barPq = (int *)malloc((size_t)nb * sizeof(int));
        if (!barOff || !barPq) { free(barOff); free(barPq); return PRIMAL_RES_ERR_ALLOC; }
        for (int j = 0; j < nb; j++) {
            int d = t->barDim[j];
            barPq[j] = d * (d + 1) / 2;
            nbarvar += barPq[j];
            if (d > maxbardim) maxbardim = d;
        }
    }

    /* ---------- sizes ---------- */
    int nR = 0, neq = 0, naux = 0, nSocTot = 0, nNlin = 0, nCutMax = 0;
    for (int j = 0; j < nvar; j++) {
        if (t->bkx[j] == PRIMAL_BK_LO || t->bkx[j] == PRIMAL_BK_RA) nR++;
        if (t->bkx[j] == PRIMAL_BK_UP || t->bkx[j] == PRIMAL_BK_RA) nR++;
        if (t->bkx[j] == PRIMAL_BK_FX) nR += 2;   /* v >= bl and -v >= -bl:
                                                  avoids E-row duplication when
                                                  the fixed var also appears in
                                                  user equality rows (KKT would
                                                  be rank-deficient) */
    }
    for (int i = 0; i < ncon; i++) {
        if (t->bkc[i] == PRIMAL_BK_LO || t->bkc[i] == PRIMAL_BK_RA) nR++;
        if (t->bkc[i] == PRIMAL_BK_UP || t->bkc[i] == PRIMAL_BK_RA) nR++;
        if (t->bkc[i] == PRIMAL_BK_FX) neq++;
    }
    for (int k = 0; k < t->numcones; k++) {
        int m = t->cone_nmem[k];
        if (t->cone_type[k] == PRIMAL_CT_QUAD) {
            nSocTot += m;
        } else if (t->cone_type[k] == PRIMAL_CT_RQUAD) {
            nSocTot += m;   /* rows written on the members: no aux, no equalities */
        } else {
            /* nonlinear: 3 auxiliary variables (signed members), 3
             * link equalities, 2 sign rows on the auxiliaries, tangent cuts on
             * the auxiliaries */
            nNlin++;
            naux += 3; neq += 3; nR += 2; /* sign rows on A0, A1 */
            nCutMax += (EXPP_MAXROUND + 1) * ((t->cone_type[k] == PRIMAL_CT_RPOW) ? 2 : 1);
        }
    }
    int ntot = nvar + naux + nbarvar;
    /* big-M bounds on every bar entry: 2 R_+ rows each (>= -M, <= M) */
    nR += 2 * nbarvar;
    /* PSD cut slots: one per (bar, round) like the SDP path (SDP_MAXROUND),
     * stored in the cut block of G/h (R_+ rows) */
    int nCutPsd = nb * (SDP_MAXROUND + 1);
    int K = nR + nSocTot + nCutMax + nCutPsd;
    if (K == 0) return PRIMAL_RES_ERR_ARG;
    if (nb > 0) {
        /* One block of compressed upper-triangle columns per bar, after the aux
         * columns. Naming every bar the SAME base (as this line did) makes a
         * second bar overwrite the first: the rows of bar 1 then read bar 0's
         * variables, which is not the model -- and for equal bar rows it
         * duplicates them, so the KKT system is rank-deficient too. */
        int bo = nvar + naux;
        for (int j = 0; j < nb; j++) { barOff[j] = bo; bo += barPq[j]; }
    }

    ConicMatrix *E = conic_matrix_new(neq,ntot);
    double *d = neq ? (double *)calloc((size_t)neq, sizeof(double)) : NULL;
    ConicMatrix *G = conic_matrix_new(K,ntot);
    /* calloc: the cut slots beyond the ones a round fills are never written */
    double *h = (double *)calloc((size_t)K, sizeof(double));
    double *c = (double *)calloc((size_t)ntot, sizeof(double));
    /* solver cones: R_+ block + one per user QUAD/RQUAD (nonlinear cones are
     * cut-based, no solver cone) + the cut R_+ cone => numcones + 3 max */
    SocpCone *cones = (SocpCone *)calloc((size_t)(t->numcones + 3), sizeof(SocpCone));
    int *cmem = (int *)malloc((size_t)(nSocTot > 0 ? nSocTot : 1) * sizeof(int));
    int *rowKind = (int *)malloc((size_t)K * sizeof(int));
    int *rowIdx  = (int *)malloc((size_t)K * sizeof(int));
    int *eqKind  = (int *)malloc((size_t)(neq > 0 ? neq : 1) * sizeof(int));
    int *eqIdx   = (int *)malloc((size_t)(neq > 0 ? neq : 1) * sizeof(int));
    int *eqAux   = (int *)malloc((size_t)(neq > 0 ? neq : 1) * sizeof(int));
    if (!E || !G || !h || !c || !cones || !cmem || !rowKind || !rowIdx ||
        !eqKind || !eqIdx || !eqAux || (neq && (!E || !d))) {
        conic_matrix_free(E); free(d); conic_matrix_free(G); free(h); free(c); free(cones); free(cmem);
        free(rowKind); free(rowIdx); free(eqKind); free(eqIdx); free(eqAux);
        return PRIMAL_RES_ERR_ALLOC;
    }
    for (int q = 0; q < neq; q++) eqAux[q] = -1;
    for (int j = 0; j < nvar; j++) c[j] = s * t->c[j];

    int r = 0, e = 0, co = 0;   /* R_+ row, equality, soc-member cursors */

    /* ---------- variable bounds ---------- */
    for (int j = 0; j < nvar; j++) {
        if (t->bkx[j] == PRIMAL_BK_LO || t->bkx[j] == PRIMAL_BK_RA) {
            conic_matrix_set(G,r,j,1.0); h[r] = -t->blx[j];
            rowKind[r] = CR_VARLO; rowIdx[r] = j; r++;
        }
        if (t->bkx[j] == PRIMAL_BK_UP || t->bkx[j] == PRIMAL_BK_RA) {
            conic_matrix_set(G,r,j,-1.0); h[r] = t->bux[j];
            rowKind[r] = CR_VARUP; rowIdx[r] = j; r++;
        }
        if (t->bkx[j] == PRIMAL_BK_FX) {
            /* fixed var as two opposite R_+ rows (KKT conditioning: avoids a
             * duplicate E column when the var also appears in EQ rows) */
            conic_matrix_set(G,r,j,1.0); h[r] = -t->blx[j];
            rowKind[r] = CR_VARLO; rowIdx[r] = j; r++;
            conic_matrix_set(G,r,j,-1.0); h[r] = t->blx[j];
            rowKind[r] = CR_VARUP; rowIdx[r] = j; r++;
        }
    }
    /* ---------- SDP bar entries: big-M rows + compressed matrices ------ */
    double **symPq = NULL;
    if (nb > 0) {
        symPq = (double **)malloc((size_t)(t->nsym > 0 ? t->nsym : 1) * sizeof(double *));
        if (!symPq) {
            conic_matrix_free(E); free(d); conic_matrix_free(G); free(h); free(c); free(cones); free(cmem);
            free(rowKind); free(rowIdx); free(eqKind); free(eqIdx); free(eqAux);
            free(barOff); free(barPq);
            return PRIMAL_RES_ERR_ALLOC;
        }
        int ok = 1;
        for (int m = 0; m < t->nsym && ok; m++) {
            int dd = t->sym_dim[m];
            double *M = (double *)calloc((size_t)dd * (size_t)dd, sizeof(double));
            if (!M) { ok = 0; break; }
            for (int q2 = 0; q2 < t->sym_nnz[m]; q2++) {
                int si = t->sym_subi[m][q2], sj = t->sym_subj[m][q2];
                double v = t->sym_val[m][q2];
                M[si * dd + sj] += v;
                if (si != sj) M[sj * dd + si] += v;
            }
            int pq = dd * (dd + 1) / 2;
            symPq[m] = (double *)malloc((size_t)pq * sizeof(double));
            if (!symPq[m]) { free(M); ok = 0; break; }
            for (int p = 0; p < dd; p++)
                for (int q2 = p; q2 < dd; q2++)
                    symPq[m][bar_pack(dd, p, q2)] =
                        (p == q2) ? M[p * dd + q2] : 2.0 * M[p * dd + q2];
            free(M);
        }
        if (!ok) {
            for (int m = 0; m < t->nsym; m++) free(symPq[m]);
            free(symPq);
            conic_matrix_free(E); free(d); conic_matrix_free(G); free(h); free(c); free(cones); free(cmem);
            free(rowKind); free(rowIdx); free(eqKind); free(eqIdx); free(eqAux);
            free(barOff); free(barPq);
            return PRIMAL_RES_ERR_ALLOC;
        }
        /* big-M rows on bar entries: +/- (entry) <= M. The cap is what makes the
         * first solve of this build answerable, not a bound of the model, so an
         * answer that sits on it is settled the same way the cut route settles
         * its own: after the loop, bar_cap_ray asks the MODEL whether it has a
         * recession direction and the measurement decides the verdict. */
        for (int j = 0; j < nb; j++) {
            for (int p = 0; p < barPq[j]; p++) {
                int v = barOff[j] + p;
                conic_matrix_set(G,r,v,1.0); h[r] = SDP_BIGM;
                rowKind[r] = CR_VARLO; rowIdx[r] = v; r++;
                conic_matrix_set(G,r,v,-1.0); h[r] = SDP_BIGM;
                rowKind[r] = CR_VARUP; rowIdx[r] = v; r++;
            }
        }
        /* barC into the objective */
        for (int k = 0; k < t->nbarC; k++) {
            int b = t->barC_bar[k], m = t->barC_sym[k], dd = t->barDim[b];
            int pq = dd * (dd + 1) / 2;
            for (int p = 0; p < pq; p++)
                c[barOff[b] + p] += s * t->barC_coef[k] * symPq[m][p];
        }
    }
    /* ---------- linear rows (bar A terms appended to each row) ---------- */
    for (int i = 0; i < ncon; i++) {
        if (t->bkc[i] == PRIMAL_BK_FX) {
            for (int k = 0; k < t->nbarA; k++) {
                if (t->barA_con[k] != i) continue;
                int b = t->barA_bar[k], m = t->barA_sym[k], dd = t->barDim[b];
                int pq = dd * (dd + 1) / 2;
                for (int p = 0; p < pq; p++)
                    conic_matrix_add(E,e,barOff[b]+p,t->barA_coef[k]*symPq[m][p]);
            }
            d[e] = t->blc[i];
            eqKind[e] = EQ_FXROW; eqIdx[e] = i; e++;
            continue;
        }
        if (t->bkc[i] == PRIMAL_BK_LO || t->bkc[i] == PRIMAL_BK_RA) {
            for (int k = 0; k < t->nbarA; k++) {
                if (t->barA_con[k] != i) continue;
                int b = t->barA_bar[k], m = t->barA_sym[k], dd = t->barDim[b];
                int pq = dd * (dd + 1) / 2;
                for (int p = 0; p < pq; p++)
                    conic_matrix_add(G,r,barOff[b]+p,t->barA_coef[k]*symPq[m][p]);
            }
            h[r] = -t->blc[i];
            rowKind[r] = CR_ROWLO; rowIdx[r] = i; r++;
        }
        if (t->bkc[i] == PRIMAL_BK_UP || t->bkc[i] == PRIMAL_BK_RA) {
            for (int k = 0; k < t->nbarA; k++) {
                if (t->barA_con[k] != i) continue;
                int b = t->barA_bar[k], m = t->barA_sym[k], dd = t->barDim[b];
                int pq = dd * (dd + 1) / 2;
                for (int p = 0; p < pq; p++)
                    conic_matrix_add(G,r,barOff[b]+p,-t->barA_coef[k]*symPq[m][p]);
            }
            h[r] = t->buc[i];
            rowKind[r] = CR_ROWUP; rowIdx[r] = i; r++;
        }
    }
    if (!conic_scalar_rows(t, E, G, e, eqIdx, r, rowKind, rowIdx)) {
        if (symPq) {
            for (int m = 0; m < t->nsym; m++) free(symPq[m]);
            free(symPq);
        }
        conic_matrix_free(E); free(d); conic_matrix_free(G); free(h); free(c); free(cones); free(cmem);
        free(rowKind); free(rowIdx); free(eqKind); free(eqIdx); free(eqAux);
        free(barOff); free(barPq);
        return PRIMAL_RES_ERR_ALLOC;
    }
    /* ---------- user cones ---------- */
    int ncones_solver = 0;
    if (nR > 0) {
        cones[ncones_solver].type = 0;
        cones[ncones_solver].nmem = nR;
        cones[ncones_solver].mem = NULL;
        ncones_solver++;
    }
    int *auxBase = (int *)malloc((size_t)(t->numcones > 0 ? t->numcones : 1) * sizeof(int));
    int nauxDone = 0;   /* auxiliary variables cursor */
    int *nlType = (int *)malloc((size_t)(nNlin > 0 ? nNlin : 1) * sizeof(int));
    double *nlAlpha = (double *)malloc((size_t)(nNlin > 0 ? nNlin : 1) * sizeof(double));
    int *nlMem = (int *)malloc((size_t)(3 * (nNlin > 0 ? nNlin : 1)) * sizeof(int));
    if (!auxBase || !nlType || !nlAlpha || !nlMem) {
        conic_matrix_free(E); free(d); conic_matrix_free(G); free(h); free(c); free(cones); free(cmem);
        free(rowKind); free(rowIdx); free(eqKind); free(eqIdx); free(eqAux); free(auxBase); free(nlType); free(nlAlpha); free(nlMem);
        return PRIMAL_RES_ERR_ALLOC;
    }
    /* ---------- user cones: nonlinear-cone pre-pass ----------
     * the nonnegativity rows of the members must be in the R_+ block
     * BEFORE the cut slots and the identity rows of the QUAD/RQUAD members */
    nNlin = 0;
    /* auxiliary base for ALL cones, in order of appearance */
    for (int k = 0; k < t->numcones; k++) {
        int ct = t->cone_type[k];
        if (ct == PRIMAL_CT_QUAD || ct == PRIMAL_CT_RQUAD) auxBase[k] = -1;
        else { auxBase[k] = nvar + nauxDone; nauxDone += 3; }
    }
    nauxDone = 0;
    for (int k = 0; k < t->numcones; k++) {
        int ct = t->cone_type[k];
        if (ct != PRIMAL_CT_PEXP && ct != PRIMAL_CT_DEXP &&
            ct != PRIMAL_CT_PPOW && ct != PRIMAL_CT_RPOW) continue;
        const int *mem = t->cone_mem[k];
        int sg = (ct == PRIMAL_CT_DEXP) ? -1 : 1;
        int A0 = auxBase[k];
        int nl = nNlin++;
        /* DEXP = PEXP in the auxiliary space (auxiliaries = signed members) */
        nlType[nl] = (ct == PRIMAL_CT_DEXP) ? PRIMAL_CT_PEXP : ct;
        nlAlpha[nl] = t->cone_param[k];
        for (int i = 0; i < 3; i++) {
            nlMem[3 * nl + i] = A0 + i;
            /* link equality: A_i - sg*m_i = 0 */
            eqKind[e] = EQ_LINK; eqIdx[e] = mem[i]; eqAux[e] = A0 + i;
            conic_matrix_set(E,e,A0+i,1.0); conic_matrix_set(E,e,mem[i],-(double)sg);
            d[e] = 0.0; e++;
        }
        nauxDone += 3;
        /* sign rows on the auxiliaries: A0 >= 0, A1 >= 0 */
        for (int i = 0; i < 2; i++) {
            conic_matrix_set(G,r,A0+i,1.0); h[r] = 0.0;
            rowKind[r] = CR_VARLO; rowIdx[r] = A0 + i; r++;
        }
    }

    for (int k = 0; k < t->numcones; k++) {
        int m = t->cone_nmem[k];
        const int *mem = t->cone_mem[k];
        if (t->cone_type[k] == PRIMAL_CT_QUAD) {
            auxBase[k] = -1;
            cones[ncones_solver].type = 1;
            cones[ncones_solver].nmem = m;
            cones[ncones_solver].mem = cmem + co;
            for (int i = 0; i < m; i++) {
                cmem[co] = mem[i];
                conic_matrix_set(G,r,mem[i],1.0);   /* s = x_member */
                h[r] = 0.0;
                rowKind[r] = CR_VARLO; rowIdx[r] = mem[i]; r++;
                co++;
            }
            ncones_solver++;
        } else if (t->cone_type[k] == PRIMAL_CT_RQUAD) {
            /* RQUAD members u=mem[0], v=mem[1], w_i=mem[2+i]: 2uv >= |w|^2,
             * u,v >= 0.  With T=(u+v)/sqrt2 and R=(u-v)/sqrt2, T^2-R^2 = 2uv,
             * so the block is the SOC (T, R, w) written DIRECTLY on the
             * members -- an orthogonal transform of two slack rows, exactly
             * like QUAD's identity rows.  It used to go through m+2 auxiliary
             * copies and m+2 link equalities; the members then had no cone row
             * of their own, H = G'Q(w)^-1 G was singular, NT was refused at
             * every iteration and the whole solve ran on the augmented LU
             * (SOCP 200 rotated: n=800, p=501, 6/6 LU steps, ~20 ms against
             * 0.5 ms for the same size unrotated).  The member duals are the
             * same: the old link multipliers were y_U=(lam_T+lam_R)/sqrt2,
             * y_V=(lam_T-lam_R)/sqrt2, y_W=lam_W, which is G'lam here. */
            double r2 = 1.0 / sqrt(2.0);
            cones[ncones_solver].type = 1;
            cones[ncones_solver].nmem = m;
            cones[ncones_solver].mem = cmem + co;
            cmem[co] = mem[0];
            conic_matrix_add(G,r,mem[0],r2); conic_matrix_add(G,r,mem[1],r2); h[r] = 0.0;
            rowKind[r] = CR_RQUAD_T; rowIdx[r] = k; r++; co++;
            cmem[co] = mem[1];
            conic_matrix_add(G,r,mem[0],r2); conic_matrix_add(G,r,mem[1],-r2); h[r] = 0.0;
            rowKind[r] = CR_RQUAD_R; rowIdx[r] = k; r++; co++;
            for (int i = 2; i < m; i++) {
                cmem[co] = mem[i];
                conic_matrix_set(G,r,mem[i],1.0); h[r] = 0.0;
                rowKind[r] = CR_VARLO; rowIdx[r] = mem[i]; r++; co++;
            }
            ncones_solver++;
        }
        /* nonlinear cones: no solver cone; signs and equalities already in the
         * pre-pass, tangent cuts handled in the outer loop */
    }

    int nCutAll = nCutMax + nCutPsd;
    int r_cut = r;   /* the cuts (conic + PSD) occupy [r_cut, r_cut+nCutAll) */
    if (getenv("GMB_DBG")) {
        fprintf(stderr, "  [phase] conic asm=%.4fs\n",
                (double)(clock() - g_phase_t0) / (double)CLOCKS_PER_SEC);
        g_phase_t0 = clock();
    }
    /* R_+ cone for the cuts: after the QUAD/RQUAD cones (positional layout) */
    int cutCone = -1;
    if (nCutAll > 0) {
        cutCone = ncones_solver;
        cones[cutCone].type = 0;
        cones[cutCone].mem = NULL;
        ncones_solver++;
    }

    /* ---------- tangent cuts + PSD cuts + iterative solve ---------- */
    int *cutcol = (int *)malloc((size_t)(3 * (nCutAll > 0 ? nCutAll : 1)) * sizeof(int));
    double *cuta = (double *)malloc((size_t)(3 * (nCutAll > 0 ? nCutAll : 1)) * sizeof(double));
    double *cuth = (double *)malloc((size_t)(nCutAll > 0 ? nCutAll : 1) * sizeof(double));
    double *xs = (double *)calloc((size_t)(ntot > 0 ? ntot : 1), sizeof(double));
    double *ys = (double *)calloc((size_t)(neq > 0 ? neq : 1), sizeof(double));
    double *lm = (double *)calloc((size_t)(K > 0 ? K : 1), sizeof(double));
    /* PSD scratch: eigen for each bar matrix */
    double *psd_eval = nb > 0 ? (double *)malloc((size_t)maxbardim * sizeof(double)) : NULL;
    double *psd_evec = nb > 0 ? (double *)malloc((size_t)maxbardim * (size_t)maxbardim * sizeof(double)) : NULL;
    double *psd_X = nb > 0 ? (double *)malloc((size_t)maxbardim * (size_t)maxbardim * sizeof(double)) : NULL;
    double *psd_cut_val = (nb > 0 && nCutPsd > 0)
        ? (double *)calloc((size_t)nCutPsd * (size_t)ntot, sizeof(double)) : NULL;
    double *psd_cut_rhs = (nb > 0 && nCutPsd > 0)
        ? (double *)malloc((size_t)nCutPsd * sizeof(double)) : NULL;
    int ncuts = 0;          /* nonlinear-cone cuts (3-col format) */
    int ncuts_psd = 0;      /* PSD cuts (dense over bar entries) */
    PRIMALrescodee rcs = PRIMAL_RES_OK;
    if (!cutcol || !cuta || !cuth || !xs || !ys || !lm || !auxBase ||
        (nb > 0 && (!psd_eval || !psd_evec || !psd_X || !psd_cut_val || !psd_cut_rhs))) {
        rcs = PRIMAL_RES_ERR_ALLOC;
    } else {
        double tol_out = (t->tol_co_pfeas < t->tol_co_dfeas) ? t->tol_co_pfeas : t->tol_co_dfeas;
        double tolv_psd = 1e-9 * (1.0 + (double)maxbardim);
        for (int round = 0;; round++) {
            if (budget && (budget->remaining <= 0 ||
                (budget->deadline >= 0.0 && (double)clock() >= budget->deadline))) {
                rcs = PRIMAL_RES_TRM_MAX_ITER;
                break;
            }
            /* cut rows: slots [r_cut, r_cut+nCutAll) */
            if (nCutAll > 0)
                conic_matrix_clear(G,r_cut);
            /* round 0: problems without cuts are often unbounded (the nonlinear
             * member variables have no G rows): add an initial tangent cut for
             * every cone right away */
            if (ncuts == 0 && nNlin > 0) {
                int nw = 0;
                double *sxv = (double *)calloc((size_t)ntot, sizeof(double));
                if(!sxv){rcs=PRIMAL_RES_ERR_ALLOC;break;}
                for (int k = 0; k < nNlin; k++) {
                    /* tangent at (u,v)=(1,0): the members are the auxiliaries */
                    sxv[nlMem[3 * k + 0]] = 1.0;
                    sxv[nlMem[3 * k + 1]] = 1.0;
                    sxv[nlMem[3 * k + 2]] = (nlType[k] == PRIMAL_CT_PPOW) ? 1.0 : 0.0;
                    nw += expp_add_cut(nlType[k], nlAlpha[k], nlMem + 3 * k, sxv,
                                       cutcol + 3 * nw, cuta + 3 * nw, cuth + nw);
                    sxv[nlMem[3 * k + 0]] = 0.0;
                    sxv[nlMem[3 * k + 1]] = 0.0;
                }
                free(sxv);
                ncuts = nw;
            }

            if (cutCone >= 0) cones[cutCone].nmem = ncuts + ncuts_psd;
            int rr = r_cut;
            for (int q = 0; q < ncuts; q++) {
                for (int i = 0; i < 3; i++)
                    conic_matrix_add(G,rr,cutcol[3*q+i],cuta[3*q+i]);
                h[rr] = cuth[q];
                rowKind[rr] = CR_CUT; rowIdx[rr] = -1;
                rr++;
            }
            for (int q = 0; q < ncuts_psd; q++) {
                const double *cv = psd_cut_val + (size_t)q * (size_t)ntot;
                for (int v = 0; v < ntot; v++)
                    if (cv[v] != 0.0) conic_matrix_add(G,rr,v,cv[v]);
                h[rr] = psd_cut_rhs[q];
                rowKind[rr] = CR_PSDCUT; rowIdx[rr] = -1;
                rr++;
            }
            if(E->failed||G->failed){rcs=PRIMAL_RES_ERR_ALLOC;break;}
            int Nsys = ntot + neq;
            for (int kk = 0; kk < ncones_solver; kk++) Nsys += cones[kk].nmem;
            /* Many small cones give a sparse augmented system well below 800:
             * the 100-cone SOCP benchmark is about 3x faster on that path.
             * Keep dense LU for a single large, dense-ish cone. */
            int sparse_conic = (Nsys >= 300 && ncones_solver >= 16) ||
                               (Nsys >= 800) || (getenv("GMB_SOCP_SPARSE") != NULL);
            /* Small SOC blocks with coordinate slacks and few equalities
             * also have little fill in the normal equations. */
            int prefer_sparse = !sparse_conic && Nsys >= 96 && neq <= 4 &&
                                ncones_solver >= 16 && !nb && !nNlin;
            int small_soc = 0;
            for (int kk = 0; prefer_sparse && kk < ncones_solver; kk++) {
                if (cones[kk].type == 0) continue;
                if (cones[kk].nmem != 3) prefer_sparse = 0;
                small_soc++;
            }
            prefer_sparse = prefer_sparse && small_soc >= 16;
            for (int i = 0; prefer_sparse && i < Nsys - ntot - neq; i++)
                if (G->row[i].nz != 1) prefer_sparse = 0;
            /* Small rotated blocks with fixed coordinates benefit from
             * eliminating those coordinates before factorization. Each
             * rotated slack row touches at most two variables. */
            if (!sparse_conic && !prefer_sparse && !nb && !nNlin &&
                Nsys >= 48 && neq == 0 && t->numcones >= 5) {
                int coordinate_blocks = 1, fixed_coordinate = 0;
                for (int k = 0; coordinate_blocks && k < t->numcones; k++) {
                    coordinate_blocks = t->cone_type[k] == PRIMAL_CT_RQUAD &&
                                        t->cone_nmem[k] <= 16;
                    if (coordinate_blocks)
                        for (int j = 0; j < t->cone_nmem[k]; j++)
                            fixed_coordinate |= t->bkx[t->cone_mem[k][j]] == PRIMAL_BK_FX;
                }
                prefer_sparse = coordinate_blocks && fixed_coordinate;
            }
            /* Try direct elimination on small fixed-axis rotated cones
             * without changing the dense fallback if their rows do not fit. */
            int iterative_sparse = sparse_conic || prefer_sparse;
            int direct_rotated = !iterative_sparse && !nb && !nNlin &&
                                 Nsys >= 32 && neq > 0 &&
                                 neq <= CONIC_EPIGRAPH_MAX_EQ && t->numcones >= 5 &&
                                 !getenv("GMB_SOCP_LDL");
            for (int k = 0; direct_rotated && k < t->numcones; k++) {
                const int *members = t->cone_mem[k];
                direct_rotated = t->cone_type[k] == PRIMAL_CT_RQUAD &&
                    t->cone_nmem[k] >= 2 &&
                    (t->bkx[members[0]] == PRIMAL_BK_FX || t->bkx[members[1]] == PRIMAL_BK_FX);
            }
            int st = iterative_sparse || direct_rotated
                ? conic_solve_fixed(t,
                    ntot,neq,E,d,c,ncones_solver,cones,G,h,rowKind,rowIdx,
                    t->tol_co_gap,tol_out,iter_cap(t->max_iter_intpnt),xs,ys,lm,!iterative_sparse,budget)
                : 1;
            if (!sparse_conic && st != 0)
                st = conic_dense_run(ntot,neq,E,d,c,ncones_solver,cones,G,h,
                    t->tol_co_gap,tol_out,iter_cap(t->max_iter_intpnt),xs,ys,lm,budget);
            /* A dense solve that fails gets one sparse attempt on the same
             * system before the round gives up; only a SUCCESS replaces its
             * status, so a model the dense path cannot answer (an infeasible
             * one, T101 C) keeps the code its verdict is built on.  Measured on
             * the MISOCP T212 (k-means, RQUAD + DJC): 5 of 25 dense node
             * relaxations stalled at gap ~0.1 with the auxiliary RQUAD form and
             * 10 of 32 with the direct one -- the branch-and-bound found the
             * optimum only by chance before and lost it after (2.0 for 1.0);
             * the sparse engine answers every one of them.  A dense solve
             * that succeeds is untouched.  The rescue uses the production
             * NT/LU engines only: with the opt-in GMB_SOCP_LDL backend one
             * T212 node still failed at -O0 and under sanitizers. */
            if (st != 0 && !sparse_conic && !prefer_sparse &&
                conic_sparse_run(ntot, neq, E, d, c, ncones_solver, cones, G, h,
                                  t->tol_co_gap, tol_out, iter_cap(t->max_iter_intpnt), xs, ys, lm,0,budget) == 0)
                st = 0;
            if (st != 0) {
                /* No point is published here. The iterate socp_solve left in
                 * xs/ys/lm is copied into t->x/barx/barsj by the publication
                 * block below, which this branch does not reach, so raising
                 * has_sol made the getters answer OK on the all-zero buffer
                 * opt_prepare left -- and getprimalinfeas, reading that same
                 * buffer, answered how much x = 0 violates the model (measured
                 * 2.0 on the bounded bar of T100 C). The verdict travels in rc. */
                t->solsta = PRIMAL_SOL_STA_UNKNOWN;
                rcs = st==2 ? PRIMAL_RES_ERR_ALLOC :
                      (st == 1) ? PRIMAL_RES_TRM_MAX_ITER : PRIMAL_RES_ERR_ARG;
                break;
            }
            {
                char pb[96];
                snprintf(pb, sizeof pb, "conic round %d, cuts %d+%d", round, ncuts, ncuts_psd);
                tprog(t, pb);
                cb_fire(t, PRIMAL_CALLBACK_CONIC);
            }
            /* Worst RELATIVE violation of the nonlinear cones. Each block is
             * read in its own homogeneous units (the t-space form of PPOW
             * shrinks a small t by 1/(a t^(a-1)): measured 6.4x on
             * regression_regularized, which accepted a 3.1e-8 violation against
             * a 1e-8 tolerance) and normalised by the block's own size, which
             * is how rel_pri normalises by 1+|b|. */
            double viol = 0.0;
            for (int k = 0; k < nNlin; k++) {
                const int *m = nlMem + 3 * k;
                double m0 = xs[m[0]], m1 = xs[m[1]], m2 = xs[m[2]];
                double a = nlAlpha[k], sc = fabs(m0), vk;
                if (fabs(m1) > sc) sc = fabs(m1);
                if (fabs(m2) > sc) sc = fabs(m2);
                if (nlType[k] == PRIMAL_CT_PEXP) {
                    vk = expp_fval(nlType[k], a, m1, m2) - m0;
                    if (-m1 > vk) vk = -m1;
                } else {
                    double p0 = m0 > 1e-8 ? m0 : 1e-8, p1 = m1 > 1e-8 ? m1 : 1e-8;
                    double g = (nlType[k] == PRIMAL_CT_RPOW ? sqrt(2.0) : 1.0)
                             * pow(p0, a) * pow(p1, 1.0 - a);
                    vk = fabs(m2) - g;
                    if (-m0 > vk) vk = -m0;
                    if (-m1 > vk) vk = -m1;
                }
                vk /= 1.0 + sc;
                if (vk > viol) viol = vk;
            }
            /* PSD violation: lambda_min(X_j) >= -tol for every bar */
            int psd_viol = 0;
            if (nb > 0) {
                for (int j = 0; j < nb && !psd_viol; j++) {
                    int dd = t->barDim[j];
                    for (int p = 0; p < dd; p++)
                        for (int q2 = 0; q2 < dd; q2++)
                            psd_X[p * dd + q2] = xs[barOff[j] +
                                bar_pack(dd, (p < q2 ? p : q2), (p < q2 ? q2 : p))];
                    dmat_eig_jacobi(dd, psd_X, psd_eval, psd_evec);
                    int imin = 0;
                    for (int q2 = 1; q2 < dd; q2++)
                        if (psd_eval[q2] < psd_eval[imin]) imin = q2;
                    if (psd_eval[imin] < -tolv_psd) psd_viol = 1;
                }
            }
            if (getenv("GMB_DBG")) fprintf(stderr,
                "round=%d ncuts=%d psd=%d rel_viol=%.3g tol=%.3g\n",
                round, ncuts, ncuts_psd, viol, tol_out);
            if (!(viol <= tol_out) || psd_viol) {
                /* not (yet) inside the cones: add cuts and repeat */
                if (round >= EXPP_MAXROUND) { rcs = PRIMAL_RES_TRM_MAX_ITER; break; }
                for (int k = 0; k < nNlin; k++) {
                    int nc = expp_add_cut(nlType[k], nlAlpha[k], nlMem + 3 * k,
                                          xs,
                                          cutcol + 3 * ncuts, cuta + 3 * ncuts, cuth + ncuts);
                    if (ncuts + ncuts_psd + nc > nCutAll) { rcs = PRIMAL_RES_ERR_ALLOC; break; }
                    ncuts += nc;
                }
                if (rcs != PRIMAL_RES_OK) break;
                /* PSD tangent cuts per violated bar */
                for (int j = 0; j < nb; j++) {
                    int dd = t->barDim[j];
                    for (int p = 0; p < dd; p++)
                        for (int q2 = 0; q2 < dd; q2++)
                            psd_X[p * dd + q2] = xs[barOff[j] +
                                bar_pack(dd, (p < q2 ? p : q2), (p < q2 ? q2 : p))];
                    dmat_eig_jacobi(dd, psd_X, psd_eval, psd_evec);
                    int imin = 0;
                    for (int q2 = 1; q2 < dd; q2++)
                        if (psd_eval[q2] < psd_eval[imin]) imin = q2;
                    double lam = psd_eval[imin];
                    if (lam >= -tolv_psd) continue;
                    if (ncuts + ncuts_psd >= nCutAll) { rcs = PRIMAL_RES_ERR_ALLOC; break; }
                    /* tangent to -lambda_min at X0: <UU',X> >= <UU',X0> - lam */
                    double *cv = psd_cut_val + (size_t)ncuts_psd * (size_t)ntot;
                    memset(cv, 0, (size_t)ntot * sizeof(double));
                    double proj0 = 0.0;
                    for (int p = 0; p < dd; p++)
                        for (int q2 = p; q2 < dd; q2++) {
                            double uu = psd_evec[p * dd + imin], vv = psd_evec[q2 * dd + imin];
                            double cval = (p == q2) ? uu * vv : 2.0 * uu * vv;
                            cv[barOff[j] + bar_pack(dd, p, q2)] = cval;
                            proj0 += cval * xs[barOff[j] + bar_pack(dd, p, q2)];
                        }
                    psd_cut_rhs[ncuts_psd] = proj0 - lam;
                    ncuts_psd++;
                }
                if (rcs != PRIMAL_RES_OK) break;
                continue;
            }
            break;  /* converged */
        }
    }
    /* ---------- the cap is not a constraint of the model ----------
     * Same question the outer approximation asks of its own answer, same code
     * deciding it: a bar entry on +-SDP_BIGM stopped on a bound this build
     * invented. Anything but OK here leaves the route on its non-answer
     * cleanup below -- no point, no publication. */
    if (rcs == PRIMAL_RES_OK && nb > 0)
        rcs = bar_cap_verdict(t, s, symPq, nb, barOff, barPq, xs);
    if (rcs != PRIMAL_RES_OK) {
        free(xs); free(ys); free(lm); conic_matrix_free(E); free(d); conic_matrix_free(G); free(h); free(c);
        free(cones); free(cmem); free(rowKind); free(rowIdx); free(eqKind); free(eqIdx); free(eqAux);
        free(auxBase); free(nlType); free(nlAlpha); free(nlMem);
        free(cutcol); free(cuta); free(cuth);
        if (nb > 0) {
            for (int m = 0; m < t->nsym; m++) free(symPq[m]);
            free(symPq); free(psd_eval); free(psd_evec); free(psd_X);
            free(psd_cut_val); free(psd_cut_rhs);
            free(barOff); free(barPq);
        }
        return rcs;
    }

    /* ---------- primal ---------- */
    for (int j = 0; j < nvar; j++) t->x[j] = xs[j];
    /* bar primal: map the compressed entries to the dense matrices */
    for (int j = 0; j < nb; j++) {
        int dd = t->barDim[j];
        double *X = t->barx[j];
        for (int k = 0; k < dd * dd; k++) X[k] = 0.0;
        for (int p = 0; p < dd; p++)
            for (int q2 = 0; q2 < dd; q2++)
                X[p * dd + q2] = xs[barOff[j] +
                    bar_pack(dd, (p < q2 ? p : q2), (p < q2 ? q2 : p))];
    }
    /* bar dual (approx): Z_j = C_j - sum_i y_i A^i, same convention as the
     * SDP path (computed after t->y is final, see below) */
    /* ---------- duals ---------- */
    double *ymin = (double *)calloc((size_t)(ncon > 0 ? ncon : 1), sizeof(double));
    double *zmin = (double *)calloc((size_t)ntot, sizeof(double));
    if (!ymin || !zmin) {
        free(ymin); free(zmin); free(xs); free(ys); free(lm); conic_matrix_free(E); free(d);
        conic_matrix_free(G); free(h); free(c); free(cones); free(cmem);
        free(rowKind); free(rowIdx); free(eqKind); free(eqIdx); free(eqAux); free(auxBase); free(nlType); free(nlAlpha); free(nlMem); free(cutcol); free(cuta); free(cuth);
        return PRIMAL_RES_ERR_ALLOC;
    }
    for (int q = 0; q < r; q++) {
        double lam = lm[q];
        if (lam == 0.0) continue;
        if (rowKind[q] == CR_RQUAD_T || rowKind[q] == CR_RQUAD_R) {
            /* zmin -= G'lam on the two head members (rowIdx = cone index) */
            const int *mem = t->cone_mem[rowIdx[q]];
            double r2 = 1.0 / sqrt(2.0);
            zmin[mem[0]] -= r2 * lam;
            zmin[mem[1]] -= (rowKind[q] == CR_RQUAD_T ? r2 : -r2) * lam;
            continue;
        }
        /* Constraint indices are independent of variable indices.
         * Only variable bounds on internal columns are omitted. */
        int idx = rowIdx[q];
        switch (rowKind[q]) {
            case CR_ROWLO: ymin[idx] -= lam; break;
            case CR_ROWUP: ymin[idx] += lam; break;
            case CR_VARLO: if (idx < nvar) zmin[idx] -= lam; break;
            case CR_VARUP:
            case CR_VARNEG: if (idx < nvar) zmin[idx] += lam; break;
            case CR_CUT:
                {
                    int ci = q - r_cut;
                    if (ci >= 0 && ci < nCutAll) {
                        for (int i = 0; i < 3; i++) {
                            int col = cutcol[3 * ci + i];
                            if (col >= 0 && col < ntot)
                                zmin[col] -= cuta[3 * ci + i] * lam;
                        }
                    }
                }
                break;
            case CR_PSDCUT:
                /* A PSD tangent lives on bar columns only, and the bar dual is
                 * assembled below from t->y and the model's own barA/barC terms
                 * -- the same convention the cut route publishes, where tangent
                 * multipliers are deliberately not in Z_j. Reading this row as a
                 * nonlinear cut would index cutcol slots that were never written. */
                break;
            default: break;
        }
    }
    for (int q = 0; q < e; q++) {
        double ye = ys[q];
        if (ye == 0.0) continue;
        switch (eqKind[q]) {
            case EQ_FXVAR: zmin[eqIdx[q]] += ye; break;
            case EQ_LINK:
                zmin[eqAux[q]] += ye;
                zmin[eqIdx[q]] -= ye;
                break;
            default: break;
        }
    }
    /* FX rows: ymin_i = +y_eq (E row = a_i) */
    for (int q = 0; q < e; q++)
        if (eqKind[q] == EQ_FXROW) ymin[eqIdx[q]] += ys[q];

    for (int i = 0; i < ncon; i++) {
        double yy = s * ymin[i];
        t->y[i]   = yy;
        t->slc[i] = yy < 0.0 ? yy : 0.0;
        t->suc[i] = yy > 0.0 ? yy : 0.0;
    }
    /* Deviation, measured by T101 I: a cone member's dual lives in the multipliers
     * of the TANGENT rows, and those are the outer approximation, not the model --
     * lifting them would be the hole T89 warns about for Z_j. So a member of a cone
     * publishes slx+sux = 0 here even where the block's dual is (5/3,-4/3,1), and
     * the cone's dual feasibility is read from c and y instead (cone_dual_worst). */
    for (int j = 0; j < nvar; j++) {
        double zz = s * zmin[j];
        t->slx[j] = zz < 0.0 ? zz : 0.0;
        t->sux[j] = zz > 0.0 ? zz : 0.0;
    }

    /* ---------- bar duals (after t->y is final: same convention as SDP) --- */
    for (int j = 0; j < nb; j++) {
        int dd = t->barDim[j];
        double *Z = t->barsj[j];
        for (int k = 0; k < dd * dd; k++) Z[k] = 0.0;
        for (int k = 0; k < t->nbarC; k++) {
            if (t->barC_bar[k] != j) continue;
            int m = t->barC_sym[k];
            double cf = t->barC_coef[k];
            for (int q2 = 0; q2 < t->sym_nnz[m]; q2++) {
                int si = t->sym_subi[m][q2], sj = t->sym_subj[m][q2];
                double v = cf * t->sym_val[m][q2];
                Z[si * dd + sj] += v;
                if (si != sj) Z[sj * dd + si] += v;
            }
        }
        for (int k = 0; k < t->nbarA; k++) {
            if (t->barA_bar[k] != j) continue;
            int m = t->barA_sym[k];
            double cf = t->y[t->barA_con[k]] * t->barA_coef[k];
            for (int q2 = 0; q2 < t->sym_nnz[m]; q2++) {
                int si = t->sym_subi[m][q2], sj = t->sym_subj[m][q2];
                double v = cf * t->sym_val[m][q2];
                Z[si * dd + sj] += v;
                if (si != sj) Z[sj * dd + si] += v;
            }
        }
    }

    /* ---------- objective ---------- */
    double po = t->cfix;
    for (int j = 0; j < nvar; j++) po += t->c[j] * t->x[j];
    /* barC contribution: <C_j, X_j> via the compressed form */
    for (int k = 0; k < t->nbarC; k++) {
        int b = t->barC_bar[k], m = t->barC_sym[k], dd = t->barDim[b];
        double tr = 0.0;
        for (int p = 0; p < dd; p++)
            for (int q2 = p; q2 < dd; q2++)
                tr += symPq[m][bar_pack(dd, p, q2)] * t->barx[b][p * dd + q2];
        po += t->barC_coef[k] * tr;
    }
    t->pobj = po;

    /* Only the rows the last round solved: K also counts every cut slot the
     * outer loop could still have filled, whose h was never written.  Summing
     * them added 0 * garbage, which is NaN whenever the recycled memory held a
     * NaN or Inf -- T100 I and T100 M published dobj = NaN in 2 suite runs of 7,
     * depending on what earlier tests left on the heap (attempts.md F89). */
    int ksolved = r_cut + ncuts + ncuts_psd;
    if (ksolved > K) ksolved = K;
    double dob = 0.0;
    for (int q = 0; q < neq; q++) dob += d[q] * ys[q];
    for (int q = 0; q < ksolved; q++) dob += h[q] * lm[q];
    /* cfix is a term of the objective as written (pobj starts from it above), so
     * it sits OUTSIDE the sense factor: inside, -s*(dob+cfix) misses by 2*cfix. */
    t->dobj = -s * dob + t->cfix;

    t->has_sol = 1;
    t->solsta = PRIMAL_SOL_STA_OPTIMAL;
    tlog(t, "conic optimal solution found\n");

    free(ymin); free(zmin); free(xs); free(ys); free(lm); conic_matrix_free(E); free(d);
    conic_matrix_free(G); free(h); free(c); free(cones); free(cmem);
    free(rowKind); free(rowIdx); free(eqKind); free(eqIdx); free(eqAux); free(auxBase); free(nlType); free(nlAlpha); free(nlMem); free(cutcol); free(cuta); free(cuth);
    if (nb > 0) {
        for (int m = 0; m < t->nsym; m++) free(symPq[m]);
        free(symPq); free(psd_eval); free(psd_evec); free(psd_X);
        free(psd_cut_val); free(psd_cut_rhs);
        free(barOff); free(barPq);
    }
    return PRIMAL_RES_OK;
}

/* allocate/reset solution buffers for any task (dispatcher + shadow tasks) */
