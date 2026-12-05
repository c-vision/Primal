/*
 * PrimalSolver - a convex optimization solver in C99.
 * Copyright 2026 Gaetano Minardi
 * SPDX-License-Identifier: Apache-2.0
 */
#include "primal_priv.h"
#include <limits.h>
#include <stdint.h>

/* A binary gate bounds the head of a unit-scale exponential cone by
 * 1 + U*y. Valid on/off support planes give a linear relaxation. Bound
 * propagation and sparse affine substitutions compact it before a
 * dual-simplex search whose dictionaries share newly separated cuts. */

enum { GATE_N = 192, GATE_M = 800, GATE_K = 3, GATE_GRID = 9 };

typedef struct {
    int active;
    double a[GATE_N], lo, hi, error;
} GateRow;

typedef struct {
    double a[GATE_N], offset, error;
} GateAffine;

typedef struct {
    int n, m, cones, size, columns[GATE_N], integer[GATE_N], alive[GATE_N];
    double lo[GATE_N], hi[GATE_N], lx[GATE_N], ux[GATE_N];
    double lc[GATE_M], uc[GATE_M];
    GateRow row[GATE_M];
    GateAffine lift[GATE_N], obj, cone[GATE_K][3];
    double angle[GATE_K];
} GateModel;

static double gate_round(double x) {
    return x > 0.0 ? nextafter(x*(1.0+16.0*DBL_EPSILON),INFINITY) : x;
}

static double gate_radius(const GateModel *p, int j) {
    return fmax(fabs(p->lo[j]),fabs(p->hi[j]));
}

static double gate_error(double error, double weight) {
    return error == 0.0 ? 0.0 : error*weight;
}

static double gate_sum_error(double a, double b, double sum) {
    double z = sum-a;
    return fabs((a-(sum-z))+(b-z));
}

static double gate_add(double a, double b, int up) {
    double v = a+b;
    if (!isfinite(v)) return v;
    double z = v-a, e = (a-(v-z))+(b-z);
    if (up ? e > 0.0 : e < 0.0) return nextafter(v,up ? INFINITY : -INFINITY);
    return v;
}

static double gate_product(double a, double b, int up) {
    if (a == 0.0 || b == 0.0) return 0.0;
    double v = a*b;
    if (!isfinite(v)) return v;
    double e = fma(a,b,-v);
    if (up ? e > 0.0 : e < 0.0) return nextafter(v,up ? INFINITY : -INFINITY);
    return v;
}

static double gate_quotient(double a, double b, int up) {
    double v = a/b;
    if (!isfinite(v)) return v;
    double e = fma(-v,b,a);
    if (b < 0.0) e = -e;
    if (up ? e > 0.0 : e < 0.0) return nextafter(v,up ? INFINITY : -INFINITY);
    return v;
}

static int gate_columns(const GateRow *r, int n, int *ids, int limit) {
    int k = 0;
    for (int j = 0; j < n; j++) if (r->a[j] != 0.0) {
        if (k == limit) return -1;
        ids[k++] = j;
    }
    return k;
}

static int gate_singletons(GateModel *p) {
    for (int i = 0; i < p->m; i++) if (p->row[i].active) {
        GateRow *r = &p->row[i];
        int ids[1], n = gate_columns(r,p->n,ids,1);
        if (n < 0) continue;
        double l = gate_add(r->lo,-r->error,0);
        double u = gate_add(r->hi,r->error,1);
        if (n == 0) {
            if (!(l <= 0.0 && u >= 0.0)) return 0;
        } else {
            int j = ids[0]; double a = r->a[j];
            double lo = gate_quotient(a > 0.0 ? l : u,a,0);
            double hi = gate_quotient(a > 0.0 ? u : l,a,1);
            if (p->integer[j]) { lo = ceil(lo); hi = floor(hi); }
            p->lo[j] = fmax(p->lo[j],lo);
            p->hi[j] = fmin(p->hi[j],hi);
            if (!(p->lo[j]<=p->hi[j])) return 0;
        }
        r->active = 0;
    }
    return 1;
}

static GateRow *gate_row(GateModel *p) {
    for (int i = 0; i < p->m; i++) if (!p->row[i].active) {
        memset(&p->row[i],0,sizeof(p->row[i]));
        p->row[i].active=1;
        return &p->row[i];
    }
    if (p->m == GATE_M) return NULL;
    GateRow *r = &p->row[p->m++];
    r->active = 1;
    return r;
}

static int gate_cone(PRIMALtask_t t, GateModel *p, int k, int *gate, double *limit) {
    const int *m=t->cone_mem[k];
    if (t->cone_type[k]!=PRIMAL_CT_PEXP || t->cone_nmem[k]!=3 ||
        p->lo[m[1]]!=1.0 || p->hi[m[1]]!=1.0) return 0;
    int head=-1;
    for (int i=0;i<p->m;i++) {
        const GateRow *r=&p->row[i];
        int ids[2];
        if (!r->active || r->lo!=r->hi || r->lo!=r->a[m[0]] ||
            fabs(r->a[m[0]])!=1.0 || gate_columns(r,p->n,ids,2)!=2) continue;
        head=ids[0]==m[0]?ids[1]:ids[0];
        if (r->a[head]!=-r->a[m[0]]) return 0;
        break;
    }
    if (head<0) return 0;
    for (int i=0;i<p->m;i++) {
        const GateRow *r=&p->row[i];
        int ids[2];
        if (!r->active || fabs(r->a[head])!=1.0 || gate_columns(r,p->n,ids,2)!=2) continue;
        int b=ids[0]==head?ids[1]:ids[0];
        double a=r->a[head], cap=-a*r->a[b];
        if ((a>0.0?r->hi:r->lo)==0.0 && cap>0.0 && cap<=32.0 && p->integer[b] &&
            p->lo[b]==0.0 && p->hi[b]==1.0) {
            *gate=b;*limit=cap;
            return 1;
        }
    }
    return 0;
}

/* Return a^T x <= rhs. The intercept of the tangent with rounded
 * slope d uses log(d), so it stays valid for that slope. */
static int gate_cut(const GateModel *p, int k, double z, double *a, double *rhs) {
    const GateAffine *h=&p->cone[k][0], *v=&p->cone[k][1], *y=&p->cone[k][2];
    double d=exp(z);
    if (!(d>0.0 && isfinite(d) && fabs(z)<=32.0)) return 0;
    double intercept=d*(1.0-log(d));
    intercept-=64.0*DBL_EPSILON*(1.0+fabs(intercept)+d*(1.0+fabs(z)));
    double g=0.0, b=intercept;
    if (d>=1.0) { g=1.0-intercept; b=1.0; }
    double offset=h->offset-d*v->offset+g*y->offset-b;
    double mag=1.0+fabs(h->offset)+d*fabs(v->offset)+fabs(g*y->offset)+fabs(b);
    for (int j=0;j<p->n;j++) {
        a[j]=-h->a[j]+d*v->a[j]-g*y->a[j];
        if (a[j]!=0.0 && !isfinite(a[j])) return 0;
        double w=fabs(h->a[j])+d*fabs(v->a[j])+fabs(g*y->a[j]);
        if (w!=0.0) mag+=w*gate_radius(p,j);
    }
    *rhs=gate_add(offset,gate_round(h->error+d*v->error+fabs(g)*y->error+
                                  64.0*DBL_EPSILON*mag),1);
    return isfinite(*rhs);
}

static int gate_propagate(GateModel *p);

static int gate_input(PRIMALtask_t t, GateModel *p) {
    int bits=0;
    p->n=t->numvar;p->m=t->numcon;p->cones=t->numcones;
    p->obj.offset=t->cfix;
    for (int i=0;i<p->m;i++) {
        GateRow *r=&p->row[i];r->active=1;
        bound_range(t->bkc[i],t->blc[i],t->buc[i],&r->lo,&r->hi);
        p->lc[i]=r->lo;p->uc[i]=r->hi;
        if (!(r->lo<=r->hi) || r->lo>1e8 || r->hi< -1e8) return 0;
    }
    for (int j=0;j<p->n;j++) {
        int type=t->vartype[j];
        if (type!=PRIMAL_VAR_TYPE_CONT && type!=PRIMAL_VAR_TYPE_INT && type!=PRIMAL_VAR_TYPE_INT_BIN)
            return 0;
        p->alive[j]=1;
        p->integer[j]=type!=PRIMAL_VAR_TYPE_CONT;
        bits+=p->integer[j];
        p->obj.a[j]=t->c[j];p->lift[j].a[j]=1.0;
        double l,u;
        bound_range(t->bkx[j],t->blx[j],t->bux[j],&l,&u);
        if (type==PRIMAL_VAR_TYPE_INT_BIN) { l=fmax(l,0.0);u=fmin(u,1.0); }
        p->lo[j]=p->lx[j]=l;p->hi[j]=p->ux[j]=u;
        if (!(l<=u)||!isfinite(t->c[j])) return 0;
        const Col *col=&t->cols[j];
        for (int k=0;k<col->nz;k++) {
            double *a=&p->row[col->sub[k]].a[j], v=col->val[k];
            if (*a!=0.0||!isfinite(v)||fabs(v)>1e6||(v!=0.0&&fabs(v)<1e-12)) return 0;
            *a=v;
        }
    }
    if (bits<2 || !gate_singletons(p)) return 0;
    if (!gate_propagate(p)) return 0;
    for (int j=0;j<p->n;j++) if (p->integer[j] && !(p->lo[j]>=0.0 && p->hi[j]<=1.0)) return 0;
    for (int k=0;k<p->cones;k++) {
        int gate;double limit;
        if (!gate_cone(t,p,k,&gate,&limit)) return 0;
        p->cone[k][0].a[t->cone_mem[k][0]]=1.0;
        p->cone[k][1].a[t->cone_mem[k][2]]=1.0;
        p->cone[k][2].a[gate]=1.0;
        /* Until propagation, cone coordinates can be unbounded.
         * The exact singleton cap on the gate bounds the head and tail. */
        int h=t->cone_mem[k][0], z=t->cone_mem[k][2];
        p->hi[h]=fmin(p->hi[h],gate_add(1.0,limit,1));
        p->angle[k]=log1p(limit);
        p->hi[z]=fmin(p->hi[z],nextafter(p->angle[k]+32.0*DBL_EPSILON*(1.0+p->angle[k]),INFINITY));
        p->lo[h]=fmax(p->lo[h],0.0);
    }
    return 1;
}

static int gate_propagate(GateModel *p) {
    for (int pass=0;pass<14;pass++) {
        int changed=0;
        for (int i=0;i<p->m;i++) if (p->row[i].active) {
            GateRow *r=&p->row[i];
            int id[GATE_N], count=gate_columns(r,p->n,id,GATE_N);
            double a[GATE_N],b[GATE_N],lo=0.0,up=0.0;
            int missing_lo=0, missing_hi=0;
            for (int k=0;k<count;k++) {
                int j=id[k];double v=r->a[j];
                a[k]=gate_product(v,v>0.0?p->lo[j]:p->hi[j],0);
                b[k]=gate_product(v,v>0.0?p->hi[j]:p->lo[j],1);
                if (isfinite(a[k])) lo=gate_add(lo,a[k],0);else missing_lo++;
                if (isfinite(b[k])) up=gate_add(up,b[k],1);else missing_hi++;
            }
            double lower=gate_add(r->lo,-r->error,0);
            double upper=gate_add(r->hi,r->error,1);
            for (int k=0;k<count;k++) {
                int j=id[k]; double v=r->a[j];
                int has_a=isfinite(a[k]),has_b=isfinite(b[k]);
                double left=-INFINITY,right=INFINITY;
                if (missing_hi==!has_b) left=gate_add(lower,-gate_add(up,has_b?-b[k]:0.0,1),0);
                if (missing_lo==!has_a) right=gate_add(upper,-gate_add(lo,has_a?-a[k]:0.0,0),1);
                double l=gate_quotient(v>0.0?left:right,v,0);
                double u=gate_quotient(v>0.0?right:left,v,1);
                if (p->integer[j]) { l=ceil(l);u=floor(u); }
                if (l>p->lo[j]) { changed|=l-p->lo[j]>1e-9;p->lo[j]=l; }
                if (u<p->hi[j]) { changed|=p->hi[j]-u>1e-9;p->hi[j]=u; }
                if (p->lo[j]>p->hi[j]) return 0;
            }
        }
        if (!changed) break;
    }
    return 1;
}

static int gate_valid_box(const GateModel *p) {
    for (int j=0;j<p->n;j++)
        if (!(p->lo[j]<=p->hi[j]) || p->lo[j]>1e8 || p->hi[j]<-1e8) return 0;
    return 1;
}

static void gate_dominance(GateModel *p) {
    for (int j=0;j<p->n;j++) if (p->alive[j]) {
        int can_lo=isfinite(p->lo[j]) && p->obj.a[j]>=0.0;
        int can_hi=isfinite(p->hi[j]) && p->obj.a[j]<=0.0;
        for (int k=0;k<p->cones;k++)
            for (int l=0;l<3;l++) if (p->cone[k][l].a[j]!=0.0) can_lo=can_hi=0;
        for (int i=0;i<p->m && (can_lo||can_hi);i++) if (p->row[i].active) {
            GateRow *r=&p->row[i];double a=r->a[j];
            if (a>0.0) { can_lo&=!isfinite(r->lo);can_hi&=!isfinite(r->hi); }
            if (a<0.0) { can_lo&=!isfinite(r->hi);can_hi&=!isfinite(r->lo); }
        }
        if (can_hi) p->lo[j]=p->hi[j];
        else if (can_lo) p->hi[j]=p->lo[j];
    }
}

/* Substitute the nominal affine expression and return a bound on the
 * total perturbation over the current box. No finite error is assumed
 * in a coordinate whose magnitude cannot yet be bounded. */
static double gate_fold(const GateModel *p, double *a, int j, const GateAffine *x) {
    double alpha=a[j],error=fabs(alpha)*x->error;
    a[j]=0.0;
    for (int k=0;k<p->n;k++) if (x->a[k]!=0.0) {
        double product=alpha*x->a[k], v=a[k]+product;
        double e=fabs(fma(alpha,x->a[k],-product))+gate_sum_error(a[k],product,v);
        if (fabs(v)<1e-14 && isfinite(gate_radius(p,k))) { e+=fabs(v);v=0.0; }
        error+=gate_error(e,gate_radius(p,k));
        a[k]=v;
    }
    return gate_round(error);
}

static int gate_affine_fold(const GateModel *p, GateAffine *f, int j, const GateAffine *x) {
    double a=f->a[j];
    if (a==0.0) return 1;
    double v=a*x->offset, shift=f->offset+v;
    double err=fabs(fma(a,x->offset,-v))+gate_sum_error(f->offset,v,shift);
    f->offset=shift;
    f->error=gate_round(f->error+err+gate_fold(p,f->a,j,x));
    return isfinite(f->error)&&isfinite(f->offset);
}

static int gate_substitute(GateModel *p,int j, int eq) {
    double lo=p->lo[j],hi=p->hi[j];
    GateAffine form={0};
    if (eq>=0) {
        GateRow *r=&p->row[eq];
        double d=r->a[j];
        form.offset=r->lo/d;
        double err=fabs(fma(-form.offset,d,r->lo)/d);
        if (!p->integer[j]) err+=r->error/fabs(d);
        for (int k=0;k<p->n;k++) if (k!=j && r->a[k]!=0.0) {
            form.a[k]=-r->a[k]/d;
            double e=fabs(fma(form.a[k],d,r->a[k])/d);
            err+=gate_error(e,gate_radius(p,k));
        }
        form.error=gate_round(err);
        if (!isfinite(form.error)||!isfinite(form.offset)) return 0;
        r->active=0;
    } else {
        form.offset=lo;
    }
    for (int i=0;i<p->m;i++) if (p->row[i].active && p->row[i].a[j]!=0.0) {
        GateRow *r=&p->row[i];
        double a=r->a[j], v=a*form.offset;
        double l=r->lo-v,u=r->hi-v;
        double el=isfinite(l)?gate_sum_error(r->lo,-v,l):0.0;
        double eu=isfinite(u)?gate_sum_error(r->hi,-v,u):0.0;
        r->lo=l;r->hi=u;
        r->error=gate_round(r->error+fmax(el,eu)+fabs(fma(a,form.offset,-v))+
                            gate_fold(p,r->a,j,&form));
        if (!isfinite(r->error)) return 0;
    }
    if (!gate_affine_fold(p,&p->obj,j,&form)) return 0;
    for (int k=0;k<p->cones;k++) for (int l=0;l<3;l++)
        if (!gate_affine_fold(p,&p->cone[k][l],j,&form)) return 0;
    for (int k=0;k<p->n;k++)
        if (!gate_affine_fold(p,&p->lift[k],j,&form)) return 0;
    p->alive[j]=0;
    if (eq>=0 && (isfinite(lo)||isfinite(hi))) {
        GateRow *r=gate_row(p);
        if (!r) return 0;
        memcpy(r->a,form.a,(size_t)p->n*sizeof(*r->a));
        r->lo=gate_add(lo,-form.offset,0);r->hi=gate_add(hi,-form.offset,1);
        r->error=form.error;
    }
    return 1;
}

static int gate_integer_eq(const GateModel *p, const GateRow *r, const int *ids, int count) {
    if (r->error>=0.25 || r->lo!=floor(r->lo)) return 0;
    for (int k=0;k<count;k++) {
        int j=ids[k];
        if (!p->integer[j] || r->a[j]!=floor(r->a[j])) return 0;
    }
    return 1;
}

static int gate_reduce(GateModel *p) {
    for (int phase=0;phase<5;phase++) {
        for (;;) {
            if (!gate_singletons(p)) return 0;
            int fixed=0;
            for (int j=0;j<p->n;j++) if (p->alive[j] && p->lo[j]==p->hi[j]) {
                if (!isfinite(p->lo[j])||!gate_substitute(p,j,-1)) return 0;
                fixed=1;
            }
            if (fixed) continue;
            int deg[GATE_N]={0};
            for (int i=0;i<p->m;i++) if (p->row[i].active)
                for (int j=0;j<p->n;j++) deg[j]+=p->row[i].a[j]!=0.0;
            int row=-1,col=-1,score=INT_MAX;
            for (int i=0;i<p->m;i++) {
                const GateRow *r=&p->row[i];
                int ids[GATE_N];
                if (!r->active||r->lo!=r->hi||!isfinite(r->lo)) continue;
                int count=gate_columns(r,p->n,ids,GATE_N);
                for (int k=0;k<count;k++) {
                    int j=ids[k];double d=r->a[j];
                    if (fabs(d)<0.03 || (p->integer[j] &&
                        (fabs(d)!=1.0 || !gate_integer_eq(p,r,ids,count)))) continue;
                    int sides=isfinite(p->lo[j])+isfinite(p->hi[j]);
                    int fill=(count-1)*(deg[j]-1+sides);
                    if (fill>22 || (deg[j]+sides>=7 && count>=3)) continue;
                    if (fabs(d)!=1.0) {
                        int safe=1;
                        for (int q=0;q<count;q++) if (q!=k && !isfinite(gate_radius(p,ids[q]))) safe=0;
                        if (!safe) continue;
                    }
                    int key=1024*fill+512*p->integer[j]+32*deg[j]+count;
                    if (key<score) { score=key;row=i;col=j; }
                }
            }
            if (col<0) break;
            if (!gate_substitute(p,col,row)) return 0;
        }
        if (!gate_propagate(p)) return 0;
        if (!gate_valid_box(p)) return 0;
        gate_dominance(p);
    }
    for (int j=0;j<p->n;j++) if (p->alive[j]) {
        if (!(p->lo[j]>=-1e8 && p->hi[j]<=1e8)) return 0;
        p->columns[p->size++]=j;
    }
    return p->size>0;
}
enum { GATE_PHYS = 80, GATE_BASE = 384, GATE_BITS = 48, GATE_CUTS = 72,
       GATE_ROWS = GATE_BASE+GATE_CUTS, GATE_COLS = GATE_PHYS+GATE_ROWS };

typedef struct {
    double a[GATE_PHYS], rhs;
} GateInequality;

typedef struct {
    int cuts;
    short basic[GATE_ROWS], nonbasic[GATE_PHYS];
    double value[GATE_ROWS*(GATE_PHYS+1)], red[GATE_PHYS+1];
} GateDictionary;

typedef struct {
    PRIMALtask_t task;
    const GateModel *model;
    int rows, cuts, n, stride, count, bit[GATE_BITS], node_count, failed;
    short slack[GATE_BITS][2];
    int bit_index[GATE_PHYS], branch_row[GATE_BASE];
    double objective[GATE_PHYS], box[GATE_PHYS], constant, objective_error;
    double best, bound, best_x[GATE_N], ftol, itol, gap, stop;
    GateInequality row[GATE_ROWS];
    GateDictionary *path;
} GateSearch;

static double gate_shifted(const GateModel *p, const double *a, double offset, double *error) {
    double v=offset, scale=fabs(offset);
    for (int k=0;k<p->size;k++) {
        int j=p->columns[k];
        double w=a[j]*p->lo[j];
        v+=w;scale+=fabs(w);
    }
    *error=gate_round(*error+128.0*DBL_EPSILON*scale);
    return v;
}

static int gate_inequality(GateSearch *s, GateInequality *row,
                           const double *a, double rhs, double error, double sign) {
    const GateModel *p=s->model;
    double v=gate_shifted(p,a,0.0,&error);
    for (int k=0;k<s->n;k++) row->a[k]=sign*a[p->columns[k]];
    row->rhs=gate_add(sign*(rhs-v),error+4.0*DBL_EPSILON*(fabs(rhs)+fabs(v)),1);
    return isfinite(row->rhs);
}

static int gate_base(GateSearch *s, const GateModel *p) {
    s->n=p->size;s->stride=s->n+1;
    s->constant=gate_shifted(p,p->obj.a,p->obj.offset,&s->objective_error);
    for (int i=0;i<p->m;i++) if (p->row[i].active) {
        const GateRow *r=&p->row[i];
        double lo=0.0,hi=0.0;
        for (int k=0;k<s->n;k++) {
            int j=p->columns[k];double a=r->a[j];
            if (a==0.0) continue;
            lo=gate_add(lo,gate_product(a,a>0.0?p->lo[j]:p->hi[j],0),0);
            hi=gate_add(hi,gate_product(a,a>0.0?p->hi[j]:p->lo[j],1),1);
        }
        if (isfinite(r->hi) && hi>gate_add(r->hi,r->error,1)) {
            if (s->rows>=GATE_BASE || !gate_inequality(s,&s->row[s->rows++],
                                                       r->a,r->hi,r->error,1.0)) return 0;
        }
        if (isfinite(r->lo) && lo<gate_add(r->lo,-r->error,0)) {
            if (s->rows>=GATE_BASE || !gate_inequality(s,&s->row[s->rows++],
                                                       r->a,r->lo,r->error,-1.0)) return 0;
        }
    }
    for (int k=0;k<s->n;k++) {
        int j=p->columns[k];
        s->objective[k]=p->obj.a[j];
        s->box[k]=gate_add(p->hi[j],-p->lo[j],1);
        s->bit_index[k]=-1;
        if (s->rows>=GATE_BASE || !isfinite(s->box[k])) return 0;
        s->row[s->rows].a[k]=1.0;s->row[s->rows].rhs=s->box[k];
        if (p->integer[j]) {
            if (p->lo[j]!=0.0 || p->hi[j]!=1.0 || s->count==GATE_BITS || s->rows==GATE_BASE-1)
                return 0;
            s->bit_index[k]=s->count;
            s->branch_row[s->rows]=1+2*s->count;
            s->branch_row[s->rows+1]=2+2*s->count;
            s->bit[s->count]=k;
            s->slack[s->count][0]=(short)(s->n+s->rows);
            s->slack[s->count++][1]=(short)(s->n+s->rows+1);
            s->row[++s->rows].a[k]=-1.0;
        }
        s->rows++;
    }
    return s->count>0 && isfinite(s->constant);
}

static int gate_dictionary(GateSearch *s) {
    int m=s->rows,n=s->n+m,width=n+m+1,ok=0;
    double *full=calloc((size_t)m*n,sizeof(*full));
    double *tab=malloc((size_t)(m+1)*width*sizeof(*tab));
    double b[GATE_BASE],c[GATE_COLS]={0},x[GATE_COLS],y[GATE_BASE];
    int basis[GATE_BASE],used[GATE_COLS]={0};
    if (!full||!tab) goto done;
    memcpy(c,s->objective,(size_t)s->n*sizeof(*c));
    for (int i=0;i<m;i++) {
        const GateInequality *r=&s->row[i];
        double sign=r->rhs<0.0?-1.0:1.0;
        b[i]=sign*r->rhs;
        for (int j=0;j<s->n;j++) full[(size_t)i*n+j]=sign*r->a[j];
        full[(size_t)i*n+s->n+i]=sign;
    }
    int limit=iter_cap(s->task->max_iter_simplex);
    if (limit>25000) limit=25000;
    if (simplex_solve_std_tab(full,m,n,b,c,limit,x,y,NULL,NULL,basis,tab)) goto done;
    GateDictionary *d=s->path;
    d->cuts=0;
    for (int i=0;i<m;i++) {
        if (basis[i]<0||basis[i]>=n||used[basis[i]]) goto done;
        d->basic[i]=(short)basis[i];used[basis[i]]=1;
    }
    int q=0;
    for (int j=0;j<n;j++) if (!used[j]) d->nonbasic[q++]=(short)j;
    if (q!=s->n) goto done;
    for (int i=0;i<=m;i++) {
        double *dst=i==m?d->red:d->value+(size_t)i*s->stride;
        const double *src=tab+(size_t)i*width;
        for (int j=0;j<s->n;j++) dst[j]=src[d->nonbasic[j]];
        dst[s->n]=src[width-1];
    }
    ok=1;
done:
    free(full);free(tab);
    return ok;
}

/* Clamp the multiplier of each <= row to a nonpositive value.
 * The residual objective is bounded directly over the finite box. */
static double gate_support(const GateSearch *s, const GateDictionary *d, const double *red,
                           int basic, uint64_t ones, uint64_t zeros, int ray) {
    int n=s->n;
    double reduced[GATE_PHYS]={0};
    if (!ray) memcpy(reduced,s->objective,(size_t)n*sizeof(*reduced));
    double value=ray?0.0:s->constant;
    double magnitude=1.0+fabs(value), error=ray?0.0:s->objective_error;
    for (int k=-1;k<n;k++) {
        int tag=k<0?basic:d->nonbasic[k];
        double coef=k<0?1.0:red[k];
        if (tag<n || coef<=0.0) continue;
        if (!isfinite(coef)) return -INFINITY;
        int i=tag-n;
        const GateInequality *r=&s->row[i];
        double rhs=r->rhs;
        if (i<s->rows && s->branch_row[i]) {
            int code=s->branch_row[i]-1;
            uint64_t bit=UINT64_C(1)<<(code/2);
            if ((code%2?ones:zeros)&bit) rhs-=1.0;
        }
        value-=coef*rhs;
        magnitude+=fabs(coef*rhs);
        for (int j=0;j<n;j++) {
            double q=coef*r->a[j];
            reduced[j]+=q;
            magnitude+=fabs(q)*s->box[j];
        }
    }
    for (int j=0;j<n;j++) {
        int k=s->bit_index[j];
        uint64_t bit=k<0?0:UINT64_C(1)<<k;
        if (ones&bit) value+=reduced[j];
        else if (!(zeros&bit) && reduced[j]<0.0) value+=s->box[j]*reduced[j];
        magnitude+=fabs(reduced[j])*s->box[j];
    }
    return value-error-768.0*DBL_EPSILON*magnitude;
}

static void gate_child(const GateSearch *s, GateDictionary *child, const GateDictionary *parent,
                       int choice, int value) {
    int rows=s->rows+parent->cuts,n=s->n,stride=s->stride;
    child->cuts=parent->cuts;
    memcpy(child->value,parent->value,(size_t)rows*stride*sizeof(*child->value));
    memcpy(child->red,parent->red,(size_t)stride*sizeof(*child->red));
    memcpy(child->basic,parent->basic,(size_t)rows*sizeof(*child->basic));
    memcpy(child->nonbasic,parent->nonbasic,(size_t)n*sizeof(*child->nonbasic));
    int id=s->slack[choice][value];
    for (int i=0;i<rows;i++) if (child->basic[i]==id) {
        child->value[(size_t)i*stride+n]-=1.0;
        return;
    }
    for (int j=0;j<n;j++) if (child->nonbasic[j]==id) {
        for (int i=0;i<rows;i++) {
            double *row=child->value+(size_t)i*stride;
            row[n]-=row[j];
        }
        child->red[n]-=child->red[j];
        return;
    }
}

static void gate_sync(const GateSearch *s, GateDictionary *d) {
    int n=s->n,stride=s->stride;
    while (d->cuts<s->cuts) {
        int rows=s->rows+d->cuts;
        const GateInequality *cut=&s->row[rows];
        double *r=d->value+(size_t)rows*stride;
        for (int j=0;j<n;j++) r[j]=d->nonbasic[j]<n?cut->a[d->nonbasic[j]]:0.0;
        r[n]=cut->rhs;
        for (int i=0;i<rows;i++) if (d->basic[i]<n && cut->a[d->basic[i]]!=0.0) {
            double a=cut->a[d->basic[i]];
            const double *x=d->value+(size_t)i*stride;
            for (int j=0;j<stride;j++) r[j]-=a*x[j];
        }
        d->basic[rows]=(short)(n+rows);
        d->cuts++;
    }
}

static void gate_pivot_row(double *target, const double *pivot, int stride,
                           int enter, double inverse) {
    double factor=target[enter];
    if (factor==0.0) return;
    for (int j=0;j<stride;j++) target[j]-=factor*pivot[j];
    target[enter]=-factor*inverse;
}

static int gate_reoptimize(const GateSearch *s, GateDictionary *d, uint64_t ones, uint64_t zeros) {
    int rows=s->rows+d->cuts,n=s->n,stride=s->stride;
    for (int it=0;it<300;it++) {
        int leaving=-1;
        double lowest=-1e-11;
        for (int i=0;i<rows;i++) {
            double v=d->value[(size_t)i*stride+n];
            if (v<lowest) { lowest=v;leaving=i; }
        }
        if (leaving<0) return 0;
        double *r=d->value+(size_t)leaving*stride;
        int entering=-1;
        double ratio=INFINITY;
        for (int j=0;j<n;j++) if (r[j]<-1e-9) {
            double value=fmax(d->red[j],0.0)/-r[j];
            if (value<ratio-1e-12 ||
                (entering>=0 && value<=ratio+1e-12 && r[j]<r[entering])) {
                ratio=value;entering=j;
            }
        }
        if (entering<0) return gate_support(s,d,r,d->basic[leaving],ones,zeros,1)>0.0 ? 1 : -1;
        double inverse=1.0/r[entering];
        for (int j=0;j<stride;j++) r[j]*=inverse;
        r[entering]=inverse;
        for (int i=0;i<rows;i++) if (i!=leaving)
            gate_pivot_row(d->value+(size_t)i*stride,r,stride,entering,inverse);
        gate_pivot_row(d->red,r,stride,entering,inverse);
        short old=d->basic[leaving];
        d->basic[leaving]=d->nonbasic[entering];d->nonbasic[entering]=old;
    }
    return -1;
}

static double gate_value(const GateModel *p, const GateAffine *a, const double *x) {
    double v=a->offset;
    for (int k=0;k<p->size;k++) {
        int j=p->columns[k];
        v+=a->a[j]*x[k];
    }
    return v;
}

/* A feasible lifted integer point becomes the incumbent. Otherwise,
 * add support planes only for the violated exponential cones. */
static int gate_candidate(GateSearch *s, GateDictionary *d) {
    const GateModel *p=s->model;
    int n=s->n,stride=s->stride,old=s->cuts;
    double x[GATE_PHYS]={0};
    for (int i=0;i<s->rows+d->cuts;i++) if (d->basic[i]<n)
        x[d->basic[i]]=d->value[(size_t)i*stride+n];
    for (int k=0;k<n;k++) {
        if (!isfinite(x[k])) return -1;
        x[k]+=p->lo[p->columns[k]];
    }
    for (int k=0;k<p->cones;k++) {
        double head=gate_value(p,&p->cone[k][0],x);
        double arg=gate_value(p,&p->cone[k][1],x);
        double violation=exp(arg)-head;
        if (!isfinite(violation)) return -1;
        if (violation>0.2*s->ftol) {
            if (s->cuts==GATE_CUTS) return -1;
            double a[GATE_N],rhs;
            if (!gate_cut(p,k,arg,a,&rhs)||!gate_inequality(s,&s->row[s->rows+s->cuts],
                                                            a,rhs,0.0,1.0)) return -1;
            s->cuts++;
        }
    }
    if (s->cuts>old) return 1;
    double original[GATE_N],objective=s->task->cfix;
    for (int j=0;j<p->n;j++) {
        original[j]=gate_value(p,&p->lift[j],x);
        if (!isfinite(original[j])) return -1;
        if (p->integer[j]) {
            double integer=round(original[j]);
            if (fabs(original[j]-integer)>s->itol) return -1;
            original[j]=integer;
        }
        objective+=s->task->c[j]*original[j];
    }
    for (int k=0;k<p->cones;k++) {
        const int *m=s->task->cone_mem[k];
        double u=original[m[1]];
        if (!(u>0.0 && u*exp(original[m[2]]/u)-original[m[0]]<=s->ftol)) return -1;
    }
    if (!isfinite(objective) || !mip_point_measures(s->task,p->lx,p->ux,p->lc,p->uc,
                                                   original,s->ftol,s->itol)) return -1;
    if (objective<s->best) {
        s->best=objective;memcpy(s->best_x,original,(size_t)p->n*sizeof(*original));
    }
    return 0;
}

static int gate_accept_bound(GateSearch *s,double bound) {
    if (!isfinite(s->best) || !(bound>=s->best-s->gap*(1.0+fabs(s->best)))) return 0;
    s->bound=fmin(s->bound,bound);
    return 1;
}

static void gate_search(GateSearch *s,int depth,uint64_t ones,uint64_t zeros) {
    if (s->failed) return;
    if (++s->node_count>s->task->mip_max_nodes ||
        ((s->node_count&127)==0 && (double)clock()>=s->stop)) { s->failed=1;return; }
    GateDictionary *d=&s->path[depth];
    int n=s->n,stride=s->stride,branch=-1;
    double val=0.0;
    for (;;) {
        gate_sync(s,d);
        int status=gate_reoptimize(s,d,ones,zeros);
        if (status) { s->failed=status<0;return; }
        double approx=s->constant-d->red[n];
        if (isfinite(s->best) && approx>=s->best-s->gap*(1.0+fabs(s->best))) {
            if (gate_accept_bound(s,gate_support(s,d,d->red,-1,ones,zeros,0))) return;
        }
        int basic[GATE_PHYS];
        for (int j=0;j<n;j++) basic[j]=-1;
        for (int i=0;i<s->rows+d->cuts;i++) if (d->basic[i]<n) basic[d->basic[i]]=i;
        double most=1e-7;
        for (int k=0;k<s->count;k++) {
            if ((ones|zeros)&(UINT64_C(1)<<k)) continue;
            int i=basic[s->bit[k]];
            double v=i<0?0.0:d->value[(size_t)i*stride+n];
            double f=fmin(v,1.0-v);
            if (f>most) { most=f;branch=k;val=v; }
        }
        if (branch>=0) break;
        status=gate_candidate(s,d);
        if (status>0) continue;
        if (status<0 || !gate_accept_bound(s,gate_support(s,d,d->red,-1,ones,zeros,0)))
            s->failed=1;
        return;
    }
    if (depth>=s->count) {s->failed=1;return;}
    uint64_t bit=UINT64_C(1)<<branch;
    int first=val>0.5;
    for (int k=0;k<2;k++) {
        int value=first^k;
        gate_child(s,d+1,d,branch,value);
        gate_search(s,depth+1,ones|(value?bit:0),zeros|(value?0:bit));
    }
}

int mip_gated_exp_solve(PRIMALtask_t t) {
    if (t->numcones<=0 || t->numcones>GATE_K || t->numvar<=0 || t->numvar>GATE_N ||
        t->numcon>GATE_M-GATE_K*GATE_GRID || t->numbarvar || t->has_qobj || t->has_qcon ||
        t->numsos || t->has_warm || t->cbfn || t->progcb || t->num_threads>1 ||
        !isfinite(t->cfix)) return 0;
    double start=(double)clock();
    if (t->mip_deadline>=0.0 && start>=t->mip_deadline) return 0;
    GateModel *p=calloc(1,sizeof(*p));
    GateSearch *s=calloc(1,sizeof(*s));
    int solved=0;
    if (!p || !s || !gate_input(t,p)) goto done;
    for (int k=0;k<p->cones;k++) for (int z=0;z<GATE_GRID;z++) {
        GateRow *r=gate_row(p);
        if (!r || !gate_cut(p,k,p->angle[k]*z/(GATE_GRID-1),r->a,&r->hi)) goto done;
        r->lo=-INFINITY;
    }
    if (!gate_reduce(p) || p->size>GATE_PHYS) goto done;
    s->model=p;s->task=t;
    s->ftol=fmin(1e-8,fmin(t->mip_tol_feas,t->tol_co_pfeas));
    s->itol=fmin(1e-8,t->mip_tol_inther);
    s->gap=fmin(1e-8,fmin(t->mip_tol_rel_gap,t->tol_co_gap));
    s->best=s->bound=INFINITY;
    s->objective_error=p->obj.error;
    s->stop=start+2.0*CLOCKS_PER_SEC;
    if (t->mip_deadline>=0.0) s->stop=fmin(s->stop,t->mip_deadline);
    if (!gate_base(s,p) || (double)clock()>=s->stop) goto done;
    s->path=malloc((size_t)(s->count+1)*sizeof(*s->path));
    if (!s->path || !gate_dictionary(s)) goto done;
    gate_search(s,0,0,0);
    if (s->failed || !isfinite(s->best) || !isfinite(s->bound) ||
        fabs(s->best-s->bound)>s->gap*(1.0+fabs(s->best)) ||
        (double)clock()>=s->stop) goto done;
    memcpy(t->x,s->best_x,(size_t)p->n*sizeof(*t->x));
    t->pobj=s->best;t->dobj=fmin(s->best,s->bound);t->has_sol=1;
    t->solsta=PRIMAL_SOL_STA_INTEGER_OPTIMAL;
    tlog(t,"MIP: gated exponential optimum certified by incremental cuts\n");
    solved=1;
done:
    if (s) free(s->path);
    free(s);free(p);
    return solved;
}
