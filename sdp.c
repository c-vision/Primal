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

/* sdp.c - primal-dual interior point for conic problems (standard form)
 *
 *   min  c'x + sum_j <C_j, X_j> + sum_i <c_i, z_i>
 *   s.t. A x + sum_j <A_kj, X_j> + sum_i <a_ki, z_i> = b_k
 *        x >= 0,  X_j >= 0 (PSD),  z_i in SOC
 *
 * Unified conic path: R_+, SOC and PSD blocks in the same interior point.
 * R_+ and PSD blocks enter through their Nesterov-Todd scaling and the
 * normal-equations Schur complement on the m equality rows:
 *     (E Theta E') dy = -rp - E Theta(r~ + rd),
 *     dz = Theta(E' dy + r~ + rd),   ds = -Theta^-1 dz + r~,
 * with Theta_i = x_i/s_i (R_+), Theta_j(V) = W_j V W_j (PSD, W_j S_j W_j = X_j).
 * SOC blocks are NOT scaled by Q(w): the NT scaling point diverges at the cone
 * boundary (z o s -> 0) so the direction becomes unusable near the optimum.
 * Instead each SOC block keeps its cone equation in the arrow-matrix form used
 * by socp.c, robust at the boundary,
 *     A(z) dz + A(s) ds = -A(z) s + sigma*mu*e   (e = (1,0,..,0)),
 * and the full augmented KKT  [Kpp Esoc'; Esoc Theta_soc]  is solved for
 * (dy, dz_soc); then ds = -rd - E'dy and ds_soc follows from the same equation.
 * Mehrotra predictor-corrector throughout.
 */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdio.h>
#include "sdp.h"
#include "linalg.h"
#include "expcone.h"
#include "sdp_progress.h"

/* per-iteration callback hook (implemented in primal.c) */
extern int primal_cb_iter_on;
void primal_cb_iter(int code);


/* Iterates the exp/power line search remembers the merit of, to let a step that
 * worsens it briefly (the only way out of a basin far from the path). */
#define MWIN 4
/* Window for the slow-crawl stall detector: a point that stops improving by 1%
 * over this many iterations is spent, even if it is not the exact freeze. */
#define CWIN 16

/* --- Does a STALLED bar/SOC point count as an answer? ---
 *
 * A PSD/SOC model (nep==0) whose native path freezes has, on this engine, two
 * possible answers: publish the frozen point and let the declared near-optimal
 * factor judge it (the state before 125a3be), or call it "not solved" and let
 * the dispatcher run the tangent-cut outer approximation first (125a3be).
 *
 * Measured cost of the second, on the pure-SDP family of bench/sdp_sweep
 * (same objective to 8 digits, same rc, three builds on this machine):
 *
 *     d     47837b2   125a3be     ratio
 *     16      0.042 s   16.26 s    392x
 *     17      0.035 s   20.90 s    604x
 *     18      0.044 s   28.90 s    663x
 *     19      0.133 s   37.16 s    280x
 *
 * and with GMB_DBG on d=17 the whole time is the cut loop -- 201 rounds, its
 * full budget -- with the native route leaving no measurable point at all.
 *
 * Why it was made the second: on gcc-13 the T100 case-3 bar freezes at
 * rel_pri=2.1e-6, the near factor (x1000) then declares it optimal and it is
 * infeasible by 2.1e-3, where the cuts give 5e-10. The commit believed the
 * defect was gcc-only ("Apple clang never reproduced it"). Measured here on
 * 2026-10-02, it is NOT toolchain-specific: the same model freezes on Apple
 * clang with the same triple, and the frozen point measures rel_pri=1.71e-9 --
 * inside the declared 1e-8 -- with an ABSOLUTE residual of 1.72e-6, which is
 * what the suite's feasibility assertions (pinf <= 1e-6) reject. The cuts give
 * 5.5e-10 on that model. So the split is not macOS-good / gcc-bad; it is fast-
 * but-not-measured versus slow-and-measured, and it is decided per point below.
 *
 * Decision (user, 2026-10-02): a 300-660x slowdown is not worth the parity,
 * so the fast policy is the default on Apple, and it is not allowed to publish
 * a point that fails the measure the rest of the project asserts. The switch is
 * compile-time because the frozen point's quality is a property of the
 * generated code, not of the run: an environment variable would make two
 * answers to the same model differ with the environment, which is the family of
 * defect this project keeps refusing.
 *
 * Override for measurement and for a build that wants the other answer:
 *   -DGMB_CONE_STALL_CUTS   force the cut route (the 125a3be behaviour) anywhere
 *   -DGMB_CONE_STALL_FAST   force the frozen point (subject to the floor below)
 *   -DGMB_STALL_FEAS=x       the floor the published frozen point must clear
 */
#if defined(GMB_CONE_STALL_CUTS)
#define GMB_STALL_IS_ANSWER 0
#elif defined(GMB_CONE_STALL_FAST) || defined(__APPLE__)
#define GMB_STALL_IS_ANSWER 1
#else
#define GMB_STALL_IS_ANSWER 0
#endif

/* The floor the fast policy has to clear: the absolute row residual of the
 * frozen point, in the model's own units. It is the number getprimalinfeas
 * returns and the bound every feasibility assertion in the suite is written
 * against (pinf <= 1e-6), so "this point is published" and "this point is
 * feasible" are the same statement here and not two different ones. Overridable
 * for measurement; changing it changes what the suite accepts, not what the
 * solver computes. */
#ifndef GMB_STALL_FEAS
#define GMB_STALL_FEAS 1e-6
#endif

/* ---------- second-order-cone Jordan-algebra helpers ---------- */
/* Signed distance of v to the boundary of SOC, in the cone's own units: v[0] is
 * how far past the vertex along the axis the ball of radius |v_{1:}| reaches.
 * Zero on the boundary, negative outside; the ratio of two blocks' values is
 * meaningless across different k, which is why this is reported per block. */
static double soc_margin(const double *v, int k) { double nb = 0; for (int i = 1; i < k; i++) nb += v[i] * v[i]; return v[0] - sqrt(nb); }
/* Largest t in [0,1] with v + t*dv still in the interior.  |t*s| = 0 is a
 * QUADRATIC in t (A t^2 + B t + C, the cone's own defining difference), so the
 * boundary is hit at an exact root -- no bisection, and no conservatism, unlike
 * the exp cones where the epigraph is transcendental.  A <= 0 means the
 * direction never returns to the boundary (or runs parallel to it), which is
 * t = 1. */
static double soc_step(const double *v, const double *dv, int k) {
    double n2 = 0, nd2 = 0, cr = 0;
    for (int i = 1; i < k; i++) { n2 += v[i] * v[i]; nd2 += dv[i] * dv[i]; cr += v[i] * dv[i]; }
    double A = nd2 - dv[0] * dv[0], B = 2 * (cr - v[0] * dv[0]), C = n2 - v[0] * v[0];
    if (fabs(A) < 1e-300) { if (B < -1e-300) { double t = -C / B; return t < 1 ? t : 1; } return 1; }
    double disc = B * B - 4 * A * C; if (disc < 0) return 1;
    double sq = sqrt(disc), r2 = (-B + sq) / (2 * A);
    return (r2 > 0 && r2 < 1) ? r2 : 1;
}
/* Round up to the bisection grid so an accepted trial cannot hide a
 * tighter step from the original 50-round search. */
static double exp_step_probe(double cap) {
#ifdef SDP_IPM_CORRECTED
    return ceil(cap * 0x1p50) * 0x1p-50;
#else
    (void)cap;
    return 1.0;
#endif
}

#ifdef SDP_IPM_CORRECTED
/* Specialize the hot step tests with the arithmetic of expcone_barrier
 * and expcone_dual_in, including dual normalization near the boundary. */
static inline int step_pexp_in(const double *x) {
    if (!(x[1] > 0.0) || !(x[0] > 0.0)) return 0;
    double margin = x[1] * log(x[0] / x[1]) - x[2];
    return margin > 0.0 && isfinite(margin);
}

static inline int step_pexp_dual_in(const double *s) {
    double norm = fabs(s[0]) + fabs(s[1]) + fabs(s[2]);
    if (!(norm > 0.0) || !isfinite(norm)) return 0;
    double t = s[0] / norm, u = s[1] / norm, v = s[2] / norm;
    if (!isfinite(t) || !isfinite(u) || !isfinite(v) ||
        !(t > 0.0) || !(v < 0.0)) return 0;
    return u - v + v * log(-v / t) > 0.0;
}
#endif

/* Bound the step keeping z + t*dz interior. A tested probe at or
 * above cap suffices because the caller takes the minimum with cap. */
static double expcone_maxstep(int kind, double alpha, const double *z, const double *dz, double cap) {
    double lo = 0.0, hi = 1.0, x[3];
    double probe = exp_step_probe(cap);
    for (int a = 0; a < 3; a++) x[a] = z[a] + probe * dz[a];
#ifdef SDP_IPM_CORRECTED
    if (kind == EXPCONE_PEXP) {
        if (step_pexp_in(x)) return probe;
        for (int it = 0; it < 50; it++) {
            double mid = 0.5 * (lo + hi);
            for (int a = 0; a < 3; a++) x[a] = z[a] + mid * dz[a];
            if (step_pexp_in(x)) lo = mid; else hi = mid;
        }
        return lo;
    }
#endif
    if (expcone_barrier(kind, alpha, x, NULL) == 0) return probe;
    for (int it = 0; it < 50; it++) {
        double mid = 0.5 * (lo + hi);
        for (int a = 0; a < 3; a++) x[a] = z[a] + mid * dz[a];
        if (expcone_barrier(kind, alpha, x, NULL) == 0) lo = mid; else hi = mid;
    }
    return lo;
}
/* Same for the dual variable, which lives in the DUAL cone K* (these cones are
 * not self-dual, so testing membership in K would clamp the dual step to 0). */
static double expcone_dual_maxstep(int kind, double alpha, const double *s, const double *ds, double cap) {
    double lo = 0.0, hi = 1.0, x[3];
    double probe = exp_step_probe(cap);
    for (int a = 0; a < 3; a++) x[a] = s[a] + probe * ds[a];
#ifdef SDP_IPM_CORRECTED
    if (kind == EXPCONE_PEXP) {
        if (step_pexp_dual_in(x)) return probe;
        for (int it = 0; it < 50; it++) {
            double mid = 0.5 * (lo + hi);
            for (int a = 0; a < 3; a++) x[a] = s[a] + mid * ds[a];
            if (step_pexp_dual_in(x)) lo = mid; else hi = mid;
        }
        return lo;
    }
#endif
    if (expcone_dual_in(kind, alpha, x)) return probe;
    for (int it = 0; it < 50; it++) {
        double mid = 0.5 * (lo + hi);
        for (int a = 0; a < 3; a++) x[a] = s[a] + mid * ds[a];
        if (expcone_dual_in(kind, alpha, x)) lo = mid; else hi = mid;
    }
    return lo;
}
/* Arrow matrix A(v) (socp.c convention) and its action. */
static void soc_arrow(const double *v, int k, double *A) {
    memset(A, 0, sizeof(double) * (size_t)k * k);
    A[0] = v[0];
    for (int i = 1; i < k; i++) { A[i] = v[i]; A[i * k] = v[i]; A[i * k + i] = v[0]; }
}
/* o = A w, with A already built by soc_arrow (dense k x k, no symmetry assumed:
 * the callers feed it A(z) and A(s), which are symmetric, and w any vector). */
static void soc_arrow_mul(const double *A, const double *w, int k, double *o) {
    for (int i = 0; i < k; i++) { double t = 0; for (int j = 0; j < k; j++) t += A[i * k + j] * w[j]; o[i] = t; }
}
/* ---------- symmetric (PSD) helpers ---------- */
/* R = f(A) for a symmetric A by eigendecomposition, f applied to the
 * eigenvalues: kind 0 f = sqrt(max(lam,0)) (the NT scaling point needs it on a
 * numerically semidefinite product, where a small negative eigenvalue is
 * round-off, not a direction to leave the cone), kind 1 f = 1/sqrt(lam) and
 * kind 2 f = 1/lam -- the last two are floored rather than skipped because an
 * eigenvalue at 0 makes the inverse genuinely undefined and a large finite
 * entry keeps the LU solvable; the divergence then shows up as a stalled
 * iterate, which the caller measures, instead of as an Inf in the matrix.
 * Leaves R untouched when the eigensolver cannot be given workspace. */
/* The experimental HSD path (hsd_psd, opt-in GMB_SDP_HSD) was calibrated against
 * the legacy two-sided Jacobi; the production IPM uses the faster one-sided
 * form.  This flag is set only around the hsd_psd call, so the two paths keep
 * their own numerics instead of sharing one that only suits one of them. */
static int g_eig_twosided = 0;
/* --- Cache a una voce + buffer persistenti per sym_fun (F38) -----------------
 * sym_fun applica una funzione spettrale f(lambda) agli autovalori di A:
 *   kind 0 -> sqrt(lambda)   kind 1 -> 1/sqrt(lambda)   kind 2 -> 1/|lambda|.
 * Ogni chiamata fa una eigendecomposizione completa, ma nella stessa iterazione
 * vengono richieste piu' funzioni spettrali della STESSA matrice: Xbar^{1/2},
 * Xbar^{-1} e Xbar^{-1/2}.  dmat_eig_jacobi e' deterministico, quindi la stessa
 * matrice produce la stessa decomposizione: qui si conserva l'ultima e la si
 * riusa invece di rifare gli autovalori.  Misurato con un profiler a
 * d = 4, 14, 19, 22: 6 chiamate di sym_fun per iterazione ma solo 4 matrici
 * distinte, quindi si salta il 33% delle eigendecomposizioni, uniformemente su
 * tutte le dimensioni.
 * Scompaiono anche i 3 malloc + 3 free per chiamata: i buffer sono persistenti e
 * crescono fino alla dimensione massima incontrata (un solo ridimensionamento per
 * solve, e i blocchi non tornano mai a dimensioni minori dentro una solve).
 * Le funzioni spettrali risultanti sono identiche bit per bit: cambia solo
 * quante volte si rifanno gli autovalori. */
static double *g_sym_ev, *g_sym_V, *g_sym_Ac, *g_sym_in, *g_sym_f;
static int g_sym_cap;       /* dimensione dei buffer allocati */
static int g_sym_cached_d;  /* d della decomposizione in cache, 0 = nessuna */

static void sym_fun(int d, const double *A, int kind, double *R) {
    if (d > g_sym_cap) {
        free(g_sym_ev); free(g_sym_V); free(g_sym_Ac); free(g_sym_in); free(g_sym_f);
        g_sym_ev = NULL; g_sym_V = NULL; g_sym_Ac = NULL; g_sym_in = NULL; g_sym_f = NULL;
        g_sym_cached_d = 0;
        g_sym_cap = d;
        g_sym_ev = (double *)malloc((size_t)d * sizeof(double));
        g_sym_V  = (double *)malloc((size_t)d * d * sizeof(double));
        g_sym_Ac = (double *)malloc((size_t)d * d * sizeof(double));
        g_sym_in = (double *)malloc((size_t)d * d * sizeof(double));
        g_sym_f  = (double *)malloc((size_t)d * sizeof(double));
        if (!g_sym_ev || !g_sym_V || !g_sym_Ac || !g_sym_in || !g_sym_f) {
            free(g_sym_ev); free(g_sym_V); free(g_sym_Ac); free(g_sym_in); free(g_sym_f);
            g_sym_ev = NULL; g_sym_V = NULL; g_sym_Ac = NULL; g_sym_in = NULL; g_sym_f = NULL;
            g_sym_cap = 0; return;
        }
    }
    size_t nn = (size_t)d * d;
    /* La validita' controlla anche d: con piu' blocchi di dimensioni diverse un
     * confronto dei soli byte potrebbe abbinare per errore un prefisso della
     * matrice precedente. */
    if (d != g_sym_cached_d || memcmp(g_sym_in, A, nn * sizeof(double)) != 0) {
        memcpy(g_sym_in, A, nn * sizeof(double));
        memcpy(g_sym_Ac, A, nn * sizeof(double));
        if (g_eig_twosided) dmat_eig_jacobi_twosided(d, g_sym_Ac, g_sym_ev, g_sym_V);
        else                dmat_eig_jacobi(d, g_sym_Ac, g_sym_ev, g_sym_V);
        g_sym_cached_d = d;
    }
    /* f(lambda_k) dipende SOLO da k, ma il ciclo sotto la ricalcolava in ognuno
     * dei d^3 posti: 10648 radici/divisioni per chiamata a d=22 invece di 22.
     * Precalcolata qui, una volta per autovalore: i valori sono identici bit per
     * bit (stesso ingresso, stessa funzione) quindi anche il risultato lo e'. */
    for (int k = 0; k < d; k++) {
        double lam = g_sym_ev[k];
        if (kind == 0)      g_sym_f[k] = lam > 0.0 ? sqrt(lam) : 0.0;
        else if (kind == 1) g_sym_f[k] = 1.0 / sqrt(lam > 1e-12 ? lam : 1e-12);
        else                g_sym_f[k] = 1.0 / (fabs(lam) > 1e-12 ? fabs(lam) : 1e-12);
    }
    for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) {
        double s = 0.0;
        for (int k = 0; k < d; k++) s += g_sym_f[k] * g_sym_V[i * d + k] * g_sym_V[j * d + k];
        R[i * d + j] = s;
    }
}
/* Dense row-major product C = A B (d x d).  Small by design: it is called per
 * PSD block per Newton pass to build W = X#S and its inverses, where a block is
 * a few dozen across at most. */
static void mmul(int d, const double *A, const double *B, double *C) {
    for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) { double s = 0.0; for (int k = 0; k < d; k++) s += A[i * d + k] * B[k * d + j]; C[i * d + j] = s; }
}
/* Keep each small PSD coefficient in row-major order. */
typedef struct {
    unsigned short row, col, pos;
    double value;
} SdpPsdTerm;

static void psd_mul_coefficient(int d, const double *w, const SdpPsdTerm *coeff,
                                size_t count, double *product) {
    memset(product, 0, (size_t)d*d*sizeof(*product));
    for (int i = 0; i < d; i++) {
        const double *wr = w + (size_t)i*d;
        double *out = product + (size_t)i*d;
        for (size_t k = 0; k < count; k++)
            out[coeff[k].col] += wr[coeff[k].row]*coeff[k].value;
    }
}

static double psd_trace_coefficient(const double *x, const SdpPsdTerm *coeff,
                                    size_t count) {
    double sum = 0.0;
    for (size_t k = 0; k < count; k++) sum += x[coeff[k].pos]*coeff[k].value;
    return sum;
}

/* Smallest eigenvalue of a symmetric matrix -- the cone margin of a PSD block.
 * Copies first because dmat_eig_jacobi overwrites its argument: the callers feed
 * it the PUBLISHED Xbar/Sbar blocks, and a spectrally deformed block would be
 * reported as the solution. Eigenvalues ONLY: the Jacobi rotations on the
 * eigenvector matrix are a third of the work and are not needed to read the
 * smallest eigenvalue (Clarabel keeps the same eigvals/eig split). */
static double min_eig(int d, const double *A) {
    int nn = d > 0 ? d : 1;
    double *W = (double *)calloc((size_t)nn * (size_t)nn, sizeof(double));
    double *ev = (double *)malloc((size_t)d * sizeof(double));
    if (!W || !ev) { free(W); free(ev); return 0.0; }
    for (int i = 0; i < d * d; i++) W[i] = A[i];
    double fnorm2 = 0.0;
    for (int i = 0; i < d * d; i++) fnorm2 += A[i] * A[i];
    /* An overflowing squared norm must not make every iterate look converged. */
    double tol = isfinite(fnorm2) ? 1e-28 * fnorm2 : 1e-30;
    for (int sweep = 0; sweep < 100; sweep++) {
        double off = 0.0;
        for (int p = 0; p < d; p++)
            for (int q = p + 1; q < d; q++) off += W[p * d + q] * W[p * d + q];
        if (off <= tol) break;
        for (int p = 0; p < d; p++)
            for (int q = p + 1; q < d; q++) {
                double apq = W[p * d + q];
                if (fabs(apq) < 1e-32) continue;
                double theta = (W[q * d + q] - W[p * d + p]) / (2.0 * apq);
                double t = (theta >= 0.0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0), sn = t * c;
                if (g_eig_twosided) {   /* legacy form, HSD path */
                    for (int k = 0; k < d; k++) {
                        double wp = W[p * d + k], wq = W[q * d + k];
                        W[p * d + k] = c * wp - sn * wq;
                        W[q * d + k] = sn * wp + c * wq;
                    }
                    for (int k = 0; k < d; k++) {
                        double wp = W[k * d + p], wq = W[k * d + q];
                        W[k * d + p] = c * wp - sn * wq;
                        W[k * d + q] = sn * wp + c * wq;
                    }
                } else {
                    /* Symmetric one-sided update (see dmat_eig_jacobi): half the
                     * work of the two-sided form, same transform. */
                    double app = W[p * d + p], aqq = W[q * d + q], h = t * apq;
                    W[p * d + p] = app - h;
                    W[q * d + q] = aqq + h;
                    W[p * d + q] = 0.0; W[q * d + p] = 0.0;
                    for (int k = 0; k < d; k++) {
                        if (k == p || k == q) continue;
                        double wp = W[k * d + p], wq = W[k * d + q];
                        double np = c * wp - sn * wq, nq = sn * wp + c * wq;
                        W[k * d + p] = np; W[p * d + k] = np;
                        W[k * d + q] = nq; W[q * d + k] = nq;
                    }
                }
            }
    }
    double lo = W[0];
    for (int k = 1; k < d; k++) if (W[k * d + k] < lo) lo = W[k * d + k];
    free(W); free(ev); return lo;
}

/* --- percorso "solo il segno" di lambda_min ---------------------------------
 * Quasi tutti i chiamanti di min_eig() usano il VALORE solo per testare il
 * segno (`if (e < 0 ...)`, `if (min_eig(...) <= 0)`, `if (lp < 0)`).  Per
 * quelli basta sapere se la matrice e' definita positiva, e la Cholesky
 * risponde a questo senza calcolare lo spettro: per Sylvester una matrice
 * simmetrica e' PD se e solo se tutti i minori principali sono positivi, quindi
 * la Cholesky senza pivottamento classifica esattamente PD / non-PD.
 *
 * Se e' PD si restituisce un valore POSITIVO fittizio (1.0): i chiamanti che
 * testano il segno si comportano esattamente come con il minimo vero, che e'
 * positivo.  Se NON e' PD si calcola lo spettro, perche' il chiamante usa
 * -1/e come lunghezza di passo e ha bisogno del valore.
 *
 * NOTA: questa funzione NON va usata dove serve il valore vero (per esempio
 * il margine di riga 484 sotto, che prende il minimo sui blocchi).
 */
static int min_eig_sign(int d, const double *A, double *emin) {
    const int nn = d > 0 ? d : 1;
    double *W = (double *)calloc((size_t)nn * (size_t)nn, sizeof(double));
    if (!W) { *emin = min_eig(d, A); return 1; }
    memcpy(W, A, sizeof(double) * (size_t)d * (size_t)d);
    int pd = 1;
    for (int i = 0; i < d && pd; i++) {
        for (int j = 0; j <= i; j++) {
            double s = W[i * d + j];
            for (int k = 0; k < j; k++) s -= W[i * d + k] * W[j * d + k];
            if (i == j) {
                if (s <= 1e-300) { pd = 0; break; }
                W[i * d + i] = sqrt(s);
            } else {
                W[i * d + j] = s / W[j * d + j];
            }
        }
    }
    free(W);
    if (pd) { *emin = 1.0; return 0; }   /* segno non negativo: nessun aggiornamento */
    *emin = min_eig(d, A);
    return 1;
}
/* For a normalized PSD direction A, an interior A + I/step means
 * this block cannot shorten the current step. Keep a margin for the
 * factorization and for the asymmetry from forming the dense product. */
static double psd_step_limit(int d, const double *A, double step, double *L) {
    if (L && step > 0.0) {
        double shift = 1.0 / step;
        double scale = shift, asymmetry = 0.0;
        for (int i = 0; i < d; i++) {
            for (int j = 0; j <= i; j++) {
                double value = fabs(A[i * d + j]);
                double skew = fabs(A[i * d + j] - A[j * d + i]);
                if (!isfinite(value) || !isfinite(skew)) goto spectral;
                if (value > scale) scale = value;
                if (skew > asymmetry) asymmetry = skew;
            }
        }
        shift -= d * (1e-10 * scale + asymmetry);
        if (isfinite(shift)) {
            for (int i = 0; i < d; i++) {
                for (int j = 0; j <= i; j++) {
                    double v = A[i * d + j];
                    for (int k = 0; k < j; k++) v -= L[i * d + k] * L[j * d + k];
                    if (i == j) {
                        v += shift;
                        if (!(v > 0.0) || !isfinite(v)) goto spectral;
                        L[i * d + j] = sqrt(v);
                    } else {
                        L[i * d + j] = v / L[j * d + j];
                    }
                }
            }
            return step;
        }
    }
spectral:
    ;
    double e;
    min_eig_sign(d, A, &e);
    if (e < 0.0) {
        double limit = 1.0 / (-e);
        if (limit < step) return limit;
    }
    return step;
}
/* tr(A B) = <A,B>, the inner product the PSD cone pairs blocks with.  B is read
 * with its indices swapped, not because B is symmetric (the blocks are, but a
 * scratch product fed here is not always) but because tr(A B) is what the conic
 * Lagrangian uses: sum_ij A_ij B_ji.  Using A_ij B_ij instead would agree on
 * symmetric inputs and silently mis-read every other one. */
static double trAB(int d, const double *A, const double *B) { double s = 0.0; for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) s += A[i * d + j] * B[j * d + i]; return s; }

/* ---- flat snapshot of the whole iterate (scalar pair, multipliers, PSD/SOC/
 * exp blocks), used by the exp/power mu-continuation to keep the best point.
 * ipm_state() copies iterate -> buf when out != 0, buf -> iterate when 0. ---- */
static size_t ipm_state_size(int n, int m, int nb, const int *dims,
                             int nsoc, const int *socdims, int Ke) {
    size_t s = 2 * (size_t)n + (size_t)m + 2 * (size_t)Ke;
    for (int j = 0; j < nb; j++) s += 2 * (size_t)dims[j] * dims[j];
    for (int i = 0; i < nsoc; i++) s += 2 * (size_t)socdims[i];
    return s;
}
#define IPM_STATE_ARGS int n, int m, int nb, const int *dims, int nsoc, const int *socdims, int Ke, \
    double *xs, double *ss, double *y, double *const *Xbar, double *const *Sbar, \
    double *const *Zsoc, double *const *Ssoc, double *ez, double *es
/* Copies the full iterate between locals and a flat buffer (out selects
 * the direction). Used to snapshot the best point and the fallback one. */
static void ipm_state(double *buf, int out, IPM_STATE_ARGS) {
    size_t o = 0;
#define IPM_CP(p, cnt) do { size_t bytes_ = (size_t)(cnt) * sizeof(double);                       \
        if (out) memcpy(buf + o, (p), bytes_); else memcpy((p), buf + o, bytes_);                 \
        o += (size_t)(cnt); } while (0)
    IPM_CP(xs, n); IPM_CP(ss, n); IPM_CP(y, m);
    for (int j = 0; j < nb; j++) { IPM_CP(Xbar[j], dims[j] * dims[j]); IPM_CP(Sbar[j], dims[j] * dims[j]); }
    for (int i = 0; i < nsoc; i++) { IPM_CP(Zsoc[i], socdims[i]); IPM_CP(Ssoc[i], socdims[i]); }
    IPM_CP(ez, Ke); IPM_CP(es, Ke);
#undef IPM_CP
}
/* The iterate as seen from inside sdp_ipm (its locals carry these names). */
#define IPM_STATE_PASS n, m, nb, dims, nsoc, socdims, Ke, \
    xs, ss, y, Xbar, Sbar, Zsoc, Ssoc, ez, es

/* Search directions of one pass: primal, dual and multipliers, per block. */
typedef struct {
    const double *dx, *ds, *Dx, *Ds, *Dzsoc, *Dssoc, *Dez, *Des, *dy;
    const int *soff;
    size_t dmax2;
} ipmdir;

/* x += ap*dx for the primal side, += ad*d* for the dual side, in every block. */
static void ipm_apply(double ap, double ad, const ipmdir *D, IPM_STATE_ARGS) {
    for (int i = 0; i < n; i++) { xs[i] += ap * D->dx[i]; ss[i] += ad * D->ds[i]; }
    for (int j = 0; j < nb; j++) { int d = dims[j];
        for (int a = 0; a < d * d; a++) Xbar[j][a] += ap * D->Dx[(size_t)j * D->dmax2 + a];
        for (int a = 0; a < d * d; a++) Sbar[j][a] += ad * D->Ds[(size_t)j * D->dmax2 + a]; }
    for (int i = 0; i < nsoc; i++) { int kk = socdims[i];
        for (int a = 0; a < kk; a++) Zsoc[i][a] += ap * D->Dzsoc[D->soff[i] + a];
        for (int a = 0; a < kk; a++) Ssoc[i][a] += ad * D->Dssoc[D->soff[i] + a]; }
    for (int a = 0; a < Ke; a++) { ez[a] += ap * D->Dez[a]; es[a] += ad * D->Des[a]; }
    for (int k = 0; k < m; k++) y[k] += ad * D->dy[k];
}

/* Structure of the constraint data, built once per solve: the nonzeros of A
 * by row (columns ascending) and by column (rows ascending), and for every
 * PSD block, SOC block and exp/power block the rows that touch it, ascending.
 * Every sum over A or over the rows of a block runs through these lists, in
 * the order the dense loops used, skipping only the entries that are zero. */
typedef struct {
    int *rp, *ri; double *rv;   /* A by row: CSR */
    int *cp, *ci; double *cv;   /* A by column: CSC */
    int *bp, *bi;               /* rows touching PSD block j: bi[bp[j]..bp[j+1]) */
    int *sp, *si;               /* rows touching SOC block i */
    int *ep, *ei;               /* rows touching exp/power block i */
    const double **bv, **sv, **ev;   /* the data of each list entry */
    int *kbp, *kbj, *kbq;       /* PSD blocks touched by row k: kbj[kbp[k]..kbp[k+1]),
                                 * kbq = position of that entry in the block lists */
    int *ksp, *ksj, *ksq;       /* SOC blocks touched by row k */
    int *kep, *kej, *keq;       /* exp/power blocks touched by row k */
} SdpSpData;

/* ---- residual kernel.  The main loop and the merit line search must measure
 * the same three numbers, so the computation lives here once: primal rows,
 * dual rows (scalar, bar, SOC, exp) and the complementarity measure. ---- */
typedef struct { double pfeas, dfeas, mu; } ipmres;

typedef struct {
    int n, m, nb, nsoc, nep, Ke, ntot;
    double bn, cn;                    /* |b|_inf, |c|_inf: MOSEK's normalisers */
    const SdpSpData *S;               /* A and the block incidence */
    const double *b, *c;
    const int *dims, *socdims;
    const double *const *Cbar, *const *Csoc, *const *Cexp;   /* the A data are in S */
    const int *ekind; const double *ealpha;
    double *xs, *ss, *y, *rp, *rdx, *scr;
    double *const *Xbar, *const *Sbar, *const *Zsoc, *const *Ssoc;
    double *ez, *es;
} ipmc;

/* Computes the primal/dual/gap residuals of the unified conic IPM iterate. */
static ipmres ipm_resid(const ipmc *P) {
    const int n = P->n, m = P->m, nb = P->nb, nsoc = P->nsoc, nep = P->nep;
    const int Ke = P->Ke;
    const SdpSpData *S = P->S;
    const double *b = P->b, *c = P->c;
    const int *dims = P->dims, *socdims = P->socdims;
    double *xs = P->xs, *ss = P->ss, *y = P->y, *t1 = P->scr;
    double *rp = P->rp, *rdx = P->rdx, *ez = P->ez, *es = P->es;
    ipmres R; double mu = 0.0, pf = 0.0, df = 0.0;
    for (int k = 0; k < m; k++) {
        double t = -b[k];
        for (int p = S->rp[k]; p < S->rp[k + 1]; p++) t += S->rv[p] * xs[S->ri[p]];
        for (int q = S->kbp[k]; q < S->kbp[k + 1]; q++) { int j = S->kbj[q];
            t += trAB(dims[j], S->bv[S->kbq[q]], P->Xbar[j]); }
        for (int q = S->ksp[k]; q < S->ksp[k + 1]; q++) { int i = S->ksj[q];
            int kk = socdims[i]; const double *ak = S->sv[S->ksq[q]];
            for (int a = 0; a < kk; a++) t += ak[a] * P->Zsoc[i][a]; }
        for (int q = S->kep[k]; q < S->kep[k + 1]; q++) { int i = S->kej[q];
            const double *ak = S->ev[S->keq[q]];
            for (int a = 0; a < 3; a++) t += ak[a] * ez[3 * i + a]; }
        rp[k] = t;
    }
    for (int i = 0; i < n; i++) { double t = ss[i] - c[i];
        for (int p = S->cp[i]; p < S->cp[i + 1]; p++) t += S->cv[p] * y[S->ci[p]];
        rdx[i] = t; }
    for (int i = 0; i < n; i++) mu += xs[i] * ss[i];
    for (int j = 0; j < nb; j++) mu += trAB(dims[j], P->Xbar[j], P->Sbar[j]);
    for (int i = 0; i < nsoc; i++) { int kk = socdims[i]; for (int a = 0; a < kk; a++) mu += P->Zsoc[i][a] * P->Ssoc[i][a]; }
    for (int a = 0; a < Ke; a++) mu += ez[a] * es[a];
    mu /= (double)(P->ntot > 0 ? P->ntot : 1);

    for (int k = 0; k < m; k++) { double a = fabs(rp[k]); if (a > pf) pf = a; }
    for (int i = 0; i < n; i++) { double a = fabs(rdx[i]); if (a > df) df = a; }
    for (int j = 0; j < nb; j++) { int d = dims[j];
        for (int a = 0; a < d * d; a++) t1[a] = -P->Cbar[j][a] + P->Sbar[j][a];
        for (int q = S->bp[j]; q < S->bp[j + 1]; q++) { int k = S->bi[q];
            double yk = y[k]; const double *Akj = S->bv[q]; for (int a = 0; a < d * d; a++) t1[a] += yk * Akj[a]; }
        for (int a = 0; a < d * d; a++) { double v = fabs(t1[a]); if (v > df) df = v; } }
    for (int i = 0; i < nsoc; i++) { int kk = socdims[i];
        for (int a = 0; a < kk; a++) t1[a] = -P->Csoc[i][a] + P->Ssoc[i][a];
        for (int q = S->sp[i]; q < S->sp[i + 1]; q++) { int k = S->si[q];
            double yk = y[k]; const double *ak = S->sv[q]; for (int a = 0; a < kk; a++) t1[a] += yk * ak[a]; }
        for (int a = 0; a < kk; a++) { double v = fabs(t1[a]); if (v > df) df = v; } }
    for (int i = 0; i < nep; i++) {
        double rde[3];
        for (int a = 0; a < 3; a++) rde[a] = -P->Cexp[i][a] + es[3 * i + a];
        for (int q = S->ep[i]; q < S->ep[i + 1]; q++) { int k = S->ei[q];
            const double *ak = S->ev[q]; double yk = y[k]; for (int a = 0; a < 3; a++) rde[a] += yk * ak[a]; }
        for (int a = 0; a < 3; a++) { double v = fabs(rde[a]); if (v > df) df = v; }
    }
    R.pfeas = pf; R.dfeas = df; R.mu = mu;
    return R;
}

/* ---- measured quality of the current iterate, in MOSEK's three relative
 * numbers.  The gap is computed from the two objectives, NOT from mu: in this
 * standard form pobj - dobj does equal <x,s> = mu*ntot when the iterate is
 * dual feasible, and measuring it closes the loop on that identity instead of
 * assuming it.  pobj = <c,x> + sum <C_i,z_i> over the cone blocks, dobj = b'y.
 * The normalisers are MOSEK's (1 + |b|_inf) and (1 + |c|_inf), so a residual
 * stays a residual on a problem whose data happen to be tiny. ---- */
typedef struct { double pri, dual, gap; } ipmqual;

/* Relative primal/dual/gap quality triple (MOSEK normalisers) of an iterate. */
static ipmqual ipm_quality(const ipmc *P, const ipmres *R) {
    double pobj = 0.0, dobj = 0.0;
    ipmqual Q;
    for (int i = 0; i < P->n; i++) pobj += P->c[i] * P->xs[i];
    for (int j = 0; j < P->nb; j++) pobj += trAB(P->dims[j], P->Cbar[j], P->Xbar[j]);
    for (int i = 0; i < P->nsoc; i++) { int kk = P->socdims[i]; const double *ci = P->Csoc[i];
        for (int a = 0; a < kk; a++) pobj += ci[a] * P->Zsoc[i][a]; }
    for (int i = 0; i < P->nep; i++) { const double *ci = P->Cexp[i];
        for (int a = 0; a < 3; a++) pobj += ci[a] * P->ez[3 * i + a]; }
    for (int k = 0; k < P->m; k++) dobj += P->b[k] * P->y[k];
    Q.pri = R->pfeas / (1.0 + P->bn);
    Q.dual = R->dfeas / (1.0 + P->cn);
    Q.gap = fabs(pobj - dobj) / (1.0 + fabs(pobj) + fabs(dobj));
    return Q;
}

/* ---- signed slack of a point with respect to the cone it lives in: positive
 * inside, negative outside.  The UNITS differ per cone -- a bar slack is an
 * eigenvalue, an exp PEXP slack is t - u*exp(v/u) (degree 1) and a PPOW/RPOW
 * one is rot*t^(2a)*u^(2(1-a)) - v^2 (degree 2) -- so what these answer is the
 * SIGN and the order of depth, not a comparable distance.  They exist because
 * rel_pri measures only the equality rows: a point sitting outside K still
 * reads rel_pri = 0, and membership is enforced by the line-search test alone.
 * Each helper is the min over the functions that DEFINE the cone (u > 0 and
 * the epigraph for PEXP; t > 0, u > 0 and the hypograph for PPOW/RPOW), so a
 * negative value is a violation, not a shallow interior point. */
static double exp_blk_slack(int kind, double alpha, const double *z) {
    double t = z[0], u = z[1], v = z[2], a;
    if (kind == EXPCONE_PEXP) {
        a = u;
        if (u > 0.0) { double G = t - u * exp(v / u); if (G < a) a = G; }
        return a;
    }
    a = (t < u) ? t : u;
    if (t > 0.0 && u > 0.0) {
        double rot = (kind == EXPCONE_RPOW) ? 2.0 : 1.0;
        double G = rot * pow(t, 2.0 * alpha) * pow(u, 2.0 * (1.0 - alpha)) - v * v;
        if (G < a) a = G;
    }
    return a;
}
/* Same for K*: PEXP* = {s0 > 0, -s2 > 0, s1 - s2 + s2*ln(-s2/s0) > 0};
 * the power cones need (s0/a)^a (s1/(1-a))^(1-a) >= (1|sqrt 2) times |s2|. */
static double exp_blk_dual_slack(int kind, double alpha, const double *s) {
    double s0 = s[0], s1 = s[1], s2 = s[2], a;
    if (kind == EXPCONE_PEXP) {
        a = (s0 < -s2) ? s0 : -s2;
        if (s0 > 0.0 && s2 < 0.0) {
            double q = s1 - s2 + s2 * log(-s2 / s0);
            if (q < a) a = q;
        }
        return a;
    }
    a = (s0 < s1) ? s0 : s1;
    if (s0 > 0.0 && s1 > 0.0) {
        double lhs = pow(s0 / alpha, alpha) * pow(s1 / (1.0 - alpha), 1.0 - alpha);
        double d = lhs - (kind == EXPCONE_RPOW ? sqrt(2.0) : 1.0) * fabs(s2);
        if (d < a) a = d;
    }
    return a;
}
/* Worst signed slack over every block of the product cone, primal and dual:
 * R_+^n, each PSD block (smallest eigenvalue), each SOC/RQUAD block, each
 * exp/power block and its dual. */
static void ipm_cone_slacks(const ipmc *P, double *pri, double *dual) {
    const int n = P->n, nb = P->nb, nsoc = P->nsoc, nep = P->nep;
    double a = HUGE_VAL, b = HUGE_VAL;
#define MINQ(v) do { if ((v) < a) a = (v); } while (0)
#define MINQD(v) do { if ((v) < b) b = (v); } while (0)
    for (int i = 0; i < n; i++) { MINQ(P->xs[i]); MINQD(P->ss[i]); }
    for (int j = 0; j < nb; j++) { int d = P->dims[j];
        MINQ(min_eig(d, P->Xbar[j])); MINQD(min_eig(d, P->Sbar[j])); }
    for (int i = 0; i < nsoc; i++) { int kk = P->socdims[i];
        MINQ(soc_margin(P->Zsoc[i], kk)); MINQD(soc_margin(P->Ssoc[i], kk)); }
    for (int i = 0; i < nep; i++) {
        MINQ(exp_blk_slack(P->ekind[i], P->ealpha[i], P->ez + 3 * i));
        MINQD(exp_blk_dual_slack(P->ekind[i], P->ealpha[i], P->es + 3 * i)); }
#undef MINQ
#undef MINQD
    *pri = a; *dual = b;
}

/* Compensated dot product (Neumaier summation + FMA product residual).  On a
 * degenerate SDP the KKT residual loses digits to the double summation, and the
 * iterative refinement downstream can only correct the LU error it can actually
 * see -- a residual computed in plain double caps that.  Two doubles of
 * precision for the price of a few FMA (long double is 8 bytes on arm64). */
static double nsum_prod(const double *a, const double *b, int n) {
    double s = 0.0, c = 0.0;
    for (int i = 0; i < n; i++) {
        double p = a[i] * b[i];
        double e = fma(a[i], b[i], -p);
        double t = s + p;
        double bb = (fabs(s) >= fabs(p)) ? ((s - t) + p) : ((p - t) + s);
        c += bb + e;
        s = t;
    }
    return s + c;
}

/* ---- Sparse form of the unified KKT (attempts.md F81) ----
 * The dense route allocates Sys[Nsys*Nsys], fills it with a triple loop over
 * (k, l, i) and factors it with dense LU, both cubic: 12.5 s for a 2x2 PSD
 * block next to an 800-row path LP.  Where that work is large (SDP_SPARSE_WORK)
 * the same system is assembled entry by entry into a pattern that is fixed
 * for the whole solve and factored with the sparse LU (splu, partial
 * pivoting, the column ordering computed once).  The VALUES are the dense
 * route's: every entry is the same sum in the same order, only the terms that
 * are exactly zero (rows of A, PSD blocks and cones a row does not touch) are
 * skipped, and the equilibration is the same per-entry scaling.  What changes
 * is the factorization.  The switch is the dense route's cost per assembly as
 * it was written, Nsys^3 for the LU plus m^2 (n + sum d^2) for the triple loop
 * (the row count alone missed an 800-row LP next to a 2x2 PSD block: cheap
 * 800x800 LU, 1e9-flop assembly, 12 s).  The dense assembly now intersects the
 * rows instead (attempts.md F82), so below the threshold it is cheaper than the
 * estimate says -- the same 400-row model takes 0.034 s -- and the threshold
 * is kept where it was so that the routes do not move.  Below SDP_SPARSE_WORK
 * the dense route answers; the largest work in the test suite is
 * 1.98e8 and in the samples 8.35e7, except big_portfolio (8.2e8 .. 2.7e9).
 * GMB_SDP_SPARSE forces the sparse form at every size (parity tests),
 * GMB_SDP_DENSE disables it. */
#define SDP_SPARSE_WORK 4e8

/* componentwise backward error a refactored solution must reach (a fresh LU reaches ~1e-16) */
#define SDP_LU_BERR 1e-12

/* One KKT pattern: the triplets of its first assembly, their merged CSC, and
 * the column ordering.  A later assembly emits the same triplets in the same
 * order and adds each value at map[t]. */
typedef struct {
    int built, n, nnz, ntrip, cap;
    int *tr, *tc; double *tv;   /* first assembly, freed once the pattern is built */
    int *Ap, *Ai, *map;         /* CSC of the merged pattern; triplet -> position */
    double *Ax;
    double *scale;              /* row scales, column scales and invariant RHS terms */
    int *qperm;                 /* fill-reducing column order */
    int cheap;                  /* qperm is the degree order and its fill is not checked yet */
    struct SdpSpRed *red;       /* the pattern without its singleton pairs, or NULL */
} SdpSpKkt;
struct SdpSpRed;
static void sdp_sp_red_free(struct SdpSpRed *R);

/* Free one KKT pattern and everything it owns. */
static void sdp_sp_free(SdpSpKkt *P) {
    free(P->tr); free(P->tc); free(P->tv);
    sdp_sp_red_free(P->red);
    free(P->Ap); free(P->Ai); free(P->map); free(P->Ax); free(P->scale); free(P->qperm);
    memset(P, 0, sizeof *P);
}

/* Record one triplet of the first assembly. 0 ok, 1 out of memory. */
static int sdp_sp_push(SdpSpKkt *P, int r, int c, double v) {
    if (P->ntrip == P->cap) {
        int nc = P->cap ? 2 * P->cap : 1024;
        int *a = (int *)realloc(P->tr, (size_t)nc * sizeof(int));
        if (!a) return 1;
        P->tr = a;
        a = (int *)realloc(P->tc, (size_t)nc * sizeof(int));
        if (!a) return 1;
        P->tc = a;
        double *w = (double *)realloc(P->tv, (size_t)nc * sizeof(double));
        if (!w) return 1;
        P->tv = w;
        P->cap = nc;
    }
    P->tr[P->ntrip] = r; P->tc[P->ntrip] = c; P->tv[P->ntrip] = v;
    P->ntrip++;
    return 0;
}

/* Column order by ascending structural degree, ties by index: O(nnz).
 * On the conic KKT patterns (cone blocks of 3 coordinates, a few dense rows)
 * it gives the fill of the minimum-degree order within 1% at a fraction of
 * its cost (attempts.md F223).  It is a heuristic with no fill model, so the
 * first factorization checks it: see sdp_lu_factor_struct. */
static int *sdp_degree_order(int n, const int *Ap, const int *Ai) {
    int *cnt = (int *)calloc((size_t)n + 1, sizeof(int));
    int *perm = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    int *start = (int *)calloc((size_t)2 * n + 2, sizeof(int));
    if (!cnt || !perm || !start) { free(cnt); free(perm); free(start); return NULL; }
    for (int j = 0; j < n; j++) { cnt[j] += Ap[j + 1] - Ap[j];
        for (int p = Ap[j]; p < Ap[j + 1]; p++) if (Ai[p] != j) cnt[Ai[p]]++; }
    for (int j = 0; j < n; j++) start[(cnt[j] < 2 * n ? cnt[j] : 2 * n) + 1]++;
    for (int d = 0; d <= 2 * n; d++) start[d + 1] += start[d];
    for (int j = 0; j < n; j++) perm[start[cnt[j] < 2 * n ? cnt[j] : 2 * n]++] = j;
    free(cnt); free(start);
    return perm;
}
/* The column order of a new pattern: the degree order, to be checked by the
 * first factorization, or the minimum-degree order when the check cannot run
 * (GMB_NO_LU_REFACTOR factors without it) or GMB_KKT_AMD asks for it. */
static void sdp_sp_order(SdpSpKkt *P, int n) {
    if (!getenv("GMB_KKT_AMD") && !getenv("GMB_NO_LU_REFACTOR")) {
        P->qperm = sdp_degree_order(n, P->Ap, P->Ai);
        if (P->qperm) { P->cheap = 1; return; }
    }
    P->qperm = sym_amd_order(n, P->Ap, P->Ai);
}

/* ---- singleton pairs of a KKT pattern (attempts.md F228) ----
 * A cone member fixed by its bound leaves two trivial lines in the system: a
 * row r whose only entry is K[r,c] (the coordinate c equals a constant) and the
 * column r of its multiplier, whose only entry K[c,r] sits in the row of that
 * coordinate.  Such a pair is solved outside the factorization, exactly:
 *   u_c = g_r / K[r,c],     column c moves to the right-hand side,
 *   u_r = (g_c - sum_j K[c,j] u_j) / K[c,r]   once the rest is known.
 * The reduced pattern (rows and columns of the pairs removed) is a pattern of
 * its own, K below; the full one keeps receiving the assembled values. */
struct SdpSpRed {
    int ne, nr;                /* pairs; order of the reduced system */
    int *er, *ec;              /* row r and coordinate c of every pair (full indices) */
    int *krc, *kcr;            /* positions of K[r,c] and K[c,r] in the full pattern */
    int *full_of;              /* reduced index -> full index, ascending */
    int *rpos;                 /* full position -> reduced position, or -1 */
    int *bp, *bpos, *bcol;     /* row c of pair q: full position and reduced column of its kept entries */
    double *uc, *gc, *xf;      /* u_c and the adjusted g_c of the last right-hand side; full scratch */
    SdpSpKkt K;
};
static void sdp_sp_red_free(struct SdpSpRed *R) {
    if (!R) return;
    free(R->er); free(R->ec); free(R->krc); free(R->kcr); free(R->full_of); free(R->rpos);
    free(R->bp); free(R->bpos); free(R->bcol); free(R->uc); free(R->gc); free(R->xf);
    R->K.red = NULL;
    sdp_sp_free(&R->K);
    free(R);
}
/* Find the pairs of a freshly built pattern and build the reduced one.
 * 0 ok (P->red stays NULL when there is no pair), 1 out of memory. */
static int sdp_sp_reduce(SdpSpKkt *P) {
    int n = P->n, nnz = P->nnz, ne = 0;
    if (getenv("GMB_NO_KKT_PIN") || n < 3) return 0;
    int *rcnt = (int *)calloc((size_t)n, sizeof(int)), *rpos1 = (int *)malloc((size_t)n * sizeof(int));
    int *role = (int *)calloc((size_t)n, sizeof(int)), *pair = (int *)malloc((size_t)n * sizeof(int));
    if (!rcnt || !rpos1 || !role || !pair) { free(rcnt); free(rpos1); free(role); free(pair); return 1; }
    for (int j = 0; j < n; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { rcnt[P->Ai[p]]++; rpos1[P->Ai[p]] = p; }
    /* column of a position: needed only for the single entry of a singleton row */
    int *colof = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    if (!colof) { free(rcnt); free(rpos1); free(role); free(pair); return 1; }
    for (int j = 0; j < n; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) colof[p] = j;
    for (int r = 0; r < n; r++) {            /* role 1 = row/multiplier r, 2 = coordinate c */
        if (rcnt[r] != 1 || P->Ap[r + 1] - P->Ap[r] != 1 || role[r]) continue;
        int prc = rpos1[r], c = colof[prc], pcr = P->Ap[r];
        if (c == r || P->Ai[pcr] != c || role[c]) continue;
        if (rcnt[c] == 1 && P->Ap[c + 1] - P->Ap[c] == 1) continue;   /* a 2x2 island: leave it to the LU */
        if (!(fabs(P->Ax[prc]) > 0.0) || !(fabs(P->Ax[pcr]) > 0.0)) continue;
        role[r] = 1; role[c] = 2; pair[r] = pair[c] = ne++;
    }
    if (ne == 0 || n - 2 * ne < 1) { free(rcnt); free(rpos1); free(role); free(pair); free(colof); return 0; }
    struct SdpSpRed *R = (struct SdpSpRed *)calloc(1, sizeof *R);
    int nr = n - 2 * ne, bad = !R;
    int *keep = (int *)malloc((size_t)n * sizeof(int));
    if (!bad) {
        R->ne = ne; R->nr = nr;
        R->er = (int *)malloc((size_t)ne * sizeof(int)); R->ec = (int *)malloc((size_t)ne * sizeof(int));
        R->krc = (int *)malloc((size_t)ne * sizeof(int)); R->kcr = (int *)malloc((size_t)ne * sizeof(int));
        R->full_of = (int *)malloc((size_t)nr * sizeof(int));
        R->rpos = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
        R->bp = (int *)calloc((size_t)ne + 2, sizeof(int));
        R->uc = (double *)malloc((size_t)ne * sizeof(double)); R->gc = (double *)malloc((size_t)ne * sizeof(double));
        R->xf = (double *)malloc((size_t)n * sizeof(double));
        R->K.Ap = (int *)malloc(((size_t)nr + 1) * sizeof(int));
        bad = !keep || !R->er || !R->ec || !R->krc || !R->kcr || !R->full_of || !R->rpos || !R->bp ||
              !R->uc || !R->gc || !R->xf || !R->K.Ap;
    }
    if (!bad) {
        int k = 0, cnt = 0, nb = 0;
        for (int i = 0; i < n; i++) { keep[i] = role[i] ? -1 : k; if (!role[i]) R->full_of[k++] = i; }
        for (int r = 0; r < n; r++) if (role[r] == 1) { int q = pair[r];
            R->er[q] = r; R->krc[q] = rpos1[r]; R->ec[q] = colof[rpos1[r]]; R->kcr[q] = P->Ap[r]; }
        for (int j = 0; j < n; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { int i = P->Ai[p];
            R->rpos[p] = -1;
            if (keep[j] >= 0 && keep[i] >= 0) cnt++;
            else if (keep[j] >= 0 && role[i] == 2) { R->bp[pair[i] + 2]++; nb++; } }
        R->K.Ai = (int *)malloc((size_t)(cnt > 0 ? cnt : 1) * sizeof(int));
        R->K.Ax = (double *)malloc((size_t)(cnt > 0 ? cnt : 1) * sizeof(double));
        R->bpos = (int *)malloc((size_t)(nb > 0 ? nb : 1) * sizeof(int));
        R->bcol = (int *)malloc((size_t)(nb > 0 ? nb : 1) * sizeof(int));
        bad = !R->K.Ai || !R->K.Ax || !R->bpos || !R->bcol;
        if (!bad) {
            for (int q = 0; q < ne; q++) R->bp[q + 2] += R->bp[q + 1];   /* bp[q+1] = fill cursor of pair q */
            cnt = 0;
            for (int j = 0; j < n; j++) {
                if (keep[j] >= 0) R->K.Ap[keep[j]] = cnt;
                for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { int i = P->Ai[p];
                    if (keep[j] < 0) continue;
                    if (keep[i] >= 0) { R->rpos[p] = cnt; R->K.Ai[cnt] = keep[i]; R->K.Ax[cnt] = P->Ax[p]; cnt++; }
                    else if (role[i] == 2) { int e = R->bp[pair[i] + 1]++; R->bpos[e] = p; R->bcol[e] = keep[j]; } }
            }
            R->K.Ap[nr] = cnt;
            R->K.n = nr; R->K.nnz = cnt; R->K.built = 1;
            sdp_sp_order(&R->K, nr);
            bad = !R->K.qperm;
        }
    }
    free(rcnt); free(rpos1); free(role); free(pair); free(colof); free(keep);
    if (bad) { sdp_sp_red_free(R); return 1; }
    P->red = R;
    return 0;
}
/* Right-hand side of the reduced system, in place in g (the full one on entry),
 * and with `gather` the reduced matrix values from the full pattern.
 * 0 ok, 1 when a pair lost its pivot. */
static int sdp_sp_red_rhs(SdpSpKkt *P, double *g, int gather) {
    struct SdpSpRed *R = P->red;
    if (gather) for (int p = 0; p < P->nnz; p++) if (R->rpos[p] >= 0) R->K.Ax[R->rpos[p]] = P->Ax[p];
    for (int q = 0; q < R->ne; q++) {
        double d = P->Ax[R->krc[q]], e = P->Ax[R->kcr[q]];
        if (!(fabs(d) > 0.0) || !isfinite(d) || !(fabs(e) > 0.0) || !isfinite(e)) return 1;
        R->uc[q] = g[R->er[q]] / d;
    }
    for (int q = 0; q < R->ne; q++) { int c = R->ec[q]; double u = R->uc[q];
        for (int p = P->Ap[c]; p < P->Ap[c + 1]; p++) if (P->Ai[p] != R->er[q]) g[P->Ai[p]] -= P->Ax[p] * u; }
    for (int q = 0; q < R->ne; q++) R->gc[q] = g[R->ec[q]];
    for (int j = 0; j < R->nr; j++) g[j] = g[R->full_of[j]];
    return 0;
}
/* The full solution from the reduced one: x holds the reduced solution in the
 * column-scaled unknowns (x[j] * cc[j] is the unknown) and leaves with the full,
 * unscaled one; cc is set to 1 over the full order. */
static void sdp_sp_red_expand(SdpSpKkt *P, double *x, double *cc) {
    struct SdpSpRed *R = P->red;
    for (int j = 0; j < R->nr; j++) x[j] *= cc[j];
    for (int q = 0; q < R->ne; q++) {
        double t = R->gc[q];
        for (int e = R->bp[q]; e < R->bp[q + 1]; e++) t -= P->Ax[R->bpos[e]] * x[R->bcol[e]];
        R->xf[R->er[q]] = t / P->Ax[R->kcr[q]];
        R->xf[R->ec[q]] = R->uc[q];
    }
    for (int j = 0; j < R->nr; j++) R->xf[R->full_of[j]] = x[j];
    memcpy(x, R->xf, (size_t)P->n * sizeof(double));
    for (int i = 0; i < P->n; i++) cc[i] = 1.0;
}

/* Turn the recorded triplets into the merged CSC pattern (a repeated position
 * is one entry: splu requires distinct rows within a column), the triplet ->
 * position map, the values of this first assembly (summed in emission order,
 * as the later assemblies add them) and the column ordering. 0 ok, 1 memory. */
static int sdp_sp_build(SdpSpKkt *P, int n) {
    int nt = P->ntrip;
    int *cnt = (int *)calloc((size_t)n + 1, sizeof(int));
    int *ord = (int *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(int));
    int *mark = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    P->map = (int *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(int));
    P->Ap = (int *)malloc(((size_t)n + 1) * sizeof(int));
    P->Ai = (int *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(int));
    P->Ax = (double *)malloc((size_t)(nt > 0 ? nt : 1) * sizeof(double));
    if (!cnt || !ord || !mark || !P->map || !P->Ap || !P->Ai || !P->Ax) {
        free(cnt); free(ord); free(mark); return 1;
    }
    /* triplets grouped by column, emission order kept inside a column */
    for (int t = 0; t < nt; t++) cnt[P->tc[t] + 1]++;
    for (int j = 0; j < n; j++) cnt[j + 1] += cnt[j];
    for (int t = 0; t < nt; t++) ord[cnt[P->tc[t]]++] = t;
    for (int j = n; j > 0; j--) cnt[j] = cnt[j - 1];
    cnt[0] = 0;
    for (int i = 0; i < n; i++) mark[i] = -1;
    int nnz = 0;
    for (int j = 0; j < n; j++) {
        P->Ap[j] = nnz;
        for (int q = cnt[j]; q < cnt[j + 1]; q++) {
            int t = ord[q], r = P->tr[t];
            /* A negative index marks a link used only for ordering. */
            if (r < 0) r = ~r;
            if (mark[r] < P->Ap[j]) { mark[r] = nnz; P->Ai[nnz] = r; nnz++; }
            P->map[t] = mark[r];
        }
    }
    P->Ap[n] = nnz;
    int has_zero_links = 0;
    for (int t = 0; t < nt && !has_zero_links; t++) has_zero_links = P->tr[t] < 0;
    if (has_zero_links) {
        /* For more connected patterns, order the full graph before
         * dropping zero data links from the numeric factorization. */
        if (nnz > 8.0 * n) sdp_sp_order(P, n);
        for (int p = 0; p < nnz; p++) ord[p] = -1;
        for (int t = 0; t < nt; t++) if (P->tr[t] >= 0) ord[P->map[t]] = 0;
        int count = 0;
        for (int j = 0; j < n; j++) {
            int start = P->Ap[j];
            P->Ap[j] = count;
            for (int p = start; p < P->Ap[j+1]; p++) if (ord[p] >= 0) {
                ord[p] = count;
                P->Ai[count++] = P->Ai[p];
            }
        }
        P->Ap[n] = count;
        nnz = count;
        for (int t = 0; t < nt; t++) P->map[t] = ord[P->map[t]];
    }
    free(cnt); free(ord); free(mark);
    for (int p = 0; p < nnz; p++) P->Ax[p] = 0.0;
    for (int t = 0; t < nt; t++)
        if (P->map[t] >= 0) P->Ax[P->map[t]] += P->tv[t];
    free(P->tr); free(P->tc); free(P->tv);
    P->tr = P->tc = NULL; P->tv = NULL; P->cap = 0;
    P->n = n; P->nnz = nnz; P->built = 1;
    if (sdp_sp_reduce(P)) return 1;
    /* The reduced system has its own order. Order the full numerical
     * pattern only when it will be factored. */
    if (!P->red && !P->qperm) sdp_sp_order(P, n);
    return 0;
}

/* Refinement residual r = g - K x of a sparse pattern, with nsum_prod's
 * compensated sum kept per row (s, c are scratch of length n).  The columns
 * are visited in ascending order, so every row receives its products in the
 * order nsum_prod adds them on the dense row; a skipped zero changes nothing.
 * Returns max |r|. */
static double sdp_sp_resid(const SdpSpKkt *P, const double *x, const double *g,
                           double *r, double *s, double *c) {
    int n = P->n;
    for (int i = 0; i < n; i++) { s[i] = 0.0; c[i] = 0.0; }
    for (int j = 0; j < n; j++) { double xj = x[j];
        for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) { int i = P->Ai[p];
            double a = P->Ax[p], pr = a * xj, e = fma(a, xj, -pr), t = s[i] + pr;
            double bb = (fabs(s[i]) >= fabs(pr)) ? ((s[i] - t) + pr) : ((pr - t) + s[i]);
            c[i] += bb + e; s[i] = t; } }
    double rn = 0.0;
    for (int i = 0; i < n; i++) { r[i] = g[i] - (s[i] + c[i]); if (fabs(r[i]) > rn) rn = fabs(r[i]); }
    return rn;
}

/* Full factorization that leaves a factor whose STRUCTURE can be refactored later: exactly-zero entries
 * (zero multipliers, zero fill, common at the first iterations when the arrow matrices of a SOC block
 * are the identity) are kept in L and U, see splu_factor_keep. */
static SpluFact *sdp_lu_factor_struct(SdpSpKkt *P, int n) {
    SpluFact *f = splu_factor_keep(n, P->Ap, P->Ai, P->Ax, P->qperm);
    if (f && P->cheap) {
        /* First factorization under the degree order.  Fill beyond twice the
         * matrix means the heuristic missed: take the minimum-degree order
         * instead if its factor is smaller.  Checked once per pattern. */
        long lu = (long)f->Lp[n] + f->Up[n];
        P->cheap = 0;
        if (lu > 2L * P->nnz + 4L * n) {
            int *q = sym_amd_order(n, P->Ap, P->Ai);
            SpluFact *g = q ? splu_factor_keep(n, P->Ap, P->Ai, P->Ax, q) : NULL;
            if (g && (long)g->Lp[n] + g->Up[n] < lu) { free(P->qperm); P->qperm = q; splu_free(f); f = g; }
            else { free(q); if (g) splu_free(g); }
        }
    }
    return f;
}

/* Componentwise backward error max_i |g_i - (K x)_i| / (|g_i| + sum_j |K_ij x_j|) of a sparse pattern
 * (rows with an exactly zero residual do not count); the residual itself is left in r. */
static double sdp_sp_berr(const SdpSpKkt *P, const double *x, const double *g, double *r, double *den) {
    int n = P->n;
    for (int i = 0; i < n; i++) { r[i] = g[i]; den[i] = fabs(g[i]); }
    for (int j = 0; j < n; j++) for (int p = P->Ap[j]; p < P->Ap[j + 1]; p++) {
        int i = P->Ai[p]; double a = P->Ax[p] * x[j]; r[i] -= a; den[i] += fabs(a); }
    double e = 0.0;
    for (int i = 0; i < n; i++) {
        if (!isfinite(x[i]) || !isfinite(r[i]) || !isfinite(den[i])) return HUGE_VAL;
        double q = fabs(r[i]) / fmax(den[i], 1e-300);
        if (q > e) e = q;
    }
    return e;
}

/* Free the structure lists. */
static void sdp_spd_free(SdpSpData *D) {
    free(D->rp); free(D->ri); free(D->rv); free(D->cp); free(D->ci); free(D->cv);
    free(D->bp); free(D->bi); free(D->sp); free(D->si); free(D->ep); free(D->ei);
    free(D->kbp); free(D->kbj); free(D->ksp); free(D->ksj); free(D->kep); free(D->kej);
    free(D->kbq); free(D->ksq); free(D->keq); free(D->bv); free(D->sv); free(D->ev);
    memset(D, 0, sizeof *D);
}

/* One family of block lists (see SdpBlk), copied with every all-zero entry
 * dropped: a row touches a block when its data has a nonzero (len(j) numbers,
 * or `fixed` when len is NULL).  Rows stay ascending inside every block.
 * 0 ok, 1 out of memory. */
static int sdp_spd_blk(int nblk, const SdpBlk *B, const int *len, int fixed, int sq,
                       int **op, int **oi, const double ***ov) {
    int tot = (nblk > 0 && B) ? B->p[nblk] : 0;
    int *p = (int *)calloc((size_t)nblk + 1, sizeof(int));
    int *ri = (int *)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int));
    const double **v = (const double **)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(double *));
    if (!p || !ri || !v) { free(p); free(ri); free(v); return 1; }
    int nz = 0;
    for (int j = 0; j < nblk; j++) {
        p[j] = nz;
        int L = len ? (sq ? len[j] * len[j] : len[j]) : fixed;
        for (int q = B->p[j]; q < B->p[j + 1]; q++) {
            const double *d = B->val[q];
            int any = 0;
            if (d) for (int a = 0; a < L && !any; a++) if (d[a] != 0.0) any = 1;
            if (any) { ri[nz] = B->row[q]; v[nz] = d; nz++; }
        }
    }
    p[nblk] = nz;
    *op = p; *oi = ri; *ov = v;
    return 0;
}

/* The transpose of block -> rows lists: for every row the blocks it touches,
 * ascending (the blocks are visited in order), and the position q of each in
 * the block lists. 0 ok, 1 out of memory. */
static int sdp_spd_transpose(int m, int nblk, const int *bp, const int *bi,
                             int **okp, int **okj, int **okq) {
    int *kp = (int *)calloc((size_t)m + 1, sizeof(int));
    int *kj = (int *)malloc((size_t)(bp[nblk] > 0 ? bp[nblk] : 1) * sizeof(int));
    int *kq = (int *)malloc((size_t)(bp[nblk] > 0 ? bp[nblk] : 1) * sizeof(int));
    int *fill = (int *)malloc((size_t)(m > 0 ? m : 1) * sizeof(int));
    if (!kp || !kj || !kq || !fill) { free(kp); free(kj); free(kq); free(fill); return 1; }
    for (int q = 0; q < bp[nblk]; q++) kp[bi[q] + 1]++;
    for (int k = 0; k < m; k++) kp[k + 1] += kp[k];
    for (int k = 0; k < m; k++) fill[k] = kp[k];
    for (int j = 0; j < nblk; j++)
        for (int q = bp[j]; q < bp[j + 1]; q++) { int f = fill[bi[q]]++; kj[f] = j; kq[f] = q; }
    free(fill);
    *okp = kp; *okj = kj; *okq = kq;
    return 0;
}

/* Build the structure lists from A in compressed rows (columns strictly
 * ascending; an explicit zero is dropped) and the block lists. 0 ok, 1 memory. */
static int sdp_spd_build(SdpSpData *D, int m, int n, const SdpCsr *A,
                         int nb, const int *dims, const SdpBlk *Abar,
                         int nsoc, const int *socdims, const SdpBlk *Asoc,
                         int nep, const SdpBlk *Aexp) {
    size_t nz = 0;
    for (int k = 0; k < m; k++)
        for (int p = A->rp[k]; p < A->rp[k + 1]; p++) if (A->v[p] != 0.0) nz++;
    size_t nzc = nz > 0 ? nz : 1;
    D->rp = (int *)calloc((size_t)m + 1, sizeof(int));
    D->cp = (int *)calloc((size_t)n + 1, sizeof(int));
    D->ri = (int *)malloc(nzc * sizeof(int)); D->rv = (double *)malloc(nzc * sizeof(double));
    D->ci = (int *)malloc(nzc * sizeof(int)); D->cv = (double *)malloc(nzc * sizeof(double));
    if (!D->rp || !D->cp || !D->ri || !D->rv || !D->ci || !D->cv) return 1;
    size_t q = 0;
    for (int k = 0; k < m; k++) {
        D->rp[k] = (int)q;
        for (int p = A->rp[k]; p < A->rp[k + 1]; p++) { double a = A->v[p]; int i = A->ci[p];
            if (a != 0.0) { D->ri[q] = i; D->rv[q] = a; q++; D->cp[i + 1]++; } }
    }
    D->rp[m] = (int)q;
    for (int i = 0; i < n; i++) D->cp[i + 1] += D->cp[i];
    int *fill = (int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int));
    if (!fill) return 1;
    for (int i = 0; i < n; i++) fill[i] = D->cp[i];
    for (int k = 0; k < m; k++)           /* rows ascending inside every column */
        for (int p = D->rp[k]; p < D->rp[k + 1]; p++) {
            int i = D->ri[p]; D->ci[fill[i]] = k; D->cv[fill[i]] = D->rv[p]; fill[i]++; }
    free(fill);
    return sdp_spd_blk(nb, Abar, dims, 0, 1, &D->bp, &D->bi, &D->bv) ||
           sdp_spd_blk(nsoc, Asoc, socdims, 0, 0, &D->sp, &D->si, &D->sv) ||
           sdp_spd_blk(nep, Aexp, NULL, 3, 0, &D->ep, &D->ei, &D->ev) ||
           sdp_spd_transpose(m, nb, D->bp, D->bi, &D->kbp, &D->kbj, &D->kbq) ||
           sdp_spd_transpose(m, nsoc, D->sp, D->si, &D->ksp, &D->ksj, &D->ksq) ||
           sdp_spd_transpose(m, nep, D->ep, D->ei, &D->kep, &D->kej, &D->keq);
}

/* Rescue Newton solve for a PSD-only path whose Schur direction failed.
 * Retain scalar and svec(PSD) primal increments in [0 E; E' -H], where
 * H_i=s_i/x_i and H_j(D)=W_j^-1 D W_j^-1.  Eliminating these increments
 * gives the usual E H^-1 E' Schur system, but can erase its small directions
 * near a PSD face.  Solving the augmented equations retains A dx=-rp.
 * svec uses sqrt(2) on off-diagonals, preserving the trace inner product.
 * Recover dual increments from dual feasibility, avoiding a second ill-
 * conditioned congruence through W^-1.  The fixed workspace limit (512
 * rows) keeps this exceptional dense solve bounded; larger models retain
 * the existing non-convergence/fallback behavior.  No model is reduced.
 */
static double sdp_primal_step_residual(int m, const SdpSpData *S, const int *dims,
    size_t d2, const double *rp, const double *dx, const double *Dx) {
    double worst = 0;
    for (int k = 0; k < m; k++) {
        double r = rp[k];
        for (int p = S->rp[k]; p < S->rp[k+1]; p++) r += S->rv[p]*dx[S->ri[p]];
        for (int p = S->kbp[k]; p < S->kbp[k+1]; p++) {
            int j = S->kbj[p]; r += trAB(dims[j], S->bv[S->kbq[p]], Dx+(size_t)j*d2);
        }
        if (!isfinite(r)) return HUGE_VAL;
        if (fabs(r) > worst) worst = fabs(r);
    }
    return worst;
}

/* Equilibrate, solve and refine the augmented equations in place. */
static int sdp_aug_solve(int N, double *K, double *r,
                         double *cs, double *org, double *cor) {
 for(int i=0;i<N;i++){double mx=0;for(int j=0;j<N;j++)if(fabs(K[(size_t)i*N+j])>mx)mx=fabs(K[(size_t)i*N+j]);double rs=mx>0?1/mx:1;r[i]*=rs;for(int j=0;j<N;j++)K[(size_t)i*N+j]*=rs;}
 for(int j=0;j<N;j++){double mx=0;for(int i=0;i<N;i++)if(fabs(K[(size_t)i*N+j])>mx)mx=fabs(K[(size_t)i*N+j]);cs[j]=mx>0?1/mx:1;for(int i=0;i<N;i++)K[(size_t)i*N+j]*=cs[j];}
 memcpy(org,r,(size_t)N*sizeof(double));LuFact *lf=dmat_lu_factor(K,N);int ok=lf!=NULL;
 if(ok){dmat_lu_solve_comp(lf,r);
  for(int it=0;it<3;it++){
   double before=0,after=0;
   for(int i=0;i<N;i++){cor[i]=org[i]-nsum_prod(K+(size_t)i*N,r,N);if(fabs(cor[i])>before)before=fabs(cor[i]);}
   dmat_lu_solve_comp(lf,cor);for(int i=0;i<N;i++)r[i]+=cor[i];
   for(int i=0;i<N;i++){double e=fabs(org[i]-nsum_prod(K+(size_t)i*N,r,N));if(e>after)after=e;}
   if(!(after<before)){for(int i=0;i<N;i++)r[i]-=cor[i];break;}
  }
  for(int i=0;i<N;i++)if(!isfinite(r[i]))ok=0;
 }
 if(ok)for(int i=0;i<N;i++)r[i]*=cs[i];
 dmat_lu_free(lf);
 return ok;
}

/* Distinct singleton rows fix the corresponding packed primal steps.
 * Recover their multipliers from the eliminated stationarity rows. */
static int sdp_aug_singletons(int N, int m, const double *K, double *r,
                              double max_error, double *cs, double *org,
                              double *cor) {
    if (m == 0 || m > N / 2) return 0;
    int fixed[512], free_col[512], used[512] = {0};
    double step[512] = {0}, rhs[512];
    for (int i = 0; i < m; i++) {
        int col = -1;
        for (int j = m; j < N; j++) {
            if (K[(size_t)i * N + j] == 0.0) continue;
            if (col >= 0 || used[j]) return 0;
            col = j;
        }
        if (col < 0) return 0;
        fixed[i] = col;
        used[col] = 1;
        step[col] = r[i] / K[(size_t)i * N + col];
        if (!isfinite(step[col])) return 0;
    }
    int nf = 0;
    for (int i = m; i < N; i++) if (!used[i]) free_col[nf++] = i;
    if (nf > 0) {
        double *reduced = malloc((size_t)nf * nf * sizeof(double));
        if (!reduced) return 0;
        for (int i = 0; i < nf; i++) {
            int col = free_col[i];
            const double *row = K + (size_t)col * N;
            double value = r[col];
            for (int j = 0; j < m; j++) value -= row[fixed[j]] * step[fixed[j]];
            rhs[i] = value;
            for (int j = 0; j < nf; j++) reduced[(size_t)i * nf + j] = row[free_col[j]];
        }
        int ok = sdp_aug_solve(nf, reduced, rhs, cs, org, cor);
        free(reduced);
        if (!ok) return 0;
        for (int i = 0; i < nf; i++) step[free_col[i]] = rhs[i];
    }
    for (int i = 0; i < m; i++) {
        int col = fixed[i];
        const double *row = K + (size_t)col * N;
        step[i] = (r[col] - nsum_prod(row + m, step + m, N - m)) / row[i];
        if (!isfinite(step[i])) return 0;
        double error = K[(size_t)i * N + col] * step[col] - r[i];
        if (!isfinite(error) || fabs(error) > max_error) return 0;
    }
    for (int i = m; i < N; i++) {
        const double *row = K + (size_t)i * N;
        double error = nsum_prod(row, step, N) - r[i];
        double scale = 1.0 + fabs(r[i]);
        for (int j = 0; j < N; j++) scale += fabs(row[j] * step[j]);
        if (!isfinite(error) || !isfinite(scale) || fabs(error) > 1e-12 * scale)
            return 0;
    }
    memcpy(r, step, (size_t)N * sizeof(double));
    return 1;
}

static int sdp_aug_direction(int m,int n,int nb,const int *dims,size_t d2,
 const SdpSpData *S,const double *const *Cb,
 const double *xs,const double *ss,const double *const *Sb,const double *y,
 const double *rp,const double *rd,const double *Wi,const double *Xi,double target,double max_error,
 double *dy,double *dx,double *ds,double *Dx,double *Ds){
 /* Bound this dense rescue workspace before dimension products/allocations. */
 if(m>512||n>512-m)return 0;
 int q=n;
 for(int j=0;j<nb;j++){
  int d=dims[j];if(d<1||d>31)return 0;
  int packed=d*(d+1)/2;if(packed>512-m-q)return 0;q+=packed;
 }
 int N=m+q;
 double *K=calloc((size_t)N*N,sizeof(double)),*r=calloc(N,sizeof(double));
 double *cs=calloc(N,sizeof(double)),*org=calloc(N,sizeof(double)),*cor=calloc(N,sizeof(double));
 int *bj=calloc(q,sizeof(int)),*bi=calloc(q,sizeof(int)),*bl=calloc(q,sizeof(int));
 if(!K||!r||!cs||!org||!cor||!bj||!bi||!bl){free(K);free(r);free(cs);free(org);free(cor);free(bj);free(bi);free(bl);return 0;}
 for(int k=0;k<m;k++)r[k]=-rp[k];
 for(int i=0;i<n;i++){
  for(int p=S->cp[i];p<S->cp[i+1];p++){int k=S->ci[p];K[(size_t)k*N+m+i]=K[(size_t)(m+i)*N+k]=S->cv[p];}
  K[(size_t)(m+i)*N+m+i]=-ss[i]/xs[i];r[m+i]=-rd[i]+ss[i]-target/xs[i];
 }
 int z=n;
 for(int j=0;j<nb;j++){int d=dims[j];for(int a=0;a<d;a++)for(int b=a;b<d;b++,z++){
  bj[z]=j;bi[z]=a;bl[z]=b;double f=a==b?1:sqrt(2.0);
  double v=Cb[j][a*d+b]-target*Xi[(size_t)j*d2+a*d+b];
  for(int qq=S->bp[j];qq<S->bp[j+1];qq++){int k=S->bi[qq];double av=f*S->bv[qq][a*d+b];K[(size_t)k*N+m+z]=K[(size_t)(m+z)*N+k]=av;v-=S->bv[qq][a*d+b]*y[k];}
  r[m+z]=f*v;
 }}
 for(int u=n;u<q;u++)for(int v=n;v<q;v++)if(bj[u]==bj[v]){
  int j=bj[u],d=dims[j],a=bi[u],b=bl[u],c=bi[v],e=bl[v];const double *W=Wi+(size_t)j*d2;
  double h=W[a*d+c]*W[e*d+b];if(c!=e)h+=W[a*d+e]*W[c*d+b];
  if(c!=e)h/=sqrt(2.0);
  if(a!=b)h*=sqrt(2.0);
  K[(size_t)(m+u)*N+m+v]=-h;
 }
 int ok=n==0 && sdp_aug_singletons(N,m,K,r,max_error,cs,org,cor);
 if(!ok)ok=sdp_aug_solve(N,K,r,cs,org,cor);
 if(ok){
  /* Check the unscaled primal rows before committing any output vector. */
  for(int k=0;k<m&&ok;k++) {
   double residual=rp[k];
   for(int p=S->rp[k];p<S->rp[k+1];p++)residual+=S->rv[p]*r[m+S->ri[p]];
   for(int u=n;u<q;u++) {
    int j=bj[u],d=dims[j],a=bi[u],b=bl[u];
    for(int p=S->bp[j];p<S->bp[j+1];p++)if(S->bi[p]==k)
     residual+=(a==b?1:sqrt(2.0))*S->bv[p][a*d+b]*r[m+u];
   }
   if(!isfinite(residual)||fabs(residual)>max_error)ok=0;
  }
 }
 if(ok){
  for(int k=0;k<m;k++)dy[k]=r[k];
  for(int i=0;i<n;i++){dx[i]=r[m+i];double v=-rd[i];for(int p=S->cp[i];p<S->cp[i+1];p++)v-=S->cv[p]*dy[S->ci[p]];ds[i]=v;}
  for(int u=n;u<q;u++){int j=bj[u],d=dims[j],a=bi[u],b=bl[u];double v=r[m+u]/(a==b?1:sqrt(2.0));Dx[(size_t)j*d2+a*d+b]=Dx[(size_t)j*d2+b*d+a]=v;}
  for(int j=0;j<nb;j++){int d=dims[j];for(int a=0;a<d*d;a++){double v=Cb[j][a]-Sb[j][a];for(int qq=S->bp[j];qq<S->bp[j+1];qq++){int k=S->bi[qq];v-=S->bv[qq][a]*(y[k]+dy[k]);}Ds[(size_t)j*d2+a]=v;}}
 }
 free(K);free(r);free(cs);free(org);free(cor);free(bj);free(bi);free(bl);return ok;
}

/* ---- Experimental HSD (homogeneous self-dual) embedding, PSD+scalar only ----
 * Opt-in via GMB_SDP_HSD (default off, so unset behaves exactly as before):
 * the free-variable-as-difference-of-two-nonnegatives trick used throughout
 * the tree (primal.c splits every free scalar this way before calling
 * sdp_ipm) lets both halves drift together along the resulting null
 * direction with nothing but the log-barrier to restrain them -- measured on
 * a degenerate SOS certificate (M1, jcpaik/p2-kkt-flag-sos) both halves reach
 * ~1e6 while their difference, the variable that matters, sits at the wrong
 * value.  The self-dual embedding adds a homogenizing tau and an
 * infeasibility certificate kappa plus a normalizing theta row, which bounds
 * the whole trajectory instead of letting a null direction run away.  Kept
 * separate from the main IPM above (PSD+scalar blocks only, nsoc == 0 &&
 * nep == 0): it does not touch SOC or exp/power, and even where it applies it
 * is a second, unproven code path -- opt-in until it is validated the way
 * the primary path was (three ways: hand value, full KKT via public getters,
 * BAS vs ITR cross-check). */

/* Double-double (error-free transformations): the Newton system here mixes
 * the same wildly different magnitudes that motivated dmat_lu_solve_comp,
 * and a homogeneous embedding adds tau/kappa/theta columns that couple every
 * row to the model's own scale -- two doubles of mantissa is cheap next to
 * getting the direction wrong. */
typedef struct { double hi, lo; } hdd;

/* Builds a double-double value from a double (zero low part).
 * Entry point for the HSD double-double Newton arithmetic. */
static hdd hdd_make(double x) { hdd r = { x, 0.0 }; return r; }

/* Double-double addition with error-free transformation of the high parts.
 * Returns the rounded sum with its residual in the low part. */
static hdd hdd_add(hdd a, hdd b) {
    double s = a.hi + b.hi, v = s - a.hi;
    double e = (a.hi - (s - v)) + (b.hi - v) + a.lo + b.lo;
    hdd r = { s + e, e - ((s + e) - s) };
    return r;
}

/* Double-double negation (negates high and low parts).
 * Used to implement subtraction via addition. */
static hdd hdd_neg(hdd a) { hdd r = { -a.hi, -a.lo }; return r; }
/* Double-double subtraction implemented as addition of the negated operand.
 * Preserves the extra precision of the double-double format. */
static hdd hdd_sub(hdd a, hdd b) { return hdd_add(a, hdd_neg(b)); }

/* Double-double multiplication with FMA-based product residual.
 * Keeps two doubles of mantissa for the HSD Newton system. */
static hdd hdd_mul(hdd a, hdd b) {
    double p = a.hi * b.hi;
    double e = fma(a.hi, b.hi, -p) + a.hi * b.lo + a.lo * b.hi + a.lo * b.lo;
    hdd r = { p + e, e - ((p + e) - p) };
    return r;
}

/* Double-double division by two Newton refinement steps on the quotient.
 * Used by the HSD dense LU with partial pivoting. */
static hdd hdd_div(hdd a, hdd b) {
    double q = a.hi / b.hi;
    hdd x = hdd_make(q);
    for (int it = 0; it < 2; it++) {
        hdd rem = hdd_sub(a, hdd_mul(b, x));
        x = hdd_add(x, hdd_make(rem.hi / b.hi));
    }
    return x;
}

/* Dense LU with partial pivoting, double-double throughout (factors a COPY,
 * unlike dmat_lu_factor/dmat_lu_solve which this does not share -- the HSD
 * Newton system is rebuilt and refactored every iteration just like the
 * primary path's Nsys, so there is no factorisation to keep between calls).
 * Returns -1 on an exactly zero pivot or allocation failure, 0 on success,
 * solution written back into v. */
static int hsd_ddsolve(const double *M, double *v, int n) {
    hdd *a = (hdd *)malloc((size_t)n * (size_t)n * sizeof(hdd));
    hdd *b = (hdd *)malloc((size_t)n * sizeof(hdd));
    if (!a || !b) { free(a); free(b); return -1; }
    for (int i = 0; i < n * n; i++) a[i] = hdd_make(M[i]);
    for (int i = 0; i < n; i++) b[i] = hdd_make(v[i]);
    for (int k = 0; k < n; k++) {
        int p = k;
        double mx = fabs(a[(size_t)k * n + k].hi);
        for (int i = k + 1; i < n; i++) {
            double z = fabs(a[(size_t)i * n + k].hi);
            if (z > mx) { mx = z; p = i; }
        }
        if (mx < 1e-300) { free(a); free(b); return -1; }
        if (p != k) {
            for (int j = 0; j < n; j++) {
                hdd t = a[(size_t)k * n + j];
                a[(size_t)k * n + j] = a[(size_t)p * n + j];
                a[(size_t)p * n + j] = t;
            }
            hdd t = b[k]; b[k] = b[p]; b[p] = t;
        }
        for (int i = k + 1; i < n; i++) {
            hdd f = hdd_div(a[(size_t)i * n + k], a[(size_t)k * n + k]);
            for (int j = k + 1; j < n; j++)
                a[(size_t)i * n + j] = hdd_sub(a[(size_t)i * n + j], hdd_mul(f, a[(size_t)k * n + j]));
            b[i] = hdd_sub(b[i], hdd_mul(f, b[k]));
            a[(size_t)i * n + k] = hdd_make(0.0);
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        hdd t = b[i];
        for (int j = i + 1; j < n; j++) t = hdd_sub(t, hdd_mul(a[(size_t)i * n + j], b[j]));
        b[i] = hdd_div(t, a[(size_t)i * n + i]);
    }
    for (int i = 0; i < n; i++) v[i] = b[i].hi + b[i].lo;
    free(a); free(b);
    return 0;
}

/* Residuals and objective of the homogeneous embedding at (x,s,X,S,y,tau,
 * kappa,theta).  bb/bc/BC are the fixed offset vectors (b - A x0 etc., built
 * once from the artificial starting point in hsd_psd) and bz is the
 * embedding's own scalar offset; rg is the duality-gap residual (pobj - dobj
 * + kappa + bz*theta) and rn the normalizing-row residual -- these two close
 * the embedding the way rp/rd close the ordinary primal-dual system. */
typedef struct { double pf, df, mu, rg, rn, pobj, dobj; } hsd_stat;

/* Measures the HSD-embedded iterate: primal/dual residuals, mu, gap and the
 * normalizing-row residual rn for the homogeneous self-dual path. */
static hsd_stat hsd_measure(int m, int n, int nb, const int *dims, size_t d2,
        const double *A, const double *b, const double *c,
        const double *const *C, const double *const *AB,
        const double *bb, const double *bc, const double *BC, double bz,
        const double *x, const double *s, const double *const *X, const double *const *S,
        const double *y, double tau, double kap, double theta,
        double *rp, double *rd, double *rB, int nu) {
    hsd_stat R = { 0, 0, 0, 0, 0, 0, 0 };
    for (int k = 0; k < m; k++) {
        double v = -b[k] * tau + bb[k] * theta;
        for (int i = 0; i < n; i++) v += A[(size_t)k * n + i] * x[i];
        for (int j = 0; j < nb; j++) v += trAB(dims[j], AB[(size_t)k * nb + j], X[j]);
        rp[k] = v; if (fabs(v) > R.pf) R.pf = fabs(v);
        R.dobj += b[k] * y[k];
    }
    for (int i = 0; i < n; i++) {
        double v = s[i] - c[i] * tau + bc[i] * theta;
        for (int k = 0; k < m; k++) v += A[(size_t)k * n + i] * y[k];
        rd[i] = v; if (fabs(v) > R.df) R.df = fabs(v);
        R.mu += x[i] * s[i]; R.pobj += c[i] * x[i];
    }
    for (int j = 0; j < nb; j++) {
        int d = dims[j];
        double *r = rB + (size_t)j * d2;
        for (int a = 0; a < d * d; a++) r[a] = S[j][a] - C[j][a] * tau + BC[(size_t)j * d2 + a] * theta;
        for (int k = 0; k < m; k++) for (int a = 0; a < d * d; a++) r[a] += AB[(size_t)k * nb + j][a] * y[k];
        for (int a = 0; a < d * d; a++) if (fabs(r[a]) > R.df) R.df = fabs(r[a]);
        R.mu += trAB(d, X[j], S[j]); R.pobj += trAB(d, C[j], X[j]);
    }
    R.mu = (R.mu + tau * kap) / nu;
    R.rg = R.pobj - R.dobj + kap + bz * theta;
    R.rn = -bz * tau - nu;
    for (int k = 0; k < m; k++) R.rn += bb[k] * y[k];
    for (int i = 0; i < n; i++) R.rn -= bc[i] * x[i];
    for (int j = 0; j < nb; j++) R.rn -= trAB(dims[j], BC + (size_t)j * d2, X[j]);
    if (fabs(R.rg) > R.pf) R.pf = fabs(R.rg);
    if (fabs(R.rn) > R.pf) R.pf = fabs(R.rn);
    return R;
}

/* PSD+scalar homogeneous self-dual IPM (multiplier block plus
 * tau, theta, scalar and PSD direction columns); kappa is eliminated from the tau row,
 * same as the primary path eliminates ds/dz from dy.  Mehrotra predictor
 * (pass 0, sigma=0) then corrector (pass 1) exactly like sdp_ipm's main loop;
 * the corrector's own direction gets up to 5 rounds of double-double
 * iterative refinement (mirroring the primary path's refine_on loop, but in
 * dd arithmetic throughout rather than compensated residual + double
 * solve). Accept/backtrack on the same pf+df+mu merit as sdp_ipm. */
static int hsd_psd_core(int m, int n, const double *A, const double *b, const double *c,
        int nb, const int *dims, const double *const *C, const double *const *AB,
        int max_iter, double rtol_pri, double rtol_dual, double rtol_gap,
        double *x, double *const *X, double *y, double *const *S) {
    int dmax = 1, nu = n + 1;
    for (int j = 0; j < nb; j++) { if (dims[j] > dmax) dmax = dims[j]; nu += dims[j]; }
    size_t d2 = (size_t)dmax * dmax, bd2 = (size_t)nb * d2;
    /* Keep scalar and symmetric PSD directions explicit. With dependent
     * equalities removed by hsd_psd, this avoids squaring their conditioning
     * in the Schur complement before the double-double solve. */
    int nq = 0;
    for (int j = 0; j < nb; j++) nq += dims[j] * (dims[j] + 1) / 2;
    int N = m + 2 + n + nq;
    double *xx = (double *)calloc((size_t)n, sizeof(double)), *ss = (double *)calloc((size_t)n, sizeof(double));
    double *bb = (double *)calloc((size_t)m, sizeof(double)), *bc = (double *)calloc((size_t)n, sizeof(double));
    double *BC = (double *)calloc(bd2, sizeof(double)), *rp = (double *)calloc((size_t)m, sizeof(double));
    double *rd = (double *)calloc((size_t)n, sizeof(double)), *rB = (double *)calloc(bd2, sizeof(double));
    double *W = (double *)calloc(bd2, sizeof(double)), *Wi = (double *)calloc(bd2, sizeof(double)), *Xi = (double *)calloc(bd2, sizeof(double));
    double *WA = (double *)calloc((size_t)m * bd2, sizeof(double));
    double *WC = (double *)calloc(bd2, sizeof(double)), *WB = (double *)calloc(bd2, sizeof(double));
    double *base = (double *)calloc(bd2, sizeof(double)), *dx = (double *)calloc((size_t)n, sizeof(double));
    double *ds = (double *)calloc((size_t)n, sizeof(double)), *dX = (double *)calloc(bd2, sizeof(double));
    double *dS = (double *)calloc(bd2, sizeof(double)), *dy = (double *)calloc((size_t)m, sizeof(double));
    double *K = (double *)calloc((size_t)N * N, sizeof(double)), *rhs = (double *)calloc((size_t)N, sizeof(double));
    double *t1 = (double *)calloc(d2, sizeof(double)), *t2 = (double *)calloc(d2, sizeof(double));
    double *t3 = (double *)calloc(d2, sizeof(double)), *g = (double *)calloc(d2, sizeof(double));
    double *row = (double *)calloc((size_t)N, sizeof(double)), *col = (double *)calloc((size_t)N, sizeof(double));
    double *snap = (double *)calloc((size_t)(2 * n) + 2 * bd2 + (size_t)m + 3, sizeof(double));
    if (!xx || !ss || !bb || !bc || !BC || !rp || !rd || !rB || !W || !Wi || !Xi || !WA || !WC || !WB ||
        !base || !dx || !ds || !dX || !dS || !dy || !K || !rhs || !t1 || !t2 || !t3 || !g || !row || !col || !snap)
        goto fail;
    for (int i = 0; i < n; i++) { xx[i] = 10; ss[i] = 1; bc[i] = c[i] - 1; }
    for (int j = 0; j < nb; j++) {
        int d = dims[j];
        for (int a = 0; a < d * d; a++) X[j][a] = S[j][a] = 0;
        for (int a = 0; a < d; a++) X[j][a * d + a] = S[j][a * d + a] = 1;
        for (int a = 0; a < d * d; a++) BC[(size_t)j * d2 + a] = C[j][a] - S[j][a];
    }
    double tau = 1, kap = 1, theta = 1, p0 = 0, bz;
    double best_viol = 1e300;
    for (int i = 0; i < n; i++) p0 += c[i] * xx[i];
    for (int j = 0; j < nb; j++) p0 += trAB(dims[j], C[j], X[j]);
    bz = -p0 - 1;
    for (int k = 0; k < m; k++) {
        bb[k] = b[k];
        for (int i = 0; i < n; i++) bb[k] -= A[(size_t)k * n + i] * xx[i];
        for (int j = 0; j < nb; j++) bb[k] -= trAB(dims[j], AB[(size_t)k * nb + j], X[j]);
        y[k] = 0;
    }
    double bn = 0, cn = 0;
    for (int k = 0; k < m; k++) if (fabs(b[k]) > bn) bn = fabs(b[k]);
    for (int i = 0; i < n; i++) if (fabs(c[i]) > cn) cn = fabs(c[i]);
    int status = 1;
    const char *why = "max_iter";
    double mwin[MWIN]; int nwin = 0, iwin = 0;
    for (int it = 0; it < max_iter; it++) {
        if (primal_cb_iter_on) primal_cb_iter(34);
        hsd_stat R = hsd_measure(m, n, nb, dims, d2, A, b, c, C, AB, bb, bc, BC, bz,
                                  xx, ss, (const double *const *)X, (const double *const *)S,
                                  y, tau, kap, theta, rp, rd, rB, nu);
        /* The embedding residual alone is insufficient while theta != 0:
         * remove its artificial offsets when judging the original model.
         * Keep the embedding equations in the maximum as well. */
        double pf_model=R.pf,df_model=R.df;
        for(int k=0;k<m;k++) pf_model=fmax(pf_model,fabs(rp[k]-bb[k]*theta));
        for(int i=0;i<n;i++) df_model=fmax(df_model,fabs(rd[i]-bc[i]*theta));
        for(int j=0;j<nb;j++) for(int a=0;a<dims[j]*dims[j];a++)
            df_model=fmax(df_model,fabs(rB[(size_t)j*d2+a]-BC[(size_t)j*d2+a]*theta));
        double pri = pf_model / (tau * (1 + bn)), dual = df_model / (tau * (1 + cn));
        /* A relative aggregate gap may close before a scalar bound's
         * complementary product meets the public dual-quality criterion.
         * Judge each product in the original units x/tau, s/tau as well. */
        for (int i = 0; i < n; i++) {
            double comp = fabs((xx[i] / tau) * (ss[i] / (tau + ss[i])));
            if (comp > dual) dual = comp;
        }
        double gap = fabs(R.pobj - R.dobj) / (tau + fabs(R.pobj) + fabs(R.dobj));
        double viol = pri / rtol_pri;
        if (dual / rtol_dual > viol) viol = dual / rtol_dual;
        if (gap / rtol_gap > viol) viol = gap / rtol_gap;
        /* best-iterate selector (same role as the primary path's snapshot):
         * the non-monotone window can let the residuals oscillate, so the
         * point that must be published is the one with the smallest violation,
         * not the last one. */
        if (isfinite(viol) && viol < best_viol) {
            best_viol = viol;
            double *sp = snap;
            memcpy(sp, xx, (size_t)n * sizeof(double)); sp += n;
            memcpy(sp, ss, (size_t)n * sizeof(double)); sp += n;
            for (int j = 0; j < nb; j++) { int d = dims[j]; memcpy(sp + (size_t)j * d2, X[j], (size_t)d * d * sizeof(double)); }
            sp += bd2;
            for (int j = 0; j < nb; j++) { int d = dims[j]; memcpy(sp + (size_t)j * d2, S[j], (size_t)d * d * sizeof(double)); }
            sp += bd2;
            memcpy(sp, y, (size_t)m * sizeof(double)); sp += m;
            sp[0] = tau; sp[1] = kap; sp[2] = theta;
        }
        if (getenv("GMB_DBG") && (it % 10 == 0 || it == max_iter - 1))
            fprintf(stderr, "[HSD] it=%d tau=%.7g kap=%.7g th=%.7g mu=%.3g pri=%.3g dual=%.3g gap=%.3g pf=%.3g df=%.3g viol=%.3g"
                            " p0=%.4g bz=%.4g bzth=%.4g rg=%.4g rn=%.4g bn=%.4g cn=%.4g nu=%d\n",
                    it, tau, kap, theta, R.mu, pri, dual, gap, R.pf, R.df, viol,
                    p0, bz, bz * theta, R.rg, R.rn, bn, cn, nu);
        if (isfinite(pri) && isfinite(dual) && isfinite(gap) && tau > 1e-12 &&
            pri <= rtol_pri && dual <= rtol_dual && gap <= rtol_gap) {
            status = 0; why = "triple inside the declared tolerances"; break;
        }
        if (!(R.mu > 0 && isfinite(R.mu) && tau > 1e-16 && kap > 0 && theta > 0)) {
            why = "left the homogeneous interior (mu/tau/kappa/theta guard)";
            break;
        }
        for (int j = 0; j < nb; j++) {
            int d = dims[j]; double *wj = W + (size_t)j * d2;
            sym_fun(d, X[j], 0, t1); mmul(d, t1, S[j], t2); mmul(d, t2, t1, t3);
            sym_fun(d, t3, 1, t2); mmul(d, t1, t2, t3); mmul(d, t3, t1, wj);
            sym_fun(d, wj, 2, Wi + (size_t)j * d2); sym_fun(d, X[j], 2, Xi + (size_t)j * d2);
            mmul(d, wj, C[j], t1); mmul(d, t1, wj, WC + (size_t)j * d2);
            mmul(d, wj, BC + (size_t)j * d2, t1); mmul(d, t1, wj, WB + (size_t)j * d2);
            for (int k = 0; k < m; k++) { mmul(d, wj, AB[(size_t)k * nb + j], t1); mmul(d, t1, wj, WA + ((size_t)k * nb + j) * d2); }
        }
        double sigma = 0;
        for (int pass = 0; pass < 2; pass++) {
            memset(K, 0, (size_t)N * N * sizeof(double));
            memset(rhs, 0, (size_t)N * sizeof(double));
            for (int j = 0; j < nb; j++) {
                int d = dims[j]; int off = (int)((size_t)j * d2); double *q = base + off;
                for (int a = 0; a < d * d; a++) q[a] = rB[off + a] - S[j][a] + sigma * R.mu * Xi[off + a];
                mmul(d, W + off, q, t1); mmul(d, t1, W + off, q);
            }
            for (int k = 0; k < m; k++) {
                rhs[k] = -rp[k];
                K[(size_t)k * N + m] = -b[k];
                K[(size_t)k * N + m+1] = bb[k];
                K[(size_t)m * N + k] = -b[k];
                K[(size_t)(m+1) * N + k] = bb[k];
            }
            rhs[m] = -R.rg - (sigma * R.mu - tau * kap) / tau;
            rhs[m+1] = -R.rn;
            K[(size_t)m*N+m] = -kap/tau;
            K[(size_t)m*N+m+1] = bz;
            K[(size_t)(m+1)*N+m] = -bz;
            for (int i=0;i<n;i++) {
                int r=m+2+i;
                rhs[r] = -(rd[i]-ss[i]+sigma*R.mu/xx[i]);
                K[(size_t)r*N+r] = -ss[i]/xx[i];
                K[(size_t)r*N+m] = -c[i];
                K[(size_t)r*N+m+1] = bc[i];
                K[(size_t)m*N+r] = c[i];
                K[(size_t)(m+1)*N+r] = -bc[i];
                for(int k=0;k<m;k++) K[(size_t)k*N+r]=K[(size_t)r*N+k]=A[(size_t)k*n+i];
            }
            /* PSD directions use lower-triangle coordinates. Trace rows
             * count off-diagonals twice; cone equations use each entry once. */
            int r=m+2+n;
            for (int j=0;j<nb;j++) {
                int d=dims[j];size_t off=(size_t)j*d2;
                for(int u=0;u<d;u++) for(int v=0;v<=u;v++,r++) {
                    int uv=u*d+v;double w=u==v?1.0:2.0;
                    rhs[r]=base[off+uv];
                    K[(size_t)r*N+r]=1.0;
                    K[(size_t)r*N+m]=WC[off+uv];
                    K[(size_t)r*N+m+1]=-WB[off+uv];
                    K[(size_t)m*N+r]=w*C[j][uv];
                    K[(size_t)(m+1)*N+r]=-w*BC[off+uv];
                    for(int k=0;k<m;k++) {
                        K[(size_t)k*N+r]=w*AB[(size_t)k*nb+j][uv];
                        K[(size_t)r*N+k]=-WA[((size_t)k*nb+j)*d2+uv];
                    }
                }
            }
            for (int k = 0; k < m; k++) {
                double mx = 0; for (int l = 0; l < N; l++) if (fabs(K[(size_t)k * N + l]) > mx) mx = fabs(K[(size_t)k * N + l]);
                row[k] = mx > 0 ? 1 / mx : 1;
            }
            for (int k = m; k < N; k++) {
                double mx = 0; for (int l = 0; l < N; l++) if (fabs(K[(size_t)k * N + l]) > mx) mx = fabs(K[(size_t)k * N + l]);
                row[k] = mx > 0 ? 1 / mx : 1;
            }
            for (int k = 0; k < N; k++) { rhs[k] *= row[k]; for (int l = 0; l < N; l++) K[(size_t)k * N + l] *= row[k]; }
            for (int l = 0; l < N; l++) {
                double mx = 0; for (int k = 0; k < N; k++) if (fabs(K[(size_t)k * N + l]) > mx) mx = fabs(K[(size_t)k * N + l]);
                col[l] = mx > 0 ? 1 / mx : 1;
                for (int k = 0; k < N; k++) K[(size_t)k * N + l] *= col[l];
            }
            if (hsd_ddsolve(K, rhs, N)) goto finish;
            for (int k = 0; k < N; k++) rhs[k] *= col[k];
            for (int k = 0; k < m; k++) dy[k] = rhs[k];
            for (int i=0;i<n;i++) dx[i]=rhs[m+2+i];
            r=m+2+n;
            for (int j=0;j<nb;j++) {
                int d=dims[j];size_t off=(size_t)j*d2;
                for(int u=0;u<d;u++) for(int v=0;v<=u;v++,r++)
                    dX[off+u*d+v]=dX[off+v*d+u]=rhs[r];
            }
            double dtau = rhs[m], dtheta = rhs[m + 1], dkap = (sigma * R.mu - tau * kap - kap * dtau) / tau;
            for (int ir = 0; ir < 5; ir++) {
                for (int i = 0; i < n; i++) {
                    ds[i] = -(ss[i] / xx[i]) * dx[i] - ss[i] + sigma * R.mu / xx[i];
                }
                for (int j = 0; j < nb; j++) {
                    int d = dims[j]; size_t off = (size_t)j * d2;
                    for (int a = 0; a < d * d; a++) g[a] = rB[off + a] - S[j][a] + sigma * R.mu * Xi[off + a] - C[j][a] * dtau + BC[off + a] * dtheta;
                    for (int k = 0; k < m; k++) for (int a = 0; a < d * d; a++) g[a] += AB[(size_t)k * nb + j][a] * dy[k];
                    /* dX is solved explicitly in the augmented system. */
                    /* dS = -Wi dX Wi - S + sigma*mu*Xi algebraically simplifies to
                     * -g - S + sigma*mu*Xi when Wi is EXACTLY W's inverse (dX = W g
                     * W, so Wi dX Wi = Wi W g W Wi = g).  Computing it via the
                     * matrix round-trip instead loses digits proportional to
                     * cond(W): on M1 (degree 8) W's eigenvalues span emin=3.5e-05
                     * to emax=6.7e+06 (cond ~1.9e11), and going through Wi*dX*Wi
                     * amplifies g by cond(W) and then divides it back out, losing
                     * ~cond(W)*eps of the result -- measured as the dual Newton
                     * equation (which the scalar block satisfies to 1e-16) failing
                     * by ~1e-3 to 1e-2 on the bar block, which is exactly why any
                     * accepted step blew up the dual residual and forced alpha
                     * toward machine epsilon.  The direct form needs no inverse at
                     * all, so it has no such cancellation to lose digits to. */
                    for (int a = 0; a < d * d; a++) dS[off + a] = -g[a] - S[j][a] + sigma * R.mu * Xi[off + a];
                }
                double maxerr = 0;
                for (int k = 0; k < m; k++) {
                    double v = rp[k] - b[k] * dtau + bb[k] * dtheta;
                    for (int i = 0; i < n; i++) v += A[(size_t)k * n + i] * dx[i];
                    for (int j = 0; j < nb; j++) v += trAB(dims[j], AB[(size_t)k * nb + j], dX + (size_t)j * d2);
                    rhs[k] = -v * row[k]; if (fabs(v) > maxerr) maxerr = fabs(v);
                }
                double eg = R.rg + dkap + bz * dtheta;
                for (int k = 0; k < m; k++) eg -= b[k] * dy[k];
                for (int i = 0; i < n; i++) eg += c[i] * dx[i];
                for (int j = 0; j < nb; j++) eg += trAB(dims[j], C[j], dX + (size_t)j * d2);
                rhs[m] = -eg * row[m]; if (fabs(eg) > maxerr) maxerr = fabs(eg);
                double en = R.rn - bz * dtau;
                for (int k = 0; k < m; k++) en += bb[k] * dy[k];
                for (int i = 0; i < n; i++) en -= bc[i] * dx[i];
                for (int j = 0; j < nb; j++) en -= trAB(dims[j], BC + (size_t)j * d2, dX + (size_t)j * d2);
                rhs[m + 1] = -en * row[m + 1]; if (fabs(en) > maxerr) maxerr = fabs(en);
                for(int i=0;i<n;i++) {
                    double v=rd[i]-ss[i]+sigma*R.mu/xx[i]-(ss[i]/xx[i])*dx[i]-c[i]*dtau+bc[i]*dtheta;
                    for(int k=0;k<m;k++) v+=A[(size_t)k*n+i]*dy[k];
                    rhs[m+2+i]=-v*row[m+2+i];
                    if(fabs(v)>maxerr)maxerr=fabs(v);
                }
                r=m+2+n;
                for(int j=0;j<nb;j++) {
                    int d=dims[j];size_t off=(size_t)j*d2;
                    for(int u=0;u<d;u++) for(int v=0;v<=u;v++,r++) {
                        int uv=u*d+v;
                        double e=dX[off+uv]-base[off+uv]+WC[off+uv]*dtau-WB[off+uv]*dtheta;
                        for(int k=0;k<m;k++) e-=WA[((size_t)k*nb+j)*d2+uv]*dy[k];
                        rhs[r]=-e*row[r];if(fabs(e)>maxerr)maxerr=fabs(e);
                    }
                }
                if (maxerr < 1e-13 || ir == 4) break;
                if (hsd_ddsolve(K, rhs, N)) goto finish;
                for (int k = 0; k < m; k++) dy[k] += rhs[k] * col[k];
                for(int i=0;i<n;i++) dx[i]+=rhs[m+2+i]*col[m+2+i];
                r=m+2+n;
                for(int j=0;j<nb;j++) {
                    int d=dims[j];size_t off=(size_t)j*d2;
                    for(int u=0;u<d;u++) for(int v=0;v<=u;v++,r++) {
                        dX[off+u*d+v]+=rhs[r]*col[r];
                        dX[off+v*d+u]=dX[off+u*d+v];
                    }
                }
                dtau += rhs[m] * col[m]; dtheta += rhs[m + 1] * col[m + 1];
                dkap = (sigma * R.mu - tau * kap - kap * dtau) / tau;
            }
            double alpha = 1;
            for (int i = 0; i < n; i++) {
                if (dx[i] < 0 && -xx[i] / dx[i] < alpha) alpha = -xx[i] / dx[i];
                if (ds[i] < 0 && -ss[i] / ds[i] < alpha) alpha = -ss[i] / ds[i];
            }
            if (dtau < 0 && -tau / dtau < alpha) alpha = -tau / dtau;
            if (dkap < 0 && -kap / dkap < alpha) alpha = -kap / dkap;
            if (dtheta < 0 && -theta / dtheta < alpha) alpha = -theta / dtheta;
            for (int j = 0; j < nb; j++) {
                int d = dims[j]; size_t off = (size_t)j * d2;
                sym_fun(d, X[j], 1, t1); mmul(d, t1, dX + off, t2); mmul(d, t2, t1, t3);
                double e; min_eig_sign(d, t3, &e); if (e < 0 && -1 / e < alpha) alpha = -1 / e;
                sym_fun(d, S[j], 1, t1); mmul(d, t1, dS + off, t2); mmul(d, t2, t1, t3);
                min_eig_sign(d, t3, &e); if (e < 0 && -1 / e < alpha) alpha = -1 / e;
            }
            if (alpha > 1) alpha = 1;
            alpha *= 0.99;
            if (pass == 0) {
                double mup = (tau + alpha * dtau) * (kap + alpha * dkap);
                for (int i = 0; i < n; i++) mup += (xx[i] + alpha * dx[i]) * (ss[i] + alpha * ds[i]);
                for (int j = 0; j < nb; j++) {
                    int d = dims[j]; size_t off = (size_t)j * d2;
                    for (int a = 0; a < d * d; a++) { t1[a] = X[j][a] + alpha * dX[off + a]; t2[a] = S[j][a] + alpha * dS[off + a]; }
                    mup += trAB(d, t1, t2);
                }
                mup /= nu;
                sigma = pow(fmax(0, mup / R.mu), 3);
                if (sigma < 0.01) sigma = 0.01;
                if (sigma > 1) sigma = 1;
            } else {
                double old = R.pf / (tau * (1 + bn)) + R.df / (tau * (1 + cn)) + R.mu;
                double ref = old;
                for (int q = 0; q < MWIN; q++) if (q < nwin && mwin[q] > ref) ref = mwin[q];
                ref += 1e-10 * ref + 1e-16;
                int accepted = 0;
                int rej_cone = 0, rej_merit = 0;
                double last_merit = 0, last_min_tau = 0;
                for (int bt = 0; bt < 60; bt++, alpha *= 0.5) {
                    if (alpha < 1e-14) break;
                    int ok = 1;
                    for (int i = 0; i < n; i++) if (xx[i] + alpha * dx[i] <= 0 || ss[i] + alpha * ds[i] <= 0) { ok = 0; break; }
                    if (tau + alpha * dtau <= 0 || kap + alpha * dkap <= 0 || theta + alpha * dtheta <= 0) ok = 0;
                    for (int j = 0; j < nb && ok; j++) {
                        int d = dims[j]; size_t off = (size_t)j * d2;
                        for (int a = 0; a < d * d; a++) t1[a] = X[j][a] + alpha * dX[off + a];
                        { double ev; min_eig_sign(d, t1, &ev); if (ev <= 0) ok = 0; }
                        for (int a = 0; a < d * d; a++) t1[a] = S[j][a] + alpha * dS[off + a];
                        { double ev; min_eig_sign(d, t1, &ev); if (ev <= 0) ok = 0; }
                    }
                    if (!ok) { rej_cone++; continue; }
                    for (int i = 0; i < n; i++) { xx[i] += alpha * dx[i]; ss[i] += alpha * ds[i]; }
                    for (int k = 0; k < m; k++) y[k] += alpha * dy[k];
                    for (int j = 0; j < nb; j++) {
                        int d = dims[j]; size_t off = (size_t)j * d2;
                        for (int a = 0; a < d * d; a++) { X[j][a] += alpha * dX[off + a]; S[j][a] += alpha * dS[off + a]; }
                    }
                    tau += alpha * dtau; kap += alpha * dkap; theta += alpha * dtheta;
                    hsd_stat T = hsd_measure(m, n, nb, dims, d2, A, b, c, C, AB, bb, bc, BC, bz,
                                              xx, ss, (const double *const *)X, (const double *const *)S,
                                              y, tau, kap, theta, rp, rd, rB, nu);
                    double tmerit = T.pf / ((tau + alpha * dtau) * (1 + bn))
                                  + T.df / ((tau + alpha * dtau) * (1 + cn)) + T.mu;
                    if (isfinite(T.mu) && tmerit <= ref) { accepted = 1; break; }
                    rej_merit++;
                    last_merit = T.pf / ((tau + alpha * dtau) * (1 + bn))
                               + T.df / ((tau + alpha * dtau) * (1 + cn)) + T.mu;
                    last_min_tau = fmin(tau + alpha * dtau, fmin(kap + alpha * dkap, theta + alpha * dtheta));
                    for (int i = 0; i < n; i++) { xx[i] -= alpha * dx[i]; ss[i] -= alpha * ds[i]; }
                    for (int k = 0; k < m; k++) y[k] -= alpha * dy[k];
                    for (int j = 0; j < nb; j++) {
                        int d = dims[j]; size_t off = (size_t)j * d2;
                        for (int a = 0; a < d * d; a++) { X[j][a] -= alpha * dX[off + a]; S[j][a] -= alpha * dS[off + a]; }
                    }
                    tau -= alpha * dtau; kap -= alpha * dkap; theta -= alpha * dtheta;
                }
                if (getenv("GMB_DBG"))
                    fprintf(stderr, "[HSD] step it=%d alpha=%.4g sigma=%.4g dtau=%.4g dkap=%.4g dtheta=%.4g accepted=%d"
                                    " rej_cone=%d rej_merit=%d ref=%.4g last_merit=%.4g min_tau=%.4g dmax=%.4g\n",
                            it, alpha, sigma, dtau, dkap, dtheta, accepted,
                            rej_cone, rej_merit, ref, last_merit, last_min_tau,
                            fmax(fabs(dtau), fmax(fabs(dkap), fabs(dtheta))));
                if (accepted) { mwin[iwin] = old; iwin = (iwin + 1) % MWIN; if (nwin < MWIN) nwin++; }
                else { why = "merit line search exhausted every backtrack"; goto finish; }
            }
        }
    }
finish:
    if (getenv("GMB_DBG")) fprintf(stderr, "[HSD] finish best_viol=%.4g status=%d why=%s\n", best_viol, status, why);
    if (status != 0 && best_viol <= 1.0) {
        double *sp = snap;
        memcpy(xx, sp, (size_t)n * sizeof(double)); sp += n;
        memcpy(ss, sp, (size_t)n * sizeof(double)); sp += n;
        for (int j = 0; j < nb; j++) { int d = dims[j]; memcpy(X[j], sp + (size_t)j * d2, (size_t)d * d * sizeof(double)); }
        sp += bd2;
        for (int j = 0; j < nb; j++) { int d = dims[j]; memcpy(S[j], sp + (size_t)j * d2, (size_t)d * d * sizeof(double)); }
        sp += bd2;
        memcpy(y, sp, (size_t)m * sizeof(double)); sp += m;
        tau = sp[0]; kap = sp[1]; theta = sp[2];
        status = 0;
    }
    if (status == 0) {
        double inv = 1 / tau;
        for (int i = 0; i < n; i++) x[i] = xx[i] * inv;
        for (int k = 0; k < m; k++) y[k] *= inv;
        for (int j = 0; j < nb; j++) { int d = dims[j]; for (int a = 0; a < d * d; a++) { X[j][a] *= inv; S[j][a] *= inv; } }
    }
    free(xx); free(ss); free(bb); free(bc); free(BC); free(rp); free(rd); free(rB);
    free(W); free(Wi); free(Xi); free(WA); free(WC); free(WB); free(base);
    free(dx); free(ds); free(dX); free(dS); free(dy); free(K); free(rhs);
    free(t1); free(t2); free(t3); free(g); free(row); free(col); free(snap);
    return status;
fail:
    free(xx); free(ss); free(bb); free(bc); free(BC); free(rp); free(rd); free(rB);
    free(W); free(Wi); free(Xi); free(WA); free(WC); free(WB); free(base);
    free(dx); free(ds); free(dX); free(dS); free(dy); free(K); free(rhs);
    free(t1); free(t2); free(t3); free(g); free(row); free(col); free(snap);
    return 2;
}

/* Remove dependent equality rows only on the experimental HSD path.
 * Include b in the rank test, so inconsistent equalities stay distinct.
 * Rank tolerance selects a basis, never relaxes acceptance on the model. */
static int hsd_psd(int m, int n, const double *A, const double *b, const double *c,
        int nb, const int *dims, const double *const *C, const double *const *AB,
        int max_iter, double rtol_pri, double rtol_dual, double rtol_gap,
        double *x, double *const *X, double *y, double *const *S) {
    size_t width=(size_t)n+1;
    for(int j=0;j<nb;j++) width+=(size_t)dims[j]*dims[j];
    double *Q=(double*)calloc((size_t)(m>0?m:1)*width,sizeof(double));
    int *pick=(int*)malloc((size_t)(m>0?m:1)*sizeof(int));
    if(!Q||!pick){free(Q);free(pick);return 2;}
    for(int k=0;k<m;k++) {
        double *q=Q+(size_t)k*width;size_t pos=0;
        for(int i=0;i<n;i++)q[pos++]=A[(size_t)k*n+i];
        for(int j=0;j<nb;j++) for(int a=0;a<dims[j]*dims[j];a++)q[pos++]=AB[(size_t)k*nb+j][a];
        q[pos]=b[k];double norm=0;
        for(size_t a=0;a<width;a++)norm=hypot(norm,q[a]);
        if(!isfinite(norm)){free(Q);free(pick);return 1;}
        if(norm>0)for(size_t a=0;a<width;a++)q[a]/=norm;
        pick[k]=k;
    }
    int rank=0;
    double eps=64.0*DBL_EPSILON*fmax((double)width,(double)m);
    for(int k=0;k<m;k++) {
        int best=k;double norm=0;
        for(int j=k;j<m;j++) {
            double v=0;for(size_t a=0;a<width;a++)v=hypot(v,Q[(size_t)j*width+a]);
            if(v>norm){norm=v;best=j;}
        }
        if(norm<=eps)break;
        if(best!=k) {
            int t=pick[k];pick[k]=pick[best];pick[best]=t;
            for(size_t a=0;a<width;a++){double t1=Q[(size_t)k*width+a];Q[(size_t)k*width+a]=Q[(size_t)best*width+a];Q[(size_t)best*width+a]=t1;}
        }
        double *q=Q+(size_t)k*width;
        for(size_t a=0;a<width;a++)q[a]/=norm;
        for(int j=k+1;j<m;j++)for(int repeat=0;repeat<2;repeat++) {
            double *v=Q+(size_t)j*width,dot=0;
            for(size_t a=0;a<width;a++)dot+=q[a]*v[a];
            for(size_t a=0;a<width;a++)v[a]-=dot*q[a];
        }
        rank++;
    }
    free(Q);
    if(rank==m){free(pick);return hsd_psd_core(m,n,A,b,c,nb,dims,C,AB,max_iter,rtol_pri,rtol_dual,rtol_gap,x,X,y,S);}
    double *Ar=(double*)malloc((size_t)(rank>0?rank:1)*(size_t)(n>0?n:1)*sizeof(double));
    double *br=(double*)malloc((size_t)(rank>0?rank:1)*sizeof(double));
    double *yr=(double*)calloc((size_t)(rank>0?rank:1),sizeof(double));
    const double **ABr=(const double**)malloc((size_t)(rank>0?rank:1)*(size_t)(nb>0?nb:1)*sizeof(double*));
    if(!Ar||!br||!yr||!ABr){free(pick);free(Ar);free(br);free(yr);free(ABr);return 2;}
    for(int k=0;k<rank;k++) {
        memcpy(Ar+(size_t)k*n,A+(size_t)pick[k]*n,(size_t)n*sizeof(double));br[k]=b[pick[k]];
        for(int j=0;j<nb;j++)ABr[(size_t)k*nb+j]=AB[(size_t)pick[k]*nb+j];
    }
    int rc=hsd_psd_core(rank,n,Ar,br,c,nb,dims,C,ABr,max_iter,rtol_pri,rtol_dual,rtol_gap,x,X,yr,S);
    memset(y,0,(size_t)m*sizeof(double));for(int k=0;k<rank;k++)y[pick[k]]=yr[k];
    free(pick);free(Ar);free(br);free(yr);free(ABr);
    if(rc)return rc;
    double bn=0,cn=0,pri=0,dual=0,po=0,doo=0;
    for(int k=0;k<m;k++) {
        double v=-b[k];if(fabs(b[k])>bn)bn=fabs(b[k]);
        for(int i=0;i<n;i++)v+=A[(size_t)k*n+i]*x[i];
        for(int j=0;j<nb;j++)v+=trAB(dims[j],AB[(size_t)k*nb+j],X[j]);
        if(!isfinite(v))return 1;
        if(fabs(v)>pri)pri=fabs(v);
        doo+=b[k]*y[k];
    }
    for(int i=0;i<n;i++) {
        double v=c[i];po+=c[i]*x[i];if(fabs(c[i])>cn)cn=fabs(c[i]);
        for(int k=0;k<m;k++)v-=A[(size_t)k*n+i]*y[k];
        if(!isfinite(x[i])||!isfinite(v))return 1;
        if(-x[i]>pri)pri=-x[i];
        if(-v>dual)dual=-v;
    }
    for(int j=0;j<nb;j++) {
        int d=dims[j];po+=trAB(d,C[j],X[j]);
        for(int a=0;a<d*d;a++) {
            double v=S[j][a]-C[j][a];
            for(int k=0;k<m;k++)v+=AB[(size_t)k*nb+j][a]*y[k];
            if(!isfinite(v)||!isfinite(X[j][a]))return 1;
            if(fabs(v)>dual)dual=fabs(v);
        }
        double v=min_eig(d,X[j]);if(-v>pri)pri=-v;
        v=min_eig(d,S[j]);if(-v>dual)dual=-v;
    }
    pri/=1+bn;dual/=1+cn;
    double gap=fabs(po-doo)/(1+fabs(po)+fabs(doo));
    return isfinite(pri)&&isfinite(dual)&&isfinite(gap)&&pri<=rtol_pri&&dual<=rtol_dual&&gap<=rtol_gap?0:1;
}


#ifdef SDP_IPM_CORRECTED
/* Count the distinct entries of the orthant Schur block without forming
 * it. Return -1 if the structural budget is exceeded or allocation fails. */
static double sdp_schur_entries(const SdpSpData *S, int m, double budget) {
    if (budget < 0.0) return -1.0;
    int *seen = calloc((size_t)(m > 0 ? m : 1), sizeof(int));
    if (!seen) return -1.0;
    double entries = 0.0;
    for (int k = 0; k < m && entries <= budget; k++) {
        for (int p = S->rp[k]; p < S->rp[k + 1] && entries <= budget; p++) {
            int col = S->ri[p];
            for (int q = S->cp[col]; q < S->cp[col + 1]; q++) {
                int row = S->ci[q];
                if (seen[row] != k + 1) {
                    seen[row] = k + 1;
                    entries += 1.0;
                }
            }
        }
    }
    free(seen);
    return entries <= budget ? entries : -1.0;
}
#endif

/**
 * Primal-dual interior point method for conic problems (SDP/SOC/exp-power/LP/QP).
 *
 * @param m       [in]  Number of equality constraints.
 * @param n       [in]  Number of scalar variables.
 * @param A       [in]  Equality constraint matrix (m x n, row-major).
 * @param b       [in]  RHS for equalities (size m).
 * @param c       [in]  Linear objective coefficients (size n).
 * @param nb      [in]  Number of PSD blocks.
 * @param dims    [in]  Dimensions of PSD blocks (size nb).
 * @param Cbar    [in]  Cost matrices for PSD blocks (array of nb, each dim_j*dim_j row-major).
 * @param Abar    [in]  Constraint matrices for PSD blocks (array of m*nb, each dim_j*dim_j).
 * @param nsoc    [in]  Number of SOC blocks.
 * @param socdims [in]  Dimensions of SOC blocks (size nsoc).
 * @param Csoc    [in]  Cost vectors for SOC blocks (array of nsoc, each k_i).
 * @param Asoc    [in]  Constraint matrices for SOC blocks (array of m*nsoc, each k_i).
 * @param nep     [in]  Number of exp/power blocks.
 * @param ekind   [in]  Cone kinds for exp/power blocks (size nep).
 * @param ealpha  [in]  Power parameters for PPOW/RPOW blocks (size nep).
 * @param Cexp    [in]  Cost vectors for exp/power blocks (array of nep, each 3).
 * @param Aexp    [in]  Constraint matrices for exp/power blocks (array of m*nep, each 3).
 * @param max_iter [in] Maximum iterations.
 * @param tol      [in]  Absolute Newton tolerance (unused; rtol_* used instead).
 * @param rtol_pri [in]  Relative primal feasibility tolerance.
 * @param rtol_dual [in] Relative dual feasibility tolerance.
 * @param rtol_gap [in]  Relative duality gap tolerance.
 * @param near_rel [in]  Near-optimal factor (multiplies rtol_* for verdict).
 * @param x        [out] Primal scalar solution (size n). May be NULL.
 * @param Xbar     [out] Primal PSD solutions (array of nb, each dim_j*dim_j). May be NULL.
 * @param y        [out] Dual for equalities (size m). May be NULL.
 * @param Sbar     [out] Dual PSD solutions (array of nb, each dim_j*dim_j). May be NULL.
 * @param Zsoc     [out] Primal SOC solutions (array of nsoc, each k_i). May be NULL.
 * @param Ssoc     [out] Dual SOC solutions (array of nsoc, each k_i). May be NULL.
 * @param Zexp     [out] Primal exp/power solutions (array of nep, each 3). May be NULL.
 * @param Sexp     [out] Dual exp/power solutions (array of nep, each 3). May be NULL.
 * @param xwarm    [in]  Optional warm start x (size n). NaN entries -> default.
 * @param ywarm    [in]  Optional warm start y (size m). NaN entries -> default.
 * @param fb_ok    [out] Optional flag set to 1 if a near-optimal fallback candidate was saved.
 *
 * @return 0 = optimal, 1 = max-iter, 2 = memory, 3 = singular.
 *
 * @note Solves unified conic problem:
 *       min  c'x + sum_j <C_j, X_j> + sum_i <c_i, z_i>
 *       s.t. A x + sum_j <A_kj, X_j> + sum_i <a_ki, z_i> = b_k
 *            x >= 0,  X_j >= 0 (PSD),  z_i in SOC/exp/power.
 *
 *       Unified conic path: R_+, SOC and PSD blocks in the same IPM.
 *       - R_+ and PSD use Nesterov-Todd scaling + normal equations on m rows.
 *       - SOC uses arrow-matrix augmented KKT (NT scaling diverges at boundary).
 *       - Exp/power blocks have Hessian-NT rows in the same KKT (mu/sigma-free).
 *
 *       Mehrotra predictor-corrector with fraction-to-boundary step lengths.
 *       Objective cuts (PRIMAL_DPAR_LOWER_OBJ_CUT/UPPER_OBJ_CUT) supported.
 *       Wall-clock deadline from PRIMAL_DPAR_OPTIMIZER_MAX_TIME.
 *
 *       GMB_SDP_HSD environment variable enables experimental homogeneous
 *       self-dual embedding for PSD-only models.
 *
 *       Warm start: xwarm/ywarm (NaN entries = default). xwarm projected to
 *       interior; ywarm mapped via -s*ywarm.
 *
 *       Fallback candidate (fb_ok): saves a near-optimal point that passes
 *       the near-optimal factor but not the strict tolerances. Returned when
 *       cuts also fail.
 *
 * @example
 * // See sdp.h for parameter format
 *
 * The body is sdp_ipm_run; sdp_ipm (after it) runs it once as it always
 * ran, and a second time in the exp/power SECANT mode only when that first
 * run fails -- see the comment there.
 */
static int sdp_ipm_run(int secant, int m, int n, const SdpSpData *S, const double *b, const double *c,
            int nb, const int *dims,
            const double *const *Cbar,
            int nsoc, const int *socdims,
            const double *const *Csoc,
            int nep, const int *ekind, const double *ealpha,
            const double *const *Cexp,
            int max_iter, double tol, double rtol_pri, double rtol_dual, double rtol_gap,
            double near_rel,
            double *x, double *const *Xbar, double *y, double *const *Sbar,
            double *const *Zsoc, double *const *Ssoc,
            double *const *Zexp, double *const *Sexp, const double *xwarm,
            const double *ywarm, int *fb_ok
#ifdef SDP_IPM_CORRECTED
            , double *ecorr, ExpConeScaleCache *escale, int *sparse_trial
#endif
            )
{
    const int gmb_dbg = getenv("GMB_DBG") != NULL;   /* read once per call: the trace tests sit in the iteration */
    if (fb_ok) *fb_ok = 0;
    /* Opt-in homogeneous self-dual embedding, PSD+scalar only (see hsd_psd's
     * comment above): default off (unset), so this changes nothing unless
     * the caller explicitly asks for the second, unproven code path. */
    if (getenv("GMB_SDP_HSD") && nb > 0 && nsoc == 0 && nep == 0) {
        /* The HSD path reads the dense data it was written for: A as m x n and
         * every (row, block) matrix, zero blocks included.  Rebuilt here, for
         * this opt-in path only. */
        int dmx = 1; for (int j = 0; j < nb; j++) if (dims[j] > dmx) dmx = dims[j];
        double *Ad = (double *)calloc((size_t)(m > 0 ? m : 1) * (size_t)(n > 0 ? n : 1), sizeof(double));
        const double **Abd = (const double **)malloc((size_t)(m > 0 ? m : 1) * (size_t)nb * sizeof(double *));
        double *zero = (double *)calloc((size_t)dmx * dmx, sizeof(double));
        if (!Ad || !Abd || !zero) { free(Ad); free(Abd); free(zero); return 2; }
        for (int k = 0; k < m; k++)
            for (int p = S->rp[k]; p < S->rp[k + 1]; p++) Ad[(size_t)k * n + S->ri[p]] = S->rv[p];
        for (size_t q = 0; q < (size_t)m * (size_t)nb; q++) Abd[q] = zero;
        for (int j = 0; j < nb; j++) for (int q = S->bp[j]; q < S->bp[j + 1]; q++) Abd[(size_t)S->bi[q] * nb + j] = S->bv[q];
        g_eig_twosided = 1;   /* pin the HSD to its calibrated eigensolver */
        int rc = hsd_psd(m, n, Ad, b, c, nb, dims, Cbar, (const double *const *)Abd,
                         max_iter, rtol_pri, rtol_dual, rtol_gap, x, Xbar, y, Sbar);
        g_eig_twosided = 0;
        free(Ad); free(Abd); free(zero);
        return rc;
    }
    if (m < 0 || n < 0 || nb < 0 || nsoc < 0 || nep < 0) return 1;
    int dmax = 1; for (int j = 0; j < nb; j++) if (dims[j] > dmax) dmax = dims[j];
    int kmax = 1; for (int i = 0; i < nsoc; i++) if (socdims[i] > kmax) kmax = socdims[i];
    size_t dmax2 = (size_t)dmax * dmax;
    size_t tsz = dmax2 > (size_t)kmax ? dmax2 : (size_t)kmax;
    int K = 0; for (int i = 0; i < nsoc; i++) K += socdims[i];
    int Ke = 3 * nep;
    int *soff = (int *)malloc((size_t)(nsoc > 0 ? nsoc + 1 : 1) * sizeof(int));
    if (!soff) return 2;
    soff[0] = 0; for (int i = 0; i < nsoc; i++) soff[i + 1] = soff[i] + socdims[i];

    size_t nbd2 = (size_t)(nb > 0 ? nb : 1) * dmax2;
    double *Ws = (double *)malloc(nbd2 * sizeof(double));
    double *Wi = (double *)malloc(nbd2 * sizeof(double));
    double *Xi = (double *)malloc(nbd2 * sizeof(double));
    double *symX = (double *)malloc(nbd2 * sizeof(double));
    double *symS = (double *)malloc(nbd2 * sizeof(double));
    double *t1 = (double *)malloc(tsz * sizeof(double));
    double *t2 = (double *)malloc(tsz * sizeof(double));
    double *t3 = (double *)malloc(tsz * sizeof(double));
    /* Mt[k,j] = W_j Abar_kj W_j, kept only for the (row, block) pairs that touch:
     * Mto[q] is the offset of the q-th entry of the block lists (S->bp, S->bi). */
    size_t mtsz = 0;
    for (int j = 0; j < nb; j++) mtsz += (size_t)(S->bp[j + 1] - S->bp[j]) * dims[j] * dims[j];
    double *Mt = (double *)malloc((mtsz > 0 ? mtsz : 1) * sizeof(double));
    size_t *Mto = (size_t *)malloc((size_t)(S->bp[nb] > 0 ? S->bp[nb] : 1) * sizeof(size_t));
    if (Mto) { size_t off = 0;
        for (int j = 0; j < nb; j++) for (int q = S->bp[j]; q < S->bp[j + 1]; q++) {
            Mto[q] = off; off += (size_t)dims[j] * dims[j]; } }
#define MTQ(q) (Mt + Mto[(q)])   /* Mt of the q-th entry of the PSD block lists */
    SdpPsdTerm *psd_terms = NULL;
    size_t *term_offsets = NULL;
    /* For small pure SDPs with two sparse coefficient blocks, reuse
     * the original nonzero order in both the products and Schur traces. */
    if (n == 0 && nsoc == 0 && nep == 0 && nb == 2 && m <= 64 && dmax <= 16 && mtsz) {
        psd_terms = malloc(mtsz * sizeof(*psd_terms));
        term_offsets = malloc(((size_t)S->bp[nb]+1) * sizeof(*term_offsets));
        if (psd_terms && term_offsets) {
            size_t pos = 0;
            int symmetric = 1;
            for (int b = 0; b < nb; b++) {
                int d = dims[b];
                for (int q = S->bp[b]; q < S->bp[b+1]; q++) {
                    const double *a = S->bv[q];
                    term_offsets[q] = pos;
                    for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) {
                        if (!isfinite(a[i*d+j]) || a[i*d+j] != a[j*d+i]) symmetric = 0;
                        if (a[i*d+j] != 0.0)
                            psd_terms[pos++] = (SdpPsdTerm){i,j,i*d+j,a[i*d+j]};
                    }
                }
            }
            term_offsets[S->bp[nb]] = pos;
            if (!symmetric || pos*2 > mtsz) { free(psd_terms); psd_terms = NULL; }
        } else { free(psd_terms); psd_terms = NULL; }
    }
#define PSD_TRACE(d,x,q) (psd_terms ? \
    psd_trace_coefficient((x), psd_terms+term_offsets[(q)], term_offsets[(q)+1]-term_offsets[(q)]) \
    : trAB((d),(x),S->bv[(q)]))
    double *xs = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    double *ss = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    double *zsoc = (double *)malloc((size_t)(K > 0 ? K : 1) * sizeof(double));
    double *ssoc = (double *)malloc((size_t)(K > 0 ? K : 1) * sizeof(double));
    double *Dzsoc = (double *)malloc((size_t)(K > 0 ? K : 1) * sizeof(double));
    double *Dssoc = (double *)malloc((size_t)(K > 0 ? K : 1) * sizeof(double));
    /* SOC arrow scratch: A(z), A(s) are kmax^2 (soc_arrow), the rest kmax. */
    double *Az = (double *)malloc((size_t)kmax * (size_t)kmax * sizeof(double));
    double *As = (double *)malloc((size_t)kmax * (size_t)kmax * sizeof(double));
    double *rds = (double *)malloc((size_t)kmax * sizeof(double));
    double *rcs = (double *)malloc((size_t)kmax * sizeof(double));
    double *soc_e = (double *)malloc((size_t)kmax * sizeof(double));
    double *ez = (double *)malloc((size_t)(Ke > 0 ? Ke : 1) * sizeof(double));
    double *es = (double *)malloc((size_t)(Ke > 0 ? Ke : 1) * sizeof(double));
    double *Dez = (double *)malloc((size_t)(Ke > 0 ? Ke : 1) * sizeof(double));
    double *Des = (double *)malloc((size_t)(Ke > 0 ? Ke : 1) * sizeof(double));
    double *rp = (double *)malloc((size_t)(m > 0 ? m : 1) * sizeof(double));
    double *rdx = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    double *dy = (double *)malloc((size_t)(m > 0 ? m : 1) * sizeof(double));
    double *dx = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    double *ds = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    double *Dx = (double *)malloc(nbd2 * sizeof(double));
    double *Ds = (double *)malloc(nbd2 * sizeof(double));
    double *snap = (double *)malloc(
                     ipm_state_size(n, m, nb, dims, nsoc, socdims, Ke) * sizeof(double));
    /* Fallback candidate (separate path, T171/risk_parity): saved when the
     * absolute merit never accepts the point but the RELATIVE triple stays
     * within the near-optimal factor. It is not have_best: the native verdict
     * stays "not solved" and the cuts remain the first choice. */
    double *fb_snap = (double *)malloc(
                     ipm_state_size(n, m, nb, dims, nsoc, socdims, Ke) * sizeof(double));
    double *trial = (nep > 0 || nb > 0) ? (double *)malloc(
                     ipm_state_size(n, m, nb, dims, nsoc, socdims, Ke) * sizeof(double)) : NULL;
    int have_best = 0, stall = 0, lost = 0, frozen = 0, fb_saved = 0;
    int rescue_used = 0, rescue_iters = 0;   /* centring rescue on a freeze */
    double crawl_reference = HUGE_VAL; int crawl_elapsed = 0;
    double prev_feas = HUGE_VAL; int use_rescue = 0;
    double gap_best = 0.0, viol_best = 0.0, merit_prev = 0.0, viol_prev = 0.0;
    /* The fallback candidate keeps the BEST point the gate has seen, not the one
     * the trajectory happened to sit on at the demotion event: measured on the
     * pure-SDP d=16, the crawl demoted at it=41 with viol=811 while it=10 had
     * viol=1.56, and the candidate is what the dispatcher publishes when the
     * cuts answer nothing -- its quality is the delivered answer's.  Strictly
     * an improvement: a candidate is armed only when its viol is at least as
     * good as the one a demotion would have saved, and `have_best` still wins
     * whenever the run accepts a point. */
    double fb_viol_best = HUGE_VAL;
    double mwin[MWIN]; int nwin = 0, iwin = 0;
    int ok = Ws && Wi && Xi && t1 && t2 && t3 && Mt && Mto && xs && ss && zsoc && ssoc && Dzsoc && Dssoc &&
             Az && As && rds && rcs && soc_e &&
             ez && es && Dez && Des && rp && rdx && dy && dx && ds && Dx && Ds && fb_snap &&
             snap && ((nep == 0 && nb == 0) || trial);
    int status = 1;
    LuFact *pc_factor = NULL;
    double *pc_matrix = NULL;
    int pc_size = 0;
    int aug_guard = 0;   /* R_+ block switched to augmented form, see redo_dir */
    /* sparse KKT (see SDP_SPARSE_WORK): one pattern per form of the R_+ block
     * (eliminated / augmented), the structure lists, the predictor's factor */
    SdpSpKkt spk[2]; memset(spk, 0, sizeof spk);
    SpluFact *sp_pc = NULL; double *sp_pcx = NULL; int sp_pcaug = -1, sp_pc_refactored = 0;
    int lu_ref_off = getenv("GMB_NO_LU_REFACTOR") != NULL; long lu_nrefac = 0, lu_nrefused = 0;
    int lu_refine_all = getenv("GMB_LU_REFINE_ALL") != NULL;   /* polish rounds even after a verified refactor */
    SpluFact *sp_old = NULL; int sp_old_aug = -1;   /* the previous iteration's factor, kept to be refactored */
    double sp_work = getenv("GMB_SDP_DENSE") ? HUGE_VAL : (getenv("GMB_SDP_SPARSE") ? 0.0 : SDP_SPARSE_WORK);
#ifdef SDP_IPM_CORRECTED
    /* Bound structural density in both forms of the orthant block.  There is
     * deliberately no size floor: the density test below is the criterion, and
     * the floor that used to stand here (`order >= 128`) sent a mixed model at
     * order 112 to the dense route where the sparse one is 2.8x faster
     * (bench/pexp_bench.c, 20x4: 0.98 ms sparse against 2.75 ms dense). */
    double order = (double)m + K + Ke;
    if (sparse_trial && sp_work == SDP_SPARSE_WORK &&
        nb == 0 && nep > 0) {
        double entries = 0.0, augmented_entries = n + 2.0 * S->cp[n];
        for (int i = 0; i < nsoc; i++) {
            double width = socdims[i];
            entries += width * (width + 2.0 * (S->sp[i + 1] - S->sp[i]));
        }
        for (int i = 0; i < nep; i++)
            entries += 9.0 + 6.0 * (S->ep[i + 1] - S->ep[i]);
        /* Small systems take the sparse form up to a density of 0.3: measured on
         * 3 to 15 exponential blocks, with and without a quadratic cone, it is
         * never slower than the dense one and up to twice as fast at 10 blocks
         * (attempts.md F228).  Above order 128 the bound stays at 0.1. */
        double dens = order + n <= 128.0 ? 0.3 : 0.1;
        if (augmented_entries + entries <= dens * (order + n) * (order + n)) {
            /* The secant KKT keeps the orthant variables explicitly. A
             * dense hypothetical Schur block cannot veto that sparse form. */
            double schur_entries = secant ? 0.0 :
                sdp_schur_entries(S, m, 0.1 * order * order - entries);
            if (schur_entries >= 0.0) {
                *sparse_trial = 1;
                sp_work = 0.0;
                /* Retain scalar variables when their diagonal and links
                 * are sparser than the Schur block they would create. */
                aug_guard = augmented_entries < schur_entries;
            }
        }
    }
#endif
    if (!ok) { status = 2; goto done; }

    /* Starting point: strictly inside every cone at once, because the barrier
     * terms are only defined there.  Ones on the diagonal for the PSD blocks and
     * the axis vertex (1,0,..,0) for SOC are the cheapest such points; the
     * exp/power blocks are the pair z and s = -grad f(z), which makes each
     * block's starting complementarity <z,s> equal to the barrier's degree
     * (nu = 3 for every exp/power block) instead of some number that
     * would then set mu -- and mu is what every tolerance on the path is
     * relative to. */
    for (int i = 0; i < n; i++) { xs[i] = 1.0; ss[i] = 1.0; }
    /* warm start: a user-supplied primal point overwrites the scalar columns
     * (NaN = not set; 0 would leave the point outside the nonnegative cone,
     * so only > 0 is accepted). The IPM is infeasible-start, so the point
     * need not be feasible -- it only has to stay inside the cones. */
    if (xwarm)
        for (int i = 0; i < n; i++)
            if (isfinite(xwarm[i]) && xwarm[i] > 0.0) xs[i] = xwarm[i];
    for (int j = 0; j < nb; j++) { int d = dims[j];
        for (int a = 0; a < d * d; a++) { Xbar[j][a] = 0.0; Sbar[j][a] = 0.0; }
        for (int a = 0; a < d; a++) { Xbar[j][a * d + a] = 1.0; Sbar[j][a * d + a] = 1.0; } }
    for (int i = 0; i < nsoc; i++) { int k = socdims[i];
        for (int a = 0; a < k; a++) { Zsoc[i][a] = 0.0; Ssoc[i][a] = 0.0; }
        Zsoc[i][0] = 1.0; Ssoc[i][0] = 1.0; }
    for (int i = 0; i < nep; i++) {
        double *zi = ez + 3 * i, *si = es + 3 * i, g[3];
        /* PEXP: the central point of the nu = 3 barrier (Clarabel's, in (t,u,v)) */
        if (ekind[i] == EXPCONE_PEXP) { zi[0] = 1.258967884768947; zi[1] = 0.556409619469370; zi[2] = -1.051383945322714; }
        else { zi[0] = 1.0; zi[1] = 1.0; zi[2] = 0.0; }
        expcone_grad(ekind[i], ealpha[i], zi, g);
        for (int a = 0; a < 3; a++) si[a] = -g[a];
    }
    for (int k = 0; k < m; k++) y[k] = 0.0;
    /* dual warm start: like the primal one, a user-supplied point (NaN =
     * not set). The IPM is infeasible-start, so it need not be feasible. */
    if (ywarm)
        for (int k = 0; k < m; k++)
            if (isfinite(ywarm[k])) y[k] = ywarm[k];

    ipmc C;
    C.n = n; C.m = m; C.nb = nb; C.nsoc = nsoc; C.nep = nep; C.Ke = Ke;
    C.S = S; C.b = b; C.c = c; C.dims = dims; C.socdims = socdims;
    C.Cbar = Cbar; C.Csoc = Csoc; C.Cexp = Cexp;
    C.ekind = ekind; C.ealpha = ealpha;
    C.xs = xs; C.ss = ss; C.y = y; C.rp = rp; C.rdx = rdx; C.scr = t1;
    C.Xbar = Xbar; C.Sbar = Sbar; C.Zsoc = Zsoc; C.Ssoc = Ssoc; C.ez = ez; C.es = es;
    int ntot = n; for (int j = 0; j < nb; j++) ntot += dims[j]; ntot += nsoc; ntot += Ke;
    C.ntot = ntot;
    C.bn = 0.0; C.cn = 0.0;
    for (int k = 0; k < m; k++) { double a = fabs(b[k]); if (a > C.bn) C.bn = a; }
    for (int i = 0; i < n; i++) { double a = fabs(c[i]); if (a > C.cn) C.cn = a; }

    ipmdir D;
    int repaired_psd_step = 0;
    D.dx = dx; D.ds = ds; D.Dx = Dx; D.Ds = Ds; D.Dzsoc = Dzsoc; D.Dssoc = Dssoc;
    D.Dez = Dez; D.Des = Des; D.dy = dy; D.soff = soff; D.dmax2 = dmax2;

    for (int it = 0; it < max_iter; it++) {
#ifdef SDP_IPM_CORRECTED
        for (int i = 0; i < nep; i++) escale[i].valid = 0;
#endif
        dmat_lu_free(pc_factor); pc_factor = NULL;
        free(pc_matrix); pc_matrix = NULL;
        splu_free(sp_old); sp_old = sp_pc; sp_old_aug = sp_pcaug; sp_pc = NULL;
        free(sp_pcx); sp_pcx = NULL; sp_pcaug = -1; sp_pc_refactored = 0;
        if (primal_cb_iter_on) primal_cb_iter(34);
        ipmres R = ipm_resid(&C);
        double mu = R.mu;
        if (!isfinite(mu)) { status = 1; break; }
        double pfeas = R.pfeas, dfeas = R.dfeas;
        { double feasc = pfeas + dfeas;
          use_rescue = (it > 0 && feasc > 1.05 * prev_feas);
          prev_feas = feasc; }
        ipmqual Q = ipm_quality(&C, &R);
        /* For a repaired pure PSD step or a corrected exponential solve,
         * stop once the original equations and both cones pass. Half the
         * gap tolerance leaves room for different gap normalizations. */
        int stop_with_margin = repaired_psd_step && n == 0;
        double gap_margin = 0.5;
#ifdef SDP_IPM_CORRECTED
        stop_with_margin |= nb == 0 && nep > 0;
        /* Pure exponential models without an orthant can reach feasibility
         * well before the objective settles, as in the entropy oracle T298. */
        if (nb == 0 && nsoc == 0 && n == 0 && nep > 0) gap_margin = 0.1;
#endif
        if (stop_with_margin &&
            pfeas <= rtol_pri && dfeas <= rtol_dual &&
            Q.gap <= gap_margin * rtol_gap) {
            double primal_slack, dual_slack;
            ipm_cone_slacks(&C, &primal_slack, &dual_slack);
            if (primal_slack >= 0.0 && dual_slack >= 0.0) {
                ipm_state(snap, 1, IPM_STATE_PASS);
                have_best = 1;
                break;
            }
        }
        double viol = Q.pri / rtol_pri;
        if (Q.dual / rtol_dual > viol) viol = Q.dual / rtol_dual;
        if (Q.gap  / rtol_gap  > viol) viol = Q.gap  / rtol_gap;
        /* Best-iterate fallback selector (see fb_viol_best): the candidate is
         * the best point seen so far, armed the first time a point is inside
         * the near factor.  A later demotion cannot downgrade it (fb_saved is
         * already set, so the demotion saves are skipped). */
        if (!have_best && viol <= near_rel && viol < fb_viol_best) {
            fb_viol_best = viol;
            fb_saved = 1;
            ipm_state(fb_snap, 1, IPM_STATE_PASS);
        }
        /* A collapsed step repeats the same merit forever: measured on T47, the
         * dual ratio test returns ad = 0 once s sits exactly on the boundary of
         * K*, and the loop then spends its whole budget recomputing the same
         * iterate.  Stop on that, accepted point or not. */
        double merit = pfeas + dfeas + mu;
        /* A "stalled" step must be judged on TWO scales: the absolute merit can
         * sit at the representation floor of pfeas (risk_parity:
         * pfeas=6.9e-6 with |b|~1e4) while the RELATIVE triple -- which is what
         * the gate judges -- keeps decreasing. Freezing on only one of them
         * stops the path before the point the fallback wants. */
        if (it > 0 && !(merit < 0.9995 * merit_prev) && !(viol < 0.9995 * viol_prev)) {
            if (++frozen >= 6) {
                if (gmb_dbg) fprintf(stderr,
                    "  [frozen] merit stalled at it=%d merit=%.3g\n", it, merit);
                /* Rescue before giving up: a freeze on a degenerate face is a
                 * centring failure (d=19 sticks at mu=0.32 with the fixed floor
                 * 0.3). Raise the centring target for a short burst and retry a
                 * few times; only a model that also fails that way falls through
                 * to the fallback. T88 converges without ever freezing, so it
                 * never sees this. */
                if (rescue_used < 3) {
                    rescue_used++;
                    rescue_iters = 15;
                    frozen = 0;
                    if (gmb_dbg) fprintf(stderr,
                        "  [rescue] centring raise #%d at it=%d\n", rescue_used, it);
                    goto rescue_continue;
                }
                /* Fallback candidate: the frozen point, when the RELATIVE triple
                 * is within the near-optimal factor. The native verdict stays
                 * "not solved": the cuts remain the first choice, and this
                 * point only leaves when they also fail to answer (risk_parity:
                 * pfeas=6.9e-6 absolute, floor of |b|~1e4, but rel_pri=6.9e-10,
                 * rel_gap=1.37e-7). */
                if (!have_best && !fb_saved && viol <= near_rel) {
                    fb_saved = 1;
                    ipm_state(fb_snap, 1, IPM_STATE_PASS);
                }
                goto refine;
            }
        } else frozen = 0;
    rescue_continue:;
        /* A slow crawl is neither a freeze nor progress. The pure-SDP d=18
         * spends ~150 iterations lowering rel_pri from 3e-8 to 1.9e-8 (0.05% per
         * iteration, enough to keep resetting `frozen`) on a face where the
         * relative triple already sits inside the effective tolerance. Stop the
         * run when the relative violation has not improved by 1% over a window
         * of CWIN iterations, offering the point to the gate like the freeze. */
        if (sdp_progress_stalled(viol, &crawl_reference, &crawl_elapsed, CWIN) && viol <= near_rel) {
            if (gmb_dbg) fprintf(stderr,
                "  [crawl] no 1%% gain over %d iters at it=%d viol=%.3g\n", CWIN, it, viol);
            if (!have_best && !fb_saved) {
                fb_saved = 1;
                ipm_state(fb_snap, 1, IPM_STATE_PASS);
            }
            goto refine;
        }
        merit_prev = merit; viol_prev = viol;
        if (gmb_dbg) fprintf(stderr,
            "it=%d pfeas=%.3g dfeas=%.3g mu=%.3g | rel_pri=%.3g rel_dual=%.3g rel_gap=%.3g\n",
            it, pfeas, dfeas, mu, Q.pri, Q.dual, Q.gap);
        if (pfeas < tol && dfeas < tol && mu < tol) {
            /* A central-path iterate sits at O(sqrt(mu)) from the optimum when
             * the optimum is on the cone boundary, so the acceptance tolerance
             * alone leaves ~1e-4 of primal error.  Keep reducing mu while it
             * pays, and remember the point with the smallest violation of the
             * triple the route gate will judge it on.  This is the whole
             * stopping rule now: the bar/SOC route used to break here on the
             * absolute mu floor instead, and since that floor is 1e-7 while the
             * declared gap tolerance is 1e-8 RELATIVE, it handed back points at
             * rel_gap 2.1e-8 .. 1.53e-7 (measured on sdo1/sdo2/sdo_lmi/
             * dual_sdo_l1/maxcut_sdp/nearestcorrelation/sparsecholesky).
             * Ranking by gap instead -- which is what this did -- throws points
             * away: on market_impact the polish reached it=27 at
             * rel_pri=1.03e-9, rel_dual=5.3e-15, rel_gap=3.67e-9, all three
             * inside the declared 1e-8, and delivered it=25 at rel_pri=1.82e-8
             * because its gap was 3.33e-9 against 3.59e-9.  One criterion, in
             * the selector and in the gate. */
            int better = !have_best || viol < 0.99 * viol_best ||
                         (viol <= 1.01 * viol_best && Q.gap < 0.5 * gap_best);
            if (better) {
                have_best = 1; gap_best = Q.gap; viol_best = viol; stall = 0;
                ipm_state(snap, 1, IPM_STATE_PASS);
            } else if (++stall >= 4) { status = 0; break; }
            if (mu < tol * tol) { status = 0; break; }   /* floor of double */
            lost = 0;
        }
        /* Once a point is acceptable the polish only pays while it stays in
         * tolerance: a mu-target step whose affine part dominates cannot
         * restore the residual it just lost, so hold mu fixed (pure centering,
         * sigma = 1) and let Newton bring the iterate back on the mu-central
         * path.  Abort if that does not work after a few tries. */
        int polish_center = 0;
        if (nep > 0 && have_best && !(pfeas < tol && dfeas < tol)) {
            polish_center = 1;
            if (++lost >= 8) { status = 0; break; }
        }

        double sigma = 0.0;
        /* Two passes of the same system = Mehrotra.  Pass 0 is the AFFINE
         * predictor: sigma = 0, so the right side carries the residuals and
         * nothing else, and its only product is the centreing factor -- the
         * ratio (predicted complementary product)/(current mu), cubed because
         * that product is quadratic in the step.  Pass 1 re-solves with
         * sigma*mu on the right.  Nothing is applied between the passes, so the
         * corrector can reuse the predictor's LU. Compare the assembled,
         * equilibrated matrix exactly before reusing it: a different scaling
         * branch must still get its own factorization. Retain assembly and
         * refinement unchanged, including their floating-point order. */
        int maxd = 0; for (int j = 0; j < nb; j++) if (dims[j] > maxd) maxd = dims[j];
        /* Per-block scaling (Ws, Wi, Xi, Mt): W = X#S is a function of the
         * iterate (Xbar, Sbar) alone, not of sigma -- the two Mehrotra passes
         * share the same primal-dual point, so computing it once saves a whole
         * second set of Jacobi eigen-solves (six per block) per iteration. */
        for (int j = 0; j < nb; j++) { int d = dims[j];
            /* Keep all functions of X consecutive so they share its spectrum. */
            sym_fun(d, Xbar[j], 0, t1);
            sym_fun(d, Xbar[j], 2, Xi + (size_t)j * dmax2);
            sym_fun(d, Xbar[j], 1, symX + (size_t)j * dmax2);
            mmul(d, t1, Sbar[j], t2); mmul(d, t2, t1, t3);
            sym_fun(d, t3, 1, t2); mmul(d, t1, t2, t3); mmul(d, t3, t1, Ws + j * dmax2);
            sym_fun(d, Ws + j * dmax2, 2, Wi + j * dmax2); }
        for (int j = 0; j < nb; j++) {
            int d = dims[j];
            const double *Wj = Ws + j*dmax2;
            for (int q = S->bp[j]; q < S->bp[j + 1]; q++) {
                if (psd_terms) psd_mul_coefficient(d, Wj, psd_terms+term_offsets[q],
                                                   term_offsets[q+1]-term_offsets[q], t1);
                else mmul(d, Wj, S->bv[q], t1);
                mmul(d, t1, Wj, MTQ(q));
            }
        }
        for (int pass = 0; pass < 2; pass++) {
            int aug_dx = 0;   /* dx already solved in the augmented system */
            /* ---- augmented KKT: [ Kpp  Esoc' ; Esoc  Theta_soc ] ----
             * R_+ and PSD enter via their normal-equations Schur complement Kpp;
             * each SOC block keeps its cone equation A(s)dz + A(z)ds = rc in the
             * arrow-matrix form used by socp.c (robust at the cone boundary). */
redo_dir:
            {
                /* SECANT mode: R_+ block in AUGMENTED form (exp/power, no PSD):
                 * dx stays an unknown, with row  -(s/x) dx + A' dy = -g,
                 * instead of being eliminated into A diag(x/s) A'.  Measured on
                 * logistic_large (137 scalars: 96 halves of split free
                 * variables plus v_i, W, all interior at the optimum): every
                 * x/s grows to 3e5..6.7e11, the normal-equations block swamps
                 * the multiplier rows, and dx = (x/s)(A'dy + g) re-amplifies
                 * dy's rounding by the same 1e11 -- the direction then broke
                 * the very rows it linearises, |rp + A d| up to 15x |rp|
                 * (it=23: 3.7e-8 -> 4.7e-7), and pfeas climbed at ap = 1.  In
                 * the augmented form the large x/s is a TINY diagonal, and the
                 * error of a split pair falls along dx+ + dx-, which A
                 * annihilates (|rp + A d| back to 1e-12 on every iteration).
                 * Not the default: alone it loses logistic (mosek_comparison),
                 * which the elimination solves.  Also switched on, for the
                 * rest of the solve, by the direction check after Des below. */
                int augx = n > 0 && ((secant && nep > 0 && nb == 0) || aug_guard);
                int bx = m + K + Ke;
                int Nsys = bx + (augx ? n : 0);
                /* Sparse form of this same system (SDP_SPARSE_WORK): the entries
                 * below are the dense route's, emitted one by one into a fixed
                 * pattern; see the comment at SdpSpKkt. */
                double dwork = (double)Nsys * Nsys * Nsys;   /* dense work per assembly + LU */
                { double cols = augx ? 0.0 : (double)n;
                  for (int j = 0; j < nb; j++) cols += (double)dims[j] * dims[j];
                  dwork += (double)m * m * cols; }
                if (Nsys > 0 && dwork >= sp_work) {
                    SdpSpKkt *P = &spk[augx];
                    int rhs_only = 0;
#ifdef SDP_IPM_CORRECTED
                    /* Same iterate and orthant form. Cached exp rows depend
                     * on sigma only through the RHS. A missing cache or a
                     * direction retry with another form rebuilds the matrix. */
                    if (pass == 0 && nb == 0 && !P->scale)
                        P->scale = malloc(3 * (size_t)Nsys * sizeof(double));
                    rhs_only = pass == 1 && nb == 0 && P->scale && sp_pc && sp_pcaug == augx;
                    for (int i = 0; rhs_only && i < nep; i++)
                        rhs_only = escale[i].valid;
#endif
                    double *offset = P->scale ? P->scale + 2 * (size_t)Nsys : NULL;
                    if (P->built && !rhs_only) for (int p = 0; p < P->nnz; p++) P->Ax[p] = 0.0;
                    int sp_nt = 0, sp_bad = 0;
#define SPE(R, C, V) do { if (rhs_only) break; double v_ = (V);              \
                          if (!P->built) { if (sdp_sp_push(P, (R), (C), v_)) sp_bad = 1; } \
                          else if (sp_nt < P->ntrip) { if (P->map[sp_nt] >= 0) P->Ax[P->map[sp_nt]] += v_; }         \
                          else sp_bad = 1;                                                \
                          sp_nt++; } while (0)
                    double *Srhs = (double *)calloc((size_t)Nsys, sizeof(double));
                    double *gblk = (double *)malloc(nbd2 * sizeof(double));
                    double *rr = (double *)malloc((size_t)Nsys * sizeof(double));
                    double *cc = (double *)malloc((size_t)Nsys * sizeof(double));
                    if (!Srhs || !gblk || !rr || !cc) {
                        free(Srhs); free(gblk); free(rr); free(cc); status = 2; goto done; }
                    /* augmented R_+ rows (SECANT mode / aug_guard) */
                    if (augx) for (int i = 0; i < n; i++) {
                        int r = bx + i;
                        for (int p = S->cp[i]; p < S->cp[i + 1]; p++) {
                            SPE(r, S->ci[p], S->cv[p]);
                            SPE(S->ci[p], r, S->cv[p]);
                        }
                        SPE(r, r, -ss[i] / xs[i]);
                        Srhs[r] = -((-ss[i] + sigma * mu / xs[i]) + rdx[i]);
                    }
                    /* multiplier rows: right side, then A diag(x/s) A' by column
                     * and the PSD Schur terms by block (same per-entry order as
                     * the dense loops: columns ascending, then blocks ascending) */
                    for (int k = 0; k < m; k++) {
                        double rk = -rp[k];
                        if (!augx) for (int p = S->rp[k]; p < S->rp[k + 1]; p++) { int i = S->ri[p];
                            double th = xs[i] / ss[i];
                            double g = (-ss[i] + sigma * mu / xs[i]) + rdx[i]; rk -= S->rv[p] * th * g; }
                        Srhs[k] = rk;
                    }
                    for (int j = 0; j < nb; j++) { int d = dims[j]; double *g = gblk + (size_t)j * dmax2;
                        for (int a = 0; a < d * d; a++) g[a] = -Cbar[j][a] + sigma * mu * Xi[j * dmax2 + a];
                        for (int q = S->bp[j]; q < S->bp[j + 1]; q++) { int kk2 = S->bi[q];
                            double yk = y[kk2]; const double *Akj = S->bv[q];
                            for (int a = 0; a < d * d; a++) g[a] += yk * Akj[a]; } }
                    /* blocks ascending for every row, as the dense loop subtracts them */
                    for (int j = 0; j < nb; j++)
                        for (int q = S->bp[j]; q < S->bp[j + 1]; q++) { int k = S->bi[q];
                            Srhs[k] -= trAB(dims[j], MTQ(q), gblk + (size_t)j * dmax2); }
                    if (!augx && !rhs_only) for (int i = 0; i < n; i++) {
                        double th = xs[i] / ss[i];
                        for (int p = S->cp[i]; p < S->cp[i + 1]; p++)
                            for (int q = S->cp[i]; q < S->cp[i + 1]; q++)
                                SPE(S->ci[p], S->ci[q], S->cv[p] * th * S->cv[q]);
                    }
                    for (int j = 0; j < nb; j++)
                        for (int p = S->bp[j]; p < S->bp[j + 1]; p++) { int k = S->bi[p];
                            for (int q = S->bp[j]; q < S->bp[j + 1]; q++) { int l = S->bi[q];
                                SPE(k, l, PSD_TRACE(dims[j], MTQ(p), q)); } }
                    /* SOC blocks: arrow-matrix cone equation */
                    for (int i = 0; i < nsoc; i++) { int kk = socdims[i];
                        const double *zi = Zsoc[i], *si = Ssoc[i];
                        soc_arrow(zi, kk, Az);
                        if (!rhs_only) {
                            soc_arrow(si, kk, As);
                            for (int a = 0; a < kk; a++) rds[a] = -Csoc[i][a] + si[a];
                            for (int q = S->sp[i]; q < S->sp[i + 1]; q++) { int k = S->si[q];
                                const double *ak = S->sv[q]; double yk = y[k];
                                for (int a = 0; a < kk; a++) rds[a] += yk * ak[a]; }
                        }
                        for (int a = 0; a < kk; a++) soc_e[a] = (a == 0) ? 1.0 : 0.0;
                        soc_arrow_mul(Az, si, kk, rcs);
                        for (int a = 0; a < kk; a++) rcs[a] = -rcs[a] + sigma * mu * soc_e[a];
                        int bi = m + soff[i];
                        for (int a = 0; a < kk; a++) {
                            for (int b = 0; b < kk; b++) SPE(bi + a, bi + b, As[a * kk + b]);
                            for (int q = S->sp[i]; !rhs_only && q < S->sp[i + 1]; q++) { int k = S->si[q];
                                const double *ak = S->sv[q];
                                double t = 0; for (int b = 0; b < kk; b++) t += Az[a * kk + b] * ak[b];
                                SPE(bi + a, k, -t); }
                            double t = 0.0;
                            if (rhs_only) t = offset[bi + a];
                            else {
                                for (int b = 0; b < kk; b++) t += Az[a * kk + b] * rds[b];
                                if (offset) offset[bi + a] = t;
                            }
                            Srhs[bi + a] = rcs[a] + t;
                        }
                        for (int q = S->sp[i]; q < S->sp[i + 1]; q++) { int k = S->si[q];
                            const double *ak = S->sv[q];
                            for (int a = 0; a < kk; a++) {
                                int row = k;
#ifdef SDP_IPM_CORRECTED
                                /* Constant zero links retain their symbolic
                                 * edges but need no numerical LU entry. */
                                if (sparse_trial && *sparse_trial && ak[a] == 0.0) row = ~k;
#endif
                                SPE(row, bi + a, ak[a]);
                            } }
                    }
                    /* The sparse trial can drop zero-valued data links.
                     * Their values are fixed for the lifetime of the pattern.
                     * A retry rebuilds the original pattern. */
                    int omit_zeros = 0;
#ifdef SDP_IPM_CORRECTED
                    omit_zeros = (augx || n == 0) && sparse_trial && *sparse_trial;
#endif
                    /* exp/power blocks: scaled cone equation (see the dense loop) */
                    for (int i = 0; i < nep; i++) {
                        double Th[9], Tin[9], rt[3], rde[3], sc = 0.0, inv;
#ifdef SDP_IPM_CORRECTED
                        int brow = expcone_scale_cached(escale + i, secant, ekind[i], ealpha[i],
                            ez + 3*i, es + 3*i, sigma*mu, Th, Tin, rt, &sc);
#else
                        int brow = secant
                            ? expcone_scaling_da(ekind[i], ealpha[i], ez + 3 * i, es + 3 * i,
                                                  sigma * mu, Th, Tin, rt, &sc)
                            : expcone_scaling(ekind[i], ealpha[i], ez + 3 * i, es + 3 * i,
                                                  sigma * mu, Th, Tin, rt, &sc);
#endif
                        if (brow < 0) {
                            if (gmb_dbg) fprintf(stderr,
                                "  exp block %d scaling failed (sparse KKT) sigma=%.3g mu=%.3g\n", i, sigma, mu);
                            free(Srhs); free(gblk); free(rr); free(cc); status = 1; goto refine;
                        }
                        inv = 1.0 / sc;
#ifdef SDP_IPM_CORRECTED
                        if (pass == 1) for (int a = 0; a < 3; a++) rt[a] -= ecorr[3*i+a] * inv;
#endif
                        int bi = m + K + 3 * i;
                        if (rhs_only) memcpy(rde, offset + bi, sizeof rde);
                        else {
                            for (int a = 0; a < 3; a++) rde[a] = (-Cexp[i][a] + es[3 * i + a]) * inv;
                            for (int q = S->ep[i]; q < S->ep[i + 1]; q++) { int k = S->ei[q];
                                const double *ak = S->ev[q]; double yk = y[k];
                                for (int a = 0; a < 3; a++) rde[a] += yk * ak[a] * inv; }
                            if (offset) memcpy(offset + bi, rde, sizeof rde);
                        }
                        for (int a = 0; a < 3; a++) {
                            for (int b = 0; b < 3; b++) SPE(bi + a, bi + b, Tin[a * 3 + b]);
                            for (int q = S->ep[i]; q < S->ep[i + 1]; q++) {
                                double coefficient = S->ev[q][a];
                                SPE(omit_zeros && coefficient == 0.0 ? ~(bi + a) : bi + a,
                                    S->ei[q], -coefficient * inv);
                            }
                            Srhs[bi + a] = rt[a] + rde[a];
                        }
                        for (int q = S->ep[i]; q < S->ep[i + 1]; q++) { int k = S->ei[q];
                            const double *ak = S->ev[q];
                            for (int a = 0; a < 3; a++)
                                SPE(omit_zeros && ak[a] == 0.0 ? ~k : k, bi + a, ak[a]); }
                    }
#undef SPE
                    if (!rhs_only && !sp_bad && P->built && sp_nt != P->ntrip) sp_bad = 1;
                    if (!sp_bad && !P->built && sdp_sp_build(P, Nsys)) sp_bad = 1;
                    free(gblk);
                    if (sp_bad) {   /* out of memory, or a pattern that moved (a bug) */
                        free(Srhs); free(rr); free(cc); status = 2; goto done; }
                    /* singleton pairs leave the system here and come back before the unpack */
                    SdpSpKkt *Pk = P; int Nk = Nsys;
                    if (P->red) {
                        if (sdp_sp_red_rhs(P, Srhs, !rhs_only)) { free(Srhs); free(rr); free(cc); status = 3; goto refine; }
                        Pk = &P->red->K; Nk = Pk->n;
                    }
                    /* the dense route's Jacobi equilibration, entry by entry */
                    for (int i = 0; i < Nk; i++) { rr[i] = 1.0; cc[i] = 1.0; }
                    if (rhs_only) {
                        for (int i = 0; i < Nk; i++) Srhs[i] *= P->scale[i];
                        memcpy(cc, P->scale + Nk, (size_t)Nk * sizeof(double));
                    } else if (nep > 0 || nb > 0) {
                        for (int i = 0; i < Nk; i++) rr[i] = 0.0;
                        for (int p = 0; p < Pk->nnz; p++) { double a = fabs(Pk->Ax[p]);
                            if (a > rr[Pk->Ai[p]]) rr[Pk->Ai[p]] = a; }
                        for (int i = 0; i < Nk; i++) { rr[i] = rr[i] > 0.0 ? 1.0 / rr[i] : 1.0; Srhs[i] *= rr[i]; }
                        for (int p = 0; p < Pk->nnz; p++) Pk->Ax[p] *= rr[Pk->Ai[p]];
                        for (int jc = 0; jc < Nk; jc++) {
                            double mx = 0.0;
                            for (int p = Pk->Ap[jc]; p < Pk->Ap[jc + 1]; p++) { double a = fabs(Pk->Ax[p]); if (a > mx) mx = a; }
                            cc[jc] = mx > 0.0 ? 1.0 / mx : 1.0;
                            for (int p = Pk->Ap[jc]; p < Pk->Ap[jc + 1]; p++) Pk->Ax[p] *= cc[jc];
                        }
                    }
#ifdef SDP_IPM_CORRECTED
                    if (pass == 0 && P->scale) {
                        memcpy(P->scale, rr, (size_t)Nk * sizeof(double));
                        memcpy(P->scale + Nk, cc, (size_t)Nk * sizeof(double));
                    }
#endif
                    free(rr);
                    /* refinement: the dense route's rule (POLISH ONLY, a round
                     * kept only while it shrinks the residual) */
                    int refine_on = (nep > 0 && have_best) || (nb > 0 && nep == 0);
                    double *refi = refine_on ? (double *)malloc(5 * (size_t)Nk * sizeof(double)) : NULL;
                    if (refine_on && !refi) { free(cc); free(Srhs); status = 2; goto done; }
                    double *gsc = refi, *rcor = refi ? refi + Nk : NULL,
                           *dcor = refi ? refi + 2 * Nk : NULL, *ks = refi ? refi + 3 * Nk : NULL,
                           *kc = refi ? refi + 4 * Nk : NULL;
                    if (refine_on) memcpy(gsc, Srhs, (size_t)Nk * sizeof(double));
                    int reuse = pass == 1 && sp_pc && sp_pcaug == augx &&
                        (rhs_only || memcmp(Pk->Ax, sp_pcx, (size_t)Pk->nnz * sizeof(double)) == 0);
                    SpluFact *f = NULL; int refac = 0;
                    if (reuse) f = sp_pc;
                    else if (!lu_ref_off && pass == 0 && sp_old && sp_old_aug == augx) {
                        double *cpx = (double *)malloc((size_t)(Pk->nnz > 0 ? Pk->nnz : 1) * sizeof(double));
                        if (cpx && splu_refactor(sp_old, Pk->Ap, Pk->Ai, Pk->Ax) == 0) {
                            f = sp_pc = sp_old; sp_old = NULL; sp_pcx = cpx; sp_pcaug = augx; sp_pc_refactored = refac = 1;
                        } else { free(cpx); splu_free(sp_old); sp_old = NULL; lu_nrefused++; }
                    }
                    if (!f) f = lu_ref_off ? splu_factor_ord(Nk, Pk->Ap, Pk->Ai, Pk->Ax, Pk->qperm) : sdp_lu_factor_struct(Pk, Nk);
                    if (!f) { free(cc); free(refi); free(Srhs); status = 3; goto refine; }
                    int verify_lu = refac || (reuse && sp_pc_refactored);
                    double lu_berr = HUGE_VAL;
                    double *lu_rhs = verify_lu ? (double *)malloc(3 * (size_t)Nk * sizeof(double)) : NULL;
                    if (verify_lu && !lu_rhs) { free(cc); free(refi); free(Srhs); status = 2; goto done; }
                    if (verify_lu) memcpy(lu_rhs, Srhs, (size_t)Nk * sizeof(double));
                    if (refac) { memcpy(sp_pcx, Pk->Ax, (size_t)Pk->nnz * sizeof(double)); lu_nrefac++; }
                    if (pass == 0 && !refac) {
                        double *cpx = (double *)malloc((size_t)(Pk->nnz > 0 ? Pk->nnz : 1) * sizeof(double));
                        if (cpx) {
                            splu_free(sp_pc); free(sp_pcx);
                            memcpy(cpx, Pk->Ax, (size_t)Pk->nnz * sizeof(double));
                            sp_pc = f; sp_pcx = cpx; sp_pcaug = augx; sp_pc_refactored = 0;
                        }
                    }
                    if (gmb_dbg) fprintf(stderr,
                        "  [kkt] pass=%d n=%d reuse=%d sparse nnz=%d\n", pass, Nk, reuse, Pk->nnz);
                    int solve_failed = splu_solve(f, Srhs) != 0;
                    if (solve_failed && !verify_lu) {
                        if (f != sp_pc) splu_free(f);
                        free(cc); free(refi); free(Srhs); status = 3; goto refine;
                    }
                    if (verify_lu) {
                        double *lr = lu_rhs + Nk, *ld = lu_rhs + 2 * (size_t)Nk;
                        double e = solve_failed ? HUGE_VAL : sdp_sp_berr(Pk, Srhs, lu_rhs, lr, ld);
                        for (int it2 = 0; it2 < 2 && isfinite(e) && e > SDP_LU_BERR; it2++) {
                            memcpy(ld, lr, (size_t)Nk * sizeof(double));
                            if (splu_solve(f, ld) != 0) break;
                            for (int b2 = 0; b2 < Nk; b2++) Srhs[b2] += ld[b2];
                            double e2 = sdp_sp_berr(Pk, Srhs, lu_rhs, lr, ld);
                            if (!(e2 < e)) { e = HUGE_VAL; break; }
                            e = e2;
                        }
                        if (gmb_dbg) fprintf(stderr, "  [lu] refactor berr=%.2e %s\n", e, e <= SDP_LU_BERR ? "accepted" : "REFUSED, full factor");
                        lu_berr = e;
                        if (!(e <= SDP_LU_BERR)) {
                            lu_nrefused++;
                            lu_nrefac--;
                            splu_free(sp_pc); sp_pc = NULL; free(sp_pcx); sp_pcx = NULL; sp_pcaug = -1;
                            sp_pc_refactored = 0;
                            f = sdp_lu_factor_struct(Pk, Nk);
                            if (!f) { free(lu_rhs); free(cc); free(refi); free(Srhs); status = 3; goto refine; }
                            double *cpx = (double *)malloc((size_t)(Pk->nnz > 0 ? Pk->nnz : 1) * sizeof(double));
                            if (cpx) { memcpy(cpx, Pk->Ax, (size_t)Pk->nnz * sizeof(double)); sp_pc = f; sp_pcx = cpx; sp_pcaug = augx; }
                            memcpy(Srhs, lu_rhs, (size_t)Nk * sizeof(double));
                            if (splu_solve(f, Srhs) != 0) {
                                if (f != sp_pc) splu_free(f);
                                free(lu_rhs); free(cc); free(refi); free(Srhs); status = 3; goto refine; }
                        }
                    }
                    free(lu_rhs); lu_rhs = NULL;
                    /* A refactored LU has just been verified: its backward error is
                     * at most SDP_LU_BERR, after refinement steps of its own when the
                     * first solve missed it.  The polish rounds below would repeat
                     * that work (two residuals and a solve each) on a solution that
                     * is already at that level (attempts.md F222). */
                    if (lu_berr <= SDP_LU_BERR && !lu_refine_all) refine_on = 0;
                    for (int rif = 0; rif < 3 && refine_on; rif++) {
                        double rn = sdp_sp_resid(Pk, Srhs, gsc, rcor, ks, kc);
                        memcpy(dcor, rcor, (size_t)Nk * sizeof(double));
                        if (splu_solve(f, dcor) != 0) break;
                        for (int b2 = 0; b2 < Nk; b2++) Srhs[b2] += dcor[b2];
                        double rn2 = sdp_sp_resid(Pk, Srhs, gsc, rcor, ks, kc);
                        if (!(rn2 < rn)) { for (int b2 = 0; b2 < Nk; b2++) Srhs[b2] -= dcor[b2]; break; }
                    }
                    if (f != sp_pc) splu_free(f);
                    if (P->red) sdp_sp_red_expand(P, Srhs, cc);
                    for (int k = 0; k < m; k++) dy[k] = Srhs[k] * cc[k];
                    for (int i = 0; i < nsoc; i++) { int kk = socdims[i]; for (int a = 0; a < kk; a++) Dzsoc[soff[i] + a] = Srhs[m + soff[i] + a] * cc[m + soff[i] + a]; }
                    for (int a = 0; a < Ke; a++) Dez[a] = Srhs[m + K + a] * cc[m + K + a];
                    if (augx) for (int i = 0; i < n; i++) dx[i] = Srhs[bx + i] * cc[bx + i];
                    aug_dx = augx;
                    free(cc); free(refi); free(Srhs);
                    goto kkt_done;
                }
                double *Sys = (double *)calloc((size_t)Nsys * (size_t)Nsys, sizeof(double));
                double *Srhs = (double *)calloc((size_t)(Nsys > 0 ? Nsys : 1), sizeof(double));
                if (!Sys || !Srhs) { free(Sys); free(Srhs); status = 2; goto done; }
                if (augx) for (int i = 0; i < n; i++) {
                    int r = bx + i;
                    for (int p = S->cp[i]; p < S->cp[i + 1]; p++) { int k = S->ci[p];
                        Sys[(size_t)r * Nsys + k] = S->cv[p];
                        Sys[(size_t)k * Nsys + r] = S->cv[p];
                    }
                    Sys[(size_t)r * Nsys + r] = -ss[i] / xs[i];
                    Srhs[r] = -((-ss[i] + sigma * mu / xs[i]) + rdx[i]);
                }
                /* g_j = -C_j + sigma*mu*X_j^-1 + sum_k y_k A_kj does not depend on
                 * the row: one per block (the rows that touch it, ascending) */
                double *gd = (double *)malloc(nbd2 * sizeof(double));
                if (!gd) { free(Sys); free(Srhs); status = 2; goto done; }
                for (int j = 0; j < nb; j++) { int d = dims[j]; double *g = gd + (size_t)j * dmax2;
                    for (int a = 0; a < d * d; a++) g[a] = -Cbar[j][a] + sigma * mu * Xi[j * dmax2 + a];
                    for (int q = S->bp[j]; q < S->bp[j + 1]; q++) { int kk2 = S->bi[q];
                        double yk = y[kk2]; const double *Akj = S->bv[q]; for (int a = 0; a < d * d; a++) g[a] += yk * Akj[a]; } }
                for (int k = 0; k < m; k++) {
                    double rk = -rp[k];
                    if (!augx) for (int p = S->rp[k]; p < S->rp[k + 1]; p++) { int i = S->ri[p]; double th = xs[i] / ss[i];
                        double g = (-ss[i] + sigma * mu / xs[i]) + rdx[i]; rk -= S->rv[p] * th * g; }
                    for (int q = S->kbp[k]; q < S->kbp[k + 1]; q++) { int j = S->kbj[q];
                        rk -= trAB(dims[j], MTQ(S->kbq[q]), gd + (size_t)j * dmax2); }
                    Srhs[k] = rk;
                    for (int l = 0; l < m; l++) {
                        double s = 0.0;
                        /* columns both rows touch, ascending */
                        if (!augx) for (int p = S->rp[k], q = S->rp[l]; p < S->rp[k + 1] && q < S->rp[l + 1]; ) {
                            int ik = S->ri[p], il = S->ri[q];
                            if (ik < il) p++; else if (il < ik) q++;
                            else { s += S->rv[p] * (xs[ik] / ss[ik]) * S->rv[q]; p++; q++; } }
                        /* PSD blocks both rows touch, ascending */
                        for (int p = S->kbp[k], q = S->kbp[l]; p < S->kbp[k + 1] && q < S->kbp[l + 1]; ) {
                            int jk = S->kbj[p], jl = S->kbj[q];
                            if (jk < jl) p++; else if (jl < jk) q++;
                            else { s += PSD_TRACE(dims[jk], MTQ(S->kbq[p]), S->kbq[q]); p++; q++; } }
                        Sys[(size_t)k * Nsys + l] = s;
                    }
                }
                free(gd);
                for (int i = 0; i < nsoc; i++) { int kk = socdims[i];
                    const double *zi = Zsoc[i], *si = Ssoc[i];
                    soc_arrow(zi, kk, Az); soc_arrow(si, kk, As);
                    for (int a = 0; a < kk; a++) rds[a] = -Csoc[i][a] + si[a];
                    for (int q = S->sp[i]; q < S->sp[i + 1]; q++) { int k = S->si[q];
                        const double *ak = S->sv[q]; double yk = y[k]; for (int a = 0; a < kk; a++) rds[a] += yk * ak[a]; }
                    for (int a = 0; a < kk; a++) soc_e[a] = (a == 0) ? 1.0 : 0.0;
                    soc_arrow_mul(Az, si, kk, rcs);
                    for (int a = 0; a < kk; a++) rcs[a] = -rcs[a] + sigma * mu * soc_e[a];
                    int bi = m + soff[i];
                    for (int a = 0; a < kk; a++) {
                        for (int b = 0; b < kk; b++) Sys[(size_t)(bi + a) * Nsys + (bi + b)] = As[a * kk + b];
                        for (int q = S->sp[i]; q < S->sp[i + 1]; q++) { int k = S->si[q];
                            const double *ak = S->sv[q];
                            double t = 0; for (int b = 0; b < kk; b++) t += Az[a * kk + b] * ak[b];
                            Sys[(size_t)(bi + a) * Nsys + k] = -t; }
                        double t = 0; for (int b = 0; b < kk; b++) t += Az[a * kk + b] * rds[b];
                        Srhs[bi + a] = rcs[a] + t;
                    }
                    for (int q = S->sp[i]; q < S->sp[i + 1]; q++) { int k = S->si[q];
                        const double *ak = S->sv[q]; for (int a = 0; a < kk; a++) Sys[(size_t)k * Nsys + (bi + a)] = ak[a]; }
                }
                /* exp/power blocks: cone equation Thin dz + ds/scale = r~, with
                 * Thin the Hessian-NT scaling evaluated at the mu-free dual
                 * direction (O(1), so the affine predictor is non-degenerate)
                 * and r~ = (-s - sigma*mu*grad f(z))/scale.  scale = <z,s>/nu
                 * shrinks with mu, so the whole 3-row block is divided by it: a
                 * left row scaling that leaves (dy, dz, ds) untouched but lifts
                 * the block out of the mu orders it was sinking under Jacobi
                 * equilibration (which normalises each row by its own maximum,
                 * and that maximum is the raw O(1) coupling entry). */
                for (int i = 0; i < nep; i++) {
                    double Th[9], Tin[9], rt[3], rde[3], sc = 0.0, inv;
                    /* SECANT mode: the primal-dual secant scaling (both
                     * secant conditions exact, see expcone.c) in place of the
                     * Hessian-NT chain; it falls back to expcone_scaling
                     * itself wherever it is not defined. */
#ifdef SDP_IPM_CORRECTED
                    int brow = expcone_scale_cached(escale + i, secant, ekind[i], ealpha[i],
                        ez + 3*i, es + 3*i, sigma*mu, Th, Tin, rt, &sc);
#else
                    int brow = secant
                        ? expcone_scaling_da(ekind[i], ealpha[i], ez + 3 * i, es + 3 * i,
                                              sigma * mu, Th, Tin, rt, &sc)
                        : expcone_scaling(ekind[i], ealpha[i], ez + 3 * i, es + 3 * i,
                                              sigma * mu, Th, Tin, rt, &sc);
#endif
                    if (brow < 0) {
                        if (gmb_dbg) fprintf(stderr,
                            "  exp block %d scaling failed: z=(%g,%g,%g) s=(%g,%g,%g) sInK*=%d sigma=%.3g mu=%.3g\n",
                            i, ez[3*i], ez[3*i+1], ez[3*i+2], es[3*i], es[3*i+1], es[3*i+2],
                            expcone_dual_in(ekind[i], ealpha[i], es + 3 * i), sigma, mu);
                        free(Sys); free(Srhs); status = 1; goto refine;
                    }
                    inv = 1.0 / sc;
#ifdef SDP_IPM_CORRECTED
                    if (pass == 1) for (int a = 0; a < 3; a++) rt[a] -= ecorr[3*i+a] * inv;
#endif
                    if (gmb_dbg) {
                        double em[EXPCONE_EV_N];
                        expcone_nt_metrics(ekind[i], ealpha[i], ez + 3 * i, es + 3 * i, em);
                        fprintf(stderr,
                            "[expm] mu=%.3g sig=%.3g blk=%d kind=%d gap=%.3g condz=%.3g conds=%.3g"
                            " rel=%.3g mz=%.3g ms=%.3g wn=%.3g row=%s\n",
                            mu, sigma, i, ekind[i], em[EXPCONE_EV_GAP], em[EXPCONE_EV_CONDZ],
                            em[EXPCONE_EV_CONDS], em[EXPCONE_EV_REL], em[EXPCONE_EV_MZ],
                            em[EXPCONE_EV_MS], em[EXPCONE_EV_WN], brow ? "nt" : "hz");
                    }
                    for (int a = 0; a < 3; a++) rde[a] = (-Cexp[i][a] + es[3 * i + a]) * inv;
                    for (int q = S->ep[i]; q < S->ep[i + 1]; q++) { int k = S->ei[q];
                        const double *ak = S->ev[q]; double yk = y[k]; for (int a = 0; a < 3; a++) rde[a] += yk * ak[a] * inv; }
                    int bi = m + K + 3 * i;
                    for (int a = 0; a < 3; a++) {
                        for (int b = 0; b < 3; b++) Sys[(size_t)(bi + a) * Nsys + (bi + b)] = Tin[a * 3 + b];
                        for (int q = S->ep[i]; q < S->ep[i + 1]; q++) { int k = S->ei[q];
                            Sys[(size_t)(bi + a) * Nsys + k] = -S->ev[q][a] * inv; }
                        Srhs[bi + a] = rt[a] + rde[a];
                    }
                    for (int q = S->ep[i]; q < S->ep[i + 1]; q++) { int k = S->ei[q];
                        const double *ak = S->ev[q]; for (int a = 0; a < 3; a++) Sys[(size_t)k * Nsys + (bi + a)] = ak[a]; }
                }
                /* Diagonal equilibration (Jacobi row+column) of the augmented
                 * system.  Measured on the exp/power cases, the three row
                 * groups live on different scales: the multiplier block is
                 * A diag(x/s) A' = O(1/(sigma*mu)), a cone-equation row carries
                 * the Hessian scaling O(1/(sigma*mu)) (an arrow matrix O(1) for
                 * SOC), and the coupling columns are the raw A entries — a
                 * spread that reaches 1e11 by mu ~ 1e-8.  Scaling every row and
                 * column to max modulus 1 buys about two orders on the polish
                 * residuals (T36-type case: 1e-5 -> 2.7e-8 of variable error).
                 * Only the exp/power blocks are equilibrated: the PSD/SOC-only
                 * path is validated as it stands. */
                double *rr = (double *)malloc((size_t)Nsys * sizeof(double));
                double *cc = (double *)malloc((size_t)Nsys * sizeof(double));
                if (!rr || !cc) { free(rr); free(cc); free(Sys); free(Srhs); status = 2; goto done; }
                for (int i = 0; i < Nsys; i++) { rr[i] = 1.0; cc[i] = 1.0; }
                if (nep > 0 || nb > 0) {
                    for (int i = 0; i < Nsys; i++) {
                        double mx = 0.0;
                        for (int j = 0; j < Nsys; j++) { double a = fabs(Sys[(size_t)i * Nsys + j]); if (a > mx) mx = a; }
                        rr[i] = mx > 0.0 ? 1.0 / mx : 1.0;
                        Srhs[i] *= rr[i];
                        for (int j = 0; j < Nsys; j++) Sys[(size_t)i * Nsys + j] *= rr[i];
                    }
                    for (int j = 0; j < Nsys; j++) {
                        double mx = 0.0;
                        for (int i = 0; i < Nsys; i++) { double a = fabs(Sys[(size_t)i * Nsys + j]); if (a > mx) mx = a; }
                        cc[j] = mx > 0.0 ? 1.0 / mx : 1.0;
                        for (int i = 0; i < Nsys; i++) Sys[(size_t)i * Nsys + j] *= cc[j];
                    }
                }
                free(rr);
                /* Iterative refinement of the same factorisation, POLISH ONLY.
                 * Deep on the path the accuracy of the direction is what
                 * limits progress: the LU is backward stable but its SOLUTION
                 * carries cond(A)*eps, and at mu ~ 1e-8 the exp/power rows are
                 * conditioned to ~1e8, leaving 5e-8 of the rows unsatisfied --
                 * the primal residual the polish was paying for mu
                 * (market_impact: mu=1.4e-10 and still 2.2e-8 infeasible).
                 * Far from the path the limit is the cone step instead, and the
                 * exactly solved affine direction is more aggressive than the
                 * ratio test can use (measured: refinement always on collapses
                 * the PPOW oracle's primal margin onto dK at it=7, after which
                 * the line search rejects every step).  A round is kept only
                 * while it shrinks the residual: past cond ~ 1/eps the refined
                 * direction solves a noise-perturbed system (measured on T47,
                 * condz 2e14, where it froze the dual step at zero). */
                int refine_on = (nep > 0 && have_best) || (nb > 0 && nep == 0);
                double *refi = refine_on ? (double *)malloc(3 * (size_t)Nsys * sizeof(double)) : NULL;
                double *gsc = refi, *rcor = refi ? refi + Nsys : NULL, *dcor = refi ? refi + 2 * Nsys : NULL;
                if (refine_on && !refi) { free(cc); free(Sys); free(Srhs); status = 2; goto done; }
                if (refine_on) memcpy(gsc, Srhs, (size_t)Nsys * sizeof(double));
                int reuse = pass == 1 && pc_factor && pc_size == Nsys &&
                    memcmp(Sys, pc_matrix, (size_t)Nsys * Nsys * sizeof(double)) == 0;
                LuFact *f = reuse ? pc_factor : dmat_lu_factor(Sys, Nsys);
                if (!f) { free(cc); free(refi); free(Sys); free(Srhs); status = 3; goto refine; }
                if (pass == 0) { pc_factor = f; pc_matrix = Sys; pc_size = Nsys; }
                if (gmb_dbg) fprintf(stderr,
                    "  [kkt] pass=%d n=%d reuse=%d work=%.3g\n", pass, Nsys, reuse, dwork);
                /* Compensated triangular sweeps for the PSD/SOC-only path
                 * (nep == 0): the exp/power rows (socp.c, sdp.c's own Thin
                 * block) are validated on the plain solve, see
                 * dmat_lu_solve_comp's comment in linalg.c. */
                if (nep == 0) dmat_lu_solve_comp(f, Srhs); else dmat_lu_solve(f, Srhs);
                for (int rif = 0; rif < 3 && refine_on; rif++) {
                    double rn = 0.0, rn2 = 0.0;
                    for (int a = 0; a < Nsys; a++) { const double *row = Sys + (size_t)a * Nsys;
                        double t = nsum_prod(row, Srhs, Nsys);
                        rcor[a] = gsc[a] - t; if (fabs(rcor[a]) > rn) rn = fabs(rcor[a]); }
                    memcpy(dcor, rcor, (size_t)Nsys * sizeof(double));
                    if ((nep == 0 ? dmat_lu_solve_comp(f, dcor) : dmat_lu_solve(f, dcor)) != 0) break;
                    for (int b = 0; b < Nsys; b++) Srhs[b] += dcor[b];
                    for (int a = 0; a < Nsys; a++) { const double *row = Sys + (size_t)a * Nsys;
                        double t = nsum_prod(row, Srhs, Nsys);
                        t = fabs(gsc[a] - t); if (t > rn2) rn2 = t; }
                    if (!(rn2 < rn)) { for (int b = 0; b < Nsys; b++) Srhs[b] -= dcor[b]; break; }
                }
                if (f != pc_factor) dmat_lu_free(f);
                for (int k = 0; k < m; k++) dy[k] = Srhs[k] * cc[k];
                for (int i = 0; i < nsoc; i++) { int kk = socdims[i]; for (int a = 0; a < kk; a++) Dzsoc[soff[i] + a] = Srhs[m + soff[i] + a] * cc[m + soff[i] + a]; }
                for (int a = 0; a < Ke; a++) Dez[a] = Srhs[m + K + a] * cc[m + K + a];
                if (augx) for (int i = 0; i < n; i++) dx[i] = Srhs[bx + i] * cc[bx + i];
                aug_dx = augx;
                free(cc);
                free(refi);
                if (Sys != pc_matrix) free(Sys);
                free(Srhs);
            }
        kkt_done:
            /* dz */
            if (!aug_dx) for (int i = 0; i < n; i++) { double e = rdx[i];
                for (int p = S->cp[i]; p < S->cp[i + 1]; p++) e += S->cv[p] * dy[S->ci[p]];
                e += (-ss[i] + sigma * mu / xs[i]); dx[i] = (xs[i] / ss[i]) * e; }
            for (int j = 0; j < nb; j++) { int d = dims[j]; double *e = t1;
                for (int a = 0; a < d * d; a++) e[a] = 0.0;
                for (int q = S->bp[j]; q < S->bp[j + 1]; q++) { int k = S->bi[q];
                    double yk = dy[k]; const double *Akj = S->bv[q]; for (int a = 0; a < d * d; a++) e[a] += yk * Akj[a]; }
                for (int a = 0; a < d * d; a++) e[a] += -Cbar[j][a] + sigma * mu * Xi[j * dmax2 + a];
                for (int q = S->bp[j]; q < S->bp[j + 1]; q++) { int kk2 = S->bi[q];
                    double yk = y[kk2]; const double *Akj = S->bv[q]; for (int a = 0; a < d * d; a++) e[a] += yk * Akj[a]; }
                const double *Wj = Ws + j * dmax2;
                double *dXj = Dx + j * dmax2;
                mmul(d, Wj, e, t2); mmul(d, t2, Wj, dXj);
                /* W*e*W is symmetric in exact arithmetic.  Preserve that
                 * invariant before accumulating the step into the PSD block. */
                for (int a = 0; a < d; a++) for (int b = a + 1; b < d; b++) {
                    double v = 0.5 * dXj[a*d+b] + 0.5 * dXj[b*d+a];
                    dXj[a*d+b] = dXj[b*d+a] = v;
                }
            }
            /* ds.  With dx from the augmented system, take ds from the dual
             * row  A'dy + ds = -rdx  (as the SOC/exp blocks below do), not
             * from -(s/x) dx: at a bound s/x reaches 1e10, and dx's last-bit
             * rounding came back as 1e-5 of dual infeasibility (gp1, it=18). */
            if (aug_dx) for (int i = 0; i < n; i++) { double t = -rdx[i];
                for (int p = S->cp[i]; p < S->cp[i + 1]; p++) t -= S->cv[p] * dy[S->ci[p]];
                ds[i] = t;
            }
            else for (int i = 0; i < n; i++) ds[i] = -(ss[i] / xs[i]) * dx[i] + (-ss[i] + sigma * mu / xs[i]);
            /* Recover the PSD dual step from its linear equation, as for SOC
             * and exp below.  Undoing W on Dx cancels large barrier terms
             * near a rank-deficient face and needlessly loses dual accuracy. */
            for (int j = 0; j < nb; j++) { int d = dims[j];
                double *dst = Ds + j * dmax2;
                for (int a = 0; a < d * d; a++) dst[a] = Cbar[j][a] - Sbar[j][a];
                for (int q = S->bp[j]; q < S->bp[j + 1]; q++) {
                    int k = S->bi[q]; const double *Akj = S->bv[q];
                    for (int a = 0; a < d * d; a++) dst[a] -= y[k] * Akj[a];
                }
                for (int q = S->bp[j]; q < S->bp[j + 1]; q++) {
                    int k = S->bi[q]; const double *Akj = S->bv[q];
                    for (int a = 0; a < d * d; a++) dst[a] -= dy[k] * Akj[a];
                }
            }
            for (int i = 0; i < nsoc; i++) { int kk = socdims[i];
                for (int a = 0; a < kk; a++) { double t = -(-Csoc[i][a] + Ssoc[i][a]);
                    for (int q = S->sp[i]; q < S->sp[i + 1]; q++) { int k = S->si[q]; t -= S->sv[q][a] * y[k]; }
                    for (int q = S->sp[i]; q < S->sp[i + 1]; q++) { int k = S->si[q]; t -= S->sv[q][a] * dy[k]; }
                    Dssoc[soff[i] + a] = t; } }
            for (int i = 0; i < nep; i++) {
                double rde[3];
                for (int a = 0; a < 3; a++) rde[a] = -Cexp[i][a] + es[3 * i + a];
                for (int q = S->ep[i]; q < S->ep[i + 1]; q++) { int k = S->ei[q];
                    const double *ak = S->ev[q]; double yk = y[k]; for (int a = 0; a < 3; a++) rde[a] += yk * ak[a]; }
                for (int a = 0; a < 3; a++) { double t = -rde[a];
                    for (int q = S->ep[i]; q < S->ep[i + 1]; q++) { int k = S->ei[q]; t -= S->ev[q][a] * dy[k]; }
                    Des[3 * i + a] = t; }
            }
            /* The direction must satisfy the primal rows it linearises,
             * A d = -rp.  Eliminating R_+ into A diag(x/s) A' cannot promise
             * that once a split free pair runs away: on T244 (Lowner-John,
             * built at -O0/-O1 or under UBSan, i.e. without vectorised sums)
             * x reached 4.8e6 with s = 7e-16, x/s = 6.6e21, the equilibrated
             * row was solved to 3e-21 but meant 0.026 in true units, and the
             * direction gave |rp + A d| = 0.056 against |rp| = 1e-12 -- a
             * full step then threw pfeas from 1e-12 to 2.8e-2 and the solve
             * never recovered (MAX_ITER on the fallback).  Such a direction is
             * recomputed with the R_+ block augmented (as in SECANT mode), and
             * the augmented form is kept for the rest of the solve.  A
             * direction that satisfies its rows is left untouched, so every
             * trajectory that does not break this way is unchanged. */
            if (!aug_guard && n > 0 && !(secant && nep > 0 && nb == 0)) {
                double lr = 0.0, rpm = 0.0;
                for (int k = 0; k < m; k++) { double t = rp[k];
                    for (int p = S->rp[k]; p < S->rp[k + 1]; p++) t += S->rv[p] * dx[S->ri[p]];
                    for (int q = S->kbp[k]; q < S->kbp[k + 1]; q++) { int j = S->kbj[q];
                        t += trAB(dims[j], S->bv[S->kbq[q]], Dx + j * dmax2); }
                    for (int q = S->ksp[k]; q < S->ksp[k + 1]; q++) { int i = S->ksj[q]; const double *ak = S->sv[S->ksq[q]];
                        for (int a = 0; a < socdims[i]; a++) t += ak[a] * Dzsoc[soff[i] + a]; }
                    for (int q = S->kep[k]; q < S->kep[k + 1]; q++) { int i = S->kej[q]; const double *ak = S->ev[S->keq[q]];
                        for (int a = 0; a < 3; a++) t += ak[a] * Dez[3 * i + a]; }
                    if (fabs(t) > lr) lr = fabs(t);
                    if (fabs(rp[k]) > rpm) rpm = fabs(rp[k]); }
                if (!(lr <= 10.0 * rpm + 1e-10 * (1.0 + C.bn))) {
                    if (gmb_dbg) fprintf(stderr,
                        "  [augx] it=%d pass=%d |rp+Ad|=%.3g |rp|=%.3g: R_+ block augmented\n",
                        it, pass, lr, rpm);
                    aug_guard = 1;
                    if (pass == 0) {   /* the predictor stored its factor for reuse */
                        dmat_lu_free(pc_factor); pc_factor = NULL;
                        free(pc_matrix); pc_matrix = NULL; pc_size = 0;
                        splu_free(sp_pc); sp_pc = NULL;
                        free(sp_pcx); sp_pcx = NULL; sp_pcaug = -1;
                    }
                    goto redo_dir;
                }
            }
            if (pass == 0) {
#ifdef SDP_IPM_CORRECTED
                if (ecorr) expcone_pexp_corrections(nep, ekind, ez, Des, Dez, ecorr);
#endif
                for (int j = 0; j < nb; j++)
                    sym_fun(dims[j], Sbar[j], 1, symS + (size_t)j*dmax2);
                double ap = 1.0, ad = 1.0;
                for (int i = 0; i < n; i++) { if (dx[i] < 0) { double t = -xs[i] / dx[i]; if (t < ap) ap = t; } if (ds[i] < 0) { double t = -ss[i] / ds[i]; if (t < ad) ad = t; } }
                for (int j = 0; j < nb; j++) { int d = dims[j];
                    const double *wx = symX + (size_t)j*dmax2; mmul(d, wx, Dx + j * dmax2, t2); mmul(d, t2, wx, t3); ap = psd_step_limit(d, t3, ap, n == 0 && nsoc == 0 && nep == 0 ? t2 : NULL);
                    const double *ws = symS + (size_t)j*dmax2; mmul(d, ws, Ds + j * dmax2, t2); mmul(d, t2, ws, t3); ad = psd_step_limit(d, t3, ad, n == 0 && nsoc == 0 && nep == 0 ? t2 : NULL); }
                for (int i = 0; i < nsoc; i++) { int kk = socdims[i]; double a = soc_step(Zsoc[i], Dzsoc + soff[i], kk); if (a < ap) ap = a; a = soc_step(Ssoc[i], Dssoc + soff[i], kk); if (a < ad) ad = a; }
                for (int i = 0; i < nep; i++) { double a = expcone_maxstep(ekind[i], ealpha[i], ez + 3 * i, Dez + 3 * i, ap); if (a < ap) ap = a; a = expcone_dual_maxstep(ekind[i], ealpha[i], es + 3 * i, Des + 3 * i, ad); if (a < ad) ad = a; }
                if (ap > 1) ap = 1;
                if (ad > 1) ad = 1;
                double mua = 0;
                for (int i = 0; i < n; i++) mua += (xs[i] + ap * dx[i]) * (ss[i] + ad * ds[i]);
                for (int j = 0; j < nb; j++) { int d = dims[j]; for (int a = 0; a < d * d; a++) t1[a] = Xbar[j][a] + ap * Dx[j * dmax2 + a]; for (int a = 0; a < d * d; a++) t2[a] = Sbar[j][a] + ad * Ds[j * dmax2 + a]; mua += trAB(d, t1, t2); }
                for (int i = 0; i < nsoc; i++) { int kk = socdims[i]; for (int a = 0; a < kk; a++) mua += (Zsoc[i][a] + ap * Dzsoc[soff[i] + a]) * (Ssoc[i][a] + ad * Dssoc[soff[i] + a]); }
                for (int a = 0; a < Ke; a++) mua += (ez[a] + ap * Dez[a]) * (es[a] + ad * Des[a]);
                mua /= (double)(ntot > 0 ? ntot : 1);
                sigma = (mu > 0) ? (mua / mu) : 0; sigma = sigma * sigma * sigma;
                /* A large PSD block degenerates at its optimum (the pure-SDP
                 * sweep is rank-1 at d>=11: X has one large eigenvalue and the
                 * rest at the boundary).  There the aggressive floor 0.1 sends
                 * the corrector along the face instead of into it: the step
                 * cannot lower mu, the merit test rejects every halving and the
                 * iterate freezes at rel_gap ~ 5e-3 (measured d=11..14; the cut
                 * fallback then diverges on its big-M cap).  The floor rises to
                 * 0.3 for blocks d>=8, which keeps the whole trajectory central
                 * and solves d=11/12; small blocks (d=2, where T100 D/E and the
                 * accuracy cases live) keep 0.1.  A measured heuristic, like the
                 * rescale gate above, not a conditioning test. */
                double sigma_floor = maxd >= 22 ? 0.0 : (maxd >= 8 ? 0.3 : 0.1);
#ifdef SDP_IPM_CORRECTED
                /* A smaller late centering floor helps the pure exponential
                 * secant path when its orthant block is small. */
                if (secant && nb == 0 && nsoc == 0 && nep > 0 &&
                    n > 0 && n <= m / 2 && Q.pri < 1e-6 && Q.dual < 1e-6)
                    sigma_floor = 0.07;
                /* With no orthant and tightly satisfied equations, the
                 * mixed cone path can focus on reducing complementarity. */
                if (secant && nb == 0 && nsoc > 0 && nep > 0 && n == 0 &&
                    Q.pri <= 0.1 * rtol_pri && Q.dual <= 0.1 * rtol_dual)
                    sigma_floor = 0.0125;
#endif
                if (!(sigma > sigma_floor)) sigma = sigma_floor;
                /* Rescue burst after a freeze: centring is what the iterate was
                 * missing, so push sigma up for a few iterations. */
                if (rescue_iters > 0) { if (sigma < 0.7) sigma = 0.7; rescue_iters--; }
                if (sigma > 1) sigma = 1;
                if (polish_center) sigma = 1.0;
                /* On a pure exponential problem already inside the residual
                 * gate, centering can stall just above the requested gap.
                 * Target zero complementarity and keep the cone line search. */
                if (secant && nb == 0 && nsoc == 0 && nep > 0 &&
                    Q.pri <= 0.1 * rtol_pri && Q.dual <= 0.1 * rtol_dual &&
                    Q.gap > rtol_gap && Q.gap <= 1.05 * rtol_gap) {
                    int pure_pexp = 1;
                    for (int i = 0; i < nep && pure_pexp; i++)
                        pure_pexp = ekind[i] == EXPCONE_PEXP;
                    if (pure_pexp) sigma = 0.0;
                }
            } else {
                /* Rescue for a MULTI-BLOCK PSD path whose Schur elimination lost
                 * the small directions near a PSD face: when the previous step
                 * made the feasibility GROW, rebuild the corrector direction from
                 * the augmented system, which retains A dx = -rp.  Gated to
                 * nb > 1: single-block models keep their ordinary result and
                 * fall back to the tangent cuts as before.  DECLARED deviation:
                 * the gate (nb > 1, 5% growth) is a measured heuristic, not a
                 * Schur conditioning test. */
                if (nb > 0 && nep == 0 && nsoc == 0) {
                    double step_error = sdp_primal_step_residual(m,S,dims,dmax2,rp,dx,Dx);
                    double budget = 0.1 * rtol_pri * (1.0 + C.bn);
                    if ((use_rescue && nb > 1) || step_error > budget) {
                    int rr = sdp_aug_direction(m, n, nb, dims, dmax2, S, Cbar,
                               xs, ss, (const double *const *)Sbar, y, rp, rdx, Wi, Xi, sigma * mu,
                               budget,
                               dy, dx, ds, Dx, Ds);
                    if (rr) repaired_psd_step = 1;
                    if (gmb_dbg) fprintf(stderr, "  [rescue] it=%d ret=%d primal_step=%.3g budget=%.3g\n", it, rr, step_error, budget);
                    }
                }
                double ap = 1.0, ad = 1.0;
                for (int i = 0; i < n; i++) { if (dx[i] < 0) { double t = -xs[i] / dx[i]; if (t < ap) ap = t; } if (ds[i] < 0) { double t = -ss[i] / ds[i]; if (t < ad) ad = t; } }
                for (int j = 0; j < nb; j++) { int d = dims[j];
                    const double *wx = symX + (size_t)j*dmax2; mmul(d, wx, Dx + j * dmax2, t2); mmul(d, t2, wx, t3); ap = psd_step_limit(d, t3, ap, n == 0 && nsoc == 0 && nep == 0 ? t2 : NULL);
                    const double *ws = symS + (size_t)j*dmax2; mmul(d, ws, Ds + j * dmax2, t2); mmul(d, t2, ws, t3); ad = psd_step_limit(d, t3, ad, n == 0 && nsoc == 0 && nep == 0 ? t2 : NULL); }
                for (int i = 0; i < nsoc; i++) { int kk = socdims[i]; double a = soc_step(Zsoc[i], Dzsoc + soff[i], kk); if (a < ap) ap = a; a = soc_step(Ssoc[i], Dssoc + soff[i], kk); if (a < ad) ad = a; }
                /* Secant mode ultimately takes the minimum of both steps.
                 * Use that bound for each cone probe to avoid bisecting
                 * when the other side already limits the step. */
#ifdef SDP_IPM_CORRECTED
                const int common_exp_step = secant;
#else
                const int common_exp_step = 0;
#endif
                for (int i = 0; i < nep; i++) {
                    double primal_cap = common_exp_step ? fmin(ap, ad) : ap;
                    double a = expcone_maxstep(ekind[i], ealpha[i], ez + 3*i, Dez + 3*i, primal_cap);
                    if (a < ap) ap = a;
                    double dual_cap = common_exp_step ? fmin(ap, ad) : ad;
                    a = expcone_dual_maxstep(ekind[i], ealpha[i], es + 3*i, Des + 3*i, dual_cap);
                    if (a < ad) ad = a;
                }
                if (ap > 1) ap = 1;
                if (ad > 1) ad = 1;
                /* SECANT mode: one step length for both sides.  The secant
                 * scaling is a primal-dual (NT-type) scaling, whose
                 * complementarity prediction assumes it: with ap != ad the
                 * cross term of (z + ap dz)(s + ad ds) no longer cancels,
                 * and on gp1 one such step (ap=0.16, ad=0.71) lifted mu 38x. */
                if (secant) { if (ad < ap) ap = ad; else ad = ap; }
                if (gmb_dbg) fprintf(stderr,"  [corr] sigma=%.3g ap=%.4f ad=%.4f\n",sigma,ap,ad);
                /* Fraction of the maximal boundary step the CORRECTOR may take.
                 * Far from the optimum (mu large) it sits on its 0.90 floor --
                 * take 90% of what the cone ratio test allows, stay well inside.
                 * As mu falls it rises to the 0.999 cap: only an iterate that is
                 * already accurate is let that close to a face, because there
                 * the optimum itself may lie on one. */
                double tau = 1.0 - mu * 0.01; if (tau < 0.90) tau = 0.90; if (tau > 0.999) tau = 0.999;
                ap *= tau; ad *= tau;
                /* The cone backtracking above only asks that the trial point stay
                 * INSIDE the cones; it says nothing about the equations, so the
                 * polish was free to take steps that trade primal feasibility for
                 * centrality.  Measured on gp1, market_impact and logistic_large:
                 * mu fell to 1e-9 and the dual rows to 1e-14 while pfeas GREW
                 * (3.7e-6 -> 5.3e-5, 6.5e-5 -> 1.5e-4, 1e-9 -> 3.8e-3), which is
                 * exactly what the acceptance test refuses and what then pushed
                 * those cases onto the tangent cuts.  The step is therefore also
                 * required to decrease the l1 merit of the system the corrector
                 * actually linearised -- rows, dual rows and the PERTURBED
                 * complementarity X S = sigma*mu*e, whose residual at the trial
                 * point is |mu_trial - sigma*mu| (with mu itself in place of that
                 * term the direction is not even descent away from the path).
                 * The test is non-monotone over a window of MWIN iterates
                 * (Gripsrud-Tunsvik-Osterre): enforced monotonicity is what kills
                 * the solve, because a PPOW oracle at it=3 improves its infeasibil-
                 * ity 1.874 -> 1.800 while its mu doubles (one block sits at
                 * gap=1.2e-2 against the global mu=1.8e-1, so the common path
                 * target pulls it back up) and that excursion is what then carries
                 * the merit to 4e-1.  The window cannot excuse the pathology
                 * either: those runaways happen at merits of 1e-4 and below, where
                 * the window max has long since fallen to that size.  Nothing
                 * accepted means the direction is spent: stop advancing and report
                 * the best point already in the snapshot. */
                double merit0 = pfeas + dfeas + (1.0 - sigma) * mu, ref = merit0;
                for (int q = 0; q < MWIN; q++) if (q < nwin && mwin[q] > ref) ref = mwin[q];
                ref += 1e-10 * ref + 1e-16;
                int took = 0, stalled = 0;
                for (int bt = 0; bt < 60; bt++) { int good = 1;
                    for (int j = 0; j < nb && good; j++) { int d = dims[j]; for (int a = 0; a < d * d; a++) t1[a] = Xbar[j][a] + ap * Dx[j * dmax2 + a]; { double ev; min_eig_sign(d, t1, &ev); if (ev < 0) good = 0; } }
                    for (int j = 0; j < nb && good; j++) { int d = dims[j]; for (int a = 0; a < d * d; a++) t1[a] = Sbar[j][a] + ad * Ds[j * dmax2 + a]; { double ev; min_eig_sign(d, t1, &ev); if (ev < 0) good = 0; } }
                    for (int i = 0; i < nsoc && good; i++) { int kk = socdims[i];
                        for (int a = 0; a < kk; a++) t1[a] = Zsoc[i][a] + ap * Dzsoc[soff[i] + a];
                        if (soc_margin(t1, kk) < 0) good = 0;
                        for (int a = 0; a < kk; a++) t1[a] = Ssoc[i][a] + ad * Dssoc[soff[i] + a];
                        if (soc_margin(t1, kk) < 0) good = 0; }
                    for (int i = 0; i < nep && good; i++) { double xx[3], fv;
                        for (int a = 0; a < 3; a++) xx[a] = ez[3 * i + a] + ap * Dez[3 * i + a];
                        if (expcone_barrier(ekind[i], ealpha[i], xx, &fv)) good = 0;
                        for (int a = 0; a < 3; a++) xx[a] = es[3 * i + a] + ad * Des[3 * i + a];
                        if (!expcone_dual_in(ekind[i], ealpha[i], xx)) good = 0; }
                    if (good && (nep > 0 || nb > 0)) {
                        ipm_state(trial, 1, IPM_STATE_PASS);
                        ipm_apply(ap, ad, &D, IPM_STATE_PASS);
                        ipmres T = ipm_resid(&C);
                        good = isfinite(T.mu) &&
                               T.pfeas + T.dfeas + fabs(T.mu - sigma * mu) <= ref;
                        if (good) { took = 1; break; }
                        ipm_state(trial, 0, IPM_STATE_PASS);
                    }
                    if (good) break;
                    ap *= 0.5; ad *= 0.5;
                    if ((nep > 0 || nb > 0) && ap < 1e-12) { stalled = 1; break; } }
                if (stalled) {
                    if (gmb_dbg) fprintf(stderr,
                        "  [ls] no descent step at it=%d ap=%.3g merit=%.3g ref=%.3g\n",
                        it, ap, merit0, ref);
                    /* A line search that cannot take any step is the same dead end
                     * as the frozen merit test, and the iterate in hand is the same
                     * kind of candidate: offer it to the gate under the near factor.
                     * Without this the pure-SDP d=15 stalls here at rel_dual 1.2e-6
                     * (inside the 1000x factor) and the point is never restored, so
                     * the run reports "not solved" on an iterate the gate would take. */
                    if (!have_best && !fb_saved && viol <= near_rel) {
                        fb_saved = 1;
                        ipm_state(fb_snap, 1, IPM_STATE_PASS);
                    }
                    goto refine;
                }
                /* `took` is set only by the exp/power branch, so this line is the
                 * ordinary apply on the PSD/SOC path (a `good` trial point breaks
                 * out without setting it).  For an exp/power model it is reached
                 * either by the same accept or by 60 halvings, where
                 * ap = ap0*2^-60 ~ 1e-18 and the call moves the iterate by
                 * nothing.  Read, not just measured: a third exit would be the
                 * frozen-case `goto refine` above. */
                if (!took) ipm_apply(ap, ad, &D, IPM_STATE_PASS);
                mwin[iwin] = merit0; iwin = (iwin + 1) % MWIN;
                if (nwin < MWIN) nwin++;
            }
        }
    }
refine:
    if (have_best) {
        ipm_state(snap, 0, IPM_STATE_PASS);
        status = 0;
    } else if (fb_saved) {
        /* A frozen point is what the run is left holding. Two policies, chosen
         * at compile time (GMB_STALL_IS_ANSWER, see the macro block above for
         * the measurement behind it):
         *
         *  GMB_STALL_IS_ANSWER (Apple): status=0, so the frozen point is handed
         *    back and the gate below judges it against the task's declared
         *    tolerances times the near-optimal factor. A point outside even that
         *    is reported "not solved" (T96) and nothing is published -- so the
         *    factor is the verdict, not the stall.
         *
         *  otherwise (gcc-13): the verdict stays "not solved", the cuts are the
         *    first choice and this point only leaves when they also fail
         *    (T90/T91/logistic_large/risk_parity). The premise "there is no
         *    alternative route for PSD/SOC" is false -- on gcc-13 the T100
         *    case-3 bar freezes at rel_pri=2.1e-6 and the near factor publishes
         *    a point infeasible by 2.1e-3, while the cuts give 5e-10.
         *
         * exp/power (nep>0) is never affected: the declared tolerances keep
         * choosing the route there on every toolchain.
         */
        ipm_state(fb_snap, 0, IPM_STATE_PASS);
        if (nep == 0 && GMB_STALL_IS_ANSWER) {
            /* The fast policy still has to MEASURE the point it publishes, and
             * the measurement is the ABSOLUTE row residual -- the number
             * getprimalinfeas returns and the one every feasibility assertion
             * in the suite is written against. The declared relative tolerance
             * is not enough here, and the gap is not marginal: on T100 case 3
             * (bar entries 1e3, so |b| ~ 1000) the frozen point measures
             * rel_pri = 1.71e-9, comfortably inside the declared 1e-8, and an
             * absolute residual of 1.72e-6 -- 10x outside what the assertions
             * accept, and 330x outside the 1e-6 they use. Declaring such a
             * point optimal is what this policy is not allowed to do, so the
             * fast path is taken only where the point measures; where it does
             * not, the tangent cuts answer and deliver 5.5e-10 on the same model
             * (measured, both policies, same triple).
             *
             * The bound is a floor of the same order as the assertions', not a
             * new accuracy: it decides WHICH route answers, on a point already
             * accepted by the relative gate above. */
            ipmres R = ipm_resid(&C);
            if (R.pfeas <= GMB_STALL_FEAS) status = 0;   /* the gate measures below */
        }
    }
    /* Route selection, on the MEASURED quality of the point about to be handed
     * back and against the task's OWN interior-point tolerances: mu is the
     * average complementarity product, so it is scale-free but says nothing
     * about the problem it came from (the same mu is a 1e-12 gap on one model
     * and a 1e-3 on another), and a boundary optimum is approached as
     * O(sqrt(mu)), so judging a point by mu both over-states its error and
     * ignores the residuals.  The residual kernel is re-run on the restored
     * point rather than trusting what the polish stored.  A point that misses
     * its tolerances is only as good as the mu that produced it, and there the
     * tangent-cut outer approximation is the better answer: report "not solved"
     * and let the caller route there.  expcone_route_probe prints which route
     * answered. */
    if (nep > 0 || status == 0 || fb_saved || gmb_dbg) {
        ipmqual Q = { 0.0, 0.0, 0.0 }; int good = 0, good_near = 0, have = 0;
        double kpri = HUGE_VAL, kdual = HUGE_VAL;
        if (status == 0) {
            ipmres R = ipm_resid(&C);
            Q = ipm_quality(&C, &R);
            ipm_cone_slacks(&C, &kpri, &kdual);
            have = 1;
            good = isfinite(Q.pri) && isfinite(Q.dual) && isfinite(Q.gap) &&
                   Q.pri <= rtol_pri && Q.dual <= rtol_dual && Q.gap <= rtol_gap;
            /* The reference's near-optimal rule (INTPNT_CO_TOL_NEAR_REL, default
             * 1000): a point that misses the prescribed accuracy is checked
             * against the SAME termination criteria with every tolerance
             * multiplied by the factor, and if it passes it is declared optimal.
             * There is no "near optimal" status to invent -- MSKsolsta has no
             * NEAR_ member -- so what the factor decides is the verdict. */
            good_near = good || (isfinite(Q.pri) && isfinite(Q.dual) && isfinite(Q.gap) &&
                   Q.pri <= rtol_pri * near_rel && Q.dual <= rtol_dual * near_rel &&
                   Q.gap <= rtol_gap * near_rel);
        } else if (fb_saved) {
            /* The fallback candidate is measured on the SAME triple the gate
             * judges, and printed: it is the point the dispatcher publishes
             * when the cuts answer nothing, so leaving it unmeasured said
             * "triple not measured (no point restored)" about a run that has a
             * point -- and the caller decided what to do with it blind. */
            ipmres R = ipm_resid(&C);
            Q = ipm_quality(&C, &R);
            ipm_cone_slacks(&C, &kpri, &kdual);
            have = 1;
        }
        /* Where an alternative algorithm exists -- exp/power, the tangent-cut
         * outer approximation -- the DECLARED tolerances keep choosing the
         * route: the alternative measures better on the cases that reach it, and
         * since both answers are declared optimal the factor cannot make the
         * delivered point worse than it was.  Where this IPM is the only conic
         * route the factor is the verdict: a point outside even the effective
         * tolerance is reported "not solved" instead of published unjudged. */
        if (status == 0 && !good && (nep > 0 || !good_near)) status = 1;
        if (gmb_dbg && have) fprintf(stderr,
            "  [route] status=%d rel_pri=%.3g rel_dual=%.3g rel_gap=%.3g"
            " (tol %g/%g/%g near %g) blocks=%d\n",
            status, Q.pri, Q.dual, Q.gap, rtol_pri, rtol_dual, rtol_gap,
            near_rel, nep);
        /* No restored point means no measurement: printing the initialisers
         * would claim a triple of zeros on a solve that never got one (seen on
         * risk_parity, which stops short of the polish). */
        if (gmb_dbg && !have) fprintf(stderr,
            "  [route] status=%d triple not measured (no point restored)"
            " (tol %g/%g/%g near %g) blocks=%d\n",
            status, rtol_pri, rtol_dual, rtol_gap, near_rel, nep);
        /* Neither rel_pri (equality rows only) nor rel_dual says whether the
         * point is inside the cones it is supposed to live in, so cone
         * membership is measured here and printed on its own line: a negative
         * value is a published violation.  Printed also when the gate then
         * hands the model to the tangent cuts -- that is the point the native
         * route would have published. */
        if (gmb_dbg && have) fprintf(stderr,
            "  [cones] pri_slack=%.3g dual_slack=%.3g\n", kpri, kdual);
    }
    for (int i = 0; i < n; i++) x[i] = xs[i];
    for (int i = 0; i < nep; i++) { for (int a = 0; a < 3; a++) { Zexp[i][a] = ez[3 * i + a]; Sexp[i][a] = es[3 * i + a]; } }
done:
    dmat_lu_free(pc_factor);
    free(pc_matrix);
    splu_free(sp_pc); free(sp_pcx); splu_free(sp_old);
    if (gmb_dbg && (lu_nrefac + lu_nrefused)) fprintf(stderr, "  [lu] refactorizations accepted=%ld refused=%ld\n", lu_nrefac, lu_nrefused);
    sdp_sp_free(&spk[0]); sdp_sp_free(&spk[1]);
    /* A point is in the outputs (accepted-and-demoted, or frozen) but the
     * native verdict is "not solved": the caller may publish it as a
     * fallback when the cuts do not answer either. */
    if (fb_ok) *fb_ok = (status != 0 && fb_saved) ? 1 : 0;
    free(soff); free(Ws); free(Wi); free(Xi); free(symX); free(symS); free(t1); free(t2); free(t3); free(Mt); free(Mto);
    free(psd_terms); free(term_offsets);
#undef PSD_TRACE
#undef MTQ
    free(xs); free(ss); free(zsoc); free(ssoc); free(Dzsoc); free(Dssoc);
    free(Az); free(As); free(rds); free(rcs); free(soc_e);
    free(ez); free(es); free(Dez); free(Des);
    free(rp); free(rdx); free(dy); free(dx); free(ds); free(Dx); free(Ds); free(snap); free(trial); free(fb_snap);
    return status;
}

/* With fixed positive diagonals, |Xij| <= sqrt(Xii Xjj). When the
 * signs of u can make Cij ui uj nonpositive on every edge, X = uu'
 * attains these bounds together. Congruence by diag(u) turns the dual
 * slack into a weighted graph Laplacian, which certifies optimality. */
static int sdp_fixed_diagonal(int d, const SdpSpData *data, const double *b,
                              const double *C, double ptol, double dtol,
                              double gtol, double *X, double *y, double *S) {
    if (d <= 0 || data->bp[1] != d) return 0;
    double *u = calloc((size_t)d, sizeof(double));
    int *row = malloc((size_t)d * sizeof(int));
    int *sign = calloc((size_t)d, sizeof(int));
    int *queue = malloc((size_t)d * sizeof(int));
    int ok = 0;
    if (!u || !row || !sign || !queue) goto done;
    for (int p = 0; p < d; p++) {
        const double *A = data->bv[p];
        int k = data->bi[p], diag = -1;
        if (k != p) goto done; /* every equality must occur exactly once */
        for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) {
            if (A[(size_t)i*d+j] == 0.0) continue;
            if (i != j || diag >= 0) goto done;
            diag = i;
        }
        if (diag < 0 || u[diag] != 0.0) goto done;
        double coefficient = A[(size_t)diag*d+diag];
        if (!isfinite(coefficient)) goto done;
        double value = b[k] / coefficient;
        if (!(value > 0.0) || !isfinite(value)) goto done;
        u[diag] = sqrt(value);
        row[diag] = p;
    }
    for (int root = 0; root < d; root++) {
        if (sign[root]) continue;
        int count = 1;
        queue[0] = root;
        sign[root] = 1;
        for (int head = 0; head < count; head++) {
            int i = queue[head];
            for (int j = 0; j < d; j++) {
                if (i == j) continue;
                double cij = C[(size_t)i*d+j];
                if (!isfinite(cij) || cij != C[(size_t)j*d+i]) goto done;
                if (cij == 0.0) continue;
                int wanted = cij < 0.0 ? sign[i] : -sign[i];
                if (sign[j] == 0) {
                    sign[j] = wanted;
                    queue[count++] = j;
                } else if (sign[j] != wanted) goto done;
            }
        }
    }
    for (int i = 0; i < d; i++) u[i] *= sign[i];
    double pobj = 0.0, dobj = 0.0, pri = 0.0, dual = 0.0, bnorm = 0.0;
    for (int i = 0; i < d; i++) {
        int p = row[i], k = data->bi[p];
        size_t diag = (size_t)i*d+i;
        double coefficient = data->bv[p][diag], slack = 0.0;
        for (int j = 0; j < d; j++) {
            size_t a = (size_t)i*d+j;
            X[a] = u[i] * u[j];
            S[a] = C[a];
            if (!isfinite(X[a])) goto done;
            pobj += C[a] * X[a];
            if (i != j && C[a] != 0.0) slack += (-C[a] * u[j]) / u[i];
        }
        S[diag] = slack;
        y[k] = (C[diag] - slack) / coefficient;
        double pe = coefficient * X[diag] - b[k];
        double de = (S[diag] - C[diag]) + coefficient * y[k];
        if (!isfinite(pe) || !isfinite(de) || !isfinite(y[k])) goto done;
        pri = fmax(pri, fabs(pe));
        dual = fmax(dual, fabs(de));
        bnorm = fmax(bnorm, fabs(b[k]));
        dobj += b[k] * y[k];
    }
    double gap_scale = 1.0 + fabs(pobj) + fabs(dobj);
    if (isfinite(gap_scale) && pri / (1.0 + bnorm) <= ptol &&
        dual <= dtol && fabs(pobj - dobj) / gap_scale <= gtol)
        ok = 1;
done:
    free(u);
    free(row);
    free(sign);
    free(queue);
    return ok;
}

/* The native solve, run as it always ran; an exp/power model without PSD
 * blocks that it does NOT solve gets one more native attempt in SECANT mode
 * (augmented R_+ block, primal-dual secant scaling, common step length --
 * the three comments marked SECANT in sdp_ipm_run) before the caller hands
 * it to the tangent cuts.  A second attempt rather than a new default
 * because the measured corpus splits: the secant mode solves logistic_large
 * (status=0, rel_gap 4.7e-11; the first run stalls at 6.9e-8), but on gp1 a
 * non-strictly-complementary block (z and s both on their boundaries) is
 * handled by the Hessian-NT chain and not by the secant, which stops at
 * rel_gap 1.6e-8.  Anything the first run solves is therefore returned
 * untouched, and a failed second attempt restores the first run's outputs
 * (fallback point and fb_ok included), so the retry can only turn a failure
 * into a success.  GMB_NO_EXP_RETRY disables it; GMB_EXP_DA runs the secant
 * mode alone. */
int sdp_ipm_csr(int m, int n, const SdpCsr *Acsr, const double *b, const double *c,
            int nb, const int *dims,
            const double *const *Cbar, const SdpBlk *Abar,
            int nsoc, const int *socdims,
            const double *const *Csoc, const SdpBlk *Asoc,
            int nep, const int *ekind, const double *ealpha,
            const double *const *Cexp, const SdpBlk *Aexp,
            int max_iter, double tol, double rtol_pri, double rtol_dual, double rtol_gap,
            double near_rel,
            double *x, double *const *Xbar, double *y, double *const *Sbar,
            double *const *Zsoc, double *const *Ssoc,
            double *const *Zexp, double *const *Sexp, const double *xwarm,
            const double *ywarm, int *fb_ok)
{
    if (fb_ok) *fb_ok = 0;
    if (m < 0 || n < 0 || nb < 0 || nsoc < 0 || nep < 0) return 1;
    SdpSpData S; memset(&S, 0, sizeof S);
    if (sdp_spd_build(&S, m, n, Acsr, nb, dims, Abar, nsoc, socdims, Asoc, nep, Aexp)) {
        sdp_spd_free(&S); return 2; }
    if (n == 0 && nb == 1 && nsoc == 0 && nep == 0 && m == dims[0] &&
        max_iter > 1 && !ywarm && !getenv("GMB_SDP_HSD") &&
        sdp_fixed_diagonal(m, &S, b, Cbar[0], rtol_pri, rtol_dual, rtol_gap,
                           Xbar[0], y, Sbar[0])) {
        if (getenv("GMB_DBG")) fprintf(stderr, "  [route] fixed-diagonal PSD certificate\n");
        sdp_spd_free(&S);
        return 0;
    }
#ifdef SDP_IPM_CORRECTED
    double *ecorr = (double *)calloc((size_t)(nep > 0 ? nep : 1) * 3, sizeof(double));
    ExpConeScaleCache *escale = (ExpConeScaleCache *)calloc((size_t)(nep > 0 ? nep : 1), sizeof(ExpConeScaleCache));
    if (!ecorr || !escale) { free(ecorr); free(escale); sdp_spd_free(&S); return 2; }
#endif
#define SDP_IPM_ARGS(sec) (sec), m, n, &S, b, c, nb, dims, Cbar, nsoc, socdims, \
        Csoc, nep, ekind, ealpha, Cexp, max_iter, tol, rtol_pri, rtol_dual, rtol_gap, \
        near_rel, x, Xbar, y, Sbar, Zsoc, Ssoc, Zexp, Sexp, xwarm, ywarm, fb_ok
#ifdef SDP_IPM_CORRECTED
    int sparse_trial = 0;
#define SDP_IPM_RUN(sec) sdp_ipm_run(SDP_IPM_ARGS(sec), ecorr, escale, NULL)
#else
#define SDP_IPM_RUN(sec) sdp_ipm_run(SDP_IPM_ARGS(sec))
#endif
    /* Which engine runs first.  GMB_EXP_DA keeps its old meaning: the secant
     * engine alone.  On a model with both a SOC block and exp/power blocks the
     * secant engine is the first choice and the Hessian-NT chain is the retry:
     * measured on bench/pexp_bench (20x4, 40x8, 80x12) the secant is 18-29%
     * faster than the NT chain, and the in-class model that the retry was
     * introduced for (logistic_large, 40 PEXP + 1 RQUAD) is solved by the
     * secant, not by the chain.  The recorded counter-example, gp1, has three
     * PEXP cones and no SOC, so it is outside this class and unaffected.
     * GMB_NO_EXP_SECANT_FIRST restores the old order for measurement. */
    int da_only = getenv("GMB_EXP_DA") != NULL;
    int prefer_secant = nsoc > 0;
#ifdef SDP_IPM_CORRECTED
    prefer_secant = 1; /* This engine also handles large pure PEXP models. */
#endif
    int first = da_only ||
                (getenv("GMB_NO_EXP_SECANT_FIRST") == NULL && nep > 0 && nb == 0 && prefer_secant);
#ifdef SDP_IPM_CORRECTED
    int st = sdp_ipm_run(SDP_IPM_ARGS(first), ecorr, escale, &sparse_trial);
    if (nsoc == 0) goto free_corrector; /* Caller retries with the original engine. */
    if (st != 0 && sparse_trial) {
        if (getenv("GMB_DBG")) fprintf(stderr, "  [retry] original KKT routing after sparse status=%d\n", st);
        st = SDP_IPM_RUN(first);
    }
#else
    int st = SDP_IPM_RUN(first);
#endif
    if (st != 0 && !da_only && nep > 0 && nb == 0 && !getenv("GMB_NO_EXP_RETRY")) {
        size_t ns = (size_t)n + (size_t)m + 6 * (size_t)nep, o = 0;
        for (int i = 0; i < nsoc; i++) ns += 2 * (size_t)socdims[i];
        double *save = (double *)malloc(ns * sizeof(double));
        if (save) {
            int fb0 = fb_ok ? *fb_ok : 0;
#define SDP_CP(p, cnt, out) do { size_t k_ = (size_t)(cnt);                                   \
            if (out) memcpy(save + o, (p), k_ * sizeof(double));                               \
            else memcpy((p), save + o, k_ * sizeof(double)); \
            o += k_; } while (0)
#define SDP_ALL(out) do { o = 0; SDP_CP(x, n, out); SDP_CP(y, m, out);                       \
            for (int i = 0; i < nsoc; i++) { SDP_CP(Zsoc[i], socdims[i], out); SDP_CP(Ssoc[i], socdims[i], out); } \
            for (int i = 0; i < nep; i++) { SDP_CP(Zexp[i], 3, out); SDP_CP(Sexp[i], 3, out); } } while (0)
            SDP_ALL(1);
            if (getenv("GMB_DBG")) fprintf(stderr, "  [retry] exp/power %s mode after status=%d\n",
                                          first ? "Hessian-NT" : "secant", st);
            if (SDP_IPM_RUN(first ? 0 : 1) == 0) st = 0;
            else { SDP_ALL(0); if (fb_ok) *fb_ok = fb0; }
#undef SDP_ALL
#undef SDP_CP
            free(save);
        }
    }
#undef SDP_IPM_RUN
#undef SDP_IPM_ARGS
#ifdef SDP_IPM_CORRECTED
free_corrector:
    free(ecorr);
    free(escale);
#endif
    sdp_spd_free(&S);
    return st;
}

/* The block lists of one m x nblk table of the dense entry point (a NULL
 * entry is a block the row does not touch).  0 ok, 1 out of memory. */
static int sdp_tab_blk(int m, int nblk, const double *const *tab, SdpBlk *B,
                       int **op, int **orow, const double ***oval) {
    size_t tot = 0;
    for (size_t q = 0; q < (size_t)m * (size_t)nblk; q++) if (tab && tab[q]) tot++;
    int *p = (int *)malloc(((size_t)nblk + 1) * sizeof(int));
    int *row = (int *)malloc((tot > 0 ? tot : 1) * sizeof(int));
    const double **val = (const double **)malloc((tot > 0 ? tot : 1) * sizeof(double *));
    if (!p || !row || !val) { free(p); free(row); free(val); return 1; }
    int nz = 0;
    for (int j = 0; j < nblk; j++) {
        p[j] = nz;
        for (int k = 0; k < m; k++) { const double *d = tab ? tab[(size_t)k * nblk + j] : NULL;
            if (d) { row[nz] = k; val[nz] = d; nz++; } }
    }
    p[nblk] = nz;
    B->p = p; B->row = row; B->val = val;
    *op = p; *orow = row; *oval = val;
    return 0;
}

/* Dense entry point: A (m x n, row-major) is converted to compressed rows
 * (zeros dropped, columns ascending), the m x nblk tables to block lists, and
 * both are handed to sdp_ipm_csr. */
int sdp_ipm(int m, int n, const double *A, const double *b, const double *c,
            int nb, const int *dims,
            const double *const *Cbar, const double *const *Abar,
            int nsoc, const int *socdims,
            const double *const *Csoc, const double *const *Asoc,
            int nep, const int *ekind, const double *ealpha,
            const double *const *Cexp, const double *const *Aexp,
            int max_iter, double tol, double rtol_pri, double rtol_dual, double rtol_gap,
            double near_rel,
            double *x, double *const *Xbar, double *y, double *const *Sbar,
            double *const *Zsoc, double *const *Ssoc,
            double *const *Zexp, double *const *Sexp, const double *xwarm,
            const double *ywarm, int *fb_ok)
{
    if (fb_ok) *fb_ok = 0;
    if (m < 0 || n < 0) return 1;
    size_t nz = 0;
    if (A) for (size_t q = 0; q < (size_t)m * (size_t)n; q++) if (A[q] != 0.0) nz++;
    int *rp = (int *)malloc(((size_t)m + 1) * sizeof(int));
    int *ci = (int *)malloc((nz > 0 ? nz : 1) * sizeof(int));
    double *v = (double *)malloc((nz > 0 ? nz : 1) * sizeof(double));
    if (!rp || !ci || !v) { free(rp); free(ci); free(v); return 2; }
    size_t q = 0;
    for (int k = 0; k < m; k++) {
        rp[k] = (int)q;
        if (A) for (int i = 0; i < n; i++) { double a = A[(size_t)k * n + i];
            if (a != 0.0) { ci[q] = i; v[q] = a; q++; } }
    }
    rp[m] = (int)q;
    SdpCsr Ac = { rp, ci, v };
    SdpBlk Bb, Bs, Be;
    int *p1 = NULL, *r1 = NULL, *p2 = NULL, *r2 = NULL, *p3 = NULL, *r3 = NULL;
    const double **v1 = NULL, **v2 = NULL, **v3 = NULL;
    int st = 2;
    if (!sdp_tab_blk(m, nb, Abar, &Bb, &p1, &r1, &v1) && !sdp_tab_blk(m, nsoc, Asoc, &Bs, &p2, &r2, &v2) &&
        !sdp_tab_blk(m, nep, Aexp, &Be, &p3, &r3, &v3))
        st = sdp_ipm_csr(m, n, &Ac, b, c, nb, dims, Cbar, &Bb, nsoc, socdims, Csoc, &Bs,
                         nep, ekind, ealpha, Cexp, &Be, max_iter, tol, rtol_pri, rtol_dual, rtol_gap,
                         near_rel, x, Xbar, y, Sbar, Zsoc, Ssoc, Zexp, Sexp, xwarm, ywarm, fb_ok);
    free(rp); free(ci); free(v);
    free(p1); free(r1); free(v1); free(p2); free(r2); free(v2); free(p3); free(r3); free(v3);
    return st;
}
