# PrimalSolver - a convex optimization solver in C99 (LP/QP/SOCP/SDP/exp-power/MIP).
# Copyright 2026 Gaetano Minardi
# SPDX-License-Identifier: Apache-2.0
# 
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License.  A copy of the License
# is in the repository root (LICENSE) and at
# 
#     http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.  See the
# License for the specific language governing permissions and limitations
# under the License.

# Makefile - PrimalSolver
# All build artifacts (objects, binaries, compiled samples) go into out/,
# which is gitignored. Never write binaries into the repo root or examples/.
CC      = gcc
AR      = ar
CFLAGS  = -std=c99 -Wall -Wextra -pedantic -O2
LDLIBS  = -lm

OUT     = out
HEADERS = primal.h linalg.h stdform.h simplex.h ipm.h socp.h conic_matrix.h sdp.h expcone.h \
          mpsio.h cbf.h scaling.h presolve.h primal_priv.h \
          expcone_corrector.h sdp_corrected.h sdp_progress.h
PRIMAL_OBJS = primal_core.o primal_put.o primal_qcon.o primal_vartype.o \
          primal_get.o primal_names.o primal_meta.o primal_solution.o \
          primal_afe.o primal_djc.o primal_bar.o primal_sdptask.o primal_gp.o primal_exp_hinge.o primal_power_reduce.o \
          primal_mip.o primal_mip_opt.o primal_mip_cover.o primal_mip_minimax.o primal_mip_plan.o primal_mip_batch.o primal_mip_exp_enum.o primal_mip_gate.o primal_mip_logdet.o primal_mip_partition.o primal_mip_portfolio.o primal_mip_psd_select.o \
          primal_conicopt.o primal_quad.o \
          primal_solio.o primal_std.o primal_verdict.o primal_optimize.o \
          primal_misc.o primal_info.o
OBJS    = $(addprefix $(OUT)/,linalg.o stdform.o simplex.o ipm.o socp.o conic_matrix.o sdp.o sdp_corrected.o \
          expcone.o expcone_corrector.o mpsio.o cbf.o scaling.o presolve.o $(PRIMAL_OBJS))
LIB_A   = $(OUT)/libprimal.a

all: $(OUT)/example_lp $(OUT)/run_tests $(OUT)/primal

lib: $(LIB_A)

# Shared library for the language bindings: the Julia package loads it through
# `PrimalSolver_jll` (a development checkout overrides that path with the
# JLLWrappers preference `libprimal_path`, see julia/README.md) and the Python
# wheel links it for ctypes.  Separate from the archive on purpose: these
# sources are compiled a second time with -fPIC, so the executables above never
# pay for position-independent code.
SHLIBEXT = $(if $(filter Darwin,$(shell uname -s)),dylib,$(if $(findstring MINGW,$(shell uname -s)),dll,so))
SHLIB    = $(OUT)/libprimal.$(SHLIBEXT)

shared: $(SHLIB)

$(SHLIB): $(LIBSRCS) $(HEADERS) | $(OUT)
	$(CC) $(CFLAGS) -fPIC -shared -o $@ $(LIBSRCS) $(LDLIBS) -pthread

$(OUT):
	mkdir -p $(OUT)

$(OUT)/examples/c: | $(OUT)
	mkdir -p $@

$(OUT)/%.o: %.c $(HEADERS) | $(OUT)
	$(CC) $(CFLAGS) -c $< -o $@

$(OUT)/sdp_corrected.o $(OUT)/san/sdp_corrected.o: sdp.c

$(OUT)/example_lp: example_lp.c $(OBJS)
	$(CC) $(CFLAGS) -o $@ example_lp.c $(OBJS) $(LDLIBS)

# Command-line front end (issue #24).  The binary has its own main(); the test
# runner links the same source with -DPRIMAL_NO_MAIN so a T<n> can drive
# primal_main() without exec.
$(OUT)/primal: primal.c $(LIB_A) | $(OUT)
	$(CC) $(CFLAGS) -I. -o $@ primal.c $(LIB_A) $(LDLIBS)

# Solve every model file under examples/lp/ with the CLI (its own output check).
.PHONY: run-examples
run-examples: $(OUT)/primal
	@for f in examples/lp/*.lp examples/lp/*.opf examples/lp/*.cbf; do echo "== $$f =="; ./$(OUT)/primal $$f --brief || exit 1; done

$(OUT)/primal_cli.o: primal.c $(HEADERS) | $(OUT)
	$(CC) $(CFLAGS) -DPRIMAL_NO_MAIN -c $< -o $@

$(OUT)/run_tests: test_primal.c $(OBJS) $(OUT)/primal_cli.o
	$(CC) $(CFLAGS) -o $@ test_primal.c $(OBJS) $(OUT)/primal_cli.o $(LDLIBS)

test: $(OUT)/run_tests
	./$(OUT)/run_tests

example: $(OUT)/example_lp
	./$(OUT)/example_lp

# ---- sanitizer (ASan+UBSan): objects and binaries under out/san/ ----
SANFLAGS = -std=c99 -Wall -Wextra -pedantic -O2 -g -fno-omit-frame-pointer
SAN      = -fsanitize=address,undefined
SANOBJS  = $(addprefix $(OUT)/san/,linalg.o stdform.o simplex.o ipm.o socp.o conic_matrix.o \
            sdp.o sdp_corrected.o expcone.o expcone_corrector.o mpsio.o cbf.o scaling.o presolve.o $(PRIMAL_OBJS))
SAN_SAMPLES = examples/c/logistic_large.c examples/c/market_impact.c \
           examples/c/cvx_regression.c examples/c/maxcut_sdp.c examples/c/socp_robust.c \
           examples/c/lp_large.c examples/c/portfolio_mgmt.c \
           examples/c/logistic.c examples/c/sdo2.c \
           examples/c/qcqo1.c

$(OUT)/san:
	mkdir -p $(OUT)/san

$(OUT)/san/examples/c: | $(OUT)/san
	mkdir -p $@

$(OUT)/san/%.o: %.c $(HEADERS) | $(OUT)/san
	$(CC) $(SANFLAGS) $(SAN) -c $< -o $@

# test_primal.c calls primal_main, which lives in primal.c and is guarded by
# -DPRIMAL_NO_MAIN (the same object $(OUT)/primal_cli.o is for the plain build).
# Without it the sanitized suite never linked: ld: symbol(s) not found, so every
# `make sanitize` since the split stopped at the link and the run never happened.
$(OUT)/san/primal_cli.o: primal.c $(HEADERS) | $(OUT)/san
	$(CC) $(SANFLAGS) $(SAN) -DPRIMAL_NO_MAIN -c $< -o $@

$(OUT)/san/run_tests: test_primal.c $(SANOBJS) $(OUT)/san/primal_cli.o | $(OUT)/san
	$(CC) $(SANFLAGS) $(SAN) -o $@ test_primal.c $(SANOBJS) $(OUT)/san/primal_cli.o $(LDLIBS)

# The leak check does not exist on macOS ("LeakSanitizer is not supported"):
# ASAN_OPTIONS=detect_leaks=0 is required or the process aborts at exit.
sanitize: $(OUT)/san/run_tests
	ASAN_OPTIONS=detect_leaks=0 ./$(OUT)/san/run_tests

sanitize-samples: $(SANOBJS) | $(OUT)/san/examples/c
	@for f in $(SAN_SAMPLES); do \
	  b=$$(basename $$f .c); \
	  $(CC) $(SANFLAGS) $(SAN) -I. -o $(OUT)/san/examples/c/$$b $$f $(SANOBJS) $(LDLIBS) || exit 1; \
	  ASAN_OPTIONS=detect_leaks=0 $(OUT)/san/examples/c/$$b || { echo "SANITIZE FAIL: $$b"; exit 1; }; \
	  echo "  sanitize ok: $$b"; \
	done

# ---- fuzz (deterministic randomized cross-validation) ----
$(OUT)/fuzz: bench/fuzz.c $(OBJS) | $(OUT)
	$(CC) $(CFLAGS) -I. -o $@ bench/fuzz.c $(OBJS) $(LDLIBS)

fuzz: $(OUT)/fuzz
	./$(OUT)/fuzz

$(OUT)/san/fuzz: bench/fuzz.c $(SANOBJS) | $(OUT)/san
	$(CC) $(SANFLAGS) $(SAN) -I. -o $@ bench/fuzz.c $(SANOBJS) $(LDLIBS)

sanitize-fuzz: $(OUT)/san/fuzz
	ASAN_OPTIONS=detect_leaks=0 ./$(OUT)/san/fuzz

clean:
	rm -rf $(OUT)

.PHONY: all lib shared test example clean sanitize sanitize-samples fuzz sanitize-fuzz

# ---- samples ----
# mosek_comparison/: ports of public MOSEK examples (matching optimal values)
# examples/c/ (root):   larger, more complex examples that stress scaling
MOSEK_SAMPLES = lo1 qo1 mi1 sched sdo1 ceo1 pow1 hello lo2 pinfeas mil1 milo1 acc1_max \
          mioinfeas1 portfolio_1 portfolio_2 sdo2 logistic response cqo1 \
          qcqo1 callback solvebasis sos1 sos2 mil2 portfolio_3 portfolio_5 \
          mioinitsol mico1 portfolio_4 portfolio_6 nearestcorrelation \
          sensitivity acc1 djc1 simple solvelinear reoptimization parameters \
          solutionquality feasrepairex1 gp1 sdo_lmi dual_sdo_l1 \
          sparsecholesky concurrent1 parallel
COMPLEX_SAMPLES = transport assignment knapsack facility portfolio_large \
          network_flow socp_robust maxcut_sdp logistic_large cvx_regression \
          lp_large lp_ineq_large qp_sparse barqcqp max_volume_cuboid \
          unit_commitment sinr_balancing truss_design max_flow_min_cut \
          sos_m1_certificate lyapunov_roa secure_ee_sdma logcontrast_lasso \
          quantum_separability lovasz_theta min_enclosing_ball \
          binary_quadratic exact_cover pwl_convex equilibrium dist_robust \
          facility_location wasserstein mle_density rank_one kmeans \
          filter_design f_sparc hard_uncertain diet nesting_dotted_board eco_driving_qp gate_sizing_gp lp_mincut poly_date limit_analysis_dp lmi_lyapunov transformer_design surface_cycles gp_toolbox min_circle welzl steering_robustness bounded_real_lmi primal_svm sudoku total_variation lownerjohn_ellipsoid tsp lpt qcqp_sdo_relaxation mpc_linear secure_beamforming
FINANCE_SAMPLES = markowitz_conic cvar_portfolio risk_parity market_impact \
          regression_ls regression_regularized portfolio_mgmt \
          transaction_cost lsq_pos lsq_l1_penalty risk_budgeting_ls sharpe_ratio sharpe_ratio_sectors factor_model robust_cvar risk_budgeting \
          option_pricing cardinality_portfolio mean_cvar multi_period index_tracking \
          omf_ex410 omf_ex217 omf_bb omf_qp_grg omf_ex2001 omf_ex25 omf_dedication omf_ex21 omf_ex312 omf_financing omf_mvo omf_bl omf_workforce omf_ex411 omf_ex118 \
          omf_capital omf_appendix_d omf_duality omf_ex207 omf_nearestcorr \
          big_portfolio evar_portfolio market_neutral
# books/: exercises taken from the optimization books (AiMathWiki 09-Mosek)
BOOK_SAMPLES = intlo_simplex intlo_bigm intlo_transport hdb_kkt \
          boyd_lp_unique boyd_qp_box boyd_qp_box2 boyd_l1 boyd_detector \
          pca_alloc oa_feed npo_lad npo_minimax pca_cashflow \
          boyd_corr_sdp lmco_lovasz
SAMPLES = $(MOSEK_SAMPLES) $(COMPLEX_SAMPLES) $(FINANCE_SAMPLES) $(BOOK_SAMPLES)
LIBSRCS = linalg.c stdform.c simplex.c ipm.c socp.c conic_matrix.c sdp.c sdp_corrected.c expcone.c expcone_corrector.c mpsio.c cbf.c scaling.c presolve.c \
          primal_core.c primal_put.c primal_qcon.c primal_vartype.c primal_get.c primal_names.c \
          primal_meta.c primal_solution.c primal_afe.c primal_djc.c primal_bar.c primal_sdptask.c primal_gp.c primal_exp_hinge.c primal_power_reduce.c \
          primal_mip.c primal_mip_opt.c primal_mip_cover.c primal_mip_minimax.c primal_mip_plan.c primal_mip_batch.c primal_mip_exp_enum.c primal_mip_gate.c primal_mip_logdet.c primal_mip_partition.c primal_mip_portfolio.c primal_mip_psd_select.c \
          primal_conicopt.c primal_quad.c primal_solio.c primal_std.c \
          primal_verdict.c primal_optimize.c primal_misc.c primal_info.c

samples: $(LIB_A) $(MOSEK_SAMPLES:%=$(OUT)/examples/c/%) $(COMPLEX_SAMPLES:%=$(OUT)/examples/c/%) $(FINANCE_SAMPLES:%=$(OUT)/examples/c/%) $(BOOK_SAMPLES:%=$(OUT)/examples/c/%)

# Archive the library once and link each sample against it. Compiling $(LIBSRCS)
# per sample meant 171 x 34 = 5814 compilations instead of 33 + 171, and it made
# every sample depend on every library source: touching one .c invalidated the
# whole corpus (issue #5). The objects are exactly the ones `lib` already builds,
# so there is no second way to compile the library.
$(LIB_A): $(OBJS)
	rm -f $@
	$(AR) rcs $@ $(OBJS)

# The samples print their own checks (residuals, eigenvalues, objective sums)
# to many digits: without -ffp-contract=off a compiler that fuses a*b+c into one
# FMA (clang does by default) prints different last digits than one that does
# not (gcc -std=c99), so the same sample gave a different output per compiler.
# The library itself is unaffected: only the sample sources get the flag.
SAMPLE_CFLAGS = $(CFLAGS) -ffp-contract=off

$(MOSEK_SAMPLES:%=$(OUT)/examples/c/%): $(OUT)/examples/c/%: examples/c/%.c $(LIB_A) | $(OUT)/examples/c
	$(CC) $(SAMPLE_CFLAGS) -I. $< $(LIB_A) $(LDLIBS) -o $@

$(COMPLEX_SAMPLES:%=$(OUT)/examples/c/%): $(OUT)/examples/c/%: examples/c/%.c $(LIB_A) | $(OUT)/examples/c
	$(CC) $(SAMPLE_CFLAGS) -I. $< $(LIB_A) $(LDLIBS) -o $@

$(FINANCE_SAMPLES:%=$(OUT)/examples/c/%): $(OUT)/examples/c/%: examples/c/%.c $(LIB_A) | $(OUT)/examples/c
	$(CC) $(SAMPLE_CFLAGS) -I. $< $(LIB_A) $(LDLIBS) -o $@

$(BOOK_SAMPLES:%=$(OUT)/examples/c/%): $(OUT)/examples/c/%: examples/c/%.c $(LIB_A) | $(OUT)/examples/c
	$(CC) $(SAMPLE_CFLAGS) -I. $< $(LIB_A) $(LDLIBS) -o $@

.PHONY: run-samples
run-samples: samples
	@for s in $(SAMPLES); do echo "== $$s =="; ./$(OUT)/examples/c/$$s || exit 1; done

# ---- benchmark harness (see bench/) ----
bench: $(OUT)/bench/solve_mps $(OUT)/bench/conic_bench $(OUT)/bench/expcone_route_probe $(OUT)/bench/expcone_ipm_probe $(OUT)/bench/sdp_sweep $(OUT)/bench/kkt_scale $(OUT)/bench/pexp_bench $(OUT)/bench/pexp_matrix

$(OUT)/bench/sdp_sweep: bench/sdp_sweep.c $(LIB_A) | $(OUT)
	mkdir -p $(OUT)/bench
	$(CC) $(CFLAGS) -I. bench/sdp_sweep.c $(LIB_A) $(LDLIBS) -o $@

$(OUT)/bench/kkt_scale: bench/kkt_scale.c $(LIB_A) | $(OUT)
	mkdir -p $(OUT)/bench
	$(CC) $(CFLAGS) -I. bench/kkt_scale.c $(LIB_A) $(LDLIBS) -o $@

$(OUT)/bench/solve_mps: bench/solve_mps.c $(LIB_A) | $(OUT)
	mkdir -p $(OUT)/bench
	$(CC) $(CFLAGS) -I. bench/solve_mps.c $(LIB_A) $(LDLIBS) -o $@

$(OUT)/bench/conic_bench: bench/conic_bench.c $(LIB_A) | $(OUT)
	mkdir -p $(OUT)/bench
	$(CC) $(CFLAGS) -I. bench/conic_bench.c $(LIB_A) $(LDLIBS) -o $@

$(OUT)/bench/expcone_route_probe: bench/expcone_route_probe.c $(LIB_A) | $(OUT)
	mkdir -p $(OUT)/bench
	$(CC) $(CFLAGS) -I. bench/expcone_route_probe.c $(LIB_A) $(LDLIBS) -o $@

$(OUT)/bench/expcone_ipm_probe: bench/expcone_ipm_probe.c $(LIB_A) | $(OUT)
	mkdir -p $(OUT)/bench
	$(CC) $(CFLAGS) -I. bench/expcone_ipm_probe.c $(LIB_A) $(LDLIBS) -o $@

$(OUT)/bench/pexp_bench: bench/pexp_bench.c $(LIB_A) | $(OUT)
	mkdir -p $(OUT)/bench
	$(CC) $(CFLAGS) -I. bench/pexp_bench.c $(LIB_A) $(LDLIBS) -o $@

$(OUT)/bench/pexp_matrix: bench/pexp_matrix.c $(LIB_A) | $(OUT)
	mkdir -p $(OUT)/bench
	$(CC) $(CFLAGS) -I. bench/pexp_matrix.c $(LIB_A) $(LDLIBS) -o $@

.PHONY: bench

# --- benchmark aggregation -------------------------------------------------
# bench/bench_all.py takes ONE run per cell, which cannot resolve a change of a
# few percent: the aggregation itself moves 5-13% between 3 and 5 runs, and on a
# second aggregation of the SAME build the LP/QP/MILP families move by 10-40%.
# tools/bench_repeat.py runs it N times, medians every cell, verifies the
# objectives are identical across runs, and compares two tables per family.
#
#   make bench-repeat                        # median of 5, table to stdout
#   make bench-repeat RUNS=9 COMPARE=old.md
#
# Run it with the interpreter that has numpy/scipy and the reference solvers,
# not the default python3 (see README "Benchmark table").
PYTHON   ?= python3
BENCH_RUNS   ?= 5
.PHONY: bench-repeat
bench-repeat: bench
	$(PYTHON) tools/bench_repeat.py --runs $(BENCH_RUNS) \
	    $(if $(COMPARE),--compare $(COMPARE),) $(if $(OUT_MD),--out $(OUT_MD),)
