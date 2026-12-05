#include "mex.h"
#include "../native_task.hpp"

#include <algorithm>
#include <climits>
#include <numeric>
#include <vector>

namespace {
using primal_integration::bound_key;
using primal_integration::check;

struct SparseMatrix {
    explicit SparseMatrix(const mxArray* array) {
        if (!mxIsSparse(array) || !mxIsDouble(array) || mxIsComplex(array) ||
            mxGetM(array) > INT_MAX || mxGetN(array) > INT_MAX)
            throw std::runtime_error("Expected a real sparse matrix with 32-bit dimensions");
        rows = static_cast<int>(mxGetM(array));
        cols = static_cast<int>(mxGetN(array));
        values = mxGetPr(array);
        indices = mxGetIr(array);
        starts = mxGetJc(array);
    }
    int rows, cols;
    const double* values;
    const mwIndex* indices;
    const mwIndex* starts;
};

const mxArray* field(const mxArray* record, const char* name) {
    const mxArray* array = mxGetField(record, 0, name);
    if (!array) throw std::runtime_error(std::string("Missing field ") + name);
    return array;
}

std::vector<double> vector_field(const mxArray* record, const char* name) {
    const auto* array = field(record, name);
    if (!mxIsDouble(array) || mxIsComplex(array) || mxIsSparse(array))
        throw std::runtime_error(std::string("Expected a real dense vector for ") + name);
    auto count = mxGetNumberOfElements(array);
    if (!count) return {};
    return {mxGetPr(array), mxGetPr(array) + count};
}

int count_value(double value) {
    if (!std::isfinite(value) || value < 0 || value > INT_MAX || std::floor(value) != value)
        throw std::runtime_error("Invalid cone dimension or variable index");
    return static_cast<int>(value);
}

struct Row {
    double rhs = 0.0;
    std::vector<int> columns;
    std::vector<double> values;
};

void add_row(PRIMALtask_t task, int index, const Row& row, PRIMALboundkeye key) {
    check(PRIMAL_putconbound(task, index, key, row.rhs, row.rhs), "PRIMAL_putconbound");
}

void load_quadratic(PRIMALtask_t task, const SparseMatrix& q, int variables) {
    if (q.rows != variables || q.cols != variables)
        throw std::runtime_error("Quadratic objective dimensions do not match the variables");
    std::vector<int> irow, jcol;
    std::vector<double> values;
    for (int j = 0; j < q.cols; ++j) {
        for (auto k = q.starts[j]; k < q.starts[j + 1]; ++k) {
            int i = static_cast<int>(q.indices[k]);
            if (i == j) {
                irow.push_back(i);
                jcol.push_back(j);
                values.push_back(2 * q.values[k]);
            } else {
                // x'Qx depends on the symmetric part, even if Q stores just one triangle.
                irow.push_back(std::max(i, j));
                jcol.push_back(std::min(i, j));
                values.push_back(q.values[k]);
            }
        }
    }
    if (!values.empty())
        check(PRIMAL_putqobj(task, count_value(static_cast<double>(values.size())), irow.data(),
                            jcol.data(), values.data()), "PRIMAL_putqobj");
}

void solve(const mxArray* data, mxArray* out[]) {
    const SparseMatrix f(field(data, "F"));
    const auto c = vector_field(data, "c"), lo = vector_field(data, "lower");
    const auto hi = vector_field(data, "upper"), types = vector_field(data, "integer");
    const auto cones = vector_field(data, "soc"), bars = vector_field(data, "psd");
    const int variables = f.cols - 1;
    const int equalities = count_value(mxGetScalar(field(data, "equalities")));
    const int inequalities = count_value(mxGetScalar(field(data, "inequalities")));
    if (variables < 0 || c.size() != static_cast<size_t>(variables) ||
        lo.size() != c.size() || hi.size() != c.size() || types.size() != c.size())
        throw std::runtime_error("Variable dimensions do not match F_struc");

    long long linear_rows = static_cast<long long>(equalities) + inequalities;
    long long soc_rows = 0, full_rows, native_rows;
    for (double size : cones) {
        int dim = count_value(size);
        if (dim < 2) throw std::runtime_error("Invalid second-order cone dimension");
        soc_rows += dim;
    }
    full_rows = native_rows = linear_rows + soc_rows;
    for (double size : bars) {
        long long dim = count_value(size);
        if (dim == 0) throw std::runtime_error("Invalid semidefinite cone dimension");
        full_rows += dim * dim;
        native_rows += dim * (dim + 1) / 2;
        if (full_rows > f.rows) throw std::runtime_error("Invalid semidefinite block layout");
    }
    if (full_rows != f.rows || variables + soc_rows > INT_MAX)
        throw std::runtime_error("Unsupported cone blocks or inconsistent F_struc dimensions");

    primal_integration::Task owner;
    auto task = owner.get();
    check(PRIMAL_appendvars(task, variables + static_cast<int>(soc_rows)), "PRIMAL_appendvars");
    check(PRIMAL_appendcons(task, static_cast<int>(native_rows)), "PRIMAL_appendcons");
    check(PRIMAL_putcfix(task, mxGetScalar(field(data, "constant"))), "PRIMAL_putcfix");
    bool integer = false;
    for (int j = 0; j < variables; ++j) {
        check(PRIMAL_putvarbound(task, j, bound_key(lo[j], hi[j]), lo[j], hi[j]),
              "PRIMAL_putvarbound");
        if (types[j] != 0) {
            check(PRIMAL_putvartype(task, j, PRIMAL_VAR_TYPE_INT), "PRIMAL_putvartype");
            integer = true;
        }
        if (c[j] != 0) check(PRIMAL_putcj(task, j, c[j]), "PRIMAL_putcj");
    }
    load_quadratic(task, SparseMatrix(field(data, "Q")), variables);

    std::vector<Row> rows(f.rows);
    for (auto k = f.starts[0]; k < f.starts[1]; ++k) rows[f.indices[k]].rhs = f.values[k];
    if (!bars.empty()) {
        const auto first_psd_row = static_cast<mwIndex>(linear_rows + soc_rows);
        for (int j = 0; j < variables; ++j) {
            for (auto k = f.starts[j + 1]; k < f.starts[j + 2]; ++k) {
                if (f.indices[k] < first_psd_row) continue;
                auto& row = rows[f.indices[k]];
                row.columns.push_back(j);
                row.values.push_back(f.values[k]);
            }
        }
    }
    std::vector<int> native_index(f.rows, -1);
    for (int i = 0; i < linear_rows; ++i) {
        native_index[i] = i;
        add_row(task, i, rows[i], i < equalities ? PRIMAL_BK_FX : PRIMAL_BK_UP);
    }

    int source = static_cast<int>(linear_rows), slack = variables;
    for (double size : cones) {
        const int dim = static_cast<int>(size);
        std::vector<int> members(dim);
        std::iota(members.begin(), members.end(), slack);
        for (int j = 0; j < dim; ++j, ++source) {
            native_index[source] = source;
            const double one = 1.0;
            check(PRIMAL_putacol(task, members[j], 1, &source, &one), "PRIMAL_putacol");
            add_row(task, source, rows[source], PRIMAL_BK_FX);
        }
        check(PRIMAL_appendcone(task, PRIMAL_CT_QUAD, 0.0, dim, members.data()), "PRIMAL_appendcone");
        slack += dim;
    }
    const int scalar_rows = source;
    int native = source, bar = 0;
    for (double size : bars) {
        const int dim = static_cast<int>(size);
        check(PRIMAL_appendbarvars(task, 1, &dim), "PRIMAL_appendbarvars");
        for (int j = 0; j < dim; ++j) {
            for (int i = j; i < dim; ++i, ++native) {
                const auto& row = rows[source + j * dim + i];
                const auto& transpose = rows[source + i * dim + j];
                if (row.rhs != transpose.rhs || row.columns != transpose.columns ||
                    row.values != transpose.values)
                    throw std::runtime_error("YALMIP PSD expression must be symmetric");
                native_index[source + j * dim + i] = native;
                add_row(task, native, row, PRIMAL_BK_FX);
                const double selector = i == j ? 1.0 : 0.5;
                const double weight = 1.0;
                int matrix;
                check(PRIMAL_appendsparsesymmat(task, dim, 1, &i, &j, &selector, &matrix),
                      "PRIMAL_appendsparsesymmat");
                check(PRIMAL_putbaraij(task, native, bar, 1, &matrix, &weight), "PRIMAL_putbaraij");
            }
        }
        source += dim * dim;
        ++bar;
    }

    // F is already sparse CSC. Only the index remapping and the sign change
    // are needed when loading columns, including the selected PSD triangle.
    std::vector<int> positions;
    std::vector<double> coefficients;
    for (int j = 0; j < variables; ++j) {
        positions.clear();
        coefficients.clear();
        for (auto k = f.starts[j + 1]; k < f.starts[j + 2]; ++k) {
            int index = native_index[f.indices[k]];
            if (index < 0) continue;
            positions.push_back(index);
            coefficients.push_back(-f.values[k]);
        }
        if (!positions.empty())
            check(PRIMAL_putacol(task, j, static_cast<int>(positions.size()), positions.data(),
                                coefficients.data()), "PRIMAL_putacol");
    }

    auto rc = PRIMAL_optimize(task);
    PRIMALsolt which = integer ? PRIMAL_SOL_ITG : PRIMAL_SOL_ITR;
    PRIMALsolstae status = PRIMAL_SOL_STA_UNKNOWN;
    PRIMAL_getsolsta(task, which, &status);
    const bool optimal = status == PRIMAL_SOL_STA_OPTIMAL || status == PRIMAL_SOL_STA_INTEGER_OPTIMAL;
    const bool point = optimal || status == PRIMAL_SOL_STA_PRIM_FEAS;
    const bool dual = !integer && optimal;
    std::vector<double> x(point ? variables : 0), y(dual ? f.rows : 0);
    if (!x.empty()) check(PRIMAL_getxxslice(task, which, 0, variables, x.data()), "PRIMAL_getxxslice");
    if (dual && scalar_rows)
        check(PRIMAL_getyslice(task, which, 0, scalar_rows, y.data()), "PRIMAL_getyslice");
    if (dual) {
        int offset = scalar_rows;
        for (size_t j = 0; j < bars.size(); ++j) {
            int dim = static_cast<int>(bars[j]);
            // PRIMAL returns a symmetric dense matrix, so its row-major values also
            // represent the same matrix in YALMIP's column-major order.
            check(PRIMAL_getbarsj(task, which, static_cast<int>(j), y.data() + offset), "PRIMAL_getbarsj");
            offset += dim * dim;
        }
    }

    int problem = 4;
    if (optimal) problem = 0;
    else if (rc == PRIMAL_RES_ERR_INFEASIBLE) problem = 1;
    else if (rc == PRIMAL_RES_ERR_UNBOUNDED) problem = 2;
    else if (rc == PRIMAL_RES_TRM_MAX_ITER || rc == PRIMAL_RES_TRM_MAX_TIME) problem = 3;
    out[0] = mxCreateDoubleMatrix(x.size(), 1, mxREAL);
    out[1] = mxCreateDoubleMatrix(y.size(), 1, mxREAL);
    if (!x.empty()) std::copy(x.begin(), x.end(), mxGetPr(out[0]));
    if (!y.empty()) std::copy(y.begin(), y.end(), mxGetPr(out[1]));
    out[2] = mxCreateDoubleScalar(problem);
    out[3] = mxCreateDoubleScalar(rc);
}
} // namespace

void mexFunction(int nlhs, mxArray* out[], int nrhs, const mxArray* in[]) {
    if (nlhs != 4 || nrhs != 1 || !mxIsStruct(in[0]) || mxGetNumberOfElements(in[0]) != 1)
        mexErrMsgIdAndTxt("Primal:Usage", "Use [x, y, problem, rc] = primal_mex(model)");
    try {
        solve(in[0], out);
    } catch (const std::exception& error) {
        mexErrMsgIdAndTxt("Primal:Native", "%s", error.what());
    }
}
