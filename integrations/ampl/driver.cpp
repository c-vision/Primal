#include "../native_task.hpp"

#include <cfloat>
#include <limits>

#include "mp/backend-app.h"
#include "mp/backend-mip.h"
#include "mp/backend-to-model-api.h"
#include "mp/flat/backend_flat.h"
#include "mp/flat/model_api_connect.h"
#include "mp/flat/redef/MIP/converter_mip.h"

#include <vector>

namespace mp {
namespace {
using primal_integration::bound_key;
using primal_integration::check;

struct Model {
    PRIMALtask_t task = nullptr;
    int variables = 0;
    int native_variables = 0;
    int native_rows = 0;
    std::vector<int> algebraic_rows;
    bool conic_or_quadratic = false;
    bool integer = false;
    bool contradictory_bounds = false;
};

struct SharedModel { Model* model = nullptr; };
using Connector = Backend2ModelAPIConnector<SharedModel>;

class PrimalModelAPI : public Connector, public EnvKeeper, public BasicFlatModelAPI {
    using BaseModelAPI = BasicFlatModelAPI;

public:
    explicit PrimalModelAPI(Env& env) : EnvKeeper(env) {}
    static const char* GetTypeName() { return "PrimalModelAPI"; }
    static int AcceptsQuadObj() { return 1; }

    void AddVariables(const VarArrayDef& vars) {
        check(PRIMAL_appendvars(model->task, vars.size()), "PRIMAL_appendvars");
        columns_.resize(vars.size());
        for (int i = 0; i < vars.size(); ++i) {
            double lo = vars.plb()[i], hi = vars.pub()[i];
            if (lo > hi) {
                model->contradictory_bounds = true;
                continue;
            }
            check(PRIMAL_putvarbound(model->task, i, bound_key(lo, hi), lo, hi), "PRIMAL_putvarbound");
            if (vars.ptype()[i] == var::Type::INTEGER) {
                check(PRIMAL_putvartype(model->task, i, PRIMAL_VAR_TYPE_INT),
                      "PRIMAL_putvartype");
                model->integer = true;
            }
        }
        model->variables = vars.size();
        model->native_variables = vars.size();
    }

    void SetLinearObjective(int index, const LinearObjective& objective) {
        if (index != 0) throw std::runtime_error("PRIMAL accepts a single objective");
        const bool maximize = objective.obj_sense() == obj::Type::MAX;
        check(PRIMAL_putobjsense(model->task, maximize ? PRIMAL_OBJECTIVE_SENSE_MAXIMIZE
                                                     : PRIMAL_OBJECTIVE_SENSE_MINIMIZE),
              "PRIMAL_putobjsense");
        if (objective.num_terms())
            check(PRIMAL_putclist(model->task, objective.num_terms(), objective.vars().data(),
                                 objective.coefs().data()), "PRIMAL_putclist");
    }

    void SetQuadraticObjective(int index, const QuadraticObjective& objective) {
        SetLinearObjective(index, objective);
        const auto& terms = objective.GetQPTerms();
        auto values = HessianValues(terms);
        check(PRIMAL_putqobj(model->task, static_cast<int>(values.size()), terms.pvars2(),
                            terms.pvars1(), values.data()), "PRIMAL_putqobj");
    }

    USE_BASE_CONSTRAINT_HANDLERS(BaseModelAPI)
    ACCEPT_CONSTRAINT(LinConRange, Recommended, CG_Algebraic)
    ACCEPT_CONSTRAINT(LinConLE, Recommended, CG_Algebraic)
    ACCEPT_CONSTRAINT(LinConEQ, Recommended, CG_Algebraic)
    ACCEPT_CONSTRAINT(LinConGE, Recommended, CG_Algebraic)
    void AddConstraint(const LinConRange& row) { AddRow(row); }
    void AddConstraint(const LinConLE& row) { AddRow(row); }
    void AddConstraint(const LinConEQ& row) { AddRow(row); }
    void AddConstraint(const LinConGE& row) { AddRow(row); }
    ACCEPT_CONSTRAINT(QuadConLE, Recommended, CG_Algebraic)
    ACCEPT_CONSTRAINT(QuadConEQ, Recommended, CG_Algebraic)
    ACCEPT_CONSTRAINT(QuadConGE, Recommended, CG_Algebraic)
    void AddConstraint(const QuadConLE& row) { AddQuadraticRow(row); }
    void AddConstraint(const QuadConGE& row) { AddQuadraticRow(row); }
    void AddConstraint(const QuadConEQ& row) {
        if (row.GetQPTerms().size())
            throw std::runtime_error("PRIMAL requires convex quadratic inequalities");
        AddQuadraticRow(row);
    }
    static constexpr bool CanMixConicQCAndQC() { return true; }
    ACCEPT_CONSTRAINT(QuadraticConeConstraint, Recommended, CG_Conic)
    ACCEPT_CONSTRAINT(RotatedQuadraticConeConstraint, Recommended, CG_Conic)
    ACCEPT_CONSTRAINT(ExponentialConeConstraint, Recommended, CG_Conic)
    void AddConstraint(const QuadraticConeConstraint& cone) { AddCone(cone, PRIMAL_CT_QUAD); }
    void AddConstraint(const RotatedQuadraticConeConstraint& cone) { AddCone(cone, PRIMAL_CT_RQUAD); }
    void AddConstraint(const ExponentialConeConstraint& cone) { AddCone(cone, PRIMAL_CT_PEXP); }

private:
    template <class Row> void AddRow(const Row& row) {
        AddAlgebraicRow(row.lb(), row.ub(), row.size(), row.pvars(), row.pcoefs());
    }

    template <class Row> void AddQuadraticRow(const Row& row) {
        const auto& linear = row.GetLinTerms();
        const auto& terms = row.GetQPTerms();
        int index = model->native_rows;
        AddAlgebraicRow(row.lb(), row.ub(), linear.size(), linear.pvars(), linear.pcoefs());
        if (!terms.size()) return;
        quadratic_.push_back({index, terms});
        model->conic_or_quadratic = true;
    }

    void AddAlgebraicRow(double lo, double hi, int size, const int* columns, const double* values) {
        int index = model->native_rows++;
        model->algebraic_rows.push_back(index);
        bounds_.emplace_back(lo, hi);
        for (int k = 0; k < size; ++k) AddEntry(index, columns[k], values[k]);
    }

    template <class Cone> void AddCone(const Cone& cone, PRIMALconetypee type) {
        const auto& arguments = cone.GetArguments();
        const auto& coefficients = cone.GetParameters();
        const int dimension = static_cast<int>(arguments.size());
        columns_.resize(columns_.size() + dimension);
        NativeCone native{type, std::vector<int>(dimension)};
        for (int i = 0; i < dimension; ++i) {
            native.members[i] = model->native_variables++;
            const int row = model->native_rows++;
            bounds_.emplace_back(0.0, 0.0);
            AddEntry(row, native.members[i], 1.0);
            AddEntry(row, arguments[i], -coefficients[i]);
        }
        cones_.push_back(std::move(native));
        model->conic_or_quadratic = true;
    }

    void AddEntry(int row, int column, double value) {
        columns_[column].rows.push_back(row);
        columns_[column].values.push_back(value);
    }

public:
    void FinishProblemModificationPhase() {
        if (model->contradictory_bounds) return;
        auto task = model->task;
        check(PRIMAL_appendvars(task, model->native_variables - model->variables), "PRIMAL_appendvars");
        check(PRIMAL_appendcons(task, model->native_rows), "PRIMAL_appendcons");
        for (int i = 0; i < model->native_rows; ++i) {
            auto [lo, hi] = bounds_[i];
            check(PRIMAL_putconbound(task, i, bound_key(lo, hi), lo, hi), "PRIMAL_putconbound");
        }
        for (int j = 0; j < model->native_variables; ++j) {
            const auto& column = columns_[j];
            if (!column.rows.empty())
                check(PRIMAL_putacol(task, j, static_cast<int>(column.rows.size()),
                                     column.rows.data(), column.values.data()), "PRIMAL_putacol");
        }
        for (const auto& [row, terms] : quadratic_) {
            auto values = HessianValues(terms);
            check(PRIMAL_putqconk(task, row, static_cast<int>(values.size()), terms.pvars2(),
                                 terms.pvars1(), values.data()), "PRIMAL_putqconk");
        }
        for (const auto& cone : cones_)
            check(PRIMAL_appendcone(task, cone.type, 0.0, static_cast<int>(cone.members.size()),
                                    cone.members.data()), "PRIMAL_appendcone");
        columns_.clear();
        bounds_.clear();
        quadratic_.clear();
        cones_.clear();
    }

private:
    static std::vector<double> HessianValues(const QuadTerms& terms) {
        std::vector<double> values(terms.size());
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = terms.coef(i) * (terms.var1(i) == terms.var2(i) ? 2.0 : 1.0);
        return values;
    }

    struct Column { std::vector<int> rows; std::vector<double> values; };
    struct NativeCone { PRIMALconetypee type; std::vector<int> members; };
    std::vector<Column> columns_;
    std::vector<std::pair<double, double>> bounds_;
    std::vector<std::pair<int, QuadTerms>> quadratic_;
    std::vector<NativeCone> cones_;
};

class PrimalBackend : public FlatBackend<MIPBackend<PrimalBackend>>, public Connector {
public:
    PrimalBackend() {
        model_.task = task_.get();
        model = &model_;
        pre::BasicValuePresolver* presolver = nullptr;
        SetMM(CreateModelMgrWithFlatConverter<PrimalModelAPI, MIPFlatConverter>(
            *this, *this, presolver));
        SetValuePresolver(presolver);
        copy_common_info_to_other();
    }

    static const char* GetAMPLSolverName() { return "primalampl"; }
    static const char* GetAMPLSolverLongName() { return "AMPL-PRIMAL"; }
    static const char* GetSolverName() { return "PRIMAL"; }
    static const char* GetBackendName() { return "PRIMAL"; }
    static const char* GetBackendLongName() { return nullptr; }
    std::string GetSolverVersion() {
        int major, minor, patch;
        check(PRIMAL_getversion(&major, &minor, &patch), "PRIMAL_getversion");
        return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
    }
    bool IsMIP() const override { return model_.integer; }
    bool IsQCP() const override { return model_.conic_or_quadratic; }
    static constexpr double Infinity() { return std::numeric_limits<double>::infinity(); }
    void SetInterrupter(mp::Interrupter*) override {}
    void InitOptionParsing() override { SetIntOption("sol:chk:fail", 1); }
    void InitCustomOptions() override {
        AddStoredOption("lim:time timelimit", "Time limit in seconds (-1 for no limit).", time_limit_);
    }

    void Solve() override {
        check(PRIMAL_putdouparam(model_.task, PRIMAL_DPAR_OPTIMIZER_MAX_TIME, time_limit_),
              "PRIMAL_putdouparam");
        return_code_ = model_.contradictory_bounds ? PRIMAL_RES_ERR_INFEASIBLE
                                                   : PRIMAL_optimize(model_.task);
        status_ = PRIMAL_SOL_STA_UNKNOWN;
        PRIMAL_getsolsta(model_.task, SolutionType(), &status_);
        SetStatus(GetSolveResult());
    }

    std::pair<int, std::string> GetSolveResult() override {
        if (status_ == PRIMAL_SOL_STA_OPTIMAL || status_ == PRIMAL_SOL_STA_INTEGER_OPTIMAL)
            return {sol::SOLVED, "optimal solution"};
        if (return_code_ == PRIMAL_RES_ERR_INFEASIBLE)
            return {sol::INFEASIBLE, "infeasible problem"};
        if (return_code_ == PRIMAL_RES_ERR_UNBOUNDED)
            return {sol::UNBOUNDED_NO_FEAS, "unbounded problem"};
        if (return_code_ == PRIMAL_RES_TRM_MAX_TIME)
            return {HasPoint() ? sol::LIMIT_FEAS_TIME : sol::LIMIT_NO_FEAS_TIME, "time limit"};
        if (return_code_ == PRIMAL_RES_TRM_MAX_ITER)
            return {HasPoint() ? sol::LIMIT_FEAS_ITER : sol::LIMIT_NO_FEAS_ITER,
                    "iteration or node limit"};
        return {sol::FAILURE, "PRIMAL returned " + std::to_string(return_code_)};
    }

protected:
    ArrayRef<double> PrimalSolution() override {
        if (!HasPoint()) return {};
        std::vector<double> x(model_.variables);
        if (!x.empty())
            check(PRIMAL_getxxslice(model_.task, SolutionType(), 0, model_.variables, x.data()),
                  "PRIMAL_getxxslice");
        return x;
    }

    ArrayRef<double> GetObjectiveValues() override {
        if (!HasPoint()) return {};
        double objective;
        check(PRIMAL_getprimalobj(model_.task, SolutionType(), &objective), "PRIMAL_getprimalobj");
        return std::vector<double>{objective};
    }

    pre::ValueMapDbl DualSolution() override {
        if (IsMIP() || status_ != PRIMAL_SOL_STA_OPTIMAL || model_.algebraic_rows.empty()) return {};
        std::vector<double> native_y(model_.native_rows), y;
        check(PRIMAL_getyslice(model_.task, SolutionType(), 0, model_.native_rows, native_y.data()),
              "PRIMAL_getyslice");
        y.reserve(model_.algebraic_rows.size());
        for (int row : model_.algebraic_rows)
            y.push_back(-native_y[row]);
        return {{ {CG_Algebraic, std::move(y)} }};
    }

private:
    PRIMALsolt SolutionType() const { return IsMIP() ? PRIMAL_SOL_ITG : PRIMAL_SOL_ITR; }
    bool HasPoint() const {
        return status_ == PRIMAL_SOL_STA_OPTIMAL || status_ == PRIMAL_SOL_STA_INTEGER_OPTIMAL ||
               status_ == PRIMAL_SOL_STA_PRIM_FEAS;
    }

    primal_integration::Task task_;
    Model model_;
    PRIMALsolstae status_ = PRIMAL_SOL_STA_UNKNOWN;
    PRIMALrescodee return_code_ = PRIMAL_RES_ERR_ARG;
    double time_limit_ = -1.0;
};
} // namespace
} // namespace mp

int main(int, char** argv) {
    return mp::RunBackendApp(argv, []() -> std::unique_ptr<mp::BasicBackend> {
        return std::make_unique<mp::PrimalBackend>();
    });
}
