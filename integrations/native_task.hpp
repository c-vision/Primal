#ifndef PRIMAL_INTEGRATIONS_NATIVE_TASK_HPP
#define PRIMAL_INTEGRATIONS_NATIVE_TASK_HPP

#include "primal.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace primal_integration {

inline void check(PRIMALrescodee code, const char* operation) {
    if (code != PRIMAL_RES_OK)
        throw std::runtime_error(std::string(operation) + " returned " + std::to_string(code));
}

class Task {
public:
    Task() {
        check(PRIMAL_makeenv(&env_, nullptr), "PRIMAL_makeenv");
        auto rc = PRIMAL_maketask(env_, 0, 0, &task_);
        if (rc != PRIMAL_RES_OK) PRIMAL_deleteenv(&env_);
        check(rc, "PRIMAL_maketask");
    }
    ~Task() {
        PRIMAL_deletetask(&task_);
        PRIMAL_deleteenv(&env_);
    }
    Task(const Task&) = delete;
    Task& operator=(const Task&) = delete;
    PRIMALtask_t get() const { return task_; }

private:
    PRIMALenv_t env_ = nullptr;
    PRIMALtask_t task_ = nullptr;
};

inline PRIMALboundkeye bound_key(double lo, double hi) {
    if (!std::isfinite(lo)) return std::isfinite(hi) ? PRIMAL_BK_UP : PRIMAL_BK_FR;
    if (!std::isfinite(hi)) return PRIMAL_BK_LO;
    return lo == hi ? PRIMAL_BK_FX : PRIMAL_BK_RA;
}

} // namespace primal_integration
#endif
