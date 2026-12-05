function smoke_primal_yalmip
% Verify YALMIP's public optimize, value, and dual calls.
yalmip('clear');
opts = sdpsettings('solver', 'primal', 'verbose', 0, 'debug', 1);
x = sdpvar(1, 1);
floor_constraint = (x >= 2);
assert_problem(optimize(floor_constraint, x + 7, opts), 0);
assert(abs(value(x) - 2) < 1e-6);
assert(abs(dual(floor_constraint) - 1) < 1e-6);

y = sdpvar(1, 1);
objective = x^2 + x*y + y^2 - 3*x - 3*y + 4;
assert_problem(optimize([x >= 0, y >= 0], objective, opts), 0);
assert(norm(value([x; y]) - [1; 1], inf) < 1e-6);
assert(abs(value(objective) - 1) < 1e-6);

b = binvar(2, 1);
assert_problem(optimize(sum(b) <= 1.5, -2*b(1) - b(2), opts), 0);
assert(norm(value(b) - [1; 0], inf) < 1e-6);

t = sdpvar(1, 1);
soc = cone([x; 2], t);
assert_problem(optimize([x == 1, soc], t, opts), 0);
assert(abs(value(t) - sqrt(5)) < 1e-6);
assert(norm(dual(soc) - [1; -1/sqrt(5); -2/sqrt(5)], inf) < 1e-5);

psd = ([t, 2; 2, t] >= 0);
assert_problem(optimize(psd, t, opts), 0);
assert(abs(value(t) - 2) < 1e-6);
assert(norm(dual(psd) - [0.5, -0.5; -0.5, 0.5], 'fro') < 1e-5);

assert_problem(optimize([x >= 2, x <= 1], x, opts), 1);
assert_problem(optimize(x >= 0, -x, opts), 2);
disp('YALMIP smoke tests passed');
end

function assert_problem(result, expected)
assert(result.problem == expected, 'Expected %d, received %d (%s)', ...
       expected, result.problem, result.info);
end
