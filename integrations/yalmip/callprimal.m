function output = callprimal(model)
% Translate the compiled YALMIP model and return values in its row order.
n = numel(model.c);
data.c = full(model.c(:));
data.F = sparse(model.F_struc);
if isempty(data.F)
    data.F = sparse(0, n + 1);
end
data.Q = sparse(model.Q);
if isempty(data.Q)
    data.Q = sparse(n, n);
end
data.constant = model.f;
data.lower = -inf(n, 1);
data.upper = inf(n, 1);
if ~isempty(model.lb)
    data.lower = full(model.lb(:));
end
if ~isempty(model.ub)
    data.upper = full(model.ub(:));
end
binary = model.binary_variables;
data.lower(binary) = max(data.lower(binary), 0);
data.upper(binary) = min(data.upper(binary), 1);
data.integer = zeros(n, 1);
data.integer([model.integer_variables(:); binary(:)]) = 1;
data.equalities = model.K.f;
data.inequalities = model.K.l;
data.soc = full(model.K.q(model.K.q ~= 0));
data.psd = full(model.K.s(model.K.s ~= 0));

start = tic;
if any(data.lower > data.upper)
    x = [];
    y = [];
    problem = 1;
    rc = 1002;
else
    [x, y, problem, rc] = primal_mex(data);
end
elapsed = toc(start);
if model.options.savesolverinput
    solverinput = data;
else
    solverinput = [];
end
if model.options.savesolveroutput
    solveroutput = struct('return_code', rc);
else
    solveroutput = [];
end
output = createOutputStructure(x, y, [], problem, 'PRIMAL', solverinput, solveroutput, elapsed);
end
