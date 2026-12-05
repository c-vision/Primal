function install_primal_yalmip(yalmip_root)
% Register PRIMAL in an explicitly selected YALMIP checkout.
file = fullfile(yalmip_root, 'solvers', 'definesolvers.m');
if exist(file, 'file') ~= 2
    error('Primal:Install', 'Expected solvers/definesolvers.m in the YALMIP directory');
end
source = fileread(file);
marker = '% PRIMAL solver integration';
if isempty(strfind(source, marker))
    registration = sprintf([ ...
        '%s\n' ...
        'solver(i) = sdpsolver;\n' ...
        'solver(i).tag = ''PRIMAL'';\n' ...
        'solver(i).checkfor = {''primal_mex''};\n' ...
        'solver(i).call = ''callprimal'';\n' ...
        'solver(i).objective.quadratic.convex = 1;\n' ...
        'solver(i).constraint.inequalities.secondordercone.linear = 1;\n' ...
        'solver(i).constraint.integer = 1;\n' ...
        'solver(i).constraint.binary = 1;\n' ...
        'i = i + 1;\n\n'], marker);
    % Keep the order of the built-in entries used during automatic selection.
    anchors = regexp(source, '(?m)^i[ \t]*=[ \t]*i[ \t]*\+[ \t]*1;[ \t]*\r?$', 'end');
    if isempty(anchors)
        error('Primal:Install', 'This YALMIP checkout has an unrecognized solver registry');
    end
    anchor = anchors(end);
    source = [source(1:anchor), sprintf('\n\n'), registration, source(anchor+1:end)];
    temp = [tempname(fileparts(file)), '.m'];
    handle = fopen(temp, 'w');
    if handle < 0
        error('Primal:Install', 'The YALMIP solver directory is not writable');
    end
    written = fwrite(handle, source, 'char');
    closed = fclose(handle);
    if written ~= numel(source) || closed ~= 0
        delete(temp);
        error('Primal:Install', 'Could not write the updated solver registry');
    end
    [ok, message] = movefile(temp, file, 'f');
    if ~ok
        delete(temp);
        error('Primal:Install', '%s', message);
    end
end
clear definesolvers solvesdp;
end
