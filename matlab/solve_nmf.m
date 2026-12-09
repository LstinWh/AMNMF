function [U, V, obj, diagnostics] = solve_nmf(X, M, c, seed_idx, lab_class, beta, ...
                                 maxIter, tol, XX)
%SOLVE_NMF  Masked NMF:   min  ||X - U V'||_F^2 + beta ||M .* V||_F^2
%
%   X is d x n (the TRANSPOSE of the data matrix; it is never copied).
%   Cyclic multiplicative updates: update U, then V using the new U.
%
%   The objective is evaluated through Gram matrices,
%       ||X - U V'||_F^2 = ||X||_F^2 - 2 <X'U, V> + <U'U, V'V>
%   so the d x n reconstruction is NEVER materialised.  Together with the
%   sparse graph this is what keeps peak memory at O(n*c + d*c + nnz(S)).
%
%   The denominator safeguard corresponds to J + 2*eps*(sum(U)+sum(V)).
%   Optional diagnostics record both block objectives and the terminal state.

    [d, n] = size(X);
    ns = numel(seed_idx);

    U = rand(d, c);
    V = rand(n, c);
    Cm = zeros(ns, c);
    Cm(sub2ind([ns, c], (1:ns)', lab_class(:))) = 1;
    V(seed_idx, :) = Cm;

    % scale-corrected initialisation: make ||U V'||_F match ||X||_F.
    % Without it the first objective value is ~4.35e9 and the first few
    % iterations are spent purely undoing a bad scale.
    uv = sum(sum((U' * U) .* (V' * V)));
    U = U * sqrt(XX / max(uv, 1e-12));

    MM = M .* M;
    obj = zeros(1, maxIter);
    trace = zeros(1,maxIter+1);
    stabilized = trace;
    after_u = zeros(1,maxIter);
    after_u_stabilized = after_u;
    updates = 0;
    VtV = V' * V;
    XtU = X' * U;
    UtU = U' * U;
    for it = 1:maxIter
        obj(it) = XX - 2 * sum(sum(XtU .* V)) ...
                     + sum(sum(UtU .* VtV)) ...
                     + beta * sum(sum((MM .* V) .* V));
        trace(it) = obj(it);
        stabilized(it) = obj(it)+2*eps*(sum(U(:))+sum(V(:)));
        if it > 1 && abs(obj(it - 1) - obj(it)) <= tol * max(1, abs(obj(it - 1)))
            obj = obj(1:it);
            break
        end
        Un = U .* (X * V) ./ (U * VtV + eps);
        XtUn = X' * Un;
        UtUn = Un' * Un;
        after_u(it) = XX - 2*sum(sum(XtUn.*V)) ...
            +sum(sum(UtUn.*VtV))+beta*sum(sum((MM.*V).*V));
        after_u_stabilized(it) = after_u(it)+2*eps*(sum(Un(:))+sum(V(:)));
        Vn = V .* XtUn ./ (V * UtUn + beta * (MM .* V) + eps);
        U = Un;
        V = Vn;
        XtU = XtUn;
        UtU = UtUn;
        VtV = V' * V;
        updates = updates+1;
    end
    trace(updates+1) = XX-2*sum(sum(XtU.*V)) ...
        +sum(sum(UtU.*VtV))+beta*sum(sum((MM.*V).*V));
    stabilized(updates+1) = trace(updates+1)+2*eps*(sum(U(:))+sum(V(:)));
    trace = trace(1:updates+1);
    stabilized = stabilized(1:updates+1);
    after_u = after_u(1:updates);
    after_u_stabilized = after_u_stabilized(1:updates);
    increases = [after_u_stabilized-stabilized(1:end-1), ...
        stabilized(2:end)-after_u_stabilized];
    scales = [max(1,abs(stabilized(1:end-1))),max(1,abs(after_u_stabilized))];
    maximum_increase = max([0,increases./scales]);
    assert(all(isfinite(U(:))) && all(isfinite(V(:))) && all(isfinite(trace)));
    assert(maximum_increase <= 1e-8,'Cyclic block objective increased beyond roundoff.');
    diagnostics = struct('schedule','cyclic_U_then_V','updates',updates, ...
        'objective',trace,'stabilized_objective',stabilized, ...
        'after_u',after_u,'after_u_stabilized',after_u_stabilized, ...
        'max_relative_block_increase',maximum_increase,'safeguard',eps, ...
        'initialization','unchanged_random_energy_scaled');
end
