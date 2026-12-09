function [S, dsym] = fuse_graphs(S_list, alpha, renorm)
%FUSE_GRAPHS  Convex combination of per-view similarities, then normalise.
%
%       S = D^{-1/2} ( sum_v alpha_v S^(v) ) D^{-1/2}
%
%   Fusion happens at the GRAPH level, before propagation, so there is still
%   a single propagation and a single mask -- this is not late fusion.
%   The union support of the per-view graphs is what the propagation cost
%   scales with, and it is small: nnz(S) stays O(n * p^2).

    if nargin < 3 || isempty(renorm), renorm = true; end
    n = size(S_list{1}, 1);
    S = S_list{1} * alpha(1);
    for k = 2:numel(S_list)
        S = S + S_list{k} * alpha(k);
    end
    S = (S + S') / 2;
    if renorm
        dv = full(sum(S, 2));
        Di = spdiags(1 ./ sqrt(max(dv, 1e-12)), 0, n, n);
        S = Di * S * Di;
        dsym = S * ones(n, 1);
    else
        dsym = full(sum(S, 2));
    end
end
