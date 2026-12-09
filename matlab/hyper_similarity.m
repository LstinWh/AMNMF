function [S, dsym] = hyper_similarity(G, w, doSym)
%HYPER_SIMILARITY  Vertex similarity of a hypergraph:  S = G' diag(w/de) G.
%
%   G   n x n sparse, rows sum to 1 (soft hyperedge membership)
%   w   n x 1 hyperedge weights (a VECTOR -- never materialised as diag(w))
%   de  vertex degrees, de_j = sum_i G(i,j)
%
%   With doSym the result is symmetrically normalised,
%       S_sym = D_v^{-1/2} S D_v^{-1/2}
%   which is the operator the label-propagation step needs.
%
%   The product is sparse x sparse throughout; nnz(S) <= n*(p+1)^2.

    if nargin < 3, doSym = true; end
    n = size(G, 1);
    de = full(sum(G, 2));
    de = max(de, 1e-12);
    Gs = spdiags(sqrt(w ./ de), 0, n, n) * G;      % scale each hyperedge row
    S = Gs' * Gs;
    S = (S + S') / 2;
    if ~doSym
        dsym = full(sum(S, 2));
        return
    end
    dv = full(sum(S, 2));
    Di = spdiags(1 ./ sqrt(max(dv, 1e-12)), 0, n, n);
    S = Di * S * Di;
    dsym = S * ones(n, 1);
end
