function [G, w] = build_hypergraph(idx, dst, p, sigma_mode, k_sig, gsigma)
%BUILD_HYPERGRAPH  Hypergraph incidence + edge weights from a K-NN table.
%
%   Each sample i owns one hyperedge  e_i = { i, its p nearest neighbours }.
%   A(i,j) = exp(-d(i,j)^2 / (sigma_i * sigma_j))  is the (soft) membership
%   of vertex j in hyperedge i, and G is A row-normalised so that every
%   hyperedge is a probability distribution over its vertices.
%
%   The heat kernel is evaluated ONLY at the (i, e_i) entries, i.e. n*(p+1)
%   values -- never on the full n x n matrix.  w is returned as a VECTOR,
%   never as diag(w); those two facts remove the second and third dense
%   n x n objects of the original implementation.

    if nargin < 4 || isempty(sigma_mode), sigma_mode = 'local'; end
    if nargin < 5 || isempty(k_sig),      k_sig = 7;            end
    if nargin < 6,                        gsigma = [];          end

    n = size(idx, 1);
    m = p + 1;
    ii = repelem((1:n)', m);
    jj = reshape(idx(:, 1:m), [], 1);
    dd = reshape(double(dst(:, 1:m)), [], 1);

    switch lower(sigma_mode)
        case 'local'
            ks = min(k_sig, size(idx, 2) - 1);
            s_all = max(dst(:, ks + 1), 1e-12);
            a = exp(-(dd.^2) ./ (s_all(ii) .* s_all(jj)));
        case 'global_full'
            s = max(gsigma, 1e-12);
            a = exp(-(dd.^2) / (s^2));
        case 'global'
            s = max(mean(mean(dst(:, 2:end))), 1e-12);
            a = exp(-(dd.^2) / (s^2));
        otherwise                       % 'none': exp(-d) == the value itself
            a = exp(-dd);
    end
    a = max(a, 1e-300);

    rowsum = accumarray(ii, a, [n, 1]);
    g = a ./ (rowsum(ii) + eps);
    G = sparse(ii, jj, g, n, n);
    w = accumarray(ii, a .* g, [n, 1]);
end
