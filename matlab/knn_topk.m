function [idx, dst, gmean] = knn_topk(X, K, budget_mb)
%KNN_TOPK  Top-K self nearest neighbours WITHOUT a persistent n x n object.
%
%   [idx, dst] = knn_topk(X, K)   X is n x d.  Returns n x K index and
%   distance tables; column 1 is always the sample itself (distance 0),
%   which is exactly the convention the hypergraph builder expects.
%   gmean is the streaming mean over ALL n^2 pairwise distances (used as the
%   global bandwidth in the original TH-NMF).
%
%   The row block size is derived from a BYTE budget (default 32 MB), so the
%   largest temporary is bounded independently of n.  This is the first of
%   the four changes that take ATH-NMF from O(n^2) to O(n) memory.
%
%   Ties are resolved by ascending column index because MATLAB's SORT is
%   stable.  That is not cosmetic: the benchmarks contain exactly
%   equidistant samples, and the reference implementation (MATLAB min())
%   also returns the first minimum.

    if nargin < 3 || isempty(budget_mb)
        budget_mb = 32;
    end
    [n, ~] = size(X);
    K = min(K, n);

    budget_cells = max(1, floor(budget_mb * 1024 * 1024 / 8));
    block = max(1, floor(budget_cells / max(n, 1)));
    block = max(1, min(block, n));

    xx = sum(X .* X, 2);
    Xc = X';                                   % (d, n) for a fast gemm
    idx = zeros(n, K);
    dst = zeros(n, K);
    tot = 0;
    cnt = 0;

    for s = 1:block:n
        e = min(s + block - 1, n);
        bs = e - s + 1;
        D = bsxfun(@plus, xx(s:e), xx') - 2 * (X(s:e, :) * Xc);
        D = sqrt(max(D, 0));
        D(sub2ind([bs, n], (1:bs)', (s:e)')) = 0;      % self is exactly 0
        tot = tot + sum(D(:));
        cnt = cnt + numel(D);
        [sd, si] = sort(D, 2);                        % stable -> ties by index
        idx(s:e, :) = si(:, 1:K);
        dst(s:e, :) = sd(:, 1:K);
    end
    gmean = tot / max(cnt, 1);
end
