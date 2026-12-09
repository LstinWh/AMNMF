function alpha = view_weights(purities, mode, gamma)
%VIEW_WEIGHTS  Turn per-view purities into a convex combination of graphs.
%
%   'uniform'  alpha_v = 1/V
%   'purity'   alpha proportional to purity
%   'softmax'  alpha = softmax(gamma * purity)   -- sharp, emphasises the
%              best view.  With gamma = 20 a junk view is driven to
%              alpha = 0 to machine precision, which is exactly what the
%              robustness experiment needs.
%
%   The cost is O(|seed| * K) comparisons -- a rounding error next to the
%   O(n^2 d) graph construction, which is why the weighting is free.

    p = purities(:)';
    V = numel(p);
    switch lower(mode)
        case 'uniform'
            alpha = ones(1, V) / V;
        case 'purity'
            p = max(p, 1e-6);
            alpha = p / sum(p);
        case 'softmax'
            if nargin < 3 || isempty(gamma), gamma = 8; end
            z = exp(gamma * (p - max(p)));
            alpha = z / sum(z);
        otherwise
            error('unknown alpha_mode: %s', mode);
    end
end
