function [M, P] = make_mask(F, seed_idx, lab_class, gate, eta)
%MAKE_MASK  Turn the propagated soft posterior into a PENALTY mask.
%
%       P = F / max(F)          (row-wise)
%       M = (1 - P)             ... or, with gating,
%       M = conf * (1 - P),     conf = relative margin of the top-2 classes
%
%   Rows carrying a hard label are over-written: 1 everywhere except at the
%   true class, so the labelled samples pin V without any extra term.
%
%   WHY GATING (this is the change that unlocks the long NMF runs):
%   without it M is almost binary and beta is large, so the masked NMF hits a
%   fixed point after ~3 iterations and extra iterations buy nothing at all.
%   With it, M carries a continuous strength and the optimisation becomes
%   worth converging.  Samples whose connected component contains no labelled
%   vertex get F == 0, hence conf == 0, hence M == 0: for those rows the
%   prior is switched OFF and the data decides.  Without gating they would
%   receive a uniform (and meaningless) M == 1 penalty.

    if nargin < 4 || isempty(gate), gate = true; end
    if nargin < 5 || isempty(eta),  eta = 1.0;   end

    pmax = max(F, [], 2);
    pmax(pmax == 0) = 1;
    P = F ./ pmax;
    M = 1 - P;

    if gate
        s = sort(F, 2);
        margin = (s(:, end) - s(:, end - 1)) ./ max(s(:, end), 1e-12);
        M = (min(max(margin, 0), 1) .^ eta) .* M;
    end

    M(seed_idx, :) = 1;
    M(sub2ind(size(M), seed_idx(:), lab_class(:))) = 0;
end
