function F = lp_propagate(S, Y0, k, tau, gamma)
%LP_PROPAGATE  Label propagation with restart on the hypergraph similarity.
%
%       F <- gamma * S^k F + (1 - gamma) * Y0,   repeated tau times
%
%   so the effective diffusion depth is k * tau.  Every application of S is
%   a sparse product: O(nnz(S) * c).

    F = Y0;
    for t = 1:tau
        T = F;
        for s = 1:k
            T = S * T;
        end
        F = gamma * T + (1 - gamma) * Y0;
    end
end
