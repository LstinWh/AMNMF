function R = amnmf_eval_metrics(gnd, pred)
%AMNMF_EVAL_METRICS Standard clustering scores with explicit NMI variants.
    gnd = gnd(:);
    pred = pred(:);
    assert(numel(gnd) == numel(pred) && ~isempty(gnd));
    assert(all(isfinite(gnd)) && all(isfinite(pred)));
    [~, ~, gi] = unique(gnd);
    [~, ~, pi_] = unique(pred);
    T = accumarray([pi_, gi], 1);
    n = sum(T(:));
    [r, c] = hungarian(-T);
    acc = sum(T(sub2ind(size(T), r, c))) / n;
    P = T / n;
    pr = sum(P, 2);
    pc = sum(P, 1);
    outer = pr * pc;
    nz = P > 0;
    mi = sum(P(nz) .* log(P(nz) ./ outer(nz)));
    hp = -sum(pr(pr > 0) .* log(pr(pr > 0)));
    hg = -sum(pc(pc > 0) .* log(pc(pc > 0)));
    if max(hp, hg) < eps
        nmi = 1;
        nmiArithmetic = 1;
        nmiGeometric = 1;
    else
        nmi = mi / max(hp, hg);
        nmiArithmetic = 2 * mi / (hp + hg);
        if hp * hg > 0
            nmiGeometric = mi / sqrt(hp * hg);
        else
            nmiGeometric = 0;
        end
    end
    c2 = @(x) x .* (x - 1) / 2;
    if n < 2
        ari = 1;
    else
        nij = sum(c2(T(:)));
        ni = sum(c2(sum(T, 2)));
        nj = sum(c2(sum(T, 1)));
        expected = ni * nj / c2(n);
        denominator = (ni + nj) / 2 - expected;
        if abs(denominator) < eps
            ari = 1;
        else
            ari = (nij - expected) / denominator;
        end
    end
    % Rows are predicted clusters. Column maxima give inverse purity.
    purity = sum(max(T, [], 2)) / n;
    inversePurity = sum(max(T, [], 1)) / n;
    R = struct('acc', acc, 'nmi', nmi, 'ari', ari, 'purity', purity, ...
               'nmi_arithmetic', nmiArithmetic, 'nmi_geometric', nmiGeometric, ...
               'inverse_purity', inversePurity);
end
