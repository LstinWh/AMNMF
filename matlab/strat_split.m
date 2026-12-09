function [labIdx, restIdx] = strat_split(gnd, ratio, rnd)
%STRAT_SPLIT  Stratified sampling: `ratio` of every class becomes labelled.
%
%   Deterministic given `rnd` (a RandStream or a seed), so the labelled set
%   can be shared by every compared method -- otherwise the comparison would
%   confound "method" with "which samples happened to be labelled".

    if isa(rnd, 'numeric') || isa(rnd, 'double')
        rnd = RandStream('mt19937ar', 'Seed', rnd);
    end
    u = unique(gnd);
    labIdx = zeros(0, 1);
    restIdx = zeros(0, 1);
    for t = 1:numel(u)
        m = find(gnd == u(t));
        m = m(randperm(rnd, numel(m)));
        k = max(1, ceil(numel(m) * ratio));
        k = min(k, numel(m) - 1);
        labIdx = [labIdx; m(1:k)];                                       %#ok<AGROW>
        restIdx = [restIdx; m(k + 1:end)];                               %#ok<AGROW>
    end
end
