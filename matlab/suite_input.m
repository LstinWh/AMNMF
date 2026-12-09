function [views, gnd, c, lab, rest, noise, info] = suite_input(key, protocol, seed)
% A common deterministic input contract for every baseline.
    root = getenv('NINE_OUTPUT');
    specs = jsondecode(fileread(fullfile(root, 'datasets.json')));
    index = find(strcmp({specs.key}, key));
    assert(numel(index) == 1);
    info = specs(index);
    raw = load(info.path);
    [~, ~, gnd] = unique(raw.Y(:));
    c = numel(unique(gnd));
    n = numel(gnd);
    views = cell(1, numel(raw.X));
    for v = 1:numel(views)
        X = double(raw.X{v});
        if size(X, 1) ~= n, X = X'; end
        views{v} = prepare(X, protocol);
    end
    splitStream = RandStream('mt19937ar', 'Seed', 9000 + seed);
    [lab, rest] = strat_split(gnd, 0.1, splitStream);
    noiseStream = RandStream('mt19937ar', 'Seed', 50000 + seed);
    noise = prepare(randn(noiseStream, n, 512), protocol);
end

function X = prepare(X, protocol)
    if strcmp(protocol, 'nonnegative_shift_l2')
        X = bsxfun(@minus, X, min(0, min(X, [], 1)));
    else
        assert(strcmp(protocol, 'raw_l2'));
    end
    X = bsxfun(@rdivide, X, max(sqrt(sum(X.^2, 2)), 1e-12));
    assert(all(isfinite(X(:))));
end
