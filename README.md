# AMNMF

MATLAB implementation of **Adaptive Manifold-Prior Nonnegative Matrix Factorization for Robust Semi-Supervised Multi-View Clustering**, by Songtao Li, Zushuai Wei, Ziqi Chen, and Chang Tang.

## Quick start

Run this example from the repository root in MATLAB. Each cell in `views` is a nonnegative matrix with one row per sample. All views must contain the same samples in the same order. Supply only the labeled samples' row indices and class IDs to the fitting function.

```matlab
addpath('matlab');
rng(1, 'twister');
n = 40;
c = 2;
gnd = repelem((1:c)', n/c);
views = {0.3 * rand(n, 4), 0.3 * rand(n, 5)};
for v = 1:numel(views)
    views{v}(:, 1:c) = views{v}(:, 1:c) + full(sparse((1:n)', gnd, 1, n, c));
end

lab = [1; 2; 21; 22];
labels = gnd(lab);
cache = fair_graph_cache(views);
result = fair_amnmf_fit(views, c, lab, labels, 1, cache);
pred = result.pred;
```

Run `test_cyclic()` after adding `matlab/` to the path to check the NMF update implementation. The optional benchmark loader `suite_input.m` uses an external dataset manifest and data files; the synthetic example above needs neither.
