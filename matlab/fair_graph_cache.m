function cache = fair_graph_cache(views)
% Feature-only cache: no labels or label-derived quantities are accepted.
    cache = cell(size(views));
    for v = 1:numel(views)
        [rawIdx,rawDst] = knn_topk(views{v},8,32);
        [G,w] = build_hypergraph(rawIdx,rawDst,3,'local',3,[]);
        legacy = hyper_similarity(G,w,true);
        n=size(rawIdx,1); k=size(rawIdx,2);
        idx=zeros(n,k); dst=zeros(n,k);
        for i=1:n
            keep=find(rawIdx(i,:)~=i);
            idx(i,:)=[i,rawIdx(i,keep(1:k-1))];
            dst(i,:)=[0,rawDst(i,keep(1:k-1))];
        end
        [G,w,A] = ablation_aligned_graph(idx,dst);
        aligned = hyper_similarity(G,w,true);
        A = (A+A')/2;
        n = size(A,1);
        D = spdiags(1./sqrt(max(full(sum(A,2)),1e-12)),0,n,n);
        cache{v} = struct('idx',idx,'legacy_idx',rawIdx,'legacy',legacy, ...
            'aligned',aligned,'pairwise',D*A*D, ...
            'self_first_repairs',sum(rawIdx(:,1)~=(1:n)'));
    end
end
