function E = fair_amnmf_fit(views,c,lab,labels,seed,cache,variant)
% Strict seed-only AMNMF; held-out labels are absent from the API.
    if nargin<7, variant='full'; end
    clock=tic;
    Q=fair_amnmf_setup(views,c,lab,labels,cache,variant);
    rng(seed,'twister');
    beta=1000;
    if strcmp(variant,'no_mask'), beta=0; end
    if strcmp(variant,'stage1')
        V=Q.F; obj=[];
    else
        [~,V,obj]=solve_nmf(Q.X,Q.M,c,lab,labels,beta,120,1e-7,Q.XX);
    end
    assert(all(isfinite(V(:))) && all(isfinite(obj)));
    [~,pred]=max(V,[],2);
    E=struct('pred',pred,'V',V,'F',Q.F,'objective',obj, ...
        'graph_weights',Q.graph_weights,'feature_weights',Q.feature_weights, ...
        'purities',Q.purities,'seed_coverage',Q.seed_coverage, ...
        'seconds',toc(clock),'training_label_count',numel(labels));
end
