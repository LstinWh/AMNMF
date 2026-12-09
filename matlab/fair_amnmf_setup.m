function Q = fair_amnmf_setup(views,c,lab,labels,cache,variant)
% The label argument contains exactly one value per permitted seed.
    n = size(views{1},1); nv = numel(views);
    [lab,labels] = fair_validate_labels(views,c,lab,labels);
    known = zeros(n,1); known(lab) = labels;
    purity = zeros(1,nv); coverage = purity;
    for v = 1:nv
        [purity(v),coverage(v)] = ablation_seed_purity(cache{v}.idx,known,lab,c);
    end
    mode = 'softmax';
    if strcmp(variant,'linear_weights'), mode = 'purity'; end
    alpha = view_weights(purity,mode,20);
    ag = alpha; ax = alpha; uniform = ones(1,nv)/nv;
    if ismember(variant,{'uniform_both','feature_only'}), ag=uniform; end
    if ismember(variant,{'uniform_both','graph_only'}), ax=uniform; end
    kind = 'aligned';
    if strcmp(variant,'legacy_graph'), kind='legacy'; end
    if strcmp(variant,'pairwise'), kind='pairwise'; end
    graphs = cellfun(@(s)s.(kind),cache,'UniformOutput',false);
    S = fuse_graphs(graphs,ag,true);
    Y = zeros(n,c); Y(sub2ind([n,c],lab,labels))=1;
    F = lp_propagate(S,Y,10,5,.5);
    [M,~] = make_mask(F,lab,labels,~strcmp(variant,'no_gate'),1);
    if strcmp(variant,'hard_mask'), M=ablation_hard_mask(F,lab,labels); end
    blocks=cell(1,nv);
    for v=1:nv, blocks{v}=views{v}*sqrt(ax(v)); end
    X=horzcat(blocks{:})';
    XX=sum(cellfun(@(B)sum(sum(B.*B)),blocks));
    Q=struct('X',X,'XX',XX,'F',F,'M',M,'alpha',alpha, ...
        'graph_weights',ag,'feature_weights',ax,'purities',purity, ...
        'seed_coverage',coverage,'variant',variant);
end
