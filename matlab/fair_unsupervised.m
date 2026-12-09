function E=fair_unsupervised(views,c,seed,cache)
% All labels below are inferred; ground truth is absent from this interface.
    nv=numel(views); n=size(views{1},1);
    graphs=cellfun(@(q)q.aligned,cache,'UniformOutput',false);
    S=fuse_graphs(graphs,ones(1,nv)/nv,true);
    Z=embedding(S,c);
    rng(70000+seed,'twister');
    initial=kmeans(Z,c,'Replicates',10,'MaxIter',300,'EmptyAction','singleton');
    lab=zeros(0,1);
    for j=1:c
        members=find(initial==j); center=mean(Z(members,:),1);
        [~,order]=sort(Z(members,:)*center','descend');
        lab=[lab;members(order(1:min(2,numel(order))))]; %#ok<AGROW>
    end
    pp=zeros(1,nv);
    for v=1:nv
        nbr=cache{v}.idx(lab,2:8);
        pp(v)=mean(mean(initial(nbr)==initial(lab)));
    end
    alpha=view_weights(pp,'softmax',20);
    S=fuse_graphs(graphs,alpha,true); Z=embedding(S,c);
    rng(70000+seed,'twister');
    weighted=kmeans(Z,c,'Replicates',10,'MaxIter',300,'EmptyAction','singleton');
    Y=zeros(n,c); Y(sub2ind([n,c],lab,initial(lab)))=1;
    F=lp_propagate(S,Y,10,5,.5); [~,propagated]=max(F,[],2);
    blocks=cell(size(views));
    for v=1:nv, blocks{v}=views{v}*sqrt(alpha(v)); end
    X=horzcat(blocks{:})'; XX=sum(cellfun(@(B)sum(sum(B.*B)),blocks));
    for gate=[true,false]
        [M,~]=make_mask(F,lab,initial(lab),gate,1);
        rng(seed,'twister');
        [~,V,~]=solve_nmf(X,M,c,lab,initial(lab),1000,120,1e-7,XX);
        [~,pred]=max(V,[],2);
        if gate, gated=pred; else, ungated=pred; end
    end
    E=struct('initial',initial,'weighted',weighted,'propagated',propagated, ...
        'gated',gated,'ungated',ungated,'pseudo_lab',lab, ...
        'pseudo_labels',initial(lab),'alpha',alpha,'purities',pp,'F',F);
end

function Z=embedding(S,c)
    n=size(S,1);
    opts=struct('issym',true,'isreal',true,'tol',1e-10,'maxit',3000, ...
        'v0',ones(n,1)/sqrt(n));
    [Z,D,flag]=eigs((S+S')/2,c,'la',opts);
    assert(flag==0);
    [~,order]=sort(diag(D),'descend'); Z=Z(:,order);
    Z=bsxfun(@rdivide,Z,max(sqrt(sum(Z.^2,2)),1e-12));
end
