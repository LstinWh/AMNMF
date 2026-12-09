function [G,w,A] = ablation_aligned_graph(idx,dst)
% Diagnostic only: preserve each center's own first four neighbor entries.
    n = size(idx,1); m = 4;
    ii = repelem((1:n)',m);
    jj = reshape(idx(:,1:m)',[],1);
    dd = reshape(double(dst(:,1:m))',[],1);
    sigma = max(dst(:,4),1e-12);
    a = max(exp(-(dd.^2)./(sigma(ii).*sigma(jj))),1e-300);
    rowsum = accumarray(ii,a,[n,1]);
    g = a./(rowsum(ii)+eps);
    G = sparse(ii,jj,g,n,n);
    w = accumarray(ii,a.*g,[n,1]);
    A = sparse(ii,jj,a,n,n);
end
