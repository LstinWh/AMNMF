function T = sensitivity_trajectory(X,M,c,lab,labels,XX,seed,budgets)
% Exact production update arithmetic, with explicit completed-update counts.
    rng(seed,'twister');
    [d,n] = size(X); ns = numel(lab);
    U = rand(d,c); V = rand(n,c);
    Cm = zeros(ns,c); Cm(sub2ind([ns,c],(1:ns)',labels(:)))=1;
    V(lab,:) = Cm;
    uv = sum(sum((U'*U).*(V'*V)));
    U = U*sqrt(XX/max(uv,1e-12));
    MM = M.*M; beta = 1000;
    T.pred = zeros(n,numel(budgets));
    T.objective = zeros(1,max(budgets)+1);
    T.default_pred = []; T.default_updates = 120;
    T.assignment_changes = zeros(1,max(budgets));
    [~,last] = max(V,[],2);
    for it = 1:max(budgets)+1
        VtV = V'*V; XtU = X'*U; UtU = U'*U;
        T.objective(it) = XX-2*sum(sum(XtU.*V)) ...
            +sum(sum(UtU.*VtV))+beta*sum(sum((MM.*V).*V));
        if it>1 && it<=120 && isempty(T.default_pred) ...
                && abs(T.objective(it-1)-T.objective(it)) ...
                <=1e-7*max(1,abs(T.objective(it-1)))
            [~,T.default_pred] = max(V,[],2);
            T.default_updates = it-1;
        end
        if it>max(budgets), break; end
        Un = U.*(X*V)./(U*VtV+eps);
        XtUn = X'*Un; UtUn = Un'*Un;
        Vn = V.*XtUn./(V*UtUn+beta*(MM.*V)+eps);
        U = Un; V = Vn;
        [~,pred] = max(V,[],2);
        T.assignment_changes(it)=sum(pred~=last); last=pred;
        if any(it==budgets), T.pred(:,it==budgets)=pred; end
        if it==120 && isempty(T.default_pred), T.default_pred=pred; end
    end
    T.schedule = 'cyclic_U_then_V';
    assert(all(isfinite(U(:))) && all(isfinite(V(:))) && all(isfinite(T.objective)));
end
