function report = test_cyclic()
% Compare production arithmetic with an independently written cyclic loop.
    cases = 0; maxerr = 0; maxrise = 0;
    for seed=1:16
        rng(1000+seed,'twister');
        X=rand(13,19); M=rand(19,3); lab=[2;7;13]; labels=[1;2;3];
        for beta=[0,1,1000]
            rng(seed,'twister');
            [U,V,~,D]=solve_nmf(X,M,3,lab,labels,beta,12,-1,sum(X(:).^2));
            rng(seed,'twister');
            A=rand(13,3); B=rand(19,3);
            B(lab,:)=eye(3);
            A=A*sqrt(sum(X(:).^2)/max(sum(sum((A'*A).*(B'*B))),1e-12));
            for it=1:12
                A=A.*(X*B)./(A*(B'*B)+eps);
                B=B.*(X'*A)./(B*(A'*A)+beta*(M.^2.*B)+eps);
            end
            err=max([abs(U(:)-A(:));abs(V(:)-B(:))]);
            assert(err<1e-11);
            exact=sum(sum((X-U*V').^2))+beta*sum(sum((M.*V).^2));
            assert(abs(exact-D.objective(end))<1e-9*max(1,exact));
            assert(all(all((V(lab,:)==0)==(eye(3)==0))));
            maxerr=max(maxerr,err); maxrise=max(maxrise,D.max_relative_block_increase);
            cases=cases+1;
        end
    end
    rng(1,'twister');
    [~,V,~,D]=solve_nmf(zeros(5,7),zeros(7,2),2,[1;2],[1;2],1,5,1e-7,0);
    assert(all(isfinite(V(:))) && all(D.objective==0));
    rng(8,'twister'); X=rand(9,17); M=rand(17,3);
    rng(8,'twister');
    [~,V,~,D]=solve_nmf(X,M,3,lab,labels,1000,120,1e-7,sum(X(:).^2));
    T=sensitivity_trajectory(X,M,3,lab,labels,sum(X(:).^2),8,[5,15,30,60,120,240]);
    [~,pred]=max(V,[],2);
    assert(isequal(pred,T.default_pred));
    report=struct('passed',true,'independent_cases',cases, ...
        'maximum_factor_difference',maxerr,'maximum_relative_block_increase',maxrise, ...
        'trajectory_matches_production',true,'zero_input_finite',true, ...
        'schedule','cyclic_U_then_V','production_updates',D.updates);
    disp(report);
end
