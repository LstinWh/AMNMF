function [purity,coverage] = ablation_seed_purity(idx,known,lab,c)
% known contains seed labels and zeros everywhere else.
    nbr = idx(lab,2:min(8,size(idx,2)));
    centers = repmat(lab(:),1,size(nbr,2));
    valid = known(nbr)>0 & nbr~=centers;
    coverage = nnz(valid)/numel(valid);
    if any(valid(:))
        matches = known(nbr)==known(centers);
        purity = mean(matches(valid));
    else
        purity = 1/c;
    end
end
