function M = ablation_hard_mask(F,lab,labels)
% Preserve the no-evidence rule; harden only positive-posterior rows.
    [value,classes] = max(F,[],2);
    M = ones(size(F));
    M(sub2ind(size(M),(1:size(F,1))',classes)) = 0;
    M(value==0,:) = 0;
    M(lab,:) = 1;
    M(sub2ind(size(M),lab(:),labels(:))) = 0;
end
