function [lab,labels] = fair_validate_labels(views,c,lab,labels)
% Validate the permitted seed budget before any fitting or index assignment.
    if ~iscell(views) || isempty(views)
        error('fair:labels:Views','views must be a nonempty cell array.');
    end
    n=size(views{1},1);
    if ~isnumeric(n) || ~isreal(n) || ~isscalar(n) || ...
            ~isfinite(n) || n<1 || n~=floor(n)
        error('fair:labels:SampleCount','n must be a finite positive integer.');
    end
    if ~isnumeric(c) || ~isreal(c) || ~isscalar(c) || ...
            ~isfinite(c) || c<1 || c~=floor(c)
        error('fair:labels:ClassCount','c must be a finite positive integer.');
    end
    if ~isnumeric(lab) || ~isreal(lab) || (~isvector(lab) && ~isempty(lab))
        error('fair:labels:IndexType','Seed indices must be a real numeric vector.');
    end
    if ~isnumeric(labels) || ~isreal(labels) || ...
            (~isvector(labels) && ~isempty(labels))
        error('fair:labels:ValueType','Seed labels must be a real numeric vector.');
    end
    if numel(lab)~=numel(labels)
        error('fair:labels:Count','Exactly one label per permitted seed is required.');
    end
    if isempty(lab)
        error('fair:labels:Empty','At least one permitted seed is required.');
    end
    lab=double(lab(:)); labels=double(labels(:));
    if any(~isfinite(lab)) || any(lab<1 | lab>n | lab~=floor(lab))
        error('fair:labels:IndexRange','Seed indices must be finite integers in 1:n.');
    end
    if numel(unique(lab))~=numel(lab)
        error('fair:labels:Duplicate','Seed indices must be unique.');
    end
    if any(~isfinite(labels)) || any(labels<1 | labels>c | labels~=floor(labels))
        error('fair:labels:ValueRange','Seed labels must be finite integers in 1:c.');
    end
end
