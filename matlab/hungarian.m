function [row, col, cost] = hungarian(C)
%HUNGARIAN  Optimal assignment by the Hungarian / Jonker-Volgenant algorithm.
%
%   [ROW, COL, COST] = hungarian(C)  solves
%         min  sum_t C(ROW(t), COL(t))
%   for a possibly rectangular COST matrix.  ROW and COL are column vectors
%   covering every row that could be matched, i.e. length = min(nR, nC).
%
%   Written because MATLAB R2018b has no MATCHPAIRS (that arrived in R2019a)
%   and no Statistics Toolbox dependency is wanted.  Complexity O(m^3) with
%   m = max(size(C)) -- irrelevant for cluster counts of a few hundred.
%
%   Index convention: the classic e-maxx / cp-algorithms formulation is
%   0-based and uses p[0] as the sentinel.  Here every index is shifted by
%   +1, so the sentinel lives at 1 and column j occupies slot j+1.  Getting
%   this wrong silently treats column 1 as the sentinel and produces a
%   doubly-assigned row.
%
%   Reference: H. W. Kuhn, "The Hungarian Method for the assignment
%   problem", Naval Research Logistics Quarterly, 1955.

    [nR, nC] = size(C);
    if nR == 0 || nC == 0
        row = zeros(0, 1); col = zeros(0, 1); cost = 0; return
    end
    m = max(nR, nC);
    A = zeros(m, m);
    A(1:nR, 1:nC) = C;

    u = zeros(m + 1, 1);            % dual variables for rows   (1..m)
    v = zeros(m + 1, 1);            % dual variables for rows   (1..m+1 slots)
    p = zeros(m + 1, 1);            % p(j+1) = row assigned to column j
    way = zeros(m + 1, 1);

    for i = 1:m
        p(1) = i;                   % sentinel slot
        j0 = 1;
        minv = inf(m + 1, 1);
        used = false(m + 1, 1);
        while true
            used(j0) = true;
            i0 = p(j0);
            delta = inf;
            j1 = 0;
            for j = 2:m + 1
                if ~used(j)
                    cur = A(i0, j - 1) - u(i0) - v(j);
                    if cur < minv(j)
                        minv(j) = cur;
                        way(j) = j0;
                    end
                    if minv(j) < delta
                        delta = minv(j);
                        j1 = j;
                    end
                end
            end
            for j = 1:m + 1
                if used(j)
                    if p(j) > 0
                        u(p(j)) = u(p(j)) + delta;
                    end
                    v(j) = v(j) - delta;
                else
                    minv(j) = minv(j) - delta;
                end
            end
            j0 = j1;
            if p(j0) == 0
                break
            end
        end
        % augment along the alternating path
        while true
            j1 = way(j0);
            p(j0) = p(j1);
            j0 = j1;
            if j0 == 1
                break
            end
        end
    end

    % p(j+1) is the row assigned to column j  ->  invert to row -> column
    rowOf = zeros(m, 1);
    for j = 1:m
        rowOf(p(j + 1)) = j;
    end

    row = zeros(0, 1);
    col = zeros(0, 1);
    for i = 1:m
        j = rowOf(i);
        if i <= nR && j >= 1 && j <= nC
            row = [row; i];                                             %#ok<AGROW>
            col = [col; j];                                             %#ok<AGROW>
        end
    end
    cost = 0;
    for t = 1:numel(row)
        cost = cost + C(row(t), col(t));
    end
end
