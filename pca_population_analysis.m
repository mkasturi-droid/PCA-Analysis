function results = pca_population_analysis(data, labels, options)
% PCA_POPULATION_ANALYSIS
%   Principal Component Analysis for multi-population differentiation.
%   Fully generic: works with any number of features p and any number
%   of populations K >= 2.
%
% SYNTAX
%   results = pca_population_analysis(data, labels)
%   results = pca_population_analysis(data, labels, options)
%
% INPUTS
%   data    [N x p] numeric matrix or MATLAB table.
%               Rows = observations, columns = features.
%               If a table, column names are used as feature names.
%
%   labels  [N x 1] vector (numeric, logical, categorical, or cell array
%               of strings). Group membership for each row of data.
%               Example: [1 1 1 2 2 2]' or {'A','A','B','B'}'
%
%   options (optional) struct with any subset of the following fields:
%       .featureNames   [1 x p] cell array of strings. Default: {'x1','x2',...}
%       .popNames       [1 x K] cell array of strings. Default: group labels
%       .nComponents    Number of PCs to retain in output. Default: min(p, 10)
%       .chiSqAlpha     Confidence level for ellipses (0 to 1). Default: 0.95
%       .doPlots        true/false. Default: true
%       .doLOOCV        true/false. Run full LOO-CV (slow for large N). Default: true
%       .figureBase     Integer. First figure number to use. Default: 1
%
% OUTPUT
%   results  struct with fields:
%       .mu             [1 x p] pooled mean used for standardization
%       .sigma          [1 x p] pooled std  used for standardization
%       .Z              [N x p] standardized data
%       .C              [p x p] pooled correlation matrix
%       .eigenvalues    [p x 1] eigenvalues, descending
%       .V              [p x p] loading matrix (columns = PC directions)
%       .scores         [N x p] PC scores for all observations
%       .varExplained   [p x 1] % variance explained per component
%       .cumVar         [p x 1] cumulative % variance explained
%       .groupLabels    [K x 1] unique group identifiers
%       .groupScores    {K x 1} cell array, each cell is [N_k x p] scores
%       .groupMeans     [K x p] centroid of each group in full PC space
%       .hotelling      struct (only when K == 2):
%           .T2           Hotelling T^2 statistic
%           .F            F statistic
%           .df1, .df2    degrees of freedom
%           .pValue       p-value
%       .classification struct:
%           .predicted    [N x 1] training predictions (min-distance, 2 PCs)
%           .trainAcc     training accuracy (%)
%           .loocvAcc     LOO-CV accuracy (%) -- [] if doLOOCV = false
%       .reconstruction struct with fields per m = 1..nComponents:
%           .m            [nComponents x 1] retained component counts
%           .frobError    [nComponents x 1] Frobenius errors^2
%           .lostVar      [nComponents x 1] % variance lost
%
% EXAMPLE (see also demo_pca_populations.m)
%   data   = [randn(50,4) + 2; randn(50,4)];   % 100 obs, 4 features
%   labels = [ones(50,1); 2*ones(50,1)];
%   results = pca_population_analysis(data, labels);
%
% Author : Rafael Ruiz
% Date   : May 2026
% =========================================================================

% -------------------------------------------------------------------------
% 0. PARSE AND VALIDATE INPUTS
% -------------------------------------------------------------------------

% Accept MATLAB tables
if istable(data)
    varNamesFromTable = data.Properties.VariableNames;
    data = table2array(data);
else
    varNamesFromTable = {};
end

[N, p] = size(data);

% Convert labels to a consistent numeric vector + string names
[groupLabels, ~, labelIdx] = unique(labels, 'stable');
K = numel(groupLabels);

% Build default options
if nargin < 3 || isempty(options)
    options = struct();
end

opts = struct();
if ~isempty(varNamesFromTable)
    opts.featureNames = varNamesFromTable;
else
    opts.featureNames = arrayfun(@(j) sprintf('x%d', j), 1:p, 'UniformOutput', false);
end
opts.popNames    = arrayfun(@(k) sprintf('Group %s', num2str(groupLabels(k))), ...
                             1:K, 'UniformOutput', false);
opts.nComponents = min(p, 10);
opts.chiSqAlpha  = 0.95;
opts.doPlots     = true;
opts.doLOOCV     = true;
opts.figureBase  = 1;

% Override defaults with user-supplied options
fields = fieldnames(options);
for f = 1:numel(fields)
    opts.(fields{f}) = options.(fields{f});
end

assert(N == numel(labels), 'data and labels must have the same number of rows.');
assert(p >= 2,             'data must have at least 2 features.');
assert(K >= 2,             'At least 2 distinct groups are required.');

nComp = opts.nComponents;

% Color palette (cycles if K > built-in colors)
baseColors = [0.15 0.45 0.78;
              0.85 0.33 0.10;
              0.47 0.67 0.19;
              0.63 0.08 0.18;
              0.30 0.75 0.93;
              0.93 0.69 0.13;
              0.56 0.17 0.55;
              0.10 0.60 0.40];
plotColors = baseColors(mod((1:K)-1, size(baseColors,1))+1, :);

% -------------------------------------------------------------------------
% 1. STANDARDIZE
% -------------------------------------------------------------------------

mu_pool    = mean(data, 1);          % [1 x p]
sigma_pool = std(data, 0, 1);        % [1 x p]

% Guard against zero-variance features
sigma_pool(sigma_pool == 0) = 1;

Z = (data - mu_pool) ./ sigma_pool;  % [N x p]

% -------------------------------------------------------------------------
% 2. CORRELATION MATRIX AND EIGENDECOMPOSITION
% -------------------------------------------------------------------------

C = (Z' * Z) / (N - 1);             % [p x p] correlation matrix

[V, Lambda] = eig(C);
eigenvalues  = real(diag(Lambda));   % ensure real (numerical noise guard)

[eigenvalues, idx] = sort(eigenvalues, 'descend');
V = real(V(:, idx));

% Sign convention: largest-magnitude entry of each eigenvector is positive
for k = 1:p
    [~, mi] = max(abs(V(:, k)));
    if V(mi, k) < 0
        V(:, k) = -V(:, k);
    end
end

varExplained = eigenvalues / sum(eigenvalues) * 100;
cumVar       = cumsum(varExplained);

% -------------------------------------------------------------------------
% 3. PC SCORES
% -------------------------------------------------------------------------

T_full = Z * V;                      % [N x p] all scores

% Per-group scores and centroids
groupScores = cell(K, 1);
groupMeans  = zeros(K, p);
for k = 1:K
    groupScores{k} = T_full(labelIdx == k, :);
    groupMeans(k, :) = mean(groupScores{k}, 1);
end

% -------------------------------------------------------------------------
% 4. PRINT SUMMARY
% -------------------------------------------------------------------------

fprintf('\n%s\n', repmat('=', 1, 60));
fprintf('  PCA POPULATION ANALYSIS SUMMARY\n');
fprintf('%s\n', repmat('=', 1, 60));
fprintf('  Observations : %d   |   Features : %d   |   Groups : %d\n', N, p, K);
fprintf('%s\n\n', repmat('-', 1, 60));

fprintf('%-6s %12s %16s %20s\n', 'PC', 'Eigenvalue', 'Var. Expl. (%)','Cum. Var. (%)');
fprintf('%s\n', repmat('-', 1, 56));
for k = 1:nComp
    fprintf('PC%-4d %12.4f %16.2f %20.2f\n', k, eigenvalues(k), varExplained(k), cumVar(k));
end
fprintf('%s\n\n', repmat('-', 1, 56));

fprintf('%-*s', max(cellfun(@length, opts.featureNames)) + 2, 'Feature');
for k = 1:min(nComp, 5)
    fprintf('%9s', sprintf('PC%d', k));
end
fprintf('\n%s\n', repmat('-', 1, max(cellfun(@length, opts.featureNames)) + 2 + 9*min(nComp,5)));
for j = 1:p
    fprintf('%-*s', max(cellfun(@length, opts.featureNames)) + 2, opts.featureNames{j});
    for k = 1:min(nComp, 5)
        fprintf('%9.4f', V(j, k));
    end
    fprintf('\n');
end
fprintf('\n');

% Group centroids in PC space
fprintf('Group centroids in PC space (first 3 components):\n');
fmt_header = '%-15s';
for k = 1:min(3, p)
    fmt_header = [fmt_header ' %10s']; %#ok<AGROW>
end
fprintf([fmt_header '\n'], 'Group', 'PC1', 'PC2', 'PC3');
for g = 1:K
    fprintf('%-15s', opts.popNames{g});
    for k = 1:min(3, p)
        fprintf('%10.4f', groupMeans(g, k));
    end
    fprintf('\n');
end
fprintf('\n');

% -------------------------------------------------------------------------
% 5. HOTELLING T^2 TEST (K == 2 only)
% -------------------------------------------------------------------------

hotelling = struct('T2', NaN, 'F', NaN, 'df1', NaN, 'df2', NaN, 'pValue', NaN);

if K == 2
    m_test = min(2, p);
    nA     = sum(labelIdx == 1);
    nB     = sum(labelIdx == 2);

    muTA = mean(groupScores{1}(:, 1:m_test), 1)';
    muTB = mean(groupScores{2}(:, 1:m_test), 1)';

    SpA = cov(groupScores{1}(:, 1:m_test));
    SpB = cov(groupScores{2}(:, 1:m_test));
    Sp  = ((nA-1)*SpA + (nB-1)*SpB) / (nA + nB - 2);

    delta = muTA - muTB;
    T2    = (nA*nB/(nA+nB)) * (delta' * (Sp \ delta));
    F_s   = (nA + nB - m_test - 1) / (m_test*(nA + nB - 2)) * T2;
    df1   = m_test;
    df2   = nA + nB - m_test - 1;
    pVal  = 1 - fcdf(F_s, df1, df2);

    hotelling.T2     = T2;
    hotelling.F      = F_s;
    hotelling.df1    = df1;
    hotelling.df2    = df2;
    hotelling.pValue = pVal;

    fprintf('Hotelling T^2 test (2D PC space, K=2):\n');
    fprintf('  T^2 = %.4f   F = %.4f  (df1=%d, df2=%d)   p = %.2e\n', ...
        T2, F_s, df1, df2, pVal);
    if pVal < 0.05
        fprintf('  -> Populations are SIGNIFICANTLY different (alpha=0.05).\n\n');
    else
        fprintf('  -> No significant difference detected at alpha=0.05.\n\n');
    end
end

% -------------------------------------------------------------------------
% 6. MINIMUM-DISTANCE CLASSIFIER (2 PCs) + LOO-CV
% -------------------------------------------------------------------------

% Training accuracy
pred_train = minDistClassify(T_full(:, 1:2), labelIdx, groupMeans(:, 1:2));
trainAcc   = mean(pred_train == labelIdx) * 100;

fprintf('Classification (min-distance, 2 PCs):\n');
fprintf('  Training accuracy : %.1f%%\n', trainAcc);

loocvAcc = [];

if opts.doLOOCV
    fprintf('  Running LOO-CV (N=%d)... ', N);
    correct = 0;
    for i = 1:N
        cv_idx  = [1:i-1, i+1:N];
        X_cv    = data(cv_idx, :);
        y_cv    = labelIdx(cv_idx);
        x_test  = data(i, :);
        y_test  = labelIdx(i);

        % Restandardize on LOO set
        mu_cv    = mean(X_cv, 1);
        sig_cv   = std(X_cv, 0, 1);
        sig_cv(sig_cv == 0) = 1;
        Z_cv     = (X_cv - mu_cv) ./ sig_cv;
        z_test   = (x_test - mu_cv) ./ sig_cv;

        % PCA on LOO set
        C_cv     = (Z_cv' * Z_cv) / (N - 2);
        [V_cv, L_cv] = eig(C_cv);
        [~, ord]     = sort(real(diag(L_cv)), 'descend');
        V_cv         = real(V_cv(:, ord));
        for kk = 1:min(2, p)
            [~, mi] = max(abs(V_cv(:, kk)));
            if V_cv(mi, kk) < 0, V_cv(:, kk) = -V_cv(:, kk); end
        end

        T_cv      = Z_cv * V_cv(:, 1:2);
        t_test_cv = z_test * V_cv(:, 1:2);

        % Per-group centroids in LOO PC space
        uGroups   = unique(y_cv);
        cents_cv  = zeros(numel(uGroups), 2);
        for g = 1:numel(uGroups)
            cents_cv(g, :) = mean(T_cv(y_cv == uGroups(g), :), 1);
        end

        y_hat = minDistClassify(t_test_cv, y_test, cents_cv);
        correct = correct + (y_hat == y_test);
    end
    loocvAcc = correct / N * 100;
    fprintf('done.\n');
    fprintf('  LOO-CV accuracy   : %.1f%%\n\n', loocvAcc);
else
    fprintf('  (LOO-CV skipped)\n\n');
end

% -------------------------------------------------------------------------
% 7. RECONSTRUCTION ERROR
% -------------------------------------------------------------------------

mVec      = (1:nComp)';
frobErrors = zeros(nComp, 1);
lostVar    = zeros(nComp, 1);

for m = 1:nComp
    Z_hat       = T_full(:, 1:m) * V(:, 1:m)';
    frobErrors(m) = norm(Z - Z_hat, 'fro')^2;
    lostVar(m)    = sum(varExplained(m+1:end));
end

fprintf('Reconstruction error summary:\n');
fprintf('%-6s %18s %15s\n', 'm', 'Frob. error^2', 'Var. lost (%)');
fprintf('%s\n', repmat('-', 1, 42));
for m = 1:nComp
    fprintf('%-6d %18.4f %15.2f\n', m, frobErrors(m), lostVar(m));
end
fprintf('\n');

% -------------------------------------------------------------------------
% 8. ASSEMBLE RESULTS STRUCT
% -------------------------------------------------------------------------

results = struct();
results.mu             = mu_pool;
results.sigma          = sigma_pool;
results.Z              = Z;
results.C              = C;
results.eigenvalues    = eigenvalues;
results.V              = V;
results.scores         = T_full;
results.varExplained   = varExplained;
results.cumVar         = cumVar;
results.groupLabels    = groupLabels;
results.groupScores    = groupScores;
results.groupMeans     = groupMeans;
results.hotelling      = hotelling;
results.classification = struct('predicted', pred_train, ...
                                'trainAcc',  trainAcc, ...
                                'loocvAcc',  loocvAcc);
results.reconstruction = struct('m',          mVec, ...
                                'frobError',  frobErrors, ...
                                'lostVar',    lostVar);

% -------------------------------------------------------------------------
% 9. PLOTS
% -------------------------------------------------------------------------

if ~opts.doPlots
    return;
end

figN = opts.figureBase;
chiSqVal = chi2inv(opts.chiSqAlpha, 2);

% -- Figure 1: Scree plot --------------------------------------------------
figure(figN); figN = figN + 1;
clf; set(gcf, 'Name', 'Scree Plot', 'Position', [80 600 700 400]);

yyaxis left;
bar(1:nComp, eigenvalues(1:nComp), 0.5, ...
    'FaceColor', [0.2 0.5 0.8], 'EdgeColor', 'none');
ylabel('Eigenvalue', 'FontSize', 16);
ylim([0, max(eigenvalues)*1.35]);

yyaxis right;
plot(1:nComp, cumVar(1:nComp), '-o', 'Color', [0.85 0.33 0.10], ...
    'LineWidth', 2, 'MarkerSize', 8, 'MarkerFaceColor', [0.85 0.33 0.10]);
yline(95, '--k', 'LineWidth', 1.2);
ylabel('Cumulative Variance Explained (%)', 'FontSize', 16);
ylim([0, 108]);

xlabel('Principal Component', 'FontSize', 16);
title('Scree Plot', 'FontSize', 16, 'FontWeight', 'bold');
xticks(1:nComp);
xticklabels(arrayfun(@(k) sprintf('PC%d',k), 1:nComp, 'UniformOutput', false));
legend({'Eigenvalue', 'Cum. Var. Expl.', '95% threshold'}, ...
    'Location', 'east', 'FontSize', 12);
grid on; box on;

% -- Figure 2: Score plot PC1 vs PC2 with confidence ellipses -------------
figure(figN); figN = figN + 1;
clf; set(gcf, 'Name', 'PC Score Plot (PC1 vs PC2)', 'Position', [800 600 750 550]);
hold on;

hScatter = gobjects(K, 1);
for g = 1:K
    Tg = groupScores{g}(:, 1:2);
    hScatter(g) = scatter(Tg(:,1), Tg(:,2), 55, plotColors(g,:), 'filled', ...
        'MarkerEdgeColor', 'none', 'MarkerFaceAlpha', 0.7);
    drawEllipse(groupMeans(g, 1:2), cov(Tg), chiSqVal, plotColors(g,:));
    plot(groupMeans(g,1), groupMeans(g,2), 'p', 'Color', plotColors(g,:), ...
        'MarkerSize', 14, 'MarkerFaceColor', plotColors(g,:));
end

xlabel(sprintf('PC1 (%.1f%% variance explained)', varExplained(1)), 'FontSize', 22);
ylabel(sprintf('PC2 (%.1f%% variance explained)', varExplained(2)), 'FontSize', 22);
title('Human Male & Female PCA Score Plot', 'FontSize', 22, 'FontWeight', 'bold');

% Add reference lines before creating the legend
hx = xline(0, '--k', 'Alpha', 0.3);
hy = yline(0, '--k', 'Alpha', 0.3);

% Explicitly exclude reference lines from the legend
hx.HandleVisibility = 'off';
hy.HandleVisibility = 'off';

% Include only the scatter groups
hLeg = legend(hScatter, opts.popNames, ...
    'Location', 'best', ...
    'FontSize', 18);

% Prevent additional objects from being added automatically
hLeg.AutoUpdate = 'off';

grid on;
box on;

% -- Figure 3: Biplot (scores + loading arrows) ---------------------------
figure(figN); figN = figN + 1;
clf; set(gcf, 'Name', 'Biplot', 'Position', [80 50 750 550]);
hold on;

scaleScore = 0.35;
for g = 1:K
    Tg = groupScores{g}(:, 1:2);
    scatter(Tg(:,1)*scaleScore, Tg(:,2)*scaleScore, 40, plotColors(g,:), ...
        'filled', 'MarkerEdgeColor', 'none', 'MarkerFaceAlpha', 0.5);
end

arrowScale = sqrt(eigenvalues(1:2))';
maxLabel   = max(cellfun(@length, opts.featureNames));

for j = 1:p
    dx = V(j,1) * arrowScale(1);
    dy = V(j,2) * arrowScale(2);
    quiver(0, 0, dx, dy, 0, 'k', 'LineWidth', 1.6, ...
        'MaxHeadSize', 0.6, 'AutoScale', 'off');
     if strcmp(opts.featureNames{j}, 'InsolubleCollagen')
    yOffset = 0.05;
elseif strcmp(opts.featureNames{j}, 'SolubleCollagen')
    yOffset = -0.05;
else
    yOffset = 0;
end
    text(dx*1.13, dy*1.13 +  yOffset, opts.featureNames{j}, 'FontSize', 15, ...
        'HorizontalAlignment', 'center', 'FontWeight', 'bold');
end

xlabel('PC1', 'FontSize', 16);
ylabel('PC2', 'FontSize', 16);
title('Biplot: Scores and Loading Vectors', 'FontSize', 16, 'FontWeight', 'bold');
legend(opts.popNames, 'Location', 'best', 'FontSize', 12);
xline(0, '--k', 'Alpha', 0.3);
yline(0, '--k', 'Alpha', 0.3);
grid on; box on;

% -- Figure 4: Loading heatmap (all features x retained components) --------
figure(figN); figN = figN + 1;
clf; set(gcf, 'Name', 'Loading Heatmap', ...
    'Position', [800 50 max(400, 120*nComp + 150) max(300, 35*p + 100)]);

imagesc(V(:, 1:nComp));
colormap(redblue_colormap(256));
clim([-1 1]);
colorbar;

xticks(1:nComp);
xticklabels(arrayfun(@(k) sprintf('PC%d', k), 1:nComp, 'UniformOutput', false));
yticks(1:p);
yticklabels(opts.featureNames);
xlabel('Principal Component', 'FontSize', 16);
title('Loading Heatmap (feature contributions to each PC)', ...
    'FontSize', 16, 'FontWeight', 'bold');

% Annotate each cell with loading value
for jj = 1:p
    for kk = 1:nComp
        val = V(jj, kk);
        txtColor = 'w';
        if abs(val) < 0.5, txtColor = 'k'; end
        text(kk, jj, sprintf('%.2f', val), ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment',   'middle', ...
            'FontSize', 10, 'Color', txtColor);
    end
end
box on;

% -- Figure 5: Reconstruction error curve ---------------------------------
figure(figN); figN = figN + 1; %#ok<NASGU>
clf; set(gcf, 'Name', 'Reconstruction Error', 'Position', [80 400 650 380]);

yyaxis left;
plot(mVec, frobErrors, '-o', 'Color', [0.2 0.5 0.8], ...
    'LineWidth', 2, 'MarkerSize', 8, 'MarkerFaceColor', [0.2 0.5 0.8]);
ylabel('Frobenius Error^2', 'FontSize', 16);

yyaxis right;
plot(mVec, lostVar, '-s', 'Color', [0.85 0.33 0.10], ...
    'LineWidth', 2, 'MarkerSize', 8, 'MarkerFaceColor', [0.85 0.33 0.10]);
ylabel('Variance Lost (%)', 'FontSize', 16);

xlabel('Retained Components (m)', 'FontSize', 16);
title('PCA Reconstruction Error vs. Retained Components', ...
    'FontSize', 16, 'FontWeight', 'bold');
xticks(mVec);
legend({'Frobenius error^2', 'Var. lost (%)'}, 'Location', 'northeast', 'FontSize', 12);
grid on; box on;

end   % end of main function


% =========================================================================
% LOCAL HELPER: minimum-distance classifier
% =========================================================================
function pred = minDistClassify(scores, labelIdx, centroids)
% MINDISTCLASSIFY  Assign each row of scores to the nearest centroid.
%   scores    [N x m]
%   labelIdx  [N x 1] numeric labels
%   centroids [K x m] one centroid per group (same row order as unique labels)

    N  = size(scores, 1);
    K  = size(centroids, 1);
    pred = zeros(N, 1);
    for i = 1:N
        dists = zeros(K, 1);
        for g = 1:K
            dists(g) = norm(scores(i, :) - centroids(g, :));
        end
        [~, best] = min(dists);
        pred(i)   = best;
    end
end


% =========================================================================
% LOCAL HELPER: draw confidence ellipse in current axes
% =========================================================================
function drawEllipse(mu, Sigma, chiSqVal, color)
% DRAWELLIPSE  Plot a confidence ellipse defined by
%   (x-mu)' * inv(Sigma) * (x-mu) = chiSqVal

    theta  = linspace(0, 2*pi, 360);
    circle = [cos(theta); sin(theta)];
    [eigVec, eigVal] = eig(Sigma);
    ellipse = eigVec * sqrt(eigVal * chiSqVal) * circle;
    plot(mu(1) + ellipse(1,:), mu(2) + ellipse(2,:), '-', ...
        'Color', color, 'LineWidth', 2);
end


% =========================================================================
% LOCAL HELPER: red-white-blue diverging colormap
% =========================================================================
function cmap = redblue_colormap(n)
% REDBLUE_COLORMAP  Diverging colormap: blue -> white -> red

    if nargin < 1, n = 256; end
    half = floor(n/2);
    % Blue to white
    bw = [linspace(0.2, 1, half)', linspace(0.4, 1, half)', linspace(0.8, 1, half)'];
    % White to red
    wr = [linspace(1, 0.8, n-half)', linspace(1, 0.2, n-half)', linspace(1, 0.1, n-half)'];
    cmap = [bw; wr];
end
