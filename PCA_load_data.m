clc; clear; close all;

%% Loading Data
filename = 'ECM_PCA_Data.xlsx';
T = readtable(filename, 'VariableNamingRule', 'preserve');

disp('Imported column names:')
disp(T.Properties.VariableNames')

%% Find columns automatically
varNames = T.Properties.VariableNames;

cleanVarNames = lower(regexprep(string(varNames), ...
    '[^a-zA-Z0-9]', ''));

groupCol = find(cleanVarNames == "group");

insolCol = find(cleanVarNames == "insolublecollagen");
solCol   = find(cleanVarNames == "solublecollagen");
elasCol  = find(cleanVarNames == "elastin");
sgagCol  = find(cleanVarNames == "sgag");

%% Error check
selectedCols = [groupCol, insolCol, solCol, elasCol, sgagCol];

assert(numel(selectedCols) == 5 && ...
    numel(unique(selectedCols)) == 5, ...
    'Missing or duplicated column selection.');

%% Verify selected columns
disp('Selected columns:');
disp(T.Properties.VariableNames(selectedCols)');

%% Extract group labels
population = string(T{:, groupCol});
population = strtrim(population);

%% Keep only male and female human native samples
keepRows = population == "Male" | population == "Female";
population = population(keepRows);

%% Extract numerical feature matrix
X = [ ...
    T{keepRows, insolCol}, ...
    T{keepRows, solCol}, ...
    T{keepRows, elasCol}, ...
    T{keepRows, sgagCol} ...
];

%% Validate PCA input data
disp('PCA input matrix:');
disp(X);

disp('Correlation matrix:');
disp(corrcoef(X));

fprintf('Number of observations: %d\n', size(X,1));
fprintf('Number of features: %d\n', size(X,2));
fprintf('Rank of standardized matrix: %d\n', rank(zscore(X)));

assert(~isequal(X(:,1), X(:,2)), ...
    'ERROR: Insoluble and soluble collagen columns are identical.');

assert(all(isfinite(X(:))), ...
    'ERROR: Missing or nonfinite PCA input values.');
%% PCA Options
opts.featureNames = {'InsolubleCollagen', 'SolubleCollagen', 'Elastin', 'sGAG'};
opts.popNames     = {'Male', 'Female'};
opts.nComponents  = 4;
opts.chiSqAlpha   = 0.95;
opts.doLOOCV      = true;
opts.figureBase   = 1;

%% Call function
results = pca_population_analysis(X, population, opts);

%% Output
fprintf('PC1 explains %.1f%% of variance.\n', results.varExplained(1));

if isfield(results, 'classification') && isfield(results.classification, 'loocvAcc')
    fprintf('LOO-CV accuracy: %.1f%%\n', results.classification.loocvAcc);
end