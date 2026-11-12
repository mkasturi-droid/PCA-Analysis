clc; clear; close all;

%% Loading Data
load population.mat % Population 
load X.mat          % Samples

opts.featureNames = {'InsolubleCollagen', 'SolubleCollagen', 'Elastin', 'sGAG'};
opts.popNames     = {'Pigs', 'Humans'};
opts.nComponents  = 4;
opts.chiSqAlpha   = 0.95;
opts.doLOOCV      = true;
opts.figureBase   = 1;

% -- Call function -- (input is just the data matrix and labels)
results = pca_population_analysis(X, population, opts);

% -- Access any output field programmatically --
fprintf('PC1 explains %.1f%% of variance.\n', results.varExplained(1));
fprintf('LOO-CV accuracy: %.1f%%\n', results.classification.loocvAcc);

