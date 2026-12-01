# ADHD_DLiP overview

This project investigates whether learned features from pupil-diameter time series can distinguish children with ADHD from controls and how these predictions compare with a hand-engineered-feature baseline and a general-purpose LLM. The proposal specifies a 1D CNN, with an LSTM variant, using the public ADHD Pupil Size Dataset. Balanced accuracy, ROC-AUC, cross-validation, and bootstrap confidence intervals are planned for evaluation. Medication-state classification and an autoencoder trained on control trials are optional extensions.

Reference publication: [A Robust Machine Learning Based Framework for the Automated Detection of ADHD Using Pupillometric Biomarkers and Time Series Analysis](https://doi.org/10.1038/s41598-021-95673-5)

## Purpose

Explore when deep learning is useful on a small biomedical dataset and compare neural networks, a general-purpose LLM, and a feature-based baseline.

## Research topics

- [Machine learning](http://edamontology.org/topic_3474)
- [Neurobiology](http://edamontology.org/topic_3304)
- [Statistics and probability](http://edamontology.org/topic_2269)

## Problem

The reference study classified ADHD using engineered pupillometric features. This project asks whether features learned directly from pupil time series can improve classification and whether medication state is easier to distinguish than diagnosis.

## Programming languages

- Python >=3.12

## Functions and operations

- [Standardisation and normalisation](http://edamontology.org/operation_3435) - Planned: standardise pupil-diameter time series, including z-score normalisation, to prepare comparable traces for model training and the LLM comparison.
- [Statistical modelling](http://edamontology.org/operation_3664) - Planned: fit and compare 1D CNN and LSTM classification models using pupil responses. An autoencoder trained on control trials is an optional extension for comparing reconstruction errors.
- [Classification](http://edamontology.org/operation_2990) - Planned primary task: assign participant pupil responses to ADHD or control using trained neural networks and compare their predictions with an LLM given averaged, downsampled traces or plots. On-medication versus off-medication classification is an optional extension.
- [Statistical calculation](http://edamontology.org/operation_2238), [Statistical inference](http://edamontology.org/operation_3658) - Planned: compare predictive performance using balanced accuracy and ROC-AUC, with cross-validation and bootstrap confidence intervals to quantify uncertainty.

## Interfaces

- Command-line tool (Stable)

## Platform support

- Platform independent
