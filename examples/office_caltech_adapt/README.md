# Domain Adaptation on Office-Caltech10

## 1. Description

This example compares the domain adaptation methods in `kalelinear` on real images. Each method learns from labeled
images in three source domains and unlabeled images in one target domain, and is scored on the target domain.

## 2. Materials and Methods

- Data: the 10 classes shared by Office-31 [1] and Caltech-256 [2], known as Office-Caltech10 [3]

| Domain  | Number of images |
|---------|------------------|
| Amazon  | 958              |
| Caltech | 1,123            |
| DSLR    | 157              |
| Webcam  | 295              |

- Tasks: each domain is the target once, with the other three as sources, which gives four tasks
- Features: AlexNet (first fully connected layer, 4,096 features) or ResNet-50 (global average pooling, 2,048
  features), pretrained on ImageNet and not fine-tuned
- Pre-processing: each sample is scaled to unit length, then PCA fitted on all four domains (no labels) reduces
  the dimension. All methods get the same input.
- Methods:

| Group                                   | Methods                           |
|-----------------------------------------|-----------------------------------|
| Baseline trained on the sources only    | Logistic regression (Source LR)   |
| Semi-supervised classifiers             | LapSVM, LapRLS                    |
| Transformers with logistic regression   | TCA, JDA, BDA, CORAL, GFK, MIDA   |
| Domain adaptation classifiers           | ARSVM, ARRLS, CoIRSVM, CoIRLS     |

- Domain labels:
  - TCA, JDA, BDA, CORAL, GFK, ARSVM and ARRLS align two domains, so the three sources are treated as one domain.
  - MIDA, CoIRSVM and CoIRLS accept any number of domains, so they use the labels of all four domains.

- Protocol:
  - All source labels are used. Target labels are only used to compute the accuracy.
  - Hyper-parameters are selected by leave-one-source-domain-out cross-validation: each source domain is held out in
    turn as a stand-in for the target, and the values with the best mean accuracy are used. The candidate values are in
    `CV.GRID` in `config.py`. One hyper-parameter is tuned per method, plus `C` for the SVM-based methods. The real
    target domain is not used for the selection.
  - The selected values are then used to fit the method on all three sources and score it on the target.
  - JDA and BDA use target pseudo-labels, refined over several rounds. Without them, both methods only align the
    marginal distributions. If no target sample is predicted as some class, the most likely sample is assigned to it,
    because both methods need every class in both domains.
  - The results are not directly comparable with published ones, which use other features and settings. ImageNet also
    contains similar object categories, so compare each method with the baseline rather than judging it alone.

## 3. Usage

Run all four tasks:

`python main.py --cfg configs/office_caltech10_alexnet.yaml`

`python main.py --cfg configs/office_caltech10_resnet50.yaml`

Run only the task with Webcam as the target and the faster methods, as in the notebook:

`python main.py --cfg configs/tutorial.yaml`

The first run downloads the images of all four domains (about 105 MB) and the network weights, then extracts the features.
The features are cached in `../data/office_caltech/features`, so later runs skip these steps. Accuracy and runtime are
saved to `results.csv` in the output directory after each task.

Set `CV.N_JOBS` to the number of fits to run in parallel, or `CV.ENABLED: False` to skip the model selection and use the
values in `MODEL`. To run a subset, set `DATASET.TARGETS` or `MODEL.METHODS` in the config file. Every task uses
all 2,533 images, so JDA, BDA and the SVM-based methods take minutes per task.

## 4. Results

Target accuracy (%) with AlexNet features and cross-validated hyper-parameters. Each column is one target domain, with
the other three as sources. The best result in each column is in bold. The selected values are in
`results/alexnet.csv`.

| Method | Amazon | Caltech | DSLR | Webcam | Mean | Seconds per fit |
|---|---|---|---|---|---|---|
| Source LR | 89.8 | 79.3 | **96.2** | 91.9 | 89.3 | 0.2 |
| TCA | 89.5 | 78.8 | 94.3 | 86.8 | 87.3 | 21.5 |
| JDA | **92.0** | 82.6 | 94.3 | **95.9** | 91.2 | 108.5 |
| BDA | **92.0** | 81.6 | 94.9 | 95.6 | 91.0 | 141.8 |
| CORAL | 90.5 | 79.4 | 91.7 | 86.8 | 87.1 | 0.3 |
| GFK | 88.5 | 79.6 | 94.3 | 91.9 | 88.6 | 0.8 |
| MIDA | 91.2 | 83.2 | 94.9 | 89.8 | 89.8 | 24.8 |
| LapSVM | 90.3 | 80.9 | 93.6 | 84.7 | 87.4 | 19.4 |
| LapRLS | 91.3 | **85.1** | 95.5 | 93.9 | 91.5 | 13.2 |
| ARSVM | 90.9 | 81.3 | 93.0 | 91.5 | 89.2 | 13.8 |
| ARRLS | 91.4 | 84.5 | 94.9 | 94.9 | 91.4 | 2.6 |
| CoIRSVM | 90.8 | 81.7 | 93.6 | 91.9 | 89.5 | 15.6 |
| CoIRLS | **92.0** | **85.1** | 95.5 | 93.9 | **91.6** | 4.2 |

The runtime is for one fit on all sources with one thread, while eight fits ran in parallel. The methods were not all run
together, so only compare the runtimes roughly.

## 5. Related `kalelinear` API

`kalelinear.transformer`: `TCA`, `JDA`, `BDA`, `CORAL`, `GFK`, `MIDA`.

`kalelinear.estimator`: `ARSVM`, `ARRLS`, `CoIRSVM`, `CoIRLS`, `LapSVM`, `LapRLS`.

`GSDA`, `MPCA`, `CIFE` and `AJIVE` are not included because they are not domain adaptation methods for labeled sources and an unlabeled target.

## References

[1] Saenko, K., Kulis, B., Fritz, M. and Darrell, T. (2010). Adapting visual category models to new domains. In *ECCV 2010*, 213-226.

[2] Griffin, G., Holub, A. and Perona, P. (2007). [Caltech-256 Object Category Dataset](https://resolver.caltech.edu/CaltechAUTHORS:CNS-TR-2007-001). California Institute of Technology.

[3] Gong, B., Shi, Y., Sha, F. and Grauman, K. (2012). [Geodesic flow kernel for unsupervised domain adaptation](https://doi.org/10.1109/CVPR.2012.6247911). In *CVPR 2012*, 2066-2073.
