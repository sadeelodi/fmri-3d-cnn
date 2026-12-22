# Technical methodology

## Provenance and scope

The official ISEF 2024 finalist record documents the original research objective: an fMRI comparison across mental-health groups among cancer patients and a separate AI-assisted support application. It does not document an exact CNN architecture, split protocol, Grad-CAM implementation or classifier scores. The reconstructed code makes new choices. These should never be retroactively attributed to the original study. The original cohort size and hospital collaboration are researcher recollections, not claims independently established by the public abstract. The intervention outcome in that abstract is not an image-classification metric.

## Data representation

A NIfTI fMRI scan is a floating-point array of shape (X,Y,Z,T) with a spatial affine. Clinical BOLD fMRI is time-dependent, unlike structural MRI. The demo creates an independent artificial oscillation in a Gaussian-shaped region of a masked sphere. Class 0 embeds the signal at negative first-axis coordinates; class 1 embeds it at positive coordinates. There is no human anatomy or diagnosis.

For voxel v, compute the sample standard deviation across T frames:

    sigma(v) = sqrt(sum_t (s(v,t) - mean_t s(v,t))^2 / (T-1))

This reduces 4D input to a 3D temporal variability map. It preserves spatial location of variability differences but discards time ordering and connectivity. Motion, physiological noise, scanner differences and other confounders can all affect this feature in actual data; it is not a validated biomarker.

Nilearn linearly resamples each map to the supplied 3D grid and nearest-neighbor resamples the mask. Resampling does not estimate registration. For actual scans the starting image must already be appropriately registered and corrected. Standardize within the fixed reference-space mask:

    Z(v) = (sigma_grid(v) - mean_mask(sigma_grid)) / std_mask(sigma_grid)

Outside-mask values are zero. Result shape is (1,X,Y,Z). Each scan is transformed independently; no dataset-wide normalization uses validation/test data.

## Model and objective

Three 3×3×3 convolutional kernels (8, 16, 24 output channels) extract local volumetric features. ReLU provides nonlinearity, max-pooling reduces spatial size, and group normalization does not rely on batch-wide running statistics. Adaptive average pooling to 2×2×2 preserves coarse location. The classifier flattens to 192 features, applies dropout and emits two logits.

    cross_entropy = -log(exp(z_y) / sum_c exp(z_c))

AdamW optimizes the model. Validation cross-entropy selects the checkpoint. The baseline uses eight octant means, standardized using only train data, followed by L2-regularized logistic regression.

## Splitting and evaluation

Manifest validation requires one scan per unique participant and rejects repeated paths. Stratified splits are approximately 60% train, 20% validation and 20% test. This cannot detect renamed duplicates, relatives or site confounding; actual study protocols must address those explicitly. Do not tune on the held-out test. Ten artificial test subjects provide limited precision; high results are not clinical evidence.

Accuracy, balanced accuracy, F1, sensitivity and specificity relative to artificial labels, ROC AUC and a confusion matrix are recorded. AUC is computed on continuous class-1 scores, not thresholded predictions. For actual research, define labels/exclusions before modelling, use appropriate grouped/nested cross-validation, evaluate on an independent external dataset and quantify uncertainty.

## 3D Grad-CAM

For target class c, differentiate its pre-softmax logit z_c with respect to feature map A_k at the final convolutional block:

    alpha_k^c = mean_(i,j,l) (d z_c / d A_k(i,j,l))
    CAM^c = ReLU(sum_k alpha_k^c A_k)

Interpolate the coarse heatmap to the grid and divide by its maximum. The test visualization uses the predicted class and preset first test subject. The orthogonal slices pass through the heatmap peak (or grid center if zero). The result indicates relative model saliency; it does not prove reliable anatomy, causality or validity. Occlusion and parameter-randomization checks would help assess faithfulness.

## Extensions

Potential work includes time-aware features, an appropriate approved public dataset, validation of nuisance-correction pipelines, explicit confounding controls, nested subject-level cross-validation, external validation, and independent reproduction of historical results if approvals and data become available.
