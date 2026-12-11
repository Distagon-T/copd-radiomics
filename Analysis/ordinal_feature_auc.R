#!/usr/bin/env Rscript
# -*- coding: UTF-8 -*-
# 三分类AE风险任务的feature AUC初筛。
#
# 这是对旧Rscripts的项目化整合：
#   refine.R / wilcox.R       -> rank ROC-AUC + Wilcoxon检验
#   wilcox_Kruskal.R          -> 三分类Kruskal-Wallis及两两分析
#   classify.R / dca.r        -> 保留给后续one-vs-rest或multinomial模型阶段
#   surv_R.R                  -> 当前三分类任务不使用
#
# 用法：
#   Rscript Analysis/ordinal_feature_auc.R \
#     E:/DICOM/results/ordinal_risk_all_patients_feature_label.csv \
#     E:/DICOM/results/ordinal_feature_auc_r

args <- commandArgs(trailingOnly = TRUE)
input <- if (length(args) >= 1) args[[1]] else "E:/DICOM/results/ordinal_risk_all_patients_feature_label.csv"
outdir <- if (length(args) >= 2) args[[2]] else "E:/DICOM/results/ordinal_feature_auc_r"
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

dat <- read.csv(input, header = TRUE, check.names = FALSE, stringsAsFactors = FALSE,
                na.strings = c("", "NA", "NaN", "null"))
if (!"label" %in% names(dat)) stop("输入表缺少label列")
dat$label <- suppressWarnings(as.integer(dat$label))
dat <- dat[dat$label %in% c(0L, 1L, 2L), , drop = FALSE]

prefixes <- c("TD_", "blur_", "wall_", "WA_", "Din_", "Dout_", "mean_", "Pi10",
              "Vessel_", "Lobe_", "Lung_", "Airway_", "PA_", "Diaphragm_", "pca_",
              "RV_", "LV_", "CAC_", "tortuosity", "n_branches", "pruning",
              "max_generation", "terminal", "generation", "branch", "junction")
meta <- c("cohort", "PatientID", "info_match", "label", "label_name", "label_reason",
          "main_diagnosis", "main_icd", "other_diagnosis", "other_icd", "feature_source",
          "source_Patient_ID", "source_PatientID_raw", "source_CT_Series", "source_ICD",
          "source_AECOPD", "source_COPD_BCOS")
is_feature <- function(n) {
  !(n %in% meta) && !grepl("^info_", n) &&
    (grepl("::", n, fixed = TRUE) || any(startsWith(n, prefixes)))
}
features <- names(dat)[vapply(names(dat), is_feature, logical(1))]

auc_rank <- function(x, y) {
  n1 <- sum(y == 1); n0 <- sum(y == 0)
  r <- rank(c(x[y == 1], x[y == 0]), ties.method = "average")
  (sum(r[seq_len(n1)]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

two_group <- function(x, y) {
  x0 <- x[y == 0]; x1 <- x[y == 1]
  auc <- auc_rank(x, y)
  p <- suppressWarnings(wilcox.test(x0, x1, exact = FALSE)$p.value)
  sp <- sqrt((var(x0) + var(x1)) / 2)
  d <- if (is.finite(sp) && sp > 0) (mean(x1) - mean(x0)) / sp else NA_real_
  c(auc = auc, auc_best = max(auc, 1 - auc), auc_dev = abs(auc - .5), p_mwu = p, cohens_d = d)
}

ovr <- list(); pair <- list(); kw <- list()
for (feature in features) {
  xall <- suppressWarnings(as.numeric(dat[[feature]]))
  for (cls in 0:2) {
    ok <- is.finite(xall)
    y <- as.integer(dat$label[ok] == cls)
    x <- xall[ok]; n1 <- sum(y == 1); n0 <- sum(y == 0)
    if (n1 < 5 || n0 < 5 || sd(x) == 0) next
    z <- two_group(x, y)
    ovr[[length(ovr) + 1L]] <- data.frame(feature = feature, comparison = paste0("class_", cls, "_vs_rest"), class = cls,
      n = length(x), n_pos = n1, n_neg = n0, auc = z["auc"], auc_best = z["auc_best"], auc_dev = z["auc_dev"],
      cohens_d = z["cohens_d"], p_mwu = z["p_mwu"], stringsAsFactors = FALSE)
  }
  for (zpair in list(c(0, 1), c(0, 2), c(1, 2))) {
    low <- zpair[1]; high <- zpair[2]
    ok <- is.finite(xall) & dat$label %in% c(low, high)
    y <- as.integer(dat$label[ok] == low); x <- xall[ok]
    n1 <- sum(y == 1); n0 <- sum(y == 0)
    if (n1 < 5 || n0 < 5 || sd(x) == 0) next
    z <- two_group(x, y)
    pair[[length(pair) + 1L]] <- data.frame(feature = feature, comparison = paste0("class_", low, "_vs_class_", high),
      positive_class = low, negative_class = high, n = length(x), n_positive = n1, n_negative = n0,
      auc = z["auc"], auc_best = z["auc_best"], auc_dev = z["auc_dev"], cohens_d = z["cohens_d"], p_mwu = z["p_mwu"], stringsAsFactors = FALSE)
  }
  groups <- lapply(0:2, function(cls) xall[is.finite(xall) & dat$label == cls])
  if (all(vapply(groups, length, integer(1)) >= 5L)) {
    p <- kruskal.test(groups)$p.value
    kw[[length(kw) + 1L]] <- data.frame(feature = feature, n = sum(vapply(groups, length, integer(1))),
      n_class0 = length(groups[[1]]), n_class1 = length(groups[[2]]), n_class2 = length(groups[[3]]),
      kruskal_h = unname(kruskal.test(groups)$statistic), p_kruskal = p, stringsAsFactors = FALSE)
  }
}

ovr <- if (length(ovr)) do.call(rbind, ovr) else data.frame()
pair <- if (length(pair)) do.call(rbind, pair) else data.frame()
kw <- if (length(kw)) do.call(rbind, kw) else data.frame()
if (nrow(ovr)) { ovr$fdr_bh <- p.adjust(ovr$p_mwu, method = "BH"); ovr <- ovr[order(-ovr$auc_best, ovr$p_mwu), ] }
if (nrow(pair)) { pair$fdr_bh <- p.adjust(pair$p_mwu, method = "BH"); pair <- pair[order(-pair$auc_best, pair$p_mwu), ] }
if (nrow(kw)) { kw$fdr_bh <- p.adjust(kw$p_kruskal, method = "BH"); kw <- kw[order(kw$fdr_bh, kw$p_kruskal), ] }

write.csv(ovr, file.path(outdir, "feature_auc_ovr_all.csv"), row.names = FALSE, fileEncoding = "UTF-8")
write.csv(pair, file.path(outdir, "feature_auc_pairwise_all.csv"), row.names = FALSE, fileEncoding = "UTF-8")
write.csv(kw, file.path(outdir, "feature_kruskal_all.csv"), row.names = FALSE, fileEncoding = "UTF-8")
cat("Rows:", nrow(dat), "Features:", length(features), "OVR:", nrow(ovr), "Pairwise:", nrow(pair), "Kruskal:", nrow(kw), "\n")
