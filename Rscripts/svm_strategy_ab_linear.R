# ============================================================================
# Strategy A/B: Linear SVM 强化版 (释放 SVM 在复杂特征组合下的潜力)
#
# 针对 RBF-SVM 在 n=1432 高维小样本上的不足，本脚本做了三处改动：
#   1) 降级为 Linear SVM (kernel='linear') —— 高维有限样本下超平面更平滑、抗噪更强；
#   2) 强化正则化 —— C 网格向极小值推移 (C = 0.01, 0.1, 1, 10)，用内层 3 折
#      balanced accuracy 选择，强制拉大分类间隔、抑制过拟合；
#   3) 严苛的 Z-score 缩放 —— 每次外层 CV 折内，仅用训练集的均值/标准差对特征
#      归一化，再以同一套统计量转换测试集（绝不把测试集信息泄漏进缩放）。
#
# 策略 A: Label 0 vs (Label 1 + Label 2)   —— 激进筛查风险池
# 策略 B: 只用 Label 0 vs Label 2 训练，对 held-out Label 1 输出连续风险分
#
# 流水线与 Python 版 (lasso_svm_strategy_ab.py) 对齐：
#   单变量 Mann-Whitney/BH-FDR 筛选 -> Spearman 去冗余 -> LASSO(glmnet) 选特征
#   -> 训练折内 Z-score -> Linear SVM + C 网格调参 -> 留一序列 OOF 验证
# ============================================================================

suppressMessages({
  library(glmnet)   # LASSO 特征选择
  library(e1071)    # SVM
  library(pROC)     # ROC / AUC
})

INPUT  <- "E:/DICOM/results/ordinal_risk_all_patients_feature_label.csv"
OUTDIR <- "E:/DICOM/reports/feature_selection_ordinal_ae/strategy_ab_r_svm"
dir.create(OUTDIR, showWarnings = FALSE, recursive = TRUE)
SEED     <- 20260830
C_GRID   <- c(0.01, 0.1, 1, 10)   # 强化正则：向极小值推移
CORR_CUT <- 0.90
MAX_CAND <- 30
set.seed(SEED)

# ---------------- 特征识别 (与 Python is_feature 对齐) ----------------
META <- c("cohort","PatientID","info_match","label","label_name","label_reason",
          "main_diagnosis","main_icd","other_diagnosis","other_icd",
          "feature_source","source_Patient_ID","source_PatientID_raw","source_CT_Series",
          "source_ICD","source_AECOPD","source_COPD_BCOS")
PREFIX_RE <- "^TD_|^blur_|^wall_|^WA_|^Din_|^Dout_|^mean_|^Pi10|^Vessel_|^Lobe_|^Lung_|^Airway_|^PA_|^Diaphragm_|^pca_|^RV_|^LV_|^CAC_|^tortuosity|^n_branches|^pruning|^max_generation|^terminal|^generation|^branch|^junction"
is_feature <- function(nm) {
  !(nm %in% META) && !startsWith(nm, "info_") && (grepl("::", nm, fixed = TRUE) || grepl(PREFIX_RE, nm))
}

# ---------------- BH-FDR ----------------
bh_fdr <- function(p) {
  p <- as.numeric(p); q <- rep(NA_real_, length(p)); ok <- is.finite(p)
  if (!any(ok)) return(q)
  ord <- order(p[ok]); r <- p[ok][ord] * sum(ok) / seq_len(sum(ok))
  r <- rev(cummin(rev(r))); q[ok][ord] <- pmin(r, 1); q
}

# ---------------- 单变量二分类筛选 + 相关性去冗余 ----------------
screen_binary <- function(X, y, names, max_candidates = MAX_CAND) {
  n <- length(y); rows <- list()
  for (j in seq_along(names)) {
    x <- X[, j]; ok <- is.finite(x)
    if (sum(ok) < max(20, floor(0.5 * n))) next
    if (length(unique(x[ok])) < 2) next
    g0 <- x[ok & y == 0]; g1 <- x[ok & y == 1]
    if (length(g0) < 3 || length(g1) < 3) next
    if (length(unique(g0)) < 2 || length(unique(g1)) < 2) next
    pval <- tryCatch(wilcox.test(g0, g1)$p.value, error = function(e) NA_real_)
    a <- tryCatch(as.numeric(roc(y[ok], x[ok], quiet = TRUE)$auc), error = function(e) NA_real_)
    if (!is.finite(pval) || !is.finite(a)) next
    rows[[length(rows) + 1]] <- data.frame(feature = names[j], auc_best = max(a, 1 - a), p = pval, stringsAsFactors = FALSE)
  }
  if (length(rows) == 0) stop("No feature passed binary screening")
  out <- do.call(rbind, rows)
  out$fdr <- bh_fdr(out$p)
  ranked <- out[which(out$fdr < 0.05), ]
  ranked <- ranked[order(-ranked$auc_best, ranked$fdr), ]
  if (nrow(ranked) == 0) ranked <- out[order(-out$auc_best), ]
  pool <- head(ranked$feature, 250)
  if (length(pool) == 0) stop("Empty screening pool")
  mat <- X[, match(pool, names), drop = FALSE]
  mat <- apply(mat, 2, function(c) { c[is.na(c)] <- median(c, na.rm = TRUE); c })
  mat[is.na(mat)] <- 0
  if (ncol(mat) == 1) return(pool[1:min(max_candidates, length(pool))])
  cmat <- abs(cor(mat, method = "spearman", use = "pairwise.complete.obs"))
  cmat[is.na(cmat)] <- 0
  selected <- character(0)
  for (f in pool) {
    if (length(selected) == 0 || max(cmat[f, selected]) < CORR_CUT) selected <- c(selected, f)
    if (length(selected) >= max_candidates) break
  }
  if (length(selected) < 5) selected <- head(pool, min(max_candidates, length(pool)))
  selected
}

# ---------------- 中位数填补 (glmnet / svm 不接受 NA；仅用训练集统计量) ----------------
median_fit <- function(X) {
  med <- apply(X, 2, median, na.rm = TRUE)
  med[!is.finite(med)] <- 0
  med
}
median_apply <- function(med, X) {
  X <- as.matrix(X)
  for (j in seq_len(ncol(X))) {
    na <- is.na(X[, j])
    if (any(na)) X[na, j] <- med[j]
  }
  X
}

# ---------------- LASSO 特征选择 (glmnet, balanced weights) ----------------
fit_lasso <- function(X, y, names) {
  X <- median_apply(median_fit(X), X)
  n0 <- sum(y == 0); n1 <- sum(y == 1)
  w <- ifelse(y == 0, length(y) / (2 * n0), length(y) / (2 * n1))
  cv <- tryCatch(cv.glmnet(X, y, family = "binomial", alpha = 1, weights = w,
                           nfolds = 3, type.measure = "deviance"),
                 error = function(e) NULL)
  if (is.null(cv)) return(head(names, min(3, length(names))))
  b <- as.matrix(coef(cv, s = "lambda.min"))[-1, 1]
  sel <- names[abs(b) > 1e-7]
  if (length(sel) == 0) sel <- names[order(-abs(b))][1:min(3, length(names))]
  sel
}

# ---------------- 严苛 Z-score 缩放 (仅用训练集统计量) ----------------
zscore_fit <- function(X) {
  mu <- colMeans(X, na.rm = TRUE)
  sd <- apply(X, 2, sd, na.rm = TRUE)
  sd[!is.finite(sd) | sd == 0] <- 1
  list(mu = mu, sd = sd)
}
zscore_apply <- function(sc, X) {
  sweep(sweep(X, 2, sc$mu, "-"), 2, sc$sd, "/")
}

# ---------------- Linear SVM (balanced class weights, scale=FALSE 已由外部缩放) ----------------
fit_svm_linear <- function(Xz, y, C) {
  cls <- factor(ifelse(y == 1, "1", "0"), levels = c("0", "1"))
  cw <- c("0" = length(y) / (2 * sum(y == 0)), "1" = length(y) / (2 * sum(y == 1)))
  svm(Xz, cls, type = "C-classification", kernel = "linear", cost = C,
      class.weights = cw, probability = TRUE, scale = FALSE)
}

predict_svm_linear <- function(m, Xz) {
  p <- predict(m, Xz, probability = TRUE)
  proba <- as.numeric(attr(p, "probabilities")[, "1"])
  list(proba = proba, pred = as.integer(as.character(p)))
}

# ---------------- 内层 C 网格调参 (3 折 balanced accuracy) ----------------
tune_svm_linear <- function(Xz, y) {
  set.seed(SEED)
  # stratified 3-fold
  idx0 <- which(y == 0); idx1 <- which(y == 1)
  f0 <- sample(rep(1:3, length.out = length(idx0))); f1 <- sample(rep(1:3, length.out = length(idx1)))
  fold_id <- integer(length(y)); fold_id[idx0] <- f0; fold_id[idx1] <- f1
  best_C <- C_GRID[1]; best_score <- -Inf
  for (C in C_GRID) {
    ba <- numeric(3)
    for (k in 1:3) {
      va <- which(fold_id == k); tr <- which(fold_id != k)
      m <- fit_svm_linear(Xz[tr, , drop = FALSE], y[tr], C)
      pr <- predict_svm_linear(m, Xz[va, , drop = FALSE])
      tab <- table(factor(pr$pred, levels = 0:1), factor(y[va], levels = 0:1))
      sens <- if (sum(tab[, 2]) > 0) tab[2, 2] / sum(tab[, 2]) else NA_real_
      spec <- if (sum(tab[, 1]) > 0) tab[1, 1] / sum(tab[, 1]) else NA_real_
      ba[k] <- mean(c(sens, spec), na.rm = TRUE)
    }
    mean_ba <- mean(ba, na.rm = TRUE)
    if (is.finite(mean_ba) && mean_ba > best_score) { best_score <- mean_ba; best_C <- C }
  }
  best_C
}

# ---------------- 二分类指标 ----------------
binary_metrics <- function(y, proba, pred) {
  a <- tryCatch(as.numeric(roc(y, proba, quiet = TRUE)$auc), error = function(e) NA_real_)
  tab <- table(factor(pred, levels = 0:1), factor(y, levels = 0:1))
  acc <- sum(diag(tab)) / sum(tab)
  sens <- if (sum(tab[, 2]) > 0) tab[2, 2] / sum(tab[, 2]) else NA_real_
  spec <- if (sum(tab[, 1]) > 0) tab[1, 1] / sum(tab[, 1]) else NA_real_
  c(n = length(y), auc = a, accuracy = acc,
    balanced_accuracy = mean(c(sens, spec), na.rm = TRUE),
    sensitivity = sens, specificity = spec,
    n_pos = sum(y == 1), n_neg = sum(y == 0))
}

# ---------------- 主流程 ----------------
cat("Reading", INPUT, "...\n")
d <- read.csv(INPUT, check.names = FALSE, stringsAsFactors = FALSE)
pid_col <- "PatientID"; lab_col <- "label"; coh_col <- "cohort"
if (!(pid_col %in% colnames(d))) pid_col <- intersect(c("PatientID","patient_id","Patient_ID"), colnames(d))[1]
if (!(lab_col %in% colnames(d))) lab_col <- "Label"
if (!(coh_col %in% colnames(d))) coh_col <- "cohort"
feat_names <- colnames(d)[sapply(colnames(d), is_feature)]
d$Label <- suppressWarnings(as.integer(as.character(d[[lab_col]])))
d <- d[!is.na(d$Label) & d$Label %in% c(0, 1, 2), ]
d <- d[!duplicated(d[[pid_col]]), ]
d$cohort <- as.character(d[[coh_col]])
cat("n patients:", nrow(d), " n features:", length(feat_names), "\n")
print(table(d$cohort, d$Label, useNA = "ifany"))

X <- apply(d[, feat_names, drop = FALSE], 2, as.numeric)
storage.mode(X) <- "double"
y3 <- d$Label

cohorts <- unique(d$cohort)
oof_a <- list(); oof_b <- list(); fold_rows <- list(); selections <- list()
for (fold in seq_along(cohorts)) {
  test_g <- cohorts[fold]
  tr <- which(d$cohort != test_g); te <- which(d$cohort == test_g)
  cat("--- outer fold", fold, ": test cohort =", test_g, "---\n")

  # ================= 策略 A =================
  ya <- as.integer(y3[tr] != 0)
  cand_a <- screen_binary(X[tr, , drop = FALSE], ya, feat_names)
  idx_a <- match(cand_a, feat_names)
  sel_a <- fit_lasso(X[tr, idx_a, drop = FALSE], ya, cand_a)
  si_a <- match(sel_a, cand_a)
  med_a <- median_fit(X[tr, idx_a, drop = FALSE][, si_a, drop = FALSE])
  Xtr_a <- median_apply(med_a, X[tr, idx_a, drop = FALSE][, si_a, drop = FALSE])
  Xte_a <- median_apply(med_a, X[te, idx_a, drop = FALSE][, si_a, drop = FALSE])
  sc_a <- zscore_fit(Xtr_a)
  Xtr_a <- zscore_apply(sc_a, Xtr_a)
  Xte_a <- zscore_apply(sc_a, Xte_a)
  C_a <- tune_svm_linear(Xtr_a, ya)
  m_a <- fit_svm_linear(Xtr_a, ya, C_a)
  pr_a <- predict_svm_linear(m_a, Xte_a)
  m_a_met <- binary_metrics(as.integer(y3[te] != 0), pr_a$proba, pr_a$pred)
  fold_rows[[length(fold_rows) + 1]] <- data.frame(fold = fold, strategy = "A",
    test_cohort = test_g, best_C = C_a, n_screened = length(cand_a), n_lasso_selected = length(sel_a),
    t(m_a_met), check.names = FALSE)
  selections[[length(selections) + 1]] <- data.frame(fold = fold, strategy = "A", feature = sel_a)
  for (i in seq_along(te)) {
    oof_a[[length(oof_a) + 1]] <- data.frame(
      row_index = te[i], PatientID = d[[pid_col]][te[i]], cohort = d$cohort[te[i]],
      Label = y3[te[i]], binary_target = as.integer(y3[te[i]] != 0),
      svm_risk_probability = pr_a$proba[i], predicted = pr_a$pred[i])
  }

  # ================= 策略 B =================
  tr02 <- tr[y3[tr] %in% c(0, 2)]
  yb <- as.integer(y3[tr02] == 2)
  cand_b <- screen_binary(X[tr02, , drop = FALSE], yb, feat_names)
  idx_b <- match(cand_b, feat_names)
  sel_b <- fit_lasso(X[tr02, idx_b, drop = FALSE], yb, cand_b)
  si_b <- match(sel_b, cand_b)
  med_b <- median_fit(X[tr02, idx_b, drop = FALSE][, si_b, drop = FALSE])
  Xtr_b <- median_apply(med_b, X[tr02, idx_b, drop = FALSE][, si_b, drop = FALSE])
  Xte_b <- median_apply(med_b, X[te, idx_b, drop = FALSE][, si_b, drop = FALSE])
  sc_b <- zscore_fit(Xtr_b)
  Xtr_b <- zscore_apply(sc_b, Xtr_b)
  Xte_b <- zscore_apply(sc_b, Xte_b)
  C_b <- tune_svm_linear(Xtr_b, yb)
  m_b <- fit_svm_linear(Xtr_b, yb, C_b)
  pr_b <- predict_svm_linear(m_b, Xte_b)
  te02 <- which(y3[te] %in% c(0, 2))
  m_b_met <- binary_metrics(as.integer(y3[te][te02] == 2), pr_b$proba[te02], pr_b$pred[te02])
  fold_rows[[length(fold_rows) + 1]] <- data.frame(fold = fold, strategy = "B",
    test_cohort = test_g, best_C = C_b, n_screened = length(cand_b), n_lasso_selected = length(sel_b),
    t(m_b_met), check.names = FALSE)
  selections[[length(selections) + 1]] <- data.frame(fold = fold, strategy = "B", feature = sel_b)
  for (i in seq_along(te)) {
    oof_b[[length(oof_b) + 1]] <- data.frame(
      row_index = te[i], PatientID = d[[pid_col]][te[i]], cohort = d$cohort[te[i]],
      Label = y3[te[i]], risk_score_label2 = pr_b$proba[i], predicted_02 = pr_b$pred[i])
  }
}

a <- do.call(rbind, oof_a); a <- a[order(a$row_index), ]
b <- do.call(rbind, oof_b); b <- b[order(b$row_index), ]
write.csv(a, file.path(OUTDIR, "r_svm_strategy_a_oof_predictions.csv"), row.names = FALSE)
write.csv(b, file.path(OUTDIR, "r_svm_strategy_b_oof_risk_scores.csv"), row.names = FALSE)
fold_df <- do.call(rbind, fold_rows)
write.csv(fold_df, file.path(OUTDIR, "r_svm_strategy_ab_loco_fold_metrics.csv"), row.names = FALSE)
sel_df <- do.call(rbind, selections)
write.csv(as.data.frame(table(sel_df$feature)), file.path(OUTDIR, "r_svm_lasso_selection_frequency.csv"), row.names = FALSE)

# pooled summary
b02 <- b[b$Label %in% c(0, 2), ]
m_a <- binary_metrics(a$binary_target, a$svm_risk_probability, a$predicted)
m_b <- binary_metrics(as.integer(b02$Label == 2), b02$risk_score_label2, b02$predicted_02)
summary_df <- data.frame(
  strategy = c("A_Label0_vs_1plus2_LinearSVM", "B_Label0_vs_2_only_LinearSVM"),
  rbind(m_a, m_b), check.names = FALSE, row.names = NULL)
write.csv(summary_df, file.path(OUTDIR, "r_svm_strategy_ab_summary.csv"), row.names = FALSE)

# Label 1 risk summary
l1 <- b$risk_score_label2[b$Label == 1]
l1sum <- data.frame(n = length(l1), mean = mean(l1), median = median(l1),
                    q1 = quantile(l1, .25), q3 = quantile(l1, .75),
                    p10 = quantile(l1, .10), p90 = quantile(l1, .90),
                    proportion_below_0.4 = mean(l1 < .4),
                    proportion_gray_0.4_0.6 = mean(l1 >= .4 & l1 <= .6),
                    proportion_above_0.6 = mean(l1 > .6))
write.csv(l1sum, file.path(OUTDIR, "r_svm_strategy_b_label1_risk_summary.csv"), row.names = FALSE)
byc <- aggregate(list(n_total = b$Label), by = list(cohort = b$cohort), FUN = length)
n1 <- as.data.frame(sapply(split(b$Label == 1, b$cohort), sum)); n1$cohort <- rownames(n1); colnames(n1)[1] <- "n_label1"
med1 <- as.data.frame(sapply(split(b$risk_score_label2[b$Label == 1], b$cohort[b$Label == 1]), median)); med1$cohort <- rownames(med1); colnames(med1)[1] <- "label1_median_risk"
gz1 <- as.data.frame(sapply(split(b$risk_score_label2[b$Label == 1], b$cohort[b$Label == 1]), function(z) mean(z >= .4 & z <= .6))); gz1$cohort <- rownames(gz1); colnames(gz1)[1] <- "label1_gray_zone_fraction"
byc <- merge(byc, n1, by = "cohort", all = TRUE)
byc <- merge(byc, med1, by = "cohort", all = TRUE)
byc <- merge(byc, gz1, by = "cohort", all = TRUE)
write.csv(byc, file.path(OUTDIR, "r_svm_strategy_b_label1_by_cohort.csv"), row.names = FALSE)

cat("\n========== Pooled OOF summary ==========\n")
print(summary_df, digits = 4)
cat("\n========== Label 1 risk summary ==========\n")
print(l1sum, digits = 4)
cat("\nReport outputs in:", OUTDIR, "\n")
