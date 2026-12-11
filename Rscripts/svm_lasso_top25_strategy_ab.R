# ============================================================================
# SVM 分类：使用 LASSO top-k 特征（策略 A/B）
# ----------------------------------------------------------------------------
# 设计思路（按你的要求）：
#   1) 先在全体训练人群上跑一次 LASSO (glmnet, family="binomial", alpha=1)，
#      按 |系数| 从大到小取 TOP_K 个特征，作为 SVM 的【固定输入特征】；
#   2) 再用这 TOP_K 个特征做 leave-one-cohort-out 的 SVM 分类验证；
#   3) 策略 A = Label 0 vs (Label 1 + 2)；策略 B = 只用 Label 0 vs 2 训练，
#      并对 held-out Label 1 输出连续风险分 P(Label 2)。
#
# 所有关键参数都集中在下面【可调参数】区，方便你自己调整。
# ============================================================================

suppressMessages({
  library(glmnet)   # LASSO 特征选择
  library(e1071)    # SVM
  library(pROC)     # ROC / AUC
})

# ---------------- 可调参数（你在这里改） ----------------
INPUT         <- "E:/DICOM/results/ordinal_risk_all_patients_feature_label.csv"
OUTDIR        <- "E:/DICOM/reports/feature_selection_ordinal_ae/svm_lasso_top25"

TOP_K         <- 25                    # LASSO 保留的 top 特征数（可改 10/20/30...）
STRATEGIES    <- c("A", "B")           # 要跑的策略（可只跑 "A" 或 "B"）
KERNEL        <- "linear"              # SVM 核："linear" 或 "radial"
GAMMA         <- NULL                  # 仅 radial 用；NULL=默认(1/n_feature)，可设 0.01/0.1
C_GRID        <- c(0.01, 0.1, 1, 10)   # 正则化 C 网格（含极小值=强正则化）
BALANCED      <- TRUE                  # TRUE=类别平衡权重；FALSE=不权重
STRICT_ZSCORE <- TRUE                  # TRUE=每折内用训练集均值/方差 Z-score 变换测试集
SELECT_IN_FOLD <- FALSE                # FALSE=全体数据一次 LASSO 取 top-k 固定特征；
                                       # TRUE=每个外层训练折内重新做 LASSO（严格无泄漏，更严谨）
LAMBDA        <- "lambda.min"          # glmnet 选 lambda：lambda.min / lambda.1se
ALPHA_GRID    <- c(1, 0.8, 0.5)        # 弹性网混合系数 alpha：1=纯LASSO，<1 引入 L2（自动选最优）
SEED          <- 20260830
set.seed(SEED)

# ---------------- 数据读取与特征识别 ----------------
META <- c("cohort","PatientID","info_match","label","label_name","label_reason",
          "main_diagnosis","main_icd","other_diagnosis","other_icd",
          "feature_source","source_Patient_ID","source_PatientID_raw","source_CT_Series",
          "source_ICD","source_AECOPD","source_COPD_BCOS")
PREFIX_RE <- "^TD_|^blur_|^wall_|^WA_|^Din_|^Dout_|^mean_|^Pi10|^Vessel_|^Lobe_|^Lung_|^Airway_|^PA_|^Diaphragm_|^pca_|^RV_|^LV_|^CAC_|^tortuosity|^n_branches|^pruning|^max_generation|^terminal|^generation|^branch|^junction"
is_feature <- function(nm) {
  !(nm %in% META) && !startsWith(nm, "info_") &&
    (grepl("::", nm, fixed = TRUE) || grepl(PREFIX_RE, nm))
}

cat("Reading", INPUT, "...\n")
d <- read.csv(INPUT, check.names = FALSE, stringsAsFactors = FALSE)
pid_col <- if ("PatientID" %in% colnames(d)) "PatientID" else intersect(c("PatientID","patient_id","Patient_ID"), colnames(d))[1]
lab_col <- if ("label" %in% colnames(d)) "label" else "Label"
coh_col <- if ("cohort" %in% colnames(d)) "cohort" else "cohort"
feat_names <- colnames(d)[sapply(colnames(d), is_feature)]
d$Label <- suppressWarnings(as.integer(as.character(d[[lab_col]])))
d <- d[!is.na(d$Label) & d$Label %in% c(0, 1, 2), ]
d <- d[!duplicated(d[[pid_col]]), ]
d$cohort <- as.character(d[[coh_col]])
X_all <- apply(d[, feat_names, drop = FALSE], 2, as.numeric)
cat("n patients:", nrow(d), " n features:", length(feat_names), "\n")

# ---------------- 工具函数 ----------------
median_fit <- function(X) { m <- apply(X, 2, median, na.rm = TRUE); m[!is.finite(m)] <- 0; m }
median_apply <- function(med, X) {
  X <- as.matrix(X)
  for (j in seq_len(ncol(X))) { na <- is.na(X[, j]); if (any(na)) X[na, j] <- med[j] }
  X
}
zscore_fit <- function(X) {
  mu <- colMeans(X, na.rm = TRUE); sd <- apply(X, 2, sd, na.rm = TRUE)
  sd[!is.finite(sd) | sd == 0] <- 1
  list(mu = mu, sd = sd)
}
zscore_apply <- function(sc, X) sweep(sweep(X, 2, sc$mu, "-"), 2, sc$sd, "/")

# 弹性网(glmnet) top-k 特征：在 ALPHA_GRID 上循环，按 CV deviance 选最优 alpha，
# 再取该模型 |系数| 最大的 k 个特征。返回 list(features=..., alpha=...)
lasso_topk <- function(X, y, k = TOP_K) {
  X <- median_apply(median_fit(X), X)
  if (BALANCED) {
    n0 <- sum(y == 0); n1 <- sum(y == 1)
    w <- ifelse(y == 0, length(y) / (2 * n0), length(y) / (2 * n1))
  } else w <- rep(1, length(y))
  best <- NULL; best_cvm <- Inf
  for (a in ALPHA_GRID) {
    cv <- tryCatch(cv.glmnet(X, y, family = "binomial", alpha = a, weights = w,
                             nfolds = 3, type.measure = "deviance"),
                   error = function(e) NULL)
    if (is.null(cv)) next
    i <- which.min(cv$cvm)
    if (cv$cvm[i] < best_cvm) { best_cvm <- cv$cvm[i]; best <- list(cv = cv, alpha = a) }
  }
  if (is.null(best)) stop("glmnet failed for all ALPHA_GRID")
  b <- as.matrix(coef(best$cv, s = LAMBDA))[-1, 1]
  ord <- order(abs(b), decreasing = TRUE)
  top <- colnames(X)[ord[seq_len(min(k, length(ord)))]]
  list(features = top[!is.na(top)], alpha = best$alpha)
}

# SVM 拟合/预测（支持 linear / radial）
fit_svm <- function(Xz, y, C) {
  cls <- factor(ifelse(y == 1, "1", "0"), levels = c("0", "1"))
  args <- list(x = Xz, y = cls, type = "C-classification", kernel = KERNEL,
               cost = C, probability = TRUE, scale = FALSE)
  if (BALANCED) args$class.weights <- c("0" = length(y) / (2 * sum(y == 0)),
                                        "1" = length(y) / (2 * sum(y == 1)))
  if (KERNEL == "radial" && !is.null(GAMMA)) args$gamma <- GAMMA
  do.call(svm, args)
}
predict_svm <- function(m, Xz) {
  p <- predict(m, Xz, probability = TRUE)
  dv <- as.numeric(attr(p, "decision.values")[, 1])   # 正值偏向 levels[1]="0"
  list(proba = as.numeric(attr(p, "probabilities")[, "1"]),
       dv    = dv,
       pred  = as.integer(as.character(p)))
}

# 内层 3 折调 C（balanced accuracy）
tune_svm <- function(Xz, y) {
  set.seed(SEED)
  idx0 <- which(y == 0); idx1 <- which(y == 1)
  fold_id <- integer(length(y))
  fold_id[idx0] <- sample(rep(1:3, length.out = length(idx0)))
  fold_id[idx1] <- sample(rep(1:3, length.out = length(idx1)))
  best_C <- C_GRID[1]; best_score <- -Inf
  for (C in C_GRID) {
    ba <- numeric(3)
    for (k in 1:3) {
      va <- which(fold_id == k); tr <- which(fold_id != k)
      m <- fit_svm(Xz[tr, , drop = FALSE], y[tr], C)
      pr <- predict_svm(m, Xz[va, , drop = FALSE])
      tab <- table(factor(pr$pred, levels = 0:1), factor(y[va], levels = 0:1))
      sens <- if (sum(tab[, 2]) > 0) tab[2, 2] / sum(tab[, 2]) else NA_real_
      spec <- if (sum(tab[, 1]) > 0) tab[1, 1] / sum(tab[, 1]) else NA_real_
      ba[k] <- mean(c(sens, spec), na.rm = TRUE)
    }
    mba <- mean(ba, na.rm = TRUE)
    if (is.finite(mba) && mba > best_score) { best_score <- mba; best_C <- C }
  }
  best_C
}

binary_metrics <- function(y, dv, pred) {
  a <- tryCatch(as.numeric(roc(y, -dv, quiet = TRUE)$auc), error = function(e) NA_real_)  # AUC 用 decision value
  tab <- table(factor(pred, levels = 0:1), factor(y, levels = 0:1))
  sens <- if (sum(tab[, 2]) > 0) tab[2, 2] / sum(tab[, 2]) else NA_real_
  spec <- if (sum(tab[, 1]) > 0) tab[1, 1] / sum(tab[, 1]) else NA_real_
  c(n = length(y), auc = a, accuracy = sum(diag(tab)) / sum(tab),
    balanced_accuracy = mean(c(sens, spec), na.rm = TRUE),
    sensitivity = sens, specificity = spec,
    n_pos = sum(y == 1), n_neg = sum(y == 0))
}

# ---------------- ROC 绘图 (pROC) ----------------
save_roc_plot <- function(y, score, fname, title) {
  dir.create(file.path(OUTDIR, "figs"), showWarnings = FALSE, recursive = TRUE)
  roc_obj <- roc(y, score, quiet = TRUE)
  png(file.path(OUTDIR, "figs", fname), width = 1200, height = 1000, res = 150)
  plot(roc_obj, print.auc = TRUE, auc.polygon = TRUE, grid = TRUE,
       main = title, legacy.axes = TRUE)
  dev.off()
  invisible(roc_obj)
}

# ---------------- 主流程（逐策略） ----------------
dir.create(OUTDIR, showWarnings = FALSE, recursive = TRUE)
cohorts <- unique(d$cohort)
saved_oof <- list(); saved_l1 <- list()

for (s in STRATEGIES) {
  cat("\n=========== Strategy", s, "===========\n")

  # 定义该策略的训练人群与二分类目标
  if (s == "A") {
    keep <- seq_len(nrow(d))
    ybin <- as.integer(d$Label != 0)
    feat_mat <- X_all
    test_labels <- d$Label
  } else {  # B
    keep <- which(d$Label %in% c(0, 2))
    ybin <- as.integer(d$Label == 2)
    feat_mat <- X_all
    test_labels <- d$Label
  }

  # 全体数据一次 LASSO → top-k 固定特征（若不选每折内重筛）
  if (!SELECT_IN_FOLD) {
    tk <- lasso_topk(feat_mat[keep, , drop = FALSE], ybin[keep], TOP_K)
    topk <- tk$features
    cat("Best alpha =", tk$alpha, "; Fixed top", length(topk), "features:\n")
    cat(paste(topk, collapse = ", "), "\n")
    write.csv(data.frame(feature = topk, rank = seq_along(topk), chosen_alpha = tk$alpha),
              file.path(OUTDIR, paste0("top", TOP_K, "_features_strategy_", s, ".csv")),
              row.names = FALSE)
  }

  oof_rows <- list(); fold_rows <- list()
  for (fold in seq_along(cohorts)) {
    test_g <- cohorts[fold]
    tr <- which(d$cohort != test_g & seq_len(nrow(d)) %in% keep)
    te_all <- which(d$cohort == test_g)                       # 测试折全部病例（含 Label 1）
    te <- te_all[te_all %in% keep]                            # 该策略训练人群内的测试病例
    ytr <- ybin[tr]

    if (SELECT_IN_FOLD) topk <- lasso_topk(feat_mat[tr, , drop = FALSE], ytr, TOP_K)$features
    idx <- match(topk, feat_names)

    # 中位数填补（仅用训练集统计量）→ 可选 Z-score
    med <- median_fit(feat_mat[tr, idx, drop = FALSE])
    Xtr <- median_apply(med, feat_mat[tr, idx, drop = FALSE])
    Xte <- median_apply(med, feat_mat[te_all, idx, drop = FALSE])
    if (STRICT_ZSCORE) {
      sc <- zscore_fit(Xtr)
      Xtr <- zscore_apply(sc, Xtr)
      Xte <- zscore_apply(sc, Xte)
    }

    Cbest <- tune_svm(Xtr, ytr)
    m <- fit_svm(Xtr, ytr, Cbest)
    pr <- predict_svm(m, Xte)
    # 策略 B 风险分用训练折内 isotonic 校准（-dv → 概率）；A 用概率（仅参考）
    if (s == "B") {
      tr_dv <- as.numeric(attr(predict(m, Xtr, probability = TRUE), "decision.values")[, 1])
      iso <- isoreg(-tr_dv, ytr)
      cal_proba <- pmin(pmax(approx(iso$x, iso$yf, xout = -pr$dv, rule = 2)$y, 0), 1)
    } else {
      cal_proba <- pr$proba
    }

    # 该策略训练人群内的测试折指标（AUC 用 decision value）
    if (s == "A") yte <- as.integer(test_labels[te] != 0) else yte <- as.integer(test_labels[te] == 2)
    pos_te <- which(te_all %in% te)
    met <- binary_metrics(yte, pr$dv[pos_te], pr$pred[pos_te])
    fold_rows[[length(fold_rows) + 1]] <- data.frame(
      fold = fold, strategy = s, test_cohort = test_g, best_C = Cbest,
      n_features = length(topk), t(met), check.names = FALSE)

    # OOF 逐患者（测试折全部病例，Label 1 也打分）
    for (i in seq_along(te_all)) {
      ri <- te_all[i]
      if (s == "A") {
        oof_rows[[length(oof_rows) + 1]] <- data.frame(
          row_index = ri, PatientID = d[[pid_col]][ri], cohort = d$cohort[ri],
          Label = test_labels[ri], binary_target = as.integer(test_labels[ri] != 0),
          risk_probability = pr$proba[i], svm_dv = pr$dv[i], predicted = pr$pred[i])
      } else {
        oof_rows[[length(oof_rows) + 1]] <- data.frame(
          row_index = ri, PatientID = d[[pid_col]][ri], cohort = d$cohort[ri],
          Label = test_labels[ri], risk_score_label2 = cal_proba[i], svm_dv = pr$dv[i],
          predicted_02 = pr$pred[i])
      }
    }
  }

  oof <- do.call(rbind, oof_rows); oof <- oof[order(oof$row_index), ]
  saved_oof[[s]] <- oof
  write.csv(oof, file.path(OUTDIR, paste0("svm_lasso_top", TOP_K, "_strategy_", s, "_oof.csv")),
            row.names = FALSE)
  fold_df <- do.call(rbind, fold_rows)
  write.csv(fold_df, file.path(OUTDIR, paste0("svm_lasso_top", TOP_K, "_strategy_", s, "_fold_metrics.csv")),
            row.names = FALSE)

  # pooled 指标
  if (s == "A") {
    pooled <- binary_metrics(oof$binary_target, oof$svm_dv, oof$predicted)
  } else {
    b02 <- oof[oof$Label %in% c(0, 2), ]
    pooled <- binary_metrics(as.integer(b02$Label == 2), b02$svm_dv, b02$predicted_02)
    l1 <- oof$risk_score_label2[oof$Label == 1]
    saved_l1[[s]] <- l1
    l1sum <- data.frame(n = length(l1), mean = mean(l1), median = median(l1),
                        q1 = quantile(l1, .25), q3 = quantile(l1, .75),
                        p10 = quantile(l1, .10), p90 = quantile(l1, .90),
                        proportion_below_0.4 = mean(l1 < .4),
                        proportion_gray_0.4_0.6 = mean(l1 >= .4 & l1 <= .6),
                        proportion_above_0.6 = mean(l1 > .6))
    write.csv(l1sum, file.path(OUTDIR, paste0("svm_lasso_top", TOP_K, "_strategy_B_label1_risk_summary.csv")),
              row.names = FALSE)
  }
  write.csv(as.data.frame(t(pooled)), file.path(OUTDIR, paste0("svm_lasso_top", TOP_K, "_strategy_", s, "_summary.csv")),
            row.names = FALSE)
  cat("\nPooled OOF (Strategy", s, "):\n"); print(pooled, digits = 4)
  if (is.finite(pooled["auc"]) && pooled["auc"] < 0.55) {
    cat("  [WARN] Strategy", s, "pooled OOF AUC =", round(pooled["auc"], 3), "接近随机；请检查特征/正则化设置。\n")
  }
  if (s == "B") { cat("\nLabel 1 risk summary:\n"); print(l1sum, digits = 4) }
}

# ---------------- 绘图：每策略 pooled OOF ROC + 策略 B Label 1 风险分分布 ----------------
for (s in STRATEGIES) {
  oof <- saved_oof[[s]]
  if (s == "A") {
    save_roc_plot(oof$binary_target, -oof$svm_dv,
                  paste0("roc_strategy_", s, ".png"),
                  paste0("Strategy A (Label 0 vs 1+2) ROC, top", TOP_K, " Linear SVM"))
  } else {
    b02 <- oof[oof$Label %in% c(0, 2), ]
    save_roc_plot(as.integer(b02$Label == 2), -b02$svm_dv,
                  paste0("roc_strategy_", s, ".png"),
                  paste0("Strategy B (Label 0 vs 2) ROC, top", TOP_K, " Linear SVM"))
    l1 <- saved_l1[[s]]
    png(file.path(OUTDIR, "figs", "risk_score_distribution_label1.png"), width = 1200, height = 900, res = 150)
    hist(l1, breaks = seq(0, 1, by = .05), col = "#f2cf5b", border = "white",
         xlab = "Risk score = P(Label 2)",
         main = paste0("Strategy B: held-out Label 1 risk-score distribution (n=", length(l1), ")"))
    abline(v = c(.4, .6), lty = 2, col = "red")
    text(.5, max(hist(l1, plot = FALSE)$counts) * 0.9, "0.4-0.6 gray zone", col = "red", pos = 3)
    dev.off()
  }
}

cat("\nPlots saved to:", file.path(OUTDIR, "figs"), "\n")
cat("\nAll done. Outputs in:", OUTDIR, "\n")
