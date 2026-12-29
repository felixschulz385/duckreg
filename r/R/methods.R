#' Methods for omnireg models
#'
#' `coef()`, `vcov()`, `nobs()`, `df.residual()` and `confint()` work as for
#' [stats::lm()]. `logLik()`, `AIC()` and `BIC()` count parameters as `fixest`
#' does, without the error variance. They are not available with instruments.
#' `tidy()` and `glance()` return the data frames that `broom`
#' and `modelsummary` expect.
#'
#' @param object,x A model fitted with [ols()].
#' @param parm Names or numbers of the coefficients. All by default.
#' @param level,conf.level Confidence level.
#' @param conf.int Add the confidence interval?
#' @param digits Number of significant digits.
#' @param ... Not used.
#' @importFrom stats confint logLik nobs vcov
#' @name omnireg-methods
NULL

coef_table <- function(x) {
  b <- x$coefficients
  se <- if (is.null(x$vcov)) rep(NA_real_, length(b)) else sqrt(pmax(diag(x$vcov), 0))
  t <- ifelse(se > 0, b / se, NaN)
  df <- if (is.null(x$df.residual)) Inf else x$df.residual
  p <- if (df > 0) 2 * stats::pt(-abs(t), df) else rep(NaN, length(b))
  cbind(Estimate = b, `Std. Error` = se, `t value` = t, `Pr(>|t|)` = p)
}

#' @rdname omnireg-methods
#' @export
vcov.omnireg <- function(object, ...) object$vcov

#' @rdname omnireg-methods
#' @export
nobs.omnireg <- function(object, ...) object$nobs

#' @rdname omnireg-methods
#' @export
confint.omnireg <- function(object, parm, level = 0.95, ...) {
  table <- coef_table(object)
  df <- if (is.null(object$df.residual)) Inf else object$df.residual
  tails <- c((1 - level) / 2, (1 + level) / 2)
  q <- if (df > 0) stats::qt(tails, df) else c(NaN, NaN)
  out <- table[, 1] + outer(table[, 2], q)
  dimnames(out) <- list(rownames(table), paste(format(100 * tails, trim = TRUE, digits = 3), "%"))
  if (missing(parm)) out else out[parm, , drop = FALSE]
}

#' @rdname omnireg-methods
#' @export
logLik.omnireg <- function(object, ...) {
  s <- object$fit_stats
  if (is.null(s$loglik)) stop("this model has no log-likelihood", call. = FALSE)
  # AIC = 2 * parameters - 2 * log-likelihood
  structure(s$loglik, df = round(s$aic / 2 + s$loglik), nobs = object$nobs, class = "logLik")
}

#' @rdname omnireg-methods
#' @export
print.omnireg <- function(x, digits = max(3L, getOption("digits") - 3L), ...) {
  cat(x$estimator, ": ", x$formula, "\n", sep = "")
  cat("Observations: ", format(x$nobs, big.mark = ","), "\n", sep = "")
  if (!is.null(x$se_type)) {
    cat("Standard errors: ", x$se_type, if (!is.null(x$cluster)) paste0(" (", x$cluster, ")"), "\n", sep = "")
  }
  if (length(x$dropped)) cat("Dropped (collinear): ", toString(x$dropped), "\n", sep = "")
  cat("\n")
  stats::printCoefmat(coef_table(x), digits = digits, has.Pvalue = TRUE)
  labels <- c(rmse = "RMSE", r2 = "R2", adj_r2 = "Adj. R2", within_r2 = "Within R2",
              adj_within_r2 = "Adj. within R2", aic = "AIC", bic = "BIC")
  shown <- intersect(names(labels), names(x$fit_stats))
  if (length(shown)) {
    values <- vapply(x$fit_stats[shown], format, "", digits = digits)
    cat("\n", paste0(labels[shown], ": ", values, collapse = "  "), "\n", sep = "")
  }
  for (d in names(x$first_stage)) {
    s <- x$first_stage[[d]]
    if (!is.null(s$f_statistic)) {
      cat("\nFirst stage of ", d, ": F = ", format(s$f_statistic, digits = digits),
          ", p ", format.pval(s$f_pvalue, digits = digits), "\n", sep = "")
    }
  }
  if (!is.null(x$effects)) {
    cat("\nEffects:\n")
    print(x$effects, digits = digits, row.names = FALSE)
  }
  invisible(x)
}

#' @rdname omnireg-methods
#' @export
summary.omnireg <- function(object, ...) object

#' @importFrom generics tidy
#' @export
generics::tidy

#' @importFrom generics glance
#' @export
generics::glance

#' @rdname omnireg-methods
#' @export
tidy.omnireg <- function(x, conf.int = FALSE, conf.level = 0.95, ...) {
  table <- coef_table(x)
  out <- data.frame(term = rownames(table), estimate = table[, 1], std.error = table[, 2],
                    statistic = table[, 3], p.value = table[, 4], row.names = NULL)
  if (conf.int) {
    ci <- confint.omnireg(x, level = conf.level)
    out$conf.low <- unname(ci[, 1])
    out$conf.high <- unname(ci[, 2])
  }
  out
}

#' @rdname omnireg-methods
#' @export
glance.omnireg <- function(x, ...) {
  stat <- function(name) if (is.null(x$fit_stats[[name]])) NA_real_ else x$fit_stats[[name]]
  data.frame(
    estimator = x$estimator, nobs = x$nobs,
    df.residual = if (is.null(x$df.residual)) NA_integer_ else x$df.residual,
    se.type = if (is.null(x$se_type)) NA_character_ else x$se_type,
    r.squared = stat("r2"), adj.r.squared = stat("adj_r2"),
    within.r.squared = stat("within_r2"), adj.within.r.squared = stat("adj_within_r2"),
    rmse = stat("rmse"), logLik = stat("loglik"), AIC = stat("aic"), BIC = stat("bic")
  )
}
