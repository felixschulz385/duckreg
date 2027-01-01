#' Methods for omnireg models
#'
#' `coef()`, `vcov()`, `nobs()`, `df.residual()` and `confint()` work as for
#' [stats::lm()]. `logLik()`, `AIC()` and `BIC()` count parameters as `fixest`
#' does, without the error variance. They are not available with instruments.
#' `tidy()` and `glance()` return the data frames that `broom`
#' and `modelsummary` expect.
#'
#' @param object,x A model fitted with [ols()]. `tidy()` and `print()` also take
#'   local projections, the result for an outcome such as `lp(y, 0:5)`.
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
  if (!is.null(x$weights)) cat("Weights: ", x$weights, " (", x$weights_type, ")\n", sep = "")
  if (!is.null(x$panel)) cat("Panel: ", x$panel, "\n", sep = "")
  if (!is.null(x$se_type)) {
    cat("Standard errors: ", x$se_type, if (!is.null(x$cluster)) paste0(" (", x$cluster, if (!is.null(x$n_periods)) paste0(", ", x$n_periods, " periods"), ")"), "\n", sep = "")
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
tidy.omnireg_lp <- function(x, conf.int = FALSE, conf.level = 0.95, ...) {
  tables <- lapply(names(x$fits), function(h) {
    cbind(horizon = as.integer(h), tidy.omnireg(x$fits[[h]], conf.int, conf.level))
  })
  do.call(rbind, tables)
}

#' @rdname omnireg-methods
#' @export
print.omnireg_lp <- function(x, digits = max(3L, getOption("digits") - 3L), ...) {
  cat("Local projections, ", length(x$fits), " horizons. First: ", x$fits[[1]]$formula, "\n\n", sep = "")
  print(tidy.omnireg_lp(x), digits = digits, row.names = FALSE)
  invisible(x)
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

#' Other averages of an event study with staggered treatment
#'
#' A model with `sunab()` or `etwfe()` reports the average effect by period relative to the
#' treatment. This function averages the same estimates in another way, without
#' a new fit. Each average weights the cohorts and periods by their rows, and
#' treats these shares as known, as `fixest` does.
#'
#' @param x A model fitted with [ols()] and `sunab()` or `etwfe()` in its formula.
#' @param agg `"att"`: the average effect on the treated. `"cohort"`: one average
#'   per cohort. Both are over the periods from the treatment on. `"period"`: the
#'   averages by relative period that the model reports.
#' @param ... Passed on to `tidy()`: `conf.int` and `conf.level`.
#' @return A data frame with the columns of `tidy()`.
#' @importFrom stats aggregate
#' @export
aggregate.omnireg <- function(x, agg = "att", ...) {
  if (is.null(x$aggregates)) stop("aggregate() needs a model with sunab() or etwfe()", call. = FALSE)
  if (!is.character(agg) || length(agg) != 1L || !agg %in% c("att", "cohort", "period")) {
    stop("`agg` must be \"att\", \"cohort\" or \"period\"", call. = FALSE)
  }
  if (agg == "period") {
    table <- tidy.omnireg(x, ...)
    out <- table[table$term %in% x$factor_terms[[grep("^(sunab|etwfe)\\(", names(x$factor_terms))]], ]
    rownames(out) <- NULL
    return(out)
  }
  found <- x$aggregates[[agg]]
  names <- as.character(found$names)
  x$coefficients <- stats::setNames(as.numeric(found$coefficients), names)
  x$vcov <- if (!is.null(found$std_errors)) diag(as.numeric(found$std_errors)^2, length(names))
  tidy.omnireg(x, ...)
}

#' Test a linear or nonlinear hypothesis
#'
#' Tests one or more restrictions written as text on the coefficients of a
#' model fitted with [ols()]. A single restriction returns a t-statistic,
#' estimate, standard error and confidence interval. Multiple restrictions
#' return a joint F-statistic (with `NA` for the estimate, standard error and
#' interval). Without `hypothesis`, all coefficients except the intercept are
#' tested jointly. When `df.residual` is missing, the normal and chi-squared
#' distributions are used.
#'
#' @param object A model fitted with [ols()].
#' @param hypothesis Text stating the null hypothesis, such as `"x1 = x2"`,
#'   `"x1 = 0, x2 = 0"`, `"x1 / x2 = 1"` or `"i(year) = 0"`. `NULL` tests all
#'   coefficients except the intercept jointly.
#' @param level Confidence level for the interval of a single restriction.
#' @return A one-row data frame with columns `hypothesis`, `estimate`,
#'   `std.error`, `statistic`, `p.value`, `df`, `df.residual`, `conf.low` and
#'   `conf.high`.
#' @export
test_coef <- function(object, hypothesis = NULL, level = 0.95) {
  if (!inherits(object, "omnireg")) {
    stop("`object` must be a model fitted with ols()", call. = FALSE)
  }
  if (identical(object$estimator, "mediation")) {
    stop("Hypothesis tests are not supported for mediation models.", call. = FALSE)
  }
  if (!is.null(hypothesis)) .check_scalar_string(hypothesis, "hypothesis")
  if (!is.numeric(level) || length(level) != 1L || is.na(level) || !(level > 0 && level < 1)) {
    stop("`level` must be a number between 0 and 1", call. = FALSE)
  }
  clean <- function(x) replace(as.numeric(x), !is.finite(x), NA_real_)
  b <- object$coefficients
  v <- object$vcov
  ft <- object$factor_terms
  req <- list(
    hypothesis = hypothesis,
    coef_names = I(as.character(names(b))),
    coefficients = I(clean(b)),
    vcov = if (is.null(v)) NULL else I(lapply(seq_len(nrow(v)), function(i) I(clean(v[i, ])))),
    factor_terms = if (length(ft)) {
      lapply(ft, function(x) I(as.character(x)))
    } else {
      stats::setNames(list(), character(0))
    },
    dropped_collinear = I(as.character(object$dropped))
  )
  json <- as.character(jsonlite::toJSON(req, auto_unbox = TRUE, null = "null", na = "null", digits = NA))
  res <- jsonlite::fromJSON(.unwrap_result(.Call(C_test_coef, enc2utf8(json))))
  df1 <- as.integer(res$df1)
  df2 <- object$df.residual
  stat <- if (is.null(res$statistic)) NaN else as.numeric(res$statistic)
  if (df1 == 1L) {
    est <- as.numeric(res$estimate)
    se <- as.numeric(res$std_error)
    if (!is.finite(stat)) {
      p_val <- NaN
    } else if (is.null(df2)) {
      p_val <- 2 * stats::pnorm(-abs(stat))
    } else if (df2 <= 0) {
      p_val <- NaN
    } else {
      p_val <- 2 * stats::pt(-abs(stat), df2)
    }
    crit <- if (is.null(df2)) {
      stats::qnorm((1 + level) / 2)
    } else if (df2 <= 0) {
      NaN
    } else {
      stats::qt((1 + level) / 2, df2)
    }
    lo <- est - crit * se
    hi <- est + crit * se
  } else {
    est <- se <- lo <- hi <- NA_real_
    if (!is.finite(stat)) {
      p_val <- NaN
    } else if (is.null(df2)) {
      p_val <- stats::pchisq(df1 * stat, df1, lower.tail = FALSE)
    } else if (df2 <= 0) {
      p_val <- NaN
    } else {
      p_val <- stats::pf(stat, df1, df2, lower.tail = FALSE)
    }
  }
  data.frame(
    hypothesis = if (is.null(hypothesis)) "all coefficients = 0" else hypothesis,
    estimate = est,
    std.error = se,
    statistic = stat,
    p.value = p_val,
    df = df1,
    df.residual = if (is.null(df2)) NA_integer_ else as.integer(df2),
    conf.low = lo,
    conf.high = hi,
    stringsAsFactors = FALSE
  )
}
