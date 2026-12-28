skip_if_not_installed("fixest")
skip_on_cran()

set.seed(1)
n <- 3000
panel <- data.frame(
  x = rnorm(n), z = rnorm(n), f = sample.int(40L, n, TRUE), t = sample.int(12L, n, TRUE)
)
u <- rnorm(n)
panel$d <- panel$z + 0.5 * u + rnorm(n)
panel$m <- 0.6 * panel$x + rnorm(n)
panel$y <- panel$x + 0.5 * panel$d + 0.8 * panel$m + panel$f / 40 + u
panel$text <- paste0("g", panel$f %% 7)
panel$factor <- factor(panel$text)
panel$day <- as.Date("2020-01-01") + panel$t
panel$int <- panel$t
panel$int[1:30] <- NA
panel$num <- panel$x^2
panel$num[31:60] <- NA
panel$num[61:70] <- NaN
panel$flag <- panel$x > 0
panel$flag[71:90] <- NA
panel$text_na <- replace(panel$text, 91:110, NA)
panel$factor_na <- factor(panel$text_na)
panel$day_na <- replace(panel$day, 111:130, NA)

expect_same <- function(m, ref) {
  names <- sub("^fit_", "", sub("TRUE$", "", rownames(fixest::coeftable(ref))))
  table <- coef_table(m)
  expect_setequal(rownames(table), names)
  expect_equal(unname(table[names, ]), unname(fixest::coeftable(ref)[, ]), tolerance = 1e-6, ignore_attr = TRUE)
  expect_equal(nobs(m), nobs(ref))
}
feols <- function(...) fixest::feols(..., notes = FALSE)

test_that("OLS, fixed effects and clustering match fixest", {
  for (engine in c("numpy", "duckdb")) {
    expect_same(ols(y ~ x + d, panel, engine = engine), feols(y ~ x + d, panel, vcov = "hetero"))
    expect_same(ols(y ~ x + d, panel, vcov = "iid", engine = engine), feols(y ~ x + d, panel, vcov = "iid"))
    expect_same(ols(y ~ x * d + d:exp(z), panel, engine = engine), feols(y ~ x * d + d:exp(z), panel, vcov = "hetero"))
    expect_same(ols(y ~ x + d | f + t, panel, vcov = ~f, engine = engine),
                feols(y ~ x + d | f + t, panel, vcov = ~f))
    expect_same(ols(y ~ x | f, panel, vcov = ~ f + t, engine = engine), feols(y ~ x | f, panel, vcov = ~ f + t))
  }
})

test_that("instruments match fixest, with and without fixed effects", {
  m <- ols(y ~ x | f | d ~ z, panel, vcov = ~f)
  expect_same(m, feols(y ~ x | f | d ~ z, panel, vcov = ~f))
  expect_equal(m$estimator, "2SLS")
  expect_gt(m$first_stage$d$f_statistic, 10)
  expect_same(ols(y ~ x | d ~ z, panel), feols(y ~ x | d ~ z, panel, vcov = "hetero"))
})

test_that("fit statistics match fixest", {
  skip_if_not_installed("fixest", "0.13.0") # older versions define R2 with instruments differently
  expect_stats <- function(m, ref) {
    g <- glance(m)
    # without an intercept, fixest multiplies 1 - R2 by n / (n - 1); we do not
    if (!"(Intercept)" %in% names(coef(ref)) && is.null(ref$fixef_vars)) g$r.squared <- 1 - (1 - g$r.squared) * n / (n - 1)
    expected <- c(fixest::r2(ref, c("r2", "ar2", "wr2", "war2")), fixest::fitstat(ref, "rmse", simplify = TRUE))
    expect_equal(unlist(g[c("r.squared", "adj.r.squared", "within.r.squared", "adj.within.r.squared", "rmse")]),
                 expected, tolerance = 1e-7, ignore_attr = TRUE)
  }
  for (engine in c("numpy", "duckdb")) {
    expect_stats(ols(y ~ x + d, panel, engine = engine), feols(y ~ x + d, panel))
    expect_stats(ols(y ~ 0 + x + d, panel, engine = engine), feols(y ~ 0 + x + d, panel))
    expect_stats(ols(y ~ x + d | f + t, panel, engine = engine), feols(y ~ x + d | f + t, panel))
    expect_stats(ols(y ~ x | f | d ~ z, panel, engine = engine), feols(y ~ x | f | d ~ z, panel))
    expect_stats(ols(y ~ x | d ~ z, panel, engine = engine), feols(y ~ x | d ~ z, panel))
  }
})

test_that("missing values are dropped in every column type", {
  for (engine in c("numpy", "duckdb")) {
    for (v in c("int", "num", "flag")) {
      fml <- stats::reformulate(c("x", v), "y")
      expect_same(ols(fml, panel, engine = engine), feols(fml, panel, vcov = "hetero"))
    }
    for (v in c("int", "text", "factor", "day", "text_na", "factor_na", "day_na")) {
      fml <- stats::as.formula(paste("y ~ x |", v))
      expect_same(ols(fml, panel, engine = engine), feols(fml, panel, vcov = "hetero"))
    }
  }
})

test_that("files, Arrow tables and subset work", {
  path <- tempfile(fileext = ".parquet")
  arrow::write_parquet(panel, path)
  ref <- feols(y ~ x | f, panel[panel$t > 3 & panel$text == "g1", ], vcov = "hetero")
  for (data in list(path, arrow::as_arrow_table(panel), panel)) {
    expect_same(ols(y ~ x | f, data, subset = "t > 3 AND text = 'g1'"), ref)
  }
  panel$g1 <- +(panel$text == "g1")
  expect_equal(unname(coef(ols(y ~ x + I(text == "g1"), path))), unname(coef(feols(y ~ x + g1, panel))),
               tolerance = 1e-6)
})

test_that("labelled columns from haven are read as plain numbers", {
  labelled <- panel
  labelled$x <- structure(panel$x, class = c("haven_labelled", "vctrs_vctr", "double"), labels = c(none = 0))
  expect_equal(coef(ols(y ~ x, labelled)), coef(ols(y ~ x, panel)))
})

test_that("mediation returns its equations and effects", {
  m <- ols(y ~ x + via(m) | f, panel, vcov = ~f)
  e <- m$effects
  indirect <- coef(feols(m ~ x | f, panel))["x"] * coef(feols(y ~ x + m | f, panel))["m"]
  expect_equal(e$estimate[e$effect_type == "indirect"], unname(indirect), tolerance = 1e-6)
  expect_named(m$equations, c("mediator:m", "outcome"))
  expect_output(print(m), "total_indirect")
})

test_that("core warnings and errors become R warnings and errors", {
  panel$x2 <- 2 * panel$x
  expect_warning(m <- ols(y ~ x + x2, panel), "collinear")
  expect_length(m$dropped, 1)
  expect_error(ols(y ~ nope, panel), "nope")
})

test_that("the result needs no Python and works with the usual functions", {
  m <- ols(y ~ x + d | f, panel, vcov = ~f)
  ref <- feols(y ~ x + d | f, panel, vcov = ~f)
  path <- tempfile()
  saveRDS(m, path)
  expect_identical(readRDS(path), m)
  expect_equal(vcov(m), vcov(ref), tolerance = 1e-6, ignore_attr = TRUE)
  expect_equal(unname(confint(m, "x", level = 0.9)), unname(as.matrix(confint(ref, "x", level = 0.9))),
               tolerance = 1e-6, ignore_attr = TRUE)
  expect_named(tidy(m, conf.int = TRUE),
               c("term", "estimate", "std.error", "statistic", "p.value", "conf.low", "conf.high"))
  expect_equal(glance(m)$nobs, n)
  expect_output(print(summary(m)), "OLS: y ~ x + d | f", fixed = TRUE)
  expect_true(all(is.na(tidy(ols(y ~ x, panel, vcov = "none"))$std.error)))
  skip_if_not_installed("modelsummary")
  skip_if_not_installed("broom")
  table <- modelsummary::modelsummary(list(m, ols(y ~ x, panel)), output = "data.frame")
  expect_true(all(c("x", "d", "(Intercept)", "Num.Obs.") %in% table$term))
})
