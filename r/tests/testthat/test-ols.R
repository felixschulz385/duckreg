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
  for (engine in c("memory", "duckdb")) {
    expect_same(ols(y ~ x + d, panel, engine = engine), feols(y ~ x + d, panel, vcov = "hetero"))
    expect_same(ols(y ~ x + d, panel, vcov = "iid", engine = engine), feols(y ~ x + d, panel, vcov = "iid"))
    expect_same(ols(y ~ x * d + d:exp(z), panel, engine = engine), feols(y ~ x * d + d:exp(z), panel, vcov = "hetero"))
    expect_same(ols(y ~ x * d * z, panel, engine = engine), feols(y ~ x * d * z, panel, vcov = "hetero"))
    expect_same(ols(y ~ x:d:z | f, panel, engine = engine), feols(y ~ x:d:z | f, panel, vcov = "hetero"))
    expect_same(ols(y ~ x + d | f + t, panel, vcov = ~f, engine = engine),
                feols(y ~ x + d | f + t, panel, vcov = ~f))
    expect_same(ols(y ~ x | f, panel, vcov = ~ f + t, engine = engine), feols(y ~ x | f, panel, vcov = ~ f + t))
  }
})

test_that("cluster formulas match fixest for interactions and up to four terms", {
  set.seed(1)
  panel$a <- sample.int(35L, n, TRUE)
  panel$b <- sample.int(30L, n, TRUE)
  panel$c <- sample.int(25L, n, TRUE)
  panel$d2 <- sample.int(20L, n, TRUE)
  # fixest 0.14.2 fails in sma() on a 4-way formula; the list form computes the same estimator.
  ref_4way <- fixest::vcov_cluster(cluster = list(a = panel$a, b = panel$b, c = panel$c, d2 = panel$d2))
  for (engine in c("memory", "duckdb")) {
    for (pair in list(
      list(~ a^b, ~ a^b),
      list(~ a^b + c, ~ a^b + c),
      list(~ a + b + c, ~ a + b + c),
      list(~ a + b + c + d2, ref_4way)
    )) {
      expect_same(ols(y ~ x + d, panel, vcov = pair[[1]], engine = engine),
                  feols(y ~ x + d, panel, vcov = pair[[2]]))
      expect_same(ols(y ~ x + d | f, panel, vcov = pair[[1]], engine = engine),
                  feols(y ~ x + d | f, panel, vcov = pair[[2]]))
    }
    expect_same(ols(y ~ x | f | d ~ z, panel, vcov = ~ a^b + c, engine = engine),
                feols(y ~ x | f | d ~ z, panel, vcov = ~ a^b + c))
  }
  m <- ols(y ~ x + d, panel, vcov = "~ a^b + c")
  expect_equal(m$cluster, "a^b + c")
  m2 <- ols(y ~ x + d, panel, vcov = cluster ~ a + b)
  expect_equal(vcov(m2), vcov(ols(y ~ x + d, panel, vcov = ~ a + b)))
  expect_error(ols(y ~ x, panel, vcov = "a"), "~ a")
  expect_error(ols(y ~ x, panel, vcov = NW(3) ~ t), "NW needs the unit")
  expect_error(ols(y ~ x, panel, vcov = HC1 ~ a), "HC1")
})

test_that("every small-sample correction matches fixest", {
  choices <- expand.grid(K.adj = c(TRUE, FALSE), K.fixef = c("nonnested", "full", "none"), G.adj = c(TRUE, FALSE),
                         G.df = c("min", "conventional"), stringsAsFactors = FALSE)
  for (i in seq_len(nrow(choices))) {
    ssc <- as.list(choices[i, ])
    ref <- do.call(fixest::ssc, ssc)
    for (vcov in list("iid", "hetero", ~f, ~ f + t)) {
      expect_same(ols(y ~ x + d | f + t, panel, vcov = vcov, ssc = ssc),
                  feols(y ~ x + d | f + t, panel, vcov = vcov, ssc = ref))
    }
    expect_same(ols(y ~ x | f | d ~ z, panel, vcov = ~ f + t, ssc = ref),
                feols(y ~ x | f | d ~ z, panel, vcov = ~ f + t, ssc = ref))
  }
  expect_equal(vcov(ols(y ~ x, panel, ssc = list())), vcov(ols(y ~ x, panel)))
  expect_error(ols(y ~ x, panel, ssc = list(k_adj = FALSE)), "K.adj")
  expect_error(ols(y ~ x, panel, ssc = list(K.fixef = "some")), "unknown variant `some`")
  expect_error(ols(y ~ x, panel, ssc = fixest::ssc(t.df = "conventional")), "t.df")
})

test_that("analytic weights match fixest, frequency weights repeated rows", {
  panel$w <- rexp(n) + 0.1
  panel$k <- sample.int(3L, n, TRUE)
  repeated <- panel[rep(seq_len(n), panel$k), ]
  for (engine in c("memory", "duckdb")) {
    for (vcov in list("iid", "hetero", ~t)) {
      for (fml in list(y ~ x + d, y ~ x + d | f, y ~ x + d | f + t, y ~ x | f | d ~ z)) {
        stats <- c("rmse", "r2", "adj_r2")
        m <- ols(fml, panel, vcov = vcov, engine = engine, weights = ~w)
        ref <- feols(fml, panel, vcov = vcov, weights = ~w)
        expect_same(m, ref)
        # with instruments, fixest compares unweighted residuals with the weighted outcome
        if (m$estimator == "2SLS") stats <- "rmse"
        expect_equal(unlist(m$fit_stats[stats]), unlist(fixest::fitstat(ref, c(rmse = "rmse", r2 = "r2", adj_r2 = "ar2")[stats])), ignore_attr = TRUE)
        expect_equal(coef_table(ols(fml, panel, vcov = vcov, engine = engine, weights = ~k, weights_type = "fweights")),
                     coef_table(ols(fml, repeated, vcov = vcov, engine = engine)), tolerance = 1e-7)
      }
    }
  }
  m <- ols(y ~ x + d, panel, weights = "~ log(1 + w)")
  ref <- lm(y ~ x + d, panel, weights = log(1 + w))
  expect_equal(as.numeric(logLik(m)), as.numeric(logLik(ref)))
  expect_output(print(m), "Weights: log(1 + w) (aweights)", fixed = TRUE)
  expect_null(ols(y ~ x, panel)$weights)
  expect_warning(ols(y ~ x, transform(panel, w = replace(w, 1:4, 0)), weights = ~w), "Dropped 4 row")
  expect_error(ols(y ~ x, panel, weights = panel$w), "one-sided formula")
  expect_error(ols(y ~ x, panel, weights = ~w, weights_type = "fweights"), "whole numbers")
})

test_that("instruments match fixest, with and without fixed effects", {
  m <- ols(y ~ x | f | d ~ z, panel, vcov = ~f)
  expect_same(m, feols(y ~ x | f | d ~ z, panel, vcov = ~f))
  expect_equal(m$estimator, "2SLS")
  expect_gt(m$first_stage$d$f_statistic, 10)
  expect_same(ols(y ~ x | d ~ z, panel), feols(y ~ x | d ~ z, panel, vcov = "hetero"))
  expect_same(ols(y ~ x | f | d ~ z * m, panel), feols(y ~ x | f | d ~ z * m, panel, vcov = "hetero"))
})

test_that("factor variables match fixest", {
  panel$plain <- as.character(panel$factor)
  for (engine in c("memory", "duckdb")) {
    expect_same(ols(y ~ x + i(t, ref = 3), panel, engine = engine),
                feols(y ~ x + i(t, ref = 3), panel, vcov = "hetero"))
    expect_same(ols(y ~ i(t, x, ref = 3) | f + t, panel, vcov = ~f, engine = engine),
                feols(y ~ i(t, x, ref = 3) | f + t, panel, vcov = ~f))
    expect_same(ols(y ~ x + i(text, ref = "g2") | t, panel[panel$x > 0, ], engine = engine),
                feols(y ~ x + i(text, ref = "g2") | t, panel[panel$x > 0, ], vcov = "hetero"))
    for (v in c("factor", "plain")) {
      m <- ols(stats::reformulate(c("x", v), "y"), panel, engine = engine)
      ref <- feols(y ~ x + i(text, ref = "g0"), panel, vcov = "hetero")
      expect_equal(names(coef(m))[-(1:2)], paste0(v, "::g", 1:6))
      expect_equal(unname(coef_table(m)[, 1:2]), unname(as.matrix(fixest::coeftable(ref)[, 1:2])),
                   tolerance = 1e-6, ignore_attr = TRUE)
    }
  }
  expect_error(ols(y ~ i(t, ref = 99), panel), "'99' is not in 't'")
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
    if (m$estimator == "2SLS") return(expect_error(logLik(m), "no log-likelihood"))
    expect_equal(c(logLik(m), AIC(m), BIC(m)), c(logLik(ref), AIC(ref), BIC(ref)), tolerance = 1e-7, ignore_attr = TRUE)
    expect_equal(c(g$logLik, g$AIC, g$BIC), c(logLik(m), AIC(m), BIC(m)))
  }
  for (engine in c("memory", "duckdb")) {
    expect_stats(ols(y ~ x + d, panel, engine = engine), feols(y ~ x + d, panel))
    expect_stats(ols(y ~ 0 + x + d, panel, engine = engine), feols(y ~ 0 + x + d, panel))
    expect_stats(ols(y ~ x | f, panel, engine = engine), feols(y ~ x | f, panel))
    expect_stats(ols(y ~ x + d | f + t, panel, engine = engine), feols(y ~ x + d | f + t, panel))
    expect_stats(ols(y ~ x | f | d ~ z, panel, engine = engine), feols(y ~ x | f | d ~ z, panel))
    expect_stats(ols(y ~ x | d ~ z, panel, engine = engine), feols(y ~ x | d ~ z, panel))
  }
})

test_that("missing values are dropped in every column type", {
  for (engine in c("memory", "duckdb")) {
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
  feather <- tempfile(fileext = ".feather")
  arrow::write_ipc_file(panel, feather)
  ref <- feols(y ~ x | f, panel[panel$t > 3 & panel$text == "g1", ], vcov = "hetero")
  for (data in list(path, feather, arrow::as_arrow_table(panel), panel)) {
    expect_same(ols(y ~ x | f, data, subset = "t > 3 AND text = 'g1'"), ref)
    expect_same(ols(y ~ x | f, data, subset = ~ t > 3 & text %in% c("g1", "none")), ref)
  }
  panel$g1 <- +(panel$text == "g1")
  expect_equal(unname(coef(ols(y ~ x + I(text == "g1"), path))), unname(coef(feols(y ~ x + g1, panel))),
               tolerance = 1e-6)
})

test_that("subset formulas select the same rows as fixest", {
  data <- panel
  data$my.var <- data$t
  data$quoted <- ifelse(data$t > 4, "say \"it's\"", "no")
  for (rows in list(~ t > 3 & x < 1 | text == "g1", ~ !(t %in% c(1L, 2L)), ~ my.var >= 2, ~ quoted == "say \"it's\"",
                    ~ -x^2 > -1)) {
    expect_same(ols(y ~ x | f, data, subset = rows), feols(y ~ x | f, data, subset = rows, vcov = "hetero"))
  }
  expect_error(ols(y ~ x, data, subset = y ~ t), "one-sided formula")
  expect_error(ols(y ~ x, data, subset = data$t > 3), "one-sided formula")
  expect_error(ols(y ~ x, data, subset = ~ is.na(x)), "cannot read the subset formula")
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

test_that("the result can be saved and works with the usual functions", {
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

test_that("large fits get a file, small ones do not, and nothing is left behind", {
  before <- list.files(tempdir())
  expect_same(ols(y ~ x | f, panel, threads = 2, memory_limit = "300MB"), feols(y ~ x | f, panel, vcov = "hetero"))
  json <- .unwrap_result(.Call(C_model_spec, "y ~ x | f", "{}"))
  spec <- jsonlite::fromJSON(json, simplifyVector = FALSE)
  db <- open_database()
  expect_null(plan_resources(db$con, 1e5, spec, NULL, NULL)$db_name)
  expect_match(plan_resources(db$con, 1e11, spec, NULL, NULL)$db_name, "omnireg_")
  expect_gt(physical_memory(db$con), 5e8)
  close_database(db)
  db <- open_database(tempfile(fileext = ".db"))
  DBI::dbExecute(db$con, "CREATE TABLE t AS SELECT 1 AS x")
  close_database(db)
  expect_false(file.exists(db$path))
  expect_setequal(setdiff(list.files(tempdir()), "duckdb"), setdiff(before, "duckdb"))
})

test_that("unusual columns neither break nor change a fit", {
  odd <- panel
  odd$list <- rep(list(1:2), n)
  odd$matrix <- matrix(0, n, 2)
  odd$X <- 0
  expect_equal(coef(ols(y ~ x | f, odd)), coef(ols(y ~ x | f, panel)))
  expect_error(ols(y ~ X, odd), "upper and lower case")
})

test_that("lags, leads and differences match fixest with panel.id", {
  set.seed(2)
  long <- expand.grid(firm = 1:60, year = 2000:2011)
  long$x <- rnorm(nrow(long))
  long$z <- rnorm(nrow(long))
  long$d <- long$z + rnorm(nrow(long))
  long$y <- long$x + long$d + rnorm(nrow(long))
  long <- long[sample(nrow(long), 600), ] # gaps, in any order
  ids <- ~ firm + year
  for (engine in c("memory", "duckdb")) {
    fit <- function(fml) ols(fml, long, vcov = ~firm, panel = ids, engine = engine)
    for (fml in list(
      y ~ l(x) + d(z), y ~ l(x, 1:2) + f(x) | year, y ~ l(x, c(1, 3)) + f(x, 2) + l(x, -1),
      d(y) ~ l(x, 0) + l(x) * z, y ~ d(x, 1:2) + l(x^2) | firm + year, y ~ z | firm | l(d) ~ l(z, 1:2)
    )) {
      ref <- feols(fml, long, vcov = ~firm, panel.id = ids)
      m <- fit(fml)
      expect_same(m, ref)
    }
  }
  m <- ols(y ~ l(x), long, panel = "~ firm + year")
  expect_equal(m$panel, "firm + year")
  expect_output(print(m), "Panel: firm \\+ year")
  expect_error(ols(y ~ l(x), long), "panel")
  expect_error(ols(y ~ l(x), long, panel = y ~ firm + year), "one-sided")
})

test_that("near(), NW and DK match fixest", {
  set.seed(3)
  long <- expand.grid(firm = 1:50, year = 2000:2017)
  long$x <- rnorm(nrow(long)) + rnorm(18)[long$year - 1999]
  long$z <- rnorm(nrow(long))
  long$d <- long$z + rnorm(nrow(long))
  long$y <- long$x + long$d + rnorm(18)[long$year - 1999] + rnorm(nrow(long))
  long <- long[sample(nrow(long), 700), ] # unbalanced, in any order, no year missing everywhere
  ids <- ~ firm + year
  models <- list(y ~ x, y ~ x | firm, y ~ x | firm + year, y ~ x | firm | d ~ z)
  for (engine in c("memory", "duckdb")) {
    for (fml in models) {
      for (pair in list(
        list(NW(2) ~ firm + year, fixest::NW(2)),
        list(DK(2) ~ year, fixest::DK(2)),
        list("NW", "NW"),
        list("DK", "DK"),
        list(~ firm^near(year, 3), fixest::NW(3)),
        list(~ near(year, 3), fixest::DK(3))
      )) {
        m <- ols(fml, long, vcov = pair[[1]], panel = ids, engine = engine)
        expect_same(m, feols(fml, long, vcov = pair[[2]], panel.id = ids))
      }
    }
  }
  m <- ols(y ~ x, long, vcov = "NW", panel = ids)
  expect_equal(m$cluster, "~ firm^near(year, 2)")
  expect_equal(m$n_periods, 18)
  expect_output(print(m), "~ firm^near(year, 2), 18 periods", fixed = TRUE)
  expect_null(ols(y ~ x, long, vcov = ~firm)$n_periods)
  expect_error(ols(y ~ x, long, vcov = "NW"), "panel=")
  expect_error(ols(y ~ x + via(d), long, vcov = DK ~ year), "not supported yet")
})

test_that("with a period missing everywhere, near() uses the values of time, unlike fixest", {
  set.seed(4)
  long <- expand.grid(firm = 1:20, year = c(2000:2004, 2006:2010))
  long$x <- rnorm(nrow(long))
  long$y <- long$x + rnorm(10)[as.integer(factor(long$year))] + rnorm(nrow(long))
  X <- cbind(1, long$x)
  bread <- solve(crossprod(X))
  scores <- X * drop(long$y - X %*% (bread %*% crossprod(X, long$y)))
  weights <- pmax(1 - abs(outer(long$year, long$year, "-")) / 3, 0)
  expected <- bread %*% t(scores) %*% weights %*% scores %*% bread * (199 / 198) * (10 / 9)
  for (engine in c("memory", "duckdb")) {
    m <- ols(y ~ x, long, vcov = DK(2) ~ year, engine = engine)
    expect_equal(unname(vcov(m)), unname(expected), tolerance = 1e-8)
  }
  ref <- feols(y ~ x, long, vcov = fixest::DK(2), panel.id = ~ firm + year)
  expect_false(isTRUE(all.equal(unname(vcov(m)), unname(vcov(ref)), tolerance = 1e-8, check.attributes = FALSE)))
})

test_that("conley and dist() match fixest", {
  set.seed(5)
  long <- expand.grid(firm = 1:60, year = 2000:2009)
  place <- data.frame(lat = runif(60, 44, 50), lon = runif(60, 5, 14))
  place[2, ] <- place[1, ]
  long <- cbind(long, place[long$firm, ])
  long$x <- rnorm(nrow(long)) + long$lat / 5
  long$z <- rnorm(nrow(long))
  long$d <- long$z + rnorm(nrow(long))
  long$y <- long$x + long$d + rnorm(60)[long$firm] + rnorm(nrow(long))
  long <- long[sample(nrow(long), 500), ]
  for (engine in c("memory", "duckdb")) {
    for (fml in list(y ~ x, y ~ x | firm, y ~ x | firm + year, y ~ x | firm | d ~ z)) {
      for (km in c(60, 250)) {
        text <- sprintf("conley(%s) ~ lat + lon", km)
        ref <- suppressMessages(feols(fml, long, vcov = fixest::conley(km, distance = "spherical")))
        m <- suppressWarnings(ols(fml, long, vcov = text, engine = engine))
        expect_same(m, ref)
      }
    }
  }
  m <- suppressWarnings(ols(y ~ x, long, vcov = conley(60) ~ lat + lon))
  expect_equal(vcov(m), vcov(suppressWarnings(ols(y ~ x, long, vcov = ~ dist(lat, lon, 60)))))
  expect_equal(m$cluster, "~ dist(lat, lon, 60)")
  expect_output(print(m), "~ dist(lat, lon, 60)", fixed = TRUE)
  expect_error(ols(y ~ x, long, vcov = conley(60) ~ lon + year), "the order is dist(lat, lon, km)", fixed = TRUE)
  expect_error(ols(y ~ x + via(d), long, vcov = conley(60) ~ lat + lon), "not supported yet")
})

test_that("sunab() matches fixest", {
  data("base_stagg", package = "fixest", envir = environment())
  did <- base_stagg
  did$w <- 1 + did$id %% 5
  set.seed(6)
  did <- did[sample(nrow(did), 850), ] # unbalanced, in any order
  for (engine in c("memory", "duckdb")) {
    for (vcov in list("iid", ~id)) {
      for (w in list(NULL, ~w)) {
        m <- ols(y ~ x1 + sunab(year_treated, year) | id + year, did, vcov = vcov, weights = w, engine = engine)
        ref <- feols(y ~ x1 + sunab(year_treated, year) | id + year, did, vcov = vcov, weights = w)
        expect_same(m, ref)
        for (agg in c("att", "cohort")) {
          expect_equal(as.matrix(aggregate(m, agg)[, -1]), aggregate(ref, agg), tolerance = 1e-6, ignore_attr = TRUE)
          expect_equal(aggregate(m, agg)$term, unname(rownames(aggregate(ref, agg))))
        }
      }
    }
    # cohort 2 has no such period, so one of its effects is collinear
    m <- suppressWarnings(ols(y ~ x1 + sunab(year_treated, year, ref.p = -2) | id + year, did, vcov = ~id, engine = engine))
    expect_same(m, feols(y ~ x1 + sunab(year_treated, year, ref.p = -2) | id + year, did, vcov = ~id))
    joint <- test_coef(m, "pretrends")
    expect_equal(joint$df, sum(grepl("::-", names(coef(m)))))
  }
  expect_equal(nrow(aggregate(m, "period")), length(coef(m)) - 1)
  expect_named(aggregate(m, conf.int = TRUE), names(tidy(m, conf.int = TRUE)))
  expect_error(aggregate(ols(y ~ x1, did)), "sunab")
  expect_null(ols(y ~ x1, did)$aggregates)
  expect_error(aggregate(m, "year"), "`agg`")
})

test_that("cohorts treated before the data start are no controls in sunab(), unlike in fixest", {
  data("base_stagg", package = "fixest", envir = environment())
  late <- base_stagg[base_stagg$year >= 4, ]
  fml <- y ~ x1 + sunab(year_treated, year) | id + year
  ref <- feols(fml, late[late$year_treated > 4, ], vcov = ~id)
  for (engine in c("memory", "duckdb")) {
    expect_warning(m <- ols(fml, late, vcov = ~id, engine = engine), "cohorts 2, 3, 4: ")
    expect_same(m, ref)
  }
  expect_false(isTRUE(all.equal(aggregate(feols(fml, late, vcov = ~id), "att")[1], aggregate(m)$estimate, tolerance = 1e-3)))
})

test_that("etwfe() is the average of a fixest model with one effect per treated cohort and year", {
  data("base_stagg", package = "fixest", envir = environment())
  set.seed(8)
  did <- base_stagg[sample(nrow(base_stagg), 850), ]
  did$w <- 1 + did$id %% 5
  did$cell <- ifelse(did$year >= did$year_treated, paste(did$year - did$year_treated, did$year_treated), "none")
  for (w in list(NULL, ~w)) {
    ref <- feols(y ~ x1 + i(cell, ref = "none") | id + year, did, vcov = ~id, weights = w)
    cells <- do.call(rbind, strsplit(sub("cell::", "", names(coef(ref))[-1]), " "))
    rows <- vapply(paste(cells[, 1], cells[, 2]), function(k) {
      sum(if (is.null(w)) did$cell == k else did$w[did$cell == k])
    }, 0)
    average <- function(keep) c(0, rows * keep / sum(rows * keep))
    same <- function(table, groups) {
      A <- do.call(rbind, groups)
      expect_equal(table$estimate, drop(A %*% coef(ref)), tolerance = 1e-6, ignore_attr = TRUE)
      expect_equal(table$std.error, sqrt(diag(A %*% vcov(ref) %*% t(A))), tolerance = 1e-6, ignore_attr = TRUE)
    }
    for (engine in c("memory", "duckdb")) {
      m <- ols(y ~ x1 + etwfe(year_treated, year) | id + year, did, vcov = ~id, weights = w, engine = engine)
      same(aggregate(m, "att"), list(average(TRUE)))
      same(aggregate(m, "period"), lapply(0:8, function(e) average(cells[, 1] == e)))
      same(aggregate(m, "cohort"), lapply(sort(unique(as.numeric(cells[, 2]))), function(g) average(cells[, 2] == g)))
    }
  }
})

test_that("lp() fits one model per horizon, as fixest with outcomes made by hand", {
  set.seed(7)
  long <- expand.grid(firm = 1:60, year = 2000:2009)
  long$treated <- as.integer(long$year >= c(2003, 2005, 2007, 9999)[long$firm %% 4 + 1])
  long$x <- rnorm(600)
  long$y <- long$x + long$treated + rnorm(600)
  long <- long[sample(600, 560), ]
  at <- function(column, k) long[[column]][match(paste(long$firm, long$year + k), paste(long$firm, long$year))]
  for (engine in c("memory", "duckdb")) {
    m <- ols(lp(y, -2:3, clean = treated) ~ d(treated) + x | year, long, vcov = ~firm, panel = ~ firm + year, engine = engine)
    expect_s3_class(m, "omnireg_lp")
    expect_named(m$fits, c("-2", "0", "1", "2", "3"))
    for (h in c(-2, 0:3)) {
      hand <- transform(long, long = at("y", h) - at("y", -1), change = treated - at("treated", -1))
      hand <- hand[which(hand$change == 1 | at("treated", max(h, 0)) == 0), ]
      ref <- feols(long ~ change + x | year, hand, vcov = ~firm)
      fit <- m$fits[[as.character(h)]]
      expect_equal(unname(coef(fit)), unname(coef(ref)), tolerance = 1e-8)
      expect_equal(unname(vcov(fit)), unname(vcov(ref)), tolerance = 1e-8, ignore_attr = TRUE)
      expect_equal(nobs(fit), nobs(ref))
    }
  }
  expect_equal(tidy(m)$horizon, rep(c(-2, 0:3), each = 2))
  expect_named(tidy(m, conf.int = TRUE), c("horizon", names(tidy(fit, conf.int = TRUE))))
  expect_output(print(m), "Local projections, 5 horizons")
  expect_s3_class(ols(lp(y, 2) ~ x, long, panel = ~ firm + year), "omnireg")
  iv <- ols(lp(log(y^2), 0:1) ~ 1 | year | x ~ treated, long, panel = ~ firm + year)
  expect_equal(iv$fits[["1"]]$estimator, "2SLS")
  expect_error(ols(lp(y, 0:1) ~ x, long), "needs the panel")
  expect_error(ols(lp(y, c(0, 40)) ~ x, long, panel = ~ firm + year), "^lp\\(y, 40\\): no row is left")
})
