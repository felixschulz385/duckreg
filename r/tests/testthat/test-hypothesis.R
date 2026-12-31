skip_on_cran()

set.seed(1)
n <- 600
panel <- data.frame(
  x1 = rnorm(n),
  x2 = rnorm(n),
  x3 = rnorm(n),
  z = rnorm(n),
  f = sample.int(25L, n, TRUE),
  t = sample.int(4L, n, TRUE)
)
u <- rnorm(n)
panel$d <- 0.8 * panel$z + 0.4 * u + rnorm(n, sd = 0.5)
panel$m <- 0.5 * panel$x1 + rnorm(n)
panel$y <- 1 + 1.5 * panel$x1 - 0.7 * panel$x2 + 0.4 * panel$x3 + 0.9 * panel$d + 0.6 * panel$m + panel$f / 25 + u
panel$grp <- paste0("g", panel$f %% 4)

expected_cols <- c("hypothesis", "estimate", "std.error", "statistic", "p.value", "df", "df.residual", "conf.low", "conf.high")

test_that("single, joint, chain, nonlinear and default tests work", {
  m <- ols(y ~ x1 + x2 + x3, panel, vcov = "HC1")
  r1 <- test_coef(m, "x1 = 0")
  expect_named(r1, expected_cols)
  expect_equal(nrow(r1), 1L)
  td <- tidy(m, conf.int = TRUE)
  x1 <- td[td$term == "x1", ]
  expect_equal(r1$estimate, x1$estimate, tolerance = 1e-12)
  expect_equal(r1$std.error, x1$std.error, tolerance = 1e-12)
  expect_equal(r1$statistic, x1$statistic, tolerance = 1e-12)
  expect_equal(r1$p.value, x1$p.value, tolerance = 1e-12)
  expect_equal(r1$conf.low, x1$conf.low, tolerance = 1e-12)
  expect_equal(r1$conf.high, x1$conf.high, tolerance = 1e-12)

  # Intercept alias works in R
  expect_equal(test_coef(m, "Intercept = 0")$statistic, test_coef(m, "(Intercept) = 0")$statistic, tolerance = 1e-12)

  # Joint & chain
  rj <- test_coef(m, "x1 = x2 = x3")
  rc <- test_coef(m, "x1 - x2 = 0, x2 - x3 = 0")
  expect_equal(rj$df, 2L)
  expect_true(is.na(rj$estimate) && is.na(rj$std.error) && is.na(rj$conf.low) && is.na(rj$conf.high))
  expect_equal(rj$statistic, rc$statistic, tolerance = 1e-12)

  # No hypothesis
  ra <- test_coef(m)
  expect_equal(ra$hypothesis, "all coefficients = 0")
  expect_equal(ra$df, 3L)
  expect_equal(ra$statistic, test_coef(m, "x1 = 0, x2 = 0, x3 = 0")$statistic, tolerance = 1e-12)

  # One-coefficient model (exercises length-1 JSON arrays and 1x1 vcov)
  m1 <- ols(y ~ x1 | f, panel)
  r_one <- test_coef(m1)
  expect_equal(r_one$df, 1L)
  expect_equal(r_one$statistic, test_coef(m1, "x1 = 0")$statistic, tolerance = 1e-12)
})

test_that("factor terms, df.residual edge cases and errors work", {
  m <- ols(y ~ x1 + i(t, ref = 1) + grp, panel)
  expect_equal(test_coef(m, "i(t) = 0")$df, 3L)
  expect_equal(test_coef(m, "C(t, ref = 1) = 0")$statistic, test_coef(m, "i(t) = 0")$statistic, tolerance = 1e-12)
  expect_equal(test_coef(m, "grp = 0")$statistic,
               test_coef(m, "grp::g1 = 0, grp::g2 = 0, grp::g3 = 0")$statistic, tolerance = 1e-12)

  # Missing df.residual uses normal and chi-squared
  m_inf <- m
  m_inf$df.residual <- NULL
  expect_true(is.na(test_coef(m_inf, "x1 = 0")$df.residual))
  expect_equal(test_coef(m_inf, "x1 = 0")$p.value,
               2 * stats::pnorm(-abs(test_coef(m_inf, "x1 = 0")$statistic)), tolerance = 1e-12)
  rj <- test_coef(m_inf, "x1 = 0, grp = 0")
  expect_equal(rj$p.value, stats::pchisq(rj$df * rj$statistic, rj$df, lower.tail = FALSE), tolerance = 1e-12)

  # df.residual <= 0 gives NaN
  m_zero <- m
  m_zero$df.residual <- 0L
  expect_true(is.nan(test_coef(m_zero, "x1 = 0")$p.value))
  expect_true(is.nan(test_coef(m_zero, "x1 = 0, grp = 0")$p.value))

  # Mediation & no vcov errors
  expect_error(test_coef(ols(y ~ x1 + via(m), panel), "x1 = 0"), "not supported for mediation models")
  expect_error(test_coef(ols(y ~ x1 + x2, panel, vcov = "none"), "x1 = 0"), "no covariance matrix")
  expect_error(test_coef(m, "nope = 0"), "nope")
  expect_error(test_coef(m, "x1 = 0, 2*x1 = 0"), "repeat|rank")
})

test_that("joint tests match fixest::wald", {
  skip_if_not_installed("fixest")
  m <- ols(y ~ x1 + x2 + x3 | f, panel, vcov = ~f)
  ref <- fixest::feols(y ~ x1 + x2 + x3 | f, panel, vcov = ~f, notes = FALSE)
  w <- fixest::wald(ref, c("x1", "x2"))
  r <- test_coef(m, "x1 = 0, x2 = 0")
  expect_equal(r$statistic, unname(w$stat), tolerance = 1e-6)
  expect_equal(r$p.value, unname(w$p), tolerance = 1e-6)

  mf <- ols(y ~ x1 + i(t, ref = 1) | f, panel, vcov = ~f)
  reff <- fixest::feols(y ~ x1 + i(t, ref = 1) | f, panel, vcov = ~f, notes = FALSE)
  wf <- fixest::wald(reff, "t::")
  rf <- test_coef(mf, "i(t) = 0")
  expect_equal(rf$statistic, unname(wf$stat), tolerance = 1e-6)
  expect_equal(rf$p.value, unname(wf$p), tolerance = 1e-6)
})

test_that("tests match stored car and marginaleffects reference numbers", {
  # Reference generated with car 3.1.5 and marginaleffects 1.0.0 on the same deterministic data
  # using lm(y ~ x1 + x2 + x3, data = df) (iid errors, df.residual = 26).
  i <- 1:30
  df <- data.frame(
    x1 = (i %% 7) / 3 + 1.0,
    x2 = (i %% 5) / 2 + 1.5,
    x3 = ((i * 3) %% 11) / 4 - 1.0
  )
  df$y <- 1.2 + 0.8 * df$x1 - 0.5 * df$x2 + 0.3 * df$x3 + ((i * 7) %% 13 - 6) / 10 + 0.15 * sin(i)
  m <- ols(y ~ x1 + x2 + x3, df, vcov = "iid")

  # car::linearHypothesis (v3.1.5)
  r1 <- test_coef(m, "x1 = x2")
  expect_equal(r1$statistic^2, 77.540948816440633, tolerance = 1e-10)
  expect_equal(r1$p.value, 2.7938324522213179e-09, tolerance = 1e-9)
  r2 <- test_coef(m, "x1 = 0, x2 = 0")
  expect_equal(r2$statistic, 39.322147171521493, tolerance = 1e-10)
  expect_equal(r2$p.value, 1.3751539647585098e-08, tolerance = 1e-9)
  r3 <- test_coef(m, "2*x1 + x2 = 1, x2 = x3")
  expect_equal(r3$statistic, 17.997592535368288, tolerance = 1e-10)
  expect_equal(r3$p.value, 1.2416524020428782e-05, tolerance = 1e-9)
  r4 <- test_coef(m)
  expect_equal(r4$statistic, 27.474992000592568, tolerance = 1e-10)
  expect_equal(r4$p.value, 3.1981219049205316e-08, tolerance = 1e-9)

  # marginaleffects::hypotheses (v1.0.0)
  me_ratio <- test_coef(m, "x1 / x2 = 1")
  expect_equal(me_ratio$estimate, -2.5782214119427911, tolerance = 1e-7)
  expect_equal(me_ratio$std.error, 0.43724751487976782, tolerance = 1e-5)
  expect_equal(me_ratio$statistic, -5.8964804240265103, tolerance = 1e-5)
  expect_equal(me_ratio$p.value, 3.2166418774776072e-06, tolerance = 1e-4)
  expect_equal(me_ratio$conf.low, -3.4769965507515912, tolerance = 1e-5)
  expect_equal(me_ratio$conf.high, -1.679446273133991, tolerance = 1e-5)

  me_prod <- test_coef(m, "x1 * x2 + x3 = 0.5")
  expect_equal(me_prod$estimate, -0.5001524276712096, tolerance = 1e-7)
  expect_equal(me_prod$std.error, 0.11183051254745183, tolerance = 1e-5)
  expect_equal(me_prod$statistic, -4.472414695041171, tolerance = 1e-5)
  expect_equal(me_prod$p.value, 0.00013529334824994175, tolerance = 1e-4)

  me_exp <- test_coef(m, "exp(x3) - x1^2 = 0")
  expect_equal(me_exp$estimate, 0.86549968071573402, tolerance = 1e-7)
  expect_equal(me_exp$std.error, 0.1947243428082934, tolerance = 1e-5)
  expect_equal(me_exp$statistic, 4.4447431083016706, tolerance = 1e-5)
  expect_equal(me_exp$p.value, 0.0001455322880951213, tolerance = 1e-4)
})
