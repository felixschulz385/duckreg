test_that("formulas reach the core in its notation", {
  expect_equal(formula_text(y ~ x + log(w)), "y ~ x + log(w)")
  expect_equal(formula_text(log(y) ~ x | f + g), "log(y) ~ x | f + g")
  expect_equal(formula_text(y ~ x | f + g | d ~ z1 + z2), "y ~ x | f + g | (d ~ z1 + z2)")
  expect_equal(formula_text(y ~ x | f | (d ~ z)), "y ~ x | f | (d ~ z)")
  expect_equal(formula_text(y ~ x | d ~ z), "y ~ x | 0 | (d ~ z)")
  expect_equal(formula_text(y ~ x | (d ~ z)), "y ~ x | 0 | (d ~ z)")
  expect_equal(formula_text(y ~ x + via(m1, m2) | f), "y ~ x + via(m1, m2) | f")
  expect_equal(formula_text(y ~ I(t > 5L) + I(g == "a")), "y ~ I(t > 5) + I(g == 'a')")
  long <- reformulate(paste0("a_long_variable_name_", 1:60), "y")
  expect_false(grepl("\n", formula_text(long)))
  expect_error(formula_text(~x), "outcome")
  expect_error(formula_text("y ~ x"), "formula")
  expect_error(formula_text(y ~ x ~ z), "two")
})

test_that("standard errors are translated", {
  expect_equal(se_method("hetero"), "HC1")
  expect_equal(se_method(~unit), list(CRV1 = "unit"))
  expect_equal(se_method(~ unit + year), list(CRV1 = "unit + year"))
  expect_error(se_method("cluster"), "must be")
  expect_error(se_method(y ~ x), "one-sided")
})

test_that("a release installs the core of the same version", {
  v <- package_version("0.8.0")
  expect_match(core_source(v, wheel_platform("Darwin", "arm64")),
    "/v0.8.0/omnireg-0.8.0-cp310-abi3-macosx_11_0_arm64.whl", fixed = TRUE)
  expect_equal(wheel_platform("Windows", "x86-64"), "win_amd64")
  expect_match(core_source(v, wheel_platform("Linux", "aarch64")), "git+.*@v0.8.0$")
  expect_match(core_source(package_version("0.8.0.9000")), "git+", fixed = TRUE)
})
