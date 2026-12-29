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
  expect_equal(se_options("hetero"), list(vcov = "HC1"))
  expect_equal(se_options(~unit), list(vcov = "CRV1", clusters = list("unit")))
  expect_equal(se_options(~ unit + year), list(vcov = "CRV1", clusters = list("unit", "year")))
  expect_error(se_options("cluster"), "must be")
  expect_error(se_options(y ~ x), "one-sided")
})

test_that("whole numbers reach the core as such", {
  expect_equal(to_json(list(n = whole(1e5), big = whole(123456789012))), '{"n":100000,"big":123456789012}')
})

test_that("files are read by their type", {
  dir <- normalizePath(tempdir(), "/")
  path <- file.path(dir, "it's.CSV.gz")
  file.create(path)
  expect_equal(file_relation(path), sprintf("read_csv_auto('%s/it''s.CSV.gz')", dir))
  expect_equal(file_relation(dir), sprintf("read_parquet('%s/**/*.parquet')", dir))
  expect_error(file_relation("x.xlsx"), "unsupported")
  expect_error(as_source("missing.parquet"), "not found")
  expect_error(as_source(1:3), "must be a data frame")
})
