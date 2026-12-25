# Standard errors

Supported `se_method` values:

- `"iid"` for homoskedastic standard errors,
- `"HC1"` (default), `"HC2"`, `"HC3"` for heteroskedasticity-robust standard errors,
- `{"CRV1": "cluster_var"}` for one-way cluster-robust standard errors,
- `{"CRV1": "cluster_1 + cluster_2"}` for two-way Cameron–Gelbach–Miller cluster-robust standard errors,
- `"none"` to skip variance estimation.
