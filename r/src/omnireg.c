#define R_NO_REMAP
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <R_ext/Utils.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

extern void Rf_onintr(void);

enum {
    OMNI_STATUS_OK = 0,
    OMNI_STATUS_ERR_MESSAGE = 1,
    OMNI_STATUS_ERR_HOST_ERROR = 2,
    OMNI_STATUS_ERR_HOST_INTERRUPT = 3
};

enum {
    HOST_OK = 0,
    HOST_ERR_R_ERROR = 1,
    HOST_ERR_R_INTERRUPT = 2,
    HOST_ERR_LONGJMP = 3,
    HOST_ERR_BAD_TYPE = 4,
    HOST_ERR_BAD_DF = 5
};

enum {
    CB_EXECUTE = 0,
    CB_QUERY = 1,
    CB_REGISTER = 2,
    CB_UNREGISTER = 3,
    CB_CHECK_INTERRUPT = 4
};

typedef struct {
    int kind;
    void *sexp;
} HostErr;

typedef void (*PushNumColFn)(void *ctx, const double *data, size_t len);
typedef void (*BeginStrColFn)(void *ctx, size_t cap);
typedef void (*PushStrValFn)(void *ctx, const uint8_t *ptr, size_t len);

typedef struct {
    int (*execute)(void *host, const uint8_t *sql, size_t sql_len, HostErr *out_err);
    int (*query)(void *host, const uint8_t *sql, size_t sql_len, void *col_ctx,
                 PushNumColFn push_num, BeginStrColFn begin_str, PushStrValFn push_str,
                 HostErr *out_err);
    int (*reg)(void *host, const uint8_t *name, size_t name_len,
               const uint8_t *const *col_names, const size_t *col_name_lens,
               const double *const *col_ptrs, size_t n_cols, size_t n_rows, HostErr *out_err);
    int (*unreg)(void *host, const uint8_t *name, size_t name_len, HostErr *out_err);
    int (*check_interrupt)(void *host, HostErr *out_err);
    void (*release_sexp)(void *sexp);
} HostOps;

typedef struct {
    int status;
    uint8_t *text;
    size_t text_len;
    void *sexp;
} OmniResult;

typedef struct {
    int is_text;
    size_t len;
    double *nums;
    char **strs;
} OmniColumn;

typedef struct {
    OmniResult result;
    OmniColumn *cols;
    size_t n_cols;
} OmniQueryResult;

extern void omnireg_r_free_bytes(uint8_t *ptr, size_t len);
extern void omnireg_r_free_query_result(OmniQueryResult q);
extern OmniResult omnireg_r_fit_spec(void *host, const HostOps *ops,
                                     const uint8_t *relation, size_t relation_len,
                                     const uint8_t *spec_json, size_t spec_json_len,
                                     const uint8_t *options, size_t options_len);
extern OmniResult omnireg_r_model_spec(const uint8_t *formula, size_t formula_len,
                                       const uint8_t *options, size_t options_len);
extern OmniResult omnireg_r_plan(const uint8_t *request, size_t request_len);
extern OmniResult omnireg_r_test_coef(const uint8_t *request, size_t request_len);
extern OmniResult omnireg_r_test_execute(void *host, const HostOps *ops,
                                         const uint8_t *sql, size_t sql_len);
extern OmniQueryResult omnireg_r_test_query(void *host, const HostOps *ops,
                                            const uint8_t *sql, size_t sql_len);
extern OmniResult omnireg_r_test_register(void *host, const HostOps *ops,
                                          const uint8_t *name, size_t name_len,
                                          const uint8_t *const *col_names,
                                          const size_t *col_name_lens,
                                          const double *const *col_ptrs,
                                          size_t n_cols, size_t n_rows);
extern OmniResult omnireg_r_test_unregister(void *host, const HostOps *ops,
                                            const uint8_t *name, size_t name_len);
extern OmniResult omnireg_r_test_check_interrupt(void *host, const HostOps *ops);
extern OmniResult omnireg_r_test_interrupt_loop(void *host, const HostOps *ops, size_t iters);
extern OmniResult omnireg_r_test_panic(const uint8_t *msg, size_t msg_len);
extern OmniResult omnireg_r_test_callback_error(void *host, const HostOps *ops);

typedef struct {
    SEXP con;
    SEXP callbacks;
    int force_longjmp;
} HostCtx;

typedef struct {
    HostCtx *ctx;
    int fn_idx;
    const uint8_t *str1;
    size_t len1;
    const uint8_t *const *col_names;
    const size_t *col_name_lens;
    const double *const *col_ptrs;
    size_t n_cols;
    size_t n_rows;
    void *col_ctx;
    PushNumColFn push_num;
    BeginStrColFn begin_str;
    PushStrValFn push_str;
    int rc;
    HostErr *out_err;
} HostCallArgs;

static SEXP utf8_scalar_sexp(const uint8_t *ptr, size_t len) {
    if (len > (size_t)INT_MAX) {
        return Rf_ScalarString(NA_STRING);
    }
    return Rf_ScalarString(Rf_mkCharLenCE((const char *)ptr, (int)len, CE_UTF8));
}

/* Runs the entire R interaction inside R_ToplevelExec so no R allocation or
   error can longjmp across Rust frames. */
static void host_toplevel_body(void *data) {
    HostCallArgs *a = (HostCallArgs *)data;
    int n_prot = 0;

    if (a->ctx->force_longjmp) {
        PROTECT(Rf_ScalarInteger(1));
        Rf_error("forced R error outside tryCatch");
    }

    SEXP fn = VECTOR_ELT(a->ctx->callbacks, a->fn_idx);
    SEXP call = R_NilValue;

    if (a->fn_idx == CB_CHECK_INTERRUPT) {
        call = PROTECT(Rf_lang1(fn));
        n_prot++;
    } else if (a->fn_idx == CB_REGISTER) {
        if (a->n_rows > (size_t)INT_MAX) {
            a->rc = HOST_ERR_BAD_DF;
            return;
        }
        SEXP name_sexp = PROTECT(utf8_scalar_sexp(a->str1, a->len1));
        SEXP df = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)a->n_cols));
        SEXP names = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)a->n_cols));
        n_prot += 3;

        for (size_t j = 0; j < a->n_cols; j++) {
            size_t nlen = a->col_name_lens[j];
            if (nlen > (size_t)INT_MAX) {
                UNPROTECT(n_prot);
                a->rc = HOST_ERR_BAD_DF;
                return;
            }
            SET_STRING_ELT(names, (R_xlen_t)j,
                           Rf_mkCharLenCE((const char *)a->col_names[j], (int)nlen, CE_UTF8));
            SEXP vec = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)a->n_rows));
            if (a->n_rows > 0) {
                memcpy(REAL(vec), a->col_ptrs[j], a->n_rows * sizeof(double));
            }
            SET_VECTOR_ELT(df, (R_xlen_t)j, vec);
            UNPROTECT(1);
        }

        SEXP rn = PROTECT(Rf_allocVector(INTSXP, 2));
        INTEGER(rn)[0] = NA_INTEGER;
        INTEGER(rn)[1] = -(int)a->n_rows;
        SEXP cls = PROTECT(Rf_mkString("data.frame"));
        n_prot += 2;

        Rf_setAttrib(df, R_NamesSymbol, names);
        Rf_setAttrib(df, R_RowNamesSymbol, rn);
        Rf_setAttrib(df, R_ClassSymbol, cls);

        call = PROTECT(Rf_lang4(fn, a->ctx->con, name_sexp, df));
        n_prot++;
    } else {
        SEXP arg1 = PROTECT(utf8_scalar_sexp(a->str1, a->len1));
        call = PROTECT(Rf_lang3(fn, a->ctx->con, arg1));
        n_prot += 2;
    }

    SEXP res = PROTECT(Rf_eval(call, R_BaseEnv));
    n_prot++;

    if (TYPEOF(res) != VECSXP || Rf_length(res) != 2) {
        UNPROTECT(n_prot);
        a->rc = HOST_ERR_LONGJMP;
        return;
    }

    SEXP status_sexp = VECTOR_ELT(res, 0);
    if (TYPEOF(status_sexp) != INTSXP || Rf_length(status_sexp) != 1) {
        UNPROTECT(n_prot);
        a->rc = HOST_ERR_LONGJMP;
        return;
    }

    int status = INTEGER(status_sexp)[0];
    if (status != 0) {
        SEXP cond = VECTOR_ELT(res, 1);
        R_PreserveObject(cond);
        a->out_err->kind = (status == 2) ? HOST_ERR_R_INTERRUPT : HOST_ERR_R_ERROR;
        a->out_err->sexp = (void *)cond;
        UNPROTECT(n_prot);
        a->rc = a->out_err->kind;
        return;
    }

    if (a->fn_idx == CB_QUERY) {
        SEXP df = VECTOR_ELT(res, 1);
        if (TYPEOF(df) != VECSXP) {
            UNPROTECT(n_prot);
            a->rc = HOST_ERR_BAD_DF;
            return;
        }
        R_xlen_t ncols = Rf_xlength(df);
        for (R_xlen_t j = 0; j < ncols; j++) {
            SEXP col = VECTOR_ELT(df, j);
            if (Rf_isObject(col)) {
                UNPROTECT(n_prot);
                a->rc = HOST_ERR_BAD_TYPE;
                return;
            }
            if (TYPEOF(col) == REALSXP) {
                R_xlen_t n = Rf_xlength(col);
                a->push_num(a->col_ctx, n > 0 ? REAL(col) : NULL, (size_t)n);
            } else if (TYPEOF(col) == STRSXP) {
                R_xlen_t n = Rf_xlength(col);
                a->begin_str(a->col_ctx, (size_t)n);
                const void *vmax = vmaxget();
                for (R_xlen_t i = 0; i < n; i++) {
                    SEXP elt = STRING_ELT(col, i);
                    if (elt == NA_STRING) {
                        a->push_str(a->col_ctx, NULL, 0);
                    } else {
                        const char *utf8 = Rf_translateCharUTF8(elt);
                        a->push_str(a->col_ctx, (const uint8_t *)utf8, strlen(utf8));
                    }
                }
                vmaxset(vmax);
            } else {
                UNPROTECT(n_prot);
                a->rc = HOST_ERR_BAD_TYPE;
                return;
            }
        }
    }

    UNPROTECT(n_prot);
    a->rc = HOST_OK;
}

static int run_host_toplevel(HostCallArgs *a) {
    a->rc = HOST_ERR_LONGJMP;
    if (!R_ToplevelExec(host_toplevel_body, a)) {
        return HOST_ERR_LONGJMP;
    }
    return a->rc;
}

static int host_execute(void *host, const uint8_t *sql, size_t sql_len, HostErr *out_err) {
    HostCallArgs args = {0};
    args.ctx = (HostCtx *)host;
    args.fn_idx = CB_EXECUTE;
    args.str1 = sql;
    args.len1 = sql_len;
    args.out_err = out_err;
    return run_host_toplevel(&args);
}

static int host_query(void *host, const uint8_t *sql, size_t sql_len, void *col_ctx,
                      PushNumColFn push_num, BeginStrColFn begin_str, PushStrValFn push_str,
                      HostErr *out_err) {
    HostCallArgs args = {0};
    args.ctx = (HostCtx *)host;
    args.fn_idx = CB_QUERY;
    args.str1 = sql;
    args.len1 = sql_len;
    args.col_ctx = col_ctx;
    args.push_num = push_num;
    args.begin_str = begin_str;
    args.push_str = push_str;
    args.out_err = out_err;
    return run_host_toplevel(&args);
}

static int host_register(void *host, const uint8_t *name, size_t name_len,
                       const uint8_t *const *col_names, const size_t *col_name_lens,
                       const double *const *col_ptrs, size_t n_cols, size_t n_rows,
                       HostErr *out_err) {
    HostCallArgs args = {0};
    args.ctx = (HostCtx *)host;
    args.fn_idx = CB_REGISTER;
    args.str1 = name;
    args.len1 = name_len;
    args.col_names = col_names;
    args.col_name_lens = col_name_lens;
    args.col_ptrs = col_ptrs;
    args.n_cols = n_cols;
    args.n_rows = n_rows;
    args.out_err = out_err;
    return run_host_toplevel(&args);
}

static int host_unregister(void *host, const uint8_t *name, size_t name_len, HostErr *out_err) {
    HostCallArgs args = {0};
    args.ctx = (HostCtx *)host;
    args.fn_idx = CB_UNREGISTER;
    args.str1 = name;
    args.len1 = name_len;
    args.out_err = out_err;
    return run_host_toplevel(&args);
}

static int host_check_interrupt(void *host, HostErr *out_err) {
    HostCallArgs args = {0};
    args.ctx = (HostCtx *)host;
    args.fn_idx = CB_CHECK_INTERRUPT;
    args.out_err = out_err;
    return run_host_toplevel(&args);
}

static void host_release_sexp(void *sexp) {
    if (sexp != NULL) {
        R_ReleaseObject((SEXP)sexp);
    }
}

static const HostOps HOST_OPS = {
    host_execute,
    host_query,
    host_register,
    host_unregister,
    host_check_interrupt,
    host_release_sexp
};

static SEXP wrap_omni_result(OmniResult res, SEXP ok_payload) {
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
    SEXP st = PROTECT(Rf_ScalarInteger(res.status));
    SET_VECTOR_ELT(out, 0, st);
    UNPROTECT(1);

    if (res.status == OMNI_STATUS_OK) {
        if (ok_payload != R_NilValue) {
            SET_VECTOR_ELT(out, 1, ok_payload);
        } else if (res.text != NULL) {
            SEXP txt = PROTECT(utf8_scalar_sexp(res.text, res.text_len));
            SET_VECTOR_ELT(out, 1, txt);
            UNPROTECT(1);
            omnireg_r_free_bytes(res.text, res.text_len);
        } else {
            SET_VECTOR_ELT(out, 1, R_NilValue);
        }
    } else if (res.status == OMNI_STATUS_ERR_MESSAGE) {
        SEXP msg = PROTECT(utf8_scalar_sexp(res.text, res.text_len));
        SET_VECTOR_ELT(out, 1, msg);
        UNPROTECT(1);
        omnireg_r_free_bytes(res.text, res.text_len);
    } else {
        SEXP cond = PROTECT((SEXP)res.sexp);
        R_ReleaseObject(cond);
        SET_VECTOR_ELT(out, 1, cond);
        UNPROTECT(1);
    }

    UNPROTECT(1);
    return out;
}

static const uint8_t *sexp_utf8(SEXP x, size_t *out_len) {
    const char *s = Rf_translateCharUTF8(STRING_ELT(x, 0));
    *out_len = strlen(s);
    return (const uint8_t *)s;
}

static HostCtx make_host_ctx(SEXP con, SEXP callbacks) {
    HostCtx ctx;
    ctx.con = con;
    ctx.callbacks = callbacks;
    ctx.force_longjmp = 0;
    return ctx;
}

SEXP C_model_spec(SEXP formula, SEXP options) {
    size_t formula_len = 0, options_len = 0;
    const uint8_t *text = sexp_utf8(formula, &formula_len);
    const uint8_t *opts = sexp_utf8(options, &options_len);
    return wrap_omni_result(omnireg_r_model_spec(text, formula_len, opts, options_len), R_NilValue);
}

SEXP C_plan(SEXP request) {
    size_t len = 0;
    const uint8_t *text = sexp_utf8(request, &len);
    return wrap_omni_result(omnireg_r_plan(text, len), R_NilValue);
}

SEXP C_test_coef(SEXP request) {
    size_t len = 0;
    const uint8_t *text = sexp_utf8(request, &len);
    return wrap_omni_result(omnireg_r_test_coef(text, len), R_NilValue);
}

SEXP C_fit_spec(SEXP con, SEXP relation, SEXP spec_json, SEXP options, SEXP callbacks) {
    HostCtx ctx = make_host_ctx(con, callbacks);
    size_t rel_len = 0, spec_len = 0, opts_len = 0;
    const uint8_t *rel = sexp_utf8(relation, &rel_len);
    const uint8_t *spec = sexp_utf8(spec_json, &spec_len);
    const uint8_t *opts = sexp_utf8(options, &opts_len);
    OmniResult res = omnireg_r_fit_spec(&ctx, &HOST_OPS, rel, rel_len, spec, spec_len, opts, opts_len);
    return wrap_omni_result(res, R_NilValue);
}

SEXP C_raise_interrupt(void) {
    Rf_onintr();
    return R_NilValue;
}

SEXP C_check_user_interrupt(void) {
    R_CheckUserInterrupt();
    return R_NilValue;
}

SEXP C_test_execute(SEXP con, SEXP sql, SEXP callbacks) {
    HostCtx ctx = make_host_ctx(con, callbacks);
    size_t sql_len = 0;
    const uint8_t *sql_ptr = sexp_utf8(sql, &sql_len);
    OmniResult res = omnireg_r_test_execute(&ctx, &HOST_OPS, sql_ptr, sql_len);
    return wrap_omni_result(res, R_NilValue);
}

SEXP C_test_query(SEXP con, SEXP sql, SEXP callbacks) {
    HostCtx ctx = make_host_ctx(con, callbacks);
    size_t sql_len = 0;
    const uint8_t *sql_ptr = sexp_utf8(sql, &sql_len);
    OmniQueryResult q = omnireg_r_test_query(&ctx, &HOST_OPS, sql_ptr, sql_len);

    if (q.result.status != OMNI_STATUS_OK) {
        OmniResult r = q.result;
        q.result.text = NULL;
        q.result.text_len = 0;
        omnireg_r_free_query_result(q);
        return wrap_omni_result(r, R_NilValue);
    }

    SEXP cols = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)q.n_cols));
    for (size_t j = 0; j < q.n_cols; j++) {
        OmniColumn *c = &q.cols[j];
        if (c->is_text == 0) {
            SEXP vec = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)c->len));
            double *dst = REAL(vec);
            for (size_t i = 0; i < c->len; i++) {
                double v = c->nums[i];
                dst[i] = isnan(v) ? NA_REAL : v;
            }
            SET_VECTOR_ELT(cols, (R_xlen_t)j, vec);
            UNPROTECT(1);
        } else {
            SEXP vec = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)c->len));
            for (size_t i = 0; i < c->len; i++) {
                if (c->strs[i] == NULL) {
                    SET_STRING_ELT(vec, (R_xlen_t)i, NA_STRING);
                } else {
                    SET_STRING_ELT(vec, (R_xlen_t)i,
                                   Rf_mkCharCE(c->strs[i], CE_UTF8));
                }
            }
            SET_VECTOR_ELT(cols, (R_xlen_t)j, vec);
            UNPROTECT(1);
        }
    }

    OmniResult r = q.result;
    q.result.text = NULL;
    q.result.text_len = 0;
    omnireg_r_free_query_result(q);

    SEXP out = PROTECT(wrap_omni_result(r, cols));
    UNPROTECT(2);
    return out;
}

SEXP C_test_register(SEXP con, SEXP name, SEXP col_names, SEXP col_list, SEXP callbacks) {
    HostCtx ctx = make_host_ctx(con, callbacks);
    size_t name_len = 0;
    const uint8_t *name_ptr = sexp_utf8(name, &name_len);
    size_t n_cols = (size_t)Rf_length(col_list);
    size_t n_rows = n_cols > 0 ? (size_t)Rf_length(VECTOR_ELT(col_list, 0)) : 0;

    const uint8_t **cnames = NULL;
    size_t *clens = NULL;
    const double **cptrs = NULL;
    if (n_cols > 0) {
        cnames = (const uint8_t **)R_alloc(n_cols, sizeof(uint8_t *));
        clens = (size_t *)R_alloc(n_cols, sizeof(size_t));
        cptrs = (const double **)R_alloc(n_cols, sizeof(double *));
        for (size_t j = 0; j < n_cols; j++) {
            const char *s = Rf_translateCharUTF8(STRING_ELT(col_names, (R_xlen_t)j));
            cnames[j] = (const uint8_t *)s;
            clens[j] = strlen(s);
            SEXP v = VECTOR_ELT(col_list, (R_xlen_t)j);
            cptrs[j] = Rf_length(v) > 0 ? REAL(v) : NULL;
        }
    }

    OmniResult res = omnireg_r_test_register(
        &ctx, &HOST_OPS, name_ptr, name_len, cnames, clens, cptrs, n_cols, n_rows);
    return wrap_omni_result(res, R_NilValue);
}

SEXP C_test_unregister(SEXP con, SEXP name, SEXP callbacks) {
    HostCtx ctx = make_host_ctx(con, callbacks);
    size_t name_len = 0;
    const uint8_t *name_ptr = sexp_utf8(name, &name_len);
    OmniResult res = omnireg_r_test_unregister(&ctx, &HOST_OPS, name_ptr, name_len);
    return wrap_omni_result(res, R_NilValue);
}

SEXP C_test_check_interrupt(SEXP con, SEXP callbacks) {
    HostCtx ctx = make_host_ctx(con, callbacks);
    OmniResult res = omnireg_r_test_check_interrupt(&ctx, &HOST_OPS);
    return wrap_omni_result(res, R_NilValue);
}

SEXP C_test_interrupt_loop(SEXP con, SEXP iters, SEXP callbacks) {
    HostCtx ctx = make_host_ctx(con, callbacks);
    size_t n = (size_t)Rf_asInteger(iters);
    OmniResult res = omnireg_r_test_interrupt_loop(&ctx, &HOST_OPS, n);
    return wrap_omni_result(res, R_NilValue);
}

SEXP C_test_panic(SEXP msg) {
    size_t msg_len = 0;
    const uint8_t *msg_ptr = sexp_utf8(msg, &msg_len);
    OmniResult res = omnireg_r_test_panic(msg_ptr, msg_len);
    return wrap_omni_result(res, R_NilValue);
}

SEXP C_test_callback_error(SEXP con, SEXP callbacks) {
    HostCtx ctx = make_host_ctx(con, callbacks);
    ctx.force_longjmp = 1;
    OmniResult res = omnireg_r_test_callback_error(&ctx, &HOST_OPS);
    return wrap_omni_result(res, R_NilValue);
}

static const R_CallMethodDef CallEntries[] = {
    {"C_model_spec", (DL_FUNC)&C_model_spec, 2},
    {"C_plan", (DL_FUNC)&C_plan, 1},
    {"C_test_coef", (DL_FUNC)&C_test_coef, 1},
    {"C_fit_spec", (DL_FUNC)&C_fit_spec, 5},
    {"C_raise_interrupt", (DL_FUNC)&C_raise_interrupt, 0},
    {"C_check_user_interrupt", (DL_FUNC)&C_check_user_interrupt, 0},
    {"C_test_execute", (DL_FUNC)&C_test_execute, 3},
    {"C_test_query", (DL_FUNC)&C_test_query, 3},
    {"C_test_register", (DL_FUNC)&C_test_register, 5},
    {"C_test_unregister", (DL_FUNC)&C_test_unregister, 3},
    {"C_test_check_interrupt", (DL_FUNC)&C_test_check_interrupt, 2},
    {"C_test_interrupt_loop", (DL_FUNC)&C_test_interrupt_loop, 3},
    {"C_test_panic", (DL_FUNC)&C_test_panic, 1},
    {"C_test_callback_error", (DL_FUNC)&C_test_callback_error, 2},
    {NULL, NULL, 0}
};

void R_init_omnireg(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}
