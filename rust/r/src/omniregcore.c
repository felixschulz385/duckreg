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
                                     const uint8_t *spec_json, size_t spec_json_len);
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

typedef struct {
    SEXP con;
    SEXP callbacks;
    SEXP slot;
} HostCtx;

typedef struct {
    SEXP call;
    SEXP slot;
} ToplevelEval;

static void eval_into_slot(void *data) {
    ToplevelEval *ev = (ToplevelEval *)data;
    SEXP res = PROTECT(Rf_eval(ev->call, R_BaseEnv));
    SET_VECTOR_ELT(ev->slot, 0, res);
    UNPROTECT(1);
}

static SEXP utf8_scalar_sexp(const uint8_t *ptr, size_t len) {
    if (len > (size_t)INT_MAX) {
        return Rf_ScalarString(NA_STRING);
    }
    return Rf_ScalarString(Rf_mkCharLenCE((const char *)ptr, (int)len, CE_UTF8));
}

/* Calls callback fn_idx inside R_ToplevelExec. On success, leaves the return
   value in VECTOR_ELT(ctx->slot, 0) for the caller to consume and clear. */
static int call_r_host(HostCtx *ctx, int fn_idx, SEXP arg1, SEXP arg2, HostErr *out_err) {
    int n_prot = 0;
    SEXP fn = VECTOR_ELT(ctx->callbacks, fn_idx);
    SEXP call = R_NilValue;

    if (fn_idx == CB_CHECK_INTERRUPT) {
        call = PROTECT(Rf_lang1(fn));
        n_prot++;
    } else if (arg2 == R_NilValue) {
        call = PROTECT(Rf_lang3(fn, ctx->con, arg1));
        n_prot++;
    } else {
        call = PROTECT(Rf_lang4(fn, ctx->con, arg1, arg2));
        n_prot++;
    }

    SET_VECTOR_ELT(ctx->slot, 0, R_NilValue);
    ToplevelEval ev = { call, ctx->slot };
    Rboolean ok = R_ToplevelExec(eval_into_slot, &ev);
    UNPROTECT(n_prot);

    if (!ok) {
        SET_VECTOR_ELT(ctx->slot, 0, R_NilValue);
        return HOST_ERR_LONGJMP;
    }

    SEXP res = VECTOR_ELT(ctx->slot, 0);
    if (TYPEOF(res) != VECSXP || Rf_length(res) != 2) {
        SET_VECTOR_ELT(ctx->slot, 0, R_NilValue);
        return HOST_ERR_LONGJMP;
    }

    SEXP status_sexp = VECTOR_ELT(res, 0);
    if (TYPEOF(status_sexp) != INTSXP || Rf_length(status_sexp) != 1) {
        SET_VECTOR_ELT(ctx->slot, 0, R_NilValue);
        return HOST_ERR_LONGJMP;
    }

    int status = INTEGER(status_sexp)[0];
    if (status == 0) {
        return HOST_OK;
    }

    SEXP cond = VECTOR_ELT(res, 1);
    R_PreserveObject(cond);
    out_err->kind = (status == 2) ? HOST_ERR_R_INTERRUPT : HOST_ERR_R_ERROR;
    out_err->sexp = (void *)cond;
    SET_VECTOR_ELT(ctx->slot, 0, R_NilValue);
    return out_err->kind;
}

static int host_execute(void *host, const uint8_t *sql, size_t sql_len, HostErr *out_err) {
    HostCtx *ctx = (HostCtx *)host;
    SEXP sql_sexp = PROTECT(utf8_scalar_sexp(sql, sql_len));
    int rc = call_r_host(ctx, CB_EXECUTE, sql_sexp, R_NilValue, out_err);
    SET_VECTOR_ELT(ctx->slot, 0, R_NilValue);
    UNPROTECT(1);
    return rc;
}

static int host_query(void *host, const uint8_t *sql, size_t sql_len, void *col_ctx,
                      PushNumColFn push_num, BeginStrColFn begin_str, PushStrValFn push_str,
                      HostErr *out_err) {
    HostCtx *ctx = (HostCtx *)host;
    SEXP sql_sexp = PROTECT(utf8_scalar_sexp(sql, sql_len));
    int rc = call_r_host(ctx, CB_QUERY, sql_sexp, R_NilValue, out_err);
    UNPROTECT(1);
    if (rc != HOST_OK) {
        return rc;
    }

    SEXP res = VECTOR_ELT(ctx->slot, 0);
    SEXP df = VECTOR_ELT(res, 1);
    if (TYPEOF(df) != VECSXP) {
        SET_VECTOR_ELT(ctx->slot, 0, R_NilValue);
        return HOST_ERR_BAD_DF;
    }

    R_xlen_t ncols = Rf_xlength(df);
    for (R_xlen_t j = 0; j < ncols; j++) {
        SEXP col = VECTOR_ELT(df, j);
        if (Rf_isObject(col)) {
            SET_VECTOR_ELT(ctx->slot, 0, R_NilValue);
            return HOST_ERR_BAD_TYPE;
        }
        if (TYPEOF(col) == REALSXP) {
            R_xlen_t n = Rf_xlength(col);
            push_num(col_ctx, n > 0 ? REAL(col) : NULL, (size_t)n);
        } else if (TYPEOF(col) == STRSXP) {
            R_xlen_t n = Rf_xlength(col);
            begin_str(col_ctx, (size_t)n);
            const void *vmax = vmaxget();
            for (R_xlen_t i = 0; i < n; i++) {
                SEXP elt = STRING_ELT(col, i);
                if (elt == NA_STRING) {
                    push_str(col_ctx, NULL, 0);
                } else {
                    const char *utf8 = Rf_translateCharUTF8(elt);
                    push_str(col_ctx, (const uint8_t *)utf8, strlen(utf8));
                }
            }
            vmaxset(vmax);
        } else {
            SET_VECTOR_ELT(ctx->slot, 0, R_NilValue);
            return HOST_ERR_BAD_TYPE;
        }
    }

    SET_VECTOR_ELT(ctx->slot, 0, R_NilValue);
    return HOST_OK;
}

static int host_register(void *host, const uint8_t *name, size_t name_len,
                       const uint8_t *const *col_names, const size_t *col_name_lens,
                       const double *const *col_ptrs, size_t n_cols, size_t n_rows,
                       HostErr *out_err) {
    HostCtx *ctx = (HostCtx *)host;
    if (n_rows > (size_t)INT_MAX) {
        return HOST_ERR_BAD_DF;
    }

    SEXP name_sexp = PROTECT(utf8_scalar_sexp(name, name_len));
    SEXP df = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)n_cols));
    SEXP names = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)n_cols));

    for (size_t j = 0; j < n_cols; j++) {
        SET_STRING_ELT(names, (R_xlen_t)j,
                       Rf_mkCharLenCE((const char *)col_names[j], (int)col_name_lens[j], CE_UTF8));
        SEXP vec = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n_rows));
        if (n_rows > 0) {
            memcpy(REAL(vec), col_ptrs[j], n_rows * sizeof(double));
        }
        SET_VECTOR_ELT(df, (R_xlen_t)j, vec);
        UNPROTECT(1);
    }

    SEXP rn = PROTECT(Rf_allocVector(INTSXP, 2));
    INTEGER(rn)[0] = NA_INTEGER;
    INTEGER(rn)[1] = -(int)n_rows;

    SEXP cls = PROTECT(Rf_mkString("data.frame"));
    Rf_setAttrib(df, R_NamesSymbol, names);
    Rf_setAttrib(df, R_RowNamesSymbol, rn);
    Rf_setAttrib(df, R_ClassSymbol, cls);

    int rc = call_r_host(ctx, CB_REGISTER, name_sexp, df, out_err);
    SET_VECTOR_ELT(ctx->slot, 0, R_NilValue);
    UNPROTECT(5);
    return rc;
}

static int host_unregister(void *host, const uint8_t *name, size_t name_len, HostErr *out_err) {
    HostCtx *ctx = (HostCtx *)host;
    SEXP name_sexp = PROTECT(utf8_scalar_sexp(name, name_len));
    int rc = call_r_host(ctx, CB_UNREGISTER, name_sexp, R_NilValue, out_err);
    SET_VECTOR_ELT(ctx->slot, 0, R_NilValue);
    UNPROTECT(1);
    return rc;
}

static int host_check_interrupt(void *host, HostErr *out_err) {
    HostCtx *ctx = (HostCtx *)host;
    int rc = call_r_host(ctx, CB_CHECK_INTERRUPT, R_NilValue, R_NilValue, out_err);
    SET_VECTOR_ELT(ctx->slot, 0, R_NilValue);
    return rc;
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
    ctx.slot = PROTECT(Rf_allocVector(VECSXP, 1));
    return ctx;
}

SEXP C_fit_spec(SEXP con, SEXP relation, SEXP spec_json, SEXP callbacks) {
    HostCtx ctx = make_host_ctx(con, callbacks);
    size_t rel_len = 0, spec_len = 0;
    const uint8_t *rel = sexp_utf8(relation, &rel_len);
    const uint8_t *spec = sexp_utf8(spec_json, &spec_len);
    OmniResult res = omnireg_r_fit_spec(&ctx, &HOST_OPS, rel, rel_len, spec, spec_len);
    SEXP out = PROTECT(wrap_omni_result(res, R_NilValue));
    UNPROTECT(2);
    return out;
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
    SEXP out = PROTECT(wrap_omni_result(res, R_NilValue));
    UNPROTECT(2);
    return out;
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
        SEXP out = PROTECT(wrap_omni_result(r, R_NilValue));
        UNPROTECT(2);
        return out;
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
    UNPROTECT(3);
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
    SEXP out = PROTECT(wrap_omni_result(res, R_NilValue));
    UNPROTECT(2);
    return out;
}

SEXP C_test_unregister(SEXP con, SEXP name, SEXP callbacks) {
    HostCtx ctx = make_host_ctx(con, callbacks);
    size_t name_len = 0;
    const uint8_t *name_ptr = sexp_utf8(name, &name_len);
    OmniResult res = omnireg_r_test_unregister(&ctx, &HOST_OPS, name_ptr, name_len);
    SEXP out = PROTECT(wrap_omni_result(res, R_NilValue));
    UNPROTECT(2);
    return out;
}

SEXP C_test_check_interrupt(SEXP con, SEXP callbacks) {
    HostCtx ctx = make_host_ctx(con, callbacks);
    OmniResult res = omnireg_r_test_check_interrupt(&ctx, &HOST_OPS);
    SEXP out = PROTECT(wrap_omni_result(res, R_NilValue));
    UNPROTECT(2);
    return out;
}

SEXP C_test_interrupt_loop(SEXP con, SEXP iters, SEXP callbacks) {
    HostCtx ctx = make_host_ctx(con, callbacks);
    size_t n = (size_t)Rf_asInteger(iters);
    OmniResult res = omnireg_r_test_interrupt_loop(&ctx, &HOST_OPS, n);
    SEXP out = PROTECT(wrap_omni_result(res, R_NilValue));
    UNPROTECT(2);
    return out;
}

SEXP C_test_panic(SEXP msg) {
    size_t msg_len = 0;
    const uint8_t *msg_ptr = sexp_utf8(msg, &msg_len);
    OmniResult res = omnireg_r_test_panic(msg_ptr, msg_len);
    return wrap_omni_result(res, R_NilValue);
}

static const R_CallMethodDef CallEntries[] = {
    {"C_fit_spec", (DL_FUNC)&C_fit_spec, 4},
    {"C_raise_interrupt", (DL_FUNC)&C_raise_interrupt, 0},
    {"C_check_user_interrupt", (DL_FUNC)&C_check_user_interrupt, 0},
    {"C_test_execute", (DL_FUNC)&C_test_execute, 3},
    {"C_test_query", (DL_FUNC)&C_test_query, 3},
    {"C_test_register", (DL_FUNC)&C_test_register, 5},
    {"C_test_unregister", (DL_FUNC)&C_test_unregister, 3},
    {"C_test_check_interrupt", (DL_FUNC)&C_test_check_interrupt, 2},
    {"C_test_interrupt_loop", (DL_FUNC)&C_test_interrupt_loop, 3},
    {"C_test_panic", (DL_FUNC)&C_test_panic, 1},
    {NULL, NULL, 0}
};

void R_init_omniregcore(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}
