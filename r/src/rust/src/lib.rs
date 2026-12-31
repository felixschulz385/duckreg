use std::any::Any;
use std::ffi::{c_char, c_int, c_void, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::str;
use std::thread;
use std::time::Duration;

use omnireg_core::{fit, model_spec, plan_resources, test_coef, Column, Connection, Error, Interrupt, Options, Result};

const STATUS_OK: c_int = 0;
const STATUS_ERR_MESSAGE: c_int = 1;
const STATUS_ERR_HOST_ERROR: c_int = 2;
const STATUS_ERR_HOST_INTERRUPT: c_int = 3;

const HOST_OK: c_int = 0;
const HOST_ERR_R_ERROR: c_int = 1;
const HOST_ERR_R_INTERRUPT: c_int = 2;
const HOST_ERR_LONGJMP: c_int = 3;
const HOST_ERR_BAD_TYPE: c_int = 4;
const HOST_ERR_BAD_DF: c_int = 5;

#[repr(C)]
pub struct HostErr {
    pub kind: c_int,
    pub sexp: *mut c_void,
}

impl Default for HostErr {
    fn default() -> Self {
        Self {
            kind: 0,
            sexp: ptr::null_mut(),
        }
    }
}

pub type PushNumColFn = unsafe extern "C" fn(ctx: *mut c_void, data: *const f64, len: usize);
pub type BeginStrColFn = unsafe extern "C" fn(ctx: *mut c_void, cap: usize);
pub type PushStrValFn = unsafe extern "C" fn(ctx: *mut c_void, ptr: *const u8, len: usize);

#[repr(C)]
pub struct HostOps {
    pub execute: unsafe extern "C" fn(
        host: *mut c_void,
        sql: *const u8,
        sql_len: usize,
        out_err: *mut HostErr,
    ) -> c_int,
    pub query: unsafe extern "C" fn(
        host: *mut c_void,
        sql: *const u8,
        sql_len: usize,
        col_ctx: *mut c_void,
        push_num: PushNumColFn,
        begin_str: BeginStrColFn,
        push_str: PushStrValFn,
        out_err: *mut HostErr,
    ) -> c_int,
    pub register: unsafe extern "C" fn(
        host: *mut c_void,
        name: *const u8,
        name_len: usize,
        col_names: *const *const u8,
        col_name_lens: *const usize,
        col_ptrs: *const *const f64,
        n_cols: usize,
        n_rows: usize,
        out_err: *mut HostErr,
    ) -> c_int,
    pub unregister: unsafe extern "C" fn(
        host: *mut c_void,
        name: *const u8,
        name_len: usize,
        out_err: *mut HostErr,
    ) -> c_int,
    pub check_interrupt: unsafe extern "C" fn(host: *mut c_void, out_err: *mut HostErr) -> c_int,
    pub release_sexp: unsafe extern "C" fn(sexp: *mut c_void),
}

#[repr(C)]
pub struct OmniResult {
    pub status: c_int,
    pub text: *mut u8,
    pub text_len: usize,
    pub sexp: *mut c_void,
}

#[repr(C)]
pub struct OmniColumn {
    pub is_text: c_int,
    pub len: usize,
    pub nums: *mut f64,
    pub strs: *mut *mut c_char,
}

#[repr(C)]
pub struct OmniQueryResult {
    pub result: OmniResult,
    pub cols: *mut OmniColumn,
    pub n_cols: usize,
}

struct PreservedSexp {
    ptr: *mut c_void,
    release: unsafe extern "C" fn(*mut c_void),
}

// R is single-threaded and the preserved SEXP stays inside R's precious list until dropped on the R thread.
unsafe impl Send for PreservedSexp {}

impl PreservedSexp {
    fn into_raw(mut self) -> *mut c_void {
        let p = self.ptr;
        self.ptr = ptr::null_mut();
        p
    }
}

impl Drop for PreservedSexp {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.release)(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

struct RHostError {
    kind: c_int,
    sexp: PreservedSexp,
}

struct RConnection {
    host: *mut c_void,
    ops: *const HostOps,
}

impl RConnection {
    fn check_status(&self, status: c_int, err: HostErr) -> Result<()> {
        match status {
            HOST_OK => Ok(()),
            HOST_ERR_R_ERROR | HOST_ERR_R_INTERRUPT => {
                let release = unsafe { (*self.ops).release_sexp };
                Err(Error::Host(Box::new(RHostError {
                    kind: status,
                    sexp: PreservedSexp {
                        ptr: err.sexp,
                        release,
                    },
                })))
            }
            HOST_ERR_LONGJMP => Err(Error::Message("unexpected R error (non-local exit)".into())),
            HOST_ERR_BAD_TYPE => Err(Error::Message(
                "query returned unsupported column type (expected DOUBLE or VARCHAR)".into(),
            )),
            HOST_ERR_BAD_DF => Err(Error::Message("query did not return a data.frame".into())),
            _ => Err(Error::Message(format!("unknown host error code: {status}"))),
        }
    }
}

unsafe extern "C" fn push_num_col(ctx: *mut c_void, data: *const f64, len: usize) {
    let cols = &mut *(ctx as *mut Vec<Column>);
    let vals = if len == 0 || data.is_null() {
        Vec::new()
    } else {
        slice::from_raw_parts(data, len)
            .iter()
            .map(|&v| if v.is_nan() { f64::NAN } else { v })
            .collect()
    };
    cols.push(Column::Number(vals));
}

unsafe extern "C" fn begin_str_col(ctx: *mut c_void, cap: usize) {
    let cols = &mut *(ctx as *mut Vec<Column>);
    cols.push(Column::Text(Vec::with_capacity(cap)));
}

unsafe extern "C" fn push_str_val(ctx: *mut c_void, ptr: *const u8, len: usize) {
    let cols = &mut *(ctx as *mut Vec<Column>);
    if let Some(Column::Text(vec)) = cols.last_mut() {
        if ptr.is_null() {
            vec.push(None);
        } else {
            let bytes = slice::from_raw_parts(ptr, len);
            vec.push(Some(String::from_utf8_lossy(bytes).into_owned()));
        }
    }
}

impl Interrupt for RConnection {
    fn check_interrupt(&mut self) -> Result<()> {
        let mut err = HostErr::default();
        let status = unsafe { ((*self.ops).check_interrupt)(self.host, &mut err) };
        self.check_status(status, err)
    }
}

impl Connection for RConnection {
    fn execute(&mut self, sql: &str) -> Result<()> {
        let mut err = HostErr::default();
        let status = unsafe { ((*self.ops).execute)(self.host, sql.as_ptr(), sql.len(), &mut err) };
        self.check_status(status, err)
    }

    fn query(&mut self, sql: &str) -> Result<Vec<Column>> {
        let mut cols: Vec<Column> = Vec::new();
        let mut err = HostErr::default();
        let status = unsafe {
            ((*self.ops).query)(
                self.host,
                sql.as_ptr(),
                sql.len(),
                (&mut cols as *mut Vec<Column>) as *mut c_void,
                push_num_col,
                begin_str_col,
                push_str_val,
                &mut err,
            )
        };
        self.check_status(status, err)?;
        Ok(cols)
    }

    fn register(&mut self, name: &str, columns: &[(String, Vec<f64>)]) -> Result<()> {
        if columns.is_empty() {
            return Err(Error::Message(
                "cannot register table with zero columns".into(),
            ));
        }
        let n_rows = columns[0].1.len();
        if columns.iter().any(|(_, v)| v.len() != n_rows) {
            return Err(Error::Message(
                "registered columns must have equal length".into(),
            ));
        }
        let col_names: Vec<*const u8> = columns.iter().map(|(n, _)| n.as_ptr()).collect();
        let col_name_lens: Vec<usize> = columns.iter().map(|(n, _)| n.len()).collect();
        let col_ptrs: Vec<*const f64> = columns.iter().map(|(_, v)| v.as_ptr()).collect();
        let mut err = HostErr::default();
        let status = unsafe {
            ((*self.ops).register)(
                self.host,
                name.as_ptr(),
                name.len(),
                col_names.as_ptr(),
                col_name_lens.as_ptr(),
                col_ptrs.as_ptr(),
                columns.len(),
                n_rows,
                &mut err,
            )
        };
        self.check_status(status, err)
    }

    fn unregister(&mut self, name: &str) -> Result<()> {
        let mut err = HostErr::default();
        let status =
            unsafe { ((*self.ops).unregister)(self.host, name.as_ptr(), name.len(), &mut err) };
        self.check_status(status, err)
    }
}

fn alloc_bytes(s: String) -> (*mut u8, usize) {
    if s.is_empty() {
        return (ptr::null_mut(), 0);
    }
    let boxed: Box<[u8]> = s.into_bytes().into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut u8;
    (ptr, len)
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("Rust panic: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("Rust panic: {s}")
    } else {
        "Rust panic".to_string()
    }
}

fn into_omni_result(res: std::thread::Result<Result<String>>) -> OmniResult {
    match res {
        Ok(Ok(text)) => {
            let (ptr, len) = alloc_bytes(text);
            OmniResult {
                status: STATUS_OK,
                text: ptr,
                text_len: len,
                sexp: ptr::null_mut(),
            }
        }
        Ok(Err(Error::Message(msg) | Error::NotConverged(msg) | Error::Unsupported(msg))) => {
            let (ptr, len) = alloc_bytes(msg);
            OmniResult {
                status: STATUS_ERR_MESSAGE,
                text: ptr,
                text_len: len,
                sexp: ptr::null_mut(),
            }
        }
        Ok(Err(Error::Host(any))) => match any.downcast::<RHostError>() {
            Ok(host_err) => {
                let status = if host_err.kind == HOST_ERR_R_INTERRUPT {
                    STATUS_ERR_HOST_INTERRUPT
                } else {
                    STATUS_ERR_HOST_ERROR
                };
                OmniResult {
                    status,
                    text: ptr::null_mut(),
                    text_len: 0,
                    sexp: host_err.sexp.into_raw(),
                }
            }
            Err(_) => {
                let (ptr, len) = alloc_bytes("error of the calling language".to_string());
                OmniResult {
                    status: STATUS_ERR_MESSAGE,
                    text: ptr,
                    text_len: len,
                    sexp: ptr::null_mut(),
                }
            }
        },
        Err(payload) => {
            let (ptr, len) = alloc_bytes(panic_message(payload));
            OmniResult {
                status: STATUS_ERR_MESSAGE,
                text: ptr,
                text_len: len,
                sexp: ptr::null_mut(),
            }
        }
    }
}

unsafe fn str_from_raw<'a>(ptr: *const u8, len: usize) -> &'a str {
    if len == 0 || ptr.is_null() {
        ""
    } else {
        let bytes = slice::from_raw_parts(ptr, len);
        str::from_utf8_unchecked(bytes)
    }
}

#[no_mangle]
pub unsafe extern "C" fn omnireg_r_free_bytes(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        let slice_ptr = ptr::slice_from_raw_parts_mut(ptr, len);
        drop(Box::from_raw(slice_ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn omnireg_r_free_query_result(q: OmniQueryResult) {
    omnireg_r_free_bytes(q.result.text, q.result.text_len);
    if !q.cols.is_null() && q.n_cols > 0 {
        let cols_box = Box::from_raw(ptr::slice_from_raw_parts_mut(q.cols, q.n_cols));
        for col in cols_box.iter() {
            if col.is_text == 0 {
                if !col.nums.is_null() && col.len > 0 {
                    drop(Box::from_raw(ptr::slice_from_raw_parts_mut(col.nums, col.len)));
                }
            } else if !col.strs.is_null() && col.len > 0 {
                let strs_box = Box::from_raw(ptr::slice_from_raw_parts_mut(col.strs, col.len));
                for &s in strs_box.iter() {
                    if !s.is_null() {
                        drop(CString::from_raw(s));
                    }
                }
            }
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn omnireg_r_fit_spec(
    host: *mut c_void,
    ops: *const HostOps,
    relation: *const u8,
    relation_len: usize,
    spec_json: *const u8,
    spec_json_len: usize,
    options: *const u8,
    options_len: usize,
) -> OmniResult {
    let rel = str_from_raw(relation, relation_len);
    let spec = str_from_raw(spec_json, spec_json_len);
    let options = str_from_raw(options, options_len);
    let res = catch_unwind(AssertUnwindSafe(|| {
        let options: Options =
            serde_json::from_str(options).map_err(|e| Error::Message(format!("invalid options: {e}")))?;
        let mut conn = RConnection { host, ops };
        fit(&mut conn, rel, spec, &options)
    }));
    into_omni_result(res)
}

/// The formula and the options of the model, as the model description that `omnireg_r_fit_spec` reads.
#[no_mangle]
pub unsafe extern "C" fn omnireg_r_model_spec(
    formula: *const u8,
    formula_len: usize,
    options: *const u8,
    options_len: usize,
) -> OmniResult {
    let (formula, options) = (str_from_raw(formula, formula_len), str_from_raw(options, options_len));
    into_omni_result(catch_unwind(AssertUnwindSafe(|| model_spec(formula, options))))
}

#[no_mangle]
pub unsafe extern "C" fn omnireg_r_plan(request: *const u8, request_len: usize) -> OmniResult {
    let request = str_from_raw(request, request_len);
    into_omni_result(catch_unwind(AssertUnwindSafe(|| plan_resources(request))))
}

#[no_mangle]
pub unsafe extern "C" fn omnireg_r_test_coef(request: *const u8, request_len: usize) -> OmniResult {
    let request = str_from_raw(request, request_len);
    into_omni_result(catch_unwind(AssertUnwindSafe(|| test_coef(request))))
}

#[no_mangle]
pub unsafe extern "C" fn omnireg_r_test_execute(
    host: *mut c_void,
    ops: *const HostOps,
    sql: *const u8,
    sql_len: usize,
) -> OmniResult {
    let sql = str_from_raw(sql, sql_len);
    let res = catch_unwind(AssertUnwindSafe(|| {
        let mut conn = RConnection { host, ops };
        conn.execute(sql).map(|()| String::new())
    }));
    into_omni_result(res)
}

#[no_mangle]
pub unsafe extern "C" fn omnireg_r_test_query(
    host: *mut c_void,
    ops: *const HostOps,
    sql: *const u8,
    sql_len: usize,
) -> OmniQueryResult {
    let sql = str_from_raw(sql, sql_len);
    let res = catch_unwind(AssertUnwindSafe(|| {
        let mut conn = RConnection { host, ops };
        conn.query(sql)
    }));
    match res {
        Ok(Ok(cols)) => {
            let mut out_cols = Vec::with_capacity(cols.len());
            for col in cols {
                match col {
                    Column::Number(v) => {
                        let len = v.len();
                        let ptr = if len == 0 {
                            ptr::null_mut()
                        } else {
                            Box::into_raw(v.into_boxed_slice()) as *mut f64
                        };
                        out_cols.push(OmniColumn {
                            is_text: 0,
                            len,
                            nums: ptr,
                            strs: ptr::null_mut(),
                        });
                    }
                    Column::Text(v) => {
                        let len = v.len();
                        let ptrs: Vec<*mut c_char> = v
                            .into_iter()
                            .map(|opt| match opt {
                                None => ptr::null_mut(),
                                Some(s) => CString::new(s)
                                    .unwrap_or_else(|_| CString::new("").unwrap())
                                    .into_raw(),
                            })
                            .collect();
                        let ptr = if len == 0 {
                            ptr::null_mut()
                        } else {
                            Box::into_raw(ptrs.into_boxed_slice()) as *mut *mut c_char
                        };
                        out_cols.push(OmniColumn {
                            is_text: 1,
                            len,
                            nums: ptr::null_mut(),
                            strs: ptr,
                        });
                    }
                }
            }
            let n_cols = out_cols.len();
            let cols_ptr = if n_cols == 0 {
                ptr::null_mut()
            } else {
                Box::into_raw(out_cols.into_boxed_slice()) as *mut OmniColumn
            };
            OmniQueryResult {
                result: OmniResult {
                    status: STATUS_OK,
                    text: ptr::null_mut(),
                    text_len: 0,
                    sexp: ptr::null_mut(),
                },
                cols: cols_ptr,
                n_cols,
            }
        }
        Ok(Err(e)) => OmniQueryResult {
            result: into_omni_result(Ok(Err(e))),
            cols: ptr::null_mut(),
            n_cols: 0,
        },
        Err(payload) => OmniQueryResult {
            result: into_omni_result(Err(payload)),
            cols: ptr::null_mut(),
            n_cols: 0,
        },
    }
}

#[no_mangle]
pub unsafe extern "C" fn omnireg_r_test_register(
    host: *mut c_void,
    ops: *const HostOps,
    name: *const u8,
    name_len: usize,
    col_names: *const *const u8,
    col_name_lens: *const usize,
    col_ptrs: *const *const f64,
    n_cols: usize,
    n_rows: usize,
) -> OmniResult {
    let name = str_from_raw(name, name_len);
    let res = catch_unwind(AssertUnwindSafe(|| {
        let names = slice::from_raw_parts(col_names, n_cols);
        let name_lens = slice::from_raw_parts(col_name_lens, n_cols);
        let ptrs = slice::from_raw_parts(col_ptrs, n_cols);
        let mut columns = Vec::with_capacity(n_cols);
        for i in 0..n_cols {
            let cname = str_from_raw(names[i], name_lens[i]).to_string();
            let vals = if n_rows == 0 {
                Vec::new()
            } else {
                slice::from_raw_parts(ptrs[i], n_rows).to_vec()
            };
            columns.push((cname, vals));
        }
        let mut conn = RConnection { host, ops };
        conn.register(name, &columns).map(|()| String::new())
    }));
    into_omni_result(res)
}

#[no_mangle]
pub unsafe extern "C" fn omnireg_r_test_unregister(
    host: *mut c_void,
    ops: *const HostOps,
    name: *const u8,
    name_len: usize,
) -> OmniResult {
    let name = str_from_raw(name, name_len);
    let res = catch_unwind(AssertUnwindSafe(|| {
        let mut conn = RConnection { host, ops };
        conn.unregister(name).map(|()| String::new())
    }));
    into_omni_result(res)
}

#[no_mangle]
pub unsafe extern "C" fn omnireg_r_test_check_interrupt(
    host: *mut c_void,
    ops: *const HostOps,
) -> OmniResult {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let mut conn = RConnection { host, ops };
        conn.check_interrupt().map(|()| String::new())
    }));
    into_omni_result(res)
}

#[no_mangle]
pub unsafe extern "C" fn omnireg_r_test_interrupt_loop(
    host: *mut c_void,
    ops: *const HostOps,
    iters: usize,
) -> OmniResult {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let mut conn = RConnection { host, ops };
        for _ in 0..iters {
            conn.check_interrupt()?;
            thread::sleep(Duration::from_millis(10));
        }
        Ok(String::new())
    }));
    into_omni_result(res)
}

#[no_mangle]
pub unsafe extern "C" fn omnireg_r_test_panic(msg: *const u8, msg_len: usize) -> OmniResult {
    let msg = str_from_raw(msg, msg_len);
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String> {
        panic!("{msg}");
    }));
    into_omni_result(res)
}

struct DropProbe<'a>(&'a mut bool);

impl Drop for DropProbe<'_> {
    fn drop(&mut self) {
        *self.0 = true;
    }
}

#[no_mangle]
pub unsafe extern "C" fn omnireg_r_test_callback_error(
    host: *mut c_void,
    ops: *const HostOps,
) -> OmniResult {
    let mut dropped = false;
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<String> {
        let _probe = DropProbe(&mut dropped);
        let mut conn = RConnection { host, ops };
        conn.execute("SELECT 1")?;
        Ok(String::new())
    }));
    if !dropped {
        return into_omni_result(Ok(Err(Error::Message(
            "Rust DropProbe did not run during unwind".into(),
        ))));
    }
    into_omni_result(res)
}
