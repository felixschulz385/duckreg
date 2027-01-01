use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use core_rs::{
    ArrayColumn, Column, Connection, Error as CoreError, Interrupt, OwnedColumn, Result as CoreResult,
};
use numpy::datetime::{units, Datetime};
use numpy::{
    dtype, PyArray1, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray1, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

fn host_err(err: PyErr) -> CoreError {
    CoreError::Host(Box::new(err))
}

#[derive(Clone, Copy)]
enum ColKind {
    Number,
    Text,
}

struct PyDuckConn<'py> {
    py: Python<'py>,
    con: Bound<'py, PyAny>,
    sql_registered: HashSet<String>,
}

impl<'py> PyDuckConn<'py> {
    fn new(py: Python<'py>, con: Bound<'py, PyAny>) -> Self {
        Self {
            py,
            con,
            sql_registered: HashSet::new(),
        }
    }
}

impl<'py> Interrupt for PyDuckConn<'py> {
    fn check_interrupt(&mut self) -> CoreResult<()> {
        self.py.check_signals().map_err(host_err)
    }
}

impl<'py> Connection for PyDuckConn<'py> {
    fn execute(&mut self, sql: &str) -> CoreResult<()> {
        self.con
            .call_method1("execute", (sql,))
            .map_err(host_err)?;
        Ok(())
    }

    fn query(&mut self, sql: &str) -> CoreResult<Vec<Column>> {
        let cursor = self
            .con
            .call_method1("execute", (sql,))
            .map_err(host_err)?;
        let desc = cursor.getattr("description").map_err(host_err)?;
        let n_cols = desc.len().map_err(host_err)?;

        let mut names = HashSet::new();
        let mut kinds = Vec::with_capacity(n_cols);
        for c in 0..n_cols {
            let item = desc.get_item(c).map_err(host_err)?;
            names.insert(item.get_item(0).map_err(host_err)?.to_string());
            let type_obj = item.get_item(1).map_err(host_err)?;
            let type_str = type_obj.str().map_err(host_err)?;
            let s = type_str.to_str().map_err(host_err)?;
            let kind = match s {
                "DOUBLE" | "FLOAT" | "NUMBER" => ColKind::Number,
                "VARCHAR" | "STRING" => ColKind::Text,
                other => {
                    return Err(CoreError::Message(format!(
                        "unsupported column type '{other}' in query"
                    )));
                }
            };
            kinds.push(kind);
        }

        // fetchnumpy returns a dict, so it loses columns with equal names
        if names.len() == n_cols && kinds.iter().all(|k| matches!(k, ColKind::Number)) {
            if let Ok(np) = self.py.import("numpy") {
                let dtype = np.getattr("float64").map_err(host_err)?;
                let found = cursor.call_method0("fetchnumpy").map_err(host_err)?;
                let dict = found.cast_into::<PyDict>().map_err(|e| host_err(e.into()))?;
                let mut out = Vec::with_capacity(n_cols);
                while !dict.is_empty() {
                    // the first column, freed once it is copied
                    let key = dict.keys().get_item(0).map_err(host_err)?;
                    let val = dict.get_item(&key).map_err(host_err)?.expect("listed key");
                    dict.del_item(&key).map_err(host_err)?;
                    let arr = if val.hasattr("filled").unwrap_or(false) {
                        val.call_method1("filled", (f64::NAN,)).map_err(host_err)?
                    } else {
                        val
                    };
                    let contig = np
                        .call_method1("ascontiguousarray", (arr, &dtype))
                        .map_err(host_err)?
                        .cast_into::<PyArray1<f64>>()
                        .map_err(|e| host_err(e.into()))?;
                    out.push(Column::Number(contig.to_vec().map_err(|e| host_err(e.into()))?));
                }
                return Ok(out);
            }
        }

        let rows_obj = cursor.call_method0("fetchall").map_err(host_err)?;
        let rows = rows_obj.cast::<PyList>().map_err(|e| host_err(e.into()))?;
        let n_rows = rows.len();

        enum ColBuf {
            Number(Vec<f64>),
            Text(Vec<Option<String>>),
        }

        let mut bufs: Vec<ColBuf> = kinds
            .iter()
            .map(|&k| match k {
                ColKind::Number => ColBuf::Number(Vec::with_capacity(n_rows)),
                ColKind::Text => ColBuf::Text(Vec::with_capacity(n_rows)),
            })
            .collect();

        for row in rows.iter() {
            let tup = row.cast::<PyTuple>().map_err(|e| host_err(e.into()))?;
            for (c, buf) in bufs.iter_mut().enumerate() {
                let cell = tup.get_item(c).map_err(host_err)?;
                match buf {
                    ColBuf::Number(vec) => {
                        if cell.is_none() {
                            vec.push(f64::NAN);
                        } else {
                            let val: f64 = cell.extract().map_err(host_err)?;
                            vec.push(val);
                        }
                    }
                    ColBuf::Text(vec) => {
                        if cell.is_none() {
                            vec.push(None);
                        } else {
                            let val: String = cell.extract().map_err(host_err)?;
                            vec.push(Some(val));
                        }
                    }
                }
            }
        }

        Ok(bufs
            .into_iter()
            .map(|b| match b {
                ColBuf::Number(v) => Column::Number(v),
                ColBuf::Text(v) => Column::Text(v),
            })
            .collect())
    }

    fn register(&mut self, name: &str, columns: &[(String, Vec<f64>)]) -> CoreResult<()> {
        let n_rows = columns.first().map_or(0, |(_, v)| v.len());

        if let (Ok(np), Ok(pd)) = (self.py.import("numpy"), self.py.import("pandas")) {
            let dtype = np.getattr("float64").map_err(host_err)?;
            let dict = PyDict::new(self.py);
            for (col_name, vals) in columns {
                let mut raw = Vec::with_capacity(vals.len() * 8);
                for &v in vals {
                    raw.extend_from_slice(&v.to_ne_bytes());
                }
                let py_bytes = PyBytes::new(self.py, &raw);
                let kwargs = PyDict::new(self.py);
                kwargs.set_item("dtype", &dtype).map_err(host_err)?;
                let arr = np
                    .call_method("frombuffer", (py_bytes,), Some(&kwargs))
                    .map_err(host_err)?;
                dict.set_item(col_name, arr).map_err(host_err)?;
            }
            let df = pd.call_method1("DataFrame", (dict,)).map_err(host_err)?;
            self.con
                .call_method1("register", (name, df))
                .map_err(host_err)?;
            return Ok(());
        }

        // Pure-SQL fallback when pandas is not installed.
        let qname = format!("\"{}\"", name.replace('"', "\"\""));
        let schema = columns
            .iter()
            .map(|(c, _)| format!("\"{}\" DOUBLE", c.replace('"', "\"\"")))
            .collect::<Vec<_>>()
            .join(", ");
        self.execute(&format!("CREATE TEMP TABLE {qname} ({schema})"))?;
        self.sql_registered.insert(name.to_string());

        let chunk_size = 1000usize;
        for start in (0..n_rows).step_by(chunk_size) {
            let end = (start + chunk_size).min(n_rows);
            let mut rows_sql = Vec::with_capacity(end - start);
            for r in start..end {
                let vals = columns
                    .iter()
                    .map(|(_, v)| {
                        let x = v[r];
                        if x.is_finite() {
                            format!("{x:?}")
                        } else {
                            "CAST('nan' AS DOUBLE)".to_string()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                rows_sql.push(format!("({vals})"));
            }
            self.execute(&format!(
                "INSERT INTO {qname} VALUES {}",
                rows_sql.join(", ")
            ))?;
        }
        Ok(())
    }

    fn unregister(&mut self, name: &str) -> CoreResult<()> {
        if self.sql_registered.remove(name) {
            let qname = format!("\"{}\"", name.replace('"', "\"\""));
            return self.execute(&format!("DROP TABLE IF EXISTS {qname}"));
        }
        self.con
            .call_method1("unregister", (name,))
            .map_err(host_err)?;
        Ok(())
    }
}

struct PyInterrupt<'py>(Python<'py>);

impl Interrupt for PyInterrupt<'_> {
    fn check_interrupt(&mut self) -> CoreResult<()> {
        self.0.check_signals().map_err(host_err)
    }
}

enum PyExtracted<'py> {
    Float(PyReadonlyArray1<'py, f64>),
    Integer(PyReadonlyArray1<'py, i64>),
    Bool(PyReadonlyArray1<'py, bool>),
    Factor {
        codes: PyReadonlyArray1<'py, i32>,
        levels: Vec<String>,
    },
    Time(PyReadonlyArray1<'py, i64>),
}

impl<'py> PyExtracted<'py> {
    fn as_array_column(&self) -> PyResult<ArrayColumn<'_>> {
        match self {
            Self::Float(ro) => Ok(ArrayColumn::Float(ro.as_slice()?)),
            Self::Integer(ro) => Ok(ArrayColumn::Integer(ro.as_slice()?)),
            Self::Bool(ro) => Ok(ArrayColumn::Bool(ro.as_slice()?)),
            Self::Factor { codes, levels } => Ok(ArrayColumn::Factor {
                codes: Cow::Borrowed(codes.as_slice()?),
                levels: levels.clone(),
            }),
            Self::Time(ro) => Ok(ArrayColumn::Time(ro.as_slice()?)),
        }
    }
}

fn core_result_to_py<T>(result: CoreResult<T>) -> PyResult<T> {
    match result {
        Ok(value) => Ok(value),
        Err(CoreError::Message(msg)) => Err(PyValueError::new_err(msg)),
        Err(CoreError::NotConverged(msg)) => Err(PyRuntimeError::new_err(msg)),
        Err(CoreError::Unsupported(msg)) => Err(PyNotImplementedError::new_err(msg)),
        Err(CoreError::Host(boxed)) => match boxed.downcast::<PyErr>() {
            Ok(py_err) => Err(*py_err),
            Err(_) => Err(PyRuntimeError::new_err("unknown host error")),
        },
    }
}

#[pyfunction]
#[pyo3(signature = (con, relation, spec_json, options_json = "{}"))]
fn fit(
    py: Python<'_>,
    con: Bound<'_, PyAny>,
    relation: &str,
    spec_json: &str,
    options_json: &str,
) -> PyResult<String> {
    let mut host = PyDuckConn::new(py, con);
    let result = core_rs::Options::from_json(options_json)
        .and_then(|options| core_rs::fit(&mut host, relation, spec_json, &options));
    core_result_to_py(result)
}

#[pyfunction]
#[pyo3(signature = (columns, spec_json, options_json = "{}", retained = None))]
fn fit_arrays(
    py: Python<'_>,
    columns: Bound<'_, PyDict>,
    spec_json: &str,
    options_json: &str,
    retained: Option<Bound<'_, PyList>>,
) -> PyResult<String> {
    let options = match core_rs::Options::from_json(options_json) {
        Ok(opt) => opt,
        Err(err) => return core_result_to_py(Err(err)),
    };

    let mut extracted: Vec<(String, PyExtracted<'_>)> = Vec::with_capacity(columns.len());
    for (k, v) in columns.iter() {
        let name: String = k.extract()?;
        if let Ok(tup) = v.cast::<PyTuple>() {
            if tup.len() != 2 {
                return Err(PyTypeError::new_err(format!(
                    "column '{name}' tuple must be (codes, levels)"
                )));
            }
            let codes_arr = tup.get_item(0)?.cast_into::<PyArray1<i32>>()?;
            let codes_ro = codes_arr.try_readonly()?;
            let _ = codes_ro.as_slice()?;
            let levels_list = tup.get_item(1)?.cast_into::<PyList>()?;
            let mut levels = Vec::with_capacity(levels_list.len());
            for item in levels_list.iter() {
                levels.push(item.extract::<String>()?);
            }
            extracted.push((
                name,
                PyExtracted::Factor {
                    codes: codes_ro,
                    levels,
                },
            ));
            continue;
        }

        let arr = v.cast::<PyUntypedArray>().map_err(|_| {
            PyTypeError::new_err(format!(
                "column '{name}' must be a NumPy array or (codes, levels) tuple"
            ))
        })?;
        if arr.ndim() != 1 {
            return Err(PyTypeError::new_err(format!(
                "column '{name}' must be 1-dimensional"
            )));
        }
        let dt = arr.dtype();
        if dt.is_equiv_to(&dtype::<f64>(py)) {
            let typed = arr.cast::<PyArray1<f64>>()?;
            let ro = typed.try_readonly()?;
            let _ = ro.as_slice()?;
            extracted.push((name, PyExtracted::Float(ro)));
        } else if dt.is_equiv_to(&dtype::<i64>(py)) {
            let typed = arr.cast::<PyArray1<i64>>()?;
            let ro = typed.try_readonly()?;
            let _ = ro.as_slice()?;
            extracted.push((name, PyExtracted::Integer(ro)));
        } else if dt.is_equiv_to(&dtype::<bool>(py)) {
            let typed = arr.cast::<PyArray1<bool>>()?;
            let ro = typed.try_readonly()?;
            let _ = ro.as_slice()?;
            extracted.push((name, PyExtracted::Bool(ro)));
        } else if dt.is_equiv_to(&dtype::<Datetime<units::Microseconds>>(py)) {
            let typed = arr.cast::<PyArray1<Datetime<units::Microseconds>>>()?;
            let ro_dt = typed.try_readonly()?;
            let _ = ro_dt.as_slice()?;
            drop(ro_dt);
            let i64_view = arr
                .as_any()
                .call_method1("view", ("int64",))?
                .cast_into::<PyArray1<i64>>()?;
            let ro = i64_view.try_readonly()?;
            let _ = ro.as_slice()?;
            extracted.push((name, PyExtracted::Time(ro)));
        } else {
            return Err(PyTypeError::new_err(format!(
                "unsupported dtype '{dt}' for column '{name}'"
            )));
        }
    }

    let mut col_map: HashMap<String, ArrayColumn<'_>> = HashMap::with_capacity(extracted.len());
    for (name, ext) in &extracted {
        col_map.insert(name.clone(), ext.as_array_column()?);
    }

    let mut host = PyInterrupt(py);
    let mut rows = Vec::new();
    let keep = retained.as_ref().map(|_| &mut rows);
    let json = core_result_to_py(core_rs::fit_arrays(&mut host, &col_map, spec_json, &options, keep))?;
    if let Some(list) = retained {
        for column in rows {
            match column {
                OwnedColumn::Float(v) => list.append(PyArray1::from_vec(py, v))?,
                OwnedColumn::Integer(v) => list.append(PyArray1::from_vec(py, v))?,
            }
        }
    }
    Ok(json)
}

#[pyfunction]
fn fits_in_memory(spec_json: &str, n_rows: usize, memory_limit: &str) -> PyResult<(bool, f64)> {
    core_result_to_py(core_rs::fits_in_memory(spec_json, n_rows, memory_limit))
}

#[pyfunction]
fn plan_resources(request_json: &str) -> PyResult<String> {
    core_result_to_py(core_rs::plan_resources(request_json))
}

#[pyfunction]
fn machine_limits(machine_json: &str) -> PyResult<(u64, u64)> {
    core_result_to_py(core_rs::machine_limits(machine_json))
}

#[pyfunction]
#[pyo3(signature = (text, panel=None))]
fn parse_vcov(text: &str, panel: Option<&str>) -> PyResult<String> {
    core_result_to_py(core_rs::parse_vcov(text, panel))
}

#[pyfunction]
fn parse_formula(formula: &str) -> PyResult<String> {
    core_result_to_py(core_rs::parse_formula(formula))
}

#[pyfunction]
#[pyo3(signature = (formula, options_json = "{}"))]
fn model_spec(formula: &str, options_json: &str) -> PyResult<String> {
    core_result_to_py(core_rs::model_spec(formula, options_json))
}

#[pyfunction]
fn test_coef(request_json: &str) -> PyResult<String> {
    core_result_to_py(core_rs::test_coef(request_json))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit, m)?)?;
    m.add_function(wrap_pyfunction!(fit_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(fits_in_memory, m)?)?;
    m.add_function(wrap_pyfunction!(plan_resources, m)?)?;
    m.add_function(wrap_pyfunction!(machine_limits, m)?)?;
    m.add_function(wrap_pyfunction!(parse_vcov, m)?)?;
    m.add_function(wrap_pyfunction!(parse_formula, m)?)?;
    m.add_function(wrap_pyfunction!(model_spec, m)?)?;
    m.add_function(wrap_pyfunction!(test_coef, m)?)?;
    Ok(())
}
