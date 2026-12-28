use std::collections::HashSet;

use core_rs::{Column, Connection, Error as CoreError, Result as CoreResult};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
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

        let mut kinds = Vec::with_capacity(n_cols);
        for c in 0..n_cols {
            let item = desc.get_item(c).map_err(host_err)?;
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

        let is_bulk_numeric = !kinds.is_empty()
            && kinds.iter().all(|k| matches!(k, ColKind::Number))
            && (sql.contains("GROUP BY l0") || sql.contains("_cells\""));

        if is_bulk_numeric {
            if let Ok(np) = self.py.import("numpy") {
                let dtype = np.getattr("float64").map_err(host_err)?;
                let dict_obj = cursor.call_method0("fetchnumpy").map_err(host_err)?;
                let dict = dict_obj.cast::<PyDict>().map_err(|e| host_err(e.into()))?;
                if dict.len() == n_cols {
                    let mut out = Vec::with_capacity(n_cols);
                    for val in dict.values() {
                        let arr = if val.hasattr("filled").unwrap_or(false) {
                            val.call_method1("filled", (f64::NAN,)).map_err(host_err)?
                        } else {
                            val
                        };
                        let contig = np
                            .call_method1("ascontiguousarray", (arr, &dtype))
                            .map_err(host_err)?;
                        let bytes_obj = contig.call_method0("tobytes").map_err(host_err)?;
                        let bytes = bytes_obj
                            .cast::<PyBytes>()
                            .map_err(|e| host_err(e.into()))?
                            .as_bytes();
                        let (chunks, _) = bytes.as_chunks::<8>();
                        let mut vec = Vec::with_capacity(chunks.len());
                        for &chunk in chunks {
                            vec.push(f64::from_ne_bytes(chunk));
                        }
                        out.push(Column::Number(vec));
                    }
                    return Ok(out);
                }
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

        if let Ok(pa) = self.py.import("pyarrow") {
            let float_type = pa.call_method0("float64").map_err(host_err)?;
            let array_cls = pa.getattr("Array").map_err(host_err)?;
            let dict = PyDict::new(self.py);
            for (col_name, vals) in columns {
                let mut raw = Vec::with_capacity(vals.len() * 8);
                for &v in vals {
                    raw.extend_from_slice(&v.to_ne_bytes());
                }
                let py_bytes = PyBytes::new(self.py, &raw);
                let py_buf = pa.call_method1("py_buffer", (py_bytes,)).map_err(host_err)?;
                let buffers = PyList::new(
                    self.py,
                    [self.py.None(), py_buf.into_any().unbind()],
                )
                .map_err(host_err)?;
                let arr = array_cls
                    .call_method1("from_buffers", (&float_type, n_rows, buffers))
                    .map_err(host_err)?;
                dict.set_item(col_name, arr).map_err(host_err)?;
            }
            let table = pa.call_method1("table", (dict,)).map_err(host_err)?;
            self.con
                .call_method1("register", (name, table))
                .map_err(host_err)?;
            return Ok(());
        }

        // Pure-SQL fallback when neither pyarrow nor pandas is installed.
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

    fn check_interrupt(&mut self) -> CoreResult<()> {
        self.py.check_signals().map_err(host_err)
    }
}

#[pyfunction]
fn fit(py: Python<'_>, con: Bound<'_, PyAny>, relation: &str, spec_json: &str) -> PyResult<String> {
    let mut host = PyDuckConn::new(py, con);
    match core_rs::fit(&mut host, relation, spec_json) {
        Ok(json) => Ok(json),
        Err(CoreError::Message(msg)) => Err(PyValueError::new_err(msg)),
        Err(CoreError::Host(boxed)) => match boxed.downcast::<PyErr>() {
            Ok(py_err) => Err(*py_err),
            Err(_) => Err(PyRuntimeError::new_err("unknown host error")),
        },
    }
}

#[pymodule]
fn omnireg_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit, m)?)?;
    Ok(())
}
