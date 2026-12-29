//! What the core needs from the calling language.

use std::any::Any;
use std::fmt;

/// A fetched column. The core casts every number it fetches to DOUBLE, because R returns BIGINT
/// as a double anyway. Identifiers stay in DuckDB. NULL is NaN or `None`.
#[derive(Debug, Clone, PartialEq)]
pub enum Column {
    Number(Vec<f64>),
    Text(Vec<Option<String>>),
}

pub enum Error {
    /// An error of the core itself.
    Message(String),
    /// A solver that did not reach the tolerance.
    NotConverged(String),
    /// An operation this engine cannot evaluate; the host may fall back to DuckDB.
    Unsupported(String),
    /// An exception or interrupt of the calling language, handed back to it unchanged.
    Host(Box<dyn Any + Send>),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Message(text) | Error::NotConverged(text) | Error::Unsupported(text) => write!(f, "{text}"),
            Error::Host(_) => write!(f, "error of the calling language"),
        }
    }
}

/// Lets long computations stop when the user asks for it.
pub trait Interrupt {
    /// Called regularly in long computations without a query; fails if the user pressed Ctrl-C.
    fn check_interrupt(&mut self) -> Result<()>;
}

/// The DuckDB connection of the calling language.
pub trait Connection: Interrupt {
    /// Run a statement and ignore its result.
    fn execute(&mut self, sql: &str) -> Result<()>;
    /// Run a query and fetch all columns in order. Only DOUBLE and VARCHAR columns are allowed.
    fn query(&mut self, sql: &str) -> Result<Vec<Column>>;
    /// Make numeric columns of equal length readable in SQL as `name`.
    fn register(&mut self, name: &str, columns: &[(String, Vec<f64>)]) -> Result<()>;
    fn unregister(&mut self, name: &str) -> Result<()>;
}
