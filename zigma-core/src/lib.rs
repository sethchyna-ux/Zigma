#![allow(clippy::too_many_arguments, clippy::result_large_err)]

extern crate self as zigma_core;

#[allow(clippy::all)]
pub mod zgeneration {
    tonic::include_proto!("zgeneration");
}

pub mod compute;
pub mod config;
pub mod db;
pub mod evaluation;
pub mod governance;
pub mod inference;
pub mod mcp;
pub mod rpc;
pub mod scheduler;
pub mod security;
pub mod training;
// Re-export the hybrid ML stack for convenience
pub use burn;
pub use candle;
