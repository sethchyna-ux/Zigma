#![allow(clippy::too_many_arguments, clippy::result_large_err)]

extern crate self as zigma_core;

#[allow(clippy::all)]
pub mod zgeneration {
    tonic::include_proto!("zgeneration");
}

pub mod agent;
pub mod compute;
pub mod host_stats;
pub use zigma_db as db;
pub use zigma_governance::{evaluation, governance, mcp, security};
pub mod mcp_server;
pub mod inference;
pub mod training;
pub mod tunnel;
pub mod wire; // added wire module
              // Re-export the hybrid ML stack for convenience
pub use burn;
pub use candle;
