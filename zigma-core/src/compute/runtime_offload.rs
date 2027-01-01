//! Runtime materialization for planner-generated host and disk placement.
//!
//! The planner describes where parameter pages belong, but a plan must also establish
//! the resources that execution will use.  This module creates a bounded reusable host
//! staging buffer and sparse, size-checked disk page files before step zero.  The files
//! are deliberately sparse: they reserve the address space without eagerly writing
//! potentially multi-gigabyte zeroes.  Future layer executors can fill the pages with
//! serialized weights while retaining the same manifest and page identity.

use super::{AutoFitPlan, PagingOp, PipelineComponentType, DEFAULT_PAGE_SIZE_BYTES};
use serde::Serialize;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RuntimeOffloadError {
    #[error("offload directory is not a directory: {0}")]
    NotDirectory(PathBuf),
    #[error("offload page size is invalid")]
    InvalidPageSize,
    #[error("offload page index {page_index} is out of range")]
    PageIndex { page_index: usize },
    #[error("offload page {page_index} has size {actual} bytes, expected {expected} bytes")]
    PageSize {
        page_index: usize,
        expected: u64,
        actual: u64,
    },
    #[error("failed to prepare offload storage: {0}")]
    Io(#[from] io::Error),
    #[error("failed to write offload manifest: {0}")]
    Manifest(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize)]
struct PageManifestEntry {
    component: PipelineComponentType,
    layer_index: usize,
    byte_size: u64,
    path: PathBuf,
}

#[derive(Debug, Serialize)]
struct RuntimeOffloadManifest {
    format_version: u32,
    pipeline_name: String,
    host_staging_bytes: usize,
    pages: Vec<PageManifestEntry>,
}

/// Resources held for the lifetime of a planned run.
#[derive(Debug)]
pub struct RuntimeOffloadStore {
    root: Option<PathBuf>,
    host_staging: Vec<u8>,
    pages: Vec<PageManifestEntry>,
    manifest_path: Option<PathBuf>,
}

impl RuntimeOffloadStore {
    /// Materialize host/disk resources from an auto-fit plan.
    pub fn prepare(plan: &AutoFitPlan) -> Result<Self, RuntimeOffloadError> {
        let page_size = plan
            .disk_offload_allocation
            .as_ref()
            .map(|allocation| allocation.page_size_bytes)
            .unwrap_or(DEFAULT_PAGE_SIZE_BYTES);
        if page_size == 0 {
            return Err(RuntimeOffloadError::InvalidPageSize);
        }

        // Keep host memory bounded to one page.  The buffer is reused by the eventual
        // prefetch/DMA executor instead of allocating the entire host allocation at once.
        let staging_bytes =
            usize::try_from(plan.total_host_ram_allocated_bytes.min(page_size as u64))
                .unwrap_or(page_size);
        let host_staging = vec![0_u8; staging_bytes];
        let mut pages = Vec::new();
        let mut root = None;
        let mut manifest_path = None;
        let mut name_counts: std::collections::HashMap<(PipelineComponentType, usize), usize> =
            std::collections::HashMap::new();

        if let Some(allocation) = plan.disk_offload_allocation.as_ref() {
            let dir = &allocation.offload_dir;
            if dir.exists() && !dir.is_dir() {
                return Err(RuntimeOffloadError::NotDirectory(dir.clone()));
            }
            fs::create_dir_all(dir)?;
            root = Some(dir.clone());

            for operation in &plan.paging_schedule {
                let PagingOp::PrefetchDiskToHost {
                    component,
                    layer_index,
                    byte_size,
                } = operation
                else {
                    continue;
                };
                let occ = name_counts.entry((*component, *layer_index)).or_insert(0);
                let filename = if *occ == 0 {
                    format!("page-{}-{}.bin", component_name(*component), layer_index)
                } else {
                    format!(
                        "page-{}-{}-{}.bin",
                        component_name(*component),
                        layer_index,
                        *occ
                    )
                };
                *occ += 1;
                let path = dir.join(filename);
                let file = OpenOptions::new()
                    .create(true)
                    .truncate(false)
                    .write(true)
                    .read(true)
                    .open(&path)?;
                ensure_sparse_size(&file, *byte_size)?;
                pages.push(PageManifestEntry {
                    component: *component,
                    layer_index: *layer_index,
                    byte_size: *byte_size,
                    path,
                });
            }

            let manifest = RuntimeOffloadManifest {
                format_version: 1,
                pipeline_name: plan.pipeline_name.clone(),
                host_staging_bytes: host_staging.len(),
                pages: pages.clone(),
            };
            let path = dir.join("runtime-offload-manifest.json");
            fs::write(&path, serde_json::to_vec_pretty(&manifest)?)?;
            manifest_path = Some(path);
        }

        Ok(Self {
            root,
            host_staging,
            pages,
            manifest_path,
        })
    }

    pub fn host_staging_bytes(&self) -> usize {
        self.host_staging.len()
    }

    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    pub fn root(&self) -> Option<&Path> {
        self.root.as_deref()
    }

    pub fn manifest_path(&self) -> Option<&Path> {
        self.manifest_path.as_deref()
    }

    /// Writes one staged parameter page with an exact-size check.
    pub fn write_page(&self, page_index: usize, bytes: &[u8]) -> Result<(), RuntimeOffloadError> {
        let page = self
            .pages
            .get(page_index)
            .ok_or(RuntimeOffloadError::PageIndex { page_index })?;
        if bytes.len() as u64 != page.byte_size {
            return Err(RuntimeOffloadError::PageSize {
                page_index,
                expected: page.byte_size,
                actual: bytes.len() as u64,
            });
        }
        let mut file = OpenOptions::new().write(true).open(&page.path)?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(bytes)?;
        file.sync_data()?;
        Ok(())
    }

    /// Reads one staged parameter page and verifies that the backing file is complete.
    pub fn read_page(&self, page_index: usize) -> Result<Vec<u8>, RuntimeOffloadError> {
        let page = self
            .pages
            .get(page_index)
            .ok_or(RuntimeOffloadError::PageIndex { page_index })?;
        let mut file = File::open(&page.path)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        if bytes.len() as u64 != page.byte_size {
            return Err(RuntimeOffloadError::PageSize {
                page_index,
                expected: page.byte_size,
                actual: bytes.len() as u64,
            });
        }
        Ok(bytes)
    }
}

fn ensure_sparse_size(file: &File, byte_size: u64) -> io::Result<()> {
    if file.metadata()?.len() != byte_size {
        file.set_len(byte_size)?;
    }
    Ok(())
}

fn component_name(component: PipelineComponentType) -> &'static str {
    match component {
        PipelineComponentType::Diffusion => "diffusion",
        PipelineComponentType::TextEncoder => "text-encoder",
        PipelineComponentType::Vae => "vae",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::auto_fit::{AutoFitPlan, HostRamAllocation, PagingOp};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn materializes_sparse_pages_and_manifest() {
        let root = std::env::temp_dir().join(format!(
            "zigma-runtime-offload-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        let plan = AutoFitPlan {
            pipeline_name: "test".into(),
            components: Vec::new(),
            gpu_vram_allocations: Vec::new(),
            host_ram_allocation: HostRamAllocation {
                total_ram_bytes: 1024,
                free_ram_bytes: 1024,
                safety_reserve_bytes: 0,
                allocated_bytes: 512,
                remaining_headroom_bytes: 512,
                is_exhausted: false,
            },
            disk_offload_allocation: Some(crate::compute::auto_fit::DiskOffloadAllocation {
                offload_dir: root.clone(),
                available_disk_bytes: 4096,
                allocated_bytes: 128,
                page_size_bytes: 64,
                pages_count: 1,
                remaining_disk_bytes: 3968,
            }),
            total_weights_bytes: 128,
            total_vram_allocated_bytes: 0,
            total_host_ram_allocated_bytes: 512,
            total_disk_offload_allocated_bytes: 128,
            paging_schedule: vec![PagingOp::PrefetchDiskToHost {
                component: PipelineComponentType::Diffusion,
                layer_index: 3,
                byte_size: 128,
            }],
            diagnostic_warnings: Vec::new(),
        };

        let store = RuntimeOffloadStore::prepare(&plan).expect("prepare offload");
        assert_eq!(store.host_staging_bytes(), 64);
        assert_eq!(store.page_count(), 1);
        let page = root.join("page-diffusion-3.bin");
        assert_eq!(std::fs::metadata(page).expect("page").len(), 128);
        assert!(root.join("runtime-offload-manifest.json").is_file());
        let payload: Vec<u8> = (0..128).map(|value| value as u8).collect();
        store.write_page(0, &payload).expect("write page");
        assert_eq!(store.read_page(0).expect("read page"), payload);
        assert!(matches!(
            store.write_page(0, &[0_u8; 4]),
            Err(RuntimeOffloadError::PageSize { .. })
        ));
        let _ = std::fs::remove_dir_all(root);
    }
}
