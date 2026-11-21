//! Page-backed tensor storage for bounded host/disk model-weight access.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PagedTensorError {
    #[error("page size must be a positive multiple of four bytes")]
    InvalidPageSize,
    #[error("tensor '{0}' byte length {1} is not a multiple of 4")]
    InvalidByteLength(String, usize),
    #[error("tensor '{0}' is not present in the page manifest")]
    MissingTensor(String),
    #[error("tensor '{name}' page {page} has invalid length {actual}, expected {expected}")]
    PageLength {
        name: String,
        page: usize,
        actual: usize,
        expected: usize,
    },
    #[error("tensor '{0}' hash verification failed")]
    HashMismatch(String),
    #[error("paged tensor I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("paged tensor manifest error: {0}")]
    Manifest(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TensorManifest {
    elements: usize,
    byte_len: usize,
    sha256: String,
    pages: Vec<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoreManifest {
    format_version: u32,
    page_size_bytes: usize,
    tensors: HashMap<String, TensorManifest>,
}

/// A read/write page-backed store for serialized FP32 tensors.
#[derive(Debug, Clone)]
pub struct PagedTensorStore {
    root: PathBuf,
    page_size_bytes: usize,
    tensors: HashMap<String, TensorManifest>,
}

impl PagedTensorStore {
    pub fn materialize<P: AsRef<Path>>(
        weights: &HashMap<String, Vec<f32>>,
        root: P,
        page_size_bytes: usize,
    ) -> Result<Self, PagedTensorError> {
        if page_size_bytes == 0 || !page_size_bytes.is_multiple_of(4) {
            return Err(PagedTensorError::InvalidPageSize);
        }
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        let mut tensors = HashMap::new();
        let mut names = weights.keys().cloned().collect::<Vec<_>>();
        names.sort();
        for name in names {
            let values = &weights[&name];
            let bytes = bytemuck::cast_slice::<f32, u8>(values).to_vec();
            let mut hasher = Sha256::new();
            hasher.update(&bytes);
            let sha256 = format!("sha256:{:x}", hasher.finalize());
            let safe_name = format!("tensor-{:x}", Sha256::digest(name.as_bytes()));
            let mut pages = Vec::new();
            for (index, chunk) in bytes.chunks(page_size_bytes).enumerate() {
                let relative = PathBuf::from(format!("{safe_name}-{index:06}.bin"));
                let path = root.join(&relative);
                let temp = path.with_extension("tmp");
                let mut file = File::create(&temp)?;
                file.write_all(chunk)?;
                file.sync_all()?;
                fs::rename(temp, &path)?;
                pages.push(relative);
            }
            tensors.insert(
                name,
                TensorManifest {
                    elements: values.len(),
                    byte_len: bytes.len(),
                    sha256,
                    pages,
                },
            );
        }
        let manifest = StoreManifest {
            format_version: 1,
            page_size_bytes,
            tensors: tensors.clone(),
        };
        let manifest_path = root.join("manifest.json");
        let temp = root.join(".manifest.json.tmp");
        fs::write(&temp, serde_json::to_vec_pretty(&manifest)?)?;
        OpenOptions::new().read(true).open(&temp)?.sync_all()?;
        fs::rename(temp, &manifest_path)?;
        File::open(&root)?.sync_all()?;
        Ok(Self {
            root,
            page_size_bytes,
            tensors,
        })
    }

    pub fn open<P: AsRef<Path>>(root: P) -> Result<Self, PagedTensorError> {
        let root = root.as_ref().to_path_buf();
        let bytes = fs::read(root.join("manifest.json"))?;
        let manifest: StoreManifest = serde_json::from_slice(&bytes)?;
        if manifest.page_size_bytes == 0 || !manifest.page_size_bytes.is_multiple_of(4) {
            return Err(PagedTensorError::InvalidPageSize);
        }
        Ok(Self {
            root,
            page_size_bytes: manifest.page_size_bytes,
            tensors: manifest.tensors,
        })
    }

    pub fn page_size_bytes(&self) -> usize {
        self.page_size_bytes
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn read_tensor(&self, name: &str) -> Result<Vec<f32>, PagedTensorError> {
        let manifest = self
            .tensors
            .get(name)
            .ok_or_else(|| PagedTensorError::MissingTensor(name.into()))?;
        let mut bytes = Vec::with_capacity(manifest.byte_len);
        for (index, relative) in manifest.pages.iter().enumerate() {
            let mut page = Vec::new();
            File::open(self.root.join(relative))?.read_to_end(&mut page)?;
            let expected =
                (manifest.byte_len - index * self.page_size_bytes).min(self.page_size_bytes);
            if page.len() != expected {
                return Err(PagedTensorError::PageLength {
                    name: name.into(),
                    page: index,
                    actual: page.len(),
                    expected,
                });
            }
            bytes.extend_from_slice(&page);
        }
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        if format!("sha256:{:x}", hasher.finalize()) != manifest.sha256 {
            return Err(PagedTensorError::HashMismatch(name.into()));
        }
        if !bytes.len().is_multiple_of(4) {
            return Err(PagedTensorError::InvalidByteLength(
                name.into(),
                bytes.len(),
            ));
        }
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn materializes_and_reads_real_tensor_pages() {
        let root = std::env::temp_dir().join(format!(
            "zigma-paged-tensor-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let weights = HashMap::from([(
            String::from("layer_0.attn.w_q"),
            (0..17).map(|v| v as f32).collect(),
        )]);
        let store = PagedTensorStore::materialize(&weights, &root, 16).unwrap();
        assert_eq!(store.page_size_bytes(), 16);
        assert_eq!(
            store.read_tensor("layer_0.attn.w_q").unwrap(),
            weights["layer_0.attn.w_q"]
        );
        let reopened = PagedTensorStore::open(&root).unwrap();
        assert_eq!(
            reopened.read_tensor("layer_0.attn.w_q").unwrap(),
            weights["layer_0.attn.w_q"]
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn detects_tampered_page() {
        let root = std::env::temp_dir().join(format!(
            "zigma-paged-tensor-tamper-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let weights = HashMap::from([(String::from("w"), vec![1.0f32; 5])]);
        let store = PagedTensorStore::materialize(&weights, &root, 16).unwrap();
        let page = store.tensors["w"].pages[0].clone();
        fs::write(root.join(page), [0_u8; 16]).unwrap();
        assert!(matches!(
            store.read_tensor("w"),
            Err(PagedTensorError::HashMismatch(_))
        ));
        fs::remove_dir_all(root).unwrap();
    }
}
