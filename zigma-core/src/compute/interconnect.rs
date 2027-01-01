use crate::compute::split_mode::SplitMode;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use thiserror::Error;

/// Classification of physical interconnect between GPU accelerators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum InterconnectType {
    HostBridge,
    PcieGen3,
    PcieGen4,
    PcieGen5,
    NvLink,
    NvSwitch,
}

impl InterconnectType {
    /// Baseline unidirectional peak bandwidth in Gigabytes per second (GB/s).
    pub fn nominal_bandwidth_gbps(&self) -> f64 {
        match self {
            Self::HostBridge => 8.0,
            Self::PcieGen3 => 15.75, // PCIe 3.0 x16
            Self::PcieGen4 => 31.5,  // PCIe 4.0 x16
            Self::PcieGen5 => 63.0,  // PCIe 5.0 x16
            Self::NvLink => 300.0,   // NVLink 3/4 per GPU pair
            Self::NvSwitch => 900.0, // NVSwitch fabric
        }
    }

    /// Whether this interconnect supports direct peer-to-peer (P2P) memory access.
    pub fn supports_native_p2p(&self) -> bool {
        matches!(self, Self::NvLink | Self::NvSwitch | Self::PcieGen5)
    }

    /// Baseline one-way link latency in microseconds used by planning estimates.
    pub fn nominal_latency_us(&self) -> f64 {
        match self {
            Self::HostBridge => 10.0,
            Self::PcieGen3 | Self::PcieGen4 | Self::PcieGen5 => 2.0,
            Self::NvLink | Self::NvSwitch => 1.0,
        }
    }

    /// Minimum bandwidth required for fine-grained row-split tensor parallel reductions.
    pub const ROW_SPLIT_MIN_RECOMMENDED_GBPS: f64 = 50.0;
    /// Maximum recommended one-way latency for fine-grained row reductions.
    pub const ROW_SPLIT_MAX_RECOMMENDED_LATENCY_US: f64 = 10.0;
}

impl fmt::Display for InterconnectType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HostBridge => write!(f, "Host-Bridge (PCIe Host Fallback)"),
            Self::PcieGen3 => write!(f, "PCIe Gen3 x16"),
            Self::PcieGen4 => write!(f, "PCIe Gen4 x16"),
            Self::PcieGen5 => write!(f, "PCIe Gen5 x16"),
            Self::NvLink => write!(f, "NVLink"),
            Self::NvSwitch => write!(f, "NVSwitch Fabric"),
        }
    }
}

/// A physical or logical communication link between two GPU accelerators.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterconnectLink {
    pub source_gpu_id: usize,
    pub target_gpu_id: usize,
    pub link_type: InterconnectType,
    pub bandwidth_gbps: f64,
    pub p2p_supported: bool,
    /// Measured or user-estimated one-way latency in microseconds.
    #[serde(default = "default_latency_us")]
    pub latency_us: f64,
}

fn default_latency_us() -> f64 {
    InterconnectType::HostBridge.nominal_latency_us()
}

impl InterconnectLink {
    pub fn new(source: usize, target: usize, link_type: InterconnectType) -> Self {
        Self {
            source_gpu_id: source,
            target_gpu_id: target,
            link_type,
            bandwidth_gbps: link_type.nominal_bandwidth_gbps(),
            p2p_supported: link_type.supports_native_p2p(),
            latency_us: link_type.nominal_latency_us(),
        }
    }

    pub fn with_bandwidth(mut self, gbps: f64) -> Self {
        self.bandwidth_gbps = gbps;
        self
    }

    pub fn with_p2p(mut self, p2p: bool) -> Self {
        self.p2p_supported = p2p;
        self
    }

    pub fn with_latency_us(mut self, latency_us: f64) -> Self {
        self.latency_us = latency_us;
        self
    }
}

mod links_map_serde {
    use super::InterconnectLink;
    use serde::de::{Error as DeError, MapAccess, SeqAccess, Visitor};
    use serde::ser::SerializeMap;
    use serde::{Deserializer, Serializer};
    use std::collections::HashMap;
    use std::fmt;

    pub fn serialize<S>(
        links: &HashMap<(usize, usize), InterconnectLink>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut entries: Vec<(&(usize, usize), &InterconnectLink)> = links.iter().collect();
        entries.sort_by_key(|(&(src, dst), _)| (src, dst));
        let mut map = serializer.serialize_map(Some(entries.len()))?;
        for ((src, dst), link) in entries {
            map.serialize_entry(&format!("{src}->{dst}"), link)?;
        }
        map.end()
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> Result<HashMap<(usize, usize), InterconnectLink>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct LinksVisitor;

        impl<'de> Visitor<'de> for LinksVisitor {
            type Value = HashMap<(usize, usize), InterconnectLink>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a map keyed by \"src->dst\" or sequence of InterconnectLink")
            }

            fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut links = HashMap::with_capacity(access.size_hint().unwrap_or(0));
                while let Some((key, value)) = access.next_entry::<String, InterconnectLink>()? {
                    let (src_str, dst_str) = key.split_once("->").ok_or_else(|| {
                        M::Error::custom(format!(
                            "invalid interconnect link key '{key}'; expected 'src->dst'"
                        ))
                    })?;
                    let src = src_str.trim().parse::<usize>().map_err(|err| {
                        M::Error::custom(format!(
                            "invalid source GPU id in link key '{key}': {err}"
                        ))
                    })?;
                    let dst = dst_str.trim().parse::<usize>().map_err(|err| {
                        M::Error::custom(format!(
                            "invalid target GPU id in link key '{key}': {err}"
                        ))
                    })?;
                    links.insert((src, dst), value);
                }
                Ok(links)
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut links = HashMap::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(link) = seq.next_element::<InterconnectLink>()? {
                    links.insert((link.source_gpu_id, link.target_gpu_id), link);
                }
                Ok(links)
            }
        }

        deserializer.deserialize_any(LinksVisitor)
    }
}

/// Topology map describing inter-GPU interconnect links.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct InterconnectTopology {
    /// Directed edge map: (src, dst) -> Link
    #[serde(default, with = "links_map_serde")]
    pub links: HashMap<(usize, usize), InterconnectLink>,
    /// Minimum interconnect detected across all device pairs
    pub min_bandwidth_gbps: f64,
    /// Minimum one-way latency across all directed links, in microseconds.
    #[serde(default = "default_latency_us")]
    pub min_latency_us: f64,
    /// Whether all pairs support P2P memory access
    pub all_pairs_p2p: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TopologyWarning {
    RowSplitSuboptimalBandwidth {
        min_detected_gbps: u32,
        recommended_gbps: u32,
        message: String,
    },
    MissingPeerToPeer {
        pair: (usize, usize),
        message: String,
    },
    RowSplitHighLatency {
        min_detected_us: u32,
        recommended_us: u32,
        message: String,
    },
}

impl fmt::Display for TopologyWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RowSplitSuboptimalBandwidth {
                min_detected_gbps,
                recommended_gbps,
                message,
            } => {
                write!(
                    f,
                    "[Topology Warning] Row-split requires high-bandwidth interconnects (detected {} GB/s, recommended >= {} GB/s). {}",
                    min_detected_gbps, recommended_gbps, message
                )
            }
            Self::MissingPeerToPeer { pair, message } => {
                write!(
                    f,
                    "[Topology Warning] P2P direct access unavailable between GPU {} and GPU {}. {}",
                    pair.0, pair.1, message
                )
            }
            Self::RowSplitHighLatency {
                min_detected_us,
                recommended_us,
                message,
            } => write!(
                f,
                "[Topology Warning] Row-split latency is {} µs (recommended <= {} µs). {}",
                min_detected_us, recommended_us, message
            ),
        }
    }
}

#[derive(Debug, Error)]
pub enum InterconnectError {
    #[error("No interconnect links defined for multi-GPU execution between device {0} and {1}")]
    MissingLink(usize, usize),
    #[error("Zero GPU devices specified in topology")]
    EmptyTopology,
}

impl InterconnectTopology {
    /// Creates a fully connected homogeneous mesh topology for a list of GPU device IDs.
    pub fn homogeneous_mesh(device_ids: &[usize], link_type: InterconnectType) -> Self {
        let mut links = HashMap::new();
        let mut min_bw = f64::MAX;
        let mut all_p2p = true;

        if device_ids.len() <= 1 {
            return Self {
                links,
                min_bandwidth_gbps: link_type.nominal_bandwidth_gbps(),
                min_latency_us: link_type.nominal_latency_us(),
                all_pairs_p2p: true,
            };
        }

        let mut min_latency = f64::MAX;
        for &src in device_ids {
            for &dst in device_ids {
                if src != dst {
                    let link = InterconnectLink::new(src, dst, link_type);
                    if link.bandwidth_gbps < min_bw {
                        min_bw = link.bandwidth_gbps;
                    }
                    if link.latency_us < min_latency {
                        min_latency = link.latency_us;
                    }
                    if !link.p2p_supported {
                        all_p2p = false;
                    }
                    links.insert((src, dst), link);
                }
            }
        }

        Self {
            links,
            min_bandwidth_gbps: min_bw,
            min_latency_us: min_latency,
            all_pairs_p2p: all_p2p,
        }
    }

    /// Add or update an explicit link between two GPUs.
    pub fn insert_link(&mut self, link: InterconnectLink) {
        self.links
            .insert((link.source_gpu_id, link.target_gpu_id), link);
        self.min_bandwidth_gbps = self
            .links
            .values()
            .map(|value| value.bandwidth_gbps)
            .filter(|bw| bw.is_finite() && *bw > 0.0)
            .fold(f64::INFINITY, f64::min);
        if !self.min_bandwidth_gbps.is_finite() {
            self.min_bandwidth_gbps = 0.0;
        }
        self.min_latency_us = self
            .links
            .values()
            .map(|value| value.latency_us)
            .filter(|lat| lat.is_finite() && *lat >= 0.0)
            .fold(f64::INFINITY, f64::min);
        if !self.min_latency_us.is_finite() {
            self.min_latency_us = 0.0;
        }
        self.all_pairs_p2p = self.links.values().all(|value| value.p2p_supported);
    }

    /// Maximum one-way latency across all directed links, in microseconds.
    pub fn max_latency_us(&self) -> f64 {
        if self.links.is_empty() {
            self.min_latency_us
        } else {
            self.links
                .values()
                .map(|value| value.latency_us)
                .filter(|lat| lat.is_finite() && *lat >= 0.0)
                .fold(0.0_f64, f64::max)
        }
    }

    /// Validates the topology against the target split mode, returning warnings if performance
    /// or synchronization barriers will incur severe penalty.
    pub fn validate_split_mode(&self, mode: SplitMode) -> Vec<TopologyWarning> {
        let mut warnings = Vec::new();
        if self.links.is_empty() {
            if mode == SplitMode::Row {
                warnings.push(TopologyWarning::RowSplitSuboptimalBandwidth {
                    min_detected_gbps: 0,
                    recommended_gbps: InterconnectType::ROW_SPLIT_MIN_RECOMMENDED_GBPS as u32,
                    message: "No explicit inter-GPU interconnect links were specified for row-split tensor parallelism; verify high-bandwidth NVLink/PCIe-Gen5 fabric before running."
                        .to_string(),
                });
            }
            return warnings;
        }

        match mode {
            SplitMode::Layer => {
                // Layer split transfers only residual activations between device boundaries.
                // Standard PCIe / LAN is adequate.
            }
            SplitMode::Row => {
                // Row split requires tensor-parallel reductions on every single matmul.
                if self.min_bandwidth_gbps < InterconnectType::ROW_SPLIT_MIN_RECOMMENDED_GBPS {
                    warnings.push(TopologyWarning::RowSplitSuboptimalBandwidth {
                        min_detected_gbps: self.min_bandwidth_gbps.round() as u32,
                        recommended_gbps: InterconnectType::ROW_SPLIT_MIN_RECOMMENDED_GBPS as u32,
                        message: format!(
                            "Interconnect bandwidth ({:.2} GB/s) is below NVLink/PCIe-Gen5 thresholds. Row-split will incur severe GPU idle bubbles during per-matmul all-reduce operations. Consider using --split-mode layer instead.",
                            self.min_bandwidth_gbps
                        ),
                    });
                }

                let worst_latency_us = self.max_latency_us();
                if worst_latency_us > InterconnectType::ROW_SPLIT_MAX_RECOMMENDED_LATENCY_US {
                    warnings.push(TopologyWarning::RowSplitHighLatency {
                        min_detected_us: worst_latency_us.round() as u32,
                        recommended_us: InterconnectType::ROW_SPLIT_MAX_RECOMMENDED_LATENCY_US
                            as u32,
                        message: format!(
                            "Worst-link latency ({:.2} µs) will amplify per-matmul synchronization overhead; prefer layer split unless the link is a low-latency accelerator fabric.",
                            worst_latency_us
                        ),
                    });
                }

                let mut sorted_pairs: Vec<(usize, usize)> = self.links.keys().copied().collect();
                sorted_pairs.sort_unstable();
                for (src, dst) in sorted_pairs {
                    if let Some(link) = self.links.get(&(src, dst)) {
                        if !link.p2p_supported {
                            warnings.push(TopologyWarning::MissingPeerToPeer {
                                pair: (src, dst),
                                message: "Cross-device reduction will bounce through host system RAM, significantly degrading throughput.".to_string(),
                            });
                            break;
                        }
                    }
                }
            }
        }

        warnings
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_roundtrips_through_json_and_accepts_empty_and_seq_forms() {
        let topology = InterconnectTopology::homogeneous_mesh(&[0, 1], InterconnectType::PcieGen4);
        let serialized = serde_json::to_string(&topology).expect("serialize topology");
        let reparsed: InterconnectTopology =
            serde_json::from_str(&serialized).expect("deserialize topology");
        assert_eq!(reparsed, topology);

        let empty_obj: InterconnectTopology =
            serde_json::from_str(r#"{"links":{},"min_bandwidth_gbps":8.0,"all_pairs_p2p":true}"#)
                .expect("deserialize empty map");
        assert!(empty_obj.links.is_empty());

        let seq_json = r#"{
            "links": [
                {
                    "source_gpu_id": 0,
                    "target_gpu_id": 1,
                    "link_type": "PcieGen4",
                    "bandwidth_gbps": 31.5,
                    "p2p_supported": false,
                    "latency_us": 2.0
                }
            ],
            "min_bandwidth_gbps": 31.5,
            "all_pairs_p2p": false
        }"#;
        let from_seq: InterconnectTopology =
            serde_json::from_str(seq_json).expect("deserialize sequence links");
        assert_eq!(from_seq.links.len(), 1);
        assert!(from_seq.links.contains_key(&(0, 1)));
    }
}
