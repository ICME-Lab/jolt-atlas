use super::config::{AtlasSigned2, ATLAS_SIGNED2_CHUNKING};
use super::AkitaAdapterError;
use akita_config::TrustedScheduleCatalog;
use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock};

/// Validated Atlas Akita schedule catalog and its supported single-polynomial arities.
#[derive(Clone, Debug)]
pub struct AkitaScheduleArtifacts {
    catalog: TrustedScheduleCatalog<AtlasSigned2>,
    arities: BTreeSet<usize>,
}

impl AkitaScheduleArtifacts {
    /// Decode and audit a serialized `AtlasSigned2` schedule catalog.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AkitaAdapterError> {
        let catalog = TrustedScheduleCatalog::<AtlasSigned2>::from_artifact_bytes(
            bytes,
            ATLAS_SIGNED2_CHUNKING,
        )
        .map_err(AkitaAdapterError::from)?;
        let mut arities = BTreeSet::new();
        for row in catalog.catalog().rows() {
            let profiles = row.profiles();
            if profiles.precommitteds.is_empty()
                && profiles.final_group.group.num_polynomials() == 1
            {
                arities.insert(profiles.final_group.group.num_vars());
            }
        }
        Ok(Self { catalog, arities })
    }

    /// Single-polynomial arities present in the bundled catalog.
    pub fn supported_arities(&self) -> &BTreeSet<usize> {
        &self.arities
    }

    pub(crate) fn catalog(&self) -> &TrustedScheduleCatalog<AtlasSigned2> {
        &self.catalog
    }
}

/// Load the bundled `AtlasSigned2` schedule catalog once.
pub fn schedule_artifacts() -> Result<Arc<AkitaScheduleArtifacts>, AkitaAdapterError> {
    static ARTIFACTS: OnceLock<Result<Arc<AkitaScheduleArtifacts>, String>> = OnceLock::new();
    ARTIFACTS
        .get_or_init(|| {
            AkitaScheduleArtifacts::from_bytes(include_bytes!("schedules/signed2.aks"))
                .map(Arc::new)
                .map_err(|error| error.to_string())
        })
        .clone()
        .map_err(AkitaAdapterError::InvalidSetup)
}
