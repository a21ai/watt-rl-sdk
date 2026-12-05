//! Control-plane HTTP client: posts validated wire events with transient retries and reads
//! specs, ledgers, and project summaries.

use watt_rl_sdk::schema::spec::ProjectSpec;
use watt_rl_sdk::wire::{CapabilityManifest, ChampionInstalled, DatasetEvent, LedgerRow};

use crate::auth::WattConfig;

#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
pub struct ProjectSummary {
    pub project: String,
    pub model: String,
}

#[derive(Debug, Clone)]
pub struct WattControlClient {
    agent: ureq::Agent,
    base_url: String,
    auth_header: String,
}

impl WattControlClient {
    #[must_use]
    pub fn new(cfg: &WattConfig) -> Self {
        Self {
            agent: cfg.agent(),
            base_url: cfg.base_url.clone(),
            auth_header: format!("Bearer {}", cfg.api_key),
        }
    }

    fn post(&self, endpoint: &str, body: &str) -> Result<(), String> {
        let url = format!("{}{endpoint}", self.base_url);
        crate::dataset::with_retry(&format!("POST {endpoint}"), &[200, 600, 1500], || {
            Ok(self
                .agent
                .post(&url)
                .set("Authorization", &self.auth_header)
                .set("Content-Type", "application/json")
                .send_string(body)
                .map(drop))
        })
    }

    fn get(&self, path: &str, model: Option<&str>) -> Result<Option<String>, String> {
        let mut url = format!("{}{path}", self.base_url);
        if let Some(m) = model {
            url.push_str("?model=");
            crate::dataset::push_pct_encoded(&mut url, m);
        }
        match self
            .agent
            .get(&url)
            .set("Authorization", &self.auth_header)
            .call()
        {
            Ok(resp) => {
                let mut body = String::new();
                std::io::Read::read_to_string(&mut resp.into_reader(), &mut body)
                    .map(|_| Some(body))
                    .map_err(|e| format!("GET {url}: read: {e}"))
            }
            Err(ureq::Error::Status(404, _)) => Ok(None),
            Err(e) => Err(crate::auth::format_ureq_error(&format!("GET {url}"), e)),
        }
    }

    pub fn post_manifest(&self, m: &CapabilityManifest) -> Result<(), String> {
        m.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/manifest", &m.to_json())
    }

    pub fn post_champion_installed(&self, e: &ChampionInstalled) -> Result<(), String> {
        e.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/champions", &e.to_json())
    }

    pub fn post_dataset(&self, e: &DatasetEvent) -> Result<(), String> {
        e.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/datasets", &e.to_json())
    }

    pub fn post_spec(&self, s: &ProjectSpec) -> Result<(), String> {
        s.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/specs", &s.to_json())
    }

    pub fn fetch_ledger(
        &self,
        project: &str,
        model: Option<&str>,
    ) -> Result<Vec<LedgerRow>, String> {
        let body = self
            .get(&format!("/v1/projects/{project}/experiments"), model)?
            .unwrap_or_else(|| "[]".into());
        watt_rl_sdk::wire::parse_ledger_rows(&body).map_err(|e| e.to_string())
    }

    pub fn fetch_projects(&self) -> Result<Vec<ProjectSummary>, String> {
        let body = self
            .get("/v1/projects", None)?
            .unwrap_or_else(|| "[]".into());
        serde_json::from_str(&body).map_err(|e| format!("GET /v1/projects: {e}"))
    }

    pub fn fetch_all_ledgers(&self) -> Result<Vec<LedgerRow>, String> {
        let mut rows = Vec::new();
        for p in self.fetch_projects()? {
            rows.extend(self.fetch_ledger(&p.project, Some(&p.model))?);
        }
        Ok(rows)
    }

    pub fn fetch_spec(&self, project: &str, model: &str) -> Result<Option<ProjectSpec>, String> {
        self.get(&format!("/v1/projects/{project}/spec"), Some(model))?
            .map(|body| {
                ProjectSpec::from_json(&body).map_err(|e| format!("{project}/{model} spec: {e}"))
            })
            .transpose()
    }
}
