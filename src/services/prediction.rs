/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use base64::engine::general_purpose::{STANDARD as BASE64, URL_SAFE_NO_PAD};
use base64::Engine;
use futures_core::Stream;
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, RwLock};

use crate::c;
use crate::client::{Client, ClientExt, MunaError, RequestInput, Result, SseEvent};
use crate::hf::{download_hf_file, load_hf_manifest, parse_hf_tag, HfTag};
use crate::types::{
    self, Acceleration, Device, Dtype, Prediction, PredictionResource,
    RemoteData, RemoteValue, Value,
};

/// Make predictions.
#[derive(Clone)]
pub struct PredictionService {
    pub(crate) client: Arc<dyn Client>,
    cache: Arc<RwLock<HashMap<PredictionCacheKey, LoadedPredictor>>>,
    operation_locks: Arc<Mutex<HashMap<PredictionCacheKey, Arc<Mutex<()>>>>>,
    cache_dir: PathBuf,
}

#[derive(Clone)]
struct LoadedPredictor {
    predictor: Arc<c::Predictor>,
    next_refresh: Arc<Mutex<Option<i64>>>,
}

#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
struct PredictionCacheKey {
    tag: String,
    target: String,
    compute_architecture: Option<String>,
    configuration_id: Option<String>,
}

#[derive(Deserialize, Serialize)]
struct DiskCachedPrediction {
    version: u8,
    key: PredictionCacheKey,
    cached_at: i64,
    prediction: Prediction,
}

struct PredictionResolution {
    prediction: Prediction,
    next_refresh: Option<i64>,
}

static CACHE_WRITE_SEQUENCE: AtomicU64 = AtomicU64::new(0);

impl PredictionService {
    const CACHE_VERSION: u8 = 1;
    const REFRESH_RETRY_SECONDS: i64 = 60 * 60;

    pub fn new(client: Arc<dyn Client>) -> Self {
        // The client owns the cache location (muna-unity parity); snapshot it
        // here since resource paths never move within a process lifetime.
        let cache_dir = client.cache_path().to_path_buf();
        Self {
            client,
            cache: Arc::new(RwLock::new(HashMap::new())),
            operation_locks: Arc::new(Mutex::new(HashMap::new())),
            cache_dir,
        }
    }

    /// Create a prediction. `passthrough` defaults to false; when true, remote
    /// results remain `Value::Remote` without fetching or decoding payloads.
    pub async fn create(
        &self,
        tag: &str,
        inputs: Option<HashMap<String, Value>>,
        acceleration: Option<Acceleration>,
        devices: Option<&[Device]>,
        target: Option<String>,
        compute_architecture: Option<String>,
        configuration_id: Option<String>,
        passthrough: Option<bool>,
    ) -> Result<Prediction> {
        let is_download_only = inputs.as_ref().is_some_and(HashMap::is_empty);
        let is_local =
            inputs.is_none() || is_download_only || is_local_acceleration(acceleration.as_ref());
        if is_local {
            self.create_local(
                tag,
                inputs,
                acceleration,
                devices,
                target,
                compute_architecture,
                configuration_id,
            )
            .await
        } else {
            self.create_remote(tag, &inputs.unwrap(), acceleration, passthrough.unwrap_or(false))
                .await
        }
    }

    /// Stream a prediction. `passthrough` retains encoded remote results for
    /// every event; local execution always returns native values.
    pub async fn stream(
        &self,
        tag: &str,
        inputs: HashMap<String, Value>,
        acceleration: Option<Acceleration>,
        devices: Option<&[Device]>,
        passthrough: Option<bool>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<Prediction>> + Send>>> {
        if is_local_acceleration(acceleration.as_ref()) {
            self.stream_local(tag, inputs, acceleration, devices, None, None, None)
                .await
        } else {
            self.stream_remote(tag, &inputs, acceleration, passthrough.unwrap_or(false)).await
        }
    }

    /// Delete a predictor that is loaded in memory.
    pub async fn delete(&self, tag: &str) -> Result<bool> {
        let mut cache = self.cache.write().await;
        let previous_len = cache.len();
        cache.retain(|key, _| key.tag != tag);
        Ok(cache.len() != previous_len)
    }

    async fn create_local(
        &self,
        tag: &str,
        inputs: Option<HashMap<String, Value>>,
        acceleration: Option<Acceleration>,
        devices: Option<&[Device]>,
        target: Option<String>,
        compute_architecture: Option<String>,
        configuration_id: Option<String>,
    ) -> Result<Prediction> {
        let inputs = match inputs {
            Some(inputs) if inputs.is_empty() => {
                if let Some(hf_tag) = parse_hf_tag(tag) {
                    return self.create_hf_prediction(&hf_tag).await;
                }
                let prediction = self
                    .create_raw_prediction(tag, target, compute_architecture, configuration_id)
                    .await?;
                if prediction.error.is_none() {
                    self.create_cached_prediction(&prediction).await?;
                    self.cache_preload_predictions(&prediction).await?;
                }
                return Ok(prediction);
            }
            Some(inputs) => inputs,
            None => {
                return self
                    .create_raw_prediction(tag, target, compute_architecture, configuration_id)
                    .await
            }
        };
        let inputs = deserialize_inputs(&*self.client, inputs).await?;
        let predictor = self
            .load_predictor(
                tag,
                &acceleration,
                devices,
                target,
                compute_architecture,
                configuration_id,
            )
            .await?;
        let input_map = c::ValueMap::from_dict(&inputs)?;
        let prediction = predictor.create_prediction(&input_map)?;
        Ok(to_prediction(tag, &prediction))
    }

    async fn stream_local(
        &self,
        tag: &str,
        inputs: HashMap<String, Value>,
        acceleration: Option<Acceleration>,
        devices: Option<&[Device]>,
        target: Option<String>,
        compute_architecture: Option<String>,
        configuration_id: Option<String>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<Prediction>> + Send>>> {
        let inputs = deserialize_inputs(&*self.client, inputs).await?;
        let predictor = self
            .load_predictor(
                tag,
                &acceleration,
                devices,
                target,
                compute_architecture,
                configuration_id,
            )
            .await?;
        let tag = tag.to_string();
        let input_map = c::ValueMap::from_dict(&inputs)?;
        let stream_handle = c::PredictionStream::create(predictor.raw_ptr(), &input_map)?;
        let stream = async_stream::try_stream! {
            for prediction in stream_handle {
                let prediction = prediction?;
                yield to_prediction(&tag, &prediction);
            }
        };
        Ok(Box::pin(stream))
    }

    async fn create_remote(
        &self,
        tag: &str,
        inputs: &HashMap<String, Value>,
        acceleration: Option<Acceleration>,
        passthrough: bool,
    ) -> Result<Prediction> {
        let acceleration = acceleration.unwrap_or(Acceleration::RemoteAuto);
        let input_map = serialize_inputs(inputs)?;
        let target = c::Configuration::get_target().unwrap_or_else(|_| "rust".to_string());
        let body = serde_json::json!({
            "tag": tag,
            "inputs": input_map,
            "acceleration": acceleration,
            "target": target,
        });
        let remote: Prediction = self
            .client
            .request_as(
                RequestInput::post("/predictions")
                    .base_url(self.client.inference_url())
                    .body(body),
            )
            .await?;
        parse_remote_prediction(&*self.client, remote, passthrough).await
    }

    async fn stream_remote(
        &self,
        tag: &str,
        inputs: &HashMap<String, Value>,
        acceleration: Option<Acceleration>,
        passthrough: bool,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<Prediction>> + Send>>> {
        let acceleration = acceleration.unwrap_or(Acceleration::RemoteAuto);
        let input_map = serialize_inputs(inputs)?;
        let target = c::Configuration::get_target().unwrap_or_else(|_| "rust".to_string());
        let body = serde_json::json!({
            "tag": tag,
            "inputs": input_map,
            "acceleration": acceleration,
            "target": target,
            "stream": true,
        });
        let event_stream = self
            .client
            .stream_as::<Prediction>(
                RequestInput::post("/predictions")
                    .base_url(self.client.inference_url())
                    .body(body),
            )
            .await?;
        let client = self.client.clone();
        let stream = async_stream::try_stream! {
            for await event in event_stream {
                let event: SseEvent<Prediction> = event?;
                let prediction = parse_remote_prediction(&*client, event.data, passthrough).await?;
                yield prediction;
            }
        };
        Ok(Box::pin(stream))
    }

    async fn create_raw_prediction(
        &self,
        tag: &str,
        target: Option<String>,
        compute_architecture: Option<String>,
        configuration_id: Option<String>,
    ) -> Result<Prediction> {
        let key = prediction_cache_key(tag, target, compute_architecture, configuration_id);
        self.request_raw_prediction(&key, None).await
    }

    async fn request_raw_prediction(
        &self,
        key: &PredictionCacheKey,
        prediction_id: Option<&str>,
    ) -> Result<Prediction> {
        let mut body = serde_json::json!({
            "tag": key.tag,
            "target": key.target,
            "computeArchitecture": key.compute_architecture,
        });
        if let Some(configuration_id) = &key.configuration_id {
            body["configurationId"] = serde_json::Value::String(configuration_id.clone());
        }
        if let Some(prediction_id) = prediction_id {
            body["predictionId"] = serde_json::Value::String(prediction_id.to_string());
        }
        self.client
            .request_as(RequestInput::post("/predictions").body(body))
            .await
    }

    async fn load_predictor(
        &self,
        tag: &str,
        acceleration: &Option<Acceleration>,
        devices: Option<&[Device]>,
        target: Option<String>,
        compute_architecture: Option<String>,
        configuration_id: Option<String>,
    ) -> Result<Arc<c::Predictor>> {
        let key = prediction_cache_key(tag, target, compute_architecture, configuration_id);
        if let Some(loaded) = self.cache.read().await.get(&key).cloned() {
            self.refresh_loaded_prediction(&key, &loaded).await;
            return Ok(loaded.predictor);
        }
        let operation_lock = self.operation_lock(&key).await;
        let _guard = operation_lock.lock().await;
        if let Some(loaded) = self.cache.read().await.get(&key).cloned() {
            return Ok(loaded.predictor);
        }

        let acceleration = acceleration.clone().unwrap_or(Acceleration::LocalAuto);
        let hf_tag = parse_hf_tag(tag);
        let started = Instant::now();
        let resolution = match &hf_tag {
            Some(hf_tag) => self.create_hf_prediction(hf_tag).await.map(|prediction| PredictionResolution {
                prediction,
                next_refresh: None,
            }),
            None => self.get_or_refresh_prediction(&key, false).await,
        };
        tracing::debug!(target: "muna::prediction_load", %tag, elapsed_ms = started.elapsed().as_millis() as u64, ok = resolution.is_ok(), "local prediction resolved");
        let mut resolution = resolution?;
        let configuration = self
            .create_native_configuration(tag, &acceleration, devices, &resolution.prediction)
            .await?;
        let predictor = match create_native_predictor(tag, &configuration, 1) {
            Ok(predictor) => predictor,
            Err(error) if hf_tag.is_some() => return Err(error),
            Err(_) => {
                // The native API does not expose enough detail to distinguish a
                // bad cached token/resource from other creation failures. Clear
                // the complete cache entry and perform one unpinned refetch.
                self.invalidate_prediction_cache(&key).await;
                let started = Instant::now();
                let refreshed = self.get_or_refresh_prediction(&key, true).await;
                tracing::debug!(target: "muna::prediction_load", %tag, elapsed_ms = started.elapsed().as_millis() as u64, ok = refreshed.is_ok(), "local prediction resolved for retry");
                resolution = refreshed?;
                let configuration = self
                    .create_native_configuration(tag, &acceleration, devices, &resolution.prediction)
                    .await?;
                create_native_predictor(tag, &configuration, 2)?
            }
        };
        let predictor = Arc::new(predictor);
        let loaded = LoadedPredictor {
            predictor: predictor.clone(),
            next_refresh: Arc::new(Mutex::new(resolution.next_refresh)),
        };
        self.cache.write().await.insert(key, loaded);
        Ok(predictor)
    }

    async fn create_native_configuration(
        &self,
        tag: &str,
        acceleration: &Acceleration,
        devices: Option<&[Device]>,
        prediction: &Prediction,
    ) -> Result<c::Configuration> {
        let config_token = prediction.configuration.as_deref();
        if config_token.is_none() && parse_hf_tag(tag).is_none() {
            return Err(MunaError::Prediction(format!(
                "Failed to create {tag} prediction because configuration token is missing"
            )));
        }
        let mut configuration = c::Configuration::new()?;
        configuration.set_tag(&prediction.tag)?;
        if let Some(config_token) = config_token {
            configuration.set_token(config_token)?;
        }
        configuration.set_acceleration(c::acceleration_to_c(acceleration))?;
        configuration.set_devices(devices.unwrap_or_default())?;
        if let Some(resources) = &prediction.resources {
            for resource in resources {
                configuration.add_resource(&resource.kind, &resource.url)?;
            }
        }
        for entry in parse_preload_claim(config_token) {
            // Box::pin breaks the `create -> load_predictor -> create` async
            // recursion that would otherwise make the future type infinite.
            let inputs = HashMap::from([("_".to_string(), Value::Null)]);
            let started = Instant::now();
            tracing::debug!(target: "muna::prediction_load", %tag, preload_tag = %entry.tag, "predictor preload started");
            let prediction = Box::pin(self.create(
                &entry.tag,
                Some(inputs),
                Some(entry.acceleration.clone()),
                None,
                None,
                None,
                None,
                None,
            ))
            .await;
            let result = prediction.and_then(|prediction| {
                let value = preload_output(&prediction, &entry.tag)?;
                configuration.set_metadata(&entry.metadata, value)
            });
            tracing::debug!(
                target: "muna::prediction_load",
                %tag, preload_tag = %entry.tag,
                elapsed_ms = started.elapsed().as_millis() as u64,
                ok = result.is_ok(),
                "predictor preload finished"
            );
            result?;
        }
        Ok(configuration)
    }

    /// Download local preloads under the same cache keys used by execution.
    async fn cache_preload_predictions(&self, prediction: &Prediction) -> Result<()> {
        let mut pending = parse_preload_claim(prediction.configuration.as_deref());
        let mut visited = HashSet::new();
        while let Some(entry) = pending.pop() {
            if !is_local_acceleration(Some(&entry.acceleration)) || !visited.insert(entry.tag.clone()) {
                continue;
            }
            let key = prediction_cache_key(&entry.tag, None, None, None);
            let download_error = |error: &dyn std::fmt::Display| {
                MunaError::Prediction(format!("Failed to download preload {}: {error}", entry.tag))
            };
            let preload = self
                .get_or_refresh_prediction(&key, false)
                .await
                .map_err(|error| download_error(&error))?
                .prediction;
            if let Some(error) = &preload.error {
                return Err(download_error(error));
            }
            pending.extend(parse_preload_claim(preload.configuration.as_deref()));
        }
        Ok(())
    }

    async fn get_or_refresh_prediction(
        &self,
        key: &PredictionCacheKey,
        force_refresh: bool,
    ) -> Result<PredictionResolution> {
        let cached = self.read_prediction_cache(key).await;
        if !force_refresh {
            if let Some(cached) = cached.as_ref() {
                let next_refresh = token_refresh_at(&cached.prediction, cached.cached_at);
                if next_refresh.is_none_or(|refresh_at| unix_now() < refresh_at) {
                    tracing::debug!(target: "muna::prediction_load", tag = %key.tag, "prediction resolved from SDK disk cache");
                    return Ok(PredictionResolution {
                        prediction: cached.prediction.clone(),
                        next_refresh,
                    });
                }
                match self
                    .fetch_and_cache_prediction(key, Some(&cached.prediction.id))
                    .await
                {
                    Ok(fresh) => return Ok(fresh),
                    Err(_) => {
                        return Ok(PredictionResolution {
                            prediction: cached.prediction.clone(),
                            next_refresh: Some(unix_now() + Self::REFRESH_RETRY_SECONDS),
                        });
                    }
                }
            }
        }
        self.fetch_and_cache_prediction(key, None).await
    }

    async fn fetch_and_cache_prediction(
        &self,
        key: &PredictionCacheKey,
        prediction_id: Option<&str>,
    ) -> Result<PredictionResolution> {
        let prediction = self.request_raw_prediction(key, prediction_id).await?;
        let prediction = self.create_cached_prediction(&prediction).await?;
        let cached_at = unix_now();
        let next_refresh = token_refresh_at(&prediction, cached_at);
        let cached = DiskCachedPrediction {
            version: Self::CACHE_VERSION,
            key: key.clone(),
            cached_at,
            prediction: prediction.clone(),
        };
        // A cache permission or disk-space problem must not prevent an online
        // prediction from loading successfully.
        if prediction.error.is_none() {
            let _ = self.write_prediction_cache(key, &cached).await;
        }
        Ok(PredictionResolution {
            prediction,
            next_refresh,
        })
    }

    async fn refresh_loaded_prediction(&self, key: &PredictionCacheKey, loaded: &LoadedPredictor) {
        let now = unix_now();
        if loaded
            .next_refresh
            .lock()
            .await
            .is_none_or(|refresh_at| now < refresh_at)
        {
            return;
        }
        let operation_lock = self.operation_lock(key).await;
        let _guard = operation_lock.lock().await;
        let mut next_refresh = loaded.next_refresh.lock().await;
        if next_refresh.is_none_or(|refresh_at| unix_now() < refresh_at) {
            return;
        }
        let cached = self.read_prediction_cache(key).await;
        let prediction_id = cached.as_ref().map(|cached| cached.prediction.id.as_str());
        *next_refresh = match self.fetch_and_cache_prediction(key, prediction_id).await {
            Ok(fresh) => fresh.next_refresh,
            Err(_) => Some(unix_now() + Self::REFRESH_RETRY_SECONDS),
        };
    }

    async fn operation_lock(&self, key: &PredictionCacheKey) -> Arc<Mutex<()>> {
        let mut locks = self.operation_locks.lock().await;
        locks
            .entry(key.clone())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone()
    }

    fn prediction_cache_path(&self, key: &PredictionCacheKey) -> PathBuf {
        self.cache_dir
            .join("predictions")
            .join(format!("{:016x}.json", prediction_cache_hash(key)))
    }

    async fn read_prediction_cache(
        &self,
        key: &PredictionCacheKey,
    ) -> Option<DiskCachedPrediction> {
        let data = tokio::fs::read(self.prediction_cache_path(key))
            .await
            .ok()?;
        let cached: DiskCachedPrediction = serde_json::from_slice(&data).ok()?;
        (cached.version == Self::CACHE_VERSION && cached.key == *key).then_some(cached)
    }

    async fn write_prediction_cache(
        &self,
        key: &PredictionCacheKey,
        cached: &DiskCachedPrediction,
    ) -> Result<()> {
        let path = self.prediction_cache_path(key);
        let parent = path.parent().ok_or_else(|| {
            MunaError::Prediction("Prediction cache path has no parent".to_string())
        })?;
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| MunaError::Prediction(format!("Failed to create cache: {e}")))?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let sequence = CACHE_WRITE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("prediction.json");
        let temporary = parent.join(format!(
            ".{file_name}.{}.{}.{}.tmp",
            std::process::id(),
            nonce,
            sequence
        ));
        let data = serde_json::to_vec(cached)?;
        if let Err(error) = tokio::fs::write(&temporary, data).await {
            return Err(MunaError::Prediction(format!(
                "Failed to write prediction cache: {error}"
            )));
        }
        if let Err(first_error) = tokio::fs::rename(&temporary, &path).await {
            // Windows does not replace an existing destination with rename.
            // Move the old complete entry aside, install the new complete
            // entry, then remove the backup. Cross-process races can choose
            // either valid writer, but never expose partial JSON.
            let backup = parent.join(format!(
                ".{file_name}.{}.{}.{}.backup",
                std::process::id(),
                nonce,
                sequence
            ));
            let replace_result = if tokio::fs::metadata(&path).await.is_ok()
                && tokio::fs::rename(&path, &backup).await.is_ok()
            {
                match tokio::fs::rename(&temporary, &path).await {
                    Ok(()) => {
                        let _ = tokio::fs::remove_file(&backup).await;
                        Ok(())
                    }
                    Err(error) => {
                        if tokio::fs::metadata(&path).await.is_err() {
                            let _ = tokio::fs::rename(&backup, &path).await;
                        } else {
                            let _ = tokio::fs::remove_file(&backup).await;
                        }
                        Err(error)
                    }
                }
            } else {
                Err(first_error)
            };
            if let Err(error) = replace_result {
                let _ = tokio::fs::remove_file(&temporary).await;
                return Err(MunaError::Prediction(format!(
                    "Failed to commit prediction cache: {error}"
                )));
            }
        }
        Ok(())
    }

    async fn invalidate_prediction_cache(&self, key: &PredictionCacheKey) {
        let _ = tokio::fs::remove_file(self.prediction_cache_path(key)).await;
    }

    fn get_resource_path(&self, resource: &PredictionResource) -> PathBuf {
        let url = url::Url::parse(&resource.url).ok();
        let stem = url
            .as_ref()
            .and_then(|u| u.path_segments())
            .and_then(|mut s| s.next_back())
            .unwrap_or("resource");
        let mut path = self.cache_dir.join(stem);
        if let Some(name) = &resource.name {
            path = path.join(name);
        }
        path
    }

    /// Download a prediction's resources and return a new prediction whose
    /// resource URLs point to the downloaded local paths.
    async fn create_cached_prediction(&self, prediction: &Prediction) -> Result<Prediction> {
        let resources = match &prediction.resources {
            Some(resources) => {
                let mut materialized = Vec::with_capacity(resources.len());
                for resource in resources {
                    materialized.push(self.download_resource(resource).await?);
                }
                Some(materialized)
            }
            None => None,
        };
        Ok(Prediction {
            resources,
            ..prediction.clone()
        })
    }

    /// Create a prediction from a Hugging Face repository, downloading its
    /// resources into the Hugging Face cache.
    async fn create_hf_prediction(&self, hf_tag: &HfTag) -> Result<Prediction> {
        let manifest = load_hf_manifest(hf_tag).await?;
        let mut resources = Vec::new();
        for resource in manifest.prediction.resources.iter().flatten() {
            let filename = resource.url.rsplit('/').next().unwrap_or(&resource.url);
            let path =
                download_hf_file(&hf_tag.repo_id, filename, hf_tag.revision.as_deref()).await?;
            resources.push(PredictionResource {
                url: path.to_string_lossy().into_owned(),
                ..resource.clone()
            });
        }
        Ok(Prediction {
            configuration: None,
            resources: Some(resources),
            created: created_timestamp(SystemTime::now()),
            ..manifest.prediction
        })
    }

    /// Download a single resource and return it with its URL set to the local
    /// downloaded path.
    async fn download_resource(&self, resource: &PredictionResource) -> Result<PredictionResource> {
        let path = self.get_resource_path(resource);
        if !path.exists() {
            self.client.download(&resource.url, &path, None).await?;
        }
        Ok(PredictionResource {
            url: path.to_string_lossy().into_owned(),
            ..resource.clone()
        })
    }
}

fn create_native_predictor(
    tag: &str,
    configuration: &c::Configuration,
    attempt: u32
) -> Result<c::Predictor> {
    let started = Instant::now();
    tracing::debug!(target: "muna::prediction_load", %tag, attempt, "native predictor creation started");
    let result = c::Predictor::new(configuration);
    tracing::debug!(
        target: "muna::prediction_load",
        %tag, attempt, elapsed_ms = started.elapsed().as_millis() as u64,
        ok = result.is_ok(),
        "native predictor creation finished"
    );
    result
}

fn prediction_cache_key(
    tag: &str,
    target: Option<String>,
    compute_architecture: Option<String>,
    configuration_id: Option<String>,
) -> PredictionCacheKey {
    let target = target
        .or_else(|| c::Configuration::get_target().ok())
        .unwrap_or_else(|| "rust".to_string());
    let compute_architecture = compute_architecture
        .or_else(|| c::Configuration::get_compute_architecture().ok().flatten());
    let configuration_id = configuration_id.or_else(|| c::Configuration::get_unique_id().ok());
    PredictionCacheKey {
        tag: tag.to_string(),
        target,
        compute_architecture,
        configuration_id,
    }
}

fn parse_configuration_claims<T: serde::de::DeserializeOwned>(config_token: &str) -> Option<T> {
    let payload = config_token.split('.').nth(1)?;
    let payload = URL_SAFE_NO_PAD.decode(payload).ok()?;
    serde_json::from_slice(&payload).ok()
}

fn parse_preload_claim(config_token: Option<&str>) -> Vec<PreloadEntry> {
    config_token
        .and_then(parse_configuration_claims::<ConfigurationClaims>)
        .map(|claims| claims.preload)
        .unwrap_or_default()
}

fn token_refresh_at(prediction: &Prediction, cached_at: i64) -> Option<i64> {
    let claims =
        parse_configuration_claims::<TokenTimingClaims>(prediction.configuration.as_deref()?)?;
    let exp = claims.exp?;
    let issued_at = claims.iat.unwrap_or(cached_at);
    let lifetime = exp.saturating_sub(issued_at);
    if lifetime <= 0 {
        return Some(exp);
    }
    Some(issued_at.saturating_add(lifetime / 2))
}

fn prediction_cache_hash(key: &PredictionCacheKey) -> u64 {
    let mut hasher = DefaultHasher::new();
    key.hash(&mut hasher);
    hasher.finish()
}

pub(crate) fn is_local_acceleration(acceleration: Option<&Acceleration>) -> bool {
    match acceleration {
        Some(
            Acceleration::LocalAuto
            | Acceleration::LocalCpu
            | Acceleration::LocalGpu
            | Acceleration::LocalNpu,
        ) => true,
        Some(Acceleration::Adaptive(value)) => value.starts_with("local_"),
        None => true,
        _ => false,
    }
}

fn to_prediction(tag: &str, prediction: &c::Prediction) -> Prediction {
    // Anchor completion before potentially expensive native-output copies.
    let created = created_timestamp(SystemTime::now());
    let results = prediction.results().ok().map(|map| {
        let size = map.len();
        (0..size)
            .filter_map(|i| {
                let key = map.key(i).ok()?;
                let value = map.get(&key).ok()?;
                value.to_object().ok()
            })
            .collect()
    });
    Prediction {
        id: prediction.id().unwrap_or_default(),
        tag: tag.to_string(),
        created,
        configuration: None,
        resources: None,
        requirements: None,
        results,
        latency: prediction.latency().ok(),
        error: prediction.error().ok().flatten(),
        logs: prediction.logs().ok().flatten(),
    }
}

fn preload_output<'a>(prediction: &'a Prediction, tag: &str) -> Result<&'a str> {
    if let Some(error) = prediction.error.as_deref() {
        return Err(MunaError::Prediction(format!(
            "Failed to preload {tag}: {error}"
        )));
    }
    match prediction
        .results
        .as_ref()
        .and_then(|results| results.first())
    {
        Some(Value::String(value)) => Ok(value),
        Some(_) => Err(MunaError::Prediction(format!(
            "Failed to preload {tag} because its first result is not a string"
        ))),
        None => Err(MunaError::Prediction(format!(
            "Failed to preload {tag} because it returned no results"
        ))),
    }
}

fn created_timestamp(time: SystemTime) -> String {
    chrono::DateTime::<chrono::Utc>::from(time).to_rfc3339_opts(chrono::SecondsFormat::Nanos, true)
}

fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        .try_into()
        .unwrap_or(i64::MAX)
}

fn serialize_inputs(inputs: &HashMap<String, Value>) -> Result<serde_json::Value> {
    let mut map = serde_json::Map::new();
    for (name, value) in inputs {
        let remote = create_remote_value(value)?;
        map.insert(name.clone(), serde_json::to_value(&remote)?);
    }
    Ok(serde_json::Value::Object(map))
}

pub(crate) fn create_remote_value(value: &Value) -> Result<RemoteValue> {
    match value {
        Value::Remote(remote) => Ok(remote.clone()),
        Value::Null => Ok(RemoteValue {
            data: None,
            dtype: Dtype::Null,
        }),
        Value::Float(v) => {
            let tensor = types::Tensor {
                data: types::TensorData::Float32(vec![*v]),
                shape: vec![],
            };
            create_remote_value(&Value::Tensor(tensor))
        }
        Value::Double(v) => {
            let tensor = types::Tensor {
                data: types::TensorData::Float32(vec![*v as f32]),
                shape: vec![],
            };
            create_remote_value(&Value::Tensor(tensor))
        }
        Value::Int(v) => {
            let tensor = types::Tensor {
                data: types::TensorData::Int32(vec![*v]),
                shape: vec![],
            };
            create_remote_value(&Value::Tensor(tensor))
        }
        Value::Long(v) => {
            let tensor = types::Tensor {
                data: types::TensorData::Int64(vec![*v]),
                shape: vec![],
            };
            create_remote_value(&Value::Tensor(tensor))
        }
        Value::Bool(v) => {
            let tensor = types::Tensor {
                data: types::TensorData::Bool(vec![*v]),
                shape: vec![],
            };
            create_remote_value(&Value::Tensor(tensor))
        }
        Value::Tensor(tensor) => {
            let fxn_value = c::Value::from_object(value)?;
            let buffer = fxn_value.serialize(None)?;
            let data = upload_value_data(&buffer, "application/octet-stream");
            let dtype = tensor.data.dtype();
            Ok(RemoteValue {
                data: Some(data.into()),
                dtype,
            })
        }
        Value::String(s) => {
            let data = upload_value_data(s.as_bytes(), "text/plain");
            Ok(RemoteValue {
                data: Some(data.into()),
                dtype: Dtype::String,
            })
        }
        Value::List(v) => {
            let json = serde_json::to_string(v)?;
            let data = upload_value_data(json.as_bytes(), "application/json");
            Ok(RemoteValue {
                data: Some(data.into()),
                dtype: Dtype::List,
            })
        }
        Value::Dict(v) => {
            let json = serde_json::to_string(v)?;
            let data = upload_value_data(json.as_bytes(), "application/json");
            Ok(RemoteValue {
                data: Some(data.into()),
                dtype: Dtype::Dict,
            })
        }
        Value::Image(_) => {
            let fxn_value = c::Value::from_object(value)?;
            let buffer = fxn_value.serialize(None)?;
            let data = upload_value_data(&buffer, "image/png");
            Ok(RemoteValue {
                data: Some(data.into()),
                dtype: Dtype::Image,
            })
        }
        Value::ArrayList(_) => {
            let fxn_value = c::Value::from_object(value)?;
            let buffer = fxn_value.serialize(None)?;
            let data = upload_value_data(&buffer, "application/x-npz");
            Ok(RemoteValue {
                data: Some(data.into()),
                dtype: Dtype::ArrayList,
            })
        }
        Value::ImageList(_) => {
            let fxn_value = c::Value::from_object(value)?;
            let buffer = fxn_value.serialize(None)?;
            let data = upload_value_data(&buffer, "image/avif");
            Ok(RemoteValue {
                data: Some(data.into()),
                dtype: Dtype::ImageList,
            })
        }
        Value::Binary(bytes) => {
            let data = upload_value_data(bytes, "application/octet-stream");
            Ok(RemoteValue {
                data: Some(data.into()),
                dtype: Dtype::Binary,
            })
        }
    }
}

fn upload_value_data(buffer: &[u8], mime: &str) -> String {
    let encoded = BASE64.encode(buffer);
    format!("data:{mime};base64,{encoded}")
}

async fn download_value_data(client: &dyn Client, url: &str) -> Result<Vec<u8>> {
    if let Some(data_part) = url.strip_prefix("data:") {
        if let Some((_mime, encoded)) = data_part.split_once(";base64,") {
            let bytes = BASE64
                .decode(encoded)
                .map_err(|e| MunaError::Prediction(format!("Base64 decode error: {e}")))?;
            return Ok(bytes);
        }
    }
    client.fetch(url).await
}

pub(crate) async fn parse_remote_value(client: &dyn Client, rv: &RemoteValue) -> Result<Value> {
    if let Some(RemoteData::Sequence(items)) = &rv.data {
        if rv.dtype != Dtype::ImageList || items.len() > 1024 {
            return Err(MunaError::InvalidInput(
                "Only image_list supports composed data (at most 1024 images).".into(),
            ));
        }
        let mut images = Vec::with_capacity(items.len());
        for item in items {
            let url = item
                .data
                .as_ref()
                .and_then(RemoteData::as_str)
                .filter(|_| item.dtype == Dtype::Image)
                .ok_or_else(|| {
                    MunaError::InvalidInput("Image lists require encoded image children.".into())
                })?;
            let buffer = download_value_data(client, url).await?;
            match c::Value::from_bytes(&buffer, "image/*")
                .and_then(|value| value.to_object())
                .map_err(|error| MunaError::InvalidInput(format!("Cannot decode image: {error}")))?
            {
                Value::Image(image) => images.push(image),
                _ => {
                    return Err(MunaError::InvalidInput(
                        "Child did not decode to an image.".into(),
                    ))
                }
            }
        }
        return Ok(Value::ImageList(images));
    }

    if rv.dtype == Dtype::Null {
        return Ok(Value::Null);
    }
    let url = rv
        .data
        .as_ref()
        .and_then(RemoteData::as_str)
        .ok_or_else(|| MunaError::Prediction("Remote value has no data URL".into()))?;
    let buffer = download_value_data(client, url).await?;
    match rv.dtype {
        Dtype::Null => Ok(Value::Null),
        dtype if c::is_tensor_dtype(dtype) => {
            let fxn_value = c::Value::from_bytes(&buffer, "application/vnd.muna.tensor")?;
            fxn_value.to_object()
        }
        Dtype::String => {
            let s = String::from_utf8(buffer)
                .map_err(|e| MunaError::Prediction(format!("UTF-8 decode error: {e}")))?;
            Ok(Value::String(s))
        }
        Dtype::List => {
            let s = String::from_utf8(buffer)
                .map_err(|e| MunaError::Prediction(format!("UTF-8 decode error: {e}")))?;
            let v: Vec<serde_json::Value> = serde_json::from_str(&s)?;
            Ok(Value::List(v))
        }
        Dtype::Dict => {
            let s = String::from_utf8(buffer)
                .map_err(|e| MunaError::Prediction(format!("UTF-8 decode error: {e}")))?;
            let v: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&s)?;
            Ok(Value::Dict(v))
        }
        Dtype::Image => {
            let fxn_value = c::Value::from_bytes(&buffer, "image/*")?;
            fxn_value.to_object()
        }
        Dtype::ArrayList => {
            let fxn_value = c::Value::from_bytes(&buffer, "application/x-npz")?;
            fxn_value.to_object()
        }
        Dtype::ImageList => {
            let fxn_value = c::Value::from_bytes(&buffer, "image/avif")?;
            fxn_value.to_object()
        }
        Dtype::Binary => Ok(Value::Binary(buffer)),
        dtype => Err(MunaError::Prediction(format!(
            "Cannot deserialize remote value with type `{dtype:?}`"
        ))),
    }
}

/// Only the execution boundary resolves encoded inputs. Native FFI never
/// receives Remote values, while remote serialization preserves them exactly.
async fn deserialize_inputs(
    client: &dyn Client,
    inputs: HashMap<String, Value>,
) -> Result<HashMap<String, Value>> {
    let mut decoded = HashMap::with_capacity(inputs.len());
    for (name, value) in inputs {
        let value = match value {
            Value::Remote(remote) => parse_remote_value(client, &remote).await?,
            native => native,
        };
        decoded.insert(name, value);
    }
    Ok(decoded)
}

async fn parse_remote_prediction(
    client: &dyn Client,
    mut prediction: Prediction,
    passthrough: bool,
) -> Result<Prediction> {
    if !passthrough {
        if let Some(results) = prediction.results.take() {
            let mut values = Vec::with_capacity(results.len());
            for value in results {
                values.push(match value {
                    Value::Remote(remote) => parse_remote_value(client, &remote).await?,
                    native => native,
                });
            }
            prediction.results = Some(values);
        }
    }
    Ok(prediction)
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct PreloadEntry {
    tag: String,
    acceleration: Acceleration,
    metadata: String,
}

#[derive(Deserialize)]
struct ConfigurationClaims {
    #[serde(default)]
    preload: Vec<PreloadEntry>,
}

#[derive(Deserialize)]
struct TokenTimingClaims {
    #[serde(default)]
    exp: Option<i64>,
    #[serde(default)]
    iat: Option<i64>,
}

#[cfg(test)]
mod tests {
    use super::{
        created_timestamp, parse_preload_claim, preload_output, token_refresh_at, unix_now,
        DiskCachedPrediction, PredictionCacheKey, PredictionService, PreloadEntry,
    };
    use super::{parse_remote_value, upload_value_data};
    use crate::client::{Client, MunaClient, MunaError, RequestInput, Result, SseStream};
    use crate::types::{Acceleration, Prediction, PredictionResource, Value};
    use crate::{c, types, Dtype, RemoteData, RemoteValue};
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use base64::Engine;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    #[test]
    fn prediction_created_preserves_nanoseconds_in_utc() {
        let time = std::time::UNIX_EPOCH + std::time::Duration::new(1_700_000_000, 123_456_789);
        assert_eq!(created_timestamp(time), "2023-11-14T22:13:20.123456789Z");
        assert_eq!(
            created_timestamp(std::time::UNIX_EPOCH),
            "1970-01-01T00:00:00.000000000Z"
        );
    }

    fn token(payload: serde_json::Value) -> String {
        format!(
            "header.{}.signature",
            URL_SAFE_NO_PAD.encode(serde_json::to_vec(&payload).unwrap())
        )
    }

    fn cache_key(target: &str, configuration_id: &str) -> PredictionCacheKey {
        PredictionCacheKey {
            tag: "@user/model".to_string(),
            target: target.to_string(),
            compute_architecture: None,
            configuration_id: Some(configuration_id.to_string()),
        }
    }

    fn prediction(id: &str, configuration: String) -> Prediction {
        Prediction {
            id: id.to_string(),
            tag: "@user/model".to_string(),
            created: "0".to_string(),
            configuration: Some(configuration),
            resources: None,
            requirements: None,
            results: None,
            latency: None,
            error: None,
            logs: None,
        }
    }

    fn temp_cache_dir() -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "muna-prediction-cache-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn offline_service(cache_dir: PathBuf) -> PredictionService {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        let mut service = PredictionService::new(Arc::new(MunaClient::new(None, Some(&url))));
        service.cache_dir = cache_dir;
        service
    }

    /// Fully fake `Client` (no network, no `MunaClient`): records download
    /// calls and writes a marker file where the real client would.
    #[derive(Default)]
    struct FakeClient {
        cache_dir: PathBuf,
        downloads: std::sync::Mutex<Vec<String>>,
        predictions: std::collections::HashMap<String, Prediction>,
    }

    #[async_trait::async_trait]
    impl Client for FakeClient {
        fn url(&self) -> &str {
            "http://fake.invalid"
        }

        fn inference_url(&self) -> &str {
            "http://inference.fake.invalid/v1"
        }

        fn cache_path(&self) -> &Path {
            &self.cache_dir
        }

        async fn request(&self, input: RequestInput) -> Result<serde_json::Value> {
            let tag = input.body.as_ref()
                .and_then(|body| body.get("tag"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            let prediction = self.predictions.get(tag)
                .ok_or_else(|| MunaError::Prediction(format!("Unexpected prediction request for {tag}")))?;
            Ok(serde_json::to_value(prediction)?)
        }

        async fn stream(&self, _input: RequestInput) -> Result<SseStream<serde_json::Value>> {
            Err(MunaError::Prediction("fake client has no API".into()))
        }

        async fn fetch(&self, _url: &str) -> Result<Vec<u8>> {
            Ok(Vec::new())
        }

        async fn download(
            &self,
            url: &str,
            path: &Path,
            _progress: Option<crate::client::DownloadProgressFn>,
        ) -> Result<()> {
            self.downloads.lock().unwrap().push(url.to_string());
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(path, b"fake").unwrap();
            Ok(())
        }

        async fn upload(&self, _path: &Path) -> Result<String> {
            Err(MunaError::Prediction("fake client has no API".into()))
        }
    }

    #[tokio::test]
    async fn local_remote_inputs_decode_into_native_ffi_values() {
        let client = FakeClient::default();
        let image = types::Image { data: vec![10, 20, 30], width: 1, height: 1, channels: 3 };
        let bytes = c::Value::from_object(&Value::Image(image.clone())).unwrap()
            .serialize(Some("image/png")).unwrap();
        let child = RemoteValue { dtype: Dtype::Image, data: Some(upload_value_data(&bytes, "image/png").into()) };
        let inputs = std::collections::HashMap::from([
            ("text".into(), Value::Remote(super::create_remote_value(&Value::String("hello".into())).unwrap())),
            ("tensor".into(), Value::Remote(super::create_remote_value(&Value::Tensor(types::Tensor {
                data: types::TensorData::Float32(vec![1.0, 2.0]), shape: vec![2],
            })).unwrap())),
            ("images".into(), Value::Remote(RemoteValue {
                dtype: Dtype::ImageList, data: Some(types::RemoteData::Sequence(vec![child.clone(), child])),
            })),
            ("null".into(), Value::Remote(RemoteValue { dtype: Dtype::Null, data: None })),
            ("native".into(), Value::Int(7)),
        ]);
        let decoded = super::deserialize_inputs(&client, inputs).await.unwrap();
        assert!(matches!(&decoded["text"], Value::String(text) if text == "hello"));
        assert!(matches!(&decoded["images"], Value::ImageList(images) if images == &vec![image.clone(), image]));
        assert!(matches!(&decoded["tensor"], Value::Tensor(tensor) if tensor.shape == [2]));
        assert!(matches!(&decoded["null"], Value::Null));
        assert!(matches!(&decoded["native"], Value::Int(7)));
        // Exercise the real native conversion, without needing a published predictor.
        c::ValueMap::from_dict(&decoded).unwrap();
        let invalid = std::collections::HashMap::from([("bad".into(), Value::Remote(RemoteValue {
            dtype: Dtype::Binary, data: Some("data:application/octet-stream;base64,!!!".to_string().into()),
        }))]);
        assert!(super::deserialize_inputs(&client, invalid).await.is_err());
    }

    #[tokio::test]
    async fn composed_remote_images_decode_without_avif() {
        let client = FakeClient::default();
        let image = types::Image {
            data: vec![20, 40, 60],
            width: 1,
            height: 1,
            channels: 3,
        };
        let bytes = c::Value::from_object(&Value::Image(image.clone()))
            .unwrap()
            .serialize(Some("image/png"))
            .unwrap();
        let child = RemoteValue {
            dtype: Dtype::Image,
            data: Some(upload_value_data(&bytes, "image/png").into()),
        };
        let remote = RemoteValue {
            dtype: Dtype::ImageList,
            data: Some(RemoteData::Sequence(vec![child.clone(), child])),
        };
        match parse_remote_value(&client, &remote).await.unwrap() {
            Value::ImageList(images) => assert_eq!(images, vec![image.clone(), image]),
            _ => panic!("expected image list"),
        }
        let invalid = RemoteValue {
            dtype: Dtype::ImageList,
            data: Some(RemoteData::Sequence(vec![remote])),
        };
        assert!(parse_remote_value(&client, &invalid).await.is_err());
    }

    #[test]
    fn parses_preload_claim() {
        let entries = parse_preload_claim(Some(&token(serde_json::json!({
            "tag": "@user/model",
            "preload": [
                {
                    "tag": "@user/model:decode",
                    "acceleration": "remote_b200",
                    "metadata": "tent_endpoint"
                },
                {
                    "tag": "@user/model:drafter",
                    "acceleration": "remote_h200",
                    "metadata": "draft_endpoint"
                }
            ]
        }))));

        assert_eq!(
            entries,
            vec![
                PreloadEntry {
                    tag: "@user/model:decode".to_string(),
                    acceleration: Acceleration::RemoteB200,
                    metadata: "tent_endpoint".to_string(),
                },
                PreloadEntry {
                    tag: "@user/model:drafter".to_string(),
                    acceleration: Acceleration::RemoteH200,
                    metadata: "draft_endpoint".to_string(),
                }
            ]
        );
    }

    #[test]
    fn ignores_unknown_preload_fields() {
        let entries = parse_preload_claim(Some(&token(serde_json::json!({
            "preload": [{
                "tag": "@user/model:decode",
                "acceleration": "remote_future_accelerator",
                "metadata": "tent_endpoint",
                "future": {"value": true}
            }]
        }))));

        assert_eq!(
            entries,
            vec![PreloadEntry {
                tag: "@user/model:decode".to_string(),
                acceleration: Acceleration::Adaptive("remote_future_accelerator".to_string()),
                metadata: "tent_endpoint".to_string(),
            }]
        );
    }

    #[test]
    fn absent_or_malformed_preload_claim_is_empty() {
        assert!(parse_preload_claim(Some(&token(serde_json::json!({
            "tag": "@user/model"
        }))))
        .is_empty());
        assert!(parse_preload_claim(None).is_empty());
        assert!(parse_preload_claim(Some("not-a-jwt")).is_empty());
        assert!(parse_preload_claim(Some("header.%%%.signature")).is_empty());
        assert!(parse_preload_claim(Some(&token(serde_json::json!({
            "preload": [{"tag": "@user/model:decode"}]
        }))))
        .is_empty());
    }

    #[test]
    fn parses_exp_and_refreshes_at_half_life() {
        let expiring_prediction = prediction(
            "pred",
            token(serde_json::json!({ "iat": 1_000, "exp": 2_000 })),
        );
        assert_eq!(token_refresh_at(&expiring_prediction, 1_000), Some(1_500));

        let no_exp = prediction("legacy", token(serde_json::json!({ "iat": 1_000 })));
        assert_eq!(token_refresh_at(&no_exp, 1_000), None);

        let malformed_preload = prediction(
            "malformed-preload",
            token(serde_json::json!({
                "iat": 1_000,
                "exp": 2_000,
                "preload": [{"unexpected": true}]
            })),
        );
        assert_eq!(token_refresh_at(&malformed_preload, 1_000), Some(1_500));
    }

    #[test]
    fn cache_key_includes_target_architecture_and_configuration_identity() {
        assert_ne!(
            cache_key("linux-x86_64", "device-a"),
            cache_key("linux-aarch64", "device-a")
        );
        assert_ne!(
            cache_key("linux-x86_64", "device-a"),
            cache_key("linux-x86_64", "device-b")
        );
        let hopper = PredictionCacheKey {
            compute_architecture: Some("sm_90".to_string()),
            ..cache_key("linux-x86_64", "device-a")
        };
        let blackwell = PredictionCacheKey {
            compute_architecture: Some("sm_100".to_string()),
            ..cache_key("linux-x86_64", "device-a")
        };
        assert_ne!(hopper, blackwell);
    }

    #[tokio::test]
    async fn injected_client_receives_resource_downloads() {
        let cache_dir = temp_cache_dir();
        let fake = Arc::new(FakeClient {
            cache_dir: cache_dir.clone(),
            ..Default::default()
        });
        let service = PredictionService::new(fake.clone());
        let source = Prediction {
            resources: Some(vec![PredictionResource {
                kind: "dso".into(),
                url: "https://cdn.example/resources/libfake.so".into(),
                name: Some("libfake.so".into()),
                size: Some(1024),
            }]),
            ..prediction("pred", token(serde_json::json!({})))
        };
        let cached = service.create_cached_prediction(&source).await.unwrap();
        // The download went through the injected client...
        assert_eq!(
            fake.downloads.lock().unwrap().as_slice(),
            ["https://cdn.example/resources/libfake.so"]
        );
        // ...and the returned resource URL points at the local file it wrote.
        let local = &cached.resources.unwrap()[0].url;
        assert!(std::path::Path::new(local).exists());
        assert!(local.starts_with(cache_dir.to_str().unwrap()));
    }

    #[tokio::test]
    async fn download_only_caches_local_preload_dependencies() {
        let cache_dir = temp_cache_dir();
        let root = prediction("root", token(serde_json::json!({
            "preload": [
                { "tag": "@user/model:kv", "acceleration": "local_cpu", "metadata": "kv" },
                { "tag": "@user/remote", "acceleration": "remote_auto", "metadata": "remote" }
            ]
        })));
        let mut sidecar = prediction("sidecar", token(serde_json::json!({
            "preload": [
                { "tag": "@user/helper", "acceleration": "local_auto", "metadata": "helper" }
            ]
        })));
        sidecar.tag = "@user/model:kv".into();
        let mut helper = prediction("helper", token(serde_json::json!({})));
        helper.tag = "@user/helper".into();
        for preload in [&mut sidecar, &mut helper] {
            preload.resources = Some(vec![PredictionResource {
                kind: "dso".into(),
                url: format!("https://cdn.example/{}.so", preload.id),
                name: None,
                size: None,
            }]);
        }
        let client = Arc::new(FakeClient {
            cache_dir: cache_dir.clone(),
            predictions: [root, sidecar, helper].into_iter()
                .map(|prediction| (prediction.tag.clone(), prediction))
                .collect(),
            ..Default::default()
        });
        let service = PredictionService::new(client.clone());

        let result = service.create(
            "@user/model",
            Some(Default::default()),
            None, None, None, None, None, None,
        ).await.unwrap();

        assert_eq!(result.id, "root");
        assert_eq!(client.downloads.lock().unwrap().as_slice(), [
            "https://cdn.example/sidecar.so",
            "https://cdn.example/helper.so",
        ]);
        let offline = offline_service(cache_dir.clone());
        for tag in ["@user/model:kv", "@user/helper"] {
            let key = super::prediction_cache_key(tag, None, None, None);
            let cached = offline.get_or_refresh_prediction(&key, false).await.unwrap();
            let resource = &cached.prediction.resources.unwrap()[0];
            assert!(Path::new(&resource.url).is_file());
        }
        std::fs::remove_dir_all(cache_dir).unwrap();
    }

    #[tokio::test]
    async fn expired_refresh_failure_uses_persistent_cached_token() {
        let cache_dir = temp_cache_dir();
        let service = offline_service(cache_dir.clone());
        let key = cache_key("linux-x86_64", "device-a");
        let cached = DiskCachedPrediction {
            version: PredictionService::CACHE_VERSION,
            key: key.clone(),
            cached_at: 1,
            prediction: prediction(
                "cached-prediction",
                token(serde_json::json!({ "iat": 0, "exp": 1 })),
            ),
        };
        service.write_prediction_cache(&key, &cached).await.unwrap();

        let resolved = service
            .get_or_refresh_prediction(&key, false)
            .await
            .unwrap();
        assert_eq!(resolved.prediction.id, "cached-prediction");
        assert!(resolved.next_refresh.unwrap() > unix_now());
        let _ = std::fs::remove_dir_all(cache_dir);
    }

    #[tokio::test]
    async fn first_load_without_cache_must_contact_api() {
        let cache_dir = temp_cache_dir();
        let service = offline_service(cache_dir.clone());
        let key = cache_key("linux-x86_64", "device-a");

        assert!(service
            .get_or_refresh_prediction(&key, false)
            .await
            .is_err());
        let _ = std::fs::remove_dir_all(cache_dir);
    }

    #[tokio::test]
    async fn concurrent_cache_writes_leave_complete_entry() {
        let cache_dir = temp_cache_dir();
        let service = offline_service(cache_dir.clone());
        let key = cache_key("linux-x86_64", "device-a");
        let first = DiskCachedPrediction {
            version: PredictionService::CACHE_VERSION,
            key: key.clone(),
            cached_at: 1,
            prediction: prediction("first", token(serde_json::json!({ "exp": 10 }))),
        };
        let second = DiskCachedPrediction {
            version: PredictionService::CACHE_VERSION,
            key: key.clone(),
            cached_at: 2,
            prediction: prediction("second", token(serde_json::json!({ "exp": 20 }))),
        };

        let (a, b) = tokio::join!(
            service.write_prediction_cache(&key, &first),
            service.write_prediction_cache(&key, &second)
        );
        a.unwrap();
        b.unwrap();
        let cached = service.read_prediction_cache(&key).await.unwrap();
        assert!(matches!(cached.prediction.id.as_str(), "first" | "second"));
        let _ = std::fs::remove_dir_all(cache_dir);
    }

    #[test]
    fn preload_output_requires_first_string_result() {
        let prediction = Prediction {
            id: "pred".to_string(),
            tag: "@user/model:decode".to_string(),
            created: "0".to_string(),
            configuration: None,
            resources: None,
            requirements: None,
            results: Some(vec![Value::String("endpoint".to_string())]),
            latency: None,
            error: None,
            logs: None,
        };
        assert_eq!(
            preload_output(&prediction, "@user/model:decode").unwrap(),
            "endpoint"
        );

        let mut missing = prediction.clone();
        missing.results = None;
        assert!(preload_output(&missing, "@user/model:decode").is_err());

        let mut wrong_type = prediction.clone();
        wrong_type.results = Some(vec![Value::Bool(true)]);
        assert!(preload_output(&wrong_type, "@user/model:decode").is_err());

        let mut failed = prediction;
        failed.error = Some("sidecar failed".to_string());
        assert!(preload_output(&failed, "@user/model:decode").is_err());
    }
}
