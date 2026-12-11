/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Experimental, opt-in measurement of prediction and protocol outputs.
//!
//! Observers fold values into numeric facts. They never invoke predictors,
//! fetch URLs, retain generated content, or report telemetry. Callers supply
//! elapsed time and decide how to store or aggregate the final observation.
//!
//! Observe one representation of each request: raw predictions **or** adapted
//! responses. Feeding both to the same observer would count the output twice.
//! Raw predictions provide native generation TPS even when the eventual public
//! response is collected into a non-streaming completion or message. Adapted
//! chunks provide usage and TTFT; their arrival times are not native TPS.
//!
//! ```no_run
//! use futures_util::StreamExt;
//! use muna::beta::observers::{Observer, OpenAICompletionObserver, Outcome};
//! use std::time::Instant;
//!
//! # async fn example(muna: &muna::Muna) -> Result<(), muna::MunaError> {
//! let started = Instant::now();
//! let mut observer = OpenAICompletionObserver::default();
//! let mut predictions = muna.predictions.stream(
//!     "@owner/chat", Default::default(), None, None, Some(true),
//! ).await?;
//! while let Some(prediction) = predictions.next().await {
//!     let prediction = prediction?;
//!     observer = observer.observe(&prediction, started.elapsed());
//!     // Forward the prediction to an adapter or another consumer here.
//! }
//! let observation = observer.finish(started.elapsed(), Outcome::Completed);
//! println!("Generation TPS: {:?}", observation.generation_tps);
//! # Ok(())
//! # }
//! ```
//!
//! This beta API may change as measurement contracts evolve.

mod _generation;
mod _observer;
mod _prediction;
mod completions;
mod embeddings;
mod images;
mod messages;
mod speech;
mod transcriptions;

#[cfg(test)]
mod tests;

pub use _generation::GenerationObservation;
pub use _observer::{Observation, Observer, Outcome};
pub use completions::OpenAICompletionObserver;
pub use embeddings::{EmbeddingObservation, OpenAIEmbeddingsObserver};
pub use images::{ImageObservation, OpenAIImagesObserver};
pub use messages::AnthropicMessagesObserver;
pub use speech::{OpenAISpeechObserver, SpeechObservation};
pub use transcriptions::{OpenAITranscriptionsObserver, TranscriptionObservation};
