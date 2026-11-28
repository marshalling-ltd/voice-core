//! Which app this library is working for.
//!
//! The library saves files, reads environment variables and tells people which command to run.
//! All three carry the app's name, so each app says who it is once, first thing in `main`:
//!
//! ```
//! voice_core::app::set(voice_core::app::App {
//!     name: "my-app",
//!     config_folder: "my-app",
//!     variable_prefix: "MY_APP",
//!     enrol_command: "my-app setup --enrol",
//! })
//! .expect("the app is named once");
//! ```
//!
//! An app that never says so gets [`UNNAMED`], so nothing here can touch another app's files by
//! accident.

use std::sync::OnceLock;

/// What the library needs to know about the app it is part of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct App {
    /// The name people know the app by, used in temporary file names.
    pub name: &'static str,
    /// The folder under the user's config directory that holds the config file and the admin
    /// lock's enrolment.
    pub config_folder: &'static str,
    /// What the app's environment variables start with, without the trailing underscore:
    /// `MY_APP` gives `MY_APP_API_KEY`.
    pub variable_prefix: &'static str,
    /// The command that enrols the admin, as people type it. Lock messages point to it.
    pub enrol_command: &'static str,
}

/// The identity used until an app calls [`set`].
pub const UNNAMED: App = App {
    name: "voice-core",
    config_folder: "voice-core",
    variable_prefix: "VOICE_CORE",
    enrol_command: "voice-core setup --enrol",
};

static APP: OnceLock<App> = OnceLock::new();

/// Say which app this is. Call it once, before anything else in the library.
///
/// # Errors
///
/// Returns `app` back if an app was already named.
pub fn set(app: App) -> Result<(), App> {
    APP.set(app)
}

/// The app this library is working for.
#[must_use]
pub fn current() -> &'static App {
    APP.get().unwrap_or(&UNNAMED)
}

/// The name of the app's environment variable ending in `suffix`: `API_KEY` gives
/// `MY_APP_API_KEY`.
#[must_use]
pub fn variable(suffix: &str) -> String {
    variable_of(current(), suffix)
}

fn variable_of(app: &App, suffix: &str) -> String {
    format!("{}_{suffix}", app.variable_prefix)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_variable_is_the_prefix_and_the_suffix() {
        let app = App {
            variable_prefix: "MY_APP",
            ..UNNAMED
        };
        assert_eq!(variable_of(&app, "API_KEY"), "MY_APP_API_KEY");
    }

    #[test]
    fn an_unnamed_app_keeps_to_its_own_folder() {
        assert_eq!(UNNAMED.config_folder, "voice-core");
    }
}
